"""DINOv2-S feature extraction engine for The Toy Factory Saboteur.

Uses a frozen DINOv2-S backbone (vit_small_patch14_dinov2 / lvd142m) via timm
to extract intermediate patch-token representations from transformer blocks 8
and 11 without classifier logits or prefix (CLS/register) tokens.

Chosen intermediate output format:
    "NLC" -> (B, N, C) = (B, 576, 384) at 336x336 with patch_size=14,
    preserving row-major 24x24 spatial patch ordering (index = row * 24 + col).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from config import CONFIG, ModelConfig


class DINOv2EngineError(RuntimeError):
    """Base exception for DINOv2 feature extraction errors."""


class MissingDependencyError(DINOv2EngineError, ImportError):
    """Raised when a required ML dependency (e.g. timm) is not installed."""


class InvalidModelError(DINOv2EngineError, ValueError):
    """Raised when the configured model name or layer indices are invalid."""


class ModelInitializationError(DINOv2EngineError, RuntimeError):
    """Raised when creating or loading the backbone weights fails."""


class UnsupportedExtractionAPIError(DINOv2EngineError, RuntimeError):
    """Raised when the loaded model lacks a supported intermediate-layer API."""


class InvalidInputTensorError(DINOv2EngineError, ValueError):
    """Raised when input tensors fail shape, dtype, or finiteness validation."""


class DeviceConfigurationError(DINOv2EngineError, RuntimeError):
    """Raised when the requested compute device is invalid or unavailable."""


@dataclass(frozen=True)
class FeatureExtractionResult:
    """Extracted patch-level intermediate features from a single forward pass."""

    layer_features: Dict[int, torch.Tensor]  # block index -> (B, 576, 384) detached tensor
    patch_grid_size: Tuple[int, int]
    embed_dim: int
    num_patches: int
    output_format: str
    device: torch.device


def resolve_device(device_spec: str) -> torch.device:
    """Resolve 'auto', 'cpu', or explicit 'cuda' device selection."""
    normalized = device_spec.strip().lower()
    if normalized == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if normalized == "cpu":
        return torch.device("cpu")
    if normalized == "cuda" or normalized.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise DeviceConfigurationError(
                f"Device '{device_spec}' was explicitly requested, but CUDA is unavailable."
            )
        try:
            device = torch.device(normalized)
            if device.index is not None and device.index >= torch.cuda.device_count():
                raise DeviceConfigurationError(
                    f"CUDA device index {device.index} out of range "
                    f"(available count: {torch.cuda.device_count()})."
                )
            return device
        except (RuntimeError, ValueError) as exc:
            raise DeviceConfigurationError(f"Invalid CUDA device '{device_spec}': {exc}") from exc

    raise DeviceConfigurationError(
        f"Unsupported device '{device_spec}'; expected 'auto', 'cpu', or 'cuda'."
    )


def _import_timm() -> Any:
    """Import timm lazily and raise a clear error if missing."""
    try:
        import timm  # type: ignore

        return timm
    except ImportError as exc:
        raise MissingDependencyError(
            "The 'timm' package is required for DINOv2-S feature extraction. "
            "Install dependencies with: pip install -r requirements.txt"
        ) from exc


class DINOv2FeatureExtractor:
    """Lazy-loading, frozen DINOv2-S intermediate patch feature extractor."""

    OUTPUT_FORMAT = "NLC"

    def __init__(
        self,
        model_cfg: ModelConfig = CONFIG.model,
        norm_features: bool = True,
        model_loader: Optional[Callable[..., nn.Module]] = None,
    ) -> None:
        self.config = model_cfg
        self.norm_features = norm_features
        self._model_loader = model_loader
        self._model: Optional[nn.Module] = None
        self._extraction_api: Optional[str] = None

        self._validate_config(model_cfg)
        self.device = resolve_device(model_cfg.device)

        grid_side = model_cfg.input_size // model_cfg.patch_size
        self.patch_grid_size: Tuple[int, int] = (grid_side, grid_side)
        self.expected_num_patches: int = grid_side * grid_side

    @staticmethod
    def _validate_config(model_cfg: ModelConfig) -> None:
        """Validate ModelConfig dimensions and layer indices."""
        if model_cfg.input_size <= 0 or model_cfg.patch_size <= 0:
            raise InvalidModelError(
                f"input_size ({model_cfg.input_size}) and patch_size ({model_cfg.patch_size}) "
                "must be positive integers."
            )
        if model_cfg.input_size % model_cfg.patch_size != 0:
            raise InvalidModelError(
                f"input_size ({model_cfg.input_size}) must be divisible by "
                f"patch_size ({model_cfg.patch_size})."
            )
        if not model_cfg.feature_layers:
            raise InvalidModelError("feature_layers cannot be empty.")
        if any(idx < 0 for idx in model_cfg.feature_layers):
            raise InvalidModelError(
                f"feature_layers must contain non-negative block indices, got {model_cfg.feature_layers}."
            )
        if not model_cfg.model_name or not model_cfg.model_name.strip():
            raise InvalidModelError("model_name cannot be empty.")

    @property
    def is_loaded(self) -> bool:
        """Return whether the backbone model has been initialized and cached."""
        return self._model is not None

    def release_model(self) -> None:
        """Release the cached model reference to free memory."""
        self._model = None
        self._extraction_api = None

    def load_model(self) -> nn.Module:
        """Lazily initialize, freeze, and cache a single DINOv2-S model instance."""
        if self._model is not None:
            return self._model

        if self._model_loader is not None:
            try:
                model = self._model_loader(
                    self.config.model_name,
                    pretrained=self.config.pretrained,
                    img_size=self.config.input_size,
                )
            except DINOv2EngineError:
                raise
            except Exception as exc:
                raise ModelInitializationError(
                    f"Failed to initialize model '{self.config.model_name}': {exc}"
                ) from exc
        else:
            timm = _import_timm()
            if not timm.is_model(self.config.model_name):
                raise InvalidModelError(
                    f"Model '{self.config.model_name}' is not recognized by timm {timm.__version__}."
                )
            try:
                model = timm.create_model(
                    self.config.model_name,
                    pretrained=self.config.pretrained,
                    img_size=self.config.input_size,
                )
            except Exception as exc:
                raise ModelInitializationError(
                    f"Failed to initialize '{self.config.model_name}' "
                    f"(pretrained={self.config.pretrained}): {exc}"
                ) from exc

        if not isinstance(model, nn.Module):
            raise ModelInitializationError(
                f"Model loader returned {type(model).__name__}, expected torch.nn.Module."
            )

        if hasattr(model, "forward_intermediates"):
            self._extraction_api = "forward_intermediates"
        elif hasattr(model, "get_intermediate_layers"):
            self._extraction_api = "get_intermediate_layers"
        else:
            raise UnsupportedExtractionAPIError(
                f"Model '{self.config.model_name}' does not expose 'forward_intermediates' "
                "or 'get_intermediate_layers'."
            )

        blocks = getattr(model, "blocks", None)
        if blocks is not None and hasattr(blocks, "__len__"):
            num_blocks = len(blocks)
            invalid_layers = [idx for idx in self.config.feature_layers if idx >= num_blocks]
            if invalid_layers:
                raise InvalidModelError(
                    f"Requested feature_layers {invalid_layers} exceed transformer depth ({num_blocks} blocks)."
                )

        model.to(self.device)
        model.eval()
        for param in model.parameters():
            param.requires_grad_(False)

        self._model = model
        return self._model

    def validate_input_tensor(self, images: torch.Tensor) -> torch.Tensor:
        """Validate input shape, dtype, finiteness, and device placement without copies if possible."""
        if not isinstance(images, torch.Tensor):
            raise InvalidInputTensorError(
                f"Expected torch.Tensor, got {type(images).__name__}."
            )

        if images.ndim == 3:
            batch = images.unsqueeze(0)
        elif images.ndim == 4:
            batch = images
        else:
            raise InvalidInputTensorError(
                f"Expected 3D (3, H, W) or 4D (B, 3, H, W) tensor, got shape {tuple(images.shape)}."
            )

        b, c, h, w = batch.shape
        expected_size = self.config.input_size
        if b < 1 or c != 3 or h != expected_size or w != expected_size:
            raise InvalidInputTensorError(
                f"Expected shape (B, 3, {expected_size}, {expected_size}) with B>=1, "
                f"got {tuple(batch.shape)}."
            )

        if not batch.is_floating_point():
            raise InvalidInputTensorError(
                f"Expected floating-point tensor, got dtype {batch.dtype}."
            )

        if not torch.isfinite(batch).all():
            raise InvalidInputTensorError("Input tensor contains NaN or Inf values.")

        if batch.device != self.device:
            batch = batch.to(device=self.device)

        return batch

    def _run_intermediate_forward(self, model: nn.Module, batch: torch.Tensor) -> List[torch.Tensor]:
        """Execute intermediate-block extraction using the verified timm VisionTransformer API."""
        indices = list(self.config.feature_layers)
        if self._extraction_api == "forward_intermediates":
            return model.forward_intermediates(
                batch,
                indices=indices,
                return_prefix_tokens=False,
                norm=self.norm_features,
                stop_early=True,
                output_fmt=self.OUTPUT_FORMAT,
                intermediates_only=True,
            )
        if self._extraction_api == "get_intermediate_layers":
            return model.get_intermediate_layers(
                batch,
                n=indices,
                reshape=False,
                return_prefix_tokens=False,
                norm=self.norm_features,
            )
        raise UnsupportedExtractionAPIError("No supported intermediate extraction API initialized.")

    def extract_features(self, images: torch.Tensor) -> FeatureExtractionResult:
        """Extract frozen, detached patch-token features from configured transformer blocks."""
        batch = self.validate_input_tensor(images)
        model = self.load_model()
        model.eval()

        with torch.inference_mode():
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(self.device.type == "cuda")):
                raw_outputs = self._run_intermediate_forward(model, batch)

        if not isinstance(raw_outputs, (list, tuple)) or len(raw_outputs) != len(
            self.config.feature_layers
        ):
            raise UnsupportedExtractionAPIError(
                f"Expected {len(self.config.feature_layers)} intermediate feature tensors, "
                f"got {type(raw_outputs).__name__}."
            )

        batch_size = batch.shape[0]
        expected_embed_dim = getattr(model, "embed_dim", None)
        layer_features: Dict[int, torch.Tensor] = {}
        observed_embed_dim: Optional[int] = None

        for layer_idx, feat in zip(self.config.feature_layers, raw_outputs):
            if not isinstance(feat, torch.Tensor) or feat.ndim != 3:
                raise UnsupportedExtractionAPIError(
                    f"Block {layer_idx} output must be a 3D (B, N, C) tensor, "
                    f"got {type(feat).__name__} with shape {getattr(feat, 'shape', None)}."
                )
            if feat.shape[0] != batch_size or feat.shape[1] != self.expected_num_patches:
                raise UnsupportedExtractionAPIError(
                    f"Block {layer_idx} returned unexpected patch shape {tuple(feat.shape)}; "
                    f"expected ({batch_size}, {self.expected_num_patches}, embed_dim)."
                )
            if expected_embed_dim is not None and feat.shape[2] != expected_embed_dim:
                raise UnsupportedExtractionAPIError(
                    f"Block {layer_idx} embedding dim {feat.shape[2]} != model.embed_dim {expected_embed_dim}."
                )
            if not torch.isfinite(feat).all():
                raise DINOv2EngineError(f"Non-finite values detected in block {layer_idx} features.")

            observed_embed_dim = int(feat.shape[2])
            layer_features[layer_idx] = feat.float().detach()

        assert observed_embed_dim is not None
        return FeatureExtractionResult(
            layer_features=layer_features,
            patch_grid_size=self.patch_grid_size,
            embed_dim=observed_embed_dim,
            num_patches=self.expected_num_patches,
            output_format=self.OUTPUT_FORMAT,
            device=self.device,
        )

    def extract_cls_token(self, images: torch.Tensor) -> Optional[torch.Tensor]:
        """Extract L2-normalized [CLS] token (B, embed_dim) if supported by the backbone."""
        batch = self.validate_input_tensor(images)
        model = self.load_model()
        model.eval()
        if not hasattr(model, "forward_features"):
            return None
        with torch.inference_mode():
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(self.device.type == "cuda")):
                tokens = model.forward_features(batch)
        if not isinstance(tokens, torch.Tensor) or tokens.ndim != 3 or tokens.shape[1] < 1:
            return None
        cls_vec = tokens[:, 0, :].float()
        return torch.nn.functional.normalize(cls_vec, p=2, dim=-1).detach()
