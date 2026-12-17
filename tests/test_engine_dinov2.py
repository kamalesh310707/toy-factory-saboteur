"""Tests for DINOv2-S feature extraction engine (no weight downloads)."""

from typing import List
import builtins
import numpy as np
import pytest
import torch
import torch.nn as nn

from config import ModelConfig
import engine_dinov2
from engine_dinov2 import (
    DINOv2EngineError,
    DINOv2FeatureExtractor,
    DeviceConfigurationError,
    InvalidInputTensorError,
    InvalidModelError,
    MissingDependencyError,
    ModelInitializationError,
    UnsupportedExtractionAPIError,
    resolve_device,
)
from preprocess import preprocess_image


class DummyDINOv2Model(nn.Module):
    """Lightweight dummy transformer mimicking timm VisionTransformer intermediate API."""

    def __init__(self, num_blocks: int = 12, embed_dim: int = 384, num_prefix: int = 1) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_prefix_tokens = num_prefix
        self.blocks = nn.ModuleList([nn.Linear(embed_dim, embed_dim) for _ in range(num_blocks)])
        self.norm = nn.LayerNorm(embed_dim)
        self.last_call_kwargs = {}

    def forward_intermediates(
        self,
        x: torch.Tensor,
        indices: List[int],
        return_prefix_tokens: bool = False,
        norm: bool = False,
        stop_early: bool = False,
        output_fmt: str = "NCHW",
        intermediates_only: bool = False,
    ) -> List[torch.Tensor]:
        self.last_call_kwargs = {
            "indices": list(indices),
            "return_prefix_tokens": return_prefix_tokens,
            "norm": norm,
            "stop_early": stop_early,
            "output_fmt": output_fmt,
            "intermediates_only": intermediates_only,
        }
        b = x.shape[0]
        num_patches = (x.shape[2] // 14) * (x.shape[3] // 14)
        # Construct tokens with explicit prefix (CLS/register) tokens at front.
        cls_tokens = torch.full((b, self.num_prefix_tokens, self.embed_dim), 999.0, device=x.device)
        patch_base = torch.ones((b, num_patches, self.embed_dim), device=x.device)

        outputs = []
        for idx in indices:
            layer_val = self.blocks[idx](patch_base * float(idx + 1))
            full_tokens = torch.cat([cls_tokens, layer_val], dim=1)
            if norm:
                full_tokens = self.norm(full_tokens)
            spatial = full_tokens if return_prefix_tokens else full_tokens[:, self.num_prefix_tokens :]
            if output_fmt == "NCHW":
                side = int(num_patches ** 0.5)
                spatial = spatial.reshape(b, side, side, self.embed_dim).permute(0, 3, 1, 2).contiguous()
            outputs.append(spatial)
        return outputs


class LegacyGetIntermediateModel(nn.Module):
    """Dummy model exposing only get_intermediate_layers for fallback verification."""

    def __init__(self, num_blocks: int = 12, embed_dim: int = 384) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.blocks = nn.ModuleList([nn.Identity() for _ in range(num_blocks)])

    def get_intermediate_layers(
        self,
        x: torch.Tensor,
        n: List[int],
        reshape: bool = False,
        return_prefix_tokens: bool = False,
        norm: bool = False,
    ) -> List[torch.Tensor]:
        b = x.shape[0]
        num_patches = (x.shape[2] // 14) * (x.shape[3] // 14)
        return [torch.full((b, num_patches, self.embed_dim), float(idx), device=x.device) for idx in n]


class BrokenNoAPIModel(nn.Module):
    """Dummy model lacking any supported intermediate extraction API."""

    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 4)


class TestDeviceResolution:
    """Verify auto/cpu/cuda device selection and explicit CUDA errors."""

    def test_auto_falls_back_to_cpu_when_cuda_unavailable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        assert resolve_device("auto") == torch.device("cpu")
        assert resolve_device("cpu") == torch.device("cpu")

    def test_explicit_cuda_raises_when_unavailable(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        with pytest.raises(DeviceConfigurationError, match="CUDA is unavailable"):
            resolve_device("cuda")
        with pytest.raises(DeviceConfigurationError, match="CUDA is unavailable"):
            resolve_device("cuda:0")

    def test_invalid_device_string_raises(self) -> None:
        with pytest.raises(DeviceConfigurationError, match="Unsupported device"):
            resolve_device("tpu")


class TestModelInitializationAndFreezing:
    """Verify lazy loading, caching, eval mode, and parameter freezing."""

    def test_lazy_init_caches_single_frozen_eval_model(self) -> None:
        calls = []

        def fake_loader(model_name: str, pretrained: bool, img_size: int) -> nn.Module:
            calls.append((model_name, pretrained, img_size))
            return DummyDINOv2Model()

        cfg = ModelConfig(pretrained=True, device="cpu")
        extractor = DINOv2FeatureExtractor(model_cfg=cfg, model_loader=fake_loader)

        assert extractor.is_loaded is False
        assert calls == []

        model_a = extractor.load_model()
        model_b = extractor.load_model()

        assert extractor.is_loaded is True
        assert model_a is model_b
        assert len(calls) == 1
        assert calls[0] == ("vit_small_patch14_dinov2", True, 336)
        assert model_a.training is False
        assert all(not p.requires_grad for p in model_a.parameters())

        extractor.release_model()
        assert extractor.is_loaded is False


class TestFeatureExtraction:
    """Verify block 8/11 extraction, CLS removal, shapes, and no-grad inference."""

    @pytest.mark.parametrize("shape", [(3, 336, 336), (1, 3, 336, 336), (2, 3, 336, 336)])
    def test_extracts_expected_shapes_and_excludes_cls_tokens(self, shape: tuple) -> None:
        dummy = DummyDINOv2Model(num_blocks=12, embed_dim=384, num_prefix=1)
        extractor = DINOv2FeatureExtractor(
            model_cfg=ModelConfig(pretrained=False, device="cpu"),
            model_loader=lambda *_, **__: dummy,
        )

        x = torch.randn(shape, dtype=torch.float32)
        result = extractor.extract_features(x)
        expected_b = 1 if len(shape) == 3 else shape[0]

        assert set(result.layer_features.keys()) == {8, 11}
        assert result.patch_grid_size == (24, 24)
        assert result.num_patches == 576
        assert result.embed_dim == 384
        assert result.output_format == "NLC"
        assert result.device == torch.device("cpu")
        assert dummy.last_call_kwargs["indices"] == [8, 11]
        assert dummy.last_call_kwargs["return_prefix_tokens"] is False
        assert dummy.last_call_kwargs["output_fmt"] == "NLC"

        for idx in (8, 11):
            feat = result.layer_features[idx]
            assert feat.shape == (expected_b, 576, 384)
            assert feat.dtype == torch.float32
            assert feat.requires_grad is False
            assert feat.grad_fn is None
            assert torch.isfinite(feat).all()
            # Ensure CLS sentinel value (999.0) was never leaked into patch tokens.
            assert not torch.any(feat > 900.0)

    def test_supports_get_intermediate_layers_fallback(self) -> None:
        legacy = LegacyGetIntermediateModel()
        extractor = DINOv2FeatureExtractor(
            model_cfg=ModelConfig(pretrained=False, device="cpu"),
            model_loader=lambda *_, **__: legacy,
        )
        res = extractor.extract_features(torch.zeros((1, 3, 336, 336), dtype=torch.float32))
        assert res.layer_features[8].shape == (1, 576, 384)
        assert res.layer_features[11].shape == (1, 576, 384)
        assert torch.all(res.layer_features[8] == 8.0)
        assert torch.all(res.layer_features[11] == 11.0)


class TestInputValidationAndErrorHandling:
    """Verify clear error reporting for bad inputs, missing timm, and broken APIs."""

    @pytest.mark.parametrize(
        "bad_tensor",
        [
            "not_a_tensor",
            torch.zeros((336, 336), dtype=torch.float32),
            torch.zeros((1, 1, 3, 336, 336), dtype=torch.float32),
            torch.zeros((1, 1, 336, 336), dtype=torch.float32),
            torch.zeros((1, 3, 224, 224), dtype=torch.float32),
            torch.zeros((0, 3, 336, 336), dtype=torch.float32),
            torch.zeros((1, 3, 336, 336), dtype=torch.uint8),
            torch.full((1, 3, 336, 336), float("nan"), dtype=torch.float32),
            torch.full((1, 3, 336, 336), float("inf"), dtype=torch.float32),
        ],
    )
    def test_invalid_inputs_raise_invalid_input_tensor_error(self, bad_tensor) -> None:
        extractor = DINOv2FeatureExtractor(
            model_cfg=ModelConfig(pretrained=False, device="cpu"),
            model_loader=lambda *_, **__: DummyDINOv2Model(),
        )
        with pytest.raises(InvalidInputTensorError):
            extractor.extract_features(bad_tensor)  # type: ignore[arg-type]

    def test_missing_timm_raises_clear_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        real_import = builtins.__import__

        def block_timm(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "timm":
                raise ImportError("No module named 'timm'")
            return real_import(name, globals, locals, fromlist, level)

        monkeypatch.setattr(builtins, "__import__", block_timm)
        extractor = DINOv2FeatureExtractor(model_cfg=ModelConfig(pretrained=False, device="cpu"))
        with pytest.raises(MissingDependencyError, match="timm"):
            extractor.load_model()

    def test_invalid_timm_model_name_raises(self) -> None:
        extractor = DINOv2FeatureExtractor(
            model_cfg=ModelConfig(model_name="nonexistent_dinov2_xyz", pretrained=False, device="cpu")
        )
        with pytest.raises(InvalidModelError, match="not recognized by timm"):
            extractor.load_model()

    def test_pretrained_load_failure_does_not_fallback_to_random_weights(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import timm

        def fail_create(*args, **kwargs):
            raise ConnectionError("Offline: weight download blocked")

        monkeypatch.setattr(timm, "create_model", fail_create)
        extractor = DINOv2FeatureExtractor(model_cfg=ModelConfig(pretrained=True, device="cpu"))
        with pytest.raises(ModelInitializationError, match="Offline: weight download blocked"):
            extractor.load_model()

    def test_unsupported_extraction_api_raises(self) -> None:
        extractor = DINOv2FeatureExtractor(
            model_cfg=ModelConfig(pretrained=False, device="cpu"),
            model_loader=lambda *_, **__: BrokenNoAPIModel(),
        )
        with pytest.raises(UnsupportedExtractionAPIError, match="forward_intermediates"):
            extractor.load_model()

    def test_layer_index_exceeding_blocks_raises(self) -> None:
        extractor = DINOv2FeatureExtractor(
            model_cfg=ModelConfig(feature_layers=(8, 99), pretrained=False, device="cpu"),
            model_loader=lambda *_, **__: DummyDINOv2Model(num_blocks=12),
        )
        with pytest.raises(InvalidModelError, match="exceed transformer depth"):
            extractor.load_model()

    def test_non_finite_feature_outputs_raise(self) -> None:
        class NaNModel(DummyDINOv2Model):
            def forward_intermediates(self, x, indices, **kwargs):
                return [torch.full((x.shape[0], 576, 384), float("nan")) for _ in indices]

        extractor = DINOv2FeatureExtractor(
            model_cfg=ModelConfig(pretrained=False, device="cpu"),
            model_loader=lambda *_, **__: NaNModel(),
        )
        with pytest.raises(DINOv2EngineError, match="Non-finite values"):
            extractor.extract_features(torch.zeros((1, 3, 336, 336), dtype=torch.float32))


class TestOfflineTimmIntegration:
    """Verify real timm vit_small_patch14_dinov2 architecture offline (pretrained=False)."""

    def test_real_timm_dinov2_s_architecture_with_preprocessed_image(self) -> None:
        synthetic_bgr = np.full((400, 480, 3), 120, dtype=np.uint8)
        prep = preprocess_image(synthetic_bgr)

        extractor = DINOv2FeatureExtractor(
            model_cfg=ModelConfig(
                model_name="vit_small_patch14_dinov2",
                pretrained=False,  # Strictly offline: zero weight downloads
                device="auto",
            )
        )
        result = extractor.extract_features(prep.tensor)

        assert set(result.layer_features.keys()) == {8, 11}
        for idx in (8, 11):
            feat = result.layer_features[idx]
            assert feat.shape == (1, 576, 384)
            assert feat.dtype == torch.float32
            assert feat.requires_grad is False
            assert torch.isfinite(feat).all()
