"""Normal feature memory bank module for The Toy Factory Saboteur.

Builds, bounds, inspects, and persists L2-normalized patch embedding banks
separately per transformer block (blocks 8 and 11 by default) with deterministic
frame-level calibration holdout splitting, balanced per-frame sampling, and
generation-based atomic persistence with SHA-256 verification.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import uuid

import numpy as np
import torch
import torch.nn.functional as F

from config import CONFIG, ModelConfig, ScoringConfig
from engine_dinov2 import FeatureExtractionResult


MEMORY_BANK_SCHEMA_VERSION = "1.0"
MANIFEST_FILENAME = "CURRENT"
GENERATIONS_DIRNAME = "generations"
VECTORS_FILENAME = "vectors.npz"
METADATA_FILENAME = "metadata.json"
_ZERO_NORM_EPS = 1e-12


class MemoryBankError(RuntimeError):
    """Base exception for normal feature memory bank operations."""


class InvalidFeatureResultError(MemoryBankError, ValueError):
    """Raised when feature extraction outputs are malformed, mismatched, or non-finite."""


class InsufficientEnrollmentDataError(MemoryBankError, ValueError):
    """Raised when enrolled frames or holdout settings cannot form a valid split/bank."""


class MemoryBankPersistenceError(MemoryBankError, OSError):
    """Raised when saving or loading a memory bank fails or data is corrupted."""


class IncompatibleMemoryBankError(MemoryBankError, ValueError):
    """Raised when a loaded memory bank does not match the active model/schema configuration."""


@dataclass(frozen=True)
class EnrolledFrameSample:
    """Single enrolled normal frame paired with its extracted intermediate features."""

    sample_id: str
    features: FeatureExtractionResult


@dataclass(frozen=True)
class MemoryBankMetadata:
    """Serializable metadata describing a saved or in-memory normal feature bank."""

    schema_version: str
    model_name: str
    input_size: int
    patch_size: int
    patch_grid_size: Tuple[int, int]
    feature_layers: Tuple[int, ...]
    embed_dim: int
    num_training_frames: int
    num_holdout_frames: int
    vectors_per_layer: Dict[int, int]
    max_memory_bank_vectors_per_layer: int
    max_vectors_per_frame: int
    calibration_holdout_ratio: float
    random_seed: int
    created_at: str
    generation_id: Optional[str] = None
    vectors_sha256: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert metadata into a JSON-serializable dictionary."""
        return {
            "schema_version": self.schema_version,
            "generation_id": self.generation_id,
            "vectors_sha256": self.vectors_sha256,
            "model_name": self.model_name,
            "input_size": self.input_size,
            "patch_size": self.patch_size,
            "patch_grid_size": list(self.patch_grid_size),
            "feature_layers": list(self.feature_layers),
            "embed_dim": self.embed_dim,
            "num_training_frames": self.num_training_frames,
            "num_holdout_frames": self.num_holdout_frames,
            "vectors_per_layer": {str(k): int(v) for k, v in self.vectors_per_layer.items()},
            "max_memory_bank_vectors_per_layer": self.max_memory_bank_vectors_per_layer,
            "max_vectors_per_frame": self.max_vectors_per_frame,
            "calibration_holdout_ratio": self.calibration_holdout_ratio,
            "random_seed": self.random_seed,
            "created_at": self.created_at,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "MemoryBankMetadata":
        """Parse and validate metadata loaded from JSON."""
        if not isinstance(data, dict):
            raise MemoryBankPersistenceError("Metadata JSON must decode to an object.")

        required_keys = {
            "schema_version",
            "generation_id",
            "vectors_sha256",
            "model_name",
            "input_size",
            "patch_size",
            "patch_grid_size",
            "feature_layers",
            "embed_dim",
            "num_training_frames",
            "num_holdout_frames",
            "vectors_per_layer",
            "max_memory_bank_vectors_per_layer",
            "max_vectors_per_frame",
            "calibration_holdout_ratio",
            "random_seed",
            "created_at",
        }
        missing = required_keys - set(data.keys())
        if missing:
            raise MemoryBankPersistenceError(
                f"Corrupt memory bank metadata: missing keys {sorted(missing)}."
            )

        schema_version = str(data["schema_version"])
        if schema_version != MEMORY_BANK_SCHEMA_VERSION:
            raise IncompatibleMemoryBankError(
                f"Unsupported memory bank schema version '{schema_version}'; "
                f"expected '{MEMORY_BANK_SCHEMA_VERSION}'."
            )

        generation_id = data["generation_id"]
        if not isinstance(generation_id, str) or not _is_safe_generation_id(generation_id):
            raise MemoryBankPersistenceError(
                f"Invalid or missing generation_id in metadata: {generation_id!r}."
            )

        vectors_sha256 = data["vectors_sha256"]
        if not isinstance(vectors_sha256, str) or not _is_valid_sha256(vectors_sha256):
            raise MemoryBankPersistenceError(
                f"Invalid or missing vectors_sha256 in metadata: {vectors_sha256!r}."
            )

        try:
            grid = tuple(int(v) for v in data["patch_grid_size"])
            if len(grid) != 2 or grid[0] <= 0 or grid[1] <= 0:
                raise ValueError("patch_grid_size must contain two positive integers.")
            layers = tuple(int(v) for v in data["feature_layers"])
            if not layers:
                raise ValueError("feature_layers cannot be empty.")
            vectors_per_layer = {int(k): int(v) for k, v in data["vectors_per_layer"].items()}
            return cls(
                schema_version=schema_version,
                generation_id=generation_id,
                vectors_sha256=vectors_sha256.lower(),
                model_name=str(data["model_name"]),
                input_size=int(data["input_size"]),
                patch_size=int(data["patch_size"]),
                patch_grid_size=(grid[0], grid[1]),
                feature_layers=layers,
                embed_dim=int(data["embed_dim"]),
                num_training_frames=int(data["num_training_frames"]),
                num_holdout_frames=int(data["num_holdout_frames"]),
                vectors_per_layer=vectors_per_layer,
                max_memory_bank_vectors_per_layer=int(data["max_memory_bank_vectors_per_layer"]),
                max_vectors_per_frame=int(data["max_vectors_per_frame"]),
                calibration_holdout_ratio=float(data["calibration_holdout_ratio"]),
                random_seed=int(data["random_seed"]),
                created_at=str(data["created_at"]),
            )
        except IncompatibleMemoryBankError:
            raise
        except (TypeError, ValueError, KeyError) as exc:
            raise MemoryBankPersistenceError(f"Invalid memory bank metadata values: {exc}") from exc


@dataclass(frozen=True)
class MemoryBankMemoryStats:
    """Memory footprint and vector count report for a NormalMemoryBank."""

    vectors_per_layer: Dict[int, int]
    total_vectors: int
    embed_dim: int
    dtype: str
    bytes_per_layer: Dict[int, int]
    total_bytes: int
    total_megabytes: float


def _is_safe_generation_id(generation_id: str) -> bool:
    """Validate a generation directory name contains no path separators or traversal."""
    if not generation_id or generation_id in (".", ".."):
        return False
    return Path(generation_id).name == generation_id and "/" not in generation_id and "\\" not in generation_id


def _is_valid_sha256(digest: str) -> bool:
    """Return whether digest is a 64-character hexadecimal SHA-256 string."""
    if len(digest) != 64:
        return False
    try:
        int(digest, 16)
        return True
    except ValueError:
        return False


def _compute_file_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file using bounded streaming reads."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def _write_temp_file(target_path: Path, write_fn: Any) -> Path:
    """Write content to a flushed, fsynced temporary file next to target_path."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target_path.stem}_",
        suffix=f"{target_path.suffix}.tmp",
        dir=str(target_path.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            write_fn(handle)
            handle.flush()
            os.fsync(handle.fileno())
        return tmp_path
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _atomic_write_and_replace(target_path: Path, write_fn: Any) -> None:
    """Write target_path via a same-directory temporary file and atomic os.replace."""
    tmp_path: Optional[Path] = None
    try:
        tmp_path = _write_temp_file(target_path, write_fn)
        os.replace(tmp_path, target_path)
        tmp_path = None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _validate_normalized_bank_tensor(
    tensor: torch.Tensor,
    layer_idx: int,
    expected_count: int,
    expected_embed_dim: int,
) -> torch.Tensor:
    """Validate a loaded or constructed per-layer memory bank tensor."""
    if not isinstance(tensor, torch.Tensor) or tensor.ndim != 2:
        raise MemoryBankPersistenceError(
            f"Layer {layer_idx} bank must be a 2D tensor, got {type(tensor).__name__} "
            f"with shape {getattr(tensor, 'shape', None)}."
        )
    if tensor.dtype != torch.float32:
        raise MemoryBankPersistenceError(
            f"Layer {layer_idx} bank must have dtype float32, got {tensor.dtype}."
        )
    if tensor.shape != (expected_count, expected_embed_dim):
        raise MemoryBankPersistenceError(
            f"Layer {layer_idx} bank shape {tuple(tensor.shape)} does not match metadata "
            f"({expected_count}, {expected_embed_dim})."
        )
    if not torch.isfinite(tensor).all():
        raise MemoryBankPersistenceError(f"Layer {layer_idx} bank contains NaN or Inf values.")

    if expected_count > 0:
        norms = torch.linalg.vector_norm(tensor, ord=2, dim=-1)
        if not torch.allclose(norms, torch.ones_like(norms), atol=1e-3, rtol=1e-3):
            raise MemoryBankPersistenceError(
                f"Layer {layer_idx} bank vectors are not unit L2-normalized."
            )
    return tensor.detach().cpu()


class NormalMemoryBank:
    """Immutable container for L2-normalized normal patch embeddings separated by layer."""

    def __init__(
        self,
        layer_banks: Dict[int, torch.Tensor],
        metadata: MemoryBankMetadata,
    ) -> None:
        validated_banks: Dict[int, torch.Tensor] = {}
        for layer_idx in metadata.feature_layers:
            if layer_idx not in layer_banks:
                raise InvalidFeatureResultError(
                    f"Missing bank tensor for configured layer {layer_idx}."
                )
            expected_count = metadata.vectors_per_layer.get(layer_idx, -1)
            validated = _validate_normalized_bank_tensor(
                layer_banks[layer_idx],
                layer_idx=layer_idx,
                expected_count=expected_count,
                expected_embed_dim=metadata.embed_dim,
            )
            validated_banks[layer_idx] = validated

        extra_layers = set(layer_banks.keys()) - set(metadata.feature_layers)
        if extra_layers:
            raise InvalidFeatureResultError(
                f"Unexpected bank layers {sorted(extra_layers)} not listed in metadata."
            )

        self.layer_banks = validated_banks
        self.metadata = metadata

    @property
    def feature_layers(self) -> Tuple[int, ...]:
        """Return ordered transformer block indices stored in this bank."""
        return self.metadata.feature_layers

    @property
    def embed_dim(self) -> int:
        """Return embedding dimensionality of stored patch vectors."""
        return self.metadata.embed_dim

    def get_layer_bank(self, layer_idx: int) -> torch.Tensor:
        """Return the (N_l, embed_dim) float32 L2-normalized bank tensor for a layer."""
        if layer_idx not in self.layer_banks:
            raise KeyError(
                f"Layer {layer_idx} not present in memory bank (available: {list(self.layer_banks)})."
            )
        return self.layer_banks[layer_idx]

    def get_memory_stats(self) -> MemoryBankMemoryStats:
        """Inspect vector counts and estimated tensor memory footprint."""
        bytes_per_layer: Dict[int, int] = {}
        vectors_per_layer: Dict[int, int] = {}
        for layer_idx, tensor in self.layer_banks.items():
            vectors_per_layer[layer_idx] = int(tensor.shape[0])
            bytes_per_layer[layer_idx] = int(tensor.numel() * tensor.element_size())

        total_bytes = sum(bytes_per_layer.values())
        return MemoryBankMemoryStats(
            vectors_per_layer=vectors_per_layer,
            total_vectors=sum(vectors_per_layer.values()),
            embed_dim=self.metadata.embed_dim,
            dtype="float32",
            bytes_per_layer=bytes_per_layer,
            total_bytes=total_bytes,
            total_megabytes=total_bytes / (1024.0 * 1024.0),
        )

    def save(
        self,
        target: Union[str, Path] = CONFIG.memory_bank_dir / "default",
    ) -> Path:
        """Persist a new memory bank generation and atomically update the CURRENT manifest."""
        root_dir = Path(target)
        if root_dir.exists() and not root_dir.is_dir():
            raise MemoryBankPersistenceError(
                f"Memory bank target '{root_dir}' exists and is not a directory."
            )

        generation_id = (
            f"gen_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
        )
        generations_dir = root_dir / GENERATIONS_DIRNAME
        gen_dir = generations_dir / generation_id
        npz_path = gen_dir / VECTORS_FILENAME
        json_path = gen_dir / METADATA_FILENAME
        manifest_path = root_dir / MANIFEST_FILENAME

        arrays_to_save = {
            f"layer_{layer_idx}": tensor.cpu().numpy()
            for layer_idx, tensor in self.layer_banks.items()
        }

        try:
            gen_dir.mkdir(parents=True, exist_ok=False)
            _atomic_write_and_replace(
                npz_path,
                lambda handle: np.savez(handle, **arrays_to_save),
            )
            vectors_sha256 = _compute_file_sha256(npz_path)
            committed_metadata = replace(
                self.metadata,
                generation_id=generation_id,
                vectors_sha256=vectors_sha256,
            )
            metadata_bytes = json.dumps(committed_metadata.to_dict(), indent=2).encode("utf-8")
            _atomic_write_and_replace(
                json_path,
                lambda handle: handle.write(metadata_bytes),
            )

            # Validate the newly written generation directory before committing CURRENT.
            self._load_generation_dir(
                gen_dir=gen_dir,
                expected_generation_id=generation_id,
                expected_model_cfg=None,
                expected_embed_dim=None,
            )

            manifest_bytes = json.dumps(
                {
                    "schema_version": MEMORY_BANK_SCHEMA_VERSION,
                    "generation_id": generation_id,
                },
                indent=2,
            ).encode("utf-8")
            _atomic_write_and_replace(
                manifest_path,
                lambda handle: handle.write(manifest_bytes),
            )
        except MemoryBankError:
            shutil.rmtree(gen_dir, ignore_errors=True)
            raise
        except Exception as exc:
            shutil.rmtree(gen_dir, ignore_errors=True)
            raise MemoryBankPersistenceError(
                f"Failed to save memory bank to '{root_dir}': {exc}"
            ) from exc

        self.metadata = committed_metadata
        return root_dir

    @classmethod
    def _read_manifest_generation_id(cls, root_dir: Path) -> str:
        """Read and validate the active generation identifier from CURRENT."""
        manifest_path = root_dir / MANIFEST_FILENAME
        if not manifest_path.exists() or not manifest_path.is_file():
            raise MemoryBankPersistenceError(
                f"Active manifest '{manifest_path}' not found."
            )
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise MemoryBankPersistenceError(
                f"Failed to read active manifest '{manifest_path}': {exc}"
            ) from exc

        if not isinstance(manifest, dict):
            raise MemoryBankPersistenceError("Active manifest CURRENT must decode to a JSON object.")

        schema_version = str(manifest.get("schema_version", ""))
        if schema_version != MEMORY_BANK_SCHEMA_VERSION:
            raise IncompatibleMemoryBankError(
                f"Unsupported manifest schema version '{schema_version}'; "
                f"expected '{MEMORY_BANK_SCHEMA_VERSION}'."
            )

        generation_id = manifest.get("generation_id")
        if not isinstance(generation_id, str) or not _is_safe_generation_id(generation_id):
            raise MemoryBankPersistenceError(
                f"Invalid generation_id in CURRENT manifest: {generation_id!r}."
            )
        return generation_id

    @classmethod
    def _load_generation_dir(
        cls,
        gen_dir: Path,
        expected_generation_id: str,
        expected_model_cfg: Optional[ModelConfig],
        expected_embed_dim: Optional[int],
    ) -> "NormalMemoryBank":
        """Load and verify vectors.npz + metadata.json for a specific generation."""
        if not gen_dir.exists() or not gen_dir.is_dir():
            raise MemoryBankPersistenceError(
                f"Memory bank generation directory not found: '{gen_dir}'."
            )

        npz_path = gen_dir / VECTORS_FILENAME
        json_path = gen_dir / METADATA_FILENAME
        if not npz_path.exists() or not npz_path.is_file():
            raise MemoryBankPersistenceError(
                f"Incomplete memory bank generation '{expected_generation_id}': missing '{VECTORS_FILENAME}'."
            )
        if not json_path.exists() or not json_path.is_file():
            raise MemoryBankPersistenceError(
                f"Incomplete memory bank generation '{expected_generation_id}': missing '{METADATA_FILENAME}'."
            )

        try:
            raw_meta = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise MemoryBankPersistenceError(
                f"Failed to read memory bank metadata '{json_path}': {exc}"
            ) from exc

        metadata = MemoryBankMetadata.from_dict(raw_meta)
        if metadata.generation_id != expected_generation_id:
            raise MemoryBankPersistenceError(
                f"Generation mismatch: manifest expects '{expected_generation_id}', "
                f"metadata records '{metadata.generation_id}'."
            )

        actual_sha256 = _compute_file_sha256(npz_path)
        if actual_sha256 != metadata.vectors_sha256:
            raise MemoryBankPersistenceError(
                f"SHA-256 checksum mismatch for '{npz_path}': "
                f"expected '{metadata.vectors_sha256}', got '{actual_sha256}'."
            )

        if expected_model_cfg is not None:
            cls._validate_compatibility(metadata, expected_model_cfg, expected_embed_dim)
        elif expected_embed_dim is not None and metadata.embed_dim != expected_embed_dim:
            raise IncompatibleMemoryBankError(
                f"Memory bank embed_dim ({metadata.embed_dim}) != expected ({expected_embed_dim})."
            )

        try:
            with np.load(npz_path, allow_pickle=False) as archive:
                loaded_banks: Dict[int, torch.Tensor] = {}
                for layer_idx in metadata.feature_layers:
                    key = f"layer_{layer_idx}"
                    if key not in archive:
                        raise MemoryBankPersistenceError(
                            f"Corrupt memory bank '{npz_path}': missing array '{key}'."
                        )
                    arr = archive[key]
                    if arr.dtype != np.float32:
                        raise MemoryBankPersistenceError(
                            f"Layer {layer_idx} array dtype {arr.dtype} != float32."
                        )
                    loaded_banks[layer_idx] = torch.from_numpy(np.ascontiguousarray(arr))
        except MemoryBankError:
            raise
        except Exception as exc:
            raise MemoryBankPersistenceError(
                f"Failed to load memory bank vectors from '{npz_path}': {exc}"
            ) from exc

        return cls(layer_banks=loaded_banks, metadata=metadata)

    @classmethod
    def load(
        cls,
        target: Union[str, Path] = CONFIG.memory_bank_dir / "default",
        expected_model_cfg: Optional[ModelConfig] = None,
        expected_embed_dim: Optional[int] = None,
    ) -> "NormalMemoryBank":
        """Load and validate the active memory bank generation without unsafe pickle loading."""
        root_dir = Path(target)
        if not root_dir.exists() or not root_dir.is_dir():
            raise MemoryBankPersistenceError(
                f"Memory bank directory not found: '{root_dir}'."
            )

        generation_id = cls._read_manifest_generation_id(root_dir)
        gen_dir = root_dir / GENERATIONS_DIRNAME / generation_id
        return cls._load_generation_dir(
            gen_dir=gen_dir,
            expected_generation_id=generation_id,
            expected_model_cfg=expected_model_cfg,
            expected_embed_dim=expected_embed_dim,
        )

    @staticmethod
    def _validate_compatibility(
        metadata: MemoryBankMetadata,
        model_cfg: ModelConfig,
        expected_embed_dim: Optional[int],
    ) -> None:
        """Verify loaded bank metadata matches the active ModelConfig."""
        expected_grid_side = model_cfg.input_size // model_cfg.patch_size
        expected_grid = (expected_grid_side, expected_grid_side)
        if metadata.model_name != model_cfg.model_name:
            raise IncompatibleMemoryBankError(
                f"Incompatible model_name: bank has '{metadata.model_name}', "
                f"active config expects '{model_cfg.model_name}'."
            )
        if metadata.input_size != model_cfg.input_size or metadata.patch_size != model_cfg.patch_size:
            raise IncompatibleMemoryBankError(
                f"Incompatible resolution/patch size: bank has {metadata.input_size}/"
                f"{metadata.patch_size}, expected {model_cfg.input_size}/{model_cfg.patch_size}."
            )
        if metadata.patch_grid_size != expected_grid:
            raise IncompatibleMemoryBankError(
                f"Incompatible patch_grid_size: bank has {metadata.patch_grid_size}, "
                f"expected {expected_grid}."
            )
        if metadata.feature_layers != tuple(model_cfg.feature_layers):
            raise IncompatibleMemoryBankError(
                f"Incompatible feature_layers: bank has {metadata.feature_layers}, "
                f"expected {tuple(model_cfg.feature_layers)}."
            )
        if expected_embed_dim is not None and metadata.embed_dim != expected_embed_dim:
            raise IncompatibleMemoryBankError(
                f"Incompatible embed_dim: bank has {metadata.embed_dim}, expected {expected_embed_dim}."
            )


@dataclass(frozen=True)
class MemoryBankBuildResult:
    """Outputs of MemoryBankBuilder.build(): the trained bank and disjoint holdout samples."""

    memory_bank: NormalMemoryBank
    training_sample_ids: Tuple[str, ...]
    holdout_samples: Tuple[EnrolledFrameSample, ...]

    @property
    def holdout_sample_ids(self) -> Tuple[str, ...]:
        """Return ordered sample identifiers reserved for calibration."""
        return tuple(sample.sample_id for sample in self.holdout_samples)


SampleInput = Union[
    EnrolledFrameSample,
    Tuple[str, FeatureExtractionResult],
    FeatureExtractionResult,
]


class MemoryBankBuilder:
    """Builds bounded, L2-normalized, balanced normal memory banks from DINOv2-S features."""

    def __init__(
        self,
        model_cfg: ModelConfig = CONFIG.model,
        scoring_cfg: ScoringConfig = CONFIG.scoring,
    ) -> None:
        self.model_cfg = model_cfg
        self.scoring_cfg = scoring_cfg
        self._validate_configs(model_cfg, scoring_cfg)

        grid_side = model_cfg.input_size // model_cfg.patch_size
        self.expected_grid_size: Tuple[int, int] = (grid_side, grid_side)
        self.expected_num_patches: int = grid_side * grid_side

    @staticmethod
    def _validate_configs(model_cfg: ModelConfig, scoring_cfg: ScoringConfig) -> None:
        if model_cfg.input_size <= 0 or model_cfg.patch_size <= 0:
            raise InvalidFeatureResultError("input_size and patch_size must be positive.")
        if model_cfg.input_size % model_cfg.patch_size != 0:
            raise InvalidFeatureResultError("input_size must be divisible by patch_size.")
        if not model_cfg.feature_layers:
            raise InvalidFeatureResultError("ModelConfig.feature_layers cannot be empty.")
        if not (0.0 <= scoring_cfg.calibration_holdout_ratio < 1.0):
            raise InsufficientEnrollmentDataError(
                f"calibration_holdout_ratio must be in [0.0, 1.0), "
                f"got {scoring_cfg.calibration_holdout_ratio}."
            )
        if scoring_cfg.max_vectors_per_frame <= 0:
            raise InsufficientEnrollmentDataError(
                f"max_vectors_per_frame must be positive, got {scoring_cfg.max_vectors_per_frame}."
            )
        if scoring_cfg.max_memory_bank_vectors_per_layer <= 0:
            raise InsufficientEnrollmentDataError(
                "max_memory_bank_vectors_per_layer must be positive, "
                f"got {scoring_cfg.max_memory_bank_vectors_per_layer}."
            )

    def _validate_feature_result(
        self,
        result: FeatureExtractionResult,
        sample_id: str,
        expected_embed_dim: Optional[int],
    ) -> int:
        """Validate a single-frame FeatureExtractionResult without mutating tensors."""
        if not isinstance(result, FeatureExtractionResult):
            raise InvalidFeatureResultError(
                f"Sample '{sample_id}' must be FeatureExtractionResult, "
                f"got {type(result).__name__}."
            )
        if result.patch_grid_size != self.expected_grid_size:
            raise InvalidFeatureResultError(
                f"Sample '{sample_id}' patch_grid_size {result.patch_grid_size} != "
                f"expected {self.expected_grid_size}."
            )
        if result.num_patches != self.expected_num_patches:
            raise InvalidFeatureResultError(
                f"Sample '{sample_id}' num_patches {result.num_patches} != "
                f"expected {self.expected_num_patches}."
            )

        if result.embed_dim <= 0:
            raise InvalidFeatureResultError(
                f"Sample '{sample_id}' has invalid embed_dim {result.embed_dim}."
            )
        if expected_embed_dim is not None and result.embed_dim != expected_embed_dim:
            raise InvalidFeatureResultError(
                f"Sample '{sample_id}' embed_dim {result.embed_dim} != "
                f"expected {expected_embed_dim}."
            )
        embed_dim = result.embed_dim

        for layer_idx in self.model_cfg.feature_layers:
            if layer_idx not in result.layer_features:
                raise InvalidFeatureResultError(
                    f"Sample '{sample_id}' missing required feature layer {layer_idx}."
                )
            tensor = result.layer_features[layer_idx]
            if not isinstance(tensor, torch.Tensor) or tensor.ndim != 3:
                raise InvalidFeatureResultError(
                    f"Sample '{sample_id}' layer {layer_idx} must be 3D (B, N, C), "
                    f"got shape {getattr(tensor, 'shape', None)}."
                )
            if tensor.shape[0] < 1 or tensor.shape[1] != self.expected_num_patches:
                raise InvalidFeatureResultError(
                    f"Sample '{sample_id}' layer {layer_idx} has shape {tuple(tensor.shape)}, "
                    f"expected (B>=1, {self.expected_num_patches}, {embed_dim})."
                )
            if tensor.shape[2] != embed_dim:
                raise InvalidFeatureResultError(
                    f"Sample '{sample_id}' layer {layer_idx} tensor embed_dim {tensor.shape[2]} != "
                    f"FeatureExtractionResult.embed_dim {embed_dim}."
                )
            if not tensor.is_floating_point():
                raise InvalidFeatureResultError(
                    f"Sample '{sample_id}' layer {layer_idx} must be floating-point, got {tensor.dtype}."
                )
            if not torch.isfinite(tensor).all():
                raise InvalidFeatureResultError(
                    f"Sample '{sample_id}' layer {layer_idx} contains NaN or Inf values."
                )
            norms = torch.linalg.vector_norm(tensor, ord=2, dim=-1, dtype=torch.float32)
            if torch.any(norms <= _ZERO_NORM_EPS):
                raise InvalidFeatureResultError(
                    f"Sample '{sample_id}' layer {layer_idx} contains zero-norm patch vector(s)."
                )

        return embed_dim

    def _normalize_samples(
        self,
        samples: Sequence[SampleInput],
    ) -> Tuple[List[EnrolledFrameSample], int]:
        """Normalize input samples into validated per-frame EnrolledFrameSample objects."""
        if not samples:
            raise InsufficientEnrollmentDataError("Cannot build memory bank from empty sample list.")

        frames: List[EnrolledFrameSample] = []
        seen_ids = set()
        expected_embed_dim: Optional[int] = None

        for idx, item in enumerate(samples):
            if isinstance(item, EnrolledFrameSample):
                base_id, result = item.sample_id, item.features
            elif isinstance(item, tuple) and len(item) == 2:
                base_id, result = str(item[0]), item[1]
            elif isinstance(item, FeatureExtractionResult):
                base_id, result = f"frame_{idx:05d}", item
            else:
                raise InvalidFeatureResultError(
                    f"Unsupported sample entry at index {idx}: {type(item).__name__}."
                )

            expected_embed_dim = self._validate_feature_result(result, base_id, expected_embed_dim)
            first_layer = self.model_cfg.feature_layers[0]
            batch_size = result.layer_features[first_layer].shape[0]
            for layer_idx in self.model_cfg.feature_layers[1:]:
                if result.layer_features[layer_idx].shape[0] != batch_size:
                    raise InvalidFeatureResultError(
                        f"Sample '{base_id}' has inconsistent batch sizes across layers."
                    )

            if batch_size == 1:
                if base_id in seen_ids:
                    raise InvalidFeatureResultError(f"Duplicate sample_id '{base_id}' detected.")
                seen_ids.add(base_id)
                frames.append(EnrolledFrameSample(sample_id=base_id, features=result))
            else:
                # Split batched FeatureExtractionResult into per-frame views (zero copy).
                for b in range(batch_size):
                    frame_id = f"{base_id}#{b:04d}"
                    if frame_id in seen_ids:
                        raise InvalidFeatureResultError(f"Duplicate sample_id '{frame_id}' detected.")
                    seen_ids.add(frame_id)
                    per_frame_layers = {
                        layer_idx: result.layer_features[layer_idx][b : b + 1]
                        for layer_idx in self.model_cfg.feature_layers
                    }
                    per_frame_result = FeatureExtractionResult(
                        layer_features=per_frame_layers,
                        patch_grid_size=result.patch_grid_size,
                        embed_dim=result.embed_dim,
                        num_patches=result.num_patches,
                        output_format=result.output_format,
                        device=result.device,
                    )
                    frames.append(EnrolledFrameSample(sample_id=frame_id, features=per_frame_result))

        assert expected_embed_dim is not None
        return frames, expected_embed_dim

    def _split_frames(
        self,
        frames: List[EnrolledFrameSample],
    ) -> Tuple[List[EnrolledFrameSample], List[EnrolledFrameSample]]:
        """Deterministically split enrolled frames into disjoint training and holdout lists."""
        total = len(frames)
        ratio = self.scoring_cfg.calibration_holdout_ratio

        if ratio == 0.0:
            return frames, []

        if total < 2:
            raise InsufficientEnrollmentDataError(
                f"At least 2 enrolled frames are required when calibration_holdout_ratio={ratio} "
                f"(got {total})."
            )

        holdout_count = max(1, int(round(total * ratio)))
        holdout_count = min(holdout_count, total - 1)

        gen = torch.Generator(device="cpu").manual_seed(self.scoring_cfg.memory_bank_random_seed)
        perm = torch.randperm(total, generator=gen).tolist()
        holdout_idx = perm[:holdout_count]
        train_idx = perm[holdout_count:]

        train_frames = [frames[i] for i in train_idx]
        holdout_frames = [frames[i] for i in holdout_idx]
        return train_frames, holdout_frames

    def _compute_per_frame_budgets(self, num_train_frames: int) -> List[int]:
        """Compute balanced, deterministic vector budgets per training frame."""
        per_frame_cap = min(self.expected_num_patches, self.scoring_cfg.max_vectors_per_frame)
        global_cap = self.scoring_cfg.max_memory_bank_vectors_per_layer
        total_candidate = num_train_frames * per_frame_cap

        if total_candidate <= global_cap:
            return [per_frame_cap] * num_train_frames

        base = global_cap // num_train_frames
        remainder = global_cap % num_train_frames
        budgets = [base] * num_train_frames
        if remainder > 0:
            gen = torch.Generator(device="cpu").manual_seed(self.scoring_cfg.memory_bank_random_seed)
            extra_frames = torch.randperm(num_train_frames, generator=gen)[:remainder].tolist()
            for idx in extra_frames:
                budgets[idx] += 1
        return budgets

    def _build_layer_bank(
        self,
        train_frames: List[EnrolledFrameSample],
        budgets: List[int],
        layer_idx: int,
        embed_dim: int,
    ) -> torch.Tensor:
        """Sample and L2-normalize patch vectors for one layer incrementally into a bounded tensor."""
        total_vectors = sum(budgets)
        bank = torch.empty((total_vectors, embed_dim), dtype=torch.float32, device="cpu")
        if total_vectors == 0:
            return bank

        # Layer-specific deterministic seed keeps layer sampling reproducible and independent.
        gen = torch.Generator(device="cpu").manual_seed(
            self.scoring_cfg.memory_bank_random_seed + int(layer_idx)
        )
        offset = 0
        for frame, count in zip(train_frames, budgets):
            if count <= 0:
                continue
            raw_patches = frame.features.layer_features[layer_idx].squeeze(0)
            if count < self.expected_num_patches:
                indices = torch.randperm(self.expected_num_patches, generator=gen)[:count]
                selected = raw_patches[indices]
            else:
                selected = raw_patches

            selected_f32 = selected.to(device="cpu", dtype=torch.float32)
            bank[offset : offset + count].copy_(F.normalize(selected_f32, p=2, dim=-1))
            offset += count

        return bank

    def build(self, samples: Sequence[SampleInput]) -> MemoryBankBuildResult:
        """Build separate per-layer normal memory banks and reserve holdout calibration frames."""
        frames, embed_dim = self._normalize_samples(samples)
        train_frames, holdout_frames = self._split_frames(frames)
        budgets = self._compute_per_frame_budgets(len(train_frames))

        layer_banks: Dict[int, torch.Tensor] = {}
        vectors_per_layer: Dict[int, int] = {}
        for layer_idx in self.model_cfg.feature_layers:
            layer_tensor = self._build_layer_bank(train_frames, budgets, layer_idx, embed_dim)
            layer_banks[layer_idx] = layer_tensor
            vectors_per_layer[layer_idx] = int(layer_tensor.shape[0])

        metadata = MemoryBankMetadata(
            schema_version=MEMORY_BANK_SCHEMA_VERSION,
            model_name=self.model_cfg.model_name,
            input_size=self.model_cfg.input_size,
            patch_size=self.model_cfg.patch_size,
            patch_grid_size=self.expected_grid_size,
            feature_layers=tuple(self.model_cfg.feature_layers),
            embed_dim=embed_dim,
            num_training_frames=len(train_frames),
            num_holdout_frames=len(holdout_frames),
            vectors_per_layer=vectors_per_layer,
            max_memory_bank_vectors_per_layer=self.scoring_cfg.max_memory_bank_vectors_per_layer,
            max_vectors_per_frame=self.scoring_cfg.max_vectors_per_frame,
            calibration_holdout_ratio=self.scoring_cfg.calibration_holdout_ratio,
            random_seed=self.scoring_cfg.memory_bank_random_seed,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        bank = NormalMemoryBank(layer_banks=layer_banks, metadata=metadata)
        return MemoryBankBuildResult(
            memory_bank=bank,
            training_sample_ids=tuple(f.sample_id for f in train_frames),
            holdout_samples=tuple(holdout_frames),
        )


def compute_cls_centroid(cls_tokens: Sequence[torch.Tensor]) -> torch.Tensor:
    """Compute the L2-normalized [CLS] centroid across enrolled normal frames."""
    if not cls_tokens:
        raise InsufficientEnrollmentDataError("Cannot compute [CLS] centroid from empty token list.")
    stacked = torch.stack([t.reshape(-1).float().cpu() for t in cls_tokens], dim=0)
    stacked = F.normalize(stacked, p=2, dim=-1)
    centroid = stacked.mean(dim=0)
    return F.normalize(centroid, p=2, dim=-1)


def filter_cls_outliers(
    cls_tokens: Sequence[torch.Tensor],
    min_sigma: float = 0.02,
    z_thresh: float = 4.0,
) -> Tuple[List[int], List[int]]:
    """Return (kept_indices, dropped_indices) by robust MAD distance from median [CLS]."""
    if not cls_tokens:
        return [], []
    stacked = torch.stack([t.reshape(-1).float().cpu() for t in cls_tokens], dim=0)
    stacked = F.normalize(stacked, p=2, dim=-1)
    median_vec = F.normalize(stacked.median(dim=0).values, p=2, dim=-1)
    sims = torch.mv(stacked, median_vec).numpy()
    med_sim = float(np.median(sims))
    mad = float(np.median(np.abs(sims - med_sim)))
    sigma = max(float(min_sigma), 1.4826 * mad)
    cutoff = med_sim - float(z_thresh) * sigma
    kept = [i for i, s in enumerate(sims) if float(s) >= cutoff]
    dropped = [i for i, s in enumerate(sims) if float(s) < cutoff]
    return kept, dropped


def augment_frame_rotations(
    image_bgr: np.ndarray,
    rot_steps: int = 8,
) -> List[np.ndarray]:
    """Apply circular crop and generate rot_steps evenly spaced rotations (0..360 deg)."""
    import cv2
    from preprocess import apply_circular_crop

    cropped, _ = apply_circular_crop(image_bgr)
    steps = max(1, int(rot_steps))
    h, w = cropped.shape[:2]
    center = (w / 2.0, h / 2.0)
    border_px = np.concatenate(
        [cropped[0, :, :], cropped[h - 1, :, :], cropped[:, 0, :], cropped[:, w - 1, :]], axis=0
    )
    fill = tuple(int(v) for v in np.median(border_px, axis=0))

    rotated: List[np.ndarray] = []
    for k in range(steps):
        angle = (360.0 * k) / float(steps)
        if k == 0:
            rotated.append(cropped)
            continue
        mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        rot_img = cv2.warpAffine(
            cropped,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=fill,
        )
        rotated.append(rot_img)
    return rotated
