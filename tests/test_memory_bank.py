"""Tests for normal feature memory bank construction, sampling, holdout, and persistence."""

import json
from pathlib import Path
from typing import Dict

import numpy as np
import pytest
import torch

from config import ModelConfig, ScoringConfig
from engine_dinov2 import FeatureExtractionResult
import memory_bank as mb
from memory_bank import (
    EnrolledFrameSample,
    GENERATIONS_DIRNAME,
    IncompatibleMemoryBankError,
    InsufficientEnrollmentDataError,
    InvalidFeatureResultError,
    MANIFEST_FILENAME,
    MEMORY_BANK_SCHEMA_VERSION,
    METADATA_FILENAME,
    MemoryBankBuilder,
    MemoryBankPersistenceError,
    NormalMemoryBank,
    VECTORS_FILENAME,
)


def _make_feature_result(
    batch_size: int = 1,
    num_patches: int = 576,
    embed_dim: int = 384,
    layers: tuple = (8, 11),
    fill_scale: float = 1.0,
    seed: int = 0,
) -> FeatureExtractionResult:
    """Create a synthetic unnormalized FeatureExtractionResult mimicking DINOv2-S output."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    grid_side = int(num_patches ** 0.5)
    layer_features: Dict[int, torch.Tensor] = {}
    for layer_idx in layers:
        # Unnormalized features with norms != 1.0 so L2 normalization is verified.
        tensor = (torch.randn((batch_size, num_patches, embed_dim), generator=gen) + 2.0) * (
            fill_scale * (layer_idx + 1)
        )
        layer_features[layer_idx] = tensor

    return FeatureExtractionResult(
        layer_features=layer_features,
        patch_grid_size=(grid_side, grid_side),
        embed_dim=embed_dim,
        num_patches=num_patches,
        output_format="NLC",
        device=torch.device("cpu"),
    )


def _active_generation_dir(root_dir: Path) -> Path:
    """Read the active generation directory path from CURRENT manifest."""
    manifest = json.loads((root_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    return root_dir / GENERATIONS_DIRNAME / manifest["generation_id"]


class TestMemoryBankBuildingAndNormalization:
    """Verify separate layer banks, L2 normalization, and non-mutation of source tensors."""

    def test_builds_separate_l2_normalized_banks_for_blocks_8_and_11(self) -> None:
        samples = [
            (f"normal_{i}", _make_feature_result(seed=100 + i))
            for i in range(5)
        ]
        # Snapshot one original tensor to confirm it is never mutated or L2-normalized in place.
        orig_snapshot = samples[0][1].layer_features[8].clone()

        scoring_cfg = ScoringConfig(
            calibration_holdout_ratio=0.2,
            max_vectors_per_frame=100,
            max_memory_bank_vectors_per_layer=2000,
            memory_bank_random_seed=42,
        )
        builder = MemoryBankBuilder(model_cfg=ModelConfig(), scoring_cfg=scoring_cfg)
        result = builder.build(samples)

        bank = result.memory_bank
        assert bank.feature_layers == (8, 11)
        assert bank.embed_dim == 384
        assert len(result.training_sample_ids) == 4
        assert len(result.holdout_samples) == 1
        assert torch.equal(samples[0][1].layer_features[8], orig_snapshot)

        for layer_idx in (8, 11):
            layer_tensor = bank.get_layer_bank(layer_idx)
            assert layer_tensor.shape == (400, 384)
            assert layer_tensor.dtype == torch.float32
            assert layer_tensor.device.type == "cpu"
            assert layer_tensor.requires_grad is False
            norms = torch.linalg.vector_norm(layer_tensor, ord=2, dim=-1)
            assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)

        # Verify layer 8 and layer 11 banks remain distinct and unconcatenated.
        assert not torch.equal(bank.get_layer_bank(8), bank.get_layer_bank(11))

    def test_accepts_batched_feature_extraction_result(self) -> None:
        batched = _make_feature_result(batch_size=5, seed=7)
        scoring_cfg = ScoringConfig(
            calibration_holdout_ratio=0.2,
            max_vectors_per_frame=50,
            max_memory_bank_vectors_per_layer=1000,
        )
        result = MemoryBankBuilder(scoring_cfg=scoring_cfg).build([batched])

        assert len(result.training_sample_ids) == 4
        assert len(result.holdout_samples) == 1
        assert result.memory_bank.get_layer_bank(8).shape == (200, 384)
        assert result.memory_bank.get_layer_bank(11).shape == (200, 384)


class TestBoundedBalancedSamplingAndHoldout:
    """Verify per-frame cap, global cap, balance, determinism, and disjoint holdout."""

    def test_enforces_per_frame_and_global_caps_with_balanced_contributions(self) -> None:
        # Encode each frame's index in channel 0..9 as a marker to verify per-frame counts.
        samples = []
        for frame_idx in range(10):
            layer_feats = {}
            for layer_idx in (8, 11):
                t = torch.zeros((1, 576, 384), dtype=torch.float32)
                t[:, :, frame_idx] = 1.0
                t[:, :, 20 + layer_idx] = 0.5
                layer_feats[layer_idx] = t
            feat_res = FeatureExtractionResult(
                layer_features=layer_feats,
                patch_grid_size=(24, 24),
                embed_dim=384,
                num_patches=576,
                output_format="NLC",
                device=torch.device("cpu"),
            )
            samples.append(EnrolledFrameSample(sample_id=f"f_{frame_idx}", features=feat_res))

        scoring_cfg = ScoringConfig(
            calibration_holdout_ratio=0.2,
            max_vectors_per_frame=40,
            max_memory_bank_vectors_per_layer=100,
            memory_bank_random_seed=42,
        )
        build_res = MemoryBankBuilder(scoring_cfg=scoring_cfg).build(samples)
        bank_8 = build_res.memory_bank.get_layer_bank(8)

        assert bank_8.shape == (100, 384)
        train_indices = [int(sid.split("_")[1]) for sid in build_res.training_sample_ids]
        holdout_indices = [int(sid.split("_")[1]) for sid in build_res.holdout_sample_ids]

        assert len(train_indices) == 8
        assert len(holdout_indices) == 2
        assert set(train_indices).isdisjoint(holdout_indices)

        for h_idx in holdout_indices:
            assert torch.all(bank_8[:, h_idx] == 0.0)

        counts = [int(torch.count_nonzero(bank_8[:, t_idx] > 0.0).item()) for t_idx in train_indices]
        assert sum(counts) == 100
        assert min(counts) == 12
        assert max(counts) == 13

    def test_handles_fewer_available_vectors_than_global_cap(self) -> None:
        samples = [(f"s_{i}", _make_feature_result(seed=i)) for i in range(3)]
        scoring_cfg = ScoringConfig(
            calibration_holdout_ratio=0.0,
            max_vectors_per_frame=64,
            max_memory_bank_vectors_per_layer=20000,
        )
        res = MemoryBankBuilder(scoring_cfg=scoring_cfg).build(samples)
        assert res.holdout_samples == ()
        assert res.memory_bank.get_layer_bank(8).shape == (192, 384)
        assert res.memory_bank.get_layer_bank(11).shape == (192, 384)

    def test_deterministic_sampling_for_same_seed(self) -> None:
        samples = [(f"s_{i}", _make_feature_result(seed=50 + i)) for i in range(6)]
        cfg_a = ScoringConfig(
            calibration_holdout_ratio=0.2,
            max_vectors_per_frame=32,
            max_memory_bank_vectors_per_layer=100,
            memory_bank_random_seed=123,
        )
        cfg_b = ScoringConfig(
            calibration_holdout_ratio=0.2,
            max_vectors_per_frame=32,
            max_memory_bank_vectors_per_layer=100,
            memory_bank_random_seed=999,
        )

        res1 = MemoryBankBuilder(scoring_cfg=cfg_a).build(samples)
        res2 = MemoryBankBuilder(scoring_cfg=cfg_a).build(samples)
        res3 = MemoryBankBuilder(scoring_cfg=cfg_b).build(samples)

        assert res1.training_sample_ids == res2.training_sample_ids
        assert res1.holdout_sample_ids == res2.holdout_sample_ids
        assert torch.equal(res1.memory_bank.get_layer_bank(8), res2.memory_bank.get_layer_bank(8))
        assert torch.equal(res1.memory_bank.get_layer_bank(11), res2.memory_bank.get_layer_bank(11))
        assert not torch.equal(res1.memory_bank.get_layer_bank(8), res3.memory_bank.get_layer_bank(8))


class TestValidationAndErrorHandling:
    """Verify rejection of invalid/non-finite/zero-norm/inconsistent inputs."""

    def test_empty_and_insufficient_frames_raise(self) -> None:
        builder = MemoryBankBuilder()
        with pytest.raises(InsufficientEnrollmentDataError, match="empty"):
            builder.build([])

        single = [("only_one", _make_feature_result(seed=1))]
        with pytest.raises(InsufficientEnrollmentDataError, match="At least 2"):
            builder.build(single)

    def test_invalid_holdout_ratio_raises(self) -> None:
        with pytest.raises(InsufficientEnrollmentDataError):
            MemoryBankBuilder(scoring_cfg=ScoringConfig(calibration_holdout_ratio=1.0))
        with pytest.raises(InsufficientEnrollmentDataError):
            MemoryBankBuilder(scoring_cfg=ScoringConfig(calibration_holdout_ratio=-0.1))

    def test_non_finite_and_malformed_features_raise(self) -> None:
        builder = MemoryBankBuilder(scoring_cfg=ScoringConfig(calibration_holdout_ratio=0.0))

        nan_res = _make_feature_result(seed=1)
        nan_res.layer_features[8][0, 0, 0] = float("nan")
        with pytest.raises(InvalidFeatureResultError, match="NaN or Inf"):
            builder.build([("bad_nan", nan_res)])

        wrong_shape = _make_feature_result(seed=2)
        wrong_shape.layer_features[11] = torch.zeros((1, 100, 384), dtype=torch.float32)
        with pytest.raises(InvalidFeatureResultError, match="expected"):
            builder.build([("bad_shape", wrong_shape)])

        missing_layer = FeatureExtractionResult(
            layer_features={8: torch.ones((1, 576, 384), dtype=torch.float32)},
            patch_grid_size=(24, 24),
            embed_dim=384,
            num_patches=576,
            output_format="NLC",
            device=torch.device("cpu"),
        )
        with pytest.raises(InvalidFeatureResultError, match="missing required feature layer 11"):
            builder.build([("missing_11", missing_layer)])

        dup_a = _make_feature_result(seed=3)
        dup_b = _make_feature_result(seed=4)
        with pytest.raises(InvalidFeatureResultError, match="Duplicate sample_id"):
            builder.build([("same_id", dup_a), ("same_id", dup_b)])

    def test_rejects_zero_norm_patch_vectors(self) -> None:
        builder = MemoryBankBuilder(scoring_cfg=ScoringConfig(calibration_holdout_ratio=0.0))
        zero_patch_res = _make_feature_result(seed=11)
        zero_patch_res.layer_features[11][0, 17, :] = 0.0

        with pytest.raises(InvalidFeatureResultError, match="zero-norm"):
            builder.build([("zero_patch", zero_patch_res)])

    def test_rejects_inconsistent_embed_dim_metadata(self) -> None:
        builder = MemoryBankBuilder(scoring_cfg=ScoringConfig(calibration_holdout_ratio=0.0))

        # Case 1: FeatureExtractionResult.embed_dim disagrees with actual tensor shape[2].
        mismatched_self = FeatureExtractionResult(
            layer_features={
                8: torch.ones((1, 576, 384), dtype=torch.float32),
                11: torch.ones((1, 576, 384), dtype=torch.float32),
            },
            patch_grid_size=(24, 24),
            embed_dim=768,
            num_patches=576,
            output_format="NLC",
            device=torch.device("cpu"),
        )
        with pytest.raises(InvalidFeatureResultError, match="tensor embed_dim 384 != FeatureExtractionResult.embed_dim 768"):
            builder.build([("bad_meta_dim", mismatched_self)])

        # Case 2: Second sample embed_dim disagrees with first sample embed_dim.
        sample_a = _make_feature_result(embed_dim=384, seed=1)
        sample_b = _make_feature_result(embed_dim=256, seed=2)
        with pytest.raises(InvalidFeatureResultError, match="embed_dim 256 != expected 384"):
            builder.build([("a", sample_a), ("b", sample_b)])


class TestPersistenceAndMemoryStats:
    """Verify generation-based atomic persistence, checksums, and memory inspection."""

    def test_save_and_load_round_trip_and_memory_stats(self, tmp_path: Path) -> None:
        samples = [(f"frame_{i}", _make_feature_result(seed=10 + i)) for i in range(5)]
        scoring_cfg = ScoringConfig(
            calibration_holdout_ratio=0.2,
            max_vectors_per_frame=50,
            max_memory_bank_vectors_per_layer=500,
        )
        build_res = MemoryBankBuilder(scoring_cfg=scoring_cfg).build(samples)
        bank = build_res.memory_bank

        stats = bank.get_memory_stats()
        assert stats.vectors_per_layer == {8: 200, 11: 200}
        assert stats.total_vectors == 400
        assert stats.embed_dim == 384
        assert stats.dtype == "float32"
        assert stats.total_bytes == 400 * 384 * 4
        assert stats.total_megabytes == pytest.approx((400 * 384 * 4) / (1024 * 1024))

        save_dir = tmp_path / "toy_bank"
        saved_at = bank.save(save_dir)
        assert saved_at == save_dir
        assert (save_dir / MANIFEST_FILENAME).exists()

        gen_dir = _active_generation_dir(save_dir)
        assert (gen_dir / VECTORS_FILENAME).exists()
        assert (gen_dir / METADATA_FILENAME).exists()
        assert bank.metadata.generation_id == gen_dir.name
        assert bank.metadata.vectors_sha256 is not None

        loaded = NormalMemoryBank.load(save_dir, expected_model_cfg=ModelConfig(), expected_embed_dim=384)
        assert loaded.metadata == bank.metadata
        assert loaded.metadata.schema_version == MEMORY_BANK_SCHEMA_VERSION
        assert torch.equal(loaded.get_layer_bank(8), bank.get_layer_bank(8))
        assert torch.equal(loaded.get_layer_bank(11), bank.get_layer_bank(11))

    def test_rejects_incompatible_model_or_corrupt_bank(self, tmp_path: Path) -> None:
        samples = [(f"f_{i}", _make_feature_result(seed=20 + i)) for i in range(4)]
        bank = MemoryBankBuilder(
            scoring_cfg=ScoringConfig(max_vectors_per_frame=16, max_memory_bank_vectors_per_layer=100)
        ).build(samples).memory_bank
        save_dir = tmp_path / "bank_compat"
        bank.save(save_dir)

        with pytest.raises(IncompatibleMemoryBankError, match="model_name"):
            NormalMemoryBank.load(
                save_dir,
                expected_model_cfg=ModelConfig(model_name="vit_base_patch14_dinov2"),
            )

        with pytest.raises(IncompatibleMemoryBankError, match="feature_layers"):
            NormalMemoryBank.load(
                save_dir,
                expected_model_cfg=ModelConfig(feature_layers=(7, 11)),
            )

        with pytest.raises(IncompatibleMemoryBankError, match="embed_dim"):
            NormalMemoryBank.load(save_dir, expected_embed_dim=768)

        gen_dir = _active_generation_dir(save_dir)
        meta_path = gen_dir / METADATA_FILENAME
        meta_dict = json.loads(meta_path.read_text(encoding="utf-8"))
        meta_dict["schema_version"] = "99.0"
        meta_path.write_text(json.dumps(meta_dict), encoding="utf-8")
        with pytest.raises(IncompatibleMemoryBankError, match="schema version"):
            NormalMemoryBank.load(save_dir)

    def test_rejects_sha256_checksum_mismatch_and_tampered_vectors(self, tmp_path: Path) -> None:
        samples = [(f"f_{i}", _make_feature_result(seed=30 + i)) for i in range(3)]
        bank = MemoryBankBuilder(
            scoring_cfg=ScoringConfig(max_vectors_per_frame=16)
        ).build(samples).memory_bank
        save_dir = tmp_path / "checksum_bank"
        bank.save(save_dir)

        gen_dir = _active_generation_dir(save_dir)
        npz_path = gen_dir / VECTORS_FILENAME
        with np.load(npz_path, allow_pickle=False) as archive:
            tampered = {k: archive[k] * 5.0 for k in archive.files}
        np.savez(npz_path, **tampered)

        with pytest.raises(MemoryBankPersistenceError, match="SHA-256 checksum mismatch"):
            NormalMemoryBank.load(save_dir)

    def test_rejects_generation_mismatch_and_missing_generation_files(self, tmp_path: Path) -> None:
        samples = [(f"f_{i}", _make_feature_result(seed=40 + i)) for i in range(3)]
        bank = MemoryBankBuilder(
            scoring_cfg=ScoringConfig(max_vectors_per_frame=16)
        ).build(samples).memory_bank
        save_dir = tmp_path / "gen_mismatch_bank"
        bank.save(save_dir)

        gen_dir = _active_generation_dir(save_dir)
        meta_path = gen_dir / METADATA_FILENAME
        orig_meta = meta_path.read_text(encoding="utf-8")
        meta_dict = json.loads(orig_meta)
        meta_dict["generation_id"] = "gen_wrong_id"
        meta_path.write_text(json.dumps(meta_dict), encoding="utf-8")

        with pytest.raises(MemoryBankPersistenceError, match="Generation mismatch"):
            NormalMemoryBank.load(save_dir)

        # Restore metadata and test missing vectors.npz
        meta_path.write_text(orig_meta, encoding="utf-8")
        npz_path = gen_dir / VECTORS_FILENAME
        npz_bytes = npz_path.read_bytes()
        npz_path.unlink()
        with pytest.raises(MemoryBankPersistenceError, match="missing 'vectors.npz'"):
            NormalMemoryBank.load(save_dir)

        # Restore vectors.npz and test missing metadata.json
        npz_path.write_bytes(npz_bytes)
        meta_path.unlink()
        with pytest.raises(MemoryBankPersistenceError, match="missing 'metadata.json'"):
            NormalMemoryBank.load(save_dir)

        # Missing CURRENT manifest
        (save_dir / MANIFEST_FILENAME).unlink()
        with pytest.raises(MemoryBankPersistenceError, match="CURRENT"):
            NormalMemoryBank.load(save_dir)

    def test_simulated_failure_before_manifest_replacement_preserves_previous_generation(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        samples_v1 = [(f"v1_{i}", _make_feature_result(seed=10 + i)) for i in range(3)]
        samples_v2 = [(f"v2_{i}", _make_feature_result(seed=90 + i)) for i in range(3)]
        cfg = ScoringConfig(max_vectors_per_frame=16, max_memory_bank_vectors_per_layer=100)

        bank_v1 = MemoryBankBuilder(scoring_cfg=cfg).build(samples_v1).memory_bank
        bank_v2 = MemoryBankBuilder(scoring_cfg=cfg).build(samples_v2).memory_bank

        save_dir = tmp_path / "atomic_gen_bank"
        bank_v1.save(save_dir)
        v1_gen_id = bank_v1.metadata.generation_id
        assert v1_gen_id is not None

        real_replace = mb.os.replace

        def fail_on_manifest_replace(src, dst):
            if Path(dst).name == MANIFEST_FILENAME:
                raise OSError("Simulated crash right before CURRENT manifest replacement")
            return real_replace(src, dst)

        monkeypatch.setattr(mb.os, "replace", fail_on_manifest_replace)

        with pytest.raises(MemoryBankPersistenceError, match="Simulated crash"):
            bank_v2.save(save_dir)

        # Only the committed v1 generation should remain, with no leaked tmp files or uncommitted gens.
        assert list((save_dir / GENERATIONS_DIRNAME).iterdir()) == [
            save_dir / GENERATIONS_DIRNAME / v1_gen_id
        ]
        assert list(save_dir.glob("*.tmp")) == []
        assert bank_v2.metadata.generation_id is None

        restored = NormalMemoryBank.load(save_dir)
        assert restored.metadata.generation_id == v1_gen_id
        assert torch.equal(restored.get_layer_bank(8), bank_v1.get_layer_bank(8))
        assert torch.equal(restored.get_layer_bank(11), bank_v1.get_layer_bank(11))
