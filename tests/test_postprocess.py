"""Unit tests for spatial anomaly maps, heatmaps, bounding boxes, severity, glare, and verdicts."""

import json
from typing import Dict

import numpy as np
import pytest
import torch

from config import ModelConfig, ScoringConfig
from engine_dinov2 import FeatureExtractionResult
from memory_bank import MemoryBankBuilder
from postprocess import (
    CalibratedThresholds,
    PostprocessError,
    build_heatmap_rgba_and_overlay,
    calibrate_thresholds,
    compute_patch_anomaly_map,
    decide_verdict,
    extract_anomaly_boxes,
    grade_severity,
    patch_scores_to_spatial_map,
    postprocess_anomaly,
    postprocess_from_patch_map,
    upsample_and_smooth_map,
)
from preprocess import GlareReport


def _make_glare_report(
    roi_shape: tuple = (360, 420),
    glare_mask: np.ndarray | None = None,
    glare_pct: float = 0.0,
    warn: bool = False,
    excessive: bool = False,
) -> GlareReport:
    if glare_mask is None:
        glare_mask = np.zeros(roi_shape, dtype=np.uint8)
    return GlareReport(
        glare_ratio=glare_pct / 100.0,
        glare_percentage=glare_pct,
        glare_warning=warn,
        excessive_glare=excessive,
        glare_mask=glare_mask,
    )


class TestSpatialMapAndHeatmap:
    """Verify spatial conversion, upsampling, smoothing, and heatmap overlays."""

    def test_converts_1d_and_2d_scores_and_rejects_invalid(self) -> None:
        scores_1d = torch.linspace(0.0, 1.0, steps=576)
        grid = patch_scores_to_spatial_map(scores_1d, (24, 24))
        assert grid.shape == (24, 24)
        assert grid.dtype == np.float32
        assert grid[0, 0] == pytest.approx(0.0, abs=1e-5)
        assert grid[23, 23] == pytest.approx(1.0, abs=1e-5)

        with pytest.raises(PostprocessError):
            patch_scores_to_spatial_map(np.zeros(100, dtype=np.float32), (24, 24))
        with pytest.raises(PostprocessError):
            patch_scores_to_spatial_map(np.full((24, 24), np.nan, dtype=np.float32), (24, 24))

    def test_upsampling_and_smoothing_preserve_small_localized_defect_peak(self) -> None:
        patch_map = np.full((24, 24), 0.05, dtype=np.float32)
        # Small 2x2 patch defect in center
        patch_map[11:13, 11:13] = 0.85

        roi_shape = (360, 420)
        upsampled = upsample_and_smooth_map(
            patch_map,
            roi_shape=roi_shape,
            blur_sigma=4.0,
        )
        assert upsampled.shape == roi_shape
        assert float(upsampled.min()) >= 0.0
        # Peak remains strong above background despite smoothing
        assert float(upsampled.max()) > 0.60

    def test_build_heatmap_rgba_and_overlay_respects_roi_and_glare(self) -> None:
        original = np.full((400, 480, 3), 80, dtype=np.uint8)
        roi_coords = (24, 20, 456, 380)  # 432x360 ROI
        upsampled_roi = np.full((360, 432), 0.4, dtype=np.float32)
        glare_mask = np.zeros((360, 432), dtype=np.uint8)
        glare_mask[10:40, 10:40] = 255

        heatmap_bgra, blended = build_heatmap_rgba_and_overlay(
            original_bgr=original,
            upsampled_roi_map=upsampled_roi,
            roi_coords=roi_coords,
            ood_threshold=0.8,
            overlay_alpha=0.5,
            glare_mask=glare_mask,
        )

        assert heatmap_bgra.shape == (400, 480, 4)
        assert blended.shape == (400, 480, 3)
        # Outside ROI is completely transparent in heatmap_bgra
        assert int(heatmap_bgra[:20, :, 3].max()) == 0
        # Glare-masked region inside ROI is transparent in heatmap_bgra
        assert int(heatmap_bgra[20 + 10 : 20 + 40, 24 + 10 : 24 + 40, 3].max()) == 0
        # Non-glare ROI pixels have non-zero overlay alpha
        assert int(heatmap_bgra[200, 200, 3]) > 0


class TestBoundingBoxesAndAreaFiltering:
    """Verify connected components, ROI-to-original mapping, and min_defect_area_px."""

    def test_extracts_multiple_boxes_and_filters_tiny_noise(self) -> None:
        thresholds = CalibratedThresholds(0.10, 0.15, 0.25, num_holdout_samples=3)
        upsampled = np.full((300, 300), 0.04, dtype=np.float32)
        # Two valid defect regions (>= 150 px)
        upsampled[30:60, 40:80] = 0.55   # 30x40 = 1200 px
        upsampled[180:200, 180:200] = 0.35  # 20x20 = 400 px
        # Tiny 5x5 noise (< 150 px) should be filtered out
        upsampled[10:15, 10:15] = 0.60

        boxes, total_area = extract_anomaly_boxes(
            upsampled_roi_map=upsampled,
            verdict="REJECT",
            image_score=0.50,
            thresholds=thresholds,
            roi_coords=(25, 15, 325, 315),
            min_defect_area_px=150,
        )

        assert len(boxes) == 2
        assert total_area == 1600
        # Sorted by peak score descending and offset by roi_coords (25, 15)
        assert boxes[0].x == 25 + 40
        assert boxes[0].y == 15 + 30
        assert boxes[0].w == 40
        assert boxes[0].h == 30
        assert boxes[1].x == 25 + 180
        assert boxes[1].y == 15 + 180


class TestVerdictsSeverityAndGlareSeparation:
    """Verify localized REJECT vs global OOD, severity grading, and glare independence."""

    def test_localized_high_anomaly_is_reject_not_ood(self) -> None:
        thresholds = CalibratedThresholds(
            normal_reference_score=0.10,
            reject_threshold=0.135,
            ood_threshold=0.225,
            num_holdout_samples=4,
        )
        # 90% of patches are normal (0.05), 10% have severe localized defect (0.80 > ood_threshold).
        patch_map = np.full((24, 24), 0.05, dtype=np.float32)
        patch_map[8:14, 8:14] = 0.80
        top5_score = 0.80

        result, _ = postprocess_from_patch_map(
            patch_map=patch_map,
            image_score=top5_score,
            thresholds=thresholds,
            roi_coords=(20, 20, 380, 380),
            roi_shape=(360, 360),
            glare=_make_glare_report((360, 360)),
            scoring_cfg=ScoringConfig(min_defect_area_px=150),
        )

        assert result.verdict == "REJECT"
        assert result.severity == "HIGH"
        assert len(result.bounding_boxes) >= 1
        assert result.bounding_boxes[0].label == "Defect"

    def test_global_distribution_shift_is_ood(self) -> None:
        thresholds = CalibratedThresholds(
            normal_reference_score=0.10,
            reject_threshold=0.135,
            ood_threshold=0.225,
            num_holdout_samples=4,
        )
        # Entire frame differs globally from normal bank
        patch_map = np.full((24, 24), 0.45, dtype=np.float32)

        result, _ = postprocess_from_patch_map(
            patch_map=patch_map,
            image_score=0.45,
            thresholds=thresholds,
            roi_coords=(0, 0, 336, 336),
            roi_shape=(336, 336),
            glare=_make_glare_report((336, 336)),
        )

        assert result.verdict == "OOD"
        assert result.severity == "CRITICAL"

    def test_excessive_glare_is_flagged_without_false_defect_verdict(self) -> None:
        thresholds = CalibratedThresholds(0.10, 0.135, 0.225, num_holdout_samples=4)

        # Construct a bank from unit vectors along axis 0
        normal_feat = FeatureExtractionResult(
            layer_features={
                8: torch.nn.functional.one_hot(torch.zeros((1, 576), dtype=torch.long), 384).float(),
                11: torch.nn.functional.one_hot(torch.zeros((1, 576), dtype=torch.long), 384).float(),
            },
            patch_grid_size=(24, 24),
            embed_dim=384,
            num_patches=576,
            output_format="NLC",
            device=torch.device("cpu"),
        )
        builder = MemoryBankBuilder(
            model_cfg=ModelConfig(),
            scoring_cfg=ScoringConfig(calibration_holdout_ratio=0.0, max_vectors_per_frame=64),
        )
        bank = builder.build([("n0", normal_feat), ("n1", normal_feat)]).memory_bank

        # Corrupt features ONLY inside a 20% glare region; rest of toy matches normal bank.
        glare_corrupted = FeatureExtractionResult(
            layer_features={
                8: normal_feat.layer_features[8].clone(),
                11: normal_feat.layer_features[11].clone(),
            },
            patch_grid_size=(24, 24),
            embed_dim=384,
            num_patches=576,
            output_format="NLC",
            device=torch.device("cpu"),
        )
        # First 5 rows of 24x24 grid (~21% of patches) altered by specular glare
        for layer_idx in (8, 11):
            glare_corrupted.layer_features[layer_idx][0, :120, 0] = 0.0
            glare_corrupted.layer_features[layer_idx][0, :120, 1] = 1.0

        roi_h, roi_w = 240, 240
        glare_mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
        glare_mask[:50, :] = 255  # covers top ~21% matching top 5 patch rows
        glare_report = _make_glare_report(
            roi_shape=(roi_h, roi_w),
            glare_mask=glare_mask,
            glare_pct=20.8,
            warn=True,
            excessive=True,
        )

        result = postprocess_anomaly(
            features=glare_corrupted,
            memory_bank=bank,
            thresholds=thresholds,
            roi_coords=(10, 10, 250, 250),
            roi_shape=(roi_h, roi_w),
            glare=glare_report,
        )

        assert result.verdict == "PASS"
        assert result.severity == "NONE"
        assert result.glare_warning is True
        assert result.excessive_glare is True
        assert result.glare_status == "EXCESSIVE_GLARE"
        assert result.bounding_boxes == ()

        # Verify full JSON serializability
        serialized = json.dumps(result.to_dict())
        assert isinstance(serialized, str)

    def test_severity_grading_scales_with_intensity_and_area(self) -> None:
        thresholds = CalibratedThresholds(0.10, 0.20, 0.40, num_holdout_samples=3)
        assert grade_severity("PASS", 0.15, thresholds, 0.0) == "NONE"
        assert grade_severity("REJECT", 0.22, thresholds, 0.01) == "LOW"
        assert grade_severity("REJECT", 0.28, thresholds, 0.06) == "MEDIUM"
        assert grade_severity("REJECT", 0.38, thresholds, 0.20) == "HIGH"
        assert grade_severity("OOD", 0.55, thresholds, 0.60) == "CRITICAL"

    def test_holdout_calibration_uses_scoring_config_multipliers(self) -> None:
        cfg = ScoringConfig(
            calibration_holdout_ratio=0.25,
            max_vectors_per_frame=32,
            pass_quantile=0.95,
            reject_multiplier=1.35,
            ood_multiplier=2.25,
        )
        samples = []
        for i in range(8):
            gen = torch.Generator().manual_seed(i + 1)
            feats = FeatureExtractionResult(
                layer_features={
                    8: torch.randn((1, 576, 384), generator=gen) + 3.0,
                    11: torch.randn((1, 576, 384), generator=gen) + 3.0,
                },
                patch_grid_size=(24, 24),
                embed_dim=384,
                num_patches=576,
                output_format="NLC",
                device=torch.device("cpu"),
            )
            samples.append((f"norm_{i}", feats))

        build_res = MemoryBankBuilder(scoring_cfg=cfg).build(samples)
        thresholds = calibrate_thresholds(
            build_res.memory_bank,
            build_res.holdout_samples,
            scoring_cfg=cfg,
        )

        assert thresholds.num_holdout_samples == len(build_res.holdout_samples)
        assert thresholds.reject_threshold == pytest.approx(
            thresholds.normal_reference_score * 1.35, rel=1e-4
        )
        assert thresholds.ood_threshold == pytest.approx(
            thresholds.normal_reference_score * 2.25, rel=1e-4
        )
