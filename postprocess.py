"""Anomaly scoring, calibration, localization, and decision module.

Computes multi-layer cosine-distance anomaly maps against a calibrated
NormalMemoryBank, calibrates PASS/REJECT/OOD thresholds from held-out normal
frames, extracts glare-aware bounding boxes, generates heatmap overlays, and
grades defect severity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from config import CONFIG, ScoringConfig, SeverityPolicy
from engine_dinov2 import FeatureExtractionResult
from memory_bank import EnrolledFrameSample, NormalMemoryBank
from preprocess import GlareReport


class PostprocessError(RuntimeError):
    """Base exception for anomaly scoring and post-processing errors."""


@dataclass(frozen=True)
class CalibratedThresholds:
    """Decision thresholds calibrated from held-out normal samples."""

    normal_reference_score: float
    reject_threshold: float
    ood_threshold: float
    num_holdout_samples: int
    t_loc: Optional[float] = None

    def to_dict(self) -> Dict[str, float]:
        """Serialize thresholds into a JSON-friendly dictionary."""
        out: Dict[str, float] = {
            "normal_reference": float(self.normal_reference_score),
            "pass": float(self.reject_threshold),
            "reject": float(self.reject_threshold),
            "ood": float(self.ood_threshold),
            "num_holdout_samples": int(self.num_holdout_samples),
        }
        if self.t_loc is not None:
            out["t_loc"] = float(self.t_loc)
        return out


@dataclass(frozen=True)
class DefectBoundingBox:
    """Localized suspicious region mapped to original image pixel coordinates."""

    x: int
    y: int
    w: int
    h: int
    score: float
    area_px: int
    label: str = "Defect"

    def to_dict(self) -> Dict[str, Any]:
        """Serialize bounding box for JSON API responses and SQLite logging."""
        return {
            "x": int(self.x),
            "y": int(self.y),
            "w": int(self.w),
            "h": int(self.h),
            "score": round(float(self.score), 4),
            "area_px": int(self.area_px),
            "label": str(self.label),
        }


@dataclass(frozen=True)
class AnomalyResult:
    """Complete anomaly scoring, localization, glare, and verdict output."""

    verdict: str  # "PASS", "REJECT", or "OOD"
    anomaly_score: float
    median_patch_score: float
    anomalous_patch_ratio: float
    severity: str  # "NONE", "LOW", "MEDIUM", "HIGH", or "CRITICAL"
    bounding_boxes: Tuple[DefectBoundingBox, ...]
    heatmap_grid: List[List[float]]  # 24x24 normalized [0, 1] grid for UI overlay
    glare_percentage: float
    glare_warning: bool
    excessive_glare: bool
    glare_status: str  # "OK", "WARNING", or "EXCESSIVE_GLARE"
    thresholds: Dict[str, float]

    def to_dict(self) -> Dict[str, Any]:
        """Convert the full post-processing result into JSON-serializable primitives."""
        return {
            "verdict": str(self.verdict),
            "anomaly_score": round(float(self.anomaly_score), 6),
            "median_patch_score": round(float(self.median_patch_score), 6),
            "anomalous_patch_ratio": round(float(self.anomalous_patch_ratio), 4),
            "severity": str(self.severity),
            "bounding_boxes": [box.to_dict() for box in self.bounding_boxes],
            "heatmap_grid": [[float(v) for v in row] for row in self.heatmap_grid],
            "glare_percentage": round(float(self.glare_percentage), 4),
            "glare_warning": bool(self.glare_warning),
            "excessive_glare": bool(self.excessive_glare),
            "glare_status": str(self.glare_status),
            "thresholds": {str(k): float(v) for k, v in self.thresholds.items()},
        }


def patch_scores_to_spatial_map(
    patch_scores: Sequence[float] | np.ndarray | torch.Tensor,
    grid_size: Tuple[int, int] = (24, 24),
) -> np.ndarray:
    """Convert 1D or 2D patch-level anomaly scores into a finite (H_grid, W_grid) float32 map."""
    grid_h, grid_w = int(grid_size[0]), int(grid_size[1])
    if grid_h <= 0 or grid_w <= 0:
        raise PostprocessError(f"Invalid grid_size {grid_size}; dimensions must be positive.")

    if isinstance(patch_scores, torch.Tensor):
        arr = patch_scores.detach().cpu().to(dtype=torch.float32).numpy()
    else:
        arr = np.asarray(patch_scores, dtype=np.float32)

    if arr.ndim == 1:
        expected = grid_h * grid_w
        if arr.size != expected:
            raise PostprocessError(
                f"Expected {expected} patch scores for grid {grid_size}, got {arr.size}."
            )
        arr = arr.reshape(grid_h, grid_w)
    elif arr.ndim == 2:
        if arr.shape != (grid_h, grid_w):
            raise PostprocessError(
                f"Expected 2D patch map shape {(grid_h, grid_w)}, got {arr.shape}."
            )
    else:
        raise PostprocessError(
            f"Patch scores must be 1D or 2D, got {arr.ndim}D array with shape {arr.shape}."
        )

    if not np.isfinite(arr).all():
        raise PostprocessError("Patch anomaly scores contain NaN or Inf values.")

    return np.maximum(arr, 0.0).astype(np.float32, copy=False)


def compute_patch_anomaly_map(
    features: FeatureExtractionResult,
    memory_bank: NormalMemoryBank,
    glare_mask: Optional[np.ndarray] = None,
    scoring_cfg: ScoringConfig = CONFIG.scoring,
    object_mask: Optional[np.ndarray] = None,
    disc_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """Compute fused (H_grid, W_grid) cosine-distance map and glare-aware top-k score."""
    if not memory_bank.feature_layers:
        raise PostprocessError("Memory bank contains no feature layers.")

    grid_h, grid_w = features.patch_grid_size
    if (grid_h, grid_w) != memory_bank.metadata.patch_grid_size:
        raise PostprocessError(
            f"Feature grid {features.patch_grid_size} != bank grid {memory_bank.metadata.patch_grid_size}."
        )

    per_layer_maps: List[torch.Tensor] = []
    for layer_idx in memory_bank.feature_layers:
        if layer_idx not in features.layer_features:
            raise PostprocessError(f"FeatureExtractionResult missing layer {layer_idx}.")

        bank_vectors = memory_bank.get_layer_bank(layer_idx)
        if bank_vectors.shape[0] == 0:
            raise PostprocessError(f"Memory bank layer {layer_idx} is empty.")

        raw_tokens = features.layer_features[layer_idx]
        if raw_tokens.ndim != 3 or raw_tokens.shape[0] < 1:
            raise PostprocessError(
                f"Expected layer {layer_idx} tensor shape (1, N, C), got {tuple(raw_tokens.shape)}."
            )

        query = F.normalize(
            raw_tokens[0].to(device="cpu", dtype=torch.float32),
            p=2,
            dim=-1,
        )
        similarity = torch.matmul(query, bank_vectors.T)
        max_sim, _ = torch.max(similarity, dim=-1)
        patch_dist = torch.clamp(1.0 - max_sim, min=0.0)
        per_layer_maps.append(patch_dist)

    fused_flat = torch.stack(per_layer_maps, dim=0).mean(dim=0)
    fused_grid = patch_scores_to_spatial_map(fused_flat, (grid_h, grid_w))

    valid_mask = np.ones((grid_h, grid_w), dtype=bool)
    if disc_mask is not None and disc_mask.size > 0:
        d_grid = cv2.resize((disc_mask > 0).astype(np.float32), (grid_w, grid_h), interpolation=cv2.INTER_AREA)
        valid_mask &= d_grid >= 0.5
        fused_grid = np.where(valid_mask, fused_grid, 0.0).astype(np.float32, copy=False)

    if object_mask is not None and object_mask.size > 0:
        o_grid = cv2.resize((object_mask > 0).astype(np.float32), (grid_w, grid_h), interpolation=cv2.INTER_AREA)
        obj_valid = o_grid > 0.1
        if int(np.sum(obj_valid)) >= 4:
            valid_mask &= obj_valid
            fused_grid = np.where(valid_mask, fused_grid, 0.0).astype(np.float32, copy=False)

    valid_scores = _select_non_glare_patch_scores(fused_grid, glare_mask, valid_mask=valid_mask)
    if valid_scores.size == 0:
        # Entire ROI is glare-saturated; do not manufacture a defect score from glare alone.
        return fused_grid, 0.0

    top_k = max(1, min(int(scoring_cfg.top_k_patches), int(valid_scores.size)))
    top_values = np.partition(valid_scores, -top_k)[-top_k:]
    image_score = float(np.mean(top_values))
    return fused_grid, image_score


def _select_non_glare_patch_scores(
    patch_map: np.ndarray,
    glare_mask: Optional[np.ndarray],
    valid_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return flattened patch scores excluding glare-dominated (>=50%) and out-of-mask patches."""
    keep = np.ones(patch_map.shape[:2], dtype=bool) if valid_mask is None else valid_mask.copy()
    if glare_mask is not None and glare_mask.size > 0:
        grid_h, grid_w = patch_map.shape[:2]
        glare_float = (glare_mask > 0).astype(np.float32)
        patch_glare_frac = cv2.resize(glare_float, (grid_w, grid_h), interpolation=cv2.INTER_AREA)
        keep &= patch_glare_frac < 0.5
    return patch_map[keep]


def upsample_and_smooth_map(
    patch_map: np.ndarray,
    roi_shape: Tuple[int, int],
    blur_sigma: float = CONFIG.scoring.heatmap_blur_sigma,
    glare_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Upsample patch-grid anomaly map to ROI dimensions and smooth without erasing small peaks."""
    roi_h, roi_w = int(roi_shape[0]), int(roi_shape[1])
    if roi_h <= 0 or roi_w <= 0:
        raise PostprocessError(f"Invalid roi_shape {roi_shape}; dimensions must be positive.")

    upsampled = cv2.resize(
        patch_map.astype(np.float32, copy=False),
        (roi_w, roi_h),
        interpolation=cv2.INTER_LINEAR,
    )
    if blur_sigma > 0.0:
        upsampled = cv2.GaussianBlur(upsampled, ksize=(0, 0), sigmaX=float(blur_sigma), sigmaY=float(blur_sigma))
    upsampled = np.maximum(upsampled, 0.0)

    if glare_mask is not None and glare_mask.shape[:2] == (roi_h, roi_w):
        upsampled = upsampled.copy()
        upsampled[glare_mask > 0] = 0.0

    return upsampled


def build_heatmap_rgba_and_overlay(
    original_bgr: np.ndarray,
    upsampled_roi_map: np.ndarray,
    roi_coords: Tuple[int, int, int, int],
    ood_threshold: float,
    overlay_alpha: float = 0.45,
    glare_mask: Optional[np.ndarray] = None,
    object_mask: Optional[np.ndarray] = None,
    disc_mask: Optional[np.ndarray] = None,
    display_threshold: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray]:
    """Render full-frame transparent BGRA heatmap and blended BGR overlay onto original image."""
    orig_h, orig_w = original_bgr.shape[:2]
    rx1, ry1, rx2, ry2 = roi_coords
    roi_w = max(1, rx2 - rx1)
    roi_h = max(1, ry2 - ry1)

    roi_map = upsampled_roi_map
    if roi_map.shape[:2] != (roi_h, roi_w):
        roi_map = cv2.resize(roi_map, (roi_w, roi_h), interpolation=cv2.INTER_LINEAR)

    norm_roi = np.clip(roi_map / max(float(ood_threshold), 1e-6), 0.0, 1.0)
    roi_u8 = (norm_roi * 255.0).astype(np.uint8)
    roi_jet = cv2.applyColorMap(roi_u8, cv2.COLORMAP_JET)

    roi_alpha = np.clip(norm_roi * 230.0, 0.0, 230.0).astype(np.uint8)
    roi_alpha[norm_roi < float(display_threshold)] = 0
    if disc_mask is not None and disc_mask.size > 0:
        d_res = disc_mask if disc_mask.shape[:2] == (roi_h, roi_w) else cv2.resize(disc_mask, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST)
        roi_alpha[d_res == 0] = 0
    if object_mask is not None and object_mask.size > 0 and np.any(object_mask > 0):
        o_res = object_mask if object_mask.shape[:2] == (roi_h, roi_w) else cv2.resize(object_mask, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST)
        roi_alpha[o_res == 0] = 0
    if glare_mask is not None and glare_mask.shape[:2] == (roi_h, roi_w):
        roi_alpha[glare_mask > 0] = 0

    heatmap_bgra = np.zeros((orig_h, orig_w, 4), dtype=np.uint8)
    heatmap_bgra[ry1:ry2, rx1:rx2, :3] = roi_jet
    heatmap_bgra[ry1:ry2, rx1:rx2, 3] = roi_alpha

    blended_bgr = original_bgr.copy()
    alpha = float(np.clip(overlay_alpha, 0.0, 1.0))
    if alpha > 0.0:
        roi_orig = blended_bgr[ry1:ry2, rx1:rx2].astype(np.float32)
        roi_weight = (roi_alpha.astype(np.float32)[:, :, None] / 255.0) * alpha
        blended_roi = roi_orig * (1.0 - roi_weight) + roi_jet.astype(np.float32) * roi_weight
        blended_bgr[ry1:ry2, rx1:rx2] = np.clip(blended_roi, 0.0, 255.0).astype(np.uint8)

    return heatmap_bgra, blended_bgr


def calibrate_thresholds(
    memory_bank: NormalMemoryBank,
    holdout_samples: Sequence[EnrolledFrameSample],
    scoring_cfg: ScoringConfig = CONFIG.scoring,
) -> CalibratedThresholds:
    """Calibrate PASS / REJECT / OOD thresholds from held-out normal frame scores."""
    if not holdout_samples:
        raise PostprocessError("Cannot calibrate thresholds without holdout normal samples.")

    holdout_scores: List[float] = []
    holdout_max_patches: List[float] = []
    for sample in holdout_samples:
        pmap, score = compute_patch_anomaly_map(
            features=sample.features,
            memory_bank=memory_bank,
            glare_mask=None,
            scoring_cfg=scoring_cfg,
        )
        holdout_scores.append(score)
        holdout_max_patches.append(float(np.max(pmap)))

    quantile = max(0.5, min(1.0, float(scoring_cfg.pass_quantile)))
    normal_ref = max(float(np.quantile(holdout_scores, quantile)), 1e-4)

    reject_threshold = max(normal_ref * float(scoring_cfg.reject_multiplier), normal_ref + 1e-4)
    ood_threshold = max(normal_ref * float(scoring_cfg.ood_multiplier), reject_threshold + 1e-4)
    t_loc = 1.05 * float(np.max(holdout_max_patches))

    return CalibratedThresholds(
        normal_reference_score=normal_ref,
        reject_threshold=reject_threshold,
        ood_threshold=ood_threshold,
        num_holdout_samples=len(holdout_scores),
        t_loc=t_loc,
    )


def calibrate_block_holdout_thresholds(
    held_out_image_scores: Sequence[float],
    held_out_max_patch_scores: Sequence[float],
    held_out_cls_sims: Optional[Sequence[float]] = None,
    t_floor: float = CONFIG.scoring.T_floor,
    ood_multiplier: float = CONFIG.scoring.ood_multiplier,
) -> Tuple[CalibratedThresholds, Optional[Dict[str, float]]]:
    """Calibrate T_img, T_loc, and [CLS] OOD limits from block-wise hold-out scores."""
    if not held_out_image_scores or not held_out_max_patch_scores:
        raise PostprocessError("Cannot calibrate block hold-out thresholds from empty scores.")

    r_arr = np.asarray(held_out_image_scores, dtype=np.float64)
    p_arr = np.asarray(held_out_max_patch_scores, dtype=np.float64)
    med_r = float(np.median(r_arr))
    mad_r = float(np.median(np.abs(r_arr - med_r)))
    sigma_r = 1.4826 * mad_r

    t_img = max(med_r + 3.5 * sigma_r, 1.2 * float(np.max(r_arr)), float(t_floor))
    t_loc = 1.05 * float(np.max(p_arr))
    ood_thresh = max(t_img * (float(ood_multiplier) / 1.35), t_img + 1e-4)

    thresholds = CalibratedThresholds(
        normal_reference_score=max(med_r, 1e-4),
        reject_threshold=t_img,
        ood_threshold=ood_thresh,
        num_holdout_samples=len(held_out_image_scores),
        t_loc=t_loc,
    )

    cls_limits: Optional[Dict[str, float]] = None
    if held_out_cls_sims:
        c_arr = np.asarray(held_out_cls_sims, dtype=np.float64)
        med_c = float(np.median(c_arr))
        sigma_c = 1.4826 * float(np.median(np.abs(c_arr - med_c)))
        margin_c = max(0.02, 3.0 * sigma_c)
        tau_cls = float(np.min(c_arr)) - margin_c
        tau_hard = tau_cls - 2.0 * margin_c
        cls_limits = {
            "m": margin_c,
            "tau_CLS": tau_cls,
            "tau_hard": tau_hard,
        }

    return thresholds, cls_limits


def decide_verdict(
    image_score: float,
    median_patch_score: float,
    thresholds: CalibratedThresholds,
) -> str:
    """Distinguish PASS, localized REJECT, and global out-of-distribution (OOD).

    A localized defect can produce a very high top-k score while the majority of
    the product still matches the normal memory bank (median <= reject_threshold).
    OOD requires both top-k > ood_threshold AND global median > reject_threshold.
    """
    if image_score <= thresholds.reject_threshold:
        return "PASS"
    if image_score > thresholds.ood_threshold and median_patch_score > thresholds.reject_threshold:
        return "OOD"
    return "REJECT"


def grade_severity(
    verdict: str,
    anomaly_score: float,
    thresholds: CalibratedThresholds,
    defect_area_ratio: float,
    severity_policy: SeverityPolicy = CONFIG.scoring.severity_policy,
) -> str:
    """Grade defect severity from verdict, anomaly intensity ratio, and affected ROI area."""
    if verdict == "PASS":
        return severity_policy.pass_severity
    if verdict == "OOD":
        return severity_policy.ood_severity

    intensity_ratio = anomaly_score / max(thresholds.reject_threshold, 1e-6)
    if (
        intensity_ratio >= severity_policy.high_intensity_ratio
        or defect_area_ratio >= severity_policy.high_area_ratio
    ):
        return "HIGH"
    if (
        intensity_ratio >= severity_policy.medium_intensity_ratio
        or defect_area_ratio >= severity_policy.medium_area_ratio
    ):
        return "MEDIUM"
    return "LOW"


def extract_anomaly_boxes(
    upsampled_roi_map: np.ndarray,
    verdict: str,
    image_score: float,
    thresholds: CalibratedThresholds,
    roi_coords: Tuple[int, int, int, int],
    min_defect_area_px: int = CONFIG.scoring.min_defect_area_px,
) -> Tuple[List[DefectBoundingBox], int]:
    """Extract connected-component bounding boxes filtered by min_defect_area_px."""
    if verdict not in ("REJECT", "OOD"):
        return [], 0

    peak = float(np.max(upsampled_roi_map)) if upsampled_roi_map.size else 0.0
    if peak <= 0.0:
        return [], 0

    # Cap threshold slightly below peak so a localized smoothed anomaly still forms a region.
    loc_base = thresholds.t_loc if thresholds.t_loc is not None else thresholds.reject_threshold
    region_thresh = min(loc_base, max(peak * 0.70, 1e-4))
    binary = (upsampled_roi_map >= region_thresh).astype(np.uint8)
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

    rx1, ry1, _, _ = roi_coords
    box_label = "OOD Region" if verdict == "OOD" else "Defect"
    boxes: List[DefectBoundingBox] = []
    total_defect_area = 0

    for label_id in range(1, num_labels):
        x, y, w, h, area = stats[label_id]
        area_px = int(area)
        if area_px < int(min_defect_area_px):
            continue
        region_scores = upsampled_roi_map[y : y + h, x : x + w]
        peak_score = float(np.max(region_scores)) if region_scores.size else image_score
        total_defect_area += area_px
        boxes.append(
            DefectBoundingBox(
                x=int(rx1 + x),
                y=int(ry1 + y),
                w=int(w),
                h=int(h),
                score=peak_score,
                area_px=area_px,
                label=box_label,
            )
        )

    boxes.sort(key=lambda b: b.score, reverse=True)
    return boxes, total_defect_area


def _resolve_glare_status(glare: GlareReport) -> str:
    if glare.excessive_glare:
        return "EXCESSIVE_GLARE"
    if glare.glare_warning:
        return "WARNING"
    return "OK"


def postprocess_from_patch_map(
    patch_map: np.ndarray,
    image_score: float,
    thresholds: CalibratedThresholds,
    roi_coords: Tuple[int, int, int, int],
    roi_shape: Tuple[int, int],
    glare: GlareReport,
    scoring_cfg: ScoringConfig = CONFIG.scoring,
    object_foreground_area_px: Optional[int] = None,
    object_mask: Optional[np.ndarray] = None,
    disc_mask: Optional[np.ndarray] = None,
) -> Tuple[AnomalyResult, np.ndarray]:
    """Run full localization, severity grading, and verdict decision from a spatial patch map."""
    valid_scores = _select_non_glare_patch_scores(patch_map, glare.glare_mask)
    if valid_scores.size == 0:
        median_score = 0.0
        anomalous_ratio = 0.0
    else:
        median_score = float(np.median(valid_scores))
        anomalous_ratio = float(np.mean(valid_scores > thresholds.reject_threshold))

    verdict = decide_verdict(
        image_score=image_score,
        median_patch_score=median_score,
        thresholds=thresholds,
    )

    roi_h, roi_w = int(roi_shape[0]), int(roi_shape[1])
    upsampled = upsample_and_smooth_map(
        patch_map=patch_map,
        roi_shape=(roi_h, roi_w),
        blur_sigma=scoring_cfg.heatmap_blur_sigma,
        glare_mask=glare.glare_mask,
    )
    if disc_mask is not None and disc_mask.size > 0:
        d_res = disc_mask if disc_mask.shape[:2] == (roi_h, roi_w) else cv2.resize(disc_mask, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST)
        upsampled = np.where(d_res > 0, upsampled, 0.0).astype(np.float32, copy=False)
    if object_mask is not None and object_mask.size > 0 and np.any(object_mask > 0):
        o_res = object_mask if object_mask.shape[:2] == (roi_h, roi_w) else cv2.resize(object_mask, (roi_w, roi_h), interpolation=cv2.INTER_NEAREST)
        upsampled = np.where(o_res > 0, upsampled, 0.0).astype(np.float32, copy=False)

    boxes, total_defect_area = extract_anomaly_boxes(
        upsampled_roi_map=upsampled,
        verdict=verdict,
        image_score=image_score,
        thresholds=thresholds,
        roi_coords=roi_coords,
        min_defect_area_px=scoring_cfg.min_defect_area_px,
    )

    norm_denom = max(thresholds.ood_threshold, 1e-6)
    grid_norm = np.clip(patch_map / norm_denom, 0.0, 1.0)
    heatmap_grid = [[round(float(v), 4) for v in row] for row in grid_norm]

    roi_area = max(1, roi_h * roi_w)
    denom_area = (
        max(1, int(object_foreground_area_px))
        if object_foreground_area_px is not None and object_foreground_area_px > 0
        else roi_area
    )
    severity = grade_severity(
        verdict=verdict,
        anomaly_score=image_score,
        thresholds=thresholds,
        defect_area_ratio=float(total_defect_area) / float(denom_area),
    )

    result = AnomalyResult(
        verdict=verdict,
        anomaly_score=float(image_score),
        median_patch_score=median_score,
        anomalous_patch_ratio=anomalous_ratio,
        severity=severity,
        bounding_boxes=tuple(boxes),
        heatmap_grid=heatmap_grid,
        glare_percentage=float(glare.glare_percentage),
        glare_warning=bool(glare.glare_warning),
        excessive_glare=bool(glare.excessive_glare),
        glare_status=_resolve_glare_status(glare),
        thresholds=thresholds.to_dict(),
    )
    return result, upsampled


def postprocess_anomaly(
    features: FeatureExtractionResult,
    memory_bank: NormalMemoryBank,
    thresholds: CalibratedThresholds,
    roi_coords: Tuple[int, int, int, int],
    roi_shape: Tuple[int, int],
    glare: GlareReport,
    scoring_cfg: ScoringConfig = CONFIG.scoring,
) -> AnomalyResult:
    """Compute patch anomaly map from DINOv2-S features and produce final AnomalyResult."""
    patch_map, image_score = compute_patch_anomaly_map(
        features=features,
        memory_bank=memory_bank,
        glare_mask=glare.glare_mask,
        scoring_cfg=scoring_cfg,
    )
    result, _ = postprocess_from_patch_map(
        patch_map=patch_map,
        image_score=image_score,
        thresholds=thresholds,
        roi_coords=roi_coords,
        roi_shape=roi_shape,
        glare=glare,
        scoring_cfg=scoring_cfg,
    )
    return result
