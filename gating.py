"""7-state inspection gating machine with 3-frame hysteresis for The Toy Factory Saboteur.

States evaluated in strict priority order:
1. NO OBJECT  (foreground < 2% of disc)                  — switches immediately
2. INTRUSION  (foreground touches disc border & > 1.5% ROI) — switches immediately
3. SETTLING   (motion above threshold in last 3 frames)    — 3-frame hysteresis
4. OOD        ((c < tau_CLS and f_anom > 0.6) or c < tau_hard) — 3-frame hysteresis
5. GLARE      (> 25% object patches excluded as saturated, L >= 245) — 3-frame hysteresis
6. REJECT     (S > T_img)                                  — 3-frame hysteresis
7. PASS       (otherwise)                                  — 3-frame hysteresis
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Any, Deque, Dict, Optional, Tuple

import cv2
import numpy as np

from config import CONFIG, GatingConfig, ScoringConfig


class GatingState(str, Enum):
    """Canonical 7-state inspection gating outcomes."""

    NO_OBJECT = "NO OBJECT"
    INTRUSION = "INTRUSION"
    SETTLING = "SETTLING"
    OOD = "OOD"
    GLARE = "GLARE"
    REJECT = "REJECT"
    PASS = "PASS"


STATE_LABELS: Dict[GatingState, str] = {
    GatingState.NO_OBJECT: "NO OBJECT",
    GatingState.INTRUSION: "INTRUSION",
    GatingState.SETTLING: "SETTLING",
    GatingState.OOD: "OOD / UNKNOWN OBJECT",
    GatingState.GLARE: "GLARE",
    GatingState.REJECT: "REJECT",
    GatingState.PASS: "PASS",
}

IMMEDIATE_STATES = frozenset({GatingState.NO_OBJECT, GatingState.INTRUSION})


@dataclass(frozen=True)
class GatingSignals:
    """Measured per-frame signals consumed by the 7-state gating machine."""

    foreground_ratio: float
    foreground_touches_border: bool
    roi_foreground_ratio: float
    motion_score: float
    cls_similarity: Optional[float]
    anomalous_patch_ratio: float
    saturated_object_patch_ratio: float
    anomaly_score: float
    t_img: float


@dataclass(frozen=True)
class GatingDecision:
    """Committed gating state, raw pre-hysteresis state, and diagnostics."""

    state: GatingState
    state_label: str
    raw_state: GatingState
    reason: str
    hysteresis_count: int
    hysteresis_required: int
    switched: bool
    signals: GatingSignals

    def to_dict(self) -> Dict[str, Any]:
        """Serialize gating decision for API responses."""
        return {
            "state": self.state.value,
            "state_label": self.state_label,
            "raw_state": self.raw_state.value,
            "reason": self.reason,
            "hysteresis_count": int(self.hysteresis_count),
            "hysteresis_required": int(self.hysteresis_required),
            "switched": bool(self.switched),
            "signals": {
                "foreground_ratio": round(float(self.signals.foreground_ratio), 4),
                "foreground_touches_border": bool(self.signals.foreground_touches_border),
                "roi_foreground_ratio": round(float(self.signals.roi_foreground_ratio), 4),
                "motion_score": round(float(self.signals.motion_score), 4),
                "cls_similarity": (
                    round(float(self.signals.cls_similarity), 4)
                    if self.signals.cls_similarity is not None
                    else None
                ),
                "anomalous_patch_ratio": round(float(self.signals.anomalous_patch_ratio), 4),
                "saturated_object_patch_ratio": round(
                    float(self.signals.saturated_object_patch_ratio), 4
                ),
                "anomaly_score": round(float(self.signals.anomaly_score), 6),
                "t_img": round(float(self.signals.t_img), 6),
            },
        }


def build_disc_mask(shape_hw: Tuple[int, int]) -> Tuple[np.ndarray, np.ndarray]:
    """Build an inscribed inspection disc mask and its 2-pixel border ring."""
    h, w = int(shape_hw[0]), int(shape_hw[1])
    disc = np.zeros((h, w), dtype=np.uint8)
    center = (w // 2, h // 2)
    axes = (max(1, (w // 2) - 1), max(1, (h // 2) - 1))
    cv2.ellipse(disc, center, axes, 0.0, 0.0, 360.0, 255, -1)

    border = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(border, center, axes, 0.0, 0.0, 360.0, 255, 2)
    border = cv2.bitwise_and(border, disc)
    return disc, border


def estimate_foreground_mask(
    roi_bgr: np.ndarray,
    color_threshold: float = 22.0,
) -> np.ndarray:
    """Estimate foreground object mask inside the ROI relative to the ROI border median."""
    h, w = roi_bgr.shape[:2]
    border_pixels = np.concatenate(
        [
            roi_bgr[0, :, :],
            roi_bgr[h - 1, :, :],
            roi_bgr[:, 0, :],
            roi_bgr[:, w - 1, :],
        ],
        axis=0,
    )
    bg_color = np.median(border_pixels.astype(np.float32), axis=0)
    diff = np.linalg.norm(roi_bgr.astype(np.float32) - bg_color, axis=2)
    mask = (diff >= float(color_threshold)).astype(np.uint8) * 255
    kernel = np.ones((3, 3), dtype=np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def compute_motion_score(
    prev_roi_bgr: Optional[np.ndarray],
    curr_roi_bgr: np.ndarray,
) -> float:
    """Compute normalized mean absolute frame-to-frame motion in [0, 1]."""
    if prev_roi_bgr is None:
        return 0.0
    curr_gray = cv2.cvtColor(curr_roi_bgr, cv2.COLOR_BGR2GRAY)
    prev_gray = cv2.cvtColor(prev_roi_bgr, cv2.COLOR_BGR2GRAY)
    if prev_gray.shape != curr_gray.shape:
        prev_gray = cv2.resize(
            prev_gray, (curr_gray.shape[1], curr_gray.shape[0]), interpolation=cv2.INTER_AREA
        )
    diff = np.abs(curr_gray.astype(np.float32) - prev_gray.astype(np.float32)) / 255.0
    return float(np.mean(diff))


def compute_saturated_object_patch_ratio(
    glare_mask: np.ndarray,
    foreground_mask: np.ndarray,
    grid_size: Tuple[int, int] = (24, 24),
) -> float:
    """Compute fraction of object patches excluded as glare-saturated (L >= 245)."""
    grid_h, grid_w = int(grid_size[0]), int(grid_size[1])
    fg_grid = cv2.resize(
        (foreground_mask > 0).astype(np.float32),
        (grid_w, grid_h),
        interpolation=cv2.INTER_AREA,
    )
    glare_grid = cv2.resize(
        (glare_mask > 0).astype(np.float32),
        (grid_w, grid_h),
        interpolation=cv2.INTER_AREA,
    )
    object_patches = fg_grid > 0.1
    num_object = int(np.sum(object_patches))
    if num_object == 0:
        return 0.0
    saturated_object = np.logical_and(object_patches, glare_grid >= 0.5)
    return float(np.sum(saturated_object)) / float(num_object)


class GatingMachine:
    """Stateful 7-state inspection gating machine with 3-frame hysteresis."""

    def __init__(
        self,
        scoring_cfg: ScoringConfig = CONFIG.scoring,
        gating_cfg: GatingConfig = CONFIG.gating,
    ) -> None:
        self.scoring_cfg = scoring_cfg
        self.gating_cfg = gating_cfg
        self._recent_motions: Deque[float] = deque(maxlen=max(1, int(gating_cfg.settling_window_frames)))
        self._prev_roi_bgr: Optional[np.ndarray] = None
        self.committed_state: Optional[GatingState] = None
        self.candidate_state: Optional[GatingState] = None
        self.candidate_count: int = 0

    def reset(self) -> None:
        """Reset temporal motion history and hysteresis state."""
        self._recent_motions.clear()
        self._prev_roi_bgr = None
        self.committed_state = None
        self.candidate_state = None
        self.candidate_count = 0

    def evaluate_raw_state(self, signals: GatingSignals) -> Tuple[GatingState, str]:
        """Evaluate the 7 gating states in strict priority order without hysteresis."""
        if signals.foreground_ratio < self.gating_cfg.no_object_max_fg_ratio:
            return (
                GatingState.NO_OBJECT,
                f"Foreground {signals.foreground_ratio:.1%} < {self.gating_cfg.no_object_max_fg_ratio:.1%} of disc.",
            )

        if (
            signals.foreground_touches_border
            and signals.roi_foreground_ratio > self.gating_cfg.intrusion_min_fg_ratio
        ):
            return (
                GatingState.INTRUSION,
                f"Foreground touches disc border and covers {signals.roi_foreground_ratio:.1%} of ROI.",
            )

        max_recent_motion = max([*self._recent_motions, signals.motion_score], default=signals.motion_score)
        if max_recent_motion > self.gating_cfg.settling_motion_threshold:
            return (
                GatingState.SETTLING,
                f"Motion {max_recent_motion:.4f} exceeds settling threshold {self.gating_cfg.settling_motion_threshold:.4f}.",
            )

        if signals.cls_similarity is not None:
            is_soft_ood = (
                signals.cls_similarity < self.scoring_cfg.tau_CLS
                and signals.anomalous_patch_ratio > self.gating_cfg.ood_anom_patch_ratio
            )
            is_hard_ood = signals.cls_similarity < self.scoring_cfg.tau_hard
            if is_soft_ood or is_hard_ood:
                return (
                    GatingState.OOD,
                    f"Unknown object (CLS similarity={signals.cls_similarity:.3f}, f_anom={signals.anomalous_patch_ratio:.2f}).",
                )

        if signals.saturated_object_patch_ratio > self.gating_cfg.glare_object_patch_ratio:
            return (
                GatingState.GLARE,
                f"Saturated object patches {signals.saturated_object_patch_ratio:.1%} > {self.gating_cfg.glare_object_patch_ratio:.1%}.",
            )

        if signals.anomaly_score > signals.t_img:
            return (
                GatingState.REJECT,
                f"Anomaly score {signals.anomaly_score:.4f} > T_img {signals.t_img:.4f}.",
            )

        return (
            GatingState.PASS,
            f"Anomaly score {signals.anomaly_score:.4f} <= T_img {signals.t_img:.4f}.",
        )

    def step(self, signals: GatingSignals, apply_hysteresis: bool = True) -> GatingDecision:
        """Advance the gating machine by one frame and apply 3-frame hysteresis."""
        raw_state, reason = self.evaluate_raw_state(signals)
        self._recent_motions.append(float(signals.motion_score))
        required = max(1, int(self.gating_cfg.hysteresis_frames))

        if not apply_hysteresis:
            self.committed_state = raw_state
            self.candidate_state = None
            self.candidate_count = 0
            return GatingDecision(
                state=raw_state,
                state_label=STATE_LABELS[raw_state],
                raw_state=raw_state,
                reason=reason,
                hysteresis_count=1,
                hysteresis_required=1,
                switched=True,
                signals=signals,
            )

        if raw_state in IMMEDIATE_STATES or self.committed_state is None:
            switched = self.committed_state != raw_state
            self.committed_state = raw_state
            self.candidate_state = None
            self.candidate_count = 0
            return GatingDecision(
                state=raw_state,
                state_label=STATE_LABELS[raw_state],
                raw_state=raw_state,
                reason=reason,
                hysteresis_count=1,
                hysteresis_required=1 if raw_state in IMMEDIATE_STATES else required,
                switched=switched,
                signals=signals,
            )

        if raw_state == self.committed_state:
            self.candidate_state = None
            self.candidate_count = 0
            return GatingDecision(
                state=self.committed_state,
                state_label=STATE_LABELS[self.committed_state],
                raw_state=raw_state,
                reason=reason,
                hysteresis_count=required,
                hysteresis_required=required,
                switched=False,
                signals=signals,
            )

        if raw_state == self.candidate_state:
            self.candidate_count += 1
        else:
            self.candidate_state = raw_state
            self.candidate_count = 1

        if self.candidate_count >= required:
            self.committed_state = raw_state
            self.candidate_state = None
            self.candidate_count = 0
            return GatingDecision(
                state=self.committed_state,
                state_label=STATE_LABELS[self.committed_state],
                raw_state=raw_state,
                reason=reason,
                hysteresis_count=required,
                hysteresis_required=required,
                switched=True,
                signals=signals,
            )

        return GatingDecision(
            state=self.committed_state,
            state_label=STATE_LABELS[self.committed_state],
            raw_state=raw_state,
            reason=reason,
            hysteresis_count=self.candidate_count,
            hysteresis_required=required,
            switched=False,
            signals=signals,
        )

    def evaluate_frame(
        self,
        roi_bgr: np.ndarray,
        glare_mask: np.ndarray,
        anomaly_score: float,
        anomalous_patch_ratio: float,
        reject_threshold: float,
        cls_similarity: Optional[float] = None,
        foreground_mask: Optional[np.ndarray] = None,
        intrusion_mask: Optional[np.ndarray] = None,
        grid_size: Tuple[int, int] = (24, 24),
        apply_hysteresis: bool = True,
        track_motion: bool = True,
        allow_intrusion: bool = True,
    ) -> GatingDecision:
        """Compute per-frame gating signals from ROI/masks/scores and step the state machine."""
        disc_mask, border_mask = build_disc_mask(roi_bgr.shape[:2])
        fg_mask = (
            foreground_mask
            if foreground_mask is not None
            else estimate_foreground_mask(roi_bgr)
        )
        border_fg_mask = intrusion_mask if intrusion_mask is not None else fg_mask

        fg_bool = fg_mask > 0
        border_fg_bool = border_fg_mask > 0
        disc_bool = disc_mask > 0
        disc_area = max(1, int(np.sum(disc_bool)))
        roi_area = max(1, int(roi_bgr.shape[0] * roi_bgr.shape[1]))

        fg_in_disc = int(np.sum(np.logical_and(fg_bool, disc_bool)))
        fg_ratio = float(fg_in_disc) / float(disc_area)
        roi_fg_ratio = float(np.sum(border_fg_bool)) / float(roi_area)
        border_pixels = int(np.sum(border_mask > 0))
        touched = int(np.sum(np.logical_and(border_fg_bool, border_mask > 0)))
        touches_border = (
            (float(touched) / float(max(1, border_pixels))) > float(self.gating_cfg.intrusion_border_touch_ratio)
            if allow_intrusion
            else False
        )

        motion = compute_motion_score(self._prev_roi_bgr, roi_bgr) if track_motion else 0.0
        if track_motion:
            self._prev_roi_bgr = roi_bgr.copy()

        sat_obj_ratio = compute_saturated_object_patch_ratio(
            glare_mask=glare_mask,
            foreground_mask=fg_mask,
            grid_size=grid_size,
        )
        t_img = max(float(reject_threshold), float(self.scoring_cfg.T_floor))

        signals = GatingSignals(
            foreground_ratio=fg_ratio,
            foreground_touches_border=touches_border,
            roi_foreground_ratio=roi_fg_ratio,
            motion_score=motion,
            cls_similarity=cls_similarity,
            anomalous_patch_ratio=float(anomalous_patch_ratio),
            saturated_object_patch_ratio=sat_obj_ratio,
            anomaly_score=float(anomaly_score),
            t_img=t_img,
        )
        return self.step(signals, apply_hysteresis=apply_hysteresis)
