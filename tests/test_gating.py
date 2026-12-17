"""Unit and integration tests for the 7-state gating machine, hysteresis, and config."""

from pathlib import Path

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

from config import CONFIG, GatingConfig, ScoringConfig, SeverityPolicy
from gating import GatingMachine, GatingSignals, GatingState
from postprocess import CalibratedThresholds, grade_severity
from tests.test_backend_api import (
    _build_test_app,
    _encode_png_bytes,
    _make_defective_toy,
    _make_normal_toy,
)


def _make_signals(**overrides) -> GatingSignals:
    defaults = dict(
        foreground_ratio=0.35,
        foreground_touches_border=False,
        roi_foreground_ratio=0.30,
        motion_score=0.0,
        cls_similarity=0.90,
        anomalous_patch_ratio=0.0,
        saturated_object_patch_ratio=0.0,
        anomaly_score=0.02,
        t_img=0.10,
    )
    defaults.update(overrides)
    return GatingSignals(**defaults)


class TestConfigAndSeverityPolicy:
    """Verify required config parameters and configurable severity policy."""

    def test_config_exposes_required_parameters(self) -> None:
        assert hasattr(CONFIG.scoring, "T_floor")
        assert hasattr(CONFIG.scoring, "tau_CLS")
        assert hasattr(CONFIG.scoring, "tau_hard")
        assert hasattr(CONFIG.scoring, "coreset_N")
        assert hasattr(CONFIG.scoring, "severity_policy")
        assert isinstance(CONFIG.scoring.severity_policy, SeverityPolicy)
        assert hasattr(CONFIG.model, "rot_steps")

    def test_grade_severity_respects_custom_policy(self) -> None:
        thresholds = CalibratedThresholds(0.10, 0.20, 0.40, num_holdout_samples=2)
        custom = SeverityPolicy(
            high_intensity_ratio=1.2,
            high_area_ratio=0.05,
            medium_intensity_ratio=1.05,
            medium_area_ratio=0.01,
            ood_severity="SEVERE",
            pass_severity="OK",
        )
        assert grade_severity("PASS", 0.05, thresholds, 0.0, severity_policy=custom) == "OK"
        assert grade_severity("OOD", 0.50, thresholds, 0.5, severity_policy=custom) == "SEVERE"
        assert grade_severity("REJECT", 0.25, thresholds, 0.02, severity_policy=custom) == "HIGH"


class TestSevenStateGating:
    """Verify all 7 gating states and their strict priority order."""

    @pytest.mark.parametrize(
        "signals,expected",
        [
            # 1. NO OBJECT (< 2% of disc)
            (_make_signals(foreground_ratio=0.019, foreground_touches_border=True, anomaly_score=0.9), GatingState.NO_OBJECT),
            # 2. INTRUSION (touches disc border & > 1.5% ROI)
            (_make_signals(foreground_ratio=0.10, foreground_touches_border=True, roi_foreground_ratio=0.02, motion_score=0.5), GatingState.INTRUSION),
            # 3. SETTLING (motion above threshold)
            (_make_signals(motion_score=0.10, cls_similarity=0.10, anomaly_score=0.9), GatingState.SETTLING),
            # 4a. OOD soft ((c < tau_CLS and f_anom > 0.6))
            (_make_signals(cls_similarity=0.50, anomalous_patch_ratio=0.65, saturated_object_patch_ratio=0.50), GatingState.OOD),
            # 4b. OOD hard (c < tau_hard)
            (_make_signals(cls_similarity=0.30, anomalous_patch_ratio=0.0, saturated_object_patch_ratio=0.50), GatingState.OOD),
            # 5. GLARE (> 25% object patches saturated)
            (_make_signals(saturated_object_patch_ratio=0.26, anomaly_score=0.9), GatingState.GLARE),
            # 6. REJECT (S > T_img)
            (_make_signals(anomaly_score=0.15, t_img=0.10), GatingState.REJECT),
            # 7. PASS (otherwise)
            (_make_signals(anomaly_score=0.05, t_img=0.10), GatingState.PASS),
        ],
    )
    def test_all_seven_states_and_priority(self, signals: GatingSignals, expected: GatingState) -> None:
        machine = GatingMachine(
            scoring_cfg=ScoringConfig(T_floor=0.05, tau_CLS=0.55, tau_hard=0.35),
            gating_cfg=GatingConfig(),
        )
        decision = machine.step(signals, apply_hysteresis=False)
        assert decision.state == expected
        assert decision.raw_state == expected


class TestHysteresisRules:
    """Verify 3-frame hysteresis and immediate switching for NO OBJECT / INTRUSION."""

    def test_three_frame_hysteresis_for_reject_and_settling(self) -> None:
        machine = GatingMachine(
            scoring_cfg=ScoringConfig(T_floor=0.05, tau_CLS=0.55, tau_hard=0.35),
            gating_cfg=GatingConfig(hysteresis_frames=3, settling_window_frames=3),
        )
        # Initial frame commits PASS
        d0 = machine.step(_make_signals(anomaly_score=0.02))
        assert d0.state == GatingState.PASS

        # 2 consecutive REJECT frames are not enough to switch
        d1 = machine.step(_make_signals(anomaly_score=0.50))
        assert d1.state == GatingState.PASS
        assert d1.raw_state == GatingState.REJECT
        assert d1.hysteresis_count == 1

        d2 = machine.step(_make_signals(anomaly_score=0.50))
        assert d2.state == GatingState.PASS
        assert d2.hysteresis_count == 2

        # Interrupted by PASS -> resets candidate count
        d_reset = machine.step(_make_signals(anomaly_score=0.02))
        assert d_reset.state == GatingState.PASS

        # 3 consecutive REJECT frames -> commits REJECT
        assert machine.step(_make_signals(anomaly_score=0.50)).state == GatingState.PASS
        assert machine.step(_make_signals(anomaly_score=0.50)).state == GatingState.PASS
        d3 = machine.step(_make_signals(anomaly_score=0.50))
        assert d3.state == GatingState.REJECT
        assert d3.switched is True

    def test_settling_motion_persists_across_3_frame_window(self) -> None:
        machine = GatingMachine(
            gating_cfg=GatingConfig(
                settling_motion_threshold=0.03,
                settling_window_frames=3,
                hysteresis_frames=3,
            )
        )
        assert machine.step(_make_signals(motion_score=0.0)).state == GatingState.PASS
        # Motion spike on frame 1; even if next 2 frames are still, max in last 3 frames > threshold
        assert machine.step(_make_signals(motion_score=0.10)).raw_state == GatingState.SETTLING
        assert machine.step(_make_signals(motion_score=0.0)).raw_state == GatingState.SETTLING
        d3 = machine.step(_make_signals(motion_score=0.0))
        assert d3.raw_state == GatingState.SETTLING
        assert d3.state == GatingState.SETTLING

    def test_no_object_and_intrusion_switch_immediately(self) -> None:
        machine = GatingMachine()
        assert machine.step(_make_signals(anomaly_score=0.02)).state == GatingState.PASS

        # NO OBJECT switches immediately on frame 1
        d_empty = machine.step(_make_signals(foreground_ratio=0.0))
        assert d_empty.state == GatingState.NO_OBJECT
        assert d_empty.switched is True

        # INTRUSION switches immediately on frame 1
        d_intrusion = machine.step(
            _make_signals(foreground_ratio=0.20, foreground_touches_border=True, roi_foreground_ratio=0.20)
        )
        assert d_intrusion.state == GatingState.INTRUSION
        assert d_intrusion.switched is True


class TestEvaluateFrameAndApiWiring:
    """Verify evaluate_frame image processing and /api/inspect stream gating wiring."""

    def test_evaluate_frame_detects_empty_and_glare(self) -> None:
        machine = GatingMachine()
        blank_roi = np.full((240, 240, 3), 120, dtype=np.uint8)
        zero_glare = np.zeros((240, 240), dtype=np.uint8)
        d_empty = machine.evaluate_frame(
            roi_bgr=blank_roi,
            glare_mask=zero_glare,
            anomaly_score=0.0,
            anomalous_patch_ratio=0.0,
            reject_threshold=0.1,
            apply_hysteresis=False,
        )
        assert d_empty.state == GatingState.NO_OBJECT

        # Centered object with >25% saturated glare
        obj_roi = np.full((240, 240, 3), 120, dtype=np.uint8)
        cv2.rectangle(obj_roi, (70, 70), (170, 170), (20, 180, 40), -1)
        full_glare = np.full((240, 240), 255, dtype=np.uint8)
        d_glare = machine.evaluate_frame(
            roi_bgr=obj_roi,
            glare_mask=full_glare,
            anomaly_score=0.0,
            anomalous_patch_ratio=0.0,
            reject_threshold=0.1,
            apply_hysteresis=False,
            track_motion=False,
        )
        assert d_glare.state == GatingState.GLARE

    def test_api_inspect_stream_gating_and_hysteresis(self, tmp_path: Path) -> None:
        app, _, _ = _build_test_app(tmp_path)
        normal_files = [
            ("files", (f"norm_{i}.png", _encode_png_bytes(_make_normal_toy(i)), "image/png"))
            for i in range(5)
        ]
        with TestClient(app) as client:
            assert client.post("/api/calibrate", data={"product_name": "toy_gate"}, files=normal_files).status_code == 200

            norm_png = _encode_png_bytes(_make_normal_toy(10))
            r1 = client.post("/api/inspect", data={"stream": "true"}, files={"file": ("f1.png", norm_png, "image/png")})
            assert r1.status_code == 200
            assert r1.json()["gating_state"] == "PASS"

            # Blank frame -> NO OBJECT switches immediately even with stream=true
            blank = np.full((360, 440, 3), 110, dtype=np.uint8)
            r_blank = client.post(
                "/api/inspect",
                data={"stream": "true"},
                files={"file": ("blank.png", _encode_png_bytes(blank), "image/png")},
            )
            assert r_blank.status_code == 200
            assert r_blank.json()["gating_state"] == "NO OBJECT"

            # Single-frame non-stream defective toy still reports REJECT/OOD
            r_def = client.post(
                "/api/inspect",
                files={"file": ("def.png", _encode_png_bytes(_make_defective_toy()), "image/png")},
            )
            assert r_def.status_code == 200
            assert r_def.json()["gating_state"] in ("REJECT", "OOD")
