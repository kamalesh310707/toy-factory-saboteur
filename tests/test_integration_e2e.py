"""End-to-end integration tests for Validate (5s), snapshot/CSV dir creation, and grinch replay."""

from pathlib import Path

import cv2
from fastapi.testclient import TestClient

from audit_db import AuditDatabase, export_inspections_csv_to_file, save_reject_snapshot
from config import ModelConfig
from engine_dinov2 import DINOv2FeatureExtractor
from eval.grinch_test import parse_args, run_replay
from memory_bank import augment_frame_rotations, compute_cls_centroid, filter_cls_outliers
from postprocess import calibrate_block_holdout_thresholds
from preprocess import (
    apply_circular_crop,
    compute_disc_patch_mask,
    compute_empty_mat_reference,
    compute_foreground_mask_from_reference,
)
import numpy as np
import torch
from tests.test_backend_api import (
    SpatialFeatureDummyViT,
    _build_test_app,
    _encode_png_bytes,
    _make_defective_toy,
    _make_normal_toy,
)


def test_validate_confirm_flow_and_status_config_endpoints(tmp_path: Path) -> None:
    app, _, _ = _build_test_app(tmp_path)
    normal_files = [
        ("files", (f"norm_{i}.png", _encode_png_bytes(_make_normal_toy(i)), "image/png"))
        for i in range(5)
    ]

    with TestClient(app) as client:
        assert client.get("/api/status").status_code == 200
        cfg_resp = client.get("/api/config")
        assert cfg_resp.status_code == 200
        assert "tau_CLS" in cfg_resp.json()
        assert "T_floor" in cfg_resp.json()

        assert client.post("/api/calibrate", data={"product_name": "toy_val"}, files=normal_files).status_code == 200
        t_img_before = client.get("/api/config").json()["T_img"]

        # Validate (5 s) returns health metrics WITHOUT mutating T_img
        val_resp = client.post("/api/validate", files=normal_files[:3])
        assert val_resp.status_code == 200
        val_data = val_resp.json()
        assert val_data["frames_kept"] == 3
        assert val_data["frames_dropped"] == 0
        assert val_data["confirmed"] is False
        assert "margin" in val_data
        assert "tau_CLS" in val_data
        assert "false_reject_rate" in val_data
        assert client.get("/api/config").json()["T_img"] == t_img_before

        # Confirm updates T_img
        conf_resp = client.post("/api/validate/confirm")
        assert conf_resp.status_code == 200
        assert conf_resp.json()["confirmed"] is True
        assert client.get("/api/config").json()["T_img"] == conf_resp.json()["t_img"]

        # Empty-mat calibration endpoint + threshold_scale on /api/inspect
        mat_img = np.full((360, 440, 3), 110, dtype=np.uint8)
        mat_files = [("files", ("mat.png", _encode_png_bytes(mat_img), "image/png"))]
        mat_resp = client.post("/api/calibrate/empty-mat", files=mat_files)
        assert mat_resp.status_code == 200
        assert mat_resp.json()["empty_mat_calibrated"] is True

        scaled_resp = client.post(
            "/api/inspect",
            data={"threshold_scale": "1.25"},
            files={"file": ("scaled.png", _encode_png_bytes(_make_normal_toy(11)), "image/png")},
        )
        assert scaled_resp.status_code == 200


def test_audit_db_creates_missing_snapshot_and_csv_dirs(tmp_path: Path) -> None:
    nested_db = tmp_path / "missing_a" / "nested_b" / "audit.db"
    db = AuditDatabase(db_path=nested_db)
    db.record_inspection(
        product_name="toy_gear",
        generation_id="gen_1",
        verdict="REJECT",
        anomaly_score=0.5,
        severity="HIGH",
        glare_percentage=0.0,
        glare_warning=False,
        preprocess_ms=1.0,
        inference_ms=2.0,
        scoring_ms=1.0,
        total_ms=4.0,
        bounding_boxes=[],
    )

    snap_dir = tmp_path / "nonexistent_snaps" / "sub"
    snap_path = save_reject_snapshot(
        image_bgr=_make_defective_toy(),
        product_name="toy_gear",
        verdict="REJECT",
        snapshot_dir=snap_dir,
        inspection_id=1,
    )
    assert snap_path.exists()

    csv_path = tmp_path / "nonexistent_csv" / "out" / "audit.csv"
    export_inspections_csv_to_file(db, csv_path)
    assert csv_path.exists()
    assert "toy_gear" in csv_path.read_text(encoding="utf-8")


def test_grinch_replay_mode_on_folder(tmp_path: Path) -> None:
    normal_dir = tmp_path / "normal_clip"
    replay_dir = tmp_path / "replay_clip"
    normal_dir.mkdir()
    replay_dir.mkdir()

    for i in range(4):
        cv2.imwrite(str(normal_dir / f"n_{i}.png"), _make_normal_toy(i))
    cv2.imwrite(str(replay_dir / "f0.png"), _make_normal_toy(10))
    cv2.imwrite(str(replay_dir / "f1.png"), _make_defective_toy())

    args = parse_args(["-replay", str(replay_dir), "--normal_dir", str(normal_dir)])
    assert args.replay == replay_dir

    extractor = DINOv2FeatureExtractor(
        model_cfg=ModelConfig(pretrained=False, device="cpu"),
        model_loader=lambda *_, **__: SpatialFeatureDummyViT(),
    )
    summary = run_replay(
        replay_source=args.replay,
        normal_dir=args.normal_dir,
        extractor=extractor,
    )
    assert summary["frames_processed"] == 2
    assert summary["verdict_counts"].get("PASS", 0) >= 1


def test_circular_crop_empty_mat_ref_cls_filter_and_block_holdout() -> None:
    # Circular crop + disc patch mask
    img = np.full((336, 336, 3), 120, dtype=np.uint8)
    cropped, disc_mask = apply_circular_crop(img, fill_color=(50, 50, 50))
    assert cropped[0, 0].tolist() == [50, 50, 50]
    assert int(disc_mask[168, 168]) == 255
    patch_mask = compute_disc_patch_mask((24, 24))
    assert patch_mask.shape == (24, 24)
    assert 400 < int(patch_mask.sum()) < 576

    # Empty-mat reference + foreground mask
    empty_frames = [np.full((120, 120, 3), 100, dtype=np.uint8) for _ in range(3)]
    ref = compute_empty_mat_reference(empty_frames)
    with_obj = ref.copy()
    cv2.rectangle(with_obj, (40, 40), (80, 80), (20, 180, 30), -1)
    fg = compute_foreground_mask_from_reference(with_obj, ref)
    assert int(fg[60, 60]) == 255
    assert int(fg[5, 5]) == 0

    # Rotation augmentation
    rots = augment_frame_rotations(with_obj, rot_steps=8)
    assert len(rots) == 8

    # [CLS] outlier filter & centroid
    normal_vec = torch.tensor([1.0, 0.0, 0.0, 0.0])
    tokens = [normal_vec.clone() for _ in range(12)] + [torch.tensor([0.0, 1.0, 0.0, 0.0])]
    kept, dropped = filter_cls_outliers(tokens)
    assert len(kept) == 12
    assert dropped == [12]
    centroid = compute_cls_centroid([tokens[i] for i in kept])
    assert float(torch.linalg.norm(centroid)) == 1.0

    # Block holdout calibration (T_img, T_loc, [CLS] limits)
    thresholds, cls_limits = calibrate_block_holdout_thresholds(
        held_out_image_scores=[0.08, 0.09, 0.10, 0.11],
        held_out_max_patch_scores=[0.12, 0.14],
        held_out_cls_sims=[0.92, 0.94, 0.93, 0.95],
        t_floor=0.02,
    )
    assert thresholds.reject_threshold >= 0.11 * 1.2 - 1e-6
    assert thresholds.t_loc == 1.05 * 0.14
    assert cls_limits is not None
    assert cls_limits["tau_hard"] < cls_limits["tau_CLS"] < 0.92


def test_heatmap_alpha_zero_below_threshold_and_disc_object_masked() -> None:
    from postprocess import build_heatmap_rgba_and_overlay

    orig = np.full((240, 240, 3), 100, dtype=np.uint8)
    upsampled = np.full((240, 240), 0.05, dtype=np.float32)
    # High score inside object/disc, low score elsewhere
    upsampled[100:140, 100:140] = 0.60
    obj_mask = np.zeros((240, 240), dtype=np.uint8)
    obj_mask[80:160, 80:160] = 255
    disc_mask = np.zeros((240, 240), dtype=np.uint8)
    cv2.circle(disc_mask, (120, 120), 100, 255, -1)

    bgra, _ = build_heatmap_rgba_and_overlay(
        original_bgr=orig,
        upsampled_roi_map=upsampled,
        roi_coords=(0, 0, 240, 240),
        ood_threshold=0.8,
        object_mask=obj_mask,
        disc_mask=disc_mask,
    )
    # Outside object mask -> transparent (0)
    assert int(bgra[20, 20, 3]) == 0
    # Low-score pixel inside object -> transparent (0, no +25 offset)
    assert int(bgra[85, 85, 3]) == 0
    # High-score defect pixel inside object -> visible (> 0)
    assert int(bgra[120, 120, 3]) > 0
