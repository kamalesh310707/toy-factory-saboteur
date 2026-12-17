"""FastAPI backend entrypoint for The Toy Factory Saboteur.

Connects preprocessing, frozen DINOv2-S feature extraction, normal memory-bank
enrollment/calibration, anomaly post-processing, SQLite audit logging, and
static frontend serving under a single concurrency-safe API server.
"""

from __future__ import annotations

import base64
from contextlib import asynccontextmanager
import json
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, List, Optional

import cv2
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
import torch

from audit_db import AuditDatabase, save_reject_snapshot
from camera import CameraError, CameraManager, probe_usb_cameras
from config import AppConfig, CONFIG
from engine_dinov2 import DINOv2EngineError, DINOv2FeatureExtractor
from gating import GatingMachine, estimate_foreground_mask
from memory_bank import (
    InsufficientEnrollmentDataError,
    MemoryBankBuilder,
    MemoryBankError,
    NormalMemoryBank,
    augment_frame_rotations,
    compute_cls_centroid,
    filter_cls_outliers,
)
from postprocess import (
    CalibratedThresholds,
    PostprocessError,
    build_heatmap_rgba_and_overlay,
    calibrate_block_holdout_thresholds,
    calibrate_thresholds,
    compute_patch_anomaly_map,
    postprocess_from_patch_map,
)
from preprocess import (
    ImageValidationError,
    compute_empty_mat_reference,
    compute_foreground_mask_from_reference,
    extract_roi,
    preprocess_image,
)


MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB per uploaded image


class EngineStatusResponse(BaseModel):
    loaded: bool
    model_name: str
    device: str
    input_size: int
    patch_size: int
    feature_layers: List[int]
    pretrained: bool


class CalibrationStatusResponse(BaseModel):
    calibrated: bool
    product_name: Optional[str] = None
    generation_id: Optional[str] = None
    num_frames_received: Optional[int] = None
    num_training_frames: Optional[int] = None
    num_holdout_frames: Optional[int] = None
    vectors_per_layer: Optional[Dict[str, int]] = None
    memory_megabytes: Optional[float] = None
    thresholds: Optional[Dict[str, float]] = None
    created_at: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    engine: EngineStatusResponse
    calibration: CalibrationStatusResponse


class StatsResponse(BaseModel):
    total: int
    pass_count: int = Field(alias="pass")
    reject_count: int = Field(alias="reject")
    ood_count: int = Field(alias="ood")
    calibration: CalibrationStatusResponse

    model_config = {"populate_by_name": True}


class CameraConnectRequest(BaseModel):
    mode: str = "usb"  # "usb" or "droidcam"
    usb_index: int = 0
    droidcam_url: Optional[str] = None
    width: int = 1280
    height: int = 720
    lock_exposure: bool = True


class BackendRuntimeState:
    """Shared application runtime state with serialized model inference."""

    def __init__(
        self,
        app_cfg: AppConfig,
        extractor: Optional[DINOv2FeatureExtractor] = None,
        audit_db: Optional[AuditDatabase] = None,
    ) -> None:
        self.cfg = app_cfg
        self.audit_db = audit_db or AuditDatabase(db_path=app_cfg.db_path)
        self.extractor = extractor or DINOv2FeatureExtractor(model_cfg=app_cfg.model)
        self.inference_lock = threading.Lock()

        self.memory_bank: Optional[NormalMemoryBank] = None
        self.thresholds: Optional[CalibratedThresholds] = None
        self.calibration_info: Optional[Dict[str, Any]] = None
        self.pending_validation: Optional[Dict[str, Any]] = None
        self.cls_centroid: Optional[Any] = None
        self.empty_mat_ref: Optional[np.ndarray] = None
        self.gating_machine = GatingMachine(
            scoring_cfg=app_cfg.scoring,
            gating_cfg=app_cfg.gating,
        )
        self.camera_manager = CameraManager()

    def load_persisted_calibration(self) -> None:
        """Restore the latest saved memory bank and thresholds on startup if present."""
        latest = self.audit_db.get_latest_calibration()
        if latest is None:
            return

        bank_path = Path(latest["bank_path"])
        if not bank_path.exists():
            return

        try:
            bank = NormalMemoryBank.load(
                bank_path,
                expected_model_cfg=self.cfg.model,
            )
            th = latest["thresholds"]
            thresholds = CalibratedThresholds(
                normal_reference_score=float(th["normal_reference"]),
                reject_threshold=float(th["reject"]),
                ood_threshold=float(th["ood"]),
                num_holdout_samples=int(latest["num_holdout_frames"]),
            )
        except Exception:
            self.memory_bank = None
            self.thresholds = None
            self.calibration_info = None
            return

        self.memory_bank = bank
        self.thresholds = thresholds
        self.calibration_info = latest

    def get_calibration_status(self) -> CalibrationStatusResponse:
        """Return current calibration state without inventing unconfirmed values."""
        if self.memory_bank is None or self.thresholds is None or self.calibration_info is None:
            return CalibrationStatusResponse(calibrated=False)

        stats = self.memory_bank.get_memory_stats()
        return CalibrationStatusResponse(
            calibrated=True,
            product_name=self.calibration_info.get("product_name"),
            generation_id=self.memory_bank.metadata.generation_id,
            num_frames_received=self.calibration_info.get("num_frames_received"),
            num_training_frames=self.memory_bank.metadata.num_training_frames,
            num_holdout_frames=self.memory_bank.metadata.num_holdout_frames,
            vectors_per_layer={str(k): int(v) for k, v in stats.vectors_per_layer.items()},
            memory_megabytes=round(stats.total_megabytes, 4),
            thresholds=self.thresholds.to_dict(),
            created_at=self.memory_bank.metadata.created_at,
        )


def _sanitize_sku_dir_name(product_name: str) -> str:
    """Convert an arbitrary product/SKU label into a safe directory name."""
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", product_name.strip()).strip("._-")
    return cleaned or "default"


def _decode_upload_bytes(raw_bytes: bytes, filename: str) -> np.ndarray:
    """Validate uploaded byte payload and decode it into an OpenCV numpy array."""
    if not raw_bytes:
        raise HTTPException(status_code=400, detail=f"Uploaded file '{filename}' is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded file '{filename}' exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
        )

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise HTTPException(
            status_code=400,
            detail=f"Uploaded file '{filename}' is not a valid or readable image.",
        )
    return decoded


def _encode_png_data_uri(image_bgra_or_bgr: np.ndarray) -> str:
    """Encode a BGR/BGRA OpenCV array as a PNG base64 data URI."""
    ok, buf = cv2.imencode(".png", image_bgra_or_bgr)
    if not ok:
        raise RuntimeError("Failed to encode PNG overlay image.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _build_visual_overlays(
    original_bgr: np.ndarray,
    enhanced_rgb: np.ndarray,
    roi_coords: Tuple[int, int, int, int],
    upsampled_roi_map: np.ndarray,
    ood_threshold: float,
    glare_mask: Optional[np.ndarray],
    object_mask: Optional[np.ndarray] = None,
    disc_mask: Optional[np.ndarray] = None,
) -> Tuple[str, str]:
    """Create full-frame aligned processed_image and transparent RGBA heatmap_image data URIs."""
    rx1, ry1, rx2, ry2 = roi_coords
    roi_w = max(1, rx2 - rx1)
    roi_h = max(1, ry2 - ry1)

    processed_bgr = original_bgr.copy()
    enhanced_bgr = cv2.cvtColor(enhanced_rgb, cv2.COLOR_RGB2BGR)
    if enhanced_bgr.shape[:2] == (roi_h, roi_w):
        processed_bgr[ry1:ry2, rx1:rx2] = enhanced_bgr
    cv2.rectangle(processed_bgr, (rx1, ry1), (max(rx1, rx2 - 1), max(ry1, ry2 - 1)), (56, 189, 248), 2)

    heatmap_bgra, _ = build_heatmap_rgba_and_overlay(
        original_bgr=original_bgr,
        upsampled_roi_map=upsampled_roi_map,
        roi_coords=roi_coords,
        ood_threshold=ood_threshold,
        overlay_alpha=0.0,
        glare_mask=glare_mask,
        object_mask=object_mask,
        disc_mask=disc_mask,
    )
    return _encode_png_data_uri(processed_bgr), _encode_png_data_uri(heatmap_bgra)


def _calibrate_sync(
    state: BackendRuntimeState,
    product_name: str,
    decoded_frames: List[Tuple[str, np.ndarray]],
    rot_aug: bool = False,
) -> Dict[str, Any]:
    """Run synchronous preprocessing, feature extraction, bank building, and calibration."""
    with state.inference_lock:
        enrolled_samples = []
        cls_tokens = []
        for idx, (filename, frame_arr) in enumerate(decoded_frames):
            frames_to_enroll = (
                augment_frame_rotations(frame_arr, rot_steps=state.cfg.model.rot_steps)
                if rot_aug
                else [frame_arr]
            )
            for r_idx, f_bgr in enumerate(frames_to_enroll):
                prep = preprocess_image(
                    f_bgr,
                    preprocess_cfg=state.cfg.preprocess,
                    model_cfg=state.cfg.model,
                    input_color_space="BGR",
                    add_batch_dim=True,
                    circular_crop=True,
                )
                feat_res = state.extractor.extract_features(prep.tensor)
                enrolled_samples.append((f"{idx:04d}_r{r_idx}_{filename}", feat_res))
                cls_tok = state.extractor.extract_cls_token(prep.tensor)
                if cls_tok is not None:
                    cls_tokens.append(cls_tok.squeeze(0))

        if len(cls_tokens) == len(enrolled_samples) and len(cls_tokens) >= 12:
            kept_idx, _ = filter_cls_outliers(cls_tokens)
            if len(kept_idx) >= 2:
                enrolled_samples = [enrolled_samples[i] for i in kept_idx]
                cls_tokens = [cls_tokens[i] for i in kept_idx]

        state.cls_centroid = compute_cls_centroid(cls_tokens) if cls_tokens else None

        builder = MemoryBankBuilder(
            model_cfg=state.cfg.model,
            scoring_cfg=state.cfg.scoring,
        )
        build_res = builder.build(enrolled_samples)

        holdout_img_scores: List[float] = []
        holdout_max_patches: List[float] = []
        for h_sample in build_res.holdout_samples:
            pmap, score = compute_patch_anomaly_map(
                features=h_sample.features,
                memory_bank=build_res.memory_bank,
                glare_mask=None,
                scoring_cfg=state.cfg.scoring,
            )
            holdout_img_scores.append(score)
            holdout_max_patches.append(float(np.max(pmap)))

        if holdout_img_scores:
            thresholds, _ = calibrate_block_holdout_thresholds(
                held_out_image_scores=holdout_img_scores,
                held_out_max_patch_scores=holdout_max_patches,
                t_floor=state.cfg.scoring.T_floor,
                ood_multiplier=state.cfg.scoring.ood_multiplier,
            )
        else:
            thresholds = calibrate_thresholds(
                memory_bank=build_res.memory_bank,
                holdout_samples=build_res.holdout_samples,
                scoring_cfg=state.cfg.scoring,
            )

        bank_dir = state.cfg.memory_bank_dir / _sanitize_sku_dir_name(product_name)
        build_res.memory_bank.save(bank_dir)
        (bank_dir / "thresholds.json").write_text(
            json.dumps(thresholds.to_dict(), indent=2), encoding="utf-8"
        )
        if state.cls_centroid is not None:
            torch.save(state.cls_centroid.cpu(), bank_dir / "cls_centroid.pt")

        stats = build_res.memory_bank.get_memory_stats()
        generation_id = build_res.memory_bank.metadata.generation_id or ""
        device_str = str(state.extractor.device)

        state.audit_db.record_calibration(
            product_name=product_name,
            generation_id=generation_id,
            bank_path=str(bank_dir),
            num_frames_received=len(decoded_frames),
            num_training_frames=build_res.memory_bank.metadata.num_training_frames,
            num_holdout_frames=build_res.memory_bank.metadata.num_holdout_frames,
            vectors_per_layer=stats.vectors_per_layer,
            memory_megabytes=stats.total_megabytes,
            normal_reference_score=thresholds.normal_reference_score,
            reject_threshold=thresholds.reject_threshold,
            ood_threshold=thresholds.ood_threshold,
            device=device_str,
            created_at=build_res.memory_bank.metadata.created_at,
        )

        state.memory_bank = build_res.memory_bank
        state.thresholds = thresholds
        state.gating_machine.reset()
        state.calibration_info = {
            "product_name": product_name,
            "generation_id": generation_id,
            "bank_path": str(bank_dir),
            "num_frames_received": len(decoded_frames),
            "num_training_frames": build_res.memory_bank.metadata.num_training_frames,
            "num_holdout_frames": build_res.memory_bank.metadata.num_holdout_frames,
            "vectors_per_layer": {str(k): int(v) for k, v in stats.vectors_per_layer.items()},
            "memory_megabytes": stats.total_megabytes,
            "thresholds": thresholds.to_dict(),
            "device": device_str,
            "created_at": build_res.memory_bank.metadata.created_at,
        }

        return {
            "calibrated": True,
            "product_name": product_name,
            "generation_id": generation_id,
            "num_frames_received": len(decoded_frames),
            "num_training_frames": build_res.memory_bank.metadata.num_training_frames,
            "num_holdout_frames": build_res.memory_bank.metadata.num_holdout_frames,
            "vectors_per_layer": {str(k): int(v) for k, v in stats.vectors_per_layer.items()},
            "memory_megabytes": round(stats.total_megabytes, 4),
            "thresholds": thresholds.to_dict(),
            "device": device_str,
            "created_at": build_res.memory_bank.metadata.created_at,
        }


def _list_saved_profiles(state: BackendRuntimeState) -> List[Dict[str, Any]]:
    """List all persisted memory-bank profiles under state.cfg.memory_bank_dir."""
    root = state.cfg.memory_bank_dir
    if not root.exists():
        return []
    profiles: List[Dict[str, Any]] = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if not (d / "CURRENT").exists():
            continue
        thr_path = d / "thresholds.json"
        thr_data = json.loads(thr_path.read_text(encoding="utf-8")) if thr_path.exists() else None
        profiles.append(
            {
                "product_name": d.name,
                "bank_path": str(d),
                "has_cls_centroid": (d / "cls_centroid.pt").exists(),
                "thresholds": thr_data,
            }
        )
    return profiles


def _load_profile_sync(state: BackendRuntimeState, product_name: str) -> Dict[str, Any]:
    """Load a persisted memory-bank profile (bank, thresholds, CLS centroid) into runtime state."""
    bank_dir = state.cfg.memory_bank_dir / _sanitize_sku_dir_name(product_name)
    if not bank_dir.exists() or not (bank_dir / "CURRENT").exists():
        raise HTTPException(status_code=404, detail=f"Saved profile '{product_name}' not found.")

    with state.inference_lock:
        bank = NormalMemoryBank.load(
            bank_dir,
            expected_model_cfg=state.cfg.model,
        )
        thr_path = bank_dir / "thresholds.json"
        if thr_path.exists():
            td = json.loads(thr_path.read_text(encoding="utf-8"))
            thresholds = CalibratedThresholds(
                normal_reference_score=float(td.get("normal_reference", 0.10)),
                reject_threshold=float(td.get("reject", 0.20)),
                ood_threshold=float(td.get("ood", 0.35)),
                num_holdout_samples=int(td.get("num_holdout_samples", 1)),
                t_loc=float(td["t_loc"]) if "t_loc" in td else None,
            )
        else:
            thresholds = CalibratedThresholds(0.10, 0.20, 0.35, num_holdout_samples=1)

        centroid_path = bank_dir / "cls_centroid.pt"
        state.cls_centroid = (
            torch.load(centroid_path, map_location="cpu", weights_only=True)
            if centroid_path.exists()
            else None
        )
        state.memory_bank = bank
        state.thresholds = thresholds
        state.gating_machine.reset()
        stats = bank.get_memory_stats()
        state.calibration_info = {
            "product_name": product_name,
            "generation_id": bank.metadata.generation_id,
            "bank_path": str(bank_dir),
            "num_frames_received": bank.metadata.num_training_frames + bank.metadata.num_holdout_frames,
            "num_training_frames": bank.metadata.num_training_frames,
            "num_holdout_frames": bank.metadata.num_holdout_frames,
            "vectors_per_layer": {str(k): int(v) for k, v in stats.vectors_per_layer.items()},
            "memory_megabytes": stats.total_megabytes,
            "thresholds": thresholds.to_dict(),
            "device": str(state.extractor.device),
            "created_at": bank.metadata.created_at,
        }
        return state.get_calibration_status().model_dump()


def _auto_select_profile_sync(
    state: BackendRuntimeState,
    frame_arr: np.ndarray,
) -> Dict[str, Any]:
    """Match an input frame's [CLS] token against all saved profiles and activate the best match."""
    profiles = _list_saved_profiles(state)
    with_cls = [p for p in profiles if p["has_cls_centroid"]]
    if not with_cls:
        raise HTTPException(
            status_code=409,
            detail="No saved profiles with [CLS] centroids found for auto-selection.",
        )

    prep = preprocess_image(
        frame_arr,
        preprocess_cfg=state.cfg.preprocess,
        model_cfg=state.cfg.model,
        input_color_space="BGR",
        add_batch_dim=True,
        circular_crop=True,
    )
    live_cls = state.extractor.extract_cls_token(prep.tensor)
    if live_cls is None:
        raise HTTPException(status_code=500, detail="Backbone does not expose [CLS] token.")
    q = live_cls.squeeze(0).cpu()

    best_name = with_cls[0]["product_name"]
    best_sim = -1.0
    scores: Dict[str, float] = {}
    for p in with_cls:
        c_vec = torch.load(Path(p["bank_path"]) / "cls_centroid.pt", map_location="cpu", weights_only=True)
        sim = float((q @ c_vec).item())
        scores[p["product_name"]] = round(sim, 4)
        if sim > best_sim:
            best_sim = sim
            best_name = p["product_name"]

    cal_status = _load_profile_sync(state, best_name)
    return {
        "selected_product": best_name,
        "similarity": round(best_sim, 4),
        "scores": scores,
        "calibration": cal_status,
    }


def _inspect_sync(
    state: BackendRuntimeState,
    frame_arr: np.ndarray,
    requested_product: Optional[str],
    image_ref: Optional[str] = None,
    stream: bool = False,
    threshold_scale: float = 1.0,
) -> Dict[str, Any]:
    """Run synchronous preprocessing, feature extraction, scoring, and SQLite logging."""
    if requested_product and requested_product.strip().lower() == "auto":
        auto_res = _auto_select_profile_sync(state, frame_arr)
        requested_product = auto_res["selected_product"]
    elif requested_product and requested_product.strip():
        target_sku = requested_product.strip()
        active_sku = (state.calibration_info or {}).get("product_name")
        if target_sku != active_sku:
            candidate_dir = state.cfg.memory_bank_dir / _sanitize_sku_dir_name(target_sku)
            if (candidate_dir / "CURRENT").exists():
                _load_profile_sync(state, target_sku)

    with state.inference_lock:
        if state.memory_bank is None or state.thresholds is None:
            raise HTTPException(
                status_code=409,
                detail="System is not calibrated yet. Enroll normal frames via /api/calibrate first.",
            )

        t0 = time.perf_counter()
        prep = preprocess_image(
            frame_arr,
            preprocess_cfg=state.cfg.preprocess,
            model_cfg=state.cfg.model,
            input_color_space="BGR",
            add_batch_dim=True,
            circular_crop=True,
        )
        t1 = time.perf_counter()

        feat_res = state.extractor.extract_features(prep.tensor)
        cls_sim: Optional[float] = None
        if state.cls_centroid is not None:
            live_cls = state.extractor.extract_cls_token(prep.tensor)
            if live_cls is not None:
                cls_sim = float(
                    (live_cls.squeeze(0).cpu() @ state.cls_centroid.cpu()).item()
                )
        t2 = time.perf_counter()

        scale = max(0.5, min(2.0, float(threshold_scale)))
        active_thresholds = (
            state.thresholds
            if abs(scale - 1.0) < 1e-6
            else CalibratedThresholds(
                normal_reference_score=state.thresholds.normal_reference_score,
                reject_threshold=state.thresholds.reject_threshold * scale,
                ood_threshold=state.thresholds.ood_threshold,
                num_holdout_samples=state.thresholds.num_holdout_samples,
                t_loc=state.thresholds.t_loc,
            )
        )
        fg_mask = (
            compute_foreground_mask_from_reference(prep.roi_bgr, state.empty_mat_ref)
            if state.empty_mat_ref is not None
            else estimate_foreground_mask(prep.roi_bgr)
        )
        obj_mask = fg_mask if state.empty_mat_ref is not None else None
        fg_area_px = int(np.sum(fg_mask > 0))

        patch_map, image_score = compute_patch_anomaly_map(
            features=feat_res,
            memory_bank=state.memory_bank,
            glare_mask=prep.glare.glare_mask,
            scoring_cfg=state.cfg.scoring,
            object_mask=obj_mask,
            disc_mask=prep.disc_mask,
        )
        anomaly, upsampled_roi_map = postprocess_from_patch_map(
            patch_map=patch_map,
            image_score=image_score,
            thresholds=active_thresholds,
            roi_coords=prep.roi_coords,
            roi_shape=prep.roi_bgr.shape[:2],
            glare=prep.glare,
            scoring_cfg=state.cfg.scoring,
            object_foreground_area_px=fg_area_px,
            object_mask=obj_mask,
            disc_mask=prep.disc_mask,
        )
        processed_uri, heatmap_uri = _build_visual_overlays(
            original_bgr=prep.original_bgr,
            enhanced_rgb=prep.enhanced_rgb,
            roi_coords=prep.roi_coords,
            upsampled_roi_map=upsampled_roi_map,
            ood_threshold=active_thresholds.ood_threshold,
            glare_mask=prep.glare.glare_mask,
            object_mask=obj_mask,
            disc_mask=prep.disc_mask,
        )
        gating_decision = state.gating_machine.evaluate_frame(
            roi_bgr=prep.roi_bgr,
            glare_mask=prep.glare.glare_mask,
            anomaly_score=anomaly.anomaly_score,
            anomalous_patch_ratio=anomaly.anomalous_patch_ratio,
            reject_threshold=active_thresholds.reject_threshold,
            cls_similarity=cls_sim,
            foreground_mask=fg_mask,
            apply_hysteresis=stream,
            track_motion=stream,
            allow_intrusion=(state.empty_mat_ref is not None),
        )
        t3 = time.perf_counter()

        preprocess_ms = (t1 - t0) * 1000.0
        inference_ms = (t2 - t1) * 1000.0
        scoring_ms = (t3 - t2) * 1000.0
        total_ms = (t3 - t0) * 1000.0

        active_product = (
            requested_product.strip()
            if requested_product and requested_product.strip()
            else (state.calibration_info or {}).get("product_name", "default")
        )
        generation_id = state.memory_bank.metadata.generation_id
        bbox_dicts = [b.to_dict() for b in anomaly.bounding_boxes]

        row_id, timestamp = state.audit_db.record_inspection(
            product_name=active_product,
            generation_id=generation_id,
            verdict=anomaly.verdict,
            anomaly_score=anomaly.anomaly_score,
            severity=anomaly.severity,
            glare_percentage=anomaly.glare_percentage,
            glare_warning=anomaly.glare_warning,
            preprocess_ms=preprocess_ms,
            inference_ms=inference_ms,
            scoring_ms=scoring_ms,
            total_ms=total_ms,
            bounding_boxes=bbox_dicts,
            image_ref=image_ref,
        )

        snapshot_path: Optional[str] = None
        if anomaly.verdict in ("REJECT", "OOD"):
            saved_path = save_reject_snapshot(
                image_bgr=prep.original_bgr,
                product_name=active_product,
                verdict=anomaly.verdict,
                snapshot_dir=state.cfg.db_path.parent / "reject_snapshots",
                inspection_id=row_id,
            )
            snapshot_path = str(saved_path)

        orig_h, orig_w = prep.original_bgr.shape[:2]
        anomaly_payload = anomaly.to_dict()
        return {
            "id": row_id,
            "timestamp": timestamp,
            "product_name": active_product,
            "generation_id": generation_id,
            **anomaly_payload,
            "latency_ms": {
                "preprocess": round(preprocess_ms, 2),
                "inference": round(inference_ms, 2),
                "scoring": round(scoring_ms, 2),
                "total": round(total_ms, 2),
            },
            "image_width": orig_w,
            "image_height": orig_h,
            "roi_coords": list(prep.roi_coords),
            "heatmap_image": heatmap_uri,
            "processed_image": processed_uri,
            "gating_state": gating_decision.state.value,
            "gating": gating_decision.to_dict(),
            "snapshot_path": snapshot_path,
        }


def _validate_sync(
    state: BackendRuntimeState,
    decoded_frames: List[Tuple[str, np.ndarray]],
) -> Dict[str, Any]:
    """Run 5s validation scoring on normal frames without mutating active T_img until confirmed."""
    with state.inference_lock:
        if state.memory_bank is None or state.thresholds is None:
            raise HTTPException(
                status_code=409,
                detail="System is not calibrated yet. Enroll normal frames via /api/calibrate first.",
            )

        kept_scores: List[float] = []
        frames_dropped = 0
        for _, frame_arr in decoded_frames:
            try:
                prep = preprocess_image(
                    frame_arr,
                    preprocess_cfg=state.cfg.preprocess,
                    model_cfg=state.cfg.model,
                    input_color_space="BGR",
                    add_batch_dim=True,
                )
                if prep.glare.excessive_glare:
                    frames_dropped += 1
                    continue
                feat_res = state.extractor.extract_features(prep.tensor)
                _, score = compute_patch_anomaly_map(
                    features=feat_res,
                    memory_bank=state.memory_bank,
                    glare_mask=prep.glare.glare_mask,
                    scoring_cfg=state.cfg.scoring,
                )
                kept_scores.append(float(score))
            except ImageValidationError:
                frames_dropped += 1

        if not kept_scores:
            raise HTTPException(
                status_code=400,
                detail="All validation frames were dropped (invalid or excessive glare).",
            )

        quantile = max(0.5, min(1.0, float(state.cfg.scoring.pass_quantile)))
        val_ref = max(float(np.quantile(kept_scores, quantile)), 1e-4)
        proposed_t_img = max(
            val_ref * float(state.cfg.scoring.reject_multiplier),
            float(state.cfg.scoring.T_floor),
        )
        current_t_img = max(
            float(state.thresholds.reject_threshold),
            float(state.cfg.scoring.T_floor),
        )
        false_rejects = sum(1 for s in kept_scores if s > current_t_img)
        false_reject_rate = float(false_rejects) / float(len(kept_scores))
        max_score = float(max(kept_scores))
        margin = float(proposed_t_img - max_score)

        pending = {
            "frames_received": len(decoded_frames),
            "frames_kept": len(kept_scores),
            "frames_dropped": frames_dropped,
            "current_t_img": round(current_t_img, 6),
            "proposed_t_img": round(proposed_t_img, 6),
            "t_img": round(current_t_img, 6),
            "margin": round(margin, 6),
            "tau_CLS": float(state.cfg.scoring.tau_CLS),
            "false_reject_rate": round(false_reject_rate, 4),
            "confirmed": False,
        }
        state.pending_validation = pending
        return pending


def create_app(
    app_cfg: AppConfig = CONFIG,
    extractor: Optional[DINOv2FeatureExtractor] = None,
    audit_db: Optional[AuditDatabase] = None,
) -> FastAPI:
    """Create and configure the FastAPI application with injected or default state."""
    runtime_state = BackendRuntimeState(
        app_cfg=app_cfg,
        extractor=extractor,
        audit_db=audit_db,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        runtime_state.load_persisted_calibration()
        yield
        runtime_state.camera_manager.disconnect()

    application = FastAPI(
        title="The Toy Factory Saboteur API",
        description="Real-time, defect-label-free industrial visual inspection powered by frozen DINOv2-S.",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.state.runtime = runtime_state

    # Restrict CORS to local development origins and file:// previewing.
    application.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$|^null$",
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @application.get("/api/health", response_model=HealthResponse, tags=["System"])
    @application.get("/api/status", response_model=HealthResponse, tags=["System"])
    @application.get("/status", response_model=HealthResponse, tags=["System"])
    def get_health() -> HealthResponse:
        """Report backend status, DINOv2-S engine readiness, compute device, and calibration state."""
        ext = runtime_state.extractor
        return HealthResponse(
            status="online",
            engine=EngineStatusResponse(
                loaded=ext.is_loaded,
                model_name=ext.config.model_name,
                device=str(ext.device),
                input_size=ext.config.input_size,
                patch_size=ext.config.patch_size,
                feature_layers=list(ext.config.feature_layers),
                pretrained=ext.config.pretrained,
            ),
            calibration=runtime_state.get_calibration_status(),
        )

    @application.get("/api/stats", response_model=StatsResponse, tags=["Audit"])
    def get_stats() -> StatsResponse:
        """Return actual SQLite inspection counts (PASS/REJECT/OOD) and calibration metadata."""
        counts = runtime_state.audit_db.get_stats()
        return StatsResponse(
            total=counts["total"],
            **{
                "pass": counts["pass"],
                "reject": counts["reject"],
                "ood": counts["ood"],
            },
            calibration=runtime_state.get_calibration_status(),
        )

    @application.post("/api/calibrate", tags=["Inspection"])
    async def calibrate_product(
        product_name: str = Form(..., min_length=1, max_length=120),
        files: List[UploadFile] = File(...),
        rot_aug: bool = Form(False),
    ) -> Dict[str, Any]:
        """Enroll normal product frames, build a memory bank, calibrate holdout thresholds, and persist."""
        sku = product_name.strip()
        if not sku:
            raise HTTPException(status_code=422, detail="product_name cannot be blank.")
        if len(files) < 2 and runtime_state.cfg.scoring.calibration_holdout_ratio > 0.0:
            raise HTTPException(
                status_code=422,
                detail="At least 2 normal images are required for training + holdout calibration.",
            )

        decoded_frames: List[Tuple[str, np.ndarray]] = []
        for idx, upload in enumerate(files):
            raw = await upload.read()
            fname = upload.filename or f"normal_{idx}.png"
            decoded_frames.append((fname, _decode_upload_bytes(raw, fname)))

        try:
            return await run_in_threadpool(_calibrate_sync, runtime_state, sku, decoded_frames, rot_aug)
        except (ImageValidationError, InsufficientEnrollmentDataError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except DINOv2EngineError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"AI engine unavailable: {exc}",
            ) from exc
        except (MemoryBankError, PostprocessError) as exc:
            raise HTTPException(status_code=500, detail=f"Calibration failed: {exc}") from exc

    @application.get("/api/calibrations", tags=["Inspection"])
    def list_calibrations() -> Dict[str, Any]:
        """List all saved / pre-calibrated SKU profiles."""
        active = (runtime_state.calibration_info or {}).get("product_name")
        return {
            "active_product": active,
            "profiles": _list_saved_profiles(runtime_state),
        }

    @application.post("/api/calibrations/load", tags=["Inspection"])
    async def load_calibration_profile(product_name: str = Form(...)) -> Dict[str, Any]:
        """Switch active calibration to a saved/pre-calibrated SKU profile."""
        return await run_in_threadpool(_load_profile_sync, runtime_state, product_name.strip())

    @application.post("/api/calibrations/auto-select", tags=["Inspection"])
    async def auto_select_calibration(file: UploadFile = File(...)) -> Dict[str, Any]:
        """Automatically match an image to the closest pre-calibrated category via [CLS] similarity."""
        raw = await file.read()
        frame_arr = _decode_upload_bytes(raw, file.filename or "auto.png")
        return await run_in_threadpool(_auto_select_profile_sync, runtime_state, frame_arr)

    @application.post("/api/calibrate/empty-mat", tags=["Inspection"])
    async def calibrate_empty_mat(
        files: List[UploadFile] = File(...),
    ) -> Dict[str, Any]:
        """Capture 1-5 empty-mat frames to build the chroma-first foreground reference."""
        if not files:
            raise HTTPException(status_code=422, detail="At least 1 empty-mat frame is required.")
        roi_frames: List[np.ndarray] = []
        for idx, upload in enumerate(files[:5]):
            raw = await upload.read()
            bgr = _decode_upload_bytes(raw, upload.filename or f"mat_{idx}.png")
            roi_bgr, _ = extract_roi(bgr, cfg=runtime_state.cfg.preprocess)
            roi_frames.append(roi_bgr)
        with runtime_state.inference_lock:
            runtime_state.empty_mat_ref = compute_empty_mat_reference(roi_frames)
        return {
            "empty_mat_calibrated": True,
            "num_frames": len(roi_frames),
            "roi_shape": list(roi_frames[0].shape[:2]),
        }

    @application.post("/api/inspect", tags=["Inspection"])
    async def inspect_frame(
        file: UploadFile = File(...),
        product_name: Optional[str] = Form(None),
        stream: bool = Form(False),
        threshold_scale: float = Form(1.0),
    ) -> Dict[str, Any]:
        """Inspect an uploaded product image against the calibrated normal memory bank."""
        raw = await file.read()
        fname = file.filename or "frame.png"
        frame_arr = _decode_upload_bytes(raw, fname)

        try:
            return await run_in_threadpool(
                _inspect_sync, runtime_state, frame_arr, product_name, fname, stream, threshold_scale
            )
        except HTTPException:
            raise
        except ImageValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except DINOv2EngineError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"AI engine unavailable: {exc}",
            ) from exc
        except (MemoryBankError, PostprocessError) as exc:
            raise HTTPException(status_code=500, detail=f"Inspection scoring failed: {exc}") from exc

    @application.post("/api/validate", tags=["Inspection"])
    @application.post("/validate", tags=["Inspection"])
    async def validate_calibration(
        files: List[UploadFile] = File(...),
    ) -> Dict[str, Any]:
        """Run 5-second validation scoring without updating T_img until operator confirmation."""
        if not files:
            raise HTTPException(status_code=422, detail="At least 1 validation frame is required.")
        decoded_frames: List[Tuple[str, np.ndarray]] = []
        for idx, upload in enumerate(files):
            raw = await upload.read()
            fname = upload.filename or f"val_{idx}.png"
            decoded_frames.append((fname, _decode_upload_bytes(raw, fname)))
        return await run_in_threadpool(_validate_sync, runtime_state, decoded_frames)

    @application.post("/api/validate/confirm", tags=["Inspection"])
    @application.post("/validate/confirm", tags=["Inspection"])
    def confirm_validation() -> Dict[str, Any]:
        """Commit the pending validated T_img threshold after operator confirmation."""
        with runtime_state.inference_lock:
            if runtime_state.pending_validation is None or runtime_state.thresholds is None:
                raise HTTPException(
                    status_code=409,
                    detail="No pending validation result to confirm. Run /api/validate first.",
                )
            proposed = float(runtime_state.pending_validation["proposed_t_img"])
            old = runtime_state.thresholds
            new_ood = max(old.ood_threshold, proposed * 1.5, proposed + 1e-4)
            runtime_state.thresholds = CalibratedThresholds(
                normal_reference_score=old.normal_reference_score,
                reject_threshold=proposed,
                ood_threshold=new_ood,
                num_holdout_samples=old.num_holdout_samples,
            )
            confirmed_payload = {
                **runtime_state.pending_validation,
                "t_img": round(proposed, 6),
                "confirmed": True,
            }
            runtime_state.pending_validation = None
            return confirmed_payload

    @application.get("/api/config", tags=["System"])
    @application.get("/config", tags=["System"])
    def get_runtime_config() -> Dict[str, Any]:
        """Return active thresholds and gating configuration parameters."""
        s = runtime_state.cfg.scoring
        g = runtime_state.cfg.gating
        t_img = (
            max(float(runtime_state.thresholds.reject_threshold), float(s.T_floor))
            if runtime_state.thresholds is not None
            else float(s.T_floor)
        )
        return {
            "T_floor": s.T_floor,
            "T_img": t_img,
            "tau_CLS": s.tau_CLS,
            "tau_hard": s.tau_hard,
            "rot_steps": runtime_state.cfg.model.rot_steps,
            "coreset_N": s.coreset_N,
            "hysteresis_frames": g.hysteresis_frames,
        }

    @application.get("/api/camera/status", tags=["Camera"])
    def get_camera_status() -> Dict[str, Any]:
        """Return active backend USB/DroidCam camera connection status."""
        return runtime_state.camera_manager.status()

    @application.get("/api/camera/devices", tags=["Camera"])
    def list_camera_devices() -> Dict[str, Any]:
        """Probe available local USB camera indices."""
        return {"usb_devices": probe_usb_cameras(), "active": runtime_state.camera_manager.status()}

    @application.post("/api/camera/connect", tags=["Camera"])
    def connect_camera(req: CameraConnectRequest) -> Dict[str, Any]:
        """Connect to a direct USB camera or DroidCam mobile phone stream."""
        try:
            return runtime_state.camera_manager.connect(
                mode=req.mode,
                usb_index=req.usb_index,
                droidcam_url=req.droidcam_url,
                width=req.width,
                height=req.height,
                lock_exposure=req.lock_exposure,
            )
        except CameraError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post("/api/camera/disconnect", tags=["Camera"])
    def disconnect_camera() -> Dict[str, Any]:
        """Disconnect the active backend USB/DroidCam camera."""
        return runtime_state.camera_manager.disconnect()

    @application.post("/api/camera/inspect", tags=["Camera"])
    async def inspect_from_camera(
        product_name: Optional[str] = Form(None),
        stream: bool = Form(True),
    ) -> Dict[str, Any]:
        """Capture one frame from the connected USB/DroidCam camera and inspect it."""
        try:
            frame_arr = runtime_state.camera_manager.read_frame()
        except CameraError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        return await run_in_threadpool(
            _inspect_sync, runtime_state, frame_arr, product_name, f"camera_{runtime_state.camera_manager.status().get('mode')}", stream
        )

    @application.get("/video_feed", tags=["Camera"])
    def video_feed() -> StreamingResponse:
        """Stream MJPEG frames from the connected USB or DroidCam camera."""
        if not runtime_state.camera_manager.is_connected:
            raise HTTPException(status_code=409, detail="No backend camera connected.")
        return StreamingResponse(
            runtime_state.camera_manager.mjpeg_frames(),
            media_type="multipart/x-mixed-replace; boundary=frame",
        )

    @application.get("/api/history", tags=["Audit"])
    def get_history(
        verdict: Optional[str] = Query(None, description="Filter by PASS, REJECT, or OOD"),
        search: Optional[str] = Query(None, description="Search product, verdict, severity, or timestamp"),
        limit: int = Query(100, ge=1, le=1000),
        offset: int = Query(0, ge=0),
    ) -> Dict[str, Any]:
        """Fetch paginated inspection records from SQLite."""
        items, total = runtime_state.audit_db.list_inspections(
            verdict=verdict,
            search=search,
            limit=limit,
            offset=offset,
        )
        return {
            "items": items,
            "total": total,
            "limit": limit,
            "offset": offset,
        }

    @application.get("/api/history/export", tags=["Audit"])
    def export_history_csv(
        verdict: Optional[str] = Query(None, description="Optional PASS/REJECT/OOD filter"),
        search: Optional[str] = Query(None, description="Optional search term"),
    ) -> Response:
        """Export inspection audit history as downloadable CSV."""
        csv_text = runtime_state.audit_db.export_inspections_csv(verdict=verdict, search=search)
        return Response(
            content=csv_text,
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": 'attachment; filename="toy_factory_saboteur_audit.csv"'
            },
        )

    @application.get("/api/benchmarks", tags=["System"])
    def get_benchmarks() -> Dict[str, Any]:
        """Return observed backend latency, throughput, and memory-bank footprint."""
        summary = runtime_state.audit_db.get_benchmark_summary()
        bank_mb: Optional[float] = None
        bank_vectors: Optional[int] = None
        if runtime_state.memory_bank is not None:
            stats = runtime_state.memory_bank.get_memory_stats()
            bank_mb = round(stats.total_megabytes, 4)
            bank_vectors = stats.total_vectors

        return {
            "device": str(runtime_state.extractor.device),
            "sample_count": summary["sample_count"],
            "avg_preprocess_latency_ms": summary["avg_preprocess_latency_ms"],
            "avg_inference_latency_ms": summary["avg_inference_latency_ms"],
            "avg_scoring_latency_ms": summary["avg_scoring_latency_ms"],
            "avg_total_latency_ms": summary["avg_total_latency_ms"],
            "throughput_fps": summary["throughput_fps"],
            "memory_bank_mb": bank_mb,
            "memory_bank_vectors": bank_vectors,
            "score_trend": summary["score_trend"],
        }

    @application.get("/api/architecture", tags=["System"])
    def get_architecture() -> Dict[str, Any]:
        """Return the active inspection pipeline stages and configuration parameters."""
        m = runtime_state.cfg.model
        p = runtime_state.cfg.preprocess
        s = runtime_state.cfg.scoring
        return {
            "pipeline": [
                {"step": 1, "name": "Image Input", "module": "preprocess.py"},
                {"step": 2, "name": "ROI Extraction", "module": "preprocess.py"},
                {"step": 3, "name": "LAB + CLAHE + Glare Detection", "module": "preprocess.py"},
                {"step": 4, "name": "DINOv2-S Feature Extraction", "module": "engine_dinov2.py"},
                {"step": 5, "name": "Normal Memory Bank", "module": "memory_bank.py"},
                {"step": 6, "name": "Anomaly Scoring", "module": "postprocess.py"},
                {"step": 7, "name": "Heatmap & Bounding Boxes", "module": "postprocess.py"},
                {"step": 8, "name": "PASS / REJECT / OOD Verdict", "module": "postprocess.py"},
            ],
            "config": {
                "model": {
                    "model_name": m.model_name,
                    "input_size": m.input_size,
                    "patch_size": m.patch_size,
                    "feature_layers": list(m.feature_layers),
                    "num_rotations": m.num_rotations,
                    "device": m.device,
                },
                "preprocess": {
                    "roi_center_scale": p.roi_center_scale,
                    "roi_box": list(p.roi_box),
                    "clahe_clip_limit": p.clahe_clip_limit,
                    "clahe_tile_grid_size": list(p.clahe_tile_grid_size),
                    "glare_l_threshold": p.glare_l_threshold,
                    "glare_area_warn_ratio": p.glare_area_warn_ratio,
                    "glare_area_reject_ratio": p.glare_area_reject_ratio,
                },
                "scoring": {
                    "calibration_holdout_ratio": s.calibration_holdout_ratio,
                    "max_memory_bank_vectors_per_layer": s.max_memory_bank_vectors_per_layer,
                    "max_vectors_per_frame": s.max_vectors_per_frame,
                    "top_k_patches": s.top_k_patches,
                    "heatmap_blur_sigma": s.heatmap_blur_sigma,
                    "min_defect_area_px": s.min_defect_area_px,
                    "pass_quantile": s.pass_quantile,
                    "reject_multiplier": s.reject_multiplier,
                    "ood_multiplier": s.ood_multiplier,
                },
            },
        }

    # Mount static frontend last so /api/* and /docs always take precedence.
    if app_cfg.frontend_dir.exists():
        application.mount(
            "/",
            StaticFiles(directory=app_cfg.frontend_dir, html=True),
            name="frontend",
        )

    return application


app = create_app()
