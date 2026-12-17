"""FastAPI backend, postprocess, and SQLite audit integration tests (offline, no weight downloads)."""

from dataclasses import replace
from pathlib import Path
from typing import List

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest
import torch
import torch.nn as nn

from config import AppConfig, CONFIG, ModelConfig, ScoringConfig
from engine_dinov2 import DINOv2FeatureExtractor
from main import create_app


class SpatialFeatureDummyViT(nn.Module):
    """Deterministic dummy ViT whose patch embeddings react linearly to image patches."""

    def __init__(self, embed_dim: int = 384, num_blocks: int = 12) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.blocks = nn.ModuleList([nn.Identity() for _ in range(num_blocks)])
        # Simple spatial patch projection (3 * 14 * 14 = 588 -> 384)
        proj = torch.zeros((384, 3 * 14 * 14), dtype=torch.float32)
        for i in range(384):
            proj[i, i % 588] = 1.0
        self.register_buffer("proj", proj)

    def forward_intermediates(
        self,
        x: torch.Tensor,
        indices: List[int],
        return_prefix_tokens: bool = False,
        norm: bool = False,
        stop_early: bool = False,
        output_fmt: str = "NLC",
        intermediates_only: bool = False,
    ) -> List[torch.Tensor]:
        b = x.shape[0]
        # Extract 14x14 patches -> (B, 576, 588)
        patches = x.unfold(2, 14, 14).unfold(3, 14, 14)  # (B, 3, 24, 24, 14, 14)
        patches = patches.permute(0, 2, 3, 1, 4, 5).reshape(b, 576, 588)
        feats = torch.matmul(patches, self.proj.T) + 0.1
        return [feats * (1.0 + 0.05 * idx) for idx in indices]


def _encode_png_bytes(img_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img_bgr)
    assert ok
    return buf.tobytes()


def _make_normal_toy(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((360, 440, 3), 110, dtype=np.uint8)
    cv2.rectangle(img, (80, 70), (360, 290), (140, 120, 90), -1)
    noise = rng.integers(-3, 4, size=img.shape, dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _make_defective_toy() -> np.ndarray:
    img = _make_normal_toy(seed=0)
    # Paint a large high-contrast anomalous region inside the ROI.
    cv2.rectangle(img, (150, 130), (260, 230), (10, 10, 250), -1)
    return img


def _build_test_app(tmp_path: Path, fail_model_load: bool = False):
    app_cfg = replace(
        CONFIG,
        db_path=tmp_path / "audit.db",
        memory_bank_dir=tmp_path / "memory_banks",
        model=ModelConfig(pretrained=False, device="cpu"),
        scoring=ScoringConfig(
            calibration_holdout_ratio=0.2,
            max_vectors_per_frame=128,
            max_memory_bank_vectors_per_layer=5000,
            min_defect_area_px=50,
        ),
    )

    def loader(*args, **kwargs):
        if fail_model_load:
            raise ConnectionError("Weights not cached offline")
        return SpatialFeatureDummyViT()

    extractor = DINOv2FeatureExtractor(model_cfg=app_cfg.model, model_loader=loader)
    return create_app(app_cfg=app_cfg, extractor=extractor), app_cfg, extractor


class TestBackendAPI:
    """End-to-end FastAPI endpoint tests using TestClient."""

    def test_health_stats_architecture_benchmarks_and_static_routes(self, tmp_path: Path) -> None:
        app, _, _ = _build_test_app(tmp_path)
        with TestClient(app) as client:
            health = client.get("/api/health")
            assert health.status_code == 200
            h_data = health.json()
            assert h_data["status"] == "online"
            assert h_data["engine"]["loaded"] is False
            assert h_data["engine"]["device"] == "cpu"
            assert h_data["calibration"]["calibrated"] is False

            stats = client.get("/api/stats")
            assert stats.status_code == 200
            assert stats.json()["total"] == 0

            arch = client.get("/api/architecture")
            assert arch.status_code == 200
            assert len(arch.json()["pipeline"]) == 8

            bench = client.get("/api/benchmarks")
            assert bench.status_code == 200
            assert bench.json()["sample_count"] == 0
            assert bench.json()["avg_inference_latency_ms"] is None

            for route in ("/", "/style.css", "/app.js", "/docs"):
                assert client.get(route).status_code == 200

    def test_inspect_before_calibration_returns_409(self, tmp_path: Path) -> None:
        app, _, _ = _build_test_app(tmp_path)
        png = _encode_png_bytes(_make_normal_toy())
        with TestClient(app) as client:
            resp = client.post(
                "/api/inspect",
                files={"file": ("toy.png", png, "image/png")},
            )
            assert resp.status_code == 409

    def test_unavailable_weights_returns_503_without_fabricating_prediction(self, tmp_path: Path) -> None:
        app, _, _ = _build_test_app(tmp_path, fail_model_load=True)
        files = [
            ("files", (f"n_{i}.png", _encode_png_bytes(_make_normal_toy(i)), "image/png"))
            for i in range(4)
        ]
        with TestClient(app) as client:
            resp = client.post(
                "/api/calibrate",
                data={"product_name": "toy_gear"},
                files=files,
            )
            assert resp.status_code == 503
            assert "AI engine unavailable" in resp.json()["detail"]

    def test_invalid_uploads_return_400_or_422(self, tmp_path: Path) -> None:
        app, _, _ = _build_test_app(tmp_path)
        with TestClient(app) as client:
            bad_cal = client.post(
                "/api/calibrate",
                data={"product_name": "toy_gear"},
                files=[("files", ("only_one.png", _encode_png_bytes(_make_normal_toy()), "image/png"))],
            )
            assert bad_cal.status_code == 422

            corrupt_cal = client.post(
                "/api/calibrate",
                data={"product_name": "toy_gear"},
                files=[
                    ("files", ("a.png", b"not-a-png", "image/png")),
                    ("files", ("b.png", b"also-bad", "image/png")),
                ],
            )
            assert corrupt_cal.status_code == 400

    def test_calibrate_inspect_history_export_and_restart_reload(self, tmp_path: Path) -> None:
        app, app_cfg, _ = _build_test_app(tmp_path)
        normal_files = [
            ("files", (f"norm_{i}.png", _encode_png_bytes(_make_normal_toy(i)), "image/png"))
            for i in range(5)
        ]

        with TestClient(app) as client:
            cal_resp = client.post(
                "/api/calibrate",
                data={"product_name": "toy_gear_v1"},
                files=normal_files,
            )
            assert cal_resp.status_code == 200
            cal_data = cal_resp.json()
            assert cal_data["calibrated"] is True
            assert cal_data["product_name"] == "toy_gear_v1"
            assert cal_data["num_frames_received"] == 5
            assert cal_data["num_training_frames"] == 4
            assert cal_data["num_holdout_frames"] == 1
            assert cal_data["generation_id"].startswith("gen_")

            # Normal frame -> PASS
            pass_resp = client.post(
                "/api/inspect",
                files={"file": ("pass_test.png", _encode_png_bytes(_make_normal_toy(99)), "image/png")},
            )
            assert pass_resp.status_code == 200
            pass_data = pass_resp.json()
            assert pass_data["verdict"] == "PASS"
            assert pass_data["severity"] == "NONE"
            assert len(pass_data["heatmap_grid"]) == 24
            assert pass_data["processed_image"].startswith("data:image/png;base64,")
            assert pass_data["heatmap_image"].startswith("data:image/png;base64,")

            # Defective frame -> REJECT or OOD
            defect_resp = client.post(
                "/api/inspect",
                files={"file": ("defect_test.png", _encode_png_bytes(_make_defective_toy()), "image/png")},
            )
            assert defect_resp.status_code == 200
            defect_data = defect_resp.json()
            assert defect_data["verdict"] in ("REJECT", "OOD")
            assert defect_data["anomaly_score"] > pass_data["anomaly_score"]
            assert len(defect_data["bounding_boxes"]) >= 1

            # Stats, History, Benchmarks, and CSV export reflect actual SQLite data
            stats_data = client.get("/api/stats").json()
            assert stats_data["total"] == 2
            assert stats_data["pass"] == 1
            assert stats_data["reject"] + stats_data["ood"] == 1

            hist_data = client.get("/api/history").json()
            assert hist_data["total"] == 2
            assert len(hist_data["items"]) == 2

            pass_only = client.get("/api/history?verdict=PASS").json()
            assert pass_only["total"] == 1

            bench_data = client.get("/api/benchmarks").json()
            assert bench_data["sample_count"] == 2
            assert bench_data["avg_total_latency_ms"] > 0
            assert bench_data["memory_bank_vectors"] > 0

            csv_resp = client.get("/api/history/export")
            assert csv_resp.status_code == 200
            assert "text/csv" in csv_resp.headers["content-type"]
            csv_lines = csv_resp.text.strip().splitlines()
            assert len(csv_lines) == 3  # header + 2 rows

        # Simulate server restart pointing to same SQLite DB & memory bank directory
        restarted_extractor = DINOv2FeatureExtractor(
            model_cfg=app_cfg.model,
            model_loader=lambda *_, **__: SpatialFeatureDummyViT(),
        )
        restarted_app = create_app(app_cfg=app_cfg, extractor=restarted_extractor)
        with TestClient(restarted_app) as restarted_client:
            h = restarted_client.get("/api/health").json()
            assert h["calibration"]["calibrated"] is True
            assert h["calibration"]["product_name"] == "toy_gear_v1"
            assert h["calibration"]["generation_id"] == cal_data["generation_id"]
