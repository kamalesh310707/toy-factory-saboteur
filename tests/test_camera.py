"""Unit and FastAPI integration tests for DroidCam and USB camera management."""

from pathlib import Path

from fastapi.testclient import TestClient
import numpy as np
import pytest

from camera import CameraError, CameraManager, normalize_droidcam_url
from tests.test_backend_api import _build_test_app, _encode_png_bytes, _make_normal_toy


class _DummyCapture:
    def __init__(self, source, opened: bool = True, frame: np.ndarray | None = None) -> None:
        self.source = source
        self._opened = opened
        self._frame = frame if frame is not None else _make_normal_toy()
        self.props: dict[int, float] = {}
        self.released = False

    def isOpened(self) -> bool:
        return self._opened

    def set(self, prop_id: int, value: float) -> bool:
        self.props[prop_id] = value
        return True

    def read(self):
        if not self._opened:
            return False, None
        return True, self._frame.copy()

    def release(self) -> None:
        self._opened = False
        self.released = True


def test_normalize_droidcam_url() -> None:
    assert normalize_droidcam_url("192.168.1.50") == "http://192.168.1.50:4747/video"
    assert normalize_droidcam_url("192.168.1.50:4747/video") == "http://192.168.1.50:4747/video"
    assert normalize_droidcam_url("http://192.168.1.50:4747") == "http://192.168.1.50:4747/video"
    with pytest.raises(CameraError):
        normalize_droidcam_url("   ")


def test_camera_manager_usb_and_droidcam() -> None:
    opened_sources = []

    def factory(src):
        opened_sources.append(src)
        return _DummyCapture(src)

    mgr = CameraManager(capture_factory=factory)
    assert mgr.is_connected is False

    usb_status = mgr.connect(mode="usb", usb_index=1, lock_exposure=True)
    assert usb_status["connected"] is True
    assert usb_status["mode"] == "usb"
    assert usb_status["usb_index"] == 1
    assert opened_sources[-1] == 1

    frame = mgr.read_frame()
    assert frame.shape == (360, 440, 3)

    dc_status = mgr.connect(mode="droidcam", droidcam_url="192.168.0.105")
    assert dc_status["connected"] is True
    assert dc_status["mode"] == "droidcam"
    assert dc_status["droidcam_url"] == "http://192.168.0.105:4747/video"
    assert opened_sources[-1] == "http://192.168.0.105:4747/video"

    disc = mgr.disconnect()
    assert disc["connected"] is False
    with pytest.raises(CameraError):
        mgr.read_frame()


def test_camera_api_endpoints(tmp_path: Path) -> None:
    app, _, _ = _build_test_app(tmp_path)
    app.state.runtime.camera_manager = CameraManager(
        capture_factory=lambda src: _DummyCapture(src)
    )
    normal_files = [
        ("files", (f"norm_{i}.png", _encode_png_bytes(_make_normal_toy(i)), "image/png"))
        for i in range(5)
    ]

    with TestClient(app) as client:
        assert client.get("/video_feed").status_code == 409
        assert client.get("/api/camera/status").json()["connected"] is False

        assert client.post("/api/calibrate", data={"product_name": "toy_cam"}, files=normal_files).status_code == 200

        conn_resp = client.post(
            "/api/camera/connect",
            json={"mode": "droidcam", "droidcam_url": "192.168.1.42"},
        )
        assert conn_resp.status_code == 200
        assert conn_resp.json()["mode"] == "droidcam"
        assert conn_resp.json()["droidcam_url"] == "http://192.168.1.42:4747/video"

        insp_resp = client.post("/api/camera/inspect", data={"stream": "true"})
        assert insp_resp.status_code == 200
        assert insp_resp.json()["verdict"] == "PASS"

        usb_resp = client.post("/api/camera/connect", json={"mode": "usb", "usb_index": 0})
        assert usb_resp.status_code == 200
        assert usb_resp.json()["mode"] == "usb"

        assert client.post("/api/camera/disconnect").json()["connected"] is False
