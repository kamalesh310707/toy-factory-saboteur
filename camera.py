"""Backend camera integration for DroidCam (mobile phone) and direct USB cameras.

Supports:
- DroidCam over Wi-Fi/USB (http://<host>:<port>/video) or virtual camera index
- Direct local USB camera via OpenCV VideoCapture(index) with optional AE/AWB/focus lock
- Thread-safe frame capture and MJPEG streaming for FastAPI (/video_feed)
"""

from __future__ import annotations

from dataclasses import dataclass
import threading
from typing import Any, Callable, Dict, Iterator, List, Optional

import cv2
import numpy as np


class CameraError(RuntimeError):
    """Raised when opening or reading from a camera source fails."""


@dataclass(frozen=True)
class CameraSourceConfig:
    """Configuration for the active backend camera source."""

    mode: str = "usb"  # "usb" or "droidcam"
    usb_index: int = 0
    droidcam_url: Optional[str] = None
    width: int = 1280
    height: int = 720
    lock_exposure: bool = True


def normalize_droidcam_url(raw_url_or_ip: str, port: int = 4747) -> str:
    """Normalize a DroidCam IP address or URL into a full MJPEG stream URL."""
    cleaned = raw_url_or_ip.strip()
    if not cleaned:
        raise CameraError("DroidCam IP or URL cannot be empty.")
    if not cleaned.startswith(("http://", "https://")):
        if ":" in cleaned or "/" in cleaned:
            cleaned = f"http://{cleaned}"
        else:
            cleaned = f"http://{cleaned}:{port}/video"
    elif cleaned.count("/") == 2:
        cleaned = f"{cleaned}/video"
    return cleaned


def probe_usb_cameras(max_index: int = 4) -> List[Dict[str, Any]]:
    """Probe local USB camera indices 0..max_index-1 and return available indices."""
    available: List[Dict[str, Any]] = []
    for idx in range(max(1, int(max_index))):
        cap = cv2.VideoCapture(idx)
        try:
            if cap is not None and cap.isOpened():
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
                available.append(
                    {
                        "index": idx,
                        "label": f"USB Camera {idx}",
                        "width": w,
                        "height": h,
                    }
                )
        finally:
            if cap is not None:
                cap.release()
    return available


class CameraManager:
    """Thread-safe OpenCV camera manager supporting DroidCam and direct USB cameras."""

    def __init__(
        self,
        capture_factory: Optional[Callable[[Any], Any]] = None,
    ) -> None:
        self._capture_factory = capture_factory or cv2.VideoCapture
        self._lock = threading.Lock()
        self._cap: Optional[Any] = None
        self._config: Optional[CameraSourceConfig] = None

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._cap is not None and bool(self._cap.isOpened())

    def status(self) -> Dict[str, Any]:
        with self._lock:
            connected = self._cap is not None and bool(self._cap.isOpened())
            cfg = self._config
            return {
                "connected": connected,
                "mode": cfg.mode if cfg else None,
                "usb_index": cfg.usb_index if cfg else None,
                "droidcam_url": cfg.droidcam_url if cfg else None,
                "lock_exposure": cfg.lock_exposure if cfg else None,
            }

    def connect(
        self,
        mode: str = "usb",
        usb_index: int = 0,
        droidcam_url: Optional[str] = None,
        width: int = 1280,
        height: int = 720,
        lock_exposure: bool = True,
    ) -> Dict[str, Any]:
        """Connect to a direct USB camera or DroidCam mobile phone stream."""
        normalized_mode = mode.strip().lower()
        if normalized_mode not in ("usb", "droidcam"):
            raise CameraError(f"Unsupported camera mode '{mode}'; expected 'usb' or 'droidcam'.")

        if normalized_mode == "droidcam":
            if droidcam_url and droidcam_url.strip():
                source: Any = normalize_droidcam_url(droidcam_url)
                resolved_url: Optional[str] = str(source)
            else:
                # Fallback to DroidCam Windows Client virtual webcam index
                source = int(usb_index)
                resolved_url = None
        else:
            source = int(usb_index)
            resolved_url = None

        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None

            cap = self._capture_factory(source)
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                raise CameraError(
                    f"Failed to open {normalized_mode} camera source ({source})."
                )

            if isinstance(source, int):
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(width))
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(height))
                if lock_exposure:
                    # Best-effort lock AE, AWB, and autofocus on supported UVC cameras
                    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
                    cap.set(cv2.CAP_PROP_AUTO_WB, 0)
                    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)

            self._cap = cap
            self._config = CameraSourceConfig(
                mode=normalized_mode,
                usb_index=int(usb_index),
                droidcam_url=resolved_url,
                width=int(width),
                height=int(height),
                lock_exposure=bool(lock_exposure),
            )

        return self.status()

    def disconnect(self) -> Dict[str, Any]:
        """Release the active camera stream."""
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None
            self._config = None
        return self.status()

    def read_frame(self) -> np.ndarray:
        """Read a single BGR frame from the connected camera."""
        with self._lock:
            if self._cap is None or not self._cap.isOpened():
                raise CameraError("No camera connected. Connect a USB or DroidCam source first.")
            ok, frame = self._cap.read()
        if not ok or frame is None or frame.size == 0:
            raise CameraError("Failed to read frame from camera.")
        return frame

    def mjpeg_frames(self) -> Iterator[bytes]:
        """Yield multipart/x-mixed-replace MJPEG frames for FastAPI StreamingResponse."""
        while self.is_connected:
            try:
                frame = self.read_frame()
            except CameraError:
                break
            ok, buf = cv2.imencode(".jpg", frame)
            if not ok:
                continue
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
            )
