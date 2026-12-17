"""Pre-calibrate all 15 MVTec AD categories into data/memory_banks/ for instant/auto switching."""

from __future__ import annotations

from pathlib import Path
import time

import cv2

from config import CONFIG
from engine_dinov2 import DINOv2FeatureExtractor
from main import BackendRuntimeState, _calibrate_sync


MVTEC_15_CATEGORIES = (
    "bottle",
    "cable",
    "capsule",
    "carpet",
    "grid",
    "hazelnut",
    "leather",
    "metal_nut",
    "pill",
    "screw",
    "tile",
    "toothbrush",
    "transistor",
    "wood",
    "zipper",
)


def main(data_dir: Path = Path("data/mvtec_ad"), shots: int = 25) -> None:
    extractor = DINOv2FeatureExtractor(model_cfg=CONFIG.model)
    state = BackendRuntimeState(app_cfg=CONFIG, extractor=extractor)

    t0 = time.perf_counter()
    for cat in MVTEC_15_CATEGORIES:
        good_dir = data_dir / cat / "train" / "good"
        if not good_dir.exists():
            print(f"[{cat}] SKIP (missing {good_dir})")
            continue
        paths = sorted(good_dir.glob("*.png"))[:shots]
        decoded = []
        for p in paths:
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is not None:
                decoded.append((p.name, bgr))
        res = _calibrate_sync(state, cat, decoded, rot_aug=False)
        print(
            f"[{cat}] calibrated | vectors={res['vectors_per_layer']} | "
            f"T_img={res['thresholds']['reject']:.4f} | device={res['device']}"
        )
    print(f"All 15 MVTec categories pre-calibrated in {time.perf_counter() - t0:.2f}s")


if __name__ == "__main__":
    main()
