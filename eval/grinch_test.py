"""Offline replay and stress-test harness for The Toy Factory Saboteur.

Supports `-replay` / `--replay` mode to feed a recorded video clip or image
folder through preprocessing, DINOv2-S feature extraction, anomaly scoring,
post-processing, and the 7-state gating machine when live camera input is
unavailable.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# Ensure repository root is importable when invoked as `python eval/grinch_test.py`
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from config import CONFIG  # noqa: E402
from engine_dinov2 import DINOv2FeatureExtractor  # noqa: E402
from gating import GatingMachine  # noqa: E402
from memory_bank import MemoryBankBuilder, NormalMemoryBank  # noqa: E402
from postprocess import (  # noqa: E402
    CalibratedThresholds,
    calibrate_thresholds,
    compute_patch_anomaly_map,
    postprocess_from_patch_map,
)
from preprocess import preprocess_image  # noqa: E402


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def iter_replay_frames(replay_source: Path) -> Iterator[Tuple[str, np.ndarray]]:
    """Yield (frame_name, BGR_ndarray) from an image folder or video file."""
    source = Path(replay_source)
    if not source.exists():
        raise FileNotFoundError(f"Replay source does not exist: {source}")

    if source.is_dir():
        paths = sorted(p for p in source.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        if not paths:
            raise RuntimeError(f"No image files found in replay folder: {source}")
        for img_path in paths:
            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if bgr is not None:
                yield img_path.name, bgr
        return

    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open replay video: {source}")
    try:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield f"frame_{idx:05d}.png", frame
            idx += 1
    finally:
        cap.release()


def run_replay(
    replay_source: Path,
    bank_dir: Optional[Path] = None,
    normal_dir: Optional[Path] = None,
    extractor: Optional[DINOv2FeatureExtractor] = None,
    max_frames: Optional[int] = None,
) -> Dict[str, object]:
    """Run recorded frames through the full inspection + 7-state gating pipeline."""
    ext = extractor or DINOv2FeatureExtractor(model_cfg=CONFIG.model)
    gating = GatingMachine(scoring_cfg=CONFIG.scoring, gating_cfg=CONFIG.gating)

    bank: Optional[NormalMemoryBank] = None
    thresholds: Optional[CalibratedThresholds] = None

    if bank_dir is not None and Path(bank_dir).exists():
        bank = NormalMemoryBank.load(Path(bank_dir), expected_model_cfg=CONFIG.model)
    elif normal_dir is not None and Path(normal_dir).exists():
        enrolled = []
        for idx, (fname, bgr) in enumerate(iter_replay_frames(Path(normal_dir))):
            prep = preprocess_image(bgr, CONFIG.preprocess, CONFIG.model, "BGR", add_batch_dim=True)
            feats = ext.extract_features(prep.tensor)
            enrolled.append((f"{idx:04d}_{fname}", feats))
            if max_frames and idx + 1 >= max_frames:
                break
        build_res = MemoryBankBuilder(CONFIG.model, CONFIG.scoring).build(enrolled)
        bank = build_res.memory_bank
        thresholds = calibrate_thresholds(bank, build_res.holdout_samples, CONFIG.scoring)

    if bank is None:
        raise RuntimeError("Provide --bank_dir (existing bank) or --normal_dir (normal frames) to replay.")
    if thresholds is None:
        thresholds = CalibratedThresholds(
            normal_reference_score=0.10,
            reject_threshold=0.135,
            ood_threshold=0.225,
            num_holdout_samples=1,
        )

    state_counts: Counter = Counter()
    verdict_counts: Counter = Counter()
    results: List[Dict[str, object]] = []

    for idx, (fname, bgr) in enumerate(iter_replay_frames(replay_source)):
        if max_frames is not None and idx >= max_frames:
            break
        prep = preprocess_image(bgr, CONFIG.preprocess, CONFIG.model, "BGR", add_batch_dim=True)
        feats = ext.extract_features(prep.tensor)
        patch_map, image_score = compute_patch_anomaly_map(
            features=feats,
            memory_bank=bank,
            glare_mask=prep.glare.glare_mask,
            scoring_cfg=CONFIG.scoring,
        )
        anomaly, _ = postprocess_from_patch_map(
            patch_map=patch_map,
            image_score=image_score,
            thresholds=thresholds,
            roi_coords=prep.roi_coords,
            roi_shape=prep.roi_bgr.shape[:2],
            glare=prep.glare,
            scoring_cfg=CONFIG.scoring,
        )
        decision = gating.evaluate_frame(
            roi_bgr=prep.roi_bgr,
            glare_mask=prep.glare.glare_mask,
            anomaly_score=anomaly.anomaly_score,
            anomalous_patch_ratio=anomaly.anomalous_patch_ratio,
            reject_threshold=thresholds.reject_threshold,
            apply_hysteresis=True,
            track_motion=True,
        )
        verdict_counts[anomaly.verdict] += 1
        state_counts[decision.state.value] += 1
        results.append(
            {
                "frame": fname,
                "verdict": anomaly.verdict,
                "gating_state": decision.state.value,
                "anomaly_score": round(anomaly.anomaly_score, 4),
            }
        )
        print(f"[{fname}] verdict={anomaly.verdict} gating={decision.state.value} score={anomaly.anomaly_score:.4f}")

    return {
        "frames_processed": len(results),
        "verdict_counts": dict(verdict_counts),
        "gating_state_counts": dict(state_counts),
        "results": results,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    # Support single-dash `-replay` as well as `--replay`
    normalized = ["--replay" if arg == "-replay" else arg for arg in raw_argv]
    parser = argparse.ArgumentParser(description="Grinch replay & camera-fallback stress test.")
    parser.add_argument("--replay", type=Path, required=True, help="Path to recorded video or image folder.")
    parser.add_argument("--bank_dir", type=Path, default=None, help="Persisted memory bank directory.")
    parser.add_argument("--normal_dir", type=Path, default=None, help="Normal frames folder to calibrate on the fly.")
    parser.add_argument("--max_frames", type=int, default=None, help="Optional cap on replayed frames.")
    return parser.parse_args(normalized)


def main() -> None:
    args = parse_args()
    summary = run_replay(
        replay_source=args.replay,
        bank_dir=args.bank_dir,
        normal_dir=args.normal_dir,
        max_frames=args.max_frames,
    )
    print(f"Replay complete: {summary['frames_processed']} frames | verdicts={summary['verdict_counts']}")


if __name__ == "__main__":
    main()
