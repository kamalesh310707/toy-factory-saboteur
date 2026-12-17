"""Performance, AUROC, and latency benchmarking harness for DINOv2-S + MemoryBank.

Evaluates defect-label-free anomaly detection across MVTec AD categories
(`bottle`, `hazelnut`, `metal_nut`, `cable` by default), measures single-image
inference latency (20 warmup, median of 200) and peak VRAM under FP16/CPU, and
appends results to `artifacts/benchmarks.csv`.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

from config import CONFIG
from engine_dinov2 import DINOv2FeatureExtractor
from memory_bank import MemoryBankBuilder, augment_frame_rotations
from postprocess import calibrate_thresholds, compute_patch_anomaly_map, upsample_and_smooth_map
from preprocess import preprocess_image


ROT_AUG_DEFAULTS = {
    "bottle": False,
    "cable": False,
    "hazelnut": True,
    "metal_nut": True,
}


DEFAULT_CATEGORIES = ("bottle", "hazelnut", "metal_nut", "cable")
BENCHMARK_CSV_COLUMNS = [
    "model",
    "category",
    "epochs_run",
    "train_time_s",
    "image_auroc",
    "pixel_auroc",
    "median_latency_ms",
    "p95_latency_ms",
    "throughput_fps",
    "peak_vram_mb",
    "device",
    "precision",
    "timestamp",
]


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact ROC-AUC in pure NumPy."""
    y_true = np.asarray(y_true, dtype=np.int8).ravel()
    y_score = np.asarray(y_score, dtype=np.float64).ravel()
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.0
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    scores_sorted = y_score[order]
    distinct_idx = np.where(np.diff(scores_sorted))[0]
    threshold_idxs = np.r_[distinct_idx, y_sorted.size - 1]
    tps = np.cumsum(y_sorted)[threshold_idxs].astype(np.float64)
    fps = (1 + threshold_idxs - tps).astype(np.float64)
    tpr = np.r_[0.0, tps / float(n_pos)]
    fpr = np.r_[0.0, fps / float(n_neg)]
    return float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))


def compute_pro_score(
    masks: Sequence[np.ndarray],
    score_maps: Sequence[np.ndarray],
    max_fpr: float = 0.3,
    num_thresholds: int = 50,
) -> float:
    """Compute Per-Region Overlap (PRO) AUC up to max_fpr across num_thresholds."""
    all_scores = np.concatenate([m.ravel() for m in score_maps])
    lo, hi = float(np.min(all_scores)), float(np.max(all_scores))
    if hi <= lo:
        return 0.0

    thresholds = np.linspace(hi, lo, num_thresholds)
    gt_components: List[Tuple[int, np.ndarray, List[np.ndarray]]] = []
    total_neg = 0
    for idx, gt in enumerate(masks):
        gt_bin = (gt > 0).astype(np.uint8)
        total_neg += int(np.sum(gt_bin == 0))
        num_cc, cc_map = cv2.connectedComponents(gt_bin, connectivity=8)
        comps = [cc_map == cid for cid in range(1, num_cc)]
        if comps:
            gt_components.append((idx, gt_bin, comps))

    if not gt_components or total_neg == 0:
        return 0.0

    fprs: List[float] = []
    pros: List[float] = []
    for thr in thresholds:
        fp = 0
        overlaps: List[float] = []
        for idx, score_map in enumerate(score_maps):
            pred = score_map >= thr
            gt_bin = (masks[idx] > 0)
            fp += int(np.sum(np.logical_and(pred, ~gt_bin)))
        for idx, _, comps in gt_components:
            pred = score_maps[idx] >= thr
            for comp in comps:
                overlaps.append(float(np.sum(np.logical_and(pred, comp))) / float(np.sum(comp)))
        fpr = float(fp) / float(total_neg)
        fprs.append(fpr)
        pros.append(float(np.mean(overlaps)))
        if fpr >= max_fpr:
            break

    fpr_arr = np.asarray(fprs, dtype=np.float64)
    pro_arr = np.asarray(pros, dtype=np.float64)
    order = np.argsort(fpr_arr)
    fpr_arr = np.clip(fpr_arr[order], 0.0, max_fpr)
    pro_arr = pro_arr[order]
    area = float(np.trapezoid(pro_arr, fpr_arr) if hasattr(np, "trapezoid") else np.trapz(pro_arr, fpr_arr))
    return area / max_fpr


def _list_train_images(category_dir: Path) -> List[Path]:
    good_dir = category_dir / "train" / "good"
    if not good_dir.exists():
        raise FileNotFoundError(f"Missing MVTec train/good directory: {good_dir}")
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    return sorted(p for p in good_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)


def _list_test_samples(category_dir: Path) -> List[Tuple[Path, Optional[Path], int]]:
    test_dir = category_dir / "test"
    gt_dir = category_dir / "ground_truth"
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    samples: List[Tuple[Path, Optional[Path], int]] = []
    for defect_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
        is_defect = 0 if defect_dir.name == "good" else 1
        for img_path in sorted(p for p in defect_dir.iterdir() if p.is_file() and p.suffix.lower() in exts):
            mask_path: Optional[Path] = None
            if is_defect == 1:
                candidate = gt_dir / defect_dir.name / f"{img_path.stem}_mask.png"
                if candidate.exists():
                    mask_path = candidate
            samples.append((img_path, mask_path, is_defect))
    return samples


def append_benchmark_row(csv_path: Path, row: Dict[str, object]) -> None:
    """Append a single benchmark row to artifacts/benchmarks.csv."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=BENCHMARK_CSV_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def benchmark_category(
    category: str,
    data_dir: Path,
    extractor: DINOv2FeatureExtractor,
    warmup: int = 20,
    iters: int = 200,
    shot_count: Optional[int] = None,
    seed: int = 42,
    use_rot_aug: Optional[bool] = None,
    model_label: str = "DINOv2-S-MemoryBank",
) -> Dict[str, object]:
    """Enroll normal frames, evaluate image/pixel AUROC, auto-threshold FRR/TPR, and latency/VRAM."""
    category_dir = data_dir / category
    all_train_paths = _list_train_images(category_dir)
    if shot_count is not None and shot_count < len(all_train_paths):
        rng = np.random.default_rng(seed)
        chosen = rng.choice(len(all_train_paths), size=shot_count, replace=False)
        train_paths = [all_train_paths[int(i)] for i in sorted(chosen)]
    else:
        train_paths = all_train_paths

    rot_on = ROT_AUG_DEFAULTS.get(category, False) if use_rot_aug is None else use_rot_aug
    test_samples = _list_test_samples(category_dir)
    device = extractor.device
    use_amp = device.type == "cuda"

    if use_amp:
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    enrolled = []
    for idx, img_path in enumerate(train_paths):
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        frames_to_enroll = (
            augment_frame_rotations(bgr, rot_steps=CONFIG.model.rot_steps) if rot_on else [bgr]
        )
        for r_idx, frame_bgr in enumerate(frames_to_enroll):
            prep = preprocess_image(frame_bgr, CONFIG.preprocess, CONFIG.model, "BGR", add_batch_dim=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                feats = extractor.extract_features(prep.tensor)
            enrolled.append((f"{idx:04d}_r{r_idx}_{img_path.name}", feats))

    build_res = MemoryBankBuilder(CONFIG.model, CONFIG.scoring).build(enrolled)
    bank = build_res.memory_bank
    thresholds = calibrate_thresholds(bank, build_res.holdout_samples, CONFIG.scoring)
    t_img = max(thresholds.reject_threshold, CONFIG.scoring.T_floor)
    enroll_time_s = time.perf_counter() - t0

    img_labels: List[int] = []
    img_scores: List[float] = []
    pix_labels: List[np.ndarray] = []
    pix_scores: List[np.ndarray] = []

    sample_tensor: Optional[torch.Tensor] = None
    for img_path, mask_path, label in test_samples:
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        prep = preprocess_image(bgr, CONFIG.preprocess, CONFIG.model, "BGR", add_batch_dim=True)
        if sample_tensor is None:
            sample_tensor = prep.tensor
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            feats = extractor.extract_features(prep.tensor)
        patch_map, image_score = compute_patch_anomaly_map(
            features=feats,
            memory_bank=bank,
            glare_mask=prep.glare.glare_mask,
            scoring_cfg=CONFIG.scoring,
        )
        upsampled = upsample_and_smooth_map(
            patch_map=patch_map,
            roi_shape=(256, 256),
            blur_sigma=CONFIG.scoring.heatmap_blur_sigma,
            glare_mask=None,
        )
        if mask_path is not None:
            gt_raw = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            gt_bin = (cv2.resize(gt_raw, (256, 256), interpolation=cv2.INTER_NEAREST) > 127).astype(np.int8)
        else:
            gt_bin = np.zeros((256, 256), dtype=np.int8)

        img_labels.append(label)
        img_scores.append(float(image_score))
        pix_labels.append(gt_bin.ravel())
        pix_scores.append(upsampled.ravel())

    image_auroc = compute_roc_auc(np.array(img_labels), np.array(img_scores))
    pixel_auroc = compute_roc_auc(np.concatenate(pix_labels), np.concatenate(pix_scores))

    good_scores = [s for y, s in zip(img_labels, img_scores) if y == 0]
    def_scores = [s for y, s in zip(img_labels, img_scores) if y == 1]
    auto_frr = (
        float(sum(1 for s in good_scores if s > t_img)) / float(len(good_scores))
        if good_scores
        else 0.0
    )
    auto_tpr = (
        float(sum(1 for s in def_scores if s > t_img)) / float(len(def_scores))
        if def_scores
        else 0.0
    )
    print(f"[{category} | {model_label}] auto_T_img={t_img:.4f} | FRR={auto_frr:.3f} | TPR={auto_tpr:.3f}")

    assert sample_tensor is not None
    if use_amp:
        torch.cuda.synchronize(device)
    for _ in range(warmup):
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            feats = extractor.extract_features(sample_tensor)
        _ = compute_patch_anomaly_map(feats, bank, glare_mask=None, scoring_cfg=CONFIG.scoring)
    if use_amp:
        torch.cuda.synchronize(device)

    latencies_ms: List[float] = []
    for _ in range(iters):
        t_start = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            feats = extractor.extract_features(sample_tensor)
        _ = compute_patch_anomaly_map(feats, bank, glare_mask=None, scoring_cfg=CONFIG.scoring)
        if use_amp:
            torch.cuda.synchronize(device)
        latencies_ms.append((time.perf_counter() - t_start) * 1000.0)

    median_ms = float(np.median(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    fps = 1000.0 / max(median_ms, 1e-6)
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
        if use_amp
        else 0.0
    )

    return {
        "model": model_label,
        "category": category,
        "epochs_run": 0,
        "train_time_s": round(enroll_time_s, 2),
        "image_auroc": round(image_auroc, 4),
        "pixel_auroc": round(pixel_auroc, 4),
        "median_latency_ms": round(median_ms, 3),
        "p95_latency_ms": round(p95_ms, 3),
        "throughput_fps": round(fps, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "device": str(device),
        "precision": "fp16-amp" if use_amp else "fp32",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def benchmark_patchcore_category(
    category: str,
    data_dir: Path,
    warmup: int = 20,
    iters: int = 200,
) -> Dict[str, object]:
    """Evaluate Tier 2 PatchCore (WideResNet50, 10% coreset) on one MVTec category."""
    from engine_patchcore import PatchCoreEngine

    category_dir = data_dir / category
    train_paths = _list_train_images(category_dir)
    test_samples = _list_test_samples(category_dir)

    train_imgs = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in train_paths]
    train_imgs = [im for im in train_imgs if im is not None]

    engine = PatchCoreEngine(img_size=224, coreset_ratio=0.10)
    use_amp = engine.device.type == "cuda"
    if use_amp:
        torch.cuda.reset_peak_memory_stats(engine.device)

    t0 = time.perf_counter()
    engine.fit(train_imgs)
    fit_time_s = time.perf_counter() - t0

    img_labels: List[int] = []
    img_scores: List[float] = []
    pix_labels: List[np.ndarray] = []
    pix_scores: List[np.ndarray] = []
    sample_bgr: Optional[np.ndarray] = None

    for img_path, mask_path, label in test_samples:
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        if sample_bgr is None:
            sample_bgr = bgr
        amap, score = engine.predict(bgr)
        if mask_path is not None:
            gt_raw = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            gt_bin = (cv2.resize(gt_raw, (224, 224), interpolation=cv2.INTER_NEAREST) > 127).astype(np.int8)
        else:
            gt_bin = np.zeros((224, 224), dtype=np.int8)
        img_labels.append(label)
        img_scores.append(score)
        pix_labels.append(gt_bin.ravel())
        pix_scores.append(amap.ravel())

    image_auroc = compute_roc_auc(np.array(img_labels), np.array(img_scores))
    pixel_auroc = compute_roc_auc(np.concatenate(pix_labels), np.concatenate(pix_scores))

    assert sample_bgr is not None
    if use_amp:
        torch.cuda.synchronize(engine.device)
    for _ in range(warmup):
        _ = engine.predict(sample_bgr)
    if use_amp:
        torch.cuda.synchronize(engine.device)

    latencies_ms: List[float] = []
    for _ in range(iters):
        t_start = time.perf_counter()
        _ = engine.predict(sample_bgr)
        if use_amp:
            torch.cuda.synchronize(engine.device)
        latencies_ms.append((time.perf_counter() - t_start) * 1000.0)

    median_ms = float(np.median(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    fps = 1000.0 / max(median_ms, 1e-6)
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(engine.device)) / (1024.0 ** 2)
        if use_amp
        else 0.0
    )

    return {
        "model": "PatchCore-WRN50-10pct",
        "category": category,
        "epochs_run": 0,
        "train_time_s": round(fit_time_s, 2),
        "image_auroc": round(image_auroc, 4),
        "pixel_auroc": round(pixel_auroc, 4),
        "median_latency_ms": round(median_ms, 3),
        "p95_latency_ms": round(p95_ms, 3),
        "throughput_fps": round(fps, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "device": str(engine.device),
        "precision": "fp16-amp" if use_amp else "fp32",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark DINOv2-S + MemoryBank on MVTec AD.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/mvtec_ad"))
    parser.add_argument("--categories", nargs="+", default=list(DEFAULT_CATEGORIES))
    parser.add_argument("--output_csv", type=Path, default=Path("artifacts/benchmarks.csv"))
    parser.add_argument("--mode", choices=["full", "15shot", "all"], default="all")
    parser.add_argument("--include_patchcore", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--rot_aug", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=200)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    extractor = DINOv2FeatureExtractor(model_cfg=CONFIG.model)
    rot_override: Optional[bool] = None if args.rot_aug == "auto" else (args.rot_aug == "on")

    for category in args.categories:
        if args.mode in ("full", "all"):
            row = benchmark_category(
                category=category,
                data_dir=args.data_dir,
                extractor=extractor,
                warmup=args.warmup,
                iters=args.iters,
                shot_count=None,
                use_rot_aug=rot_override,
                model_label="DINOv2-S-Full",
            )
            append_benchmark_row(args.output_csv, row)
            print(
                f"[{category} | full] image_AUROC={row['image_auroc']:.4f} | "
                f"pixel_AUROC={row['pixel_auroc']:.4f} | "
                f"median_ms={row['median_latency_ms']:.3f} | "
                f"peak_VRAM={row['peak_vram_mb']:.2f} MB"
            )

        if args.mode in ("15shot", "all"):
            seed_rows = [
                benchmark_category(
                    category=category,
                    data_dir=args.data_dir,
                    extractor=extractor,
                    warmup=args.warmup,
                    iters=args.iters,
                    shot_count=15,
                    seed=s,
                    use_rot_aug=rot_override,
                    model_label=f"DINOv2-S-15shot-seed{s}",
                )
                for s in args.seeds
            ]
            img_mean = float(np.mean([r["image_auroc"] for r in seed_rows]))
            img_std = float(np.std([r["image_auroc"] for r in seed_rows]))
            pix_mean = float(np.mean([r["pixel_auroc"] for r in seed_rows]))
            pix_std = float(np.std([r["pixel_auroc"] for r in seed_rows]))
            summary_row = dict(seed_rows[0])
            summary_row["model"] = "DINOv2-S-15shot-mean"
            summary_row["image_auroc"] = round(img_mean, 4)
            summary_row["pixel_auroc"] = round(pix_mean, 4)
            append_benchmark_row(args.output_csv, summary_row)
            print(
                f"[{category} | 15-shot x{len(args.seeds)}] "
                f"image_AUROC={img_mean:.4f}+/-{img_std:.4f} | "
                f"pixel_AUROC={pix_mean:.4f}+/-{pix_std:.4f}"
            )

        if args.include_patchcore:
            pc_row = benchmark_patchcore_category(
                category=category,
                data_dir=args.data_dir,
                warmup=args.warmup,
                iters=args.iters,
            )
            append_benchmark_row(args.output_csv, pc_row)
            print(
                f"[{category} | PatchCore] image_AUROC={pc_row['image_auroc']:.4f} | "
                f"pixel_AUROC={pc_row['pixel_auroc']:.4f} | "
                f"median_ms={pc_row['median_latency_ms']:.3f} | "
                f"peak_VRAM={pc_row['peak_vram_mb']:.2f} MB"
            )


if __name__ == "__main__":
    main()
