"""Tier 1 Convolutional Autoencoder (CAE) baseline for defect-label-free anomaly detection.

Trains a 4-layer encoder-decoder on normal (train/good) MVTec AD images using
SSIM + L1 loss under FP16/AMP (designed for 4 GB VRAM GPUs), evaluates image
and pixel AUROC, measures inference latency (20 warmup, median of 200) and
peak VRAM, appends results to artifacts/benchmarks.csv, and saves side-by-side
defect heatmap comparison PNGs to artifacts/cae_heatmaps/.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import time
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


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


class MVTecNormalDataset(Dataset):
    """Loads normal (train/good) RGB images resized to (img_size, img_size) in [0, 1]."""

    def __init__(self, image_paths: Sequence[Path], img_size: int = 256) -> None:
        self.image_paths = list(image_paths)
        self.img_size = int(img_size)

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        bgr = cv2.imread(str(self.image_paths[idx]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read image: {self.image_paths[idx]}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (self.img_size, self.img_size), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(resized).permute(2, 0, 1).float() / 255.0
        return tensor


class ConvAutoencoder(nn.Module):
    """4-layer convolutional encoder-decoder for normal image reconstruction."""

    def __init__(self, in_channels: int = 3, base_channels: int = 32) -> None:
        super().__init__()
        c1, c2, c3, c4 = base_channels, base_channels * 2, base_channels * 4, base_channels * 8

        self.encoder = nn.Sequential(
            # Layer 1: H -> H/2
            nn.Conv2d(in_channels, c1, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.LeakyReLU(0.2, inplace=True),
            # Layer 2: H/2 -> H/4
            nn.Conv2d(c1, c2, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.LeakyReLU(0.2, inplace=True),
            # Layer 3: H/4 -> H/8
            nn.Conv2d(c2, c3, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.LeakyReLU(0.2, inplace=True),
            # Layer 4: H/8 -> H/16
            nn.Conv2d(c3, c4, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c4),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.decoder = nn.Sequential(
            # Layer 1: H/16 -> H/8
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c4, c3, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c3),
            nn.ReLU(inplace=True),
            # Layer 2: H/8 -> H/4
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c3, c2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            # Layer 3: H/4 -> H/2
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c2, c1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            # Layer 4: H/2 -> H
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(c1, in_channels, kernel_size=3, stride=1, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)


def _gaussian_window(window_size: int = 11, sigma: float = 1.5, channels: int = 3) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32) - (window_size - 1) / 2.0
    g = torch.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    g = g / g.sum()
    kernel_2d = torch.outer(g, g)
    return kernel_2d.view(1, 1, window_size, window_size).repeat(channels, 1, 1, 1)


class SSIML1Loss(nn.Module):
    """Combined (1 - SSIM) + L1 reconstruction loss."""

    def __init__(
        self,
        window_size: int = 11,
        sigma: float = 1.5,
        channels: int = 3,
        ssim_weight: float = 1.0,
        l1_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.window_size = window_size
        self.channels = channels
        self.ssim_weight = ssim_weight
        self.l1_weight = l1_weight
        self.register_buffer("window", _gaussian_window(window_size, sigma, channels))

    def ssim_map(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_f = pred.float()
        target_f = target.float()
        window = self.window.to(device=pred_f.device, dtype=pred_f.dtype)
        pad = self.window_size // 2

        mu1 = F.conv2d(pred_f, window, padding=pad, groups=self.channels)
        mu2 = F.conv2d(target_f, window, padding=pad, groups=self.channels)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(pred_f * pred_f, window, padding=pad, groups=self.channels) - mu1_sq
        sigma2_sq = F.conv2d(target_f * target_f, window, padding=pad, groups=self.channels) - mu2_sq
        sigma12 = F.conv2d(pred_f * target_f, window, padding=pad, groups=self.channels) - mu1_mu2

        c1 = 0.01 ** 2
        c2 = 0.03 ** 2
        num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
        den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
        return (num / (den + 1e-8)).clamp(-1.0, 1.0)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ssim_val = self.ssim_map(pred, target).mean()
        l1_val = F.l1_loss(pred.float(), target.float())
        return self.ssim_weight * (1.0 - ssim_val) + self.l1_weight * l1_val


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute exact ROC-AUC in pure NumPy without requiring scikit-learn."""
    y_true = np.asarray(y_true, dtype=np.int8).ravel()
    y_score = np.asarray(y_score, dtype=np.float64).ravel()

    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.0

    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    scores_sorted = y_score[order]

    # Group distinct score thresholds for exact trapezoidal integration with ties
    distinct_idx = np.where(np.diff(scores_sorted))[0]
    threshold_idxs = np.r_[distinct_idx, y_sorted.size - 1]

    tps = np.cumsum(y_sorted)[threshold_idxs].astype(np.float64)
    fps = (1 + threshold_idxs - tps).astype(np.float64)

    tpr = np.r_[0.0, tps / float(n_pos)]
    fpr = np.r_[0.0, fps / float(n_neg)]
    return float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))


def list_mvtec_train_images(category_dir: Path) -> List[Path]:
    good_dir = category_dir / "train" / "good"
    if not good_dir.exists():
        raise FileNotFoundError(f"Missing MVTec train/good directory: {good_dir}")
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    paths = sorted(p for p in good_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    if not paths:
        raise RuntimeError(f"No training images found in {good_dir}")
    return paths


def list_mvtec_test_samples(category_dir: Path) -> List[Tuple[Path, Optional[Path], int, str]]:
    """Return (image_path, gt_mask_path_or_None, label_0_or_1, defect_type) for test set."""
    test_dir = category_dir / "test"
    gt_dir = category_dir / "ground_truth"
    if not test_dir.exists():
        raise FileNotFoundError(f"Missing MVTec test directory: {test_dir}")

    exts = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    samples: List[Tuple[Path, Optional[Path], int, str]] = []
    for defect_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
        defect_type = defect_dir.name
        is_defect = 0 if defect_type == "good" else 1
        for img_path in sorted(p for p in defect_dir.iterdir() if p.is_file() and p.suffix.lower() in exts):
            mask_path: Optional[Path] = None
            if is_defect == 1:
                candidate = gt_dir / defect_type / f"{img_path.stem}_mask.png"
                if candidate.exists():
                    mask_path = candidate
            samples.append((img_path, mask_path, is_defect, defect_type))
    return samples


def save_side_by_side_heatmap(
    orig_rgb: np.ndarray,
    recon_rgb: np.ndarray,
    anomaly_map: np.ndarray,
    gt_mask: np.ndarray,
    out_path: Path,
    title_text: str,
) -> None:
    """Save a 4-panel side-by-side PNG: Original | Ground Truth | Reconstruction | Heatmap."""
    h, w = orig_rgb.shape[:2]
    orig_bgr = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2BGR)
    recon_bgr = cv2.cvtColor(recon_rgb, cv2.COLOR_RGB2BGR)

    gt_u8 = ((gt_mask > 0).astype(np.uint8)) * 255
    gt_bgr = cv2.cvtColor(gt_u8, cv2.COLOR_GRAY2BGR)

    norm_map = anomaly_map.astype(np.float32)
    denom = max(float(np.max(norm_map)), 1e-6)
    map_u8 = np.clip((norm_map / denom) * 255.0, 0, 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(map_u8, cv2.COLORMAP_JET)
    overlay_bgr = cv2.addWeighted(orig_bgr, 0.55, heat_bgr, 0.45, 0.0)

    panel = np.hstack([orig_bgr, gt_bgr, recon_bgr, overlay_bgr])
    header_h = 28
    canvas = np.zeros((h + header_h, w * 4, 3), dtype=np.uint8)
    canvas[header_h:, :] = panel

    labels = [f"{title_text} | Original", "Ground Truth", "CAE Recon", "Anomaly Heatmap"]
    for idx, lbl in enumerate(labels):
        cv2.putText(
            canvas,
            lbl,
            (idx * w + 8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def measure_latency_and_vram(
    model: nn.Module,
    device: torch.device,
    img_size: int,
    use_amp: bool,
    warmup: int = 20,
    iters: int = 200,
) -> Tuple[float, float, float, float]:
    """Measure single-image inference latency (20 warmup, median of 200) and peak VRAM."""
    model.eval()
    dummy = torch.randn((1, 3, img_size, img_size), device=device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    with torch.inference_mode():
        for _ in range(warmup):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                _ = model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        latencies_ms: List[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                _ = model(dummy)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    median_ms = float(np.median(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    fps = 1000.0 / max(median_ms, 1e-6)
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
        if device.type == "cuda"
        else 0.0
    )
    return median_ms, p95_ms, fps, peak_vram_mb


def train_and_evaluate_category(
    category: str,
    data_dir: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    img_size: int,
    deadline_monotonic: float,
    device: torch.device,
    heatmap_dir: Path,
    max_heatmaps_per_cat: int = 2,
) -> Dict[str, object]:
    """Train CAE on train/good for one category, evaluate AUROCs, and save heatmaps."""
    category_dir = data_dir / category
    train_paths = list_mvtec_train_images(category_dir)
    test_samples = list_mvtec_test_samples(category_dir)

    dataset = MVTecNormalDataset(train_paths, img_size=img_size)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    use_amp = device.type == "cuda"
    model = ConvAutoencoder().to(device)
    criterion = SSIML1Loss().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_train_start = time.perf_counter()
    epochs_run = 0
    for epoch in range(1, epochs + 1):
        if time.monotonic() >= deadline_monotonic:
            print(f"[{category}] Time budget reached before epoch {epoch}; stopping training.")
            break
        model.train()
        running_loss = 0.0
        steps = 0
        for batch in loader:
            if time.monotonic() >= deadline_monotonic:
                break
            batch = batch.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                recon = model(batch)
                loss = criterion(recon, batch)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.item())
            steps += 1
        epochs_run = epoch
        avg_loss = running_loss / max(1, steps)
        print(f"[{category}] Epoch {epoch}/{epochs} - loss={avg_loss:.4f}")

    train_time_s = time.perf_counter() - t_train_start
    train_peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 2)
        if device.type == "cuda"
        else 0.0
    )

    # Evaluate on test set
    model.eval()
    img_labels: List[int] = []
    img_scores: List[float] = []
    pix_labels_list: List[np.ndarray] = []
    pix_scores_list: List[np.ndarray] = []
    saved_heatmaps = 0

    with torch.inference_mode():
        for img_path, mask_path, label, defect_type in test_samples:
            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            resized_rgb = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
            x = torch.from_numpy(resized_rgb).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0

            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                recon = model(x)

            l1_map = torch.mean(torch.abs(x.float() - recon.float()), dim=1).squeeze(0)
            ssim_err = (1.0 - criterion.ssim_map(recon, x)).mean(dim=1).squeeze(0) * 0.5
            err_map = (0.5 * l1_map + 0.5 * ssim_err).cpu().numpy().astype(np.float32)
            err_map = cv2.GaussianBlur(err_map, (0, 0), sigmaX=2.0)

            if mask_path is not None:
                gt_raw = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                gt_resized = cv2.resize(gt_raw, (img_size, img_size), interpolation=cv2.INTER_NEAREST)
                gt_bin = (gt_resized > 127).astype(np.int8)
            else:
                gt_bin = np.zeros((img_size, img_size), dtype=np.int8)

            img_labels.append(label)
            img_scores.append(float(np.max(err_map)))
            pix_labels_list.append(gt_bin.ravel())
            pix_scores_list.append(err_map.ravel())

            if label == 1 and saved_heatmaps < max_heatmaps_per_cat:
                saved_heatmaps += 1
                recon_rgb = np.clip(
                    recon.float().squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0, 0, 255
                ).astype(np.uint8)
                out_png = heatmap_dir / f"{category}_{defect_type}_{saved_heatmaps:02d}.png"
                save_side_by_side_heatmap(
                    orig_rgb=resized_rgb,
                    recon_rgb=recon_rgb,
                    anomaly_map=err_map,
                    gt_mask=gt_bin,
                    out_path=out_png,
                    title_text=f"{category}/{defect_type}",
                )

    image_auroc = compute_roc_auc(np.array(img_labels), np.array(img_scores))
    pixel_auroc = compute_roc_auc(np.concatenate(pix_labels_list), np.concatenate(pix_scores_list))

    median_ms, p95_ms, fps, infer_vram_mb = measure_latency_and_vram(
        model=model,
        device=device,
        img_size=img_size,
        use_amp=use_amp,
        warmup=20,
        iters=200,
    )
    peak_vram_mb = max(train_peak_vram_mb, infer_vram_mb)

    return {
        "model": "Tier1-CAE",
        "category": category,
        "epochs_run": epochs_run,
        "train_time_s": round(train_time_s, 2),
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


def append_benchmark_row(csv_path: Path, row: Dict[str, object]) -> None:
    """Append a single benchmark row to artifacts/benchmarks.csv."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=BENCHMARK_CSV_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tier 1 Convolutional Autoencoder (CAE) baseline for MVTec AD."
    )
    parser.add_argument("--data_dir", type=Path, default=Path("data/mvtec_ad"))
    parser.add_argument("--categories", nargs="+", default=list(DEFAULT_CATEGORIES))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--img_size", type=int, default=256)
    parser.add_argument("--max_minutes", type=float, default=45.0)
    parser.add_argument("--output_csv", type=Path, default=Path("artifacts/benchmarks.csv"))
    parser.add_argument("--heatmap_dir", type=Path, default=Path("artifacts/cae_heatmaps"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} | AMP FP16: {device.type == 'cuda'} | max_minutes={args.max_minutes}")

    deadline = time.monotonic() + float(args.max_minutes) * 60.0
    for category in args.categories:
        if time.monotonic() >= deadline:
            print(f"Time limit ({args.max_minutes} min) reached; skipping remaining categories.")
            break
        row = train_and_evaluate_category(
            category=category,
            data_dir=args.data_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            img_size=args.img_size,
            deadline_monotonic=deadline,
            device=device,
            heatmap_dir=args.heatmap_dir,
        )
        append_benchmark_row(args.output_csv, row)
        print(
            f"[{category}] image_AUROC={row['image_auroc']:.4f} | "
            f"pixel_AUROC={row['pixel_auroc']:.4f} | "
            f"median_ms={row['median_latency_ms']:.3f} | "
            f"peak_VRAM={row['peak_vram_mb']:.2f} MB"
        )


if __name__ == "__main__":
    main()
