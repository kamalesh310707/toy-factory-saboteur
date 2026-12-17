"""Tier 2 Offline Reference PatchCore (WideResNet50) for MVTec AD benchmarking.

Extracts frozen ImageNet wide_resnet50_2 layer2 + layer3 patch features at
224x224, applies 10% greedy k-center coreset subsampling, and scores test
images via exact PyTorch cosine/L2 distance (no FAISS) under FP16/AMP.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import Wide_ResNet50_2_Weights, wide_resnet50_2


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def preprocess_patchcore(image_bgr: np.ndarray, img_size: int = 224) -> torch.Tensor:
    """Resize BGR image to (1, 3, img_size, img_size) ImageNet-normalized tensor."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
    arr = resized.astype(np.float32) / 255.0
    mean = np.array(IMAGENET_MEAN, dtype=np.float32)
    std = np.array(IMAGENET_STD, dtype=np.float32)
    arr = (arr - mean) / std
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).float()


def greedy_coreset_subsample(
    vectors: torch.Tensor,
    ratio: float = 0.10,
    seed: int = 42,
    proj_dim: int = 128,
) -> torch.Tensor:
    """Select a greedy k-center coreset of size max(1, int(N * ratio)) using random projection."""
    n = int(vectors.shape[0])
    target = max(1, min(n, int(round(n * float(ratio)))))
    if target >= n:
        return vectors

    rng = torch.Generator(device="cpu").manual_seed(seed)
    if vectors.shape[1] > proj_dim:
        proj = torch.randn((vectors.shape[1], proj_dim), generator=rng, dtype=torch.float32) / np.sqrt(proj_dim)
        proj = proj.to(device=vectors.device)
        pts = vectors.float() @ proj
    else:
        pts = vectors.float()

    start_idx = int(torch.randint(0, n, (1,), generator=rng).item())
    selected: List[int] = [start_idx]
    min_dists = torch.cdist(pts, pts[start_idx : start_idx + 1]).squeeze(1)

    for _ in range(1, target):
        next_idx = int(torch.argmax(min_dists).item())
        selected.append(next_idx)
        d = torch.cdist(pts, pts[next_idx : next_idx + 1]).squeeze(1)
        min_dists = torch.minimum(min_dists, d)

    idx_tensor = torch.tensor(selected, dtype=torch.long, device=vectors.device)
    return vectors[idx_tensor]


class PatchCoreEngine:
    """Frozen WideResNet50 layer2 + layer3 PatchCore reference engine."""

    def __init__(
        self,
        img_size: int = 224,
        coreset_ratio: float = 0.10,
        device: Optional[torch.device] = None,
        pretrained: bool = True,
    ) -> None:
        self.img_size = int(img_size)
        self.coreset_ratio = float(coreset_ratio)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.pretrained = pretrained
        self._model: Optional[nn.Module] = None
        self._hook_outputs: Dict[str, torch.Tensor] = {}
        self.memory_bank: Optional[torch.Tensor] = None

    def load_model(self) -> nn.Module:
        if self._model is not None:
            return self._model
        weights = Wide_ResNet50_2_Weights.IMAGENET1K_V1 if self.pretrained else None
        model = wide_resnet50_2(weights=weights)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        def _hook(name: str):
            def fn(_mod, _inp, out):
                self._hook_outputs[name] = out
            return fn

        model.layer2.register_forward_hook(_hook("layer2"))
        model.layer3.register_forward_hook(_hook("layer3"))
        model.to(self.device)
        self._model = model
        return model

    def extract_patch_embeddings(self, batch: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int]]:
        """Return L2-normalized (B, H*W, 1536) patch embeddings and spatial (H, W)."""
        model = self.load_model()
        x = batch.to(self.device)
        use_amp = self.device.type == "cuda"
        self._hook_outputs.clear()
        with torch.inference_mode():
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                _ = model(x)
        f2 = self._hook_outputs["layer2"].float()
        f3 = self._hook_outputs["layer3"].float()
        f2 = F.avg_pool2d(f2, kernel_size=3, stride=1, padding=1)
        f3 = F.avg_pool2d(f3, kernel_size=3, stride=1, padding=1)
        f3_up = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        concat = torch.cat([f2, f3_up], dim=1)  # (B, 1536, H, W)
        b, c, h, w = concat.shape
        tokens = concat.permute(0, 2, 3, 1).reshape(b, h * w, c)
        return F.normalize(tokens, p=2, dim=-1), (h, w)

    def fit(self, train_images_bgr: Sequence[np.ndarray], seed: int = 42) -> torch.Tensor:
        """Build 10% greedy coreset memory bank from normal BGR images."""
        all_patches: List[torch.Tensor] = []
        for img in train_images_bgr:
            t = preprocess_patchcore(img, self.img_size)
            emb, _ = self.extract_patch_embeddings(t)
            all_patches.append(emb.squeeze(0).cpu())
        full_bank = torch.cat(all_patches, dim=0)
        if full_bank.shape[0] > 40000:
            # Cap pre-coreset pool for fast k-center on 4 GB VRAM machines
            rng = torch.Generator(device="cpu").manual_seed(seed)
            perm = torch.randperm(full_bank.shape[0], generator=rng)[:40000]
            full_bank = full_bank[perm]
        coreset = greedy_coreset_subsample(full_bank, ratio=self.coreset_ratio, seed=seed)
        self.memory_bank = coreset.to(
            device=self.device,
            dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
        )
        return self.memory_bank

    def predict(self, image_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
        """Return (upsampled_anomaly_map (img_size, img_size), image_score)."""
        if self.memory_bank is None:
            raise RuntimeError("PatchCoreEngine.fit() must be called before predict().")
        t = preprocess_patchcore(image_bgr, self.img_size)
        emb, (gh, gw) = self.extract_patch_embeddings(t)
        q = emb.squeeze(0).to(dtype=self.memory_bank.dtype)
        sim = q @ self.memory_bank.T
        patch_scores = (1.0 - torch.max(sim, dim=1).values).float().cpu().numpy().reshape(gh, gw)
        image_score = float(np.max(patch_scores))
        up = cv2.resize(patch_scores, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
        up = cv2.GaussianBlur(up, (0, 0), sigmaX=4.0)
        return up, image_score
