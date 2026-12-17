"""Image preprocessing module for The Toy Factory Saboteur.

Handles image validation, configurable center ROI extraction, specular glare
detection in LAB space, CLAHE luminance normalization, DINOv2-S tensor
preparation (336x336 RGB normalized), and inspection visualization helpers.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import torch

from config import CONFIG, ModelConfig, PreprocessConfig


SUPPORTED_IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})
SUPPORTED_COLOR_SPACES = frozenset({"BGR", "BGRA", "RGB", "RGBA"})
FULL_FRAME_BOX: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)


class ImageValidationError(ValueError):
    """Raised when an input image path or array is missing, corrupted, or invalid."""


@dataclass(frozen=True)
class GlareReport:
    """Specular glare analysis summary computed from the LAB luminance channel."""

    glare_ratio: float
    glare_percentage: float
    glare_warning: bool
    excessive_glare: bool
    glare_mask: np.ndarray  # Binary uint8 mask (0 or 255) matching ROI spatial shape


@dataclass
class PreprocessResult:
    """Container holding preprocessing outputs and metadata for downstream stages."""

    original_bgr: np.ndarray
    roi_bgr: np.ndarray
    roi_coords: Tuple[int, int, int, int]  # (x1, y1, x2, y2) pixel coordinates in original image
    enhanced_rgb: np.ndarray
    resized_rgb: np.ndarray
    tensor: torch.Tensor
    glare: GlareReport
    disc_mask: Optional[np.ndarray] = None


def _validate_image_array(image: np.ndarray, input_color_space: str = "BGR") -> np.ndarray:
    """Validate an in-memory image array and normalize channel/dtype layout to 3-channel BGR."""
    color_space = input_color_space.upper()
    if color_space not in SUPPORTED_COLOR_SPACES:
        raise ValueError(
            f"Unsupported input_color_space '{input_color_space}'; "
            f"use one of {sorted(SUPPORTED_COLOR_SPACES)}."
        )

    if not isinstance(image, np.ndarray):
        raise ImageValidationError(f"Expected numpy.ndarray, got {type(image).__name__}.")
    if image.size == 0 or image.ndim not in (2, 3):
        raise ImageValidationError(
            f"Invalid image shape {image.shape}; expected non-empty 2D or 3D array."
        )

    height, width = image.shape[:2]
    if height < 2 or width < 2:
        raise ImageValidationError(
            f"Image dimensions ({width}x{height}) are too small; minimum is 2x2."
        )

    if image.ndim == 3 and image.shape[2] not in (1, 3, 4):
        raise ImageValidationError(
            f"Unsupported channel count {image.shape[2]}; expected 1, 3, or 4 channels."
        )

    if np.issubdtype(image.dtype, np.floating):
        if not np.isfinite(image).all():
            raise ImageValidationError("Floating-point image contains NaN or Inf values.")
        max_val = float(np.max(image))
        min_val = float(np.min(image))
        if min_val < 0.0:
            raise ImageValidationError("Floating-point image cannot contain negative pixel values.")
        scale = 255.0 if max_val <= 1.0 else 1.0
        if max_val > 255.0:
            raise ImageValidationError(
                f"Floating-point pixel max {max_val} exceeds expected [0, 1] or [0, 255] range."
            )
        image = np.clip(image * scale, 0.0, 255.0).astype(np.uint8)
    elif image.dtype == np.uint16:
        image = (image >> 8).astype(np.uint8)
    elif image.dtype != np.uint8:
        raise ImageValidationError(f"Unsupported image dtype {image.dtype}; expected uint8.")

    if image.ndim == 2 or image.shape[2] == 1:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    is_rgb_order = color_space in ("RGB", "RGBA")
    if image.shape[2] == 4:
        code = cv2.COLOR_RGBA2BGR if is_rgb_order else cv2.COLOR_BGRA2BGR
        return cv2.cvtColor(image, code)
    if is_rgb_order:
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image


def load_image(
    source: Union[str, Path, np.ndarray],
    input_color_space: str = "BGR",
) -> np.ndarray:
    """Load and validate an image from a filesystem path or an OpenCV numpy array.

    Returns a validated 3-channel uint8 BGR image ready for ROI extraction.
    """
    color_space = input_color_space.upper()
    if color_space not in SUPPORTED_COLOR_SPACES:
        raise ValueError(
            f"Unsupported input_color_space '{input_color_space}'; "
            f"use one of {sorted(SUPPORTED_COLOR_SPACES)}."
        )

    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists() or not path.is_file():
            raise ImageValidationError(f"Image file does not exist: {path}")
        if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
            raise ImageValidationError(
                f"Unsupported image format '{path.suffix}'. Supported: {sorted(SUPPORTED_IMAGE_EXTENSIONS)}"
            )
        if path.stat().st_size == 0:
            raise ImageValidationError(f"Image file is empty (0 bytes): {path}")

        decoded = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if decoded is None:
            raise ImageValidationError(f"Failed to decode corrupted or unreadable image: {path}")
        # OpenCV decodes filesystem images in BGR/BGRA/Gray order.
        return _validate_image_array(decoded, input_color_space="BGR")

    if isinstance(source, np.ndarray):
        return _validate_image_array(source, input_color_space=color_space)

    raise ImageValidationError(
        f"Unsupported image input type {type(source).__name__}; expected str, Path, or numpy.ndarray."
    )


def resolve_roi_bounds(
    image_shape: Tuple[int, int],
    cfg: PreprocessConfig = CONFIG.preprocess,
) -> Tuple[int, int, int, int]:
    """Compute clamped pixel ROI coordinates (x1, y1, x2, y2) from PreprocessConfig."""
    height, width = image_shape[:2]

    if cfg.roi_box != FULL_FRAME_BOX:
        x1_n, y1_n, x2_n, y2_n = cfg.roi_box
        if not (0.0 <= x1_n < x2_n <= 1.0 and 0.0 <= y1_n < y2_n <= 1.0):
            raise ValueError(
                f"Invalid normalized roi_box {cfg.roi_box}; expected 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1."
            )
    else:
        scale = cfg.roi_center_scale
        if not (0.1 <= scale <= 1.0):
            raise ValueError(f"roi_center_scale must be within [0.1, 1.0], got {scale}.")
        margin = (1.0 - scale) * 0.5
        x1_n = margin
        y1_n = margin
        x2_n = 1.0 - margin
        y2_n = 1.0 - margin

    x1 = max(0, min(width - 1, int(round(x1_n * width))))
    y1 = max(0, min(height - 1, int(round(y1_n * height))))
    x2 = max(x1 + 1, min(width, int(round(x2_n * width))))
    y2 = max(y1 + 1, min(height, int(round(y2_n * height))))
    return x1, y1, x2, y2


def extract_roi(
    image_bgr: np.ndarray,
    cfg: PreprocessConfig = CONFIG.preprocess,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Extract a zero-copy center or configured ROI view from a validated BGR image."""
    x1, y1, x2, y2 = resolve_roi_bounds(image_bgr.shape[:2], cfg)
    return image_bgr[y1:y2, x1:x2], (x1, y1, x2, y2)


def _detect_glare_from_l(l_channel: np.ndarray, cfg: PreprocessConfig) -> GlareReport:
    """Compute specular glare mask, percentage, and warning flags from an LAB L-channel."""
    if not (0 <= cfg.glare_l_threshold <= 255):
        raise ValueError(f"glare_l_threshold must be in [0, 255], got {cfg.glare_l_threshold}.")

    glare_bool = l_channel >= cfg.glare_l_threshold
    glare_mask = np.where(glare_bool, np.uint8(255), np.uint8(0))
    glare_ratio = float(np.count_nonzero(glare_bool)) / float(l_channel.size)
    glare_percentage = glare_ratio * 100.0
    glare_warning = glare_ratio >= cfg.glare_area_warn_ratio
    excessive_glare = glare_ratio >= cfg.glare_area_reject_ratio

    return GlareReport(
        glare_ratio=glare_ratio,
        glare_percentage=glare_percentage,
        glare_warning=glare_warning,
        excessive_glare=excessive_glare,
        glare_mask=glare_mask,
    )


def detect_glare(
    image_bgr: np.ndarray,
    cfg: PreprocessConfig = CONFIG.preprocess,
) -> GlareReport:
    """Detect specular highlights in LAB color space without marking glare as a defect."""
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_channel = lab[:, :, 0]
    return _detect_glare_from_l(l_channel, cfg)


def enhance_lab_clahe(
    image_bgr: np.ndarray,
    cfg: PreprocessConfig = CONFIG.preprocess,
    lab_image: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply CLAHE to the LAB luminance channel and convert the enhanced image to RGB."""
    lab = lab_image if lab_image is not None else cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=cfg.clahe_clip_limit,
        tileGridSize=cfg.clahe_tile_grid_size,
    )
    l_enhanced = clahe.apply(l_channel)
    lab_enhanced = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)


def resize_and_normalize_rgb(
    image_rgb: np.ndarray,
    model_cfg: ModelConfig = CONFIG.model,
    add_batch_dim: bool = False,
) -> Tuple[np.ndarray, torch.Tensor]:
    """Resize an RGB image to model input resolution and build a DINOv2-normalized CPU tensor."""
    target_size = model_cfg.input_size
    height, width = image_rgb.shape[:2]
    interp = cv2.INTER_AREA if (height > target_size or width > target_size) else cv2.INTER_LINEAR

    if height == target_size and width == target_size:
        resized_rgb = np.ascontiguousarray(image_rgb)
    else:
        resized_rgb = cv2.resize(image_rgb, (target_size, target_size), interpolation=interp)

    # Convert HWC uint8 [0, 255] -> CHW float32 [0.0, 1.0] on CPU
    tensor = torch.from_numpy(resized_rgb).permute(2, 0, 1).to(dtype=torch.float32) / 255.0

    mean = torch.tensor(model_cfg.imagenet_mean, dtype=torch.float32).view(3, 1, 1)
    std = torch.tensor(model_cfg.imagenet_std, dtype=torch.float32).view(3, 1, 1)
    tensor = (tensor - mean) / std

    if add_batch_dim:
        tensor = tensor.unsqueeze(0)

    return resized_rgb, tensor


def preprocess_image(
    source: Union[str, Path, np.ndarray],
    preprocess_cfg: PreprocessConfig = CONFIG.preprocess,
    model_cfg: ModelConfig = CONFIG.model,
    input_color_space: str = "BGR",
    add_batch_dim: bool = False,
    circular_crop: bool = False,
) -> PreprocessResult:
    """Run the full preprocessing pipeline on a file path or OpenCV array.

    Steps:
    1. Load and validate image input.
    2. Extract configured center/explicit ROI view.
    3. Convert ROI once to LAB, compute glare percentage/flag, and apply CLAHE to L.
    4. Optionally apply circular crop, then convert to RGB, resize to 336x336, and normalize.
    """
    original_bgr = load_image(source, input_color_space=input_color_space)
    roi_bgr, roi_coords = extract_roi(original_bgr, cfg=preprocess_cfg)

    # Single LAB conversion shared between glare analysis and CLAHE enhancement.
    roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
    glare_report = _detect_glare_from_l(roi_lab[:, :, 0], preprocess_cfg)
    enhanced_rgb = enhance_lab_clahe(roi_bgr, cfg=preprocess_cfg, lab_image=roi_lab)
    disc_mask: Optional[np.ndarray] = None
    if circular_crop:
        enhanced_rgb, disc_mask = apply_circular_crop(enhanced_rgb)
    resized_rgb, tensor = resize_and_normalize_rgb(
        enhanced_rgb,
        model_cfg=model_cfg,
        add_batch_dim=add_batch_dim,
    )

    return PreprocessResult(
        original_bgr=original_bgr,
        roi_bgr=roi_bgr,
        roi_coords=roi_coords,
        enhanced_rgb=enhanced_rgb,
        resized_rgb=resized_rgb,
        tensor=tensor,
        glare=glare_report,
        disc_mask=disc_mask,
    )


def _fit_panel_tile(image_bgr: np.ndarray, target_height: int, label: str) -> np.ndarray:
    """Resize a visualization tile proportionally and draw a legible header banner."""
    h, w = image_bgr.shape[:2]
    scale = target_height / float(h)
    target_width = max(1, int(round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    tile = cv2.resize(image_bgr, (target_width, target_height), interpolation=interp)

    cv2.rectangle(tile, (0, 0), (target_width, 28), (20, 20, 20), thickness=-1)
    cv2.putText(
        tile,
        label,
        (8, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return tile


def render_comparison_panel(result: PreprocessResult, target_height: int = 336) -> np.ndarray:
    """Build a side-by-side BGR comparison panel: Original (with ROI box) | ROI | Enhanced."""
    x1, y1, x2, y2 = result.roi_coords
    orig_vis = result.original_bgr.copy()
    cv2.rectangle(orig_vis, (x1, y1), (max(x1, x2 - 1), max(y1, y2 - 1)), (0, 220, 120), 2)

    roi_vis = result.roi_bgr.copy()
    if np.any(result.glare.glare_mask):
        # Tint detected specular pixels amber so operators can inspect glare separately from defects.
        glare_idx = result.glare.glare_mask > 0
        roi_vis[glare_idx] = (
            0.5 * roi_vis[glare_idx] + 0.5 * np.array([0, 180, 255], dtype=np.float32)
        ).astype(np.uint8)

    enhanced_bgr = cv2.cvtColor(result.enhanced_rgb, cv2.COLOR_RGB2BGR)

    glare_tag = "WARN" if result.glare.glare_warning else "OK"
    tiles = [
        _fit_panel_tile(orig_vis, target_height, "Original + ROI"),
        _fit_panel_tile(
            roi_vis,
            target_height,
            f"ROI (Glare {result.glare.glare_percentage:.1f}% {glare_tag})",
        ),
        _fit_panel_tile(enhanced_bgr, target_height, "Enhanced (LAB CLAHE -> RGB)"),
    ]
    return cv2.hconcat(tiles)


def save_visualization(
    result: PreprocessResult,
    output_path: Union[str, Path],
    save_individual: bool = False,
    target_height: int = 336,
) -> Path:
    """Save the side-by-side preprocessing panel (and optionally individual stage images)."""
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    panel_bgr = render_comparison_panel(result, target_height=target_height)
    if not cv2.imwrite(str(out_path), panel_bgr):
        raise OSError(f"Failed to write preprocessing visualization to {out_path}")

    if save_individual:
        stem = out_path.stem
        suffix = out_path.suffix or ".png"
        cv2.imwrite(str(out_path.with_name(f"{stem}_original{suffix}")), result.original_bgr)
        cv2.imwrite(str(out_path.with_name(f"{stem}_roi{suffix}")), result.roi_bgr)
        cv2.imwrite(
            str(out_path.with_name(f"{stem}_enhanced{suffix}")),
            cv2.cvtColor(result.enhanced_rgb, cv2.COLOR_RGB2BGR),
        )

    return out_path


def display_visualization(
    result: PreprocessResult,
    window_name: str = "ToyFactorySaboteur - Preprocessing",
    wait_ms: int = 0,
    target_height: int = 336,
) -> None:
    """Display the preprocessing comparison panel in an OpenCV window."""
    panel_bgr = render_comparison_panel(result, target_height=target_height)
    cv2.imshow(window_name, panel_bgr)
    cv2.waitKey(wait_ms)
    cv2.destroyWindow(window_name)


def apply_circular_crop(
    image_rgb_or_bgr: np.ndarray,
    fill_color: Optional[Tuple[int, int, int]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply a centered circular crop, filling outside pixels with the mat color.

    Returns (cropped_image, disc_mask_uint8).
    """
    h, w = image_rgb_or_bgr.shape[:2]
    disc_mask = np.zeros((h, w), dtype=np.uint8)
    center = (w // 2, h // 2)
    radius = max(1, min(h, w) // 2)
    cv2.circle(disc_mask, center, radius, 255, -1)

    if fill_color is None:
        border_px = np.concatenate(
            [
                image_rgb_or_bgr[0, :, :],
                image_rgb_or_bgr[h - 1, :, :],
                image_rgb_or_bgr[:, 0, :],
                image_rgb_or_bgr[:, w - 1, :],
            ],
            axis=0,
        )
        med = np.median(border_px, axis=0).astype(np.uint8)
        fill_vec = med
    else:
        fill_vec = np.array(fill_color, dtype=np.uint8)

    out = image_rgb_or_bgr.copy()
    out[disc_mask == 0] = fill_vec
    return out, disc_mask


def compute_disc_patch_mask(grid_size: Tuple[int, int] = (24, 24)) -> np.ndarray:
    """Return boolean (H_grid, W_grid) mask of patches whose centres lie inside the inscribed disc."""
    gh, gw = int(grid_size[0]), int(grid_size[1])
    yy, xx = np.mgrid[0:gh, 0:gw]
    cy = (gh - 1) / 2.0
    cx = (gw - 1) / 2.0
    r = min(gh, gw) / 2.0
    return ((yy - cy) ** 2 + (xx - cx) ** 2) <= (r ** 2)


def compute_empty_mat_reference(frames_bgr: Sequence[np.ndarray]) -> np.ndarray:
    """Compute a median empty-mat reference image from 1-5 BGR frames."""
    if not frames_bgr:
        raise ImageValidationError("Cannot compute empty-mat reference from empty frame list.")
    stack = np.stack([f.astype(np.uint8) for f in frames_bgr], axis=0)
    return np.median(stack, axis=0).astype(np.uint8)


def compute_foreground_mask_from_reference(
    roi_bgr: np.ndarray,
    empty_mat_ref_bgr: np.ndarray,
    chroma_thresh: float = 12.0,
    luma_ratio_thresh: float = 0.25,
) -> np.ndarray:
    """Compute chroma-first foreground mask against an empty-mat reference."""
    if empty_mat_ref_bgr.shape[:2] != roi_bgr.shape[:2]:
        ref = cv2.resize(
            empty_mat_ref_bgr, (roi_bgr.shape[1], roi_bgr.shape[0]), interpolation=cv2.INTER_AREA
        )
    else:
        ref = empty_mat_ref_bgr

    lab_curr = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_ref = cv2.cvtColor(ref, cv2.COLOR_BGR2LAB).astype(np.float32)

    chroma_diff = np.linalg.norm(lab_curr[:, :, 1:3] - lab_ref[:, :, 1:3], axis=2)
    luma_diff = np.abs(lab_curr[:, :, 0] - lab_ref[:, :, 0]) / np.maximum(lab_ref[:, :, 0], 20.0)

    fg = np.logical_or(chroma_diff >= chroma_thresh, luma_diff >= luma_ratio_thresh).astype(np.uint8) * 255
    fg = cv2.GaussianBlur(fg, (5, 5), 0)
    _, fg = cv2.threshold(fg, 127, 255, cv2.THRESH_BINARY)
    kernel = np.ones((3, 3), dtype=np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, kernel)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
    return fg
