"""Tests for image preprocessing, ROI extraction, glare detection, and DINOv2 tensor prep."""

from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from config import ModelConfig, PreprocessConfig
from preprocess import (
    ImageValidationError,
    detect_glare,
    enhance_lab_clahe,
    extract_roi,
    load_image,
    preprocess_image,
    render_comparison_panel,
    resize_and_normalize_rgb,
    save_visualization,
)


def _make_synthetic_toy_image(width: int = 480, height: int = 400) -> np.ndarray:
    """Create a synthetic BGR inspection image with a textured centered product."""
    img = np.full((height, width, 3), 45, dtype=np.uint8)
    # Draw a textured central toy body inside the inner 60% of the frame.
    x1, y1 = int(width * 0.2), int(height * 0.2)
    x2, y2 = int(width * 0.8), int(height * 0.8)
    cv2.rectangle(img, (x1, y1), (x2, y2), (160, 110, 60), thickness=-1)
    cv2.circle(img, (width // 2, height // 2), min(width, height) // 7, (60, 130, 200), -1)
    return img


class TestImageInputValidation:
    """Validate path and OpenCV array loading and error handling."""

    def test_valid_bgr_array_and_file_paths(self, tmp_path: Path) -> None:
        img = _make_synthetic_toy_image()
        png_path = tmp_path / "toy.png"
        jpg_path = tmp_path / "toy.jpg"
        assert cv2.imwrite(str(png_path), img)
        assert cv2.imwrite(str(jpg_path), img)

        loaded_arr = load_image(img)
        loaded_png = load_image(png_path)
        loaded_jpg = load_image(str(jpg_path))

        assert loaded_arr.shape == (400, 480, 3)
        assert loaded_arr.dtype == np.uint8
        assert loaded_png.shape == (400, 480, 3)
        assert loaded_jpg.shape == (400, 480, 3)

    def test_grayscale_and_bgra_arrays_normalized_to_3ch_bgr(self) -> None:
        gray = np.full((100, 120), 128, dtype=np.uint8)
        bgra = np.full((100, 120, 4), 200, dtype=np.uint8)

        assert load_image(gray).shape == (100, 120, 3)
        assert load_image(bgra).shape == (100, 120, 3)

    @pytest.mark.parametrize(
        ("pixel", "color_space"),
        [
            ((30, 120, 210), "BGR"),
            ((30, 120, 210, 255), "BGR"),
            ((30, 120, 210, 128), "BGRA"),
            ((210, 120, 30), "RGB"),
            ((210, 120, 30, 255), "RGB"),
            ((210, 120, 30, 128), "RGBA"),
        ],
    )
    def test_bgr_bgra_rgb_rgba_inputs_convert_to_correct_bgr_order(
        self, pixel: tuple, color_space: str
    ) -> None:
        arr = np.empty((40, 50, len(pixel)), dtype=np.uint8)
        arr[:, :] = pixel

        loaded_bgr = load_image(arr, input_color_space=color_space)

        assert loaded_bgr.shape == (40, 50, 3)
        assert loaded_bgr.dtype == np.uint8
        assert tuple(int(v) for v in loaded_bgr[0, 0]) == (30, 120, 210)

    def test_invalid_color_space_raises_value_error(self) -> None:
        img = np.zeros((20, 20, 3), dtype=np.uint8)
        with pytest.raises(ValueError, match="Unsupported input_color_space"):
            load_image(img, input_color_space="HSV")

    def test_invalid_file_paths_raise_validation_error(self, tmp_path: Path) -> None:
        missing = tmp_path / "does_not_exist.png"
        with pytest.raises(ImageValidationError, match="does not exist"):
            load_image(missing)

        bad_ext = tmp_path / "notes.txt"
        bad_ext.write_text("not an image", encoding="utf-8")
        with pytest.raises(ImageValidationError, match="Unsupported image format"):
            load_image(bad_ext)

        empty_png = tmp_path / "empty.png"
        empty_png.write_bytes(b"")
        with pytest.raises(ImageValidationError, match="empty"):
            load_image(empty_png)

        corrupt_png = tmp_path / "corrupt.png"
        corrupt_png.write_bytes(b"not-valid-png-bytes-12345")
        with pytest.raises(ImageValidationError, match="corrupted"):
            load_image(corrupt_png)

    @pytest.mark.parametrize(
        "bad_input",
        [
            np.array([], dtype=np.uint8),
            np.zeros((10,), dtype=np.uint8),
            np.zeros((1, 1, 3), dtype=np.uint8),
            np.zeros((32, 32, 2), dtype=np.uint8),
            np.zeros((32, 32, 3), dtype=np.int32),
            np.full((32, 32, 3), np.nan, dtype=np.float32),
            "invalid_non_existent_string.png",
            12345,
        ],
    )
    def test_invalid_arrays_and_types_raise_validation_error(self, bad_input) -> None:
        with pytest.raises(ImageValidationError):
            load_image(bad_input)  # type: ignore[arg-type]


class TestROIExtraction:
    """Verify configurable center ROI cropping and zero-copy view behavior."""

    def test_default_center_roi_crops_conservatively_around_center(self) -> None:
        img = _make_synthetic_toy_image(width=400, height=300)
        cfg = PreprocessConfig()  # default roi_center_scale = 0.90

        roi, (x1, y1, x2, y2) = extract_roi(img, cfg=cfg)

        assert (x1, y1, x2, y2) == (20, 15, 380, 285)
        assert roi.shape == (270, 360, 3)
        assert np.shares_memory(roi, img)

    def test_custom_center_scale_and_explicit_roi_box(self) -> None:
        img = _make_synthetic_toy_image(width=500, height=400)

        tight_cfg = PreprocessConfig(roi_center_scale=0.80)
        roi_tight, coords_tight = extract_roi(img, cfg=tight_cfg)
        assert coords_tight == (50, 40, 450, 360)
        assert roi_tight.shape == (320, 400, 3)

        box_cfg = PreprocessConfig(roi_box=(0.1, 0.25, 0.9, 0.75))
        roi_box, coords_box = extract_roi(img, cfg=box_cfg)
        assert coords_box == (50, 100, 450, 300)
        assert roi_box.shape == (200, 400, 3)

    def test_invalid_roi_config_raises_value_error(self) -> None:
        img = _make_synthetic_toy_image(200, 200)
        with pytest.raises(ValueError):
            extract_roi(img, cfg=PreprocessConfig(roi_center_scale=0.05))
        with pytest.raises(ValueError):
            extract_roi(img, cfg=PreprocessConfig(roi_box=(0.8, 0.2, 0.3, 0.9)))


class TestGlareDetection:
    """Verify LAB specular glare percentage calculation and warning flag."""

    def test_normal_image_has_no_glare_warning(self) -> None:
        img = _make_synthetic_toy_image(300, 300)
        report = detect_glare(img, cfg=PreprocessConfig())

        assert report.glare_percentage == pytest.approx(0.0, abs=0.01)
        assert report.glare_warning is False
        assert report.excessive_glare is False
        assert report.glare_mask.shape == (300, 300)

    def test_synthetic_specular_highlight_triggers_glare_warning(self) -> None:
        img = _make_synthetic_toy_image(200, 200)
        # Paint a pure white 100x40 specular patch (4000 / 40000 = 10% of pixels).
        img[20:60, 50:150] = (255, 255, 255)
        cfg = PreprocessConfig(glare_l_threshold=245, glare_area_warn_ratio=0.05)

        report = detect_glare(img, cfg=cfg)

        assert report.glare_percentage == pytest.approx(10.0, abs=0.5)
        assert report.glare_warning is True
        assert report.excessive_glare is False
        assert int(np.count_nonzero(report.glare_mask)) == 4000


class TestEnhancementNormalizationAndTensor:
    """Verify LAB+CLAHE enhancement, RGB ordering, 336x336 output, and DINOv2 normalization."""

    def test_lab_clahe_enhances_low_contrast_image_and_outputs_rgb(self) -> None:
        # Low-contrast gradient with a red tint in BGR (B=20, G=30, R=90..110).
        grad = np.linspace(40, 80, 256, dtype=np.uint8)
        img_bgr = np.zeros((256, 256, 3), dtype=np.uint8)
        img_bgr[:, :, 0] = 20
        img_bgr[:, :, 1] = 30
        img_bgr[:, :, 2] = grad[None, :]

        enhanced_rgb = enhance_lab_clahe(img_bgr, cfg=PreprocessConfig())

        assert enhanced_rgb.shape == (256, 256, 3)
        assert enhanced_rgb.dtype == np.uint8
        # Verify RGB channel ordering: R (ch 0) > G (ch 1) > B (ch 2).
        assert enhanced_rgb[:, :, 0].mean() > enhanced_rgb[:, :, 1].mean()
        assert enhanced_rgb[:, :, 1].mean() > enhanced_rgb[:, :, 2].mean()
        # CLAHE should expand luminance standard deviation on low-contrast input.
        orig_l_std = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)[:, :, 0].std()
        enh_l_std = cv2.cvtColor(enhanced_rgb, cv2.COLOR_RGB2LAB)[:, :, 0].std()
        assert enh_l_std > orig_l_std

    def test_dinov2_resize_and_normalization_values(self) -> None:
        model_cfg = ModelConfig()
        rgb = np.zeros((120, 160, 3), dtype=np.uint8)
        rgb[:, :, 0] = 255  # Pure red

        resized, tensor = resize_and_normalize_rgb(rgb, model_cfg=model_cfg, add_batch_dim=False)

        assert resized.shape == (336, 336, 3)
        assert tensor.shape == (3, 336, 336)
        assert tensor.dtype == torch.float32
        assert tensor.device.type == "cpu"

        expected_r = (1.0 - model_cfg.imagenet_mean[0]) / model_cfg.imagenet_std[0]
        expected_g = (0.0 - model_cfg.imagenet_mean[1]) / model_cfg.imagenet_std[1]
        expected_b = (0.0 - model_cfg.imagenet_mean[2]) / model_cfg.imagenet_std[2]
        assert tensor[0].mean().item() == pytest.approx(expected_r, rel=1e-4)
        assert tensor[1].mean().item() == pytest.approx(expected_g, rel=1e-4)
        assert tensor[2].mean().item() == pytest.approx(expected_b, rel=1e-4)

    def test_end_to_end_preprocess_image_outputs_expected_shapes(self, tmp_path: Path) -> None:
        img = _make_synthetic_toy_image(640, 480)
        img_path = tmp_path / "sample.png"
        cv2.imwrite(str(img_path), img)

        result = preprocess_image(img_path, add_batch_dim=True)

        assert result.original_bgr.shape == (480, 640, 3)
        assert result.roi_bgr.shape == (432, 576, 3)
        assert result.enhanced_rgb.shape == (432, 576, 3)
        assert result.resized_rgb.shape == (336, 336, 3)
        assert result.tensor.shape == (1, 3, 336, 336)
        assert result.tensor.dtype == torch.float32
        assert result.tensor.device.type == "cpu"
        assert result.glare.glare_mask.shape == (432, 576)


class TestVisualization:
    """Verify comparison panel generation and saving."""

    def test_render_and_save_visualization(self, tmp_path: Path) -> None:
        img = _make_synthetic_toy_image(400, 300)
        img[100:140, 150:250] = (255, 255, 255)
        result = preprocess_image(img)

        panel = render_comparison_panel(result, target_height=336)
        assert panel.ndim == 3
        assert panel.shape[0] == 336
        assert panel.shape[2] == 3

        out_file = tmp_path / "vis" / "preprocess_panel.png"
        saved_path = save_visualization(result, out_file, save_individual=True)

        assert saved_path.exists()
        assert (tmp_path / "vis" / "preprocess_panel_original.png").exists()
        assert (tmp_path / "vis" / "preprocess_panel_roi.png").exists()
        assert (tmp_path / "vis" / "preprocess_panel_enhanced.png").exists()
        loaded_panel = cv2.imread(str(saved_path))
        assert loaded_panel is not None
        assert loaded_panel.shape == panel.shape
