"""Environment verification script for The Toy Factory Saboteur.

Reports Python version, PyTorch/OpenCV versions, CUDA/GPU availability,
and any missing project dependencies from requirements.txt.
"""

from importlib import metadata
import platform
import sys
from typing import Dict, List, Optional, Tuple


REQUIRED_PACKAGES: List[Tuple[str, str]] = [
    ("torch", "PyTorch"),
    ("torchvision", "torchvision"),
    ("timm", "timm"),
    ("opencv-python", "OpenCV"),
    ("numpy", "NumPy"),
    ("Pillow", "Pillow"),
    ("fastapi", "FastAPI"),
    ("uvicorn", "Uvicorn"),
    ("python-multipart", "python-multipart"),
    ("pydantic", "Pydantic"),
    ("pytest", "pytest"),
]


def get_distribution_version(dist_name: str) -> Optional[str]:
    """Return installed distribution version, or None if not installed."""
    try:
        return metadata.version(dist_name)
    except metadata.PackageNotFoundError:
        return None


def inspect_torch_and_cuda() -> Dict[str, str]:
    """Inspect PyTorch version, CUDA availability, and GPU device name."""
    info = {
        "torch_version": "Not installed",
        "cuda_available": "No (PyTorch not installed)",
        "gpu_name": "N/A",
    }
    try:
        import torch  # type: ignore

        info["torch_version"] = getattr(torch, "__version__", "Unknown")
        cuda_ok = bool(torch.cuda.is_available())
        info["cuda_available"] = "Yes" if cuda_ok else "No"
        if cuda_ok:
            device_count = torch.cuda.device_count()
            names = [torch.cuda.get_device_name(i) for i in range(device_count)]
            info["gpu_name"] = ", ".join(names) if names else "Unknown CUDA device"
        else:
            info["gpu_name"] = "None (CPU fallback active)"
    except ImportError:
        pass
    except Exception as exc:
        info["cuda_available"] = f"Error checking CUDA ({exc})"
    return info


def inspect_opencv() -> str:
    """Return installed OpenCV runtime version string."""
    try:
        import cv2  # type: ignore

        return getattr(cv2, "__version__", "Installed (version unknown)")
    except ImportError:
        return "Not installed"
    except Exception as exc:
        return f"Error importing cv2 ({exc})"


def main() -> int:
    """Print environment diagnostic report and return non-zero if packages are missing."""
    python_version = f"{platform.python_version()} ({sys.executable})"
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)

    torch_info = inspect_torch_and_cuda()
    opencv_version = inspect_opencv()

    missing: List[str] = []
    installed_summary: List[str] = []
    for dist_name, label in REQUIRED_PACKAGES:
        version = get_distribution_version(dist_name)
        if version is None:
            missing.append(dist_name)
            installed_summary.append(f"  - {label} ({dist_name}): MISSING")
        else:
            installed_summary.append(f"  - {label} ({dist_name}): {version}")

    print("=== ToyFactorySaboteur Environment Check ===")
    print(f"Python Version   : {python_version}")
    print(f"Virtual Env (.venv): {'Active' if in_venv else 'Not active (system/global Python)'}")
    print(f"PyTorch Version  : {torch_info['torch_version']}")
    print(f"OpenCV Version   : {opencv_version}")
    print(f"CUDA Available   : {torch_info['cuda_available']}")
    print(f"GPU Name         : {torch_info['gpu_name']}")
    print("\nDependencies:")
    for line in installed_summary:
        print(line)

    if missing:
        print(f"\nMissing dependencies ({len(missing)}): {', '.join(missing)}")
        print("Install them inside your activated .venv with:")
        print("  pip install -r requirements.txt")
        return 1

    print("\nAll required dependencies are installed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
