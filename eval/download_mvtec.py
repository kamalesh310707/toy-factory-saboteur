"""MVTec AD dataset verification and download helper for The Toy Factory Saboteur.

Checks that the 4 target MVTec AD categories (bottle, hazelnut, metal_nut,
cable) are present under data/mvtec_ad with train/good, test/, and
ground_truth/, and optionally downloads/extracts an archive URL if missing.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import tarfile
import urllib.request
from typing import Dict, List


DEFAULT_CATEGORIES = ("bottle", "hazelnut", "metal_nut", "cable")


def verify_mvtec_categories(
    data_dir: Path,
    categories: List[str],
) -> Dict[str, Dict[str, int]]:
    """Verify presence and image counts of MVTec AD categories."""
    report: Dict[str, Dict[str, int]] = {}
    for cat in categories:
        cat_dir = data_dir / cat
        train_good = cat_dir / "train" / "good"
        test_dir = cat_dir / "test"
        gt_dir = cat_dir / "ground_truth"
        if not train_good.exists() or not test_dir.exists() or not gt_dir.exists():
            raise FileNotFoundError(
                f"Incomplete MVTec AD category '{cat}' at '{cat_dir}'. "
                "Download MVTec AD (CC BY-NC-SA 4.0) and extract to data/mvtec_ad."
            )
        train_count = len(list(train_good.glob("*.png")))
        test_count = len(list(test_dir.rglob("*.png")))
        gt_count = len(list(gt_dir.rglob("*.png")))
        report[cat] = {
            "train_good": train_count,
            "test_total": test_count,
            "ground_truth": gt_count,
        }
    return report


def download_and_extract(url: str, data_dir: Path) -> None:
    """Download and extract an MVTec AD .tar.xz archive into data_dir."""
    data_dir.mkdir(parents=True, exist_ok=True)
    archive_path = data_dir / "mvtec_archive.tar.xz"
    print(f"Downloading {url} -> {archive_path} ...")
    urllib.request.urlretrieve(url, archive_path)
    print(f"Extracting {archive_path} -> {data_dir} ...")
    with tarfile.open(archive_path, mode="r:xz") as tf:
        tf.extractall(data_dir)
    archive_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify or download MVTec AD categories.")
    parser.add_argument("--data_dir", type=Path, default=Path("data/mvtec_ad"))
    parser.add_argument("--categories", nargs="+", default=list(DEFAULT_CATEGORIES))
    parser.add_argument("--url", type=str, default=None, help="Optional .tar.xz archive URL if dataset is missing.")
    args = parser.parse_args()

    try:
        report = verify_mvtec_categories(args.data_dir, args.categories)
    except FileNotFoundError:
        if not args.url:
            raise
        download_and_extract(args.url, args.data_dir)
        report = verify_mvtec_categories(args.data_dir, args.categories)

    for cat, counts in report.items():
        print(
            f"[{cat}] train/good={counts['train_good']} | "
            f"test={counts['test_total']} | gt_masks={counts['ground_truth']}"
        )


if __name__ == "__main__":
    main()
