
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError


SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tif", ".tiff", ".webp", ".gif"
}

SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "val": "validation",
    "valid": "validation",
    "validation": "validation",
    "test": "test",
    "testing": "test",
}


def find_dataset_images(
    dataset_path: str | Path,
    dataset_format: str
) -> list[dict[str, str]]:
    """Find images and assign their split/class labels correctly."""

    root = Path(dataset_path).expanduser().resolve()

    if not root.is_dir():
        raise ValueError("Dataset path does not exist or is not a folder.")

    dataset_format = str(dataset_format).lower().strip()

    if dataset_format == "classification":
        search_root = root
    elif dataset_format == "yolo":
        search_root = root / "images"
        if not search_root.is_dir():
            raise ValueError("YOLO dataset must contain an images folder.")
    else:
        raise ValueError(
            "dataset_format must be 'classification' or 'yolo'."
        )

    results = []

    for file_path in sorted(search_root.rglob("*")):
        if (
            not file_path.is_file()
            or file_path.suffix.lower() not in SUPPORTED_EXTENSIONS
        ):
            continue

        relative = file_path.relative_to(search_root)
        parts = relative.parts

        split = "unspecified"
        class_name = ""

        if dataset_format == "classification":
            if len(parts) >= 2:
                first_folder = parts[0]
                normalized_split = SPLIT_ALIASES.get(
                    first_folder.lower()
                )

                if normalized_split:
                    split = normalized_split
                    if len(parts) >= 3:
                        class_name = parts[1]
                else:
                    # Flat classification: class_name/image.jpg
                    class_name = first_folder

        else:
            # YOLO: images/train/image.jpg
            if len(parts) >= 2:
                split = SPLIT_ALIASES.get(
                    parts[0].lower(),
                    "unspecified"
                )

        results.append({
            "path": str(file_path),
            "relative_path": str(relative),
            "split": split,
            "class_name": class_name,
        })

    return results


def _prepare_small_rgb(
    image: Image.Image,
    max_side: int = 1024
) -> np.ndarray:
    """Create a small RGB image for efficient quality calculations."""

    image = image.convert("RGB")
    image.thumbnail(
        (max_side, max_side),
        Image.Resampling.BILINEAR
    )

    return np.asarray(image)


def analyze_image(
    file_path: str | Path,
    *,
    min_width: int = 64,
    min_height: int = 64,
    dark_threshold: float = 35.0,
    bright_threshold: float = 220.0,
    low_contrast_threshold: float = 18.0,
    blur_threshold: float = 20.0,
    blank_std_threshold: float = 1.0,
) -> dict[str, Any]:
    """Analyze one image using a memory-conscious thumbnail."""

    path = Path(file_path)

    result: dict[str, Any] = {
        "file_name": path.name,
        "path": str(path),
        "extension": path.suffix.lower(),
        "file_size_bytes": 0,
        "width": 0,
        "height": 0,
        "resolution": "",
        "aspect_ratio": None,
        "brightness": None,
        "contrast": None,
        "blur_score": None,
        "is_blurry": False,
        "is_grayscale": None,
        "is_blank": None,
        "is_corrupted": False,
        "issues": [],
        "status": "ok",
    }

    try:
        result["file_size_bytes"] = path.stat().st_size

        if result["file_size_bytes"] <= 0:
            raise ValueError("Zero-byte image file.")

        # Verify file integrity.
        with Image.open(path) as image:
            image.verify()

        # Reopen after verify; calculate metrics on a thumbnail.
        with Image.open(path) as image:
            width, height = image.size

            result["width"] = width
            result["height"] = height
            result["resolution"] = f"{width}x{height}"

            if width <= 0 or height <= 0:
                raise ValueError("Image has invalid dimensions.")

            result["aspect_ratio"] = round(width / height, 4)

            if width < min_width or height < min_height:
                result["issues"].append("low_resolution")

            small_rgb = _prepare_small_rgb(image)
            gray = cv2.cvtColor(
                small_rgb,
                cv2.COLOR_RGB2GRAY
            )

            brightness = float(np.mean(gray))
            contrast = float(np.std(gray))
            blur_score = float(
                cv2.Laplacian(gray, cv2.CV_64F).var()
            )

            result["brightness"] = round(brightness, 2)
            result["contrast"] = round(contrast, 2)
            result["blur_score"] = round(blur_score, 2)

            channel_spread = float(np.mean(
                np.abs(
                    small_rgb[:, :, 0].astype(np.int16)
                    - small_rgb[:, :, 1].astype(np.int16)
                )
                + np.abs(
                    small_rgb[:, :, 1].astype(np.int16)
                    - small_rgb[:, :, 2].astype(np.int16)
                )
            ))

            result["is_grayscale"] = channel_spread <= 1.0

            if result["is_grayscale"]:
                result["issues"].append("grayscale")

            if brightness < dark_threshold:
                result["issues"].append("very_dark")
            elif brightness > bright_threshold:
                result["issues"].append("very_bright")

            if contrast < low_contrast_threshold:
                result["issues"].append("low_contrast")

            # Conservative rule: avoid calling low-texture or low-contrast images blurry.
            # This is a screening heuristic, not a universal ground-truth blur classifier.
            is_blurry = (
                blur_score < blur_threshold
                and contrast >= 20.0
                and width >= 128
                and height >= 128
            )
            result["is_blurry"] = bool(is_blurry)
            if is_blurry:
                result["issues"].append("blurry")

            is_blank = contrast <= blank_std_threshold
            result["is_blank"] = bool(is_blank)

            if is_blank:
                result["issues"].append("blank_or_solid_color")

                if brightness <= dark_threshold:
                    result["issues"].append(
                        "completely_black_or_near_black"
                    )
                elif brightness >= bright_threshold:
                    result["issues"].append(
                        "completely_white_or_near_white"
                    )

    except (
        UnidentifiedImageError,
        OSError,
        ValueError,
        cv2.error,
        SyntaxError,
    ) as error:
        result["is_corrupted"] = True
        result["issues"].append("corrupted_or_unreadable")
        result["error"] = str(error)[:250]

    if result["issues"]:
        result["status"] = "flagged"

    return result


def inspect_dataset_quality(
    dataset_path: str | Path,
    dataset_format: str,
    *,
    min_width: int = 64,
    min_height: int = 64,
    dark_threshold: float = 35.0,
    bright_threshold: float = 220.0,
    low_contrast_threshold: float = 18.0,
    blur_threshold: float = 20.0,
    blank_std_threshold: float = 1.0,
    progress_callback: Callable[[str, float], None] | None = None,
) -> dict[str, Any]:
    """Inspect images sequentially and optionally report progress."""

    image_items = find_dataset_images(
        dataset_path,
        dataset_format
    )

    rows = []
    total = len(image_items)

    for index, item in enumerate(image_items, start=1):
        row = analyze_image(
            item["path"],
            min_width=min_width,
            min_height=min_height,
            dark_threshold=dark_threshold,
            bright_threshold=bright_threshold,
            low_contrast_threshold=low_contrast_threshold,
            blur_threshold=blur_threshold,
            blank_std_threshold=blank_std_threshold,
        )

        row.update({
            "relative_path": item["relative_path"],
            "split": item["split"],
            "class_name": item["class_name"],
        })

        rows.append(row)

        if progress_callback and (
            index == 1
            or index % 5 == 0
            or index == total
        ):
            percentage = index / total if total else 1.0
            progress_callback(
                f"Analyzing image {index} of {total}...",
                percentage
            )

    issue_counts: dict[str, int] = {}

    for row in rows:
        for issue in row["issues"]:
            issue_counts[issue] = issue_counts.get(issue, 0) + 1

    flagged = sum(
        row["status"] == "flagged"
        for row in rows
    )
    corrupted = sum(
        row["is_corrupted"]
        for row in rows
    )

    return {
        "dataset_format": str(dataset_format).lower(),
        "total_images": total,
        "flagged_images": flagged,
        "clean_images": total - flagged,
        "corrupted_images": corrupted,
        "issue_counts": dict(sorted(issue_counts.items())),
        "results": rows,
    }
