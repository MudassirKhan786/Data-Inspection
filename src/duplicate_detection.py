from __future__ import annotations

import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, ImageSequence, UnidentifiedImageError

SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".gif"
}


def find_dataset_images(dataset_path: str | Path, dataset_format: str) -> list[dict[str, str]]:
    """Find images in classification or YOLO datasets."""
    root = Path(dataset_path)
    if not root.is_dir():
        raise ValueError("Dataset path does not exist.")
    if dataset_format == "classification":
        search_root = root
    elif dataset_format == "yolo":
        search_root = root / "images"
        if not search_root.is_dir():
            raise ValueError("YOLO dataset must contain images folder.")
    else:
        raise ValueError("Format must be classification or yolo.")

    split_aliases = {
        "train": "train", "training": "train", "val": "validation",
        "valid": "validation", "validation": "validation", "test": "test", "testing": "test"
    }
    results = []
    for path in sorted(search_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        relative = path.relative_to(search_root)
        split, class_name = "unspecified", ""
        if dataset_format == "classification" and len(relative.parts) >= 2:
            split = split_aliases.get(relative.parts[0].lower(), "unspecified")
            if len(relative.parts) >= 3 or split == "unspecified":
                class_name = relative.parts[1]
        elif dataset_format == "yolo" and relative.parts:
            split = split_aliases.get(relative.parts[0].lower(), "unspecified")
        results.append({"path": str(path), "relative_path": relative.as_posix(), "split": split, "class_name": class_name})
    return results


def calculate_sha256(file_path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Hash original file bytes."""
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as file:
        for chunk in iter(lambda: file.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def calculate_pixel_sha256(file_path: str | Path) -> str:
    """Hash decoded, EXIF-oriented RGBA pixels so metadata/format differences do not hide identical images."""
    with Image.open(file_path) as image:
        digest = hashlib.sha256()
        frames = list(ImageSequence.Iterator(image))
        digest.update(f"FRAMES:{len(frames)}:RGBA:".encode("ascii"))
        for frame in frames:
            oriented = ImageOps.exif_transpose(frame.copy())
            oriented.load()
            rgba = oriented.convert("RGBA")
            digest.update(f"{rgba.width}x{rgba.height}:".encode("ascii"))
            digest.update(rgba.tobytes())
        return digest.hexdigest()


def find_exact_duplicates(image_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Find exact visual duplicates by comparing canonical decoded pixel data."""
    groups: dict[str, list[str]] = defaultdict(list)
    for item in image_items:
        try:
            groups[calculate_pixel_sha256(item["path"])].append(item.get("relative_path", item["path"]))
        except (OSError, ValueError, UnidentifiedImageError):
            continue
    return [
        {"pixel_sha256": digest, "count": len(paths), "files": paths}
        for digest, paths in groups.items() if len(paths) > 1
    ]


def inspect_dataset_duplicates(dataset_path: str | Path, dataset_format: str) -> dict[str, Any]:
    """Run exact duplicate detection only; near-duplicate detection is intentionally excluded."""
    image_items = find_dataset_images(dataset_path, dataset_format)
    exact_groups = find_exact_duplicates(image_items)
    return {
        "dataset_format": dataset_format,
        "total_images": len(image_items),
        "exact_duplicate_groups": exact_groups,
        "exact_duplicate_group_count": len(exact_groups),
        "exact_duplicate_extra_files": sum(group["count"] - 1 for group in exact_groups),
    }
