"""Shared dataset traversal helpers used by MLReady modules.

The helpers deliberately skip application/cache/output folders so generated
exports are not accidentally treated as source dataset images.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"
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

IGNORED_DIRS = {
    ".git", ".venv", "venv", "__pycache__", ".pytest_cache",
    ".mypy_cache", ".ruff_cache", ".ipynb_checkpoints",
    "outputs", "output", "runs", "cache", "caches",
    "node_modules", "datasets_cache",
}


def _walk_image_files(folder: Path) -> Iterator[Path]:
    """Yield image files recursively without descending into generated folders."""
    if not folder.is_dir():
        return
    for current, directories, filenames in os.walk(folder):
        directories[:] = sorted(
            name for name in directories
            if name.lower() not in IGNORED_DIRS
            and not name.startswith(".")
        )
        current_path = Path(current)
        for filename in sorted(filenames):
            candidate = current_path / filename
            if candidate.suffix.lower() in SUPPORTED_EXTENSIONS:
                yield candidate


def _has_images(folder: Path) -> bool:
    return next(_walk_image_files(folder), None) is not None


def get_dataset_image_records(
    dataset_path: str | Path,
    dataset_format: str,
) -> list[dict[str, str]]:
    """Return canonical image records for a supported dataset structure.

    Classification:
      * split layout: train/class/image, val/class/image, test/class/image
      * flat layout: class/image
    YOLO:
      * images/<split>/image and nested subfolders
    """
    root = Path(dataset_path).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"Dataset folder does not exist: {root}")

    dataset_format = str(dataset_format).strip().lower()
    records: list[dict[str, str]] = []

    if dataset_format == "yolo":
        search_root = root / "images"
        if not search_root.is_dir():
            raise ValueError("YOLO dataset must contain an 'images' folder.")
        for image_path in _walk_image_files(search_root):
            relative = image_path.relative_to(search_root)
            split = (
                SPLIT_ALIASES.get(relative.parts[0].lower(), "unspecified")
                if relative.parts else "unspecified"
            )
            records.append({
                "path": str(image_path),
                "relative_path": image_path.relative_to(root).as_posix(),
                "split": split,
                "class_name": "",
            })

    elif dataset_format == "classification":
        split_folders = [
            child for child in root.iterdir()
            if child.is_dir()
            and child.name.lower() in SPLIT_ALIASES
        ]

        if split_folders:
            for split_folder in sorted(split_folders, key=lambda p: p.name.lower()):
                split = SPLIT_ALIASES[split_folder.name.lower()]
                class_folders = [
                    child for child in split_folder.iterdir()
                    if child.is_dir()
                    and child.name.lower() not in IGNORED_DIRS
                    and child.name.lower() not in {"images", "labels"}
                    and not child.name.startswith(".")
                ]
                if class_folders:
                    for class_folder in sorted(class_folders, key=lambda p: p.name.lower()):
                        for image_path in _walk_image_files(class_folder):
                            records.append({
                                "path": str(image_path),
                                "relative_path": image_path.relative_to(root).as_posix(),
                                "split": split,
                                "class_name": class_folder.name,
                            })
                else:
                    # Some datasets store images directly inside each split.
                    for image_path in _walk_image_files(split_folder):
                        records.append({
                            "path": str(image_path),
                            "relative_path": image_path.relative_to(root).as_posix(),
                            "split": split,
                            "class_name": "",
                        })
        else:
            class_folders = [
                child for child in root.iterdir()
                if child.is_dir()
                and child.name.lower() not in IGNORED_DIRS
                and child.name.lower() not in {"images", "labels"}
                and not child.name.startswith(".")
                and _has_images(child)
            ]
            if class_folders:
                for class_folder in sorted(class_folders, key=lambda p: p.name.lower()):
                    for image_path in _walk_image_files(class_folder):
                        records.append({
                            "path": str(image_path),
                            "relative_path": image_path.relative_to(root).as_posix(),
                            "split": "all",
                            "class_name": class_folder.name,
                        })
            else:
                # Permit an explicitly selected classification folder containing
                # images directly; class distribution will be unavailable.
                for image_path in _walk_image_files(root):
                    if image_path.parent == root:
                        records.append({
                            "path": str(image_path),
                            "relative_path": image_path.relative_to(root).as_posix(),
                            "split": "all",
                            "class_name": "",
                        })

        # If class folders and a separate root/images directory coexist,
        # retain those images as unassigned instead of silently dropping them.
        extra_images_root = root / "images"
        if extra_images_root.is_dir():
            for image_path in _walk_image_files(extra_images_root):
                records.append({
                    "path": str(image_path),
                    "relative_path": image_path.relative_to(root).as_posix(),
                    "split": "unspecified",
                    "class_name": "",
                })
    else:
        raise ValueError("dataset_format must be 'classification' or 'yolo'.")

    records.sort(key=lambda item: item["relative_path"].casefold())
    return records


def get_dataset_image_paths(
    dataset_path: str | Path,
    dataset_format: str,
) -> list[Path]:
    """Return image paths using the shared dataset traversal rules."""
    return [
        Path(item["path"])
        for item in get_dataset_image_records(dataset_path, dataset_format)
    ]
