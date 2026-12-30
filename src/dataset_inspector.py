
from pathlib import Path
from collections import Counter

from PIL import Image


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


def get_image_files(folder_path):
    """Find supported image files recursively."""
    folder = Path(folder_path)

    if not folder.exists() or not folder.is_dir():
        return []

    return sorted(
        file_path
        for file_path in folder.rglob("*")
        if file_path.is_file()
        and file_path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def inspect_image_collection(files):
    """Calculate image, storage, dimension and extension statistics."""
    total_size_bytes = 0
    valid_images = 0
    invalid_images = 0

    widths = []
    heights = []
    resolutions = Counter()
    extensions = Counter()

    for file_path in files:
        try:
            total_size_bytes += file_path.stat().st_size
        except OSError:
            pass

        extensions[file_path.suffix.lower()] += 1

        try:
            with Image.open(file_path) as image:
                width, height = image.size

                if width <= 0 or height <= 0:
                    invalid_images += 1
                    continue

                widths.append(width)
                heights.append(height)
                resolutions[f"{width}x{height}"] += 1
                valid_images += 1

        except Exception:
            invalid_images += 1

    total_images = len(files)

    return {
        "total_images": total_images,
        "valid_images": valid_images,
        "invalid_images": invalid_images,
        "total_size_bytes": total_size_bytes,
        "total_size_mb": round(
            total_size_bytes / (1024 * 1024), 2
        ),
        "dimensions": {
            "min_width": min(widths) if widths else 0,
            "max_width": max(widths) if widths else 0,
            "average_width": round(sum(widths) / len(widths), 2)
            if widths else 0,
            "min_height": min(heights) if heights else 0,
            "max_height": max(heights) if heights else 0,
            "average_height": round(sum(heights) / len(heights), 2)
            if heights else 0,
        },
        "resolution_distribution": dict(resolutions.most_common(10)),
        "extension_distribution": dict(extensions),
    }


def _has_direct_class_folders(root):
    """Check whether root contains class folders with images."""
    for folder in root.iterdir():
        if folder.is_dir() and get_image_files(folder):
            return True

    return False


def _resolve_classification_root(dataset_path):
    """
    Find the actual classification dataset root.

    Supports a dataset wrapped inside one or more parent folders.
    """
    root = Path(dataset_path).expanduser().resolve()

    if not root.exists() or not root.is_dir():
        raise ValueError("Dataset path does not exist or is not a folder.")

    candidates = [(root, 0)]

    try:
        for child in root.iterdir():
            if child.is_dir():
                candidates.append((child, 1))

                for grandchild in child.iterdir():
                    if grandchild.is_dir():
                        candidates.append((grandchild, 2))
    except OSError:
        pass

    for candidate, depth in candidates:
        try:
            # Split-based structure: train/class, val/class, test/class
            split_folders = [
                folder for folder in candidate.iterdir()
                if folder.is_dir()
                and folder.name.lower() in SPLIT_ALIASES
            ]

            if any(get_image_files(folder) for folder in split_folders):
                return candidate

            # Class-folder structure: class_name/image.jpg
            if _has_direct_class_folders(candidate):
                return candidate

        except OSError:
            continue

    return root


def inspect_classification_dataset(dataset_path):
    """Inspect split-based and class-folder-based datasets."""
    root = _resolve_classification_root(dataset_path)

    split_counts = {}
    class_counts = {}
    all_images = []

    split_folders = [
        folder for folder in root.iterdir()
        if folder.is_dir()
        and folder.name.lower() in SPLIT_ALIASES
    ]

    if split_folders:
        # Structure: train/class_name, val/class_name, test/class_name
        for split_folder in sorted(split_folders):
            split_name = SPLIT_ALIASES[split_folder.name.lower()]

            split_images = get_image_files(split_folder)
            split_counts[split_name] = len(split_images)
            all_images.extend(split_images)

            class_counts[split_name] = {}

            for class_folder in sorted(split_folder.iterdir()):
                if not class_folder.is_dir():
                    continue

                class_images = get_image_files(class_folder)
                class_counts[split_name][class_folder.name] = len(
                    class_images
                )

    else:
        # Structure: class_name/image.jpg
        class_counts["all"] = {}

        for class_folder in sorted(root.iterdir()):
            if not class_folder.is_dir():
                continue

            class_images = get_image_files(class_folder)

            if not class_images:
                continue

            class_counts["all"][class_folder.name] = len(class_images)
            all_images.extend(class_images)

        split_counts["all"] = len(all_images)

    image_statistics = inspect_image_collection(all_images)

    return {
        "dataset_format": "classification",
        "dataset_root": str(root),
        "split_counts": split_counts,
        "class_counts": class_counts,
        **image_statistics,
    }


def inspect_yolo_dataset(dataset_path):
    """Inspect images in a YOLO dataset."""
    root = Path(dataset_path).expanduser().resolve()
    images_root = root / "images"

    if not images_root.exists() or not images_root.is_dir():
        raise ValueError(
            "YOLO images folder was not found inside the dataset."
        )

    split_counts = {}
    all_images = []

    for split_folder in sorted(images_root.iterdir()):
        if not split_folder.is_dir():
            continue

        split_name = SPLIT_ALIASES.get(split_folder.name.lower())

        if split_name is None:
            continue

        split_images = get_image_files(split_folder)
        split_counts[split_name] = len(split_images)
        all_images.extend(split_images)

    image_statistics = inspect_image_collection(all_images)

    return {
        "dataset_format": "yolo",
        "dataset_root": str(root),
        "split_counts": split_counts,
        "class_counts": {},
        **image_statistics,
    }


def inspect_dataset(dataset_path, dataset_format):
    """Inspect a Classification or YOLO dataset."""
    root = Path(dataset_path).expanduser().resolve()

    if not root.exists() or not root.is_dir():
        raise ValueError(
            "Dataset path does not exist or is not a folder."
        )

    dataset_format = str(dataset_format).lower().strip()

    if dataset_format == "classification":
        return inspect_classification_dataset(root)

    if dataset_format == "yolo":
        return inspect_yolo_dataset(root)

    raise ValueError(
        "dataset_format must be 'classification' or 'yolo'."
    )
