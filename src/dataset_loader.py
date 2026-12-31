
from pathlib import Path

import yaml
from PIL import Image


SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".webp", ".tif", ".tiff", ".gif"
}

SPLIT_ALIASES = {
    "train": "train",
    "val": "validation",
    "valid": "validation",
    "validation": "validation",
    "test": "test",
}

IGNORED_CLASS_FOLDERS = {
    "images", "labels", "__pycache__", ".git",
    ".venv", "venv", "outputs", "output",
    "runs", "cache", ".ipynb_checkpoints"
}

MAX_SEARCH_DEPTH = 5


def validate_dataset_path(dataset_path: str):
    """Check whether the provided path exists and is a directory."""
    if not isinstance(dataset_path, str) or not dataset_path.strip():
        return False, "Please enter a dataset folder path."

    path = Path(dataset_path).expanduser()

    if not path.exists():
        return False, "The provided path does not exist."

    if not path.is_dir():
        return False, "The provided path is not a folder."

    return True, "Dataset folder path is valid!"


def _has_supported_images(folder: Path):
    """Check for supported images directly inside a folder."""
    if not folder.is_dir():
        return False

    try:
        return any(
            item.is_file()
            and item.suffix.lower() in SUPPORTED_EXTENSIONS
            for item in folder.iterdir()
        )
    except OSError:
        return False


def _count_supported_images(folder: Path):
    """Count supported images directly inside a folder."""
    if not folder.is_dir():
        return 0

    try:
        return sum(
            1 for item in folder.iterdir()
            if item.is_file()
            and item.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    except OSError:
        return 0


def _get_flat_class_folders(dataset_path: str):
    """Find class folders that directly contain supported images."""
    path = Path(dataset_path)
    classes = []

    try:
        for folder in path.iterdir():
            if not folder.is_dir():
                continue

            if folder.name.lower() in IGNORED_CLASS_FOLDERS:
                continue

            if _has_supported_images(folder):
                classes.append(folder.name)

    except OSError:
        return []

    return sorted(classes)


def _get_classification_splits(dataset_path: str):
    """Read train, validation and test class folders."""
    path = Path(dataset_path)
    structure = {}

    try:
        for folder in path.iterdir():
            if not folder.is_dir():
                continue

            split_name = SPLIT_ALIASES.get(folder.name.lower())

            if not split_name:
                continue

            classes = [
                item.name
                for item in folder.iterdir()
                if item.is_dir()
                and item.name.lower() not in IGNORED_CLASS_FOLDERS
                and _has_supported_images(item)
            ]

            structure[split_name] = sorted(classes)

    except OSError:
        return {}

    return structure


def _is_flat_classification(dataset_path: str):
    """Check for class folders without train/val/test splits."""
    path = Path(dataset_path)

    try:
        has_split_folders = any(
            folder.is_dir()
            and folder.name.lower() in SPLIT_ALIASES
            for folder in path.iterdir()
        )
    except OSError:
        return False

    if has_split_folders:
        return False

    return len(_get_flat_class_folders(dataset_path)) > 0


def _has_unlabeled_images(dataset_path: str):
    """
    Detect unlabeled images.

    Supported:
        dataset/image1.jpg
        dataset/images/image1.jpg
    """
    path = Path(dataset_path)

    if _has_supported_images(path):
        return True

    if _has_supported_images(path / "images"):
        return True

    return False


def _is_yolo_root(dataset_path: str):
    """
    Detect a standard YOLO dataset.

    Expected:
        dataset/
            images/train/
            labels/train/
    """
    path = Path(dataset_path)

    image_train = path / "images" / "train"
    label_train = path / "labels" / "train"

    return (
        image_train.is_dir()
        and label_train.is_dir()
        and (
            _has_supported_images(image_train)
            or any(label_train.glob("*.txt"))
        )
    )


def _classify_root(dataset_path: str):
    """
    Identify the dataset format at one specific folder.

    Returns:
        YOLO, Classification, Unlabeled or unknown
    """
    path = Path(dataset_path)

    if not path.is_dir():
        return "unknown"

    if _is_yolo_root(path):
        return "YOLO"

    split_structure = _get_classification_splits(str(path))

    if (
        "train" in split_structure
        and len(split_structure["train"]) > 0
    ):
        return "Classification"

    if _is_flat_classification(str(path)):
        return "Classification"

    if _has_unlabeled_images(str(path)):
        return "Unlabeled"

    return "unknown"


def find_dataset_root(dataset_path: str):
    """
    Find the actual dataset root.

    Searches inside nested wrapper folders so that structures like:

        downloaded_dataset/
            README.txt
            actual_dataset/
                car/
                bikes/
                trucks/

    are recognized correctly.

    Returns the detected dataset root as a string.
    """
    is_valid, message = validate_dataset_path(dataset_path)

    if not is_valid:
        raise ValueError(message)

    root = Path(dataset_path).expanduser().resolve()

    # First check the folder selected by the user.
    if _classify_root(str(root)) != "unknown":
        return str(root)

    candidates = []

    ignored = IGNORED_CLASS_FOLDERS | {
        "node_modules", "datasets_cache"
    }

    # Search nested folders, but do not scan the entire disk.
    for current_path in root.rglob("*"):
        if not current_path.is_dir():
            continue

        try:
            relative = current_path.relative_to(root)
        except ValueError:
            continue

        depth = len(relative.parts)

        if depth > MAX_SEARCH_DEPTH:
            continue

        if any(
            part.lower() in ignored
            for part in relative.parts
        ):
            continue

        detected_format = _classify_root(str(current_path))

        if detected_format == "unknown":
            continue

        candidates.append(
            (depth, detected_format, current_path)
        )

    if not candidates:
        return str(root)

    # Prefer the shallowest valid dataset folder.
    # At equal depth, YOLO and Classification take priority.
    priority = {
        "YOLO": 0,
        "Classification": 1,
        "Unlabeled": 2
    }

    candidates.sort(
        key=lambda item: (
            item[0],
            priority.get(item[1], 99)
        )
    )

    return str(candidates[0][2])


def read_classification_structure(dataset_path: str):
    """Read split-based or single-folder classification structure."""
    structure = _get_classification_splits(dataset_path)

    if structure:
        return structure

    flat_classes = _get_flat_class_folders(dataset_path)

    if flat_classes:
        return {"all": flat_classes}

    return {}


def validate_classification_structure(dataset_structure):
    """Validate classification folders. Validation and test are optional."""
    issues = []

    if not dataset_structure:
        return ["No classification folders containing images were found."]

    if "all" in dataset_structure:
        if not dataset_structure["all"]:
            issues.append("No class folders containing images were found.")
        return issues

    if "train" not in dataset_structure:
        issues.append("Missing split folder: train")
    elif not dataset_structure["train"]:
        issues.append("Empty split folder: train")

    for split in ["validation", "test"]:
        if split in dataset_structure and not dataset_structure[split]:
            issues.append(f"Empty split folder: {split}")

    return issues


def find_empty_class_folders(dataset_path: str):
    """Find class folders that contain no supported image files."""
    path = Path(dataset_path)
    empty_folders = []

    try:
        split_folders = [
            folder for folder in path.iterdir()
            if folder.is_dir()
            and folder.name.lower() in SPLIT_ALIASES
        ]

        if split_folders:
            for split_folder in split_folders:
                for class_folder in split_folder.iterdir():
                    if not class_folder.is_dir():
                        continue

                    if class_folder.name.lower() in IGNORED_CLASS_FOLDERS:
                        continue

                    if not _has_supported_images(class_folder):
                        empty_folders.append(
                            f"{split_folder.name}/{class_folder.name}"
                        )
        else:
            for class_folder in path.iterdir():
                if not class_folder.is_dir():
                    continue

                if class_folder.name.lower() in IGNORED_CLASS_FOLDERS:
                    continue

                if not _has_supported_images(class_folder):
                    empty_folders.append(class_folder.name)

    except OSError:
        return empty_folders

    return empty_folders


def count_class_images(dataset_path: str):
    """Count supported images and unsupported files per class."""
    path = Path(dataset_path)
    results = {}

    try:
        split_folders = [
            folder for folder in path.iterdir()
            if folder.is_dir()
            and folder.name.lower() in SPLIT_ALIASES
        ]

        if split_folders:
            folders_to_scan = [
                (
                    class_folder,
                    f"{split_folder.name}/{class_folder.name}"
                )
                for split_folder in split_folders
                for class_folder in split_folder.iterdir()
                if class_folder.is_dir()
                and class_folder.name.lower() not in IGNORED_CLASS_FOLDERS
            ]
        else:
            folders_to_scan = [
                (class_folder, class_folder.name)
                for class_folder in path.iterdir()
                if class_folder.is_dir()
                and class_folder.name.lower() not in IGNORED_CLASS_FOLDERS
            ]

        for class_folder, folder_key in folders_to_scan:
            image_count = 0
            unsupported_files = []

            for file_path in class_folder.iterdir():
                if not file_path.is_file():
                    continue

                if file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                    image_count += 1
                else:
                    unsupported_files.append(file_path.name)

            results[folder_key] = {
                "image_count": image_count,
                "unsupported_files": unsupported_files
            }

    except OSError:
        return results

    return results


def read_yolo_data_yaml(dataset_path: str):
    """Read and validate basic YOLO data.yaml information."""
    path = Path(dataset_path)
    yaml_path = path / "data.yaml"

    result = {
        "valid": False,
        "message": "",
        "yaml_path": str(yaml_path),
        "dataset_root": str(path),
        "nc": None,
        "names": {},
        "splits": {},
        "issues": []
    }

    if not yaml_path.is_file():
        result["message"] = "data.yaml file is missing."
        result["issues"].append("Missing data.yaml")
        return result

    try:
        with yaml_path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

    except yaml.YAMLError as error:
        result["message"] = f"Invalid YAML syntax: {error}"
        result["issues"].append("Could not parse data.yaml")
        return result

    except OSError as error:
        result["message"] = f"Could not read data.yaml: {error}"
        result["issues"].append("Could not read data.yaml")
        return result

    if not isinstance(config, dict):
        result["message"] = "data.yaml must contain a YAML dictionary."
        result["issues"].append("Invalid YAML structure")
        return result

    configured_root = config.get("path", ".")

    if not isinstance(configured_root, str):
        configured_root = "."

    configured_root = Path(configured_root)

    if not configured_root.is_absolute():
        configured_root = path / configured_root

    result["dataset_root"] = str(configured_root.resolve())

    names = config.get("names", {})

    if isinstance(names, list):
        names = {
            index: name
            for index, name in enumerate(names)
        }

    if isinstance(names, dict):
        try:
            result["names"] = {
                int(class_id): str(class_name)
                for class_id, class_name in names.items()
            }
        except (TypeError, ValueError):
            result["issues"].append(
                "Class IDs in names must be integers."
            )
    else:
        result["issues"].append(
            "names must be a list or dictionary."
        )

    nc = config.get("nc")

    if nc is not None:
        try:
            result["nc"] = int(nc)
        except (TypeError, ValueError):
            result["issues"].append("nc must be an integer.")

    if result["nc"] is None:
        result["nc"] = len(result["names"])

    if result["nc"] < 0:
        result["issues"].append("nc cannot be negative.")

    if result["names"] and result["nc"] != len(result["names"]):
        result["issues"].append(
            "nc does not match the number of class names."
        )

    split_keys = {
        "train": ["train"],
        "validation": ["val", "valid", "validation"],
        "test": ["test"]
    }

    for split_name, possible_keys in split_keys.items():
        configured_split = None

        for key in possible_keys:
            if config.get(key) is not None:
                configured_split = config[key]
                break

        if configured_split is None:
            result["splits"][split_name] = None
            result["issues"].append(
                f"Missing {split_name} path in data.yaml."
            )
            continue

        if not isinstance(configured_split, str):
            result["splits"][split_name] = None
            result["issues"].append(
                f"{split_name} path must be a string."
            )
            continue

        split_path = Path(configured_split)

        if not split_path.is_absolute():
            split_path = configured_root / split_path

        result["splits"][split_name] = str(split_path.resolve())

    result["valid"] = len(result["issues"]) == 0

    if result["valid"]:
        result["message"] = "data.yaml was read successfully."
    else:
        result["message"] = (
            "data.yaml was read with validation warnings."
        )

    return result


def read_yolo_structure(dataset_path: str):
    """Read the standard YOLO images/labels folder structure."""
    path = Path(dataset_path)

    structure = {
        "images": {},
        "labels": {},
        "data_yaml": (path / "data.yaml").is_file(),
        "missing_folders": []
    }

    for folder_name in ["images", "labels"]:
        folder_path = path / folder_name

        if not folder_path.is_dir():
            structure["missing_folders"].append(folder_name)
            continue

        for split in ["train", "val", "test"]:
            split_path = folder_path / split
            structure[folder_name][split] = split_path.is_dir()

    return structure


def audit_yolo_image_label_pairs(dataset_path: str):
    """
    Compare images and .txt labels in standard YOLO split folders.

    Reports missing labels, orphan labels and empty label files.
    """
    path = Path(dataset_path)
    results = {}

    for split in ["train", "val", "test"]:
        image_dir = path / "images" / split
        label_dir = path / "labels" / split

        if not image_dir.is_dir() or not label_dir.is_dir():
            results[split] = {
                "image_count": 0,
                "label_count": 0,
                "missing_labels": [],
                "orphan_labels": [],
                "empty_labels": [],
                "issues": [
                    "Image or label split folder is missing."
                ]
            }
            continue

        image_files = [
            item for item in image_dir.iterdir()
            if item.is_file()
            and item.suffix.lower() in SUPPORTED_EXTENSIONS
        ]

        label_files = [
            item for item in label_dir.iterdir()
            if item.is_file()
            and item.suffix.lower() == ".txt"
        ]

        image_stems = {
            item.stem.casefold()
            for item in image_files
        }

        label_stems = {
            item.stem.casefold()
            for item in label_files
        }

        empty_labels = []

        for label_file in label_files:
            try:
                if not label_file.read_text(
                    encoding="utf-8"
                ).strip():
                    empty_labels.append(label_file.name)
            except (OSError, UnicodeError):
                empty_labels.append(
                    f"{label_file.name} (unreadable)"
                )

        results[split] = {
            "image_count": len(image_files),
            "label_count": len(label_files),
            "missing_labels": sorted(image_stems - label_stems),
            "orphan_labels": sorted(label_stems - image_stems),
            "empty_labels": sorted(empty_labels),
            "issues": []
        }

    return results


def validate_image_files(dataset_path: str):
    """
    Verify supported image files using Pillow.
    Processes one image at a time to limit memory usage.
    """
    path = Path(dataset_path)

    result = {
        "total_files": 0,
        "valid_images": 0,
        "invalid_images": 0,
        "invalid_files": []
    }

    for file_path in path.rglob("*"):
        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        result["total_files"] += 1

        try:
            if file_path.stat().st_size == 0:
                raise ValueError("Zero-byte file")

            with Image.open(file_path) as image:
                image.verify()

            result["valid_images"] += 1

        except Exception as error:
            try:
                relative_path = str(file_path.relative_to(path))
            except ValueError:
                relative_path = str(file_path)

            result["invalid_images"] += 1
            result["invalid_files"].append({
                "file": relative_path,
                "reason": str(error)
            })

    return result


def collect_dataset_metadata(dataset_path: str):
    """Collect total image count, file size and extension counts."""
    path = Path(dataset_path)

    total_images = 0
    total_size = 0
    extension_counts = {}

    for file_path in path.rglob("*"):
        if not file_path.is_file():
            continue

        extension = file_path.suffix.lower()

        if extension not in SUPPORTED_EXTENSIONS:
            continue

        try:
            file_size = file_path.stat().st_size
        except OSError:
            continue

        total_images += 1
        total_size += file_size

        extension_counts[extension] = (
            extension_counts.get(extension, 0) + 1
        )

    return {
        "total_images": total_images,
        "total_size_bytes": total_size,
        "total_size_mb": round(
            total_size / (1024 * 1024), 2
        ),
        "extension_counts": extension_counts
    }


def detect_dataset_format(dataset_path: str):
    """
    Detect YOLO, Classification or Unlabeled datasets.

    Also searches nested folders and returns the actual dataset root.
    """
    is_valid, message = validate_dataset_path(dataset_path)

    if not is_valid:
        return {
            "format": "invalid",
            "message": message,
            "dataset_root": None
        }

    try:
        actual_root = find_dataset_root(dataset_path)
    except (ValueError, OSError) as error:
        return {
            "format": "unknown",
            "message": str(error),
            "dataset_root": None
        }

    detected_format = _classify_root(actual_root)

    messages = {
        "YOLO": "YOLO object detection dataset detected.",
        "Classification": "Image classification dataset detected.",
        "Unlabeled": "Unlabeled image dataset detected."
    }

    if detected_format == "unknown":
        return {
            "format": "unknown",
            "message": (
                "No supported dataset structure was found. "
                "Select a folder containing class folders, "
                "YOLO images/labels folders, or image files."
            ),
            "dataset_root": actual_root
        }

    return {
        "format": detected_format,
        "message": messages[detected_format],
        "dataset_root": actual_root
    }


def get_classification_split_counts(dataset_path: str):
    """Get supported image counts for each class and split."""
    path = Path(dataset_path)
    results = {}

    try:
        split_folders = [
            folder for folder in path.iterdir()
            if folder.is_dir()
            and folder.name.lower() in SPLIT_ALIASES
        ]

        if split_folders:
            for split_folder in split_folders:
                split_name = SPLIT_ALIASES[split_folder.name.lower()]
                results.setdefault(split_name, {})

                for class_folder in split_folder.iterdir():
                    if not class_folder.is_dir():
                        continue

                    if class_folder.name.lower() in IGNORED_CLASS_FOLDERS:
                        continue

                    results[split_name][class_folder.name] = (
                        _count_supported_images(class_folder)
                    )

        else:
            flat_classes = _get_flat_class_folders(dataset_path)

            if flat_classes:
                results["all"] = {}

                for class_name in flat_classes:
                    class_folder = path / class_name
                    results["all"][class_name] = (
                        _count_supported_images(class_folder)
                    )

    except OSError:
        return results

    return results
