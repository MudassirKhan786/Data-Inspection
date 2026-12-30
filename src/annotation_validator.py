
from pathlib import Path
from collections import Counter
import math

import yaml


IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tif", ".tiff", ".webp", ".gif"
}


def load_class_names(dataset_path):
    """Load class names from YOLO data.yaml."""

    yaml_path = Path(dataset_path) / "data.yaml"

    if not yaml_path.exists():
        return None, "data.yaml not found. Class range cannot be fully checked."

    try:
        with yaml_path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file) or {}

        names = config.get("names")

        if isinstance(names, list):
            class_names = {
                index: str(name)
                for index, name in enumerate(names)
            }

        elif isinstance(names, dict):
            class_names = {
                int(index): str(name)
                for index, name in names.items()
            }

        else:
            class_names = None

        if class_names is not None:
            return class_names, None

        nc = config.get("nc")

        if isinstance(nc, int) and nc > 0:
            return {
                index: f"class_{index}"
                for index in range(nc)
            }, None

        return None, "No valid names or nc found in data.yaml."

    except (OSError, yaml.YAMLError, ValueError, TypeError) as error:
        return None, f"Could not read data.yaml: {error}"


def validate_yolo_line(line, line_number, class_names):
    """Validate one YOLO bounding-box annotation line."""

    errors = []
    parts = line.split()

    if len(parts) != 5:
        return {
            "valid": False,
            "errors": [
                f"Line {line_number}: Expected 5 values, got {len(parts)}."
            ],
            "class_id": None,
        }

    try:
        class_value = float(parts[0])
        x_center, y_center, width, height = map(
            float,
            parts[1:]
        )

    except ValueError:
        return {
            "valid": False,
            "errors": [
                f"Line {line_number}: Non-numeric annotation value."
            ],
            "class_id": None,
        }

    values = [
        class_value,
        x_center,
        y_center,
        width,
        height
    ]

    if not all(math.isfinite(value) for value in values):
        return {
            "valid": False,
            "errors": [
                f"Line {line_number}: NaN or infinite value found."
            ],
            "class_id": None,
        }

    if not class_value.is_integer():
        errors.append(
            f"Line {line_number}: Class ID must be an integer."
        )
        class_id = None
    else:
        class_id = int(class_value)

        if class_id < 0:
            errors.append(
                f"Line {line_number}: Class ID cannot be negative."
            )

        if (
            class_names is not None
            and class_id not in class_names
        ):
            errors.append(
                f"Line {line_number}: Unknown class ID {class_id}."
            )

    if not 0 <= x_center <= 1:
        errors.append(
            f"Line {line_number}: x_center must be between 0 and 1."
        )

    if not 0 <= y_center <= 1:
        errors.append(
            f"Line {line_number}: y_center must be between 0 and 1."
        )

    if not 0 < width <= 1:
        errors.append(
            f"Line {line_number}: Width must be greater than 0 and at most 1."
        )

    if not 0 < height <= 1:
        errors.append(
            f"Line {line_number}: Height must be greater than 0 and at most 1."
        )

    if width > 0 and height > 0:
        x_min = x_center - width / 2
        x_max = x_center + width / 2
        y_min = y_center - height / 2
        y_max = y_center + height / 2

        if (
            x_min < 0 or x_max > 1
            or y_min < 0 or y_max > 1
        ):
            errors.append(
                f"Line {line_number}: Bounding box extends outside image boundaries."
            )

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "class_id": class_id,
    }


def validate_label_file(label_path, class_names):
    """Validate every annotation inside one YOLO label file."""

    label_path = Path(label_path)

    result = {
        "valid_objects": 0,
        "invalid_objects": 0,
        "total_objects": 0,
        "class_counts": Counter(),
        "errors": [],
        "is_empty": False,
    }

    try:
        content = label_path.read_text(
            encoding="utf-8"
        )

    except (OSError, UnicodeError) as error:
        result["errors"].append(
            f"Could not read label file: {error}"
        )
        return result

    lines = [
        line.strip()
        for line in content.splitlines()
        if line.strip()
    ]

    if not lines:
        result["is_empty"] = True
        return result

    for line_number, line in enumerate(lines, start=1):

        validation = validate_yolo_line(
            line,
            line_number,
            class_names
        )

        result["total_objects"] += 1

        if validation["valid"]:
            result["valid_objects"] += 1

            class_id = validation["class_id"]
            result["class_counts"][class_id] += 1

        else:
            result["invalid_objects"] += 1
            result["errors"].extend(
                validation["errors"]
            )

    return result


def inspect_yolo_annotations(dataset_path):
    """Audit all YOLO images and annotation files."""

    root = Path(dataset_path)

    images_root = root / "images"
    labels_root = root / "labels"

    if not root.is_dir():
        raise ValueError("Dataset folder does not exist.")

    if not images_root.is_dir():
        raise ValueError("YOLO dataset must contain an images folder.")

    if not labels_root.is_dir():
        raise ValueError("YOLO dataset must contain a labels folder.")

    class_names, config_warning = load_class_names(root)

    image_paths = sorted(
        path for path in images_root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    label_paths = sorted(
        path for path in labels_root.rglob("*.txt")
        if path.is_file()
    )

    image_map = {
        path.relative_to(images_root).with_suffix(".txt"): path
        for path in image_paths
    }

    label_map = {
        path.relative_to(labels_root): path
        for path in label_paths
    }

    image_results = []
    all_errors = []
    class_counts = Counter()

    summary = {
        "total_images": len(image_paths),
        "total_label_files": len(label_paths),
        "missing_labels": 0,
        "empty_labels": 0,
        "orphan_labels": 0,
        "invalid_label_files": 0,
        "valid_label_files": 0,
        "total_objects": 0,
        "valid_objects": 0,
        "invalid_objects": 0,
    }

    for relative_path, image_path in image_map.items():

        label_path = label_map.get(relative_path)

        record = {
            "image": str(image_path),
            "label": str(label_path) if label_path else "",
            "status": "valid",
            "total_objects": 0,
            "valid_objects": 0,
            "invalid_objects": 0,
            "errors": [],
        }

        if label_path is None:

            summary["missing_labels"] += 1
            record["status"] = "missing_label"
            record["errors"].append("Missing annotation file.")

        else:

            validation = validate_label_file(
                label_path,
                class_names
            )

            record["total_objects"] = validation["total_objects"]
            record["valid_objects"] = validation["valid_objects"]
            record["invalid_objects"] = validation["invalid_objects"]
            record["errors"].extend(validation["errors"])

            if validation["is_empty"]:

                summary["empty_labels"] += 1
                record["status"] = "empty_label"
                record["errors"].append("Annotation file is empty.")

            elif validation["invalid_objects"] > 0:

                summary["invalid_label_files"] += 1
                record["status"] = "invalid"

            else:

                summary["valid_label_files"] += 1

            class_counts.update(validation["class_counts"])

            summary["total_objects"] += validation["total_objects"]
            summary["valid_objects"] += validation["valid_objects"]
            summary["invalid_objects"] += validation["invalid_objects"]

        all_errors.extend(
            {
                "image": str(image_path),
                "error": error
            }
            for error in record["errors"]
        )

        image_results.append(record)

    orphan_paths = [
        path for relative, path in label_map.items()
        if relative not in image_map
    ]

    summary["orphan_labels"] = len(orphan_paths)

    orphan_results = [
        {
            "label": str(path),
            "error": "Label file has no matching image."
        }
        for path in orphan_paths
    ]

    all_errors.extend(orphan_results)

    return {
        "summary": summary,
        "image_results": image_results,
        "orphan_labels": orphan_results,
        "errors": all_errors,
        "class_counts": dict(class_counts),
        "class_names": class_names,
        "config_warning": config_warning,
    }
