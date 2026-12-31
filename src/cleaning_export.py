from __future__ import annotations

import csv
import json
import shutil
from datetime import datetime
from pathlib import Path


SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".webp", ".tif", ".tiff"
}


def get_dataset_images(
    dataset_path: str | Path,
    dataset_format: str
) -> list[Path]:
    """Return supported images from a Classification or YOLO dataset."""

    root = Path(dataset_path).expanduser().resolve()

    if not root.is_dir():
        raise ValueError("Dataset path does not exist or is not a folder.")

    dataset_format = dataset_format.lower()

    if dataset_format == "classification":
        search_root = root
    elif dataset_format == "yolo":
        search_root = root / "images"

        if not search_root.is_dir():
            raise ValueError("YOLO dataset must contain an images folder.")
    elif dataset_format == "unstructured":
        search_root = root
    else:
        raise ValueError("Format must be classification, yolo or unstructured.")

    return sorted(
        file_path
        for file_path in search_root.rglob("*")
        if file_path.is_file()
        and file_path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def get_relative_image_path(
    image_path: str | Path,
    dataset_path: str | Path
) -> str:
    """Return an image path relative to the dataset root."""

    return Path(image_path).resolve().relative_to(
        Path(dataset_path).resolve()
    ).as_posix()


def _get_yolo_label_path(
    image_relative_path: str,
    output_root: Path
) -> Path:
    """
    Convert:
        images/train/cat.jpg
    into:
        labels/train/cat.txt

    Nested folders are preserved.
    """

    image_relative = Path(image_relative_path)
    parts = image_relative.parts

    if len(parts) < 3 or parts[0].lower() != "images":
        raise ValueError(
            "YOLO image path must follow images/<split>/<filename>."
        )

    label_relative = (
        Path("labels")
        / Path(*parts[1:])
    ).with_suffix(".txt")

    return output_root / label_relative


def _validate_exclusions(
    excluded_paths: list[str],
    available_paths: set[str]
) -> set[str]:
    """Validate user-selected relative paths."""

    normalized = set()

    for item in excluded_paths:
        relative = Path(item)

        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Invalid exclusion path.")

        clean_path = relative.as_posix()

        if clean_path not in available_paths:
            raise ValueError(
                f"Selected image does not belong to this dataset: {clean_path}"
            )

        normalized.add(clean_path)

    return normalized


def export_cleaned_dataset(
    dataset_path: str | Path,
    output_path: str | Path,
    dataset_format: str,
    excluded_paths: list[str] | None = None
) -> dict:
    """
    Export a cleaned dataset into a separate directory.

    Original files are never deleted or modified.
    YOLO images are exported with their corresponding labels.
    """

    source_root = Path(dataset_path).expanduser().resolve()
    destination = Path(output_path).expanduser().resolve()

    dataset_format = dataset_format.lower()
    excluded_paths = excluded_paths or []

    if not source_root.is_dir():
        raise ValueError("Source dataset folder does not exist.")

    if dataset_format not in {"classification", "yolo", "unstructured"}:
        raise ValueError("Unsupported dataset format.")

    if destination == source_root or source_root in destination.parents:
        raise ValueError(
            "Output folder must be outside the original dataset folder."
        )

    if destination.exists():
        raise FileExistsError(
            "Output folder already exists. Choose a new folder."
        )

    images = get_dataset_images(source_root, dataset_format)

    available_paths = {
        get_relative_image_path(image, source_root)
        for image in images
    }

    excluded = _validate_exclusions(
        excluded_paths,
        available_paths
    )

    destination.mkdir(parents=True, exist_ok=False)

    copied_images = []
    excluded_images = []
    copied_labels = []
    missing_labels = []
    failed_files = []

    for image in images:
        relative_path = get_relative_image_path(
            image,
            source_root
        )

        if relative_path in excluded:
            excluded_images.append(relative_path)
            continue

        target_image = destination / Path(relative_path)

        try:
            target_image.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            shutil.copy2(image, target_image)
            copied_images.append(relative_path)

        except OSError as error:
            failed_files.append({
                "file": relative_path,
                "reason": str(error)
            })
            continue

        # Classification datasets do not use paired YOLO labels.
        if dataset_format == "yolo":
            label_path = _get_yolo_label_path(
                relative_path,
                source_root
            )

            if label_path.is_file():
                target_label = _get_yolo_label_path(
                    relative_path,
                    destination
                )

                try:
                    target_label.parent.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    shutil.copy2(label_path, target_label)

                    copied_labels.append(
                        target_label.relative_to(destination).as_posix()
                    )

                except OSError as error:
                    failed_files.append({
                        "file": label_path.relative_to(
                            source_root
                        ).as_posix(),
                        "reason": str(error)
                    })

            else:
                missing_labels.append(
                    label_path.relative_to(source_root).as_posix()
                )

    # Copy YOLO configuration if it exists.
    copied_config = False

    if dataset_format == "yolo":
        yaml_source = source_root / "data.yaml"

        if yaml_source.is_file():
            try:
                shutil.copy2(
                    yaml_source,
                    destination / "data.yaml"
                )
                copied_config = True
            except OSError as error:
                failed_files.append({
                    "file": "data.yaml",
                    "reason": str(error)
                })

    audit = {
        "project": "MLReady",
        "operation": "cleaned_dataset_export",
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_format": dataset_format,
        "source_dataset": str(source_root),
        "output_dataset": str(destination),
        "total_images_found": len(images),
        "copied_images": copied_images,
        "excluded_images": excluded_images,
        "copied_labels": copied_labels,
        "missing_labels": missing_labels,
        "copied_data_yaml": copied_config,
        "failed_files": failed_files,
        "original_dataset_modified": False
    }

    # Save machine-readable audit log.
    json_path = destination / "audit_log.json"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(audit, file, indent=4, ensure_ascii=False)

    # Save a simple CSV action log.
    csv_path = destination / "audit_log.csv"

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.writer(file)

        writer.writerow(["File", "Action", "Reason"])

        for relative_path in copied_images:
            writer.writerow([
                relative_path,
                "COPIED",
                "Included in cleaned dataset"
            ])

        for relative_path in excluded_images:
            writer.writerow([
                relative_path,
                "EXCLUDED",
                "User-approved exclusion"
            ])

        for relative_path in copied_labels:
            writer.writerow([
                relative_path,
                "LABEL_COPIED",
                "Corresponding YOLO image retained"
            ])

        for relative_path in missing_labels:
            writer.writerow([
                relative_path,
                "MISSING_LABEL",
                "No corresponding YOLO label found"
            ])

        for item in failed_files:
            writer.writerow([
                item["file"],
                "FAILED",
                item["reason"]
            ])

    audit["audit_json"] = str(json_path)
    audit["audit_csv"] = str(csv_path)

    return audit