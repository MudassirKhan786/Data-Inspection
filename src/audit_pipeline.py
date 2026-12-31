
from datetime import datetime
from pathlib import Path
from time import perf_counter

from src.dataset_loader import detect_dataset_format
from src.dataset_inspector import inspect_dataset
from src.image_quality import inspect_dataset_quality

from src.duplicate_detection import find_dataset_images, find_exact_duplicates

from src.dataset_loader import get_classification_split_counts
from src.annotation_validator import inspect_yolo_annotations


def _normalize_format(dataset_path, dataset_format):
    """Normalize Classification/YOLO format names."""

    if dataset_format and dataset_format.lower() != "auto":
        normalized = dataset_format.lower()

        if normalized in {"classification", "yolo"}:
            return normalized

        raise ValueError("Unsupported dataset format.")

    detected = detect_dataset_format(str(dataset_path))
    result = detected.get("format", "").lower()

    if result == "classification":
        return "classification"

    if result == "yolo":
        return "yolo"

    raise ValueError(
        detected.get("message", "Could not detect dataset format.")
    )


def run_complete_audit(
    dataset_path,
    dataset_format="auto",
    progress_callback=None,
):
    """Run the complete dataset audit without modifying original files."""

    start_time = perf_counter()
    started_at = datetime.now().astimezone().isoformat(
        timespec="seconds"
    )

    root = Path(dataset_path).expanduser().resolve()

    if not root.is_dir():
        raise ValueError("Dataset folder does not exist.")

    dataset_format = _normalize_format(root, dataset_format)

    stage_errors = {}
    warnings = []
    results = {}

    def notify(message, progress):
        if progress_callback:
            progress_callback(message, progress)

    def run_stage(name, function):
        try:
            results[name] = function()
        except Exception as error:
            stage_errors[name] = str(error)

    # 1. Dataset structure inspection
    notify("Inspecting dataset structure...", 10)

    run_stage(
        "dataset_inspection",
        lambda: inspect_dataset(root, dataset_format)
    )

    # 2. Image quality analysis
    notify("Analyzing image quality...", 30)

    run_stage(
        "image_quality",
        lambda: inspect_dataset_quality(root, dataset_format)
    )

    # 3. Exact duplicate detection only
    notify("Checking exact duplicate images...", 50)

    def duplicate_stage():
        images = find_dataset_images(root, dataset_format)
        exact_groups = find_exact_duplicates(images)
        return {
            "total_images": len(images),
            "exact_duplicate_groups": exact_groups,
            "exact_duplicate_group_count": len(exact_groups),
            "exact_duplicate_extra_files": sum(group["count"] - 1 for group in exact_groups),
        }

    run_stage("duplicate_detection", duplicate_stage)

    # 4. Resolution analysis (uses the already-computed image quality rows)
    notify("Summarizing image resolutions...", 75)

    def resolution_stage():
        rows = results.get("image_quality", {}).get("results", [])
        valid = [row for row in rows if not row.get("is_corrupted") and row.get("width", 0) > 0]
        widths = [row["width"] for row in valid]
        heights = [row["height"] for row in valid]
        from collections import Counter
        distribution = Counter(row["resolution"] for row in valid)
        return {
            "images_measured": len(valid),
            "average_width": round(sum(widths) / len(widths), 2) if widths else 0,
            "average_height": round(sum(heights) / len(heights), 2) if heights else 0,
            "common_resolutions": dict(distribution.most_common(12)),
            "small_image_review_candidates": sum(
                row["width"] < 256 or row["height"] < 256 for row in valid
            ),
            "note": "Small resolution is a review signal, not an automatic quality failure."
        }

    run_stage("resolution_analysis", resolution_stage)

    # 5. Class distribution and annotation validation
    notify("Analyzing dataset classes...", 85)
    if dataset_format == "classification":
        run_stage(
            "class_distribution",
            lambda: get_classification_split_counts(str(root))
        )
    else:
        results["class_distribution"] = None

    if dataset_format == "yolo":
        notify("Validating YOLO annotations...", 93)
        run_stage("annotation_validation", lambda: inspect_yolo_annotations(root))
    else:
        results["annotation_validation"] = None

    notify("Audit completed.", 100)

    return {
        "project": "Data Inspection",
        "dataset_path": str(root),
        "dataset_format": dataset_format,
        "started_at": started_at,
        "duration_seconds": round(
            perf_counter() - start_time, 2
        ),
        "results": results,
        "stage_errors": stage_errors,
        "warnings": warnings,
        "original_dataset_modified": False,
    }
