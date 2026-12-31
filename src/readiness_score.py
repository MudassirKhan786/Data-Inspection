"""Transparent rule-based MLReady dataset readiness scoring."""
from __future__ import annotations


def _category(score, reason):
    return {
        "score": round(float(score), 1),
        "status": "scored",
        "reason": reason,
    }


def _unavailable(reason):
    return {"score": None, "status": "not_available", "reason": reason}


def calculate_readiness_score(audit_results, dataset_format):
    """Calculate category scores from measurable audit results.

    Overall score is the arithmetic mean of available categories only.
    YOLO annotation validity is not applied to classification datasets.
    Leakage is excluded when split metadata is insufficient.
    """
    results = audit_results if isinstance(audit_results, dict) else {}
    categories = {}

    inspection = results.get("dataset_inspection") or {}
    total = int(inspection.get("total_images", 0) or 0)
    valid = int(inspection.get("valid_images", 0) or 0)
    if total > 0:
        categories["file_integrity"] = _category(
            100 * valid / total,
            f"{valid} of {total} images were readable during dataset inspection.",
        )
    else:
        categories["file_integrity"] = _unavailable(
            "No image inspection results were available."
        )

    quality = results.get("image_quality") or {}
    quality_total = int(quality.get("total_images", 0) or 0)
    clean = int(quality.get("clean_images", 0) or 0)
    if quality_total > 0:
        categories["image_quality"] = _category(
            100 * clean / quality_total,
            f"{clean} of {quality_total} images had no configured quality flags.",
        )
    else:
        categories["image_quality"] = _unavailable(
            "No image quality results were available."
        )

    distribution = results.get("class_distribution") or {}
    class_totals = {}
    if isinstance(distribution, dict):
        for split_data in distribution.values():
            if isinstance(split_data, dict):
                for class_name, count in split_data.items():
                    class_totals[class_name] = class_totals.get(class_name, 0) + int(count or 0)
    nonzero = [count for count in class_totals.values() if count > 0]
    if len(nonzero) >= 2:
        ratio = max(nonzero) / min(nonzero)
        if ratio <= 1.5:
            score, band = 100, "ratio <= 1.5:1"
        elif ratio <= 2:
            score, band = 90, "ratio <= 2:1"
        elif ratio <= 3:
            score, band = 75, "ratio <= 3:1"
        elif ratio <= 5:
            score, band = 50, "ratio <= 5:1"
        else:
            score, band = 25, "ratio > 5:1"
        categories["class_balance"] = _category(
            score, f"Largest-to-smallest detected class ratio is {ratio:.2f}:1 ({band})."
        )
    else:
        categories["class_balance"] = _unavailable(
            "At least two populated class folders are required."
        )

    if str(dataset_format).lower() == "yolo":
        annotation = results.get("annotation_validation") or {}
        summary = annotation.get("summary") or {}
        image_count = int(summary.get("total_images", total) or 0)
        if image_count > 0:
            problems = (
                int(summary.get("missing_labels", 0) or 0)
                + int(summary.get("empty_labels", 0) or 0)
                + int(summary.get("invalid_label_files", 0) or 0)
            )
            score = max(0, 100 * (image_count - min(problems, image_count)) / image_count)
            categories["annotation_validity"] = _category(
                score,
                f"{problems} of {image_count} images had missing, empty, or invalid annotation files.",
            )
        else:
            categories["annotation_validity"] = _unavailable(
                "YOLO annotation results were not available."
            )
    else:
        categories["annotation_validity"] = _unavailable(
            "Not applicable to image classification datasets."
        )

    available_scores = [
        item["score"] for item in categories.values()
        if item["score"] is not None
    ]
    overall = round(sum(available_scores) / len(available_scores), 1) if available_scores else None
    if overall is None:
        label = "Not available"
    elif overall >= 90:
        label = "Excellent"
    elif overall >= 75:
        label = "Good"
    elif overall >= 50:
        label = "Needs improvement"
    else:
        label = "Poor"

    return {
        "overall_score": overall,
        "label": label,
        "categories": categories,
        "available_categories": len(available_scores),
        "total_categories": len(categories),
        "method": (
            "Arithmetic mean of available category scores. "
            "Unavailable categories are excluded, not treated as zero."
        ),
        "rules": {
            "class_balance": {
                "up_to_1_5": 100,
                "up_to_2": 90,
                "up_to_3": 75,
                "up_to_5": 50,
                "above_5": 25,
                "zero_sample_class": 0,
            },
            "file_integrity": "Valid images / total inspected images × 100.",
            "image_quality": "Images without configured quality flags / total analyzed images × 100.",
            "annotation_validity": "Images without missing, empty, or invalid label files / total YOLO images × 100.",
        },
    }
