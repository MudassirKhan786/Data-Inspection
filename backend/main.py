
from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import uuid
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

from src.annotation_validator import inspect_yolo_annotations
from src.dataset_inspector import inspect_image_collection
from src.dataset_loader import detect_dataset_format
from src.image_quality import analyze_image
from src.cleaning_export import export_cleaned_dataset
from src.duplicate_detection import find_exact_duplicates

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif"}
MAX_FILES = int(os.getenv("MLREADY_MAX_FILES", "1000"))
MAX_IMAGES = int(os.getenv("MLREADY_MAX_IMAGES", "100"))
MAX_TOTAL_BYTES = int(os.getenv("MLREADY_MAX_UPLOAD_BYTES", str(200 * 1024**2)))

app = FastAPI(title="MLReady API", version="2.2.0")
# Keep audited uploads temporarily so the user can export a cleaned copy after reviewing results.
AUDIT_SESSIONS: dict[str, dict[str, Any]] = {}
origins = [item.strip() for item in os.getenv("CORS_ORIGINS", "*").split(",") if item.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if origins == ["*"] else origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def json_safe(value: Any):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Counter):
        return dict(value)
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(v) for v in value]
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    return value


def safe_relative_path(raw: str) -> Path:
    # Browsers provide paths such as "chosen-folder/train/cat/img.jpg".
    normalized = raw.replace("\\", "/").strip("/")
    path = PurePosixPath(normalized)
    if not normalized or path.is_absolute() or any(part in ("..", "") for part in path.parts):
        raise HTTPException(status_code=400, detail="Invalid dataset file path.")
    if len(path.parts) > 20:
        raise HTTPException(status_code=400, detail="Dataset folder nesting is too deep.")
    return Path(*path.parts[1:]) if len(path.parts) > 1 else Path(path.name)


def collect_images(root: Path, dataset_format: str):
    search_root = root / "images" if dataset_format == "YOLO" and (root / "images").is_dir() else root
    items = []
    split_alias = {"train": "train", "training": "train", "val": "validation",
                   "valid": "validation", "validation": "validation",
                   "test": "test", "testing": "test"}
    ignored = {".git", ".venv", "venv", "node_modules", "__pycache__", "outputs"}
    for path in sorted(search_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        rel = path.relative_to(search_root)
        parts = rel.parts
        split, class_name = "unspecified", ""
        if dataset_format == "YOLO":
            if len(parts) > 1:
                split = split_alias.get(parts[0].lower(), "unspecified")
        else:
            if len(parts) >= 2:
                split = split_alias.get(parts[0].lower(), "unspecified")
                class_name = parts[1] if split != "unspecified" and len(parts) > 2 else (
                    parts[0] if split == "unspecified" else ""
                )
        if any(part.lower() in ignored for part in parts):
            continue
        items.append({"path": str(path), "relative_path": str(rel),
                      "split": split, "class_name": class_name})
    return items


def resolution_report(rows):
    valid = [r for r in rows if not r.get("is_corrupted") and r.get("width", 0) > 0]
    widths = [r["width"] for r in valid]
    heights = [r["height"] for r in valid]
    distribution = Counter(r["resolution"] for r in valid)
    orientations = Counter(
        "square" if r["width"] == r["height"] else
        "landscape" if r["width"] > r["height"] else "portrait"
        for r in valid
    )
    # A small image is flagged as a review candidate, not automatically called bad.
    low_resolution = [r for r in valid if r["width"] < 256 or r["height"] < 256]
    return {
        "images_measured": len(valid),
        "min_width": min(widths) if widths else 0,
        "max_width": max(widths) if widths else 0,
        "average_width": round(sum(widths) / len(widths), 1) if widths else 0,
        "min_height": min(heights) if heights else 0,
        "max_height": max(heights) if heights else 0,
        "average_height": round(sum(heights) / len(heights), 1) if heights else 0,
        "orientation_counts": dict(orientations),
        "common_resolutions": [{"resolution": k, "count": v} for k, v in distribution.most_common(12)],
        "small_image_review_candidates": len(low_resolution),
        "note": "Small resolution is a review signal only; suitability depends on the ML task."
    }


def duplicate_report(items):
    """Find exact visual duplicates using the shared canonical-pixel detector."""
    groups = find_exact_duplicates(items)
    return {
        "exact_duplicate_groups": groups,
        "exact_duplicate_group_count": len(groups),
        "exact_duplicate_extra_files": sum(group["count"] - 1 for group in groups),
    }


def class_distribution(items, dataset_format):
    counts = defaultdict(Counter)
    if dataset_format == "YOLO":
        # Object-instance distribution is calculated from YOLO annotation files.
        labels_root = None
        return {"available": False, "reason": "Use the YOLO annotation report for object-class counts."}
    for item in items:
        if item.get("class_name"):
            counts[item.get("split", "unspecified")][item["class_name"]] += 1
    if not counts:
        return {"available": False, "reason": "No class-folder structure was detected."}
    return {"available": True, "splits": {split: dict(counter) for split, counter in counts.items()}}


def audit_folder(root: Path):
    detected = detect_dataset_format(str(root))
    fmt = detected.get("format", "unknown")
    actual_root = Path(detected.get("dataset_root") or root)
    if fmt not in {"YOLO", "Classification", "Unlabeled"}:
        # Treat any folder containing supported images as an unstructured image collection.
        if not any(p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS for p in root.rglob("*")):
            raise HTTPException(status_code=400, detail=detected.get("message", "No supported images found."))
        fmt = "Unlabeled"
        actual_root = root

    normalized = "YOLO" if fmt == "YOLO" else ("Classification" if fmt == "Classification" else "Unstructured")
    items = collect_images(actual_root, normalized)
    if not items:
        raise HTTPException(status_code=400, detail="No supported images were found in the selected dataset.")

    quality_rows = []
    issue_counts = Counter()
    for item in items:
        row = analyze_image(item["path"])
        row.update({k: item[k] for k in ("relative_path", "split", "class_name")})
        quality_rows.append(row)
        issue_counts.update(row.get("issues", []))

    valid_rows = [r for r in quality_rows if not r.get("is_corrupted")]
    image_stats = inspect_image_collection([Path(x["path"]) for x in items])
    duplicates = duplicate_report(items)
    annotations = inspect_yolo_annotations(actual_root) if fmt == "YOLO" else None
    if annotations:
        for record in annotations.get("image_results", []):
            for field in ("image", "label"):
                if record.get(field):
                    record[field] = Path(record[field]).relative_to(actual_root).as_posix()
        for record in annotations.get("orphan_labels", []):
            if record.get("label"):
                record["label"] = Path(record["label"]).relative_to(actual_root).as_posix()
    for row in quality_rows:
        row.pop("path", None)
    class_report = class_distribution(items, normalized)

    duplicate_extras = [
        file_path
        for group in duplicates["exact_duplicate_groups"]
        for file_path in group["files"][1:]
    ]
    blurry_paths = [row["relative_path"] for row in quality_rows if row.get("is_blurry")]
    corrupted_paths = [row["relative_path"] for row in quality_rows if row.get("is_corrupted")]
    auto_excluded = sorted(set(duplicate_extras + blurry_paths + corrupted_paths))
    cleaning_summary = {
        "exact_duplicate_extra_files": len(set(duplicate_extras)),
        "clearly_blurry_images": len(set(blurry_paths)),
        "corrupted_images": len(set(corrupted_paths)),
        "total_images_to_remove": len(auto_excluded),
        "images_to_keep": max(0, len(items) - len(auto_excluded)),
        "policy": "Keep one file per exact-pixel duplicate group; exclude additional copies, clearly blurry images, and unreadable images.",
    }

    return json_safe({
        "project": "MLReady",
        "dataset_format": fmt,
        "dataset_root_name": actual_root.name,
        "total_images": len(items),
        "total_size_mb": image_stats["total_size_mb"],
        "extension_distribution": image_stats["extension_distribution"],
        "quality": {
            "total_images": len(quality_rows),
            "flagged_images": sum(r["status"] == "flagged" for r in quality_rows),
            "corrupted_images": sum(bool(r["is_corrupted"]) for r in quality_rows),
            "clean_images": sum(r["status"] == "ok" for r in quality_rows),
            "issue_counts": dict(issue_counts),
            "results": quality_rows
        },
        "resolution_analysis": resolution_report(quality_rows),
        "duplicate_detection": duplicates,
        "cleaning_summary": cleaning_summary,
        "class_distribution": class_report,
        "annotation_validation": annotations,
        "dataset_statistics": {
            "valid_images": image_stats["valid_images"],
            "invalid_images": image_stats["invalid_images"],
            "dimensions": image_stats["dimensions"],
            "resolution_distribution": image_stats["resolution_distribution"]
        },
        "applicability": {
            "image_quality": "completed",
            "resolution_analysis": "completed",
            "duplicate_detection": "completed",
            "class_distribution": "completed" if class_report.get("available") else "not_applicable",
            "annotation_validation": "completed" if fmt == "YOLO" else "not_applicable"
        },
        "warnings": [
            "Blur detection is a conservative image-quality heuristic; review the summary before relying on automatic exclusions."
        ],
        "original_dataset_modified": False
    })


@app.get("/")
def health():
    return {"status": "ok", "service": "MLReady API"}


@app.post("/api/audit")
async def run_audit(
    files: list[UploadFile] = File(...),
    relative_paths: list[str] = Form(...)
):
    if not files:
        raise HTTPException(status_code=400, detail="Select a dataset folder first.")
    if len(files) != len(relative_paths):
        raise HTTPException(status_code=400, detail="Dataset file metadata mismatch.")
    if len(files) > MAX_FILES:
        raise HTTPException(status_code=413, detail=f"Too many dataset files. Maximum allowed files: {MAX_FILES}.")
    image_count = sum(
        1 for rel in relative_paths
        if Path(rel.replace("\\", "/")).suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if image_count > MAX_IMAGES:
        raise HTTPException(status_code=413, detail=f"Dataset image limit exceeded. Maximum allowed images: {MAX_IMAGES}.")

    total_bytes = 0
    session_id = uuid.uuid4().hex
    session_dir = Path(tempfile.gettempdir()) / "mlready_sessions" / session_id
    root = session_dir / "dataset"
    root.mkdir(parents=True, exist_ok=True)
    try:
        for upload, rel in zip(files, relative_paths):
            safe_rel = safe_relative_path(rel)
            target = root / safe_rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("wb") as output:
                while chunk := await upload.read(1024 * 1024):
                    total_bytes += len(chunk)
                    if total_bytes > MAX_TOTAL_BYTES:
                        raise HTTPException(status_code=413, detail="Dataset exceeds the configured upload-size limit.")
                    output.write(chunk)
            await upload.close()
        result = audit_folder(root)
        AUDIT_SESSIONS[session_id] = {
            "root": root,
            "format": result["dataset_format"],
            "auto_excluded_paths": sorted({
                path
                for group in result["duplicate_detection"]["exact_duplicate_groups"]
                for path in group["files"][1:]
            } | {
                row["relative_path"]
                for row in result["quality"]["results"]
                if row.get("is_blurry") or row.get("is_corrupted")
            }),
        }
        result["audit_id"] = session_id
        return result
    except Exception:
        shutil.rmtree(session_dir, ignore_errors=True)
        raise


class CleanDatasetRequest(BaseModel):
    audit_id: str


@app.get("/api/audit/{audit_id}/image")
def audit_image(audit_id: str, path: str):
    session = AUDIT_SESSIONS.get(audit_id)
    if not session:
        raise HTTPException(status_code=404, detail="Audit session expired. Run the audit again.")
    relative = Path(path)
    if relative.is_absolute() or ".." in relative.parts:
        raise HTTPException(status_code=400, detail="Invalid image path.")
    root = session["root"].resolve()
    if str(session["format"]).lower() == "yolo":
        relative = Path("images") / relative
    target = (root / relative).resolve()
    if root not in target.parents or not target.is_file() or target.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=404, detail="Image not found.")
    return FileResponse(target)


@app.post("/api/clean-dataset")
def create_clean_dataset(payload: CleanDatasetRequest):
    session = AUDIT_SESSIONS.get(payload.audit_id)
    if not session:
        raise HTTPException(status_code=404, detail="Audit session expired. Run the audit again.")
    root: Path = session["root"]
    fmt = str(session["format"]).lower()
    export_format = "yolo" if fmt == "yolo" else ("classification" if fmt == "classification" else "unstructured")
    output_dir = root.parent / "cleaned_dataset"
    archive = root.parent / "cleaned_dataset.zip"
    try:
        if output_dir.exists():
            shutil.rmtree(output_dir)
        if archive.exists():
            archive.unlink()
        exclusions = session.get("auto_excluded_paths", [])
        if export_format == "yolo":
            exclusions = [str(Path("images") / Path(item)) for item in exclusions]
        export_cleaned_dataset(root, output_dir, export_format, exclusions)
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for file_path in output_dir.rglob("*"):
                if file_path.is_file():
                    zf.write(file_path, Path("cleaned_dataset") / file_path.relative_to(output_dir))
        return FileResponse(archive, media_type="application/zip", filename="MLReady_Cleaned_Dataset.zip")
    except (ValueError, FileExistsError) as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
