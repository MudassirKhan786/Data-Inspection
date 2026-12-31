import csv
import html
import io
import json
from datetime import datetime
from pathlib import Path


def load_audit_log(audit_log_path):
    """Load and validate a cleaning audit_log.json file."""

    path = Path(audit_log_path)

    if not path.exists():
        raise FileNotFoundError(f"Audit log not found: {path}")

    if not path.is_file():
        raise ValueError("The selected path is not a file.")

    if path.suffix.lower() != ".json":
        raise ValueError("Please select an audit_log.json file.")

    try:
        with path.open("r", encoding="utf-8") as file:
            audit_data = json.load(file)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON file: {error}") from error

    if not isinstance(audit_data, dict):
        raise ValueError("Audit log must contain a JSON object.")

    return audit_data


def _get_value(data, *keys, default=None):
    """Return the first available non-None value."""

    for key in keys:
        if key in data and data[key] is not None:
            return data[key]

    return default


def _as_list(value):
    """Return a list only when the value actually contains list-like data."""

    if value is None:
        return []

    if isinstance(value, list):
        return value

    if isinstance(value, tuple):
        return list(value)

    return []


def _as_count(value, field_name, default=0):
    """Convert a non-negative whole-number value into an integer."""

    if value is None:
        return default

    if isinstance(value, bool):
        raise ValueError(f"{field_name} must be a number.")

    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{field_name} must be a valid number.") from error

    if number < 0 or not number.is_integer():
        raise ValueError(
            f"{field_name} must be a non-negative whole number."
        )

    return int(number)


def _get_path_list(data, *keys):
    """Get the first list-valued field among possible schema names."""

    for key in keys:
        value = data.get(key)
        if isinstance(value, (list, tuple)):
            return list(value)

    return []


def _format_failed_file(item):
    """Convert a failed-file record into readable text."""

    if isinstance(item, dict):
        file_path = item.get(
            "path",
            item.get("file", item.get("filename", "Unknown file")),
        )
        reason = item.get("reason", item.get("error", "Unknown error"))
        return f"{file_path}: {reason}"

    return str(item)


def build_report_data(audit_data):
    """
    Convert current or legacy MLReady cleaning audit logs
    into one consistent report structure.
    """

    if not isinstance(audit_data, dict):
        raise ValueError("Audit data must be a dictionary.")

    # Current cleaning_export.py stores copied_images as a list.
    # The older test/schema stores exported_images as a numeric count.
    copied_images_value = audit_data.get("copied_images")

    if isinstance(copied_images_value, (list, tuple)):
        exported_count = len(copied_images_value)
    else:
        exported_paths = _get_path_list(
            audit_data, "exported_paths", "exported_files"
        )
        exported_count_value = _get_value(
            audit_data,
            "exported_images",
            "copied_image_count",
            default=None,
        )

        if exported_count_value is not None:
            exported_count = _as_count(
                exported_count_value, "Exported images"
            )
        else:
            exported_count = len(exported_paths)

    # Current schema: excluded_images is a list of paths.
    # Legacy schema: excluded_images is a count and excluded_paths
    # contains the actual paths.
    excluded_value = audit_data.get("excluded_images")

    if isinstance(excluded_value, (list, tuple)):
        excluded_paths = list(excluded_value)
        excluded_count = len(excluded_paths)
    else:
        excluded_paths = _get_path_list(
            audit_data, "excluded_paths", "excluded_files"
        )

        if excluded_value is not None:
            excluded_count = _as_count(
                excluded_value, "Excluded images"
            )
        else:
            excluded_count_value = _get_value(
                audit_data, "excluded_count", default=None
            )
            if excluded_count_value is not None:
                excluded_count = _as_count(
                    excluded_count_value, "Excluded images"
                )
            else:
                excluded_count = len(excluded_paths)

    missing_labels = _get_path_list(
        audit_data, "missing_labels", "missing_label_files"
    )
    copied_labels = _get_path_list(
        audit_data, "copied_labels", "exported_labels"
    )
    failed_files = _get_path_list(
        audit_data, "failed_files", "failed_exports"
    )

    total_value = _get_value(
        audit_data,
        "total_images_found",
        "total_images",
        "source_image_count",
        default=exported_count + excluded_count,
    )
    total_count = _as_count(total_value, "Total images")

    return {
        "report_generated_at": datetime.now().astimezone().isoformat(
            timespec="seconds"
        ),
        "dataset": {
            "format": _get_value(
                audit_data, "dataset_format", "format", default="Unknown"
            ),
            "source_path": _get_value(
                audit_data,
                "source_dataset",
                "source_path",
                default="Unknown",
            ),
            "output_path": _get_value(
                audit_data,
                "output_dataset",
                "output_path",
                default="Unknown",
            ),
            "original_dataset_modified": _get_value(
                audit_data, "original_dataset_modified", default=None
            ),
            "export_timestamp": _get_value(
                audit_data,
                "created_at",
                "timestamp",
                default="Not recorded",
            ),
        },
        "summary": {
            "total_images": total_count,
            "exported_images": exported_count,
            "excluded_images": excluded_count,
            "missing_labels": len(missing_labels),
            "copied_labels": len(copied_labels),
            "failed_files": len(failed_files),
        },
        "details": {
            "excluded_paths": [str(item) for item in excluded_paths],
            "missing_labels": [str(item) for item in missing_labels],
            "copied_labels": [str(item) for item in copied_labels],
            "failed_files": failed_files,
        },
    }


def generate_json_report(audit_data):
    """Generate a structured JSON report."""

    report = build_report_data(audit_data)
    report["original_audit_log"] = audit_data

    return json.dumps(report, indent=4, ensure_ascii=False)


def generate_csv_report(audit_data):
    """Generate a CSV report containing summary and cleaning actions."""

    report = build_report_data(audit_data)

    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow(["Record Type", "Path", "Details"])

    summary = report["summary"]

    writer.writerow(["Summary", "", f"Total images: {summary['total_images']}"])
    writer.writerow([
        "Summary", "", f"Exported images: {summary['exported_images']}"
    ])
    writer.writerow([
        "Summary", "", f"Excluded images: {summary['excluded_images']}"
    ])
    writer.writerow([
        "Summary", "", f"Missing labels: {summary['missing_labels']}"
    ])
    writer.writerow([
        "Summary", "", f"Copied labels: {summary['copied_labels']}"
    ])
    writer.writerow([
        "Summary", "", f"Failed files: {summary['failed_files']}"
    ])

    for path in report["details"]["excluded_paths"]:
        writer.writerow([
            "Excluded Image",
            path,
            "Not included in cleaned export",
        ])

    for path in report["details"]["missing_labels"]:
        writer.writerow([
            "Missing YOLO Label",
            path,
            "Label file was not found",
        ])

    for path in report["details"]["copied_labels"]:
        writer.writerow([
            "Copied YOLO Label",
            path,
            "Corresponding label copied",
        ])

    for item in report["details"]["failed_files"]:
        if isinstance(item, dict):
            writer.writerow([
                "Failed File",
                item.get("path", item.get("file", "Unknown")),
                item.get("reason", item.get("error", "Unknown error")),
            ])
        else:
            writer.writerow(["Failed File", str(item), ""])

    return output.getvalue()


def generate_html_report(audit_data):
    """Generate a readable HTML audit report with escaped user data."""

    report = build_report_data(audit_data)

    dataset = report["dataset"]
    summary = report["summary"]
    details = report["details"]

    def safe(value):
        return html.escape(str(value), quote=True)

    if dataset["original_dataset_modified"] is True:
        original_status = "Yes"
    elif dataset["original_dataset_modified"] is False:
        original_status = "No"
    else:
        original_status = "Not recorded"

    excluded_rows = "".join(
        f"<li>{safe(path)}</li>" for path in details["excluded_paths"]
    ) or "<li>None recorded</li>"

    missing_rows = "".join(
        f"<li>{safe(path)}</li>" for path in details["missing_labels"]
    ) or "<li>None recorded</li>"

    copied_label_rows = "".join(
        f"<li>{safe(path)}</li>" for path in details["copied_labels"]
    ) or "<li>None recorded</li>"

    failed_rows = "".join(
        f"<li>{safe(_format_failed_file(item))}</li>"
        for item in details["failed_files"]
    ) or "<li>None recorded</li>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>MLReady Audit Report</title>

<style>
    body {{
        font-family: Arial, sans-serif;
        background: #f4f6f9;
        color: #222;
        margin: 0;
        padding: 30px;
    }}

    .container {{
        max-width: 900px;
        margin: auto;
        background: white;
        padding: 30px;
        border-radius: 12px;
    }}

    h1, h2 {{
        color: #17365d;
    }}

    .metrics {{
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: 15px;
    }}

    .metric {{
        background: #eef3f8;
        padding: 18px;
        border-radius: 8px;
    }}

    .value {{
        font-size: 25px;
        font-weight: bold;
    }}

    li {{
        margin: 8px 0;
        overflow-wrap: anywhere;
    }}

    .footer {{
        margin-top: 30px;
        color: #666;
        font-size: 13px;
    }}
</style>
</head>

<body>
<div class="container">

    <h1>MLReady – Dataset Audit Report</h1>

    <p>Report generated: {safe(report["report_generated_at"])}</p>

    <h2>Dataset Information</h2>

    <p><strong>Format:</strong> {safe(dataset["format"])}</p>
    <p><strong>Source:</strong> {safe(dataset["source_path"])}</p>
    <p><strong>Cleaned output:</strong> {safe(dataset["output_path"])}</p>
    <p><strong>Export timestamp:</strong> {safe(dataset["export_timestamp"])}</p>
    <p><strong>Original dataset modified:</strong> {safe(original_status)}</p>

    <h2>Cleaning Summary</h2>

    <div class="metrics">
        <div class="metric">
            <div>Total Images</div>
            <div class="value">{summary["total_images"]}</div>
        </div>

        <div class="metric">
            <div>Exported Images</div>
            <div class="value">{summary["exported_images"]}</div>
        </div>

        <div class="metric">
            <div>Excluded Images</div>
            <div class="value">{summary["excluded_images"]}</div>
        </div>

        <div class="metric">
            <div>Missing YOLO Labels</div>
            <div class="value">{summary["missing_labels"]}</div>
        </div>

        <div class="metric">
            <div>Copied YOLO Labels</div>
            <div class="value">{summary["copied_labels"]}</div>
        </div>

        <div class="metric">
            <div>Failed Files</div>
            <div class="value">{summary["failed_files"]}</div>
        </div>
    </div>

    <h2>Excluded Images</h2>
    <ul>{excluded_rows}</ul>

    <h2>Missing YOLO Labels</h2>
    <ul>{missing_rows}</ul>

    <h2>Copied YOLO Labels</h2>
    <ul>{copied_label_rows}</ul>

    <h2>Failed Files</h2>
    <ul>{failed_rows}</ul>

    <div class="footer">
        Generated by MLReady – Image Dataset Quality & Readiness Auditor.
        This report describes recorded cleaning/export actions.
    </div>

</div>
</body>
</html>"""
