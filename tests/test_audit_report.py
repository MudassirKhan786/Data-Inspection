
import json

import pytest

from src.audit_report import (
    load_audit_log,
    build_report_data,
    generate_json_report,
    generate_csv_report,
    generate_html_report,
)


@pytest.fixture
def sample_audit_data():
    return {
        "timestamp": "2026-12-07T10:00:00",
        "dataset_format": "classification",
        "source_dataset": "C:/datasets/cats_dogs",
        "output_dataset": "C:/datasets/cleaned",
        "total_images": 10,
        "exported_images": 8,
        "excluded_images": 2,
        "excluded_paths": [
            "train/cats/bad_image.jpg",
            "train/dogs/duplicate.jpg",
        ],
        "missing_labels": [],
        "original_dataset_modified": False,
    }


def test_load_audit_log_success(tmp_path, sample_audit_data):
    log_path = tmp_path / "audit_log.json"

    log_path.write_text(
        json.dumps(sample_audit_data),
        encoding="utf-8"
    )

    result = load_audit_log(log_path)

    assert result["dataset_format"] == "classification"


def test_load_audit_log_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_audit_log(tmp_path / "missing.json")


def test_build_report_data_counts(sample_audit_data):
    report = build_report_data(sample_audit_data)

    assert report["summary"]["total_images"] == 10
    assert report["summary"]["exported_images"] == 8
    assert report["summary"]["excluded_images"] == 2
    assert report["summary"]["missing_labels"] == 0


def test_generate_json_report(sample_audit_data):
    result = generate_json_report(sample_audit_data)
    parsed = json.loads(result)

    assert parsed["dataset"]["format"] == "classification"
    assert parsed["summary"]["exported_images"] == 8


def test_generate_csv_report(sample_audit_data):
    result = generate_csv_report(sample_audit_data)

    assert "Summary" in result
    assert "Excluded Image" in result
    assert "bad_image.jpg" in result


def test_generate_html_report(sample_audit_data):
    result = generate_html_report(sample_audit_data)

    assert "MLReady" in result
    assert "Dataset Audit Report" in result
    assert "Total Images" in result
    assert "bad_image.jpg" in result
    assert "Original dataset modified:" in result


def test_html_escapes_untrusted_paths(sample_audit_data):
    sample_audit_data["excluded_paths"] = [
        "<script>alert('test')</script>"
    ]

    result = generate_html_report(sample_audit_data)

    assert "<script>alert" not in result
    assert "&lt;script&gt;" in result
