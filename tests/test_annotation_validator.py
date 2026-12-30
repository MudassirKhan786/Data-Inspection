
import tempfile
import unittest
from pathlib import Path

import yaml

from src.annotation_validator import (
    validate_yolo_line,
    validate_label_file,
    inspect_yolo_annotations,
)


class TestAnnotationValidator(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

        self.dataset = self.root / "yolo"

        (self.dataset / "images" / "train").mkdir(
            parents=True
        )

        (self.dataset / "labels" / "train").mkdir(
            parents=True
        )

        config = {
            "nc": 2,
            "names": ["cat", "dog"]
        }

        with (self.dataset / "data.yaml").open(
            "w",
            encoding="utf-8"
        ) as file:
            yaml.safe_dump(config, file)

    def tearDown(self):
        self.temp_dir.cleanup()

    def create_pair(self, name, label_content=None):
        image_path = (
            self.dataset / "images" / "train" / f"{name}.jpg"
        )

        label_path = (
            self.dataset / "labels" / "train" / f"{name}.txt"
        )

        image_path.write_bytes(b"test image")

        if label_content is not None:
            label_path.write_text(
                label_content,
                encoding="utf-8"
            )

        return image_path, label_path

    def test_valid_yolo_annotation(self):
        result = validate_yolo_line(
            "0 0.5 0.5 0.3 0.4",
            1,
            {0: "cat", 1: "dog"}
        )

        self.assertTrue(result["valid"])

    def test_invalid_number_of_values(self):
        result = validate_yolo_line(
            "0 0.5 0.5 0.3",
            1,
            {0: "cat", 1: "dog"}
        )

        self.assertFalse(result["valid"])

    def test_invalid_class_id(self):
        result = validate_yolo_line(
            "5 0.5 0.5 0.3 0.4",
            1,
            {0: "cat", 1: "dog"}
        )

        self.assertFalse(result["valid"])

    def test_bbox_outside_boundaries(self):
        result = validate_yolo_line(
            "0 0.1 0.5 0.5 0.4",
            1,
            {0: "cat", 1: "dog"}
        )

        self.assertFalse(result["valid"])

    def test_empty_label_file(self):
        _, label_path = self.create_pair(
            "empty",
            ""
        )

        result = validate_label_file(
            label_path,
            {0: "cat", 1: "dog"}
        )

        self.assertTrue(result["is_empty"])

    def test_missing_label_detection(self):
        self.create_pair("missing")

        result = inspect_yolo_annotations(
            self.dataset
        )

        self.assertEqual(
            result["summary"]["missing_labels"],
            1
        )

    def test_orphan_label_detection(self):
        label_path = (
            self.dataset / "labels" / "train" / "orphan.txt"
        )

        label_path.write_text(
            "0 0.5 0.5 0.3 0.4",
            encoding="utf-8"
        )

        result = inspect_yolo_annotations(
            self.dataset
        )

        self.assertEqual(
            result["summary"]["orphan_labels"],
            1
        )

    def test_valid_dataset_annotation(self):
        self.create_pair(
            "cat1",
            "0 0.5 0.5 0.3 0.4"
        )

        result = inspect_yolo_annotations(
            self.dataset
        )

        self.assertEqual(
            result["summary"]["valid_objects"],
            1
        )

        self.assertEqual(
            result["summary"]["invalid_objects"],
            0
        )


if __name__ == "__main__":
    unittest.main()
