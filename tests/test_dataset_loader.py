import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.dataset_loader import (
    detect_dataset_format,
    collect_dataset_metadata,
    validate_image_files,
)


class TestDatasetLoader(unittest.TestCase):
    def test_detects_flat_classification_and_counts_unassigned_images(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "bus").mkdir()
            (root / "images").mkdir()
            Image.new("RGB", (40, 40)).save(root / "bus" / "bus.jpg")
            Image.new("RGB", (40, 40)).save(root / "images" / "extra.jpg")

            detected = detect_dataset_format(str(root))
            self.assertEqual(detected["format"], "Classification")
            metadata = collect_dataset_metadata(str(root))
            self.assertEqual(metadata["total_images"], 2)

    def test_yolo_without_labels_is_not_classified_as_standard_yolo(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image_dir = root / "images" / "train"
            image_dir.mkdir(parents=True)
            Image.new("RGB", (40, 40)).save(image_dir / "sample.jpg")
            (root / "data.yaml").write_text(
                "train: images/train\nnames: [car]\n", encoding="utf-8"
            )
            self.assertEqual(detect_dataset_format(str(root))["format"], "unknown")

    def test_invalid_image_is_reported(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            class_dir = root / "car"
            class_dir.mkdir()
            (class_dir / "broken.jpg").write_bytes(b"broken")
            result = validate_image_files(str(root))
            self.assertEqual(result["invalid_images"], 1)


if __name__ == "__main__":
    unittest.main()
