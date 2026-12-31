import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.dataset_loader import detect_dataset_format, collect_dataset_metadata
from src.audit_pipeline import run_complete_audit


class TestAutomaticDatasetSupport(unittest.TestCase):
    def make_image(self, path, color=(80, 120, 160)):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (96, 96), color).save(path)

    def test_classification_is_detected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_image(root / "train" / "bus" / "bus1.jpg")
            self.make_image(root / "train" / "car" / "car1.jpg")
            detected = detect_dataset_format(str(root))
            self.assertEqual(detected["format"], "Classification")
            metadata = collect_dataset_metadata(str(root))
            self.assertEqual(metadata["total_images"], 2)

    def test_yolo_annotations_are_validated(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_image(root / "images" / "train" / "image.jpg")
            (root / "labels" / "train").mkdir(parents=True)
            (root / "labels" / "train" / "image.txt").write_text(
                "0 0.5 0.5 0.2 0.2\n", encoding="utf-8"
            )
            (root / "data.yaml").write_text(
                "path: .\ntrain: images/train\nnames: [car]\n",
                encoding="utf-8",
            )
            result = run_complete_audit(root, "yolo")
            self.assertIn("annotation_validation", result["results"])
            self.assertIn("resolution_analysis", result["results"])
            self.assertEqual(result["stage_errors"], {})


if __name__ == "__main__":
    unittest.main()
