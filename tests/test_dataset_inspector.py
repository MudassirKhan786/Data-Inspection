import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.dataset_inspector import inspect_dataset


class TestDatasetInspector(unittest.TestCase):
    def test_flat_classification_counts(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for class_name, count in (("car", 2), ("bus", 1)):
                folder = root / class_name
                folder.mkdir()
                for index in range(count):
                    Image.new("RGB", (32, 32)).save(folder / f"{index}.jpg")

            result = inspect_dataset(root, "classification")
            self.assertEqual(result["total_images"], 3)
            self.assertEqual(result["class_counts"]["all"]["car"], 2)
            self.assertEqual(result["class_counts"]["all"]["bus"], 1)

    def test_yolo_inspection_counts_images_without_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            image_dir = root / "images" / "train"
            image_dir.mkdir(parents=True)
            Image.new("RGB", (32, 32)).save(image_dir / "one.jpg")
            result = inspect_dataset(root, "yolo")
            self.assertEqual(result["total_images"], 1)
            self.assertEqual(result["split_counts"]["train"], 1)


if __name__ == "__main__":
    unittest.main()
