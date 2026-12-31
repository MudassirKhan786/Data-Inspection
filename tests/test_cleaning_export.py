import tempfile
import unittest
from pathlib import Path

from PIL import Image

from src.cleaning_export import export_cleaned_dataset


class TestCleaningExport(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def create_image(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (100, 100), color="red").save(path)

    def test_classification_export_and_exclusion(self):
        dataset = self.root / "classification"

        image_1 = dataset / "train" / "cats" / "cat1.jpg"
        image_2 = dataset / "train" / "cats" / "cat2.jpg"

        self.create_image(image_1)
        self.create_image(image_2)

        output = self.root / "cleaned_classification"

        result = export_cleaned_dataset(
            dataset_path=dataset,
            output_path=output,
            dataset_format="classification",
            excluded_paths=["train/cats/cat2.jpg"]
        )

        self.assertTrue(
            (output / "train" / "cats" / "cat1.jpg").is_file()
        )

        self.assertFalse(
            (output / "train" / "cats" / "cat2.jpg").exists()
        )

        # Original dataset must remain unchanged.
        self.assertTrue(image_1.is_file())
        self.assertTrue(image_2.is_file())

        self.assertEqual(result["total_images_found"], 2)
        self.assertEqual(len(result["copied_images"]), 1)
        self.assertEqual(len(result["excluded_images"]), 1)
        self.assertFalse(result["original_dataset_modified"])

        self.assertTrue((output / "audit_log.json").is_file())
        self.assertTrue((output / "audit_log.csv").is_file())

    def test_yolo_image_and_label_export(self):
        dataset = self.root / "yolo"

        image = dataset / "images" / "train" / "cat.jpg"
        label = dataset / "labels" / "train" / "cat.txt"

        self.create_image(image)

        label.parent.mkdir(parents=True, exist_ok=True)
        label.write_text(
            "0 0.5 0.5 0.4 0.4",
            encoding="utf-8"
        )

        output = self.root / "cleaned_yolo"

        result = export_cleaned_dataset(
            dataset_path=dataset,
            output_path=output,
            dataset_format="yolo"
        )

        self.assertTrue(
            (output / "images" / "train" / "cat.jpg").is_file()
        )

        self.assertTrue(
            (output / "labels" / "train" / "cat.txt").is_file()
        )

        self.assertEqual(len(result["copied_images"]), 1)
        self.assertEqual(len(result["copied_labels"]), 1)

        # Original image and label must remain.
        self.assertTrue(image.is_file())
        self.assertTrue(label.is_file())

    def test_output_inside_original_dataset_is_rejected(self):
        dataset = self.root / "classification"
        self.create_image(dataset / "train" / "cats" / "cat.jpg")

        output = dataset / "cleaned"

        with self.assertRaises(ValueError):
            export_cleaned_dataset(
                dataset,
                output,
                "classification"
            )

    def test_invalid_exclusion_is_rejected(self):
        dataset = self.root / "classification"
        self.create_image(dataset / "train" / "cats" / "cat.jpg")

        output = self.root / "cleaned"

        with self.assertRaises(ValueError):
            export_cleaned_dataset(
                dataset,
                output,
                "classification",
                excluded_paths=["../../outside.jpg"]
            )


if __name__ == "__main__":
    unittest.main()