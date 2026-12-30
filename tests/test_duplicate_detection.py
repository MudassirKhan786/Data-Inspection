
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw

from src.duplicate_detection import (
    calculate_sha256,
    inspect_dataset_duplicates,
)


class TestDuplicateDetection(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def create_image(self, path, shift=0):
        path.parent.mkdir(parents=True, exist_ok=True)

        image = Image.new("RGB", (100, 100), "white")
        draw = ImageDraw.Draw(image)

        draw.rectangle(
            (20 + shift, 20, 70 + shift, 80),
            fill="black"
        )

        image.save(path)

    def test_same_file_has_same_sha256(self):
        file_path = self.root / "sample.txt"
        file_path.write_bytes(b"MLReady test data")

        first_hash = calculate_sha256(file_path)
        second_hash = calculate_sha256(file_path)

        self.assertEqual(first_hash, second_hash)

    def test_different_files_have_different_sha256(self):
        first_file = self.root / "first.txt"
        second_file = self.root / "second.txt"

        first_file.write_bytes(b"image one")
        second_file.write_bytes(b"image two")

        self.assertNotEqual(
            calculate_sha256(first_file),
            calculate_sha256(second_file)
        )

    def test_finds_exact_duplicate_images(self):
        dataset = self.root / "classification"

        first_image = dataset / "train" / "cats" / "cat1.png"
        second_image = dataset / "test" / "cats" / "cat2.png"

        self.create_image(first_image)

        second_image.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        second_image.write_bytes(first_image.read_bytes())

        result = inspect_dataset_duplicates(
            dataset,
            "classification"
        )

        self.assertEqual(result["total_images"], 2)
        self.assertEqual(
            result["exact_duplicate_group_count"],
            1
        )

        self.assertEqual(
            result["exact_duplicate_groups"][0]["count"],
            2
        )

    def test_identical_pixels_with_different_file_formats_are_exact_duplicates(self):
        dataset = self.root / "classification"
        first = dataset / "train" / "cats" / "cat1.png"
        second = dataset / "train" / "cats" / "cat2.bmp"
        first.parent.mkdir(parents=True, exist_ok=True)
        image = Image.new("RGB", (100, 100), "white")
        draw = ImageDraw.Draw(image)
        draw.rectangle((20, 20, 70, 80), fill="black")
        image.save(first)
        image.save(second)

        result = inspect_dataset_duplicates(dataset, "classification")
        self.assertEqual(result["exact_duplicate_group_count"], 1)
        self.assertEqual(result["exact_duplicate_extra_files"], 1)

    def test_similar_but_not_pixel_identical_images_are_not_duplicates(self):
        dataset = self.root / "classification"
        first = dataset / "train" / "cats" / "cat1.png"
        second = dataset / "train" / "cats" / "cat2.png"
        self.create_image(first, shift=0)
        self.create_image(second, shift=1)

        result = inspect_dataset_duplicates(dataset, "classification")
        self.assertEqual(result["exact_duplicate_group_count"], 0)

    def test_scans_yolo_dataset(self):
        dataset = self.root / "yolo"
        image_path = dataset / "images" / "train" / "image1.png"

        self.create_image(image_path)

        result = inspect_dataset_duplicates(
            dataset,
            "yolo"
        )

        self.assertEqual(result["dataset_format"], "yolo")
        self.assertEqual(result["total_images"], 1)


if __name__ == "__main__":
    unittest.main()
