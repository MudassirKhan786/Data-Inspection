
import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

from src.image_quality import analyze_image, inspect_dataset_quality


class TestImageQuality(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)

        (self.root / "train" / "cats").mkdir(parents=True)
        (self.root / "validation" / "cats").mkdir(parents=True)
        (self.root / "test" / "cats").mkdir(parents=True)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_detects_blank_black_image(self):
        path = self.root / "train" / "cats" / "black.png"
        Image.new("RGB", (128, 128), (0, 0, 0)).save(path)

        result = analyze_image(path)

        self.assertTrue(result["is_blank"])
        self.assertIn(
            "completely_black_or_near_black",
            result["issues"]
        )

    def test_detects_grayscale_image(self):
        path = self.root / "train" / "cats" / "gray.png"
        Image.new("L", (128, 128), 120).save(path)

        result = analyze_image(path)

        self.assertTrue(result["is_grayscale"])

    def test_detects_corrupt_image(self):
        path = self.root / "train" / "cats" / "broken.png"
        path.write_bytes(b"not an image")

        result = analyze_image(path)

        self.assertTrue(result["is_corrupted"])
        self.assertIn(
            "corrupted_or_unreadable",
            result["issues"]
        )

    def test_detects_low_resolution(self):
        path = self.root / "train" / "cats" / "tiny.png"
        Image.new("RGB", (24, 24), (100, 80, 60)).save(path)

        result = analyze_image(path)

        self.assertIn("low_resolution", result["issues"])

    def test_detects_only_strong_blur_conservatively(self):
        path = self.root / "train" / "cats" / "strong_blur.png"
        image = Image.new("RGB", (512, 512), "white")
        draw = ImageDraw.Draw(image)
        for x in range(20, 500, 40):
            draw.rectangle((x, 30, x + 15, 480), fill="black")
        image.filter(ImageFilter.GaussianBlur(radius=12)).save(path)

        result = analyze_image(path)
        self.assertTrue(result["is_blurry"])
        self.assertIn("blurry", result["issues"])

    def test_classification_dataset_summary(self):
        path = self.root / "train" / "cats" / "cat.png"
        Image.new("RGB", (128, 128), (30, 100, 180)).save(path)

        result = inspect_dataset_quality(
            self.root,
            "classification"
        )

        self.assertEqual(result["total_images"], 1)
        self.assertEqual(
            result["dataset_format"],
            "classification"
        )

    def test_yolo_dataset_summary(self):
        images = self.root / "yolo" / "images" / "train"
        images.mkdir(parents=True)

        Image.new(
            "RGB",
            (128, 128),
            (30, 100, 180)
        ).save(images / "item.png")

        result = inspect_dataset_quality(
            self.root / "yolo",
            "yolo"
        )

        self.assertEqual(result["total_images"], 1)
        self.assertEqual(result["results"][0]["split"], "train")


if __name__ == "__main__":
    unittest.main(verbosity=2)
