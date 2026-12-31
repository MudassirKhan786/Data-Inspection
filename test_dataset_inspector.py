
from src.dataset_inspector import inspect_dataset


def print_results(results):
    print("\nDataset format:", results["dataset_format"])
    print("Total images:", results["total_images"])
    print("Valid images:", results["valid_images"])
    print("Invalid images:", results["invalid_images"])
    print("Dataset size (MB):", results["total_size_mb"])

    print("\nSplit counts:")
    print(results["split_counts"])

    print("\nClass counts:")
    print(results["class_counts"])

    print("\nImage dimensions:")
    print(results["dimensions"])

    print("\nResolution distribution:")
    print(results["resolution_distribution"])

    print("\nExtension distribution:")
    print(results["extension_distribution"])


# Classification test
classification_results = inspect_dataset(
    "sample_dataset",
    "classification"
)

print("\n========== CLASSIFICATION ==========")
print_results(classification_results)

assert "total_images" in classification_results
assert "dimensions" in classification_results
assert "class_counts" in classification_results


# YOLO test
yolo_results = inspect_dataset(
    "sample_yolo_dataset",
    "yolo"
)

print("\n========== YOLO ==========")
print_results(yolo_results)

assert "total_images" in yolo_results
assert "dimensions" in yolo_results
assert "split_counts" in yolo_results

print("\nAll Dataset Inspector tests passed!")
