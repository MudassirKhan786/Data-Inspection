
from src.dataset_loader import (
    read_classification_structure,
    validate_classification_structure,
    find_empty_class_folders,
    count_class_images,
    read_yolo_structure,
    collect_dataset_metadata,
    detect_dataset_format
)

dataset_path = "sample_dataset"

result = read_classification_structure(dataset_path)
issues = validate_classification_structure(result)
empty_folders = find_empty_class_folders(dataset_path)
image_results = count_class_images(dataset_path)

print("Dataset Structure:")
print(result)

print("\nDataset Issues:")
print(issues)

print("\nEmpty Class Folders:")
print(empty_folders)

print("\nImage Counts:")
for folder, details in image_results.items():
    print(folder, ":", details)

from src.dataset_loader import (
    read_classification_structure,
    validate_classification_structure,
    find_empty_class_folders,
    count_class_images,
    read_yolo_structure
)

print("\nYOLO Dataset Structure:")

yolo_result = read_yolo_structure("sample_yolo_dataset")

print(yolo_result)

from src.dataset_loader import (
    read_classification_structure,
    validate_classification_structure,
    find_empty_class_folders,
    count_class_images,
    read_yolo_structure,
    collect_dataset_metadata
)
print("\nClassification Dataset Metadata:")

classification_metadata = collect_dataset_metadata(
    "sample_dataset"
)

print(classification_metadata)


print("\nYOLO Dataset Metadata:")

yolo_metadata = collect_dataset_metadata(
    "sample_yolo_dataset"
)

print(yolo_metadata)


print("\nDataset Format Detection:")

classification_format = detect_dataset_format(
    "sample_dataset"
)

yolo_format = detect_dataset_format(
    "sample_yolo_dataset"
)

invalid_format = detect_dataset_format(
    "wrong_dataset_path"
)

print("Classification:", classification_format)
print("YOLO:", yolo_format)
print("Invalid:", invalid_format)
