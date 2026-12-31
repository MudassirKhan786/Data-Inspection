# MLReady cleaning update

## Duplicate detection
- Near-duplicate detection and its UI have been removed.
- Exact visual duplicates are detected by SHA-256 hashing canonical decoded RGBA pixels after EXIF orientation is applied.
- Identical pixels saved with different metadata or supported image formats can still be grouped.
- Similar-looking but pixel-different images are not treated as exact duplicates.
- One file is retained per duplicate group; additional copies are excluded from the cleaned export.

## Blur detection
- Near-blur / possible-blur labels have been removed.
- A conservative Laplacian-variance rule is used, with minimum image dimensions and contrast checks to reduce false positives.
- This is a heuristic and should be validated against a labeled dataset before claiming a numeric accuracy.

## Clean Dataset export
- The Clean Dataset tab no longer displays image previews or manual selection controls.
- It shows a summary and a single Download Cleaned Dataset ZIP action.
- The export excludes additional exact duplicate copies, conservatively detected blurry images, and corrupted/unreadable images.
- Original files are never modified.
- YOLO label files are copied for images retained in the cleaned dataset.
- An audit log is included in the ZIP.
