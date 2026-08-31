"""Resolve MSCOCO image paths (files live under val2014/ or train2014/)."""

from __future__ import annotations

import os


def resolve_mscoco_image_path(image_folder: str, image_file: str) -> str:
    """
    Join image_folder + image_file, with fallbacks for standard MSCOCO layout.

    Questions JSONL uses file_name only, e.g. COCO_val2014_000000230008.jpg
    while val images are stored at MSCOCO_DATA/val2014/<file_name>.
    """
    image_folder = os.path.expanduser(image_folder)
    image_file = image_file.replace("\\", "/").lstrip("/")
    base = os.path.basename(image_file)

    candidates = [

        os.path.join(image_folder, image_file),
        os.path.join(image_folder, base),
        os.path.join(image_folder, "val2014", base),
        os.path.join(image_folder, "train2014", base),
        os.path.join(image_folder, "val2014", image_file),
        os.path.join(image_folder, "train2014", image_file),
    ]
    seen: set[str] = set()
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        if os.path.isfile(path):
            return path

    raise FileNotFoundError(
        f"Image not found for {image_file!r} under {image_folder!r}. "
        f"Tried paths: {list(seen)}. "
        "Hint: use --image-folder MSCOCO_DATA/val2014"
    )
