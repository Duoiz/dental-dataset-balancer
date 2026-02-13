"""File I/O utilities for YOLO-format datasets."""

import os
import shutil
from pathlib import Path
from typing import List, Tuple

from PIL import Image


def read_image(file_path: str) -> Image.Image:
    """Read an image from *file_path* and return a PIL Image."""
    return Image.open(file_path)


def write_image(image: Image.Image, file_path: str) -> None:
    """Save a PIL image to *file_path*."""
    image.save(file_path)


def read_annotations(file_path: str) -> List[str]:
    """Read YOLO annotation lines from a text file."""
    with open(file_path, "r") as f:
        return f.readlines()


def write_annotations(annotations: List[str], file_path: str) -> None:
    """Write YOLO annotation lines to a text file."""
    with open(file_path, "w") as f:
        f.writelines(annotations)


def list_files(directory: str, extension: str) -> List[str]:
    """List all files in *directory* ending with *extension*."""
    return [f for f in os.listdir(directory) if f.endswith(extension)]


def list_images(directory: str) -> List[str]:
    """List image filenames in a directory (jpg, jpeg, png, bmp)."""
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    return [f for f in os.listdir(directory)
            if Path(f).suffix.lower() in exts]


def copy_dataset(src_dir: str, dst_dir: str) -> None:
    """Copy a YOLO dataset (images/ + labels/) from *src_dir* to *dst_dir*."""
    for sub in ["images", "labels"]:
        src = os.path.join(src_dir, sub)
        dst = os.path.join(dst_dir, sub)
        if os.path.isdir(src):
            shutil.copytree(src, dst, dirs_exist_ok=True)