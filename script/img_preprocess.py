"""
helper/img_preprocess.py

Utilities for inspecting and batch-converting images to square format.
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import yaml
from pathlib import Path
from PIL import Image

VALID_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def show_stretched(image_path: str | Path) -> None:
    """Display image stretched to a square by ignoring aspect ratio."""
    img = Image.open(image_path).convert("RGB")
    side = max(img.size)
    square = img.resize((side, side), Image.BILINEAR)

    plt.figure(figsize=(4, 4))
    plt.imshow(np.array(square))
    plt.title(f"stretched  {img.size[0]}×{img.size[1]} → {side}×{side}")
    plt.axis("off")
    plt.tight_layout()
    plt.show()


def show_padded(image_path: str | Path) -> None:
    """Display image padded to a square with white, aligned bottom-right."""
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    side = max(w, h)

    canvas = np.ones((side, side, 3), dtype=np.uint8) * 255
    row_offset = side - h
    col_offset = side - w
    canvas[row_offset:, col_offset:] = np.array(img)

    plt.figure(figsize=(4, 4))
    plt.imshow(canvas)
    plt.title(f"padded  {w}×{h} → {side}×{side}  (offset {col_offset},{row_offset})")
    plt.axis("off")
    plt.tight_layout()
    plt.show()


def _to_square_padded(img: Image.Image) -> Image.Image:
    """Pad image to square, content aligned bottom-right, white background."""
    w, h = img.size
    side = max(w, h)
    canvas = np.ones((side, side, 3), dtype=np.uint8) * 255
    canvas[side - h:, side - w:] = np.array(img)
    return Image.fromarray(canvas)


def _to_square_stretched(img: Image.Image) -> Image.Image:
    """Stretch image to square by ignoring aspect ratio."""
    side = max(img.size)
    return img.resize((side, side), Image.BILINEAR)


def process_dataset(raw_dir: str | Path, mode: str = "padded", subset_name: str = "all") -> None:
    """
    Convert all images in raw_dir to square, save to sibling Image/ directory,
    and write subset.yml in the parent directory.

    Args:
        raw_dir : path to raw images, e.g. XXXXX/NAPS/raw_image
        mode    : 'padded' (default) or 'stretched'
        subset_name : name of the subset
    """
    raw_dir = Path(raw_dir)
    dataset_dir = raw_dir.parent
    image_dir = dataset_dir / "Image"
    image_dir.mkdir(parents=True, exist_ok=True)

    convert = _to_square_padded if mode == "padded" else _to_square_stretched

    images = sorted(p for p in raw_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in VALID_EXTS)

    saved = []
    for p in images:
        img = Image.open(p).convert("RGB")
        out = convert(img)
        dest = image_dir / p.name
        out.save(dest)
        saved.append(p.name)
        print(f"  {p.name}")

    subset_path = dataset_dir / "subset.yml"
    with open(subset_path, "w", encoding="utf-8") as f:
        yaml.safe_dump({subset_name: saved}, f, sort_keys=False)

    print(f"\n{len(saved)} images → {image_dir}")
    print(f"subset.yml → {subset_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw_dir", help="Path to raw images directory")
    parser.add_argument("--mode", default="padded", choices=["padded", "stretched"])
    parser.add_argument("--subset_name", default="all", help="Name of the subset")
    args = parser.parse_args()
    process_dataset(args.raw_dir, mode=args.mode, subset_name=args.subset_name)