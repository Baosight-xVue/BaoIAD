"""Create a tiny deterministic MVTec-style dataset for the CPU demo."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw


IMAGE_SIZE = 64
BACKGROUND = (128, 128, 128)


def _write_good(path: Path, accent: int) -> None:
    image = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), color=BACKGROUND)
    if accent:
        ImageDraw.Draw(image).line((0, 8, IMAGE_SIZE - 1, 8), fill=(132, 132, 132), width=1)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path)


def _write_anomaly(image_path: Path, mask_path: Path, box: tuple[int, int, int, int], color) -> None:
    image = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), color=BACKGROUND)
    ImageDraw.Draw(image).rectangle(box, fill=color)
    image_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(image_path)

    mask = Image.new("L", (IMAGE_SIZE, IMAGE_SIZE), color=0)
    ImageDraw.Draw(mask).rectangle(box, fill=255)
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    mask.save(mask_path)


def build_dataset(output_dir: Path) -> None:
    """Write exactly four synthetic test samples and two masks."""
    class_dir = output_dir / "widget"
    _write_good(class_dir / "test/good/000.png", accent=0)
    _write_good(class_dir / "test/good/001.png", accent=1)
    _write_anomaly(
        class_dir / "test/crack/000.png",
        class_dir / "ground_truth/crack/000_mask.png",
        box=(18, 18, 35, 35),
        color=(245, 35, 35),
    )
    _write_anomaly(
        class_dir / "test/crack/001.png",
        class_dir / "ground_truth/crack/001_mask.png",
        box=(36, 10, 53, 27),
        color=(35, 35, 245),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "demo_data",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_dataset(args.output_dir)
    print(f"Wrote synthetic interface-demo data to {args.output_dir}")
