"""Generate transparent Doro branding PNG/ICO from the chroma-key source."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image


def chroma_to_rgba(src: Path, *, tolerance: int = 55) -> Image.Image:
    image = Image.open(src).convert("RGBA")
    pixels = image.load()
    assert pixels is not None
    width, height = image.size
    # Lime green screen used in docs/assets/doro-doodle-logo-chroma.png
    key = (0, 255, 0)
    for y in range(height):
        for x in range(width):
            r, g, b, a = pixels[x, y]
            if abs(r - key[0]) <= tolerance and g >= 180 and abs(b - key[2]) <= tolerance:
                pixels[x, y] = (r, g, b, 0)
            elif g > r + 40 and g > b + 40 and g >= 160:
                pixels[x, y] = (r, g, b, 0)
    return image


def tight_crop(image: Image.Image, padding: int = 8) -> Image.Image:
    alpha = image.split()[-1]
    bbox = alpha.getbbox()
    if not bbox:
        return image
    left, top, right, bottom = bbox
    left = max(0, left - padding)
    top = max(0, top - padding)
    right = min(image.width, right + padding)
    bottom = min(image.height, bottom + padding)
    return image.crop((left, top, right, bottom))


def make_square(image: Image.Image, size: int) -> Image.Image:
    fitted = image.copy()
    fitted.thumbnail((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    offset = ((size - fitted.width) // 2, (size - fitted.height) // 2)
    canvas.paste(fitted, offset, fitted)
    return canvas


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("docs/assets/doro-doodle-logo-chroma.png"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("assets/branding"),
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rgba = tight_crop(chroma_to_rgba(args.source))
    png_path = args.out_dir / "doro-icon.png"
    rgba.save(png_path, format="PNG")

    ico_sizes = [16, 32, 48, 64, 128, 256]
    icons = [make_square(rgba, size) for size in ico_sizes]
    ico_path = args.out_dir / "doro-icon.ico"
    icons[-1].save(ico_path, format="ICO", sizes=[(s, s) for s in ico_sizes])

    header_path = args.out_dir / "doro-header.png"
    make_square(rgba, 96).save(header_path, format="PNG")

    print(f"wrote {png_path}")
    print(f"wrote {ico_path}")
    print(f"wrote {header_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
