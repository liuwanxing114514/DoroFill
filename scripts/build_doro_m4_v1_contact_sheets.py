from __future__ import annotations

import argparse
import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "data" / "doro" / "train" / "v1" / "manifest.csv"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build labeled contact sheets for the frozen 60-image v1 mother set.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite contact-sheet directory: {output}")

    with args.manifest.resolve().open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    output.mkdir(parents=True)
    columns, per_sheet = 5, 20
    cell_w, image_h, label_h, header_h = 300, 260, 58, 48
    font = ImageFont.load_default()
    for start in range(0, len(rows), per_sheet):
        batch = rows[start : start + per_sheet]
        sheet_number = start // per_sheet + 1
        canvas = Image.new("RGB", (columns * cell_w, header_h + 4 * (image_h + label_h)), "#e8e8e8")
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 16), f"Doro M4 v1 mother-set review {start + 1}-{start + len(batch)}", fill="black", font=font)
        for index, row in enumerate(batch):
            image_path = ROOT / row["image"]
            with Image.open(image_path) as opened:
                image = opened.convert("RGB")
            image.thumbnail((cell_w - 16, image_h - 16), Image.Resampling.LANCZOS)
            col, grid_row = index % columns, index // columns
            x = col * cell_w + (cell_w - image.width) // 2
            y = header_h + grid_row * (image_h + label_h) + (image_h - image.height) // 2
            canvas.paste(image, (x, y))
            label_y = header_h + grid_row * (image_h + label_h) + image_h + 3
            draw.text((col * cell_w + 7, label_y), f"{row['id']}  {row['layer']}", fill="black", font=font)
            draw.text((col * cell_w + 7, label_y + 19), f"{row['width']}x{row['height']}", fill="#444444", font=font)
        canvas.save(output / f"v1_review_{sheet_number:02d}.png", "PNG")
    print(f"rows={len(rows)} sheets={(len(rows) + per_sheet - 1) // per_sheet} output={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
