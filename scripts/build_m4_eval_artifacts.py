from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--eval-root", type=Path, required=True)
    args = parser.parse_args()
    dataset_root, eval_root = args.dataset_root.resolve(), args.eval_root.resolve()
    benchmark = json.loads((dataset_root / "prompts" / "benchmark_prompts.json").read_text(encoding="utf-8"))
    prompts = benchmark["prompts"]
    font = ImageFont.load_default()
    manifest: list[dict[str, object]] = []
    for steps in (1000, 1500, 2000):
        images = sorted((eval_root / f"step{steps}").glob("*.png"))
        if len(images) != len(prompts):
            raise ValueError(f"step{steps}: expected {len(prompts)} images, found {len(images)}")
        grid = Image.new("RGB", (5 * 256, 6 * 288), "white")
        draw = ImageDraw.Draw(grid)
        for index, (item, image_path) in enumerate(zip(prompts, images, strict=True)):
            with Image.open(image_path) as opened:
                image = opened.convert("RGB")
                if image.size != (1024, 1024):
                    raise ValueError(f"unexpected image size: {image_path} {image.size}")
                thumb = image.copy()
            thumb.thumbnail((256, 256), Image.Resampling.LANCZOS)
            x, y = (index % 5) * 256, (index // 5) * 288
            grid.paste(thumb, (x + (256 - thumb.width) // 2, y))
            draw.text((x + 5, y + 263), str(item["id"]), fill=(0, 0, 0), font=font)
            manifest.append({
                "steps": steps, "prompt_index": index + 1, "prompt_id": item["id"], "category": item["category"],
                "seed": item["seed"], "image": image_path.relative_to(eval_root).as_posix(),
                "bytes": image_path.stat().st_size, "sha256": sha256(image_path),
            })
        grid.save(eval_root / f"grid_step{steps}.png")
    with (eval_root / "manifest.csv").open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    summary = {
        "state": "generated_not_scored", "dataset_version": dataset_root.name, "prompt_count": len(prompts),
        "checkpoints": [1000, 1500, 2000], "image_count": len(manifest), "trigger": benchmark["trigger_token"],
        "inference": benchmark["common"],
    }
    (eval_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
