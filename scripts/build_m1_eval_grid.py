from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
M1 = ROOT / "data" / "doro" / "train" / "m1_validation"
PROMPTS_JSON = M1 / "prompts" / "benchmark_prompts.json"
PROMPTS_TXT = M1 / "prompts" / "benchmark_prompts_sdxl_gen.txt"
EVAL_DIR = M1 / "eval" / "benchmark_1000"
GRID_PATH = M1 / "eval" / "m1_benchmark_grid_step1000.png"


def write_sd_scripts_prompt_file() -> None:
    data = json.loads(PROMPTS_JSON.read_text(encoding="utf-8"))
    negative = data["common"]["negative_prompt"]
    lines: list[str] = []
    for item in data["prompts"]:
        lines.append(
            " ".join(
                [
                    item["prompt"],
                    "--n",
                    negative,
                    "--w",
                    str(item["width"]),
                    "--h",
                    str(item["height"]),
                    "--s",
                    str(item["steps"]),
                    "--d",
                    str(item["seed"]),
                    "--l",
                    str(item["cfg_scale"]),
                    "--am",
                    str(item["lora_weight"]),
                    "--f",
                    item["id"],
                ]
            )
        )
    PROMPTS_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(PROMPTS_TXT)
    print(len(lines))


def build_grid() -> None:
    data = json.loads(PROMPTS_JSON.read_text(encoding="utf-8"))
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    items = data["prompts"]
    thumbs: list[Image.Image] = []
    labels: list[str] = []
    sequential = sorted(EVAL_DIR.glob("im_*.png"))
    for item in items:
        matches = sorted(EVAL_DIR.glob(f"{item['id']}*.png"))
        if not matches and len(sequential) >= len(items):
            matches = [sequential[len(thumbs)]]
        if not matches:
            raise FileNotFoundError(f"missing generated image for {item['id']}")
        img = Image.open(matches[0]).convert("RGB")
        img.thumbnail((256, 256), Image.Resampling.LANCZOS)
        tile = Image.new("RGB", (256, 288), "white")
        tile.paste(img, ((256 - img.width) // 2, 0))
        thumbs.append(tile)
        labels.append(item["id"])

    font = ImageFont.load_default()
    cols = 5
    rows = (len(thumbs) + cols - 1) // cols
    grid = Image.new("RGB", (cols * 256, rows * 288), "white")
    draw = ImageDraw.Draw(grid)
    for idx, tile in enumerate(thumbs):
        x = (idx % cols) * 256
        y = (idx // cols) * 288
        grid.paste(tile, (x, y))
        draw.text((x + 8, y + 264), labels[idx], fill=(0, 0, 0), font=font)
    GRID_PATH.parent.mkdir(parents=True, exist_ok=True)
    grid.save(GRID_PATH)
    print(GRID_PATH)


def main() -> None:
    write_sd_scripts_prompt_file()
    if any(EVAL_DIR.glob("*.png")):
        build_grid()


if __name__ == "__main__":
    main()
