from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path(__file__).resolve().parents[1]
INBOX = ROOT / "data" / "doro" / "inbox"
V1_MANIFEST = ROOT / "data" / "doro" / "train" / "v1" / "manifest.csv"
DEFAULT_OUTPUT = ROOT / "data" / "doro" / "train" / "m4_internal_20260715_work"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def used_original_names() -> set[str]:
    manifest = load_csv(V1_MANIFEST)
    selected_clean = {row["source"].replace("\\", "/") for row in manifest}
    used: set[str] = set()
    for ledger in (
        ROOT / "data" / "doro" / "clean" / "cleaning_ledger.csv",
        ROOT / "data" / "doro" / "clean" / "batch_02" / "cleaning_ledger.csv",
    ):
        for row in load_csv(ledger):
            if row.get("output_file", "").replace("\\", "/") in selected_clean:
                used.add(Path(row["source_file"]).name)
    return used


def source_records() -> dict[str, dict[str, str]]:
    records: dict[str, dict[str, str]] = {}
    for ledger in (
        INBOX / "review_ledger.csv",
        INBOX / "hq_review_ledger.csv",
    ):
        for row in load_csv(ledger):
            name = row.get("local_file", "").strip()
            if name:
                records.setdefault(name, row)
    return records


def v1_hashes() -> set[str]:
    hashes: set[str] = set()
    for row in load_csv(V1_MANIFEST):
        path = ROOT / row["image"]
        if path.is_file():
            hashes.add(file_sha256(path))
    return hashes


def family_id(path: Path) -> str:
    return "family_" + hashlib.sha256(path.name.encode("utf-8")).hexdigest()[:16]


def collect_candidates(min_short_edge: int) -> tuple[list[dict[str, object]], list[dict[str, str]]]:
    used = used_original_names()
    known_hashes = v1_hashes()
    seen_hashes: dict[str, str] = {}
    records = source_records()
    rows: list[dict[str, object]] = []
    exclusions: list[dict[str, str]] = []
    roots = (
        INBOX / "approved" / "reference",
        INBOX / "approved" / "variation",
        INBOX / "review" / "ambiguous",
    )
    for folder in roots:
        for path in sorted(folder.iterdir(), key=lambda item: item.name.lower()):
            if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            if path.name in used:
                continue
            try:
                with Image.open(path) as opened:
                    image = ImageOps.exif_transpose(opened)
                    width, height = image.size
                    image.verify()
            except Exception as error:
                exclusions.append({"source": path.relative_to(ROOT).as_posix(), "reason": f"invalid:{type(error).__name__}"})
                continue
            if min(width, height) < min_short_edge:
                exclusions.append({"source": path.relative_to(ROOT).as_posix(), "reason": f"short_edge_below_{min_short_edge}:{width}x{height}"})
                continue
            digest = file_sha256(path)
            if digest in known_hashes:
                exclusions.append({"source": path.relative_to(ROOT).as_posix(), "reason": "exact_duplicate_of_v1"})
                continue
            if digest in seen_hashes:
                exclusions.append({"source": path.relative_to(ROOT).as_posix(), "reason": f"exact_duplicate_of:{seen_hashes[digest]}"})
                continue
            seen_hashes[digest] = path.name
            record = records.get(path.name, {})
            rows.append(
                {
                    "candidate_id": f"cand_{len(rows) + 1:04d}",
                    "source": path.relative_to(ROOT).as_posix(),
                    "source_family_id": family_id(path),
                    "pool": path.parent.name,
                    "width": width,
                    "height": height,
                    "bytes": path.stat().st_size,
                    "sha256": digest,
                    "source_site": record.get("source_site", "unrecorded"),
                    "source_post_url": record.get("source_post_url", ""),
                    "author": record.get("artist", ""),
                    "author_source": record.get("author_source", ""),
                    "use_scope": "internal_eval_only",
                    "license_cleared": "false",
                    "review_decision": "pending",
                    "review_notes": "",
                }
            )
    return rows, exclusions


def build_sheets(rows: list[dict[str, object]], output: Path) -> None:
    sheets = output / "contact_sheets"
    sheets.mkdir(parents=True)
    columns, per_sheet = 4, 12
    cell_w, image_h, label_h, header_h = 360, 300, 58, 46
    font = ImageFont.load_default()
    for start in range(0, len(rows), per_sheet):
        batch = rows[start : start + per_sheet]
        sheet_index = start // per_sheet + 1
        sheet_rows = (len(batch) + columns - 1) // columns
        canvas = Image.new("RGB", (columns * cell_w, header_h + sheet_rows * (image_h + label_h)), "#eeeeee")
        draw = ImageDraw.Draw(canvas)
        draw.text((12, 15), f"M4 internal candidates {start + 1}-{start + len(batch)}", fill="black", font=font)
        for index, row in enumerate(batch):
            path = ROOT / str(row["source"])
            with Image.open(path) as opened:
                image = ImageOps.exif_transpose(opened).convert("RGB")
            image.thumbnail((cell_w - 18, image_h - 18), Image.Resampling.LANCZOS)
            col, grid_row = index % columns, index // columns
            x = col * cell_w + (cell_w - image.width) // 2
            y = header_h + grid_row * (image_h + label_h) + (image_h - image.height) // 2
            canvas.paste(image, (x, y))
            label_y = header_h + grid_row * (image_h + label_h) + image_h + 3
            draw.text((col * cell_w + 7, label_y), f"{row['candidate_id']}  {Path(str(row['source'])).name[:38]}", fill="black", font=font)
            draw.text((col * cell_w + 7, label_y + 19), f"{row['width']}x{row['height']}  {row['pool']}", fill="#444444", font=font)
        canvas.save(sheets / f"m4_candidates_{sheet_index:02d}.jpg", "JPEG", quality=92)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a non-destructive M4 local candidate review pack.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--min-short-edge", type=int, default=768)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing review output: {output}")
    rows, exclusions = collect_candidates(args.min_short_edge)
    output.mkdir(parents=True)
    with (output / "candidates.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with (output / "automated_exclusions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["source", "reason"])
        writer.writeheader()
        writer.writerows(exclusions)
    build_sheets(rows, output)
    summary = {
        "candidate_count": len(rows),
        "automated_exclusion_count": len(exclusions),
        "min_short_edge": args.min_short_edge,
        "target_new_train": 52,
        "target_test": 18,
        "use_scope": "internal_eval_only",
        "license_cleared": False,
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
