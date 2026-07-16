from __future__ import annotations

import csv
import hashlib
import importlib.util
import sys
from pathlib import Path

from PIL import Image


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_doro_m4_dataset.py"
SPEC = importlib.util.spec_from_file_location("prepare_doro_m4_dataset", SCRIPT)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def make_row(root: Path, row_id: str, split: str, family: str) -> dict[str, str]:
    image = root / "source" / f"{row_id}.png"
    caption_file = root / "source" / f"{row_id}.txt"
    image.parent.mkdir(parents=True, exist_ok=True)
    color = tuple(hashlib.sha256(row_id.encode("utf-8")).digest()[:3])
    Image.new("RGB", (512, 512), color=color).save(image)
    caption = "drx_doro, a small white quadrupedal chibi creature with fluffy pink hair, neutral expression, standing, white background, full body, 2d illustration"
    caption_file.write_text(caption + "\n", encoding="utf-8")
    return {
        "id": row_id,
        "image": str(image),
        "caption_file": str(caption_file),
        "source": str(image),
        "source_type": "commissioned",
        "source_url": "",
        "author": "test_artist",
        "permission_id": f"permission_{row_id}",
        "license_cleared": "true",
        "source_family_id": family,
        "split": split,
        "category": "standard",
        "layer": "2d_core",
        "style": "2d illustration",
        "caption": caption,
        "caption_order_version": MODULE.CAPTION_ORDER_VERSION,
        "identity_score": "2",
        "quality_score": "2",
        "caption_score": "2",
        "disposition": "include",
    }


def test_family_cannot_cross_train_and_test(tmp_path: Path) -> None:
    rows = [
        make_row(tmp_path, "doro_001", "train", "shared_family"),
        make_row(tmp_path, "doro_002", "test", "shared_family"),
    ]
    manifest = tmp_path / "manifest.csv"
    write_manifest(manifest, rows)

    result = MODULE.audit_manifest(manifest, root=tmp_path)

    assert any(issue["code"] == "family_split_leakage" for issue in result.issues)


def test_materialize_refuses_existing_output(tmp_path: Path) -> None:
    output = tmp_path / "v1_20260715_r1"
    output.mkdir()
    result = MODULE.AuditResult(rows=[])

    try:
        MODULE.materialize(result, output, root=tmp_path)
    except FileExistsError as error:
        assert "refusing to overwrite" in str(error)
    else:
        raise AssertionError("existing output must never be overwritten")


def test_complete_manifest_materializes_versioned_dataset(tmp_path: Path) -> None:
    rows: list[dict[str, str]] = []
    for index in range(100):
        rows.append(make_row(tmp_path, f"train_{index:03d}", "train", f"train_family_{index:03d}"))
    for index in range(15):
        rows.append(make_row(tmp_path, f"test_{index:03d}", "test", f"test_family_{index:03d}"))
    manifest = tmp_path / "manifest.csv"
    write_manifest(manifest, rows)
    result = MODULE.audit_manifest(manifest, root=tmp_path)
    output = tmp_path / "v1_20260715_r1"

    assert result.issues == []
    MODULE.materialize(result, output, root=tmp_path)

    assert (output / "manifest.csv").is_file()
    assert (output / "metadata.jsonl").is_file()
    assert (output / "dataset.toml").is_file()
    assert len(list((output / "images" / "train").rglob("*.png"))) == 100
    assert len(list((output / "images" / "test").rglob("*.png"))) == 15
