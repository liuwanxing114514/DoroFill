"""当前选中角色的内置资产就绪解析（纯函数，供设置页展示）。

逻辑 ID（如 ``doro-lora-v1`` / ``animagine-xl-4``）仅作内部映射键，
不得作为展示文件名或文件存在性检查的目标。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from dorofill.assets.checkpoints import DEFAULT_CHECKPOINT_CANDIDATES
from dorofill.inference.diffusers_lora import DiffusersPaths
from dorofill.models import CharacterPackage

SOURCE_CHARACTER_PACKAGE = "character_package"
SOURCE_DIFFUSERS = "diffusers"
SOURCE_MODELS_DIR = "models_dir"
SOURCE_BUILTIN = "builtin"

KIND_CHARACTER = "character"
KIND_LORA = "lora"
KIND_CHECKPOINT = "checkpoint"


@dataclass(frozen=True, slots=True)
class BuiltinAssetRow:
    """单行内置资产状态。

    ``logical_id`` 仅供内部/测试；普通 UI 应展示 ``display_filename`` 与 ``ready``。
    """

    kind: str
    logical_id: str | None
    display_filename: str
    resolved_path: Path | None
    ready: bool
    source: str


def _legacy_local_ids(character: CharacterPackage) -> tuple[str | None, str | None]:
    """Read-only compat for character.json backends.local_comfyui IDs."""
    local = character.backends.local_comfyui
    if local is None:
        return None, None
    return local.lora_asset_id, local.checkpoint_id


def resolve_character_lora_asset(
    character: CharacterPackage,
    *,
    models_loras_dir: Path | None = None,
) -> BuiltinAssetRow:
    """解析当前角色绑定的 LoRA 真实文件。

    优先 ``package_dir / model.lora_path``；其次
    ``models_loras_dir / basename(lora_path)``。
    禁止用 ``lora_asset_id`` 做文件名检查。
    """
    logical_id, _ = _legacy_local_ids(character)
    lora_rel = (character.model.lora_path or "").strip()
    if not lora_rel:
        return BuiltinAssetRow(
            kind=KIND_LORA,
            logical_id=logical_id,
            display_filename="（未配置 LoRA）",
            resolved_path=None,
            ready=False,
            source=SOURCE_CHARACTER_PACKAGE,
        )

    basename = Path(lora_rel).name
    package_dir = (character.package_dir or "").strip()
    if package_dir:
        package_path = Path(package_dir) / lora_rel
        if package_path.is_file():
            return BuiltinAssetRow(
                kind=KIND_LORA,
                logical_id=logical_id,
                display_filename=basename,
                resolved_path=package_path.resolve(),
                ready=True,
                source=SOURCE_CHARACTER_PACKAGE,
            )

    if models_loras_dir is not None:
        models_path = Path(models_loras_dir) / basename
        if models_path.is_file():
            return BuiltinAssetRow(
                kind=KIND_LORA,
                logical_id=logical_id,
                display_filename=basename,
                resolved_path=models_path.resolve(),
                ready=True,
                source=SOURCE_MODELS_DIR,
            )

    missing: Path | None = None
    if package_dir:
        missing = Path(package_dir) / lora_rel
    elif models_loras_dir is not None:
        missing = Path(models_loras_dir) / basename

    return BuiltinAssetRow(
        kind=KIND_LORA,
        logical_id=logical_id,
        display_filename=basename,
        resolved_path=missing.resolve() if missing is not None else None,
        ready=False,
        source=SOURCE_CHARACTER_PACKAGE if package_dir else SOURCE_MODELS_DIR,
    )


def resolve_character_base_asset(
    character: CharacterPackage,
    *,
    diffusers_paths: DiffusersPaths | None = None,
    models_checkpoints_dir: Path | None = None,
    checkpoint_candidates: dict[str, tuple[str, ...]] | None = None,
) -> BuiltinAssetRow:
    """解析当前角色绑定的基础模型真实文件。

    A. 已注入 ``diffusers_paths``：用 ``checkpoint`` 绝对路径，``is_file()`` 即就绪。
    B. 未注入：用 legacy ``checkpoint_id`` → 候选文件名，在 models/checkpoints 查找。
    """
    _, logical_id = _legacy_local_ids(character)
    candidates_map = (
        checkpoint_candidates
        if checkpoint_candidates is not None
        else DEFAULT_CHECKPOINT_CANDIDATES
    )

    if diffusers_paths is not None:
        ckpt = Path(diffusers_paths.checkpoint)
        return BuiltinAssetRow(
            kind=KIND_CHECKPOINT,
            logical_id=logical_id,
            display_filename=ckpt.name,
            resolved_path=ckpt.resolve() if ckpt.exists() or ckpt.is_absolute() else ckpt,
            ready=ckpt.is_file(),
            source=SOURCE_DIFFUSERS,
        )

    if not logical_id:
        return BuiltinAssetRow(
            kind=KIND_CHECKPOINT,
            logical_id=None,
            display_filename="（未配置基础模型）",
            resolved_path=None,
            ready=False,
            source=SOURCE_DIFFUSERS,
        )

    checkpoint_id = logical_id
    candidates = candidates_map.get(checkpoint_id, ())
    display = candidates[0] if candidates else checkpoint_id

    if models_checkpoints_dir is not None and candidates:
        root = Path(models_checkpoints_dir)
        if root.is_dir():
            lower_index = {
                p.name.lower(): p for p in root.iterdir() if p.is_file()
            }
            for cand in candidates:
                hit = lower_index.get(cand.lower())
                if hit is not None:
                    return BuiltinAssetRow(
                        kind=KIND_CHECKPOINT,
                        logical_id=checkpoint_id,
                        display_filename=hit.name,
                        resolved_path=hit.resolve(),
                        ready=True,
                        source=SOURCE_MODELS_DIR,
                    )
                for name, path in lower_index.items():
                    key = cand.lower()
                    if name.endswith(key) or key in name:
                        return BuiltinAssetRow(
                            kind=KIND_CHECKPOINT,
                            logical_id=checkpoint_id,
                            display_filename=path.name,
                            resolved_path=path.resolve(),
                            ready=True,
                            source=SOURCE_MODELS_DIR,
                        )

        expected = root / display
        return BuiltinAssetRow(
            kind=KIND_CHECKPOINT,
            logical_id=checkpoint_id,
            display_filename=display,
            resolved_path=expected.resolve(),
            ready=False,
            source=SOURCE_MODELS_DIR,
        )

    return BuiltinAssetRow(
        kind=KIND_CHECKPOINT,
        logical_id=checkpoint_id,
        display_filename=display,
        resolved_path=None,
        ready=False,
        source=SOURCE_DIFFUSERS,
    )


def build_builtin_asset_rows(
    character: CharacterPackage,
    *,
    diffusers_paths: DiffusersPaths | None = None,
    models_loras_dir: Path | None = None,
    models_checkpoints_dir: Path | None = None,
    checkpoint_candidates: dict[str, tuple[str, ...]] | None = None,
) -> list[BuiltinAssetRow]:
    """构建当前角色的三行资产状态：角色 / LoRA / 基础模型。"""
    character_row = BuiltinAssetRow(
        kind=KIND_CHARACTER,
        logical_id=character.id,
        display_filename=character.display_name or character.id,
        resolved_path=(
            Path(character.package_dir).resolve() if character.package_dir else None
        ),
        ready=True,
        source=SOURCE_BUILTIN,
    )
    lora_row = resolve_character_lora_asset(
        character,
        models_loras_dir=models_loras_dir,
    )
    base_row = resolve_character_base_asset(
        character,
        diffusers_paths=diffusers_paths,
        models_checkpoints_dir=models_checkpoints_dir,
        checkpoint_candidates=checkpoint_candidates,
    )
    return [character_row, lora_row, base_row]


def format_builtin_asset_status_html(rows: list[BuiltinAssetRow]) -> str:
    """将资产行渲染为设置页 HTML（仅展示 display_filename / ready）。"""
    from html import escape

    def badge(ready: bool) -> str:
        if ready:
            return '<span class="dorofill-badge dorofill-badge-success">已就绪</span>'
        return '<span class="dorofill-badge dorofill-badge-danger">缺失</span>'

    parts: list[str] = [
        '<div class="dorofill-builtin-assets" '
        'style="border:1px solid #f0e4ea;border-radius:8px;overflow:hidden;'
        'background:#fff;padding:4px 0">'
    ]
    for row in rows:
        if row.kind == KIND_CHARACTER:
            label = "当前角色"
            value = escape(row.display_filename)
            status = ""
        elif row.kind == KIND_LORA:
            label = "LoRA"
            value = f"{escape(row.display_filename)} · {badge(row.ready)}"
            status = ""
        else:
            label = "基础模型"
            value = f"{escape(row.display_filename)} · {badge(row.ready)}"
            status = ""
        parts.append(
            '<div class="dorofill-builtin-asset-row" '
            'style="display:flex;gap:12px;align-items:center;'
            'padding:12px 16px;border-bottom:1px solid #f3ecef;'
            'font-size:14px;color:#242027">'
            f'<span style="min-width:5.5em;color:#6f6670;font-weight:700">'
            f"{escape(label)}</span>"
            f'<span style="flex:1">{value}{status}</span>'
            "</div>"
        )
    if parts[-1].endswith("</div>") and "dorofill-builtin-asset-row" in parts[-1]:
        parts[-1] = parts[-1].replace(
            "border-bottom:1px solid #f3ecef;",
            "border-bottom:0;",
            1,
        )
    parts.append("</div>")
    return "".join(parts)
