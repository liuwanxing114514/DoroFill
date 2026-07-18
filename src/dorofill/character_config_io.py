"""角色配置 character.json 的导入 / 导出（不含权重文件）。"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

from dorofill.models import CharacterPackage

_ID = re.compile(r"^[a-z0-9_-]+$")

CONFIG_HELP = (
    "配置含：角色名、trigger、情绪/动作、Prompt、默认参数、LoRA/基座声明；不含权重文件。"
    "内置 Doro 也可导出。导入写入 characters/installed/<ID>/character.json；"
    "导出到 exports/character-configs/。"
    "权重放到 models/loras 与 models/checkpoints（供 Diffusers 本地生成）。"
)


class CharacterConfigError(ValueError):
    pass


def import_character_config(
    source: Path,
    installed_root: Path,
    *,
    builtin_ids: set[str],
    overwrite: bool = False,
) -> Path:
    """校验并写入 ``installed_root/<id>/character.json``。"""
    source = Path(source)
    if not source.is_file():
        raise CharacterConfigError(f"找不到配置文件：{source}")
    try:
        raw = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CharacterConfigError(f"无法读取 JSON：{exc}") from exc
    if not isinstance(raw, dict):
        raise CharacterConfigError("配置必须是 JSON 对象")

    try:
        package = CharacterPackage.from_json_dict(raw, package_dir=None)
    except Exception as exc:  # noqa: BLE001 — pydantic / 校验错误转成可读信息
        raise CharacterConfigError(f"配置校验失败：{exc}") from exc

    character_id = package.id
    if not _ID.fullmatch(character_id):
        raise CharacterConfigError(f"非法角色 ID：{character_id}")
    if character_id in builtin_ids:
        raise CharacterConfigError(f"不能覆盖内置角色：{character_id}")

    installed_root = Path(installed_root).resolve()
    installed_root.mkdir(parents=True, exist_ok=True)
    destination_dir = (installed_root / character_id).resolve()
    destination_dir.relative_to(installed_root)
    destination = destination_dir / "character.json"
    if destination.is_file() and not overwrite:
        raise CharacterConfigError(
            f"角色 {character_id} 已存在；勾选「确认覆盖」后再导入"
        )

    destination_dir.mkdir(parents=True, exist_ok=True)
    # 规范化写出，去掉运行期字段与废弃 Comfy 后端块
    payload = package.model_dump(mode="json", exclude={"package_dir"}, exclude_none=False)
    payload = _strip_legacy_comfy_backend(payload)
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination


def _strip_legacy_comfy_backend(payload: dict) -> dict:
    """M2.6+: new writes omit backends.local_comfyui."""
    backends = payload.get("backends")
    if isinstance(backends, dict) and "local_comfyui" in backends:
        backends = dict(backends)
        backends.pop("local_comfyui", None)
        payload = dict(payload)
        payload["backends"] = backends
    return payload


def export_character_config(
    package: CharacterPackage,
    export_root: Path,
) -> Path:
    """导出为 ``export_root/<id>.character.json`` 并返回路径。"""
    export_root = Path(export_root)
    export_root.mkdir(parents=True, exist_ok=True)
    dest = export_root / f"{package.id}.character.json"
    package_dir = package.package_dir
    if package_dir:
        src = Path(package_dir) / "character.json"
        if src.is_file():
            try:
                raw = json.loads(src.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                shutil.copy2(src, dest)
                return dest
            if isinstance(raw, dict):
                raw = _strip_legacy_comfy_backend(raw)
                dest.write_text(
                    json.dumps(raw, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                return dest
            shutil.copy2(src, dest)
            return dest
    payload = package.model_dump(mode="json", exclude={"package_dir"}, exclude_none=False)
    payload = _strip_legacy_comfy_backend(payload)
    dest.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return dest


def uninstall_character_config(
    character_id: str,
    installed_root: Path,
    *,
    builtin_ids: set[str],
) -> None:
    character_id = character_id.strip()
    if not character_id:
        raise CharacterConfigError("请选择角色")
    if character_id in builtin_ids:
        raise CharacterConfigError("内置角色不能删除")
    installed_root = Path(installed_root).resolve()
    target = (installed_root / character_id).resolve()
    try:
        target.relative_to(installed_root)
    except ValueError as exc:
        raise CharacterConfigError("非法角色路径") from exc
    if not target.is_dir():
        raise CharacterConfigError(f"未找到用户配置：{character_id}")
    shutil.rmtree(target)
