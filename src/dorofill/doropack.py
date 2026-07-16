"""Secure local .doropack character package installation."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from dorofill.models import CharacterPackage

_ID = re.compile(r"^[a-z0-9_-]+$")
_MODEL_SUFFIXES = {".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".onnx"}


class DoroPackError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class PackageInfo:
    character_id: str
    version: str
    path: Path


def _safe_member(name: str) -> PurePosixPath:
    if "\\" in name:
        raise DoroPackError(f"backslash path is forbidden: {name}")
    path = PurePosixPath(name)
    if path.is_absolute() or not path.parts or any(p in ("", ".", "..") for p in path.parts):
        raise DoroPackError(f"unsafe package path: {name}")
    if len(path.parts[0]) == 2 and path.parts[0][1] == ":":
        raise DoroPackError(f"absolute drive path is forbidden: {name}")
    if path.suffix.lower() in _MODEL_SUFFIXES:
        raise DoroPackError(f"model weights are forbidden in .doropack: {name}")
    return path


def _read_manifest(zf: zipfile.ZipFile) -> dict:
    try:
        raw = zf.read("manifest.json")
    except KeyError as exc:
        raise DoroPackError("manifest.json is required") from exc
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DoroPackError(f"invalid manifest.json: {exc}") from exc
    if not isinstance(value, dict):
        raise DoroPackError("manifest.json must be an object")
    return value


class DoroPackManager:
    def __init__(self, installed_root: Path, *, builtin_ids: set[str] | None = None) -> None:
        self.installed_root = Path(installed_root).resolve()
        self.installed_root.mkdir(parents=True, exist_ok=True)
        self.builtin_ids = set(builtin_ids or ())

    def inspect(self, package: Path) -> tuple[dict, dict[str, bytes]]:
        package = Path(package)
        if not package.is_file():
            raise DoroPackError(f"package not found: {package}")
        files: dict[str, bytes] = {}
        normalized: set[str] = set()
        with zipfile.ZipFile(package) as zf:
            for info in zf.infolist():
                safe = _safe_member(info.filename)
                key = safe.as_posix().casefold()
                if key in normalized:
                    raise DoroPackError(f"duplicate package path: {info.filename}")
                normalized.add(key)
                mode = info.external_attr >> 16
                if stat.S_ISLNK(mode):
                    raise DoroPackError(f"symbolic links are forbidden: {info.filename}")
                if info.is_dir():
                    continue
                files[safe.as_posix()] = zf.read(info)
            manifest = _read_manifest(zf)

        if manifest.get("schema_version") != 1 or manifest.get("kind") != "character":
            raise DoroPackError("unsupported manifest schema or kind")
        character_id = str(manifest.get("character_id", ""))
        version = str(manifest.get("version", ""))
        if not _ID.fullmatch(character_id) or not version:
            raise DoroPackError("manifest requires a valid character_id and version")
        if not re.fullmatch(r"0|[1-9]\d*(?:\.(?:0|[1-9]\d*)){2}(?:[-+][0-9A-Za-z.-]+)?", version):
            raise DoroPackError("manifest.version must be semantic versioning")
        if not isinstance(manifest.get("model_dependencies"), list):
            raise DoroPackError("manifest.model_dependencies must be a list")
        rights = manifest.get("rights")
        if not isinstance(rights, dict) or not str(rights.get("source", "")).strip() or not str(rights.get("notice", "")).strip():
            raise DoroPackError("manifest.rights requires source and notice")
        declared = manifest.get("files")
        if not isinstance(declared, list):
            raise DoroPackError("manifest.files must be a list")
        expected_names = {"manifest.json"}
        for item in declared:
            if not isinstance(item, dict):
                raise DoroPackError("manifest.files entries must be objects")
            name = _safe_member(str(item.get("path", ""))).as_posix()
            expected_names.add(name)
            data = files.get(name)
            if data is None:
                raise DoroPackError(f"declared file missing: {name}")
            if len(data) != item.get("size"):
                raise DoroPackError(f"size mismatch: {name}")
            digest = hashlib.sha256(data).hexdigest()
            if digest.lower() != str(item.get("sha256", "")).lower():
                raise DoroPackError(f"SHA-256 mismatch: {name}")
        if set(files) != expected_names:
            extra = sorted(set(files) - expected_names)
            raise DoroPackError(f"undeclared package files: {extra}")
        if "character.json" not in files:
            raise DoroPackError("character.json is required")
        raw_character = json.loads(files["character.json"].decode("utf-8"))
        parsed = CharacterPackage.from_json_dict(raw_character)
        if parsed.id != character_id:
            raise DoroPackError("manifest character_id does not match character.json")
        return manifest, files

    def install(self, package: Path, *, confirm_reinstall: bool = False) -> PackageInfo:
        manifest, files = self.inspect(package)
        character_id = manifest["character_id"]
        version = manifest["version"]
        if character_id in self.builtin_ids:
            raise DoroPackError(f"cannot overwrite builtin character: {character_id}")
        destination = (self.installed_root / character_id).resolve()
        destination.relative_to(self.installed_root)
        current_version = None
        if destination.is_dir():
            marker = destination / ".doropack.json"
            if marker.is_file():
                current_version = json.loads(marker.read_text(encoding="utf-8")).get("version")
            if current_version == version and not confirm_reinstall:
                raise DoroPackError("same-version reinstall requires explicit confirmation")
            if current_version and _version_key(version) < _version_key(str(current_version)):
                raise DoroPackError(f"downgrade rejected: {current_version} -> {version}")

        stage = Path(tempfile.mkdtemp(prefix=f".{character_id}-", dir=self.installed_root))
        backup = self.installed_root / f".{character_id}.backup"
        try:
            for name, data in files.items():
                if name == "manifest.json":
                    continue
                target = stage / PurePosixPath(name)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            (stage / ".doropack.json").write_text(
                json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            if backup.exists():
                shutil.rmtree(backup)
            if destination.exists():
                os.replace(destination, backup)
            try:
                os.replace(stage, destination)
            except Exception:
                if backup.exists() and not destination.exists():
                    os.replace(backup, destination)
                raise
            if backup.exists():
                shutil.rmtree(backup)
            return PackageInfo(character_id, version, destination)
        finally:
            if stage.exists():
                shutil.rmtree(stage, ignore_errors=True)

    def revalidate(self, character_id: str) -> PackageInfo:
        root = self._user_destination(character_id)
        marker = root / ".doropack.json"
        if not marker.is_file():
            raise DoroPackError("installed package marker missing")
        manifest = json.loads(marker.read_text(encoding="utf-8"))
        for item in manifest.get("files", []):
            path = root / _safe_member(item["path"])
            if not path.is_file() or path.stat().st_size != item["size"]:
                raise DoroPackError(f"installed file missing or wrong size: {item['path']}")
            if hashlib.sha256(path.read_bytes()).hexdigest() != item["sha256"].lower():
                raise DoroPackError(f"installed SHA-256 mismatch: {item['path']}")
        return PackageInfo(character_id, str(manifest["version"]), root)

    def uninstall(self, character_id: str) -> None:
        if character_id in self.builtin_ids:
            raise DoroPackError("builtin characters are read-only and cannot be uninstalled")
        target = self._user_destination(character_id)
        if not target.is_dir():
            raise DoroPackError(f"character is not installed: {character_id}")
        shutil.rmtree(target)

    def _user_destination(self, character_id: str) -> Path:
        if not _ID.fullmatch(character_id):
            raise DoroPackError("invalid character id")
        target = (self.installed_root / character_id).resolve()
        target.relative_to(self.installed_root)
        return target


def _version_key(value: str) -> tuple[int | str, ...]:
    return tuple(int(p) if p.isdigit() else p.lower() for p in re.split(r"[.-]", value))
