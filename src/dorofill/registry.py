"""角色目录扫描、校验与注册。

约定（SPEC §5 / §4）：
- 坏配置跳过，不拖垮整个应用；错误带可读 path。
- 发现逻辑只认目录下的 character.json，不硬编码角色 id。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import ValidationError

from dorofill.errors import CharacterPackageError
from dorofill.models import CharacterPackage

_CONFIG_NAME = "character.json"


@dataclass(slots=True)
class DiscoverResult:
    """一次扫描的结果：成功角色 + 被跳过项的错误列表。"""

    characters: dict[str, CharacterPackage] = field(default_factory=dict)
    errors: list[CharacterPackageError] = field(default_factory=list)

    @property
    def character_ids(self) -> list[str]:
        return sorted(self.characters)


class CharacterRegistry:
    """内存中的角色注册表。

    典型用法::

        registry = CharacterRegistry()
        result = registry.load("characters")
        for err in result.errors:
            log.warning("%s", err)
        prompt = PromptBuilder.build(registry.get("doro"), user_input="...")
    """

    def __init__(self) -> None:
        self._characters: dict[str, CharacterPackage] = {}
        self._errors: list[CharacterPackageError] = []

    @property
    def errors(self) -> tuple[CharacterPackageError, ...]:
        """最近一次 load 产生的错误（不可变快照，避免调用方误改内部状态）。"""
        return tuple(self._errors)

    def ids(self) -> list[str]:
        return sorted(self._characters)

    def list_characters(self) -> list[CharacterPackage]:
        # 按 id 排序，保证 UI / CLI 列表稳定
        return [self._characters[cid] for cid in self.ids()]

    def get(self, character_id: str) -> CharacterPackage:
        package = self._characters.get(character_id)
        if package is not None:
            return package
        known = ", ".join(self.ids()) or "(none)"
        raise KeyError(
            f"unknown character_id={character_id!r}; registered: {known}"
        )

    def register(self, package: CharacterPackage, *, replace: bool = True) -> None:
        """运行期注入角色包（如通用兜底）；默认覆盖同 id。"""
        if not replace and package.id in self._characters:
            return
        self._characters[package.id] = package

    def load_from_snapshot(self, snapshot: object) -> None:
        """Load DTOs from ConfigResolver snapshot (no SQL here).

        ``snapshot`` is ``ResolvedConfigSnapshot`` (duck-typed to avoid cycles).
        """
        characters = getattr(snapshot, "characters", None)
        if not isinstance(characters, dict):
            raise TypeError("snapshot.characters must be a dict")
        self._characters = dict(characters)
        self._errors = []
        generic = getattr(snapshot, "generic", None)
        if generic is not None and hasattr(generic, "id"):
            self._characters[generic.id] = generic

    def __contains__(self, character_id: object) -> bool:
        return isinstance(character_id, str) and character_id in self._characters

    def __len__(self) -> int:
        return len(self._characters)

    @classmethod
    def discover(cls, root: str | Path) -> DiscoverResult:
        """扫描 ``root`` 下一层子目录中的 character.json。

        单包失败只记入 ``errors`` 并继续，保证其余角色仍可用。
        """
        root_path = Path(root)
        result = DiscoverResult()

        if not root_path.is_dir():
            result.errors.append(
                CharacterPackageError(
                    f"characters root is not a directory: {root_path}",
                    path=str(root_path),
                )
            )
            return result

        # 稳定顺序：便于日志对比与重复 id 「保留先发现的」语义可预期
        children = sorted(
            (p for p in root_path.iterdir() if p.is_dir()),
            key=lambda p: p.name.lower(),
        )

        for child in children:
            config_path = child / _CONFIG_NAME
            if not config_path.is_file():
                continue

            try:
                package = cls._load_one(config_path, package_dir=child)
            except CharacterPackageError as err:
                result.errors.append(err)
                continue

            existing = result.characters.get(package.id)
            if existing is not None:
                result.errors.append(
                    CharacterPackageError(
                        f"duplicate character id {package.id!r}; "
                        f"keeping first from {existing.package_dir}, "
                        f"skipping {child}",
                        path=str(config_path),
                    )
                )
                continue

            result.characters[package.id] = package

        return result

    def load(self, root: str | Path) -> DiscoverResult:
        """重新发现 ``root`` 并整体替换本注册表内容。"""
        result = self.discover(root)
        self._characters = dict(result.characters)
        self._errors = list(result.errors)
        return result

    def load_roots(self, roots: list[str | Path]) -> DiscoverResult:
        """Load prioritized roots; earlier roots win duplicate IDs.

        The Windows distribution passes builtin first and user-installed second,
        preventing a local package from shadowing a builtin character.
        """
        merged = DiscoverResult()
        for root in roots:
            current = self.discover(root)
            merged.errors.extend(current.errors)
            for character_id, package in current.characters.items():
                existing = merged.characters.get(character_id)
                if existing is not None:
                    merged.errors.append(
                        CharacterPackageError(
                            f"duplicate character id {character_id!r}; "
                            f"keeping prioritized package from {existing.package_dir}, "
                            f"skipping {package.package_dir}",
                            path=str(Path(package.package_dir or root) / _CONFIG_NAME),
                        )
                    )
                    continue
                merged.characters[character_id] = package
        self._characters = dict(merged.characters)
        self._errors = list(merged.errors)
        return merged

    @staticmethod
    def _load_one(config_path: Path, *, package_dir: Path) -> CharacterPackage:
        try:
            raw_text = config_path.read_text(encoding="utf-8")
        except OSError as exc:
            raise CharacterPackageError(
                f"cannot read character.json: {exc}",
                path=str(config_path),
            ) from exc

        try:
            data = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise CharacterPackageError(
                f"invalid JSON in character.json: {exc.msg} "
                f"(line {exc.lineno}, column {exc.colno})",
                path=str(config_path),
            ) from exc

        if not isinstance(data, dict):
            raise CharacterPackageError(
                "character.json root must be a JSON object",
                path=str(config_path),
            )

        try:
            # resolve 只在成功加载时做一次，失败路径避免多余系统调用
            return CharacterPackage.from_json_dict(
                data, package_dir=str(package_dir.resolve())
            )
        except ValidationError as exc:
            raise CharacterPackageError(
                _format_validation_error(exc),
                path=str(config_path),
            ) from exc


def _format_validation_error(exc: ValidationError) -> str:
    """把 pydantic 错误压成单行可读摘要，便于日志与测试断言。"""
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(x) for x in err.get("loc", ())) or "(root)"
        msg = err.get("msg", "invalid")
        parts.append(f"{loc}: {msg}")
    detail = "; ".join(parts) if parts else str(exc)
    return f"character.json validation failed: {detail}"
