# DoroFill

AI meme/sticker generation experiment.

Planning notes live under [`docs/`](./docs/); branch and agent session boundaries
are in [`docs/AGENT_BRANCH_CONVENTIONS.md`](./docs/AGENT_BRANCH_CONVENTIONS.md).

## Current Policy

- Do not commit scraped assets, training images, model files, or generated outputs.
- Keep character assets and model/data packages separate from source code.
- Keep the first public branch small and code-focused.

## M0：角色插件骨架

可插拔 `characters/*/character.json` 扫描、校验与 Prompt 纯函数拼装（无 GPU / 无 UI）。

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

导出 JSON Schema：

```bash
python scripts/export_character_schema.py
```

示例：

```python
from pathlib import Path
from dorofill import CharacterRegistry, PromptBuilder

registry = CharacterRegistry()
result = registry.load(Path("characters"))
assert "doro" in registry and "demo_pup" in registry

built = PromptBuilder.build(
    registry.get("doro"),
    user_input="holding a coffee cup",
    emotion="开心",
    action="上班",
)
print(built.positive)
```
