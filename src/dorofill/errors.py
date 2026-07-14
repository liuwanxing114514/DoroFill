"""角色包加载 / 校验 / 运行时配置错误。"""


class CharacterPackageError(Exception):
    """单个角色包失败时使用；带可选 ``path`` 便于定位文件。"""

    def __init__(self, message: str, *, path: str | None = None) -> None:
        self.path = path
        super().__init__(message)

    def __str__(self) -> str:
        message = self.args[0] if self.args else ""
        if self.path:
            return f"{message} (path={self.path})"
        return str(message)


class SetupRequired(Exception):
    """本地与云均不可用时抛出，携带可读配置指引（绝不含 API Key）。"""

    def __init__(
        self,
        message: str,
        *,
        steps: tuple[str, ...] = (),
    ) -> None:
        self.steps = steps
        super().__init__(message)

    def guidance(self) -> str:
        parts = [str(self.args[0]) if self.args else "需要完成运行配置"]
        if self.steps:
            numbered = "\n".join(f"{i}. {s}" for i, s in enumerate(self.steps, 1))
            parts.append(numbered)
        return "\n".join(parts)


class ModelAssetError(Exception):
    """模型下载 / 校验 / 导入失败。"""
