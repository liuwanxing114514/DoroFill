"""角色包加载 / 校验错误。"""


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
