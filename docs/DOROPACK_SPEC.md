# `.doropack` 本地角色包协议 v1

`.doropack` 是本地 ZIP，仅安装到 `characters/installed/<character_id>/`，不连接远程角色仓库。根目录必须包含 `manifest.json` 与 `character.json`。

`manifest.json` 必填：`schema_version=1`、`kind=character`、`character_id`、语义化 `version`、`model_dependencies`、`rights.source`、`rights.notice`，以及每个非 manifest 文件的相对路径、字节数和 SHA-256。

角色包禁止内嵌 LoRA、checkpoint 或其他模型权重；禁止绝对路径、盘符路径、`..`、反斜杠路径、符号链接和大小写归一后重复路径。所有文件先完整校验，再写入同根 staging 目录并原子替换。失败时恢复旧版本。同版本重装需要确认，升级允许，降级默认拒绝。用户包不能覆盖内置角色 ID；卸载角色不会删除模型，只提示可能留下无引用模型。

SHA-256 仅表示文件内容完整性，不是发布者身份认证。来源和权利声明由包作者负责，核心程序许可证不覆盖角色资产。
