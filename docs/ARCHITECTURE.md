# M5 架构说明

## 组件边界

`CharacterRegistry` 从 `characters/*/character.json` 发现角色；`PromptBuilder` 只消费角色配置。`GenerationService` 保持单进程、生成锁并发为 1，并通过 `BackendRouter` 选择本地 ComfyUI 或已配置的 BYOK 后端。`EnvironmentProbe` 与 `CapabilityChecker` 联合检查 GPU、ComfyUI、工作流、checkpoint 和 LoRA。

`ModelCatalog` 保存固定 revision、文件名、大小和 SHA；`ModelManager` 复用 M2.5 的下载、校验、导入与索引能力。M5 新增的 `register_existing()` 只校验并登记外部路径，不复制或移动用户已有模型。

`TextOverlay` 与 `LocalHistoryStore` 是独立 CPU 路径，不占用生成锁，负责无水印 PNG、循环 GIF 和会话隔离 ZIP。CPU `--demo-only` 禁用生成，但保留这些功能。

## 数据流

```text
character.json -> Registry -> PromptBuilder
                              |
EnvironmentProbe -> Router -> GenerationService -> ComfyUI / BYOK

上传样图或生成结果 -> TextOverlay -> PNG / GIF / ZIP

可信清单 -> ModelManager -> 校验/登记/导入/下载临时区
                         -> 外部 ComfyUI 路径或 DoroToolData
```

## 分发边界

核心程序、基础模型、角色包三者分离。普通 Git/源码安装包不含权重。Doro V1 元数据可以随程序分发，但 LoRA 本体仍是 `internal_eval_only`。核心代码许可证不得被解释为 Doro 角色、训练数据、LoRA 或基础模型的许可证。

项目不创建常驻 GPU 服务，不引入 Celery、Redis、数据库或新 BYOK 厂商。图生图、视频、ControlNet 与多 LoRA 均不属于 M5。
