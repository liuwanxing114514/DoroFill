# M5/M6 架构说明

DoroFill 自 M2.6 起使用进程内 Diffusers，本地生成不再依赖 ComfyUI。

## 组件边界

`CharacterRegistry` 从 `characters/*/character.json` 发现角色；`PromptBuilder` 只消费角色配置。`GenerationService` 保持单进程、生成锁并发为 1，并通过 `BackendRouter` 选择本地 Diffusers 或已配置的 BYOK 后端。`EnvironmentProbe` 与 `LocalCapabilityChecker` 联合检查 GPU 与 Diffusers 资产（checkpoint / LoRA），不发起 ComfyUI HTTP。

`ModelCatalog` 保存固定 revision、文件名、大小和 SHA；`ModelManager` 复用 M2.5 的下载、校验、导入与索引能力。M5 新增的 `register_existing()` 只校验并登记外部路径，不复制或移动用户已有模型。

`TextOverlay` 与 `LocalHistoryStore` 是独立 CPU 路径，不占用生成锁，负责无水印 PNG、循环 GIF 和会话隔离 ZIP。CPU `--demo-only` 禁用生成，但保留这些功能。

## 数据流

```text
character.json -> Registry -> PromptBuilder
                              |
EnvironmentProbe -> Router -> GenerationService -> Diffusers / BYOK

上传样图或生成结果 -> TextOverlay -> PNG / GIF / ZIP

可信清单 -> ModelManager -> 校验/登记/导入/下载临时区
                         -> DoroToolData / 用户模型目录
```

## 分发边界

核心程序、基础模型、角色包三者保持许可边界分离。普通 Git/源码安装包不含权重；M6 Windows 安装器是唯一例外，可包含已批准公开非商业分发且固定 SHA 的 Doro V1 LoRA。核心代码许可证不得被解释为 Doro 角色、训练数据、LoRA 或基础模型的许可证。

M6 Windows 入口通过 named mutex 保证单实例，选择本机空闲端口，启动本地 Gradio 后打开系统浏览器并驻留系统托盘。冻结态资源从安装根目录解析，不依赖当前工作目录；异常进入轮转日志并弹出可读错误。

安装根目录包含只读 `characters/builtin` 与用户 `characters/installed` 双根，内置优先。`.doropack` 使用 staging + 原子替换，禁止模型权重、路径穿越、绝对路径、符号链接和重复路径。模型索引写入 `state/`，外部登记文件只取消登记，软件管理副本经确认和根目录包含性校验后才能删除。

项目不创建常驻 GPU 服务，不引入 Celery、Redis 或新 BYOK 厂商。桌面端本地配置使用标准库 SQLite 三库（`resources/builtin.db` 只读、`%LOCALAPPDATA%/DoroFill/user.db` 持久、`cache.db` 可重建）；`PromptBuilder` / Preview / Generate 不直连 SQL。图生图、视频、ControlNet 与多 LoRA 均不属于 M6。打包产物不包含 ComfyUI、custom_nodes 或工作流 JSON；打包前运行 `scripts/build_builtin_db.py`。

## M6.5 硬件与后端分层

`hardware.probe` 只采集事实，WMI、PyTorch、Vulkan 探测各自隔离异常；共享内存不写入独立显存字段，虚拟显示设备保留但不参与推荐。`hardware.preflight` 把事实转换成 `ready / available_unverified / experimental / setup_required / unsupported / failed` 候选，再由纯函数按本地 Diffusers、CUDA、XPU、ROCm、Vulkan、CPU 工具、角色明确 BYOK 的顺序解释推荐。

本地 Diffusers 的就绪同时要求 checkpoint/`model_index.json` 与角色 LoRA 文件存在。CUDA/XPU/ROCm 只在检测阶段做小张量分配，不加载 SDXL。Vulkan 只枚举设备；完整生成只能由用户主动测试，首版不将枚举成功视为可用。

“环境与后端”中的手动选择用于 preflight/实验性测试，不会把未实现或未验证的候选偷偷替换成生产生成路由。生产生成由具备实际适配器的 Diffusers 或现有 BYOK 执行；CPU 工具不运行 SDXL。

诊断报告 schema `1.0` 只包含应用/系统、GPU、runtime、资产、推荐与最近测试；用户名、Key/Token、Prompt、图片/输出名、用户绝对路径、IP/MAC、序列号、Product ID 与稳定标识在序列化边界删除或脱敏，且没有上传代码路径。
