# 决策记录

这里记录已经明确做出的产品与技术决定。修改决定时追加新条目，不直接抹掉历史原因。

## 2026-07-14：采用填空式核心交互

决定：主交互为“角色正在____”，情绪和动作通过预设标签补充。

原因：减少 Prompt 学习成本，突出轻量和可传播性。

## 2026-07-14：Doro 版本保持非商业

决定：Doro 项目作为非官方、非商业粉丝实验，不接广告、打赏、付费下载或会员。

原因：控制角色相关权利风险，并保持作品集和技术实验定位。

影响：未来商业化必须使用原创或另行授权的角色包，不与 Doro 资产混合。

## 2026-07-14：取消所有水印

决定：生成预览和导出文件不添加可见或隐藏水印，界面不提供水印开关。

原因：用户明确要求无水印，且项目不采用“付费去水印”商业模式。

## 2026-07-14：角色必须可插拔

决定：角色通过独立目录和 `character.json` 接入，核心代码不硬编码 Doro。

原因：为后续原创角色、角色 DLC 和权利隔离提供基础。

验收：增加测试角色时核心 Python 业务代码零修改。

## 2026-07-14：第一版不以图生视频为完成条件

决定：MVP 优先完成文生图、加字和导出；图生图排在其后，图生视频独立迭代。

原因：先验证角色一致性和用户传播闭环，避免视频模型、显存和 GIF 压缩拖慢上线。

## 2026-07-14：部署保持单进程轻架构

决定：不引入 Celery、Redis、数据库或微服务。第一版优先直接运行 Gradio；需要外部 API 时再接 FastAPI。

原因：当前流量和任务复杂度不需要分布式架构。

## 2026-07-14：不假设 Hugging Face T4 免费

决定：申请 Community GPU Grant，同时准备付费 GPU 自动休眠和本地演示兜底。

原因：GPU 赠款不是部署的确定前提。

## 2026-07-14：本地优先，BYOK 兜底（取代托管 GPU 方案）

决定：不申请或供养常驻 T4。默认检测本地 ComfyUI/本地 GPU；本地不可用时，引导用户配置自己的云 API Key。公开页面只承担界面、配置和项目演示，不承担项目方付费推理。

原因：消除持续 GPU 成本，把项目价值集中在角色包协议、Prompt 编排、后端路由和表情导出，而不是经营推理服务。

影响：上一条中的 Community GPU Grant、付费 GPU 和自动休眠不再是当前实施方案。MVP 必须提供运行环境检测、后端能力判断和配置向导。

## 2026-07-14：程序、基础模型与角色资产分离分发

决定：默认安装包不包含 Animagine XL、SDXL 或视频基础模型。基础模型首次使用时按需下载；角色 LoRA 作为独立角色包安装。Doro、咕嘎等第三方同人角色资产不与核心软件许可证混合。

原因：基础模型通常为数 GB，塞入安装包会导致更新和分发成本过高；角色资产分离也便于许可证和版权边界管理。

## 2026-07-14：模型下载采用可信清单与多源回退

决定：权威元数据来自 Hugging Face 官方模型页；下载顺序为 Hugging Face 官方、HF-Mirror、项目维护的 ModelScope 副本，最后允许手动导入。所有自动下载固定 revision/文件名并校验 SHA-256。

安全边界：HF-Mirror 视为第三方公益镜像，不向其发送 Hugging Face Token。ModelScope 使用独立适配器，不伪装成 `HF_ENDPOINT`。自定义端点仅允许 HTTPS，默认不携带任何已有 Token。

## 2026-07-16：正式 LoRA V1 冻结为 72 张训练图与 18 张独立测试图

决定：不再为了达到早期 100–140 张目标扩大数据范围。V1 使用已正式评分并去重的 72 张训练图，18 张测试图继续保持严格隔离。人形化、服装化和动作化身体结构在 Doro 身份清晰且无严重质量问题时可以接受。

原因：现有 90 个资产已经覆盖标准造型、情绪、动作、场景与道具；继续补量的收益低于引入来源重叠、近重复或质量下降的风险。

## 2026-07-16：正式 LoRA V1 选择 1500-step checkpoint

决定：固定 30 条 Prompt/Seed 的 1000 / 1500 / 2000 steps 对比中，选择 1500-step 最终权重作为 V1 技术候选。

原因：1500-step 在 30 项直接对比中胜出 24 项，在身份稳定、Prompt 响应和构图干扰之间最均衡。2000-step 的身份特征更强，但更容易放大人物、手部和额外主体侵入。

边界：数据和模型仍为 `internal_eval_only`；技术选择不代表已完成公开分发所需的权利审核。

## 2026-07-16：Doro V1 权重保持内部评测状态

决定：M5 仅发布轻量核心程序、配置、文档与校验元数据。Doro V1 LoRA 状态固定为 `internal_eval_only`、`license_cleared=false`，不进入普通 Git、源码安装包或公开资产地址。

原因：技术 checkpoint 已冻结，但角色及底层来源素材的公开分发权利尚未完成审核。技术验收与权利许可必须分开。

## 2026-07-16：批准 Doro V1 随 M6 Windows 安装器公开非商业分发

决定：以 `public_noncommercial_distribution / license_cleared=true` 分发冻结的 1500-step Doro V1 LoRA，仅用于本次非官方、非商业 Windows x64 发布。普通 Git 仍不提交权重。

边界：该批准不代表 Doro 官方授权，也不覆盖 Animagine 基础模型、训练/测试素材或其他角色包。基础模型由用户在确认上游许可证后本地导入或登记。

## 2026-07-16：M6.5 采用事实采集、preflight 与保守推荐分层

决定：硬件枚举不直接产生“支持”结论；候选后端使用统一状态和稳定错误码。未知硬件默认未验证，Vulkan 固定实验性。只有项目实际确认的 RX 9070 XT + ROCm/HIP 组合进入版本化兼容记录。

原因：当前没有 NVIDIA、Intel Arc、Intel 核显 Vulkan、旧 AMD 或 Win10 GPU 实体机，不能用逻辑测试伪造全面兼容结果。安装器默认简体中文，诊断 JSON 只由用户复制且不自动上传。

## 2026-07-18：M2.2 单 LoRA Diffusers 验证通过并冻结默认权重 1.0

决定：在 A1 ROCm + Diffusers BF16 路径上，单 LoRA（Doro V1 1500-step）最小验证正式 `M2.2=PASS`。产品默认 LoRA 权重为 **1.0**；**0.7** 保留为较弱效果档位。调用方可显式传入 `0.0–1.0`。

原因：人工目视确认 w=0.7 已具关键特征、w=1.0 角色一致性更强且无明显过拟合；w=0.0 与 unload 后 recovery 观感一致。自动门禁与显存释放证据见 `logs/m22_amd_diffusers_lora/`（不改写原始报告数值）。

影响：后续业务封装以 Diffusers BF16 + 单 LoRA 为本地推理核心配方；完整 UI / 多 LoRA / 队列不在本决定范围内。正式说明见 `docs/M2_2_ACCEPTANCE_REPORT.md`。

## 2026-07-18：LocalEngine 与 RuntimeMode 正交；默认仍为 Comfy

决定：新增 `LocalEngine`（`comfy` | `diffusers`），与 `RuntimeMode`（`auto` | `local` | `cloud`）分开。默认 `LocalEngine=comfy`，保持现有 LOCAL=ComfyUI 语义。`LocalDiffusersBackend` 经 `GenerationService.set_local_engine` 正式可选接入；切换为事务式（先构造成功再 release/替换）。禁止 Comfy↔Diffusers 静默回退。

原因：用户需要可选的进程内 Diffusers 路径，但不能破坏已发布的 Comfy 默认与「不静默失败」约定。

边界：阶段 A 仅 Service/Router/测试/文档；UI、CLI、配置持久化、character schema、preflight 推荐矩阵另开阶段 B。

## 2026-07-18：M2.4 阶段 B 最小 UI 接入 LocalEngine

决定：设置页增加「本地引擎」选择（ComfyUI 默认 / 本地 Diffusers 实验）。切换走 `apply_local_engine_choice` → `set_local_engine`；失败回滚 Radio 并显示明确错误，不静默换后端。Diffusers 路径仅经 `build_app(diffusers_paths=...)` 注入。Diffusers 模式下生成前校验 LoRA 权重 `0.0–1.0`（不 clamp）。关闭时 `demo.unload` 与 `demo._dorofill_release_local` 指向同一 `release_local` 回调；launcher 在 `close` 前调用该属性。

原因：在不破坏默认 Comfy 与不扩大配置面的前提下，提供可验收的进程内 Diffusers 入口。

边界：无环境变量兜底、无 CLI、无持久化、无文件选择器、无 preflight/schema 变更。

## 2026-07-18：M2.5 生成前必须预览并确认最终 Prompt

决定：用户点击「开始生成」前，必须先通过「预览提示词」得到可编辑的 Final Positive / Final Negative，并以 UI 层 Snapshot 绑定当前表单指纹。生成时通过 `GenerateRequest.prompt_override` 注入当前 Final 文本；存在 override 时禁止再隐式调用 PromptBuilder。关键表单字段（自然语言、角色、情绪、动作、LoRA 权重、seed、尺寸/比例、steps、CFG 等）变化后预览变为 STALE，禁止生成直至重新预览。编辑 Final Prompt 本身不使快照失效。本地 Diffusers 与云端共用同一套预览/覆盖逻辑。

原因：最终发给模型的 positive/negative 此前仅在生成后回显，用户无法在生成前确认或微调实际内容。

边界：不改 DiffusersLoraSession / LocalDiffusersBackend / Router 语义；不自动调用大模型改写；不扩展自然语言转 Animagine tag；不调整 LoRA 默认权重。

## 2026-07-18：M2.6 彻底移除 ComfyUI

决定：DoroFill 正式本地后端仅保留进程内 Diffusers。删除 ComfyUI 产品能力、备用后端、兼容入口、HTTP 客户端、工作流资源、UI 控件与打包依赖。`LocalEngine` 仅保留 `diffusers`；旧配置 `local_engine=comfy` / `comfy_url` / `workflow_path` / `comfy_models_dir` 启动时忽略或迁移为 Diffusers，不因旧字段启动失败。`RuntimeMode` 仍为 AUTO / LOCAL / CLOUD：LOCAL = Diffusers；AUTO = Diffusers → Cloud；禁止任何隐藏 Comfy fallback。

原因：M2.2–M2.5 已验证 Diffusers 为本地主路径；继续保留双本地引擎增加维护面与用户困惑，且与「进程内推理」产品方向冲突。

影响：EXE / 源码启动均不要求 ComfyUI 目录或 `127.0.0.1:8188`。`character.json` 的 `backends.local_comfyui` 本轮仍可读（资产逻辑 ID），新导出不再写出该字段。

## 2026-07-18：桌面端三库 SQLite 配置管理

决定：引入 `resources/builtin.db`（只读）、`%LOCALAPPDATA%/DoroFill/user.db`（持久）、`cache.db`（可重建）。官方角色与 LoRA 匹配规则以 builtin 为运行时主源；用户数据、覆盖、绑定、设置与历史写入 user.db。`character.json` / `.doropack` 仅作构建源、导入导出与分享格式。经 `ConfigResolver` 合并（用户覆盖 > 用户配置 > 内置 > 代码兜底）；覆盖支持 `replace/append/prepend/remove/disable_target`。`PromptBuilder` / Preview / Generate / UI 禁止直连 SQL；Preview 冻结 `CharacterPackage`，Generate 使用 `character_override` + `prompt_override`。用户库损坏进入安全模式，禁止自动删除 `user.db`。标准库 `sqlite3`；WAL + Backup API；`PRAGMA user_version` 防旧版写新库。

原因：未上线阶段可一次切换主数据源，避免 JSON/代码/目录扫描三套竞争配置。

边界：全局 `_PHRASE_MAP` 与 `PROMPT_TAG_PRESENTATION` 暂留代码；模型权重与图片不以 BLOB 入库。
