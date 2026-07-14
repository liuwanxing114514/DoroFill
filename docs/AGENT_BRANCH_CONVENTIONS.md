# 分支 / 会话工作约定

最后更新：2026-07-14

本文约定如何用功能分支和独立会话控制范围，避免一次会话跨里程碑乱改。需求与验收以 `MVP_PLAN.md`、`PROJECT_BRIEF.md`、`DECISIONS.md` 为准。

## 1. 原则

- **一里程碑一分支一会话**：每个会话只完成下表中的一条分支目标。
- **先读文档再改代码**：必读 `PROJECT_BRIEF`、`MVP_PLAN`、`DECISIONS`，以及该里程碑点名的专项文档。
- **最小改动**：不做无关重构；README / 文档仅在本里程碑验收需要时更新。
- **合并顺序建议**：`M0` →（微调会话产出角色 LoRA，可并行）→ `M2` → `M2.5` → `M3` → `M5`。
- **不要扩大范围**：发现缺前置里程碑时停下来列阻塞，禁止顺便开做下一块。

## 2. 功能分支一览

| 分支 | 里程碑 | 负责内容 | 明确禁止 |
|------|--------|----------|----------|
| `feat/m0-character-registry` | M0 | Python 骨架、`character.json`、扫描注册、双角色假配置、无 GPU 单测 | Gradio、ComfyUI、BYOK、下载器、加字导出、训练数据 |
| `feat/m1-lora-data` | M1 / 微调侧 | 数据台账、清洗、caption、试训与选 checkpoint（**其他会话**） | 产品 UI、ComfyUI 业务、BYOK、导出 |
| `feat/m2-local-txt2img` | M2 | Prompt Builder、中文映射、ComfyUI、Gradio、单并发 | BYOK、多源下载管理、加字 GIF/ZIP、训 LoRA |
| `feat/m25-runtime-byok-models` | M2.5 | 运行模式、检测向导、一个云适配器、模型清单/校验/导入 | 再堆云厂商、Celery/Redis/DB、训 LoRA |
| `feat/m3-text-export` | M3 | 加字、PNG/GIF/ZIP、本地历史 | 水印、账号云历史、视频、训练 |
| `feat/m5-packaging-docs` | M5（工程） | 轻量启动/安装说明、公开页声明、文档包装 | 把基础模型打进包、覆盖资产许可证、调参选模 |

远程已预创建除实现提交外的空分支（与 `main` 同起点）。实现时：

```bash
git fetch origin
git checkout feat/m0-character-registry   # 换成目标分支
git pull
# …实现并 commit…
# 不要 push，除非维护者明确要求；默认由维护者 push / 开 PR
```

## 3. 全局硬约束（所有会话）

- Doro 版本非商业、无水印；宣传不做「官方 / 正版 / 授权」表述。
- 角色可插拔：核心代码不硬编码角色名；能力由 `character.json` 声明。
- 程序、基础模型、角色包分离分发；不把大模型或 `*.safetensors` 塞进默认安装包或 git。
- API Key 只存当前会话内存，不写文件、数据库或日志。
- **延后项禁止进 MVP 分支**：图生图、图生视频、ControlNet、多角色同框、多 LoRA 混合、用户账号、Celery/Redis/数据库/微服务。
- **默认不提交**：`data/` 图片与台账、抓图产物、模型权重、生成输出（见根目录 `.gitignore`）。
- 不假设项目方托管常驻付费 GPU；本地优先 + BYOK 兜底（见 `DECISIONS.md`、`RUNTIME_AND_MODELS.md`）。

## 4. 工程会话 vs 微调会话

| 类型 | 分支 | 说明 |
|------|------|------|
| 工程 | `feat/m0-*`、`feat/m2-*`、`feat/m25-*`、`feat/m3-*`、`feat/m5-*` | 产品闭环；可假设角色包按 `CHARACTER_PACKAGE_SPEC.md` 接入，真 LoRA 可由微调侧后补 |
| 微调 | `feat/m1-lora-data` | 采图、caption、训练、Model Card；不要改 Gradio / 推理业务主路径，除非加载接口不可避免 |

工程侧可在无真实 LoRA 时用占位配置跑通；微调侧产出放入角色包目录后，工程侧只做协议内接入。

## 5. Codex / Agent 提示词模板

每个新会话建议先贴 **§5.0 通用前置**，再贴对应里程碑提示词。

### 5.0 通用前置

```text
你在仓库 DoroFill 做工程实现。先只读再改代码：
- docs/PROJECT_BRIEF.md
- docs/MVP_PLAN.md
- docs/DECISIONS.md
- docs/CHARACTER_PACKAGE_SPEC.md
- docs/RUNTIME_AND_MODELS.md
- docs/AGENT_BRANCH_CONVENTIONS.md
（本会话不要读/改 data/ 训练素材，除非验收明确要求检查路径占位。）

硬约束见 docs/AGENT_BRANCH_CONVENTIONS.md §3。
本会话范围=当前提示词里的单一里程碑；缺前置则停下说明，不扩大范围。
默认不要 git push；不要 commit data/、*.safetensors、抓图产物。
从约定功能分支继续工作（见该提示词【分支】）。完成后按验收自检，并列出改动路径与如何跑测试。
```

### 5.1 M0 — `feat/m0-character-registry`

```text
【任务】只做 MVP_PLAN.md 的 M0：角色插件骨架。不要做 M1–M5。

【分支】feat/m0-character-registry

【要做】
1. 建立可安装的 Python 项目骨架（如 pyproject.toml + src 包布局）与 tests/。
2. 按 docs/CHARACTER_PACKAGE_SPEC.md 定义 character.json 的数据模型或 JSON Schema。
3. 实现角色目录扫描、配置校验、注册器；坏配置跳过并给出明确错误。
4. 提供 characters/doro 示例配置（可无真实 LoRA，用占位或可选字段）。
5. 再做一个测试角色，证明核心代码零角色硬编码。
6. 角色配置中声明本地/云端后端映射字段；模型路径不写死在 UI（本阶段无 UI）。
7. Prompt 拼接先做成纯函数：角色配置 + 用户输入字段 → 内部 prompt（不调 ComfyUI）。

【验收】两个角色可被发现并生成正确内部 Prompt；损坏的 character.json 被跳过且错误可读；无 GPU 单元测试通过。

【禁止】Gradio、ComfyUI 客户端、BYOK、模型下载、加字导出、任何 data/ 训练相关改动。
```

### 5.2 M1 — `feat/m1-lora-data`（微调会话）

```text
【任务】只做 MVP_PLAN.md 的 M1 / docs/LORA_DATASET_PLAN.md：数据与试训。不要做 Gradio 产品主路径。

【分支】feat/m1-lora-data

【要做】来源台账、30–40 验证集清洗与 caption、Prompt 基准集初稿、第一次 SDXL LoRA 训练与加载验证、问题记录。
【禁止】实现完整 ComfyUI/Gradio 应用、BYOK、导出、开额外工程里程碑。权重与图片按 .gitignore 不进公开 commit，除非维护者另有指示。
```

### 5.3 M2 — `feat/m2-local-txt2img`

```text
【任务】只做 MVP_PLAN.md 的 M2。不要做 M2.5 / M3 / M5 / 微调。

【分支】feat/m2-local-txt2img（基线需含 M0）

【要做】Prompt Builder；中文预设与自由输入标准化；ComfyUI 健康检查/提交/取回与能力检查；Gradio 两栏；Seed/比例/高级选项；生成并发=1；错误不清空输入；切换角色无需重启。

【验收】对齐 MVP_PLAN M2；提供 mock 或无 ComfyUI 时可测路径 + 有 ComfyUI 时的手动步骤。

【禁止】BYOK、多镜像下载管理器、加字 GIF/ZIP、训练数据、第二个云厂商。
```

### 5.4 M2.5 — `feat/m25-runtime-byok-models`

```text
【任务】只做 MVP_PLAN.md 的 M2.5。遵循 RUNTIME_AND_MODELS.md 与 DECISIONS.md。

【分支】feat/m25-runtime-byok-models（基线需含 M2）

【要做】运行模式自动/本地/云；GPU 与 ComfyUI/模型检测；一个 BYOK 适配器（Key 仅会话）；后端能力接口；模型清单、断点续传、SHA-256、手动导入与复用；下载源 HF → HF-Mirror → ModelScope → 手动导入（Mirror 不带 HF Token；ModelScope 独立适配器）。

【验收】对齐 MVP_PLAN M2.5；坏文件校验失败且不进正式模型目录。

【禁止】训 LoRA、堆多个云厂商、Celery/Redis/DB、commit 基础模型。
```

### 5.5 M3 — `feat/m3-text-export`

```text
【任务】只做 MVP_PLAN.md 的 M3。

【分支】feat/m3-text-export

【要做】顶/底文字与三种描边样式；字号位置边距换行；中文字体可用；无水印 PNG、循环 GIF、历史 ZIP；规格配置化；本地历史不落云库。

【验收】对齐 MVP_PLAN M3。

【禁止】水印、付费去水印、账号云历史、视频、训练相关。
```

### 5.6 M5 — `feat/m5-packaging-docs`

```text
【任务】只做 MVP_PLAN.md 的 M5 工程/文档部分。不做调参选 checkpoint。

【分支】feat/m5-packaging-docs

【要做】不含基础模型的轻量启动方式；CPU 公开入口或静态页（演示、BYOK/本地引导、非官方非商业声明）；安装运行架构文档；复用 ComfyUI 模型或引导下载（复用 M2.5，不重写下载栈）；无 GPU 时用手动清单代替假装压测。

【验收】对齐 MVP_PLAN M5 中可对文档/启动验证的条目；无广告打赏支付水印入口。

【禁止】大模型进包进仓、许可证混写、微调实验。
```

## 6. 维护说明

- 修改产品决定时更新 `DECISIONS.md`，不要只改本页口头约定。
- 增删里程碑分支时同步更新本页 §2 与 §5，并在远程创建对应空分支（或归档说明）。
- 预创建的空分支仅作占位；实现提交仍按常规 PR 合入 `main`。
