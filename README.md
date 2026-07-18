# DoroFill

AI meme/sticker generation experiment（非官方 · 非商业粉丝实验）。

Planning notes live under [`docs/`](./docs/); branch and agent session boundaries
are in [`docs/AGENT_BRANCH_CONVENTIONS.md`](./docs/AGENT_BRANCH_CONVENTIONS.md).

M5 安装与故障处理见 [`docs/INSTALLATION_AND_STARTUP.md`](./docs/INSTALLATION_AND_STARTUP.md)，架构与资产边界见 [`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md) 和 [`docs/DATA_AND_ASSET_BOUNDARIES.md`](./docs/DATA_AND_ASSET_BOUNDARIES.md)。

Doro V1 已批准随 Windows 安装器公开、非商业分发：`public_noncommercial_distribution / license_cleared=true`。普通 Git 仍不包含 LoRA、基础模型、训练/测试/评测图片或生成输出；这不是官方或官方授权产品。

## Windows x64 安装包

M6 提供 `DoroFill.exe`（PyInstaller onedir）和 per-user `DoroFill-Setup.exe`。默认安装到 `%LOCALAPPDATA%\Programs\DoroFill`，支持自定义可写目录，不需要管理员权限。应用运行本地 Gradio 服务，通过 pywebview 内嵌窗口与托盘交互（缺少 WebView2 时回退浏览器）；安装器仅包含批准的 Doro V1 LoRA，不包含 Animagine 基础模型。

M6.5 新增“环境与后端”页：枚举 Windows、内存/磁盘、多 GPU、CUDA/XPU/ROCm 与 Vulkan，按统一状态给出可解释推荐并生成不自动上传的脱敏 JSON。M2.6 起本地生成仅为进程内 Diffusers（不再依赖 ComfyUI）。首次启动不加载基础模型；Vulkan / stable-diffusion.cpp 始终标为实验性。安装向导默认使用简体中文。

构建命令、签名钩子、SmartScreen 说明和验收边界见 [`docs/WINDOWS_RELEASE.md`](./docs/WINDOWS_RELEASE.md)。

## Current Policy

- Do not commit scraped assets, training images, model files, or generated outputs.
- Keep character assets and model/data packages separate from source code.
- Keep the first public branch small and code-focused.

## 快速开始

Windows 轻量安装（只安装程序依赖，不安装 torch/ROCm，不下载模型）：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\install_local.ps1
```

CPU 配置/演示入口（不运行或模拟 SDXL，可上传样图加字并导出）：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start_dorofill.ps1 -DemoOnly
```

本地 Diffusers 入口（需本机 torch + 模型资产）：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start_dorofill.ps1
```

开发安装与测试：

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

若官方 PyPI 过慢或失败，改用镜像（任选其一）：

```bash
# 清华
python -m pip install -e ".[dev]" -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn

# 阿里云
python -m pip install -e ".[dev]" -i https://mirrors.aliyun.com/pypi/simple/ --trusted-host mirrors.aliyun.com

# 中科大
python -m pip install -e ".[dev]" -i https://pypi.mirrors.ustc.edu.cn/simple --trusted-host pypi.mirrors.ustc.edu.cn
```

也可写入用户级配置（永久生效）：

```bash
python -m pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
python -m pip config set global.trusted-host pypi.tuna.tsinghua.edu.cn
```

说明：此处镜像仅用于 **pip 依赖安装**。基础模型 / LoRA 的多源下载见下方 **M2.5**。

## M0：角色插件骨架

可插拔 `characters/*/character.json` 扫描、校验与 Prompt 纯函数拼装。

```bash
python scripts/export_character_schema.py
```

```python
from pathlib import Path
from dorofill import CharacterRegistry, PromptBuilder

registry = CharacterRegistry()
registry.load(Path("characters"))
built = PromptBuilder.build(
    registry.get("doro"),
    user_input="加班赶方案",
    emotion="开心",
    action="上班",
)
print(built.positive)
print(built.explanation)
```

## M2 / M2.6：本地文生图闭环（Diffusers）

DoroFill 自 M2.6 起使用进程内 Diffusers，本地生成不再依赖 ComfyUI。

- Prompt Builder：中文预设映射 + 自由输入标准化为英文片段。
- 本地 Diffusers：BF16 + 单 LoRA；资产就绪检查（checkpoint / config_dir / LoRA）。
- Gradio 两栏：角色、情绪、动作、Seed、比例、高级选项、Prompt Preview；生成本地并发=1。
- 核心生成流程无角色名硬编码；产品内置角色为 Doro，额外角色可通过 `.doropack` 安装。

### 当前开发机：复用冻结 M4 1500-step LoRA 直接推理

不会下载权重。以下单条命令使用现有 ROCm 环境、Animagine XL 4.0 和 1500-step M4 LoRA，
启动单并发本地页面：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_local_inference.ps1
```

浏览器访问 `http://127.0.0.1:7861`。入口自动且只注入一次 `drx_doro`，支持
固定 Seed、宽高、Steps、CFG、Euler a/Euler 和 LoRA weight。每次生成会在
`outputs/direct_inference/<run_id>/` 保存 PNG、`parameters.json` 与
`inference.log`，用于复现和排错。

也可不启动页面，直接生成一张后退出：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\run_local_inference.ps1 -OneShot -Prompt "happy expression, waving, full body, simple white background, 2d anime illustration" -Seed 2026071501
```

### 无 GPU / 验收（mock）

```bash
python -m dorofill --mock-force
# 或
dorofill --mock-force
```

浏览器打开终端提示的本地地址（默认 `http://127.0.0.1:7860`）。切换角色无需重启。

仅 `--mock`：优先真机；本地未就绪或提交失败时回退占位图。

### 本地 Diffusers 手动步骤

1. 安装匹配本机的 PyTorch（CUDA 或 ROCm）。
2. 准备 Diffusers 可用的 SDXL/Animagine 基座（checkpoint + `model_index.json` 配置目录），经启动方注入 `diffusers_paths` 或放入数据根 `models/checkpoints`。
3. 将角色 LoRA 放在角色包目录（`model.lora_path`）或 `models/loras/`。
4. 启动 UI（不要加 `--mock-force`）：

```bash
python -m dorofill
```

5. 设置页确认 Diffusers 资产就绪；选择角色 → 预览提示词 → 生成。无需 API Key，也**不需要** ComfyUI。

## M2.5：运行向导、BYOK 与模型管理

- 运行模式：自动选择 / 本地生成 / 云 API（优先级：可用本地 → 已配置且支持当前角色的云 → 配置向导，不静默失败）。
- 运行检测：GPU/显存提示、Diffusers 资产（checkpoint/LoRA）；CPU 仍可做 Prompt（加字/导出占位说明）。
- BYOK：Hugging Face Inference Providers（MVP 唯一云适配器）；Key 密码框、仅会话内存，可清除；不写文件/DB/日志。
- 角色 `backends.cloud` 必须声明 `provider` + `model` + `lora_reference`；缺少 LoRA 引用时禁用云生成，不退化为无角色普通文生图。
- 可信清单 `config/model_catalog.json`：未填完整 sha256/revision/filename 的资产不进「一键下载」；下载顺序 HF 官方 → HF-Mirror（不带 Token）→ ModelScope 独立适配器 → 手动导入；校验失败不进正式模型目录。

### 无 Key / 无模型文件（可测）

```bash
# 强制 mock：不跑 Diffusers、不调云
python -m dorofill --mock-force

# 真实路由但预期失败并给出配置步骤（无 Diffusers 资产、无 Key）
python -m dorofill
# UI：点「检测运行环境」应看到配置指引；生成应失败并列出步骤，而非空白静默
```

查看清单状态（Animagine 元数据仍不完整；Doro LoRA 只有内部校验元数据且没有远程源，因此一键下载列表为空）：

```bash
python -c "from pathlib import Path; from dorofill.model_manager import ModelCatalog; c=ModelCatalog.load(Path('config/model_catalog.json')); print('downloadable', len(c.downloadable()))"
```

### 有本地 Diffusers

同 M2.6；在 UI 选「自动选择」或「本地生成」，无需 Key。

### 有 BYOK（Hugging Face）

1. 在角色包 `character.json` 的 `backends.cloud` 填写：
   - `"provider": "huggingface"`
   - `"model": "<Inference Providers 可用模型 id>"`
   - `"lora_reference": "<角色 LoRA 引用>"`（必填）
2. 启动本地版：

```bash
python -m dorofill --deployment local
```

3. 设置 → 粘贴 Hugging Face API Key →「保存 Key」→ 模式选「云 API」或「自动选择」（本地不可用时走云）。
4. 结束后点「清除 Key」。公共演示页请用 `--deployment public`（页面会声明 Key 经服务端）。

### 单测

```bash
python -m pytest -q
```

覆盖：Key 不落盘、校验失败不入库、自动路由优先级、Mirror 不发送 HF Token、云端无 LoRA 引用则禁用；以及 M0/M2 既有用例。

## M5：发布与项目包装

- 角色包记录基础模型固定 revision、1500-step LoRA 文件名、85,439,124 bytes、SHA-256、唯一触发词 `drx_doro` 和默认权重 0.85。
- `ModelManager.register_existing()` 可校验并登记已有本地模型路径，不复制文件；错误 SHA 拒绝登记。
- CPU `--demo-only` 入口明确禁用 SDXL，仍支持配置、样图加字与无水印 PNG/GIF/ZIP 导出。
- 发布检查：`python scripts/check_m5_release.py`。
- RX 9070 XT 稳定性测试：`python scripts/run_m5_stability.py`；原始输出只写入被忽略的 `outputs/`。
- 最小发布清单与验收状态见 [`docs/RELEASE_CHECKLIST.md`](./docs/RELEASE_CHECKLIST.md) 和 [`docs/M5_ACCEPTANCE_REPORT.md`](./docs/M5_ACCEPTANCE_REPORT.md)。
