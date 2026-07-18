# 安装、启动与故障处理

DoroFill 自 M2.6 起使用进程内 Diffusers，本地生成不再依赖 ComfyUI。

## 轻量边界

源码安装只包含 Python 程序、角色元数据、Schema 和导出配置，不包含 Animagine XL 4.0、Doro LoRA、训练/测试/评测图片或生成输出。安装脚本不会下载模型，也不会安装或替换 PyTorch/ROCm。M6 Windows 安装器另按 `WINDOWS_RELEASE.md` 包含唯一批准的 Doro LoRA，但仍不包含基础模型。

要求：Windows PowerShell、Python 3.11+。GPU 推理环境（CUDA / ROCm 等）由用户独立维护；**不要求**安装或启动 ComfyUI。

## 安装

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\install_local.ps1
```

脚本在仓库 `.venv` 创建普通 Python 虚拟环境并安装 DoroFill 的轻量依赖。若已有合适环境，可直接运行 `python -m pip install -e .`。不要在已验证的 ROCm 环境中重复安装 torch；本项目依赖列表不包含 torch。

标准 wheel 会内置角色 JSON、可信清单、导出配置与 Schema，因此脱离源码目录仍可启动；wheel 不包含模型或媒体。构建命令：

```powershell
python -m pip wheel . --no-deps --wheel-dir dist
```

## 启动方式

CPU 配置/演示入口（不运行、不模拟 SDXL）：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start_dorofill.ps1 -DemoOnly
```

源码/演示入口默认打开浏览器访问 `http://127.0.0.1:7860`。可检测配置、查看模型资产、上传本地样图、加字并导出 PNG/GIF/ZIP。

Windows 安装版（`DoroFill.exe`）使用 pywebview 内嵌窗口，不再默认弹出系统浏览器；关闭窗口会回到托盘。需要 Edge WebView2 Runtime（Win10/11 通常已具备）。界面主区对齐生成流程；Hugging Face API Key、环境检测与 Diffusers 资产状态在「设置」中。设置页提供自行安装 CUDA / ROCm / Vulkan 的说明，**不会**代为下载这些依赖，也**不会**探测或拉起 ComfyUI。

Windows 安装器默认显示简体中文。启动后打开「设置」→「重新检测」可查看系统、全部 GPU、runtime、资产、推荐原因/风险及脱敏诊断 JSON。首次页面启动本身不会加载 SDXL；某个探测器失败只显示稳定错误码，不阻止 CPU 工具和页面使用。

本地 Diffusers（需本机已装 torch + 模型资产）：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start_dorofill.ps1
```

公共 CPU 配置页部署口径：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start_dorofill.ps1 -DemoOnly -Public
```

公共模式明确提示 API Key 会经过服务端；更推荐用户下载本地版。该命令本身仍只监听本机，是否暴露到公网由部署者的反向代理与网络策略决定。

## 模型与角色包

Doro V1 固定为：Animagine XL 4.0 revision `2b7c1b397761bf5bd3cc42e5b39ec99314a75a96`，1500-step LoRA，85,439,124 bytes，SHA-256 `D7366DABECC111AFF074E44D264D326F9E0B5F3A79198EE93E1399D54E40C1C0`。状态为 `public_noncommercial_distribution / license_cleared=true`，只随批准的 M6 Windows 安装器分发，不提供自动下载源。

将基础模型放在数据根下的 `models/checkpoints`（或经 `diffusers_paths` 注入），LoRA 放在角色包目录或 `models/loras`；程序不复制、不移动用户文件。可信清单 API 可验证并登记已有文件：

```python
from pathlib import Path
from dorofill.model_manager import ModelCatalog, ModelManager

catalog = ModelCatalog.load(Path("config/model_catalog.json"))
manager = ModelManager(Path("DoroToolData"), catalog)
manager.register_existing(
    "doro-lora-v1",
    Path(r"X:\models\loras\doro_m4_v1_rank16_step1500.safetensors"),
)
```

## 启动故障指引

- 缺少模型：界面显示 checkpoint/LoRA 缺失。确认 Diffusers 基座与角色 `model.lora_path`；不要把权重复制到源码或 Git。
- SHA-256 错误：拒绝登记或导入，保留原文件不动。重新确认文件来源；不得通过修改清单哈希绕过校验。
- 无 GPU：使用 `-DemoOnly`、上传样图完成加字导出，或使用角色包明确支持的 BYOK 后端。CPU 不能运行本项目的 SDXL 推理。
- 本地 Diffusers 未就绪：确认已安装匹配的 PyTorch（CUDA/ROCm）、checkpoint/`model_index.json` 与角色 LoRA 文件存在。应用**不会**访问 `127.0.0.1:8188`，也不要求 ComfyUI。
- 桌面窗口打不开：安装/修复 Edge WebView2 Runtime 后重试；启动器会尝试回退到系统浏览器。
- GPU 可见但模型不可用：GPU 检测不是就绪判据；还要同时满足 Diffusers 资产与角色能力映射。
- 云模式不可用：Doro 当前没有公开 `lora_reference`，因此不得退化为无角色普通生成。
- 旧配置含 `comfy_url` / `local_engine=comfy`：启动时忽略或自动迁移为 Diffusers，不应导致启动失败。
