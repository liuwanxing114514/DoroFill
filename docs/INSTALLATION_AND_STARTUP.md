# 安装、启动与故障处理

## 轻量边界

源码安装只包含 Python 程序、角色元数据、工作流、Schema 和导出配置，不包含 Animagine XL 4.0、Doro LoRA、训练/测试/评测图片或生成输出。安装脚本不会下载模型，也不会安装或替换 PyTorch/ROCm。M6 Windows 安装器另按 `WINDOWS_RELEASE.md` 包含唯一批准的 Doro LoRA，但仍不包含基础模型。

要求：Windows PowerShell、Python 3.11+。GPU 推理环境与 ComfyUI 由用户独立维护。

## 安装

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\install_local.ps1
```

脚本在仓库 `.venv` 创建普通 Python 虚拟环境并安装 DoroFill 的轻量依赖。若已有合适环境，可直接运行 `python -m pip install -e .`。不要在已验证的 ROCm 环境中重复安装 torch；本项目依赖列表不包含 torch。

标准 wheel 会内置角色 JSON、可信清单、导出配置、Schema 和工作流，因此脱离源码目录仍可启动；wheel 不包含模型或媒体。构建命令：

```powershell
python -m pip wheel . --no-deps --wheel-dir dist
```

## 启动方式

CPU 配置/演示入口（不运行、不模拟 SDXL）：

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\start_dorofill.ps1 -DemoOnly
```

打开 `http://127.0.0.1:7860`。可检测配置、查看模型清单、上传本地样图、加字并导出 PNG/GIF/ZIP。

Windows 安装器默认显示简体中文。启动后在“环境与后端”点击“重新检测”可查看系统、全部 GPU、runtime、资产、推荐原因/风险及脱敏诊断 JSON。首次页面启动本身不会加载 SDXL；某个探测器失败只显示稳定错误码，不阻止 CPU 工具和页面使用。

本地 ComfyUI：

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

已有 ComfyUI 用户将基础模型放在 `models/checkpoints`，LoRA 放在 `models/loras`；程序通过 ComfyUI 列表复用文件，不复制。可信清单 API 可验证并登记已有文件：

```python
from pathlib import Path
from dorofill.model_manager import ModelCatalog, ModelManager

catalog = ModelCatalog.load(Path("config/model_catalog.json"))
manager = ModelManager(Path("DoroToolData"), catalog)
manager.register_existing("doro-lora-v1", Path(r"X:\ComfyUI\models\loras\doro_m4_v1_rank16_step1500.safetensors"))
```

## 启动故障指引

- 缺少模型：界面显示 checkpoint/LoRA 缺失。启动 ComfyUI 并检查其模型目录；不要把权重复制到源码或 Git。Doro LoRA 当前只能使用经批准的本地内部评测文件。
- SHA-256 错误：拒绝登记或导入，保留原文件不动。重新确认文件来源；不得通过修改清单哈希绕过校验。
- 无 GPU：使用 `-DemoOnly`、上传样图完成加字导出，或使用角色包明确支持的 BYOK 后端。CPU 不能运行本项目的 SDXL 推理。
- ComfyUI 不可用：确认服务已启动、地址默认是 `http://127.0.0.1:8188`、防火墙允许本机访问。远程公共页面通常无法访问用户的 localhost。
- GPU 可见但模型不可用：GPU 检测不是就绪判据；还要同时满足工作流、checkpoint、LoRA 与角色能力映射。
- 云模式不可用：Doro 当前没有公开 `lora_reference`，因此不得退化为无角色普通生成。
