# Windows x64 构建、安装与签名

## 产物与布局

`DoroFill.exe` 使用 PyInstaller onedir、无控制台模式；`DoroFill-Setup.exe` 使用 Inno Setup 6。安装器为 per-user，默认 `%LOCALAPPDATA%\Programs\DoroFill`，允许选择其他可写目录。程序使用“本地 Gradio + pywebview 内嵌窗口 + Windows 托盘”，不安装服务、不设置开机启动。关闭主窗口会隐藏到托盘；从托盘退出才结束进程。若缺少 Edge WebView2 Runtime，会提示并回退到系统浏览器。EXE/安装器/托盘图标使用 `assets/branding/doro-icon.*`（由 `scripts/make_brand_icons.py` 从 chroma 源图生成）。

安装向导通过 Inno Setup `ChineseSimplified.isl` 固定为简体中文并关闭语言选择对话框；任务、启动、卸载保留/删除确认均使用中文。翻译文件固定自 `kira-96/Inno-Setup-Chinese-Simplified-Translation` commit `6da09d23e14443d4cf8f07b1c5fd821bfe459788`，MIT，许可文本随源码保留。中文支持不改变 per-user、非管理员和安全删除边界。

安装根目录包含 `DoroFill.exe`、`_internal/`、`resources/`（含 `branding/`、`config/`、`schemas/`、`setup-guides/`）、`characters/builtin`、`characters/installed`、`models/checkpoints`、`models/loras`、`packages/`、`state/`、`logs/`、`outputs/`。Doro 配置在 builtin，批准的 LoRA 在 `models/loras`；Animagine 基础模型不入包。M2.6 起不打包 ComfyUI、custom_nodes 或工作流 JSON；EXE 不要求 ComfyUI 目录或 `127.0.0.1:8188`。

覆盖升级不删除用户角色、模型、设置、输出和日志。卸载默认保留这些数据；卸载向导只有在用户明确确认后才删除，且脚本使用安装根标记与子路径检查防止越界。安装/卸载/覆盖升级前，安装器通过 `AppMutex` 识别托盘后台进程并自动结束 `DoroFill.exe`（`taskkill /T /F`），避免关窗未退出导致文件占用。

M6.5/M6.6 构建额外复制 `hardware_compatibility.json`、`sdcpp_runtime.json` 与品牌图标，不复制 stable-diffusion.cpp 源码或二进制。发布审计显式拒绝 `sd-cli.exe`、`sd.exe` 与 stable-diffusion.cpp 内容。

## 构建

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build_windows_release.ps1 `
  -LoraPath "E:\dorotool\data\doro\train\m4_v1_training_runs\v1_20260716_r1_frozen_retry2\animagine_xl4_rank16_1500\doro_m4_v1_rank16_step1500.safetensors"
```

脚本使用独立 `.build_venv`，不会修改 ROCm 环境；复制 LoRA 前强制校验 85,439,124 bytes 与固定 SHA。随后执行 PyInstaller、内容审计、Inno Setup，并输出产物大小和 SHA。

M6.5 使用独立 `build/windows/m65/` 与 `release/m65/`，不会覆盖已验收的 M6 EXE/安装器。

可传 `-SignToolPath`、`-Certificate`、`-CertificatePassword` 启用 SignTool；EXE 和安装器签名后立即 `verify /pa /v`。没有证书时产物保持未签名。Windows SmartScreen 可能显示“未知发布者”，用户应只从维护者公布的校验值核对文件。签名证书不应提交仓库。

macOS 不能复用 Windows 产物，需在 Mac 上独立构建、签名并 notarize。

## 模型与资产管理

资产管理区可安装/升级/校验/卸载本地 `.doropack`，并复制导入或登记外部模型、重新校验和移除。外部登记仅取消登记，不删除源文件；被角色引用的模型不能移除。基础模型缺失时按上游权威页确认许可证与固定 revision，再手动导入或登记，程序不自动下载。
