# 数据与资产边界

## 可以进入普通 Git

- Python 源码、测试、PowerShell/Python 启动与验收脚本。
- JSON Schema、工作流、可信模型元数据和文档。
- 不含角色素材的通用配置。

## 禁止进入普通 Git

- Animagine XL/SDXL 基础模型、Doro LoRA、任何 `*.safetensors`/checkpoint。
- 72 张训练图、18 张独立测试图、抓图与来源素材。
- 评测图、生成图、latent、NPZ、原始日志、大型 CSV/JSON 日志和压缩包。
- `DoroToolData/`、`data/`、`outputs/` 与用户 ComfyUI 模型目录。

## 权利状态

Doro V1 已获本次 M6 Windows 安装器公开非商业分发批准：`public_noncommercial_distribution / license_cleared=true`。该例外只允许安装器包含固定 SHA 的 Doro LoRA；普通 Git、源码 wheel 和其他分发仍不包含权重。不得使用“官方、正版、授权”等描述。

基础模型的许可证与说明以其 canonical model page 为准；镜像与本项目文档不能替代上游 Model Card。核心代码许可证与所有角色/数据/模型资产分开。

## 本地输出

加字和导出结果写入忽略的 `outputs/`，模型索引与下载临时文件写入忽略的 `DoroToolData/`。校验失败的文件不得进入正式模型目录。发布前运行 `scripts/check_m5_release.py` 检查 Git 跟踪边界。
