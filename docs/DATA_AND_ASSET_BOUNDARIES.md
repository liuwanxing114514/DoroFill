# 数据与资产边界

## 可以进入普通 Git

- Python 源码、测试、PowerShell/Python 启动与验收脚本。
- JSON Schema、工作流、可信模型元数据和文档。
- 不含角色素材的通用配置。

## 禁止进入普通 Git 或轻量安装包

- Animagine XL/SDXL 基础模型、Doro LoRA、任何 `*.safetensors`/checkpoint。
- 72 张训练图、18 张独立测试图、抓图与来源素材。
- 评测图、生成图、latent、NPZ、原始日志、大型 CSV/JSON 日志和压缩包。
- `DoroToolData/`、`data/`、`outputs/` 与用户 ComfyUI 模型目录。

## 权利状态

Doro V1 是非官方、非商业内部评测资产：`internal_eval_only / license_cleared=false`。技术训练完成、哈希冻结或测试通过都不等于取得公开分发权。不得使用“官方、正版、授权”等描述。

基础模型的许可证与说明以其 canonical model page 为准；镜像与本项目文档不能替代上游 Model Card。核心代码许可证与所有角色/数据/模型资产分开。

## 本地输出

加字和导出结果写入忽略的 `outputs/`，模型索引与下载临时文件写入忽略的 `DoroToolData/`。校验失败的文件不得进入正式模型目录。发布前运行 `scripts/check_m5_release.py` 检查 Git 跟踪边界。
