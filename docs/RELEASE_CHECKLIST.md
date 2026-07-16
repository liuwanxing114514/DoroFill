# M5 最小发布检查清单

> 本表记录 M5 当时的历史验收状态；M6 改变了 Doro LoRA 的安装器分发决定，当前发布以 `M6_ACCEPTANCE_REPORT.md` 和 `WINDOWS_RELEASE.md` 为准。

- [x] 当前分支为 `feat/m5-packaging-docs`，工作树中没有意外资产。
- [x] `python scripts/check_m5_release.py` 通过；普通 Git 无权重、图片、NPZ、压缩包或大型日志。
- [x] `character.json` 固定基础模型 revision、LoRA 文件名/大小/SHA、trigger、0.85 权重、Euler a/28/CFG 6.5。
- [x] Doro 状态为 `internal_eval_only / license_cleared=false`，无公开远程下载地址。
- [x] 轻量 wheel 可独立解析内置配置，`-DemoOnly` UI 构建成功且生成按钮禁用；CPU 页面明确“不运行或模拟 SDXL”。
- [x] CPU 样图 smoke 的顶部/底部加字与 PNG/GIF/ZIP 导出成功且无水印。
- [x] 缺模型、错误 SHA、无 GPU、ComfyUI 不可用均给出明确指引。
- [x] 本地 ComfyUI 能复用已有模型；云模式不要求下载基础模型。
- [x] 无广告、打赏、支付、会员、水印或误导性的权利表述。
- [x] 无新 BYOK 厂商、常驻 GPU 服务、Celery、Redis、数据库或后续功能。
- [x] RX 9070 XT 20 次串行测试成功 20/20，无 OOM、无持续显存增长。
- [x] README、安装、运行模型、角色包、数据边界、架构和 M5 验收报告相互一致。
