# M1 数据管线验证报告

状态：已完成
日期：2026-07-15（Asia/Shanghai）

## 结论

M1 已完成从冻结数据、caption、训练、LoRA 加载、固定 Prompt 推理到评测记录的完整验证。当前 1000-step 权重证明本机 SDXL LoRA 管线可运行，并已接入可实际试用的本地直推入口；它仍属于流程验证权重，不是最终发布 checkpoint。

本报告只保留可公开的工程参数和汇总结果。训练图片、来源台账、latent 缓存、基础模型、LoRA、生成图片与原始日志均不进入源码仓库。

## 冻结协议

- 验证集：36 张。
- 唯一触发词：`drx_doro`。
- 基础模型：`cagliostrolab/animagine-xl-4.0`。
- 固定 revision：`2b7c1b397761bf5bd3cc42e5b39ec99314a75a96`。
- 训练分辨率：1024，按宽高比分桶。
- LoRA rank/alpha：16/16。
- 训练范围：仅 U-Net。
- U-Net learning rate：`1e-4`。
- Batch size：1；gradient accumulation：4。
- 精度：FP16。
- Steps：1000。
- Seed：`20260714`。
- 环境：PyTorch `2.9.1+rocm7.2.1`、HIP 7.2、RX 9070 XT 约 16 GB。

最终 LoRA 文件大小为 85,433,388 字节，SHA-256：

```text
AF13A902F880034B8CE18F37B92F796F7F874E64F0785135190642912120196A
```

训练完成 1000/1000 并正常保存权重；保存后 `accelerate.end_training()` 出现的 `torch.distributed.is_initialized` 缺失属于 ROCm/accelerate teardown 问题，不影响 checkpoint。

## 固定推理设置

- LoRA weight：0.85。
- 尺寸：1024×1024。
- Sampler：Euler a。
- Steps：28。
- CFG：6.5。
- 基准 Prompt：30 条，使用固定 seed。
- Negative Prompt：`text, watermark, logo, signature, malformed body, extra limbs, missing legs, bad anatomy, blurry, low quality`。

## 冻结评测结果

- Strict pass：8/30（26.7%）。
- Borderline：5/30。
- Fail：17/30。
- Mean weighted score：68.2/100。
- 粉色头发与紫色眼睛：4.83/5。
- 白色四足身体：1.96/5（仅统计可观察身体的图片）。
- Prompt adherence：3.23/5。
- Anatomy：3.30/5。

当前权重已经能生成一部分可用表情图，但主要问题仍是四足身体稳定性、复杂动作、额外主体和身体拟人化。它适合本机试用、产品闭环验证和后续 checkpoint 对照，不满足正式 V1 发布门槛。

## 仓库内可复现入口

- `configs/m1_sdxl_lora_animagine_xl4.toml`：训练参数快照。
- `scripts/prepare_doro_m1_validation.py`：从本地 v1 母集冻结 M1 数据、caption 和 Prompt 基准文件。
- `scripts/check_m1_sdxl_lora_preflight.ps1`：训练环境与数据协议预检。
- `scripts/run_m1_sdxl_lora_train.ps1`：ROCm 训练启动器。
- `scripts/build_m1_eval_grid.py`：固定 Prompt 文件及评测网格生成。
- `scripts/build_m1_model_judge_report.py`：冻结评分报告生成。
- `scripts/run_local_inference.ps1`：复用现有基础模型和 LoRA 的本地直推入口。

这些脚本引用的 `data/` 内容和模型文件需要由维护者在本地准备；脚本不会自动下载数 GB 权重。

## 权重分发与可拔插角色包

LoRA 不提交到普通 Git 历史。正式分发时应作为独立角色包资产，通过可信模型仓库或 Release 提供，并由 `character.json` 声明：

- 基础模型 ID 与固定 revision。
- LoRA 文件名、下载引用、大小和 SHA-256。
- 唯一 trigger、默认 LoRA weight 和基础 Prompt。
- 本地 ComfyUI 工作流与云端后端映射。
- 支持的能力、情绪/动作预设、许可证和非官方/非商业边界。

核心程序继续通过角色目录动态发现配置；安装或移除角色包不应要求修改核心 Python 代码。当前 M1 LoRA 暂时作为本机 Doro 试用包保留，等正式 V1 权重达到发布门槛后再制作可分发角色包。
