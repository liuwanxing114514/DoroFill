# Doro M4 正式 LoRA V1 报告

状态：技术训练与固定基准评测完成
日期：2026-07-16（Asia/Shanghai）

## 结论

M4 已完成数据冻结、训练 preflight、1000 / 1500 / 2000 steps 三轮训练、90 张固定基准生成、逐项比较与 checkpoint 选择。正式技术候选为 **1500-step** 最终权重。

权利状态保持为 `internal_eval_only`，`license_cleared=false`。技术候选选择不构成公开分发许可，也不构成对 Doro 或底层来源素材的权利授予。

## 冻结数据

- 数据版本：`v1_20260716_r1_frozen`。
- 训练图：72 张；独立测试图：18 张，未参与训练。
- 类别：标准造型 25、情绪 15、动作 20、场景与道具 12。
- 处理图与源图 SHA-256：90/90 验证通过。
- 最短边：不低于 512px。
- 精确重复：0；dHash-256 距离不高于 18 的感知近重复：0。
- 训练/测试来源家族重叠：0。
- Caption 与唯一触发词 `drx_doro` 合规：90/90。
- 训练图 identity、quality、caption 评分完整：72/72。

## 训练协议

- 基础模型：`cagliostrolab/animagine-xl-4.0`。
- 固定 revision：`2b7c1b397761bf5bd3cc42e5b39ec99314a75a96`。
- 本地文件：`D:/app/models/animagine-xl-4.0/animagine-xl-4.0.safetensors/animagine-xl-4.0.safetensors`。
- rank/alpha：16/16；仅训练 U-Net。
- 分辨率：1024，按宽高比分桶。
- Batch size：1；gradient accumulation：4。
- 精度：FP16；优化器：AdamW；U-Net LR：`1e-4`。
- Attention：PyTorch SDPA on ROCm。
- Seed：`20260714`；每 200 steps 保存。
- 环境：Python 3.12.10、PyTorch `2.9.1+rocm7.2.1`、HIP 7.2、RX 9070 XT 约 16GB。

训练共生成 25 个 checkpoint，合计 2,135,978,100 字节，无 OOM、NaN 或训练 Traceback。

| Run | 完成时间 | 最终权重 SHA-256 |
|---:|---|---|
| 1000 | 2026-07-16 01:36 | `4B345AE49720B4AA4E79117B78B7CEBB5CC4537F4D1B4FE4FC5DCA8A58D88A8A` |
| 1500 | 2026-07-16 03:07 | `D7366DABECC111AFF074E44D264D326F9E0B5F3A79198EE93E1399D54E40C1C0` |
| 2000 | 2026-07-16 11:03 | `C6D1B40DA9E9F9A0BA85C4A139CEB5FEB01C142C7813D352D03ED86F16CD9062` |

## 固定评测

- 三个最终 checkpoint 使用相同 30 条 Prompt 和 Seed，共 90 张。
- LoRA weight：0.85；1024×1024；Euler a；28 steps；CFG 6.5。
- 直接比较胜出：1000-step 3/30、1500-step 24/30、2000-step 3/30。

1500-step 结果：

- 身份合格：30/30（100%）。
- 总体 Prompt 合格：25/30（83.3%）。
- 动作/情绪合格：13/15（86.7%）。
- 明显结构错误：2/30（6.7%）。
- 严格可用：21/30（70%）。
- 稳定覆盖至少 5 种情绪和 8 种动作。

该结果达到数据计划中的身份、动作/情绪和明显结构错误数值门槛。严格可用率较低的主要原因是困难构图中的额外人物、手部、重复 Doro 和动作归属错误。

## 已知限制

- 后视角仍不可靠。
- 做饭、拿铲子等需要道具与主体精确绑定的动作仍会失败。
- 人手、旁人和额外 Doro 可能侵入构图。
- 2000-step 会进一步强化粉色头发和紫色眼睛，但也更容易放大上述干扰。
- 人形化、服装化身体在身份清晰时按当前数据决定接受；这不等于所有拟人结构都具有同等可用性。

## M4 验收与交接

M4 技术验收完成：训练可复现，固定基准已评测，正式 checkpoint 已选择，失败案例和限制已记录。进入 M5 时不得把基础模型、训练图、测试图、生成图、latent、NPZ、日志或 LoRA 权重提交到普通 Git。

当前仅允许内部评测。任何公开上传、再分发、商业化或迁移到其他发布渠道，都必须先完成独立权利审核并取得明确许可。
