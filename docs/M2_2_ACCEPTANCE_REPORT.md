# M2.2 单 LoRA 最小验证验收报告

状态：**PASS（已冻结）**

- 日期：2026-07-18
- 环境：`D:\app\envs\dorofill-rocm-721-a1`（PyTorch 2.9.1+rocm7.2.1，Diffusers 0.32.1，peft 0.19.1）
- 设备：AMD Radeon RX 9070 XT（gfx1201）
- 证据目录：`logs/m22_amd_diffusers_lora/`（原始 `report.json` / 五图 PNG 不改动）

## 冻结结论

| 字段 | 值 |
|------|-----|
| `M2.2` | `PASS` |
| `human_vision_pass` | `true` |
| `default_lora_weight` | `1.0` |
| 较弱效果档位 | `0.7`（保留，非默认） |

## 人工目视验收

- **weight=0.7**：已稳定表现 Doro 的关键特征。
- **weight=1.0**：角色一致性更强；未发现不可接受的过拟合、结构扭曲或风格压制。
- **weight=0.0 与 recovery**：观感一致。
- 产品默认 LoRA 权重确定为 **1.0**；**0.7** 保留为较弱效果档位。

## 自动门禁摘要（证据引用，不重写）

详见同目录原始报告，不修改其 stages / 像素指标：

- 报告：`logs/m22_amd_diffusers_lora/report.json`
- 可读摘要：`logs/m22_amd_diffusers_lora/report.md`
- 冻结戳：`logs/m22_amd_diffusers_lora/FREEZE.json`

要点：同进程单次加载基础 pipeline；BF16；seed=42；LoRA 键兼容（1444 keys，UNet）；unload 成功；释放后 allocated 明显回落；无黑图/彩噪/OOM/native crash。

## 边界（本里程碑）

- 未接入完整 UI
- 未支持多 LoRA
- 未做热切换优化 / 队列 / 性能调优
- 未修改驱动、PATH、DLL；未修改 `llm-rocm`

## 后续

进入业务封装：将已验证的 Diffusers BF16 + 单 LoRA 流程封装为最薄业务服务；默认权重 1.0；调用方可显式传入 0.0–1.0。
