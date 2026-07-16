# M6.5 Windows 硬件与后端路由验收报告

状态：逻辑实现完成，待用户反馈/实体硬件验证。Vulkan 保持实验性。

## 已完成

- Windows build/架构/支持等级、安装目录可写性、内存、模型盘空间事实采集。
- WMI 多 GPU 枚举，独立显存与共享内存分离，虚拟显示设备保留但不推荐；探测异常隔离并返回稳定错误码。
- ComfyUI、CUDA、XPU、ROCm/HIP、Vulkan 与资产 preflight；torch 只做小张量分配，不在检测时加载 SDXL。
- 七类统一候选、六种状态、解释性推荐、风险、配置步骤、限制、手动测试与最近成功的非永久权重。
- “环境与后端”UI、可复制且不自动上传的脱敏 JSON、日志目录入口。
- `local_sdcpp_vulkan` 固定上游 commit/许可证；没有可信预编译包时记录从源码独立构建，参数数组支持中文/空格路径，不做 GGUF 转换。
- 安装向导默认简体中文；发布脚本携带兼容元数据并禁止 Vulkan 二进制进入发布内容。

## 自动验收

- 全量 pytest：91 passed。
- Gradio CPU/演示页面构建：通过。
- 表驱动覆盖 Win11、Win10 22H2、旧 Win10、Win7/8、ARM64、无 GPU、AMD 有/无 HIP、NVIDIA 有/无 CUDA、Intel Arc 有/无 XPU、Intel 核显、虚拟设备、外部 ComfyUI 优先、Vulkan 无 loader/无设备/AMD/Intel/失败/超时、BYOK 无 LoRA、CPU 回退、推荐优先级、共享内存不排序、最近成功仅在仍可用时加权、诊断脱敏及中文/空格 sd-cli 参数数组。

## 真实硬件边界

当前没有旧 AMD、Intel Arc、Intel 核显 Vulkan、NVIDIA 或 Win10 GPU 测试机，未声称全面支持。只有 RX 9070 XT + 固定 ROCm/HIP 环境引用 M5 20 次稳定性结果；其余设备保持待验证。外部 ComfyUI 与本地 runtime 的逻辑 preflight 不能代替完整生成实体机测试。

## 发布验收

- M6.5 独立 stage 内容审计：通过，3,585 files；只有批准的 Doro LoRA，未包含基础模型、Vulkan 二进制、图片或日志。
- `DoroFill.exe`：20,279,262 bytes；SHA-256 `E783528BDCF16066C050DBE603D7B4EE1FB15F4CC463AA4E2EEB89BAC8411FD9`；未签名。
- 默认简体中文 `DoroFill-Setup.exe`：138,492,691 bytes；SHA-256 `030FD333F99F062E590B01E1BFCBDDE3129BAB858F7510E3BAD9163C7FEF14AE`；未签名。
- 冻结 stage 启动：本地 HTTP 200；`--diagnostic` 启动通过。
- 最终哈希对应安装器闭环：静默自定义目录安装 exit 0；已安装 `DoroFill.exe` SHA-256 与 stage 一致；本地 HTTP 200（181,391 bytes）；静默卸载 exit 0。
- 无签名证书，因此仍预计出现 SmartScreen“未知发布者”。干净 Win10/11 VM、交互式中文页面、覆盖升级与 SmartScreen 显示仍需人工验证。
