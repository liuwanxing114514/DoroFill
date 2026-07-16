# Windows 硬件兼容说明

本表区分“逻辑覆盖”和“实体硬件验证”。检测到 GPU、Vulkan loader 或大容量共享内存都不等于 SDXL 可用。

| 平台 / 设备 | 后端 | 状态 | 证据 |
|---|---|---|---|
| Windows 11 23H2/24H2 x64 + RX 9070 XT | ROCm/HIP | 已验证的单一组合 | M5 固定环境连续 20/20；不外推到其他 AMD 卡 |
| NVIDIA | CUDA | 待实体机验证 | mock/表驱动逻辑完成 |
| Intel Arc | XPU | 待实体机验证 | mock/表驱动逻辑完成；优先于 Vulkan |
| AMD（非上述组合） | ROCm/HIP | 待验证 / 可能需配置 | Windows ROCm 设备覆盖不完整 |
| AMD / Intel Vulkan | stable-diffusion.cpp | experimental | 仅枚举与命令构造 mock；未做完整 SDXL 实机测试 |
| Intel 核显 | Vulkan/XPU | 不自动推荐 | 共享内存不视为独立显存 |
| Windows 10 22H2 x64 | CPU 工具兼容；GPU 待验证 | compatible | 微软常规支持已结束提示 |
| 更早 Windows 10 | CPU 工具 | cpu_only | GPU 不支持/未验证 |
| Windows ARM64 | CPU 工具有限支持 | limited | 不承诺 GPU 推理 |
| Windows 7/8 | — | unsupported | 不支持 |

`config/hardware_compatibility.json` 是唯一机器可读确认清单。新增验证必须来自用户脱敏报告、可复现步骤与人工复核，不能根据 vendor/name 猜测为正式支持。
