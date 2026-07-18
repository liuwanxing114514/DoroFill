# 运行方式与模型分发

最后更新：2026-07-18

DoroFill 自 M2.6 起使用进程内 Diffusers，本地生成不再依赖 ComfyUI。

## 1. 当前架构决定

项目采用“本地优先 + 用户自带 Key（BYOK）兜底”：

1. 优先检测本地 Diffusers 资产、GPU、显存。
2. 本地条件满足时直接进程内生成，不要求 API Key。
3. 本地不可用时引导选择云提供商并填写自己的 Key。
4. CPU 环境仍可使用 Prompt、加字、格式转换、GIF 和 ZIP 导出。
5. 项目方不运行常驻付费 GPU；公开页面仅承担轻量界面、配置和安装引导。

基础路由：

```python
if local_backend.is_healthy() and local_backend.supports(character, task):
    return local_backend.generate(request)
if cloud_credentials and cloud_backend.supports(character, task):
    return cloud_backend.generate(request)
raise SetupRequired(missing_requirements)
```

不能仅根据显存决定路由；还必须检查后端、checkpoint、LoRA 和任务类型是否匹配。

### RuntimeMode 与 LocalEngine

| 概念 | 含义 | 取值 |
|---|---|---|
| **RuntimeMode** | 本地 / 云**路由偏好** | `auto` / `local` / `cloud` |
| **LocalEngine** | Router `local` 槽位的**本地实现** | 仅 `diffusers`（M2.6+） |

约束：

- LOCAL = Diffusers；AUTO = Diffusers → Cloud；LOCAL 失败不走云。
- 禁止任何 Comfy / 隐藏本地 fallback。
- 旧配置 `local_engine=comfy` 启动时迁移为 `diffusers` 并写 migration 日志。
- Diffusers 路径经 `build_app(diffusers_paths=...)` / `GenerationService` 注入；缺少 paths 时仍可启动，本地显示未就绪。
- 关闭时 `release_local`（unload 与 launcher 共用同一幂等回调）。

## 2. MVP 后端

### 本地：Diffusers BF16 + 单 LoRA（唯一本地引擎）

- 代码：`dorofill.inference.DiffusersLoraSession` + `LocalDiffusersBackend`；经 `LocalEngine.DIFFUSERS` 接入 `GenerationService` / Router（已接 UI）。
- 配方：SDXL `from_single_file`、固定 `bfloat16`、设备默认 `cuda:0`、同进程复用 pipeline、单 LoRA。
- 产品默认 LoRA 权重：**1.0**（调用方显式范围 `0.0–1.0`；`0.7` 为较弱可选档位）。
- 角色包 `characters/doro/character.json` 的 `model.default_weight` 与此对齐为 `1.0`。
- 验收与冻结：`docs/M2_2_ACCEPTANCE_REPORT.md`。

### 云端：BYOK

- MVP 先实现一个适配器，优先考虑 Hugging Face Inference Providers。
- 如果统一接口不能加载指定角色 LoRA，再增加 fal.ai 或 Replicate 专用适配器。
- 每个角色包必须明确声明各后端的模型/LoRA 映射；不能假设所有云提供商都支持自定义 LoRA。
- 云端价格、额度和模型可用性由提供商决定，界面不得承诺免费。

## 3. 运行模式 UI

```text
生成方式：[自动选择（推荐） / 本地生成 / 云 API]

本地生成 = 进程内 Diffusers
自动模式 = Diffusers → 云 API

云 API
  提供商：[Hugging Face / 后续适配器]
  API Key：[••••••••••]
  [验证 Key] [清除 Key]
```

`RuntimeMode` 表示自动 / 本地 / 云偏好。自动模式优先级：本地 Diffusers 可用 → 已配置且支持当前角色的云后端 → 配置向导。

保守硬件提示：

| 显存 | 图片生成建议 | 视频建议 |
|---:|---|---|
| 无独显 | 使用云 API | 使用云 API |
| 8 GB | 低显存/较低分辨率，可尝试 | 默认关闭 |
| 12 GB | SDXL + LoRA 可用 | 仅提示实验性 |
| 16 GB | 图片本地优先 | 可尝试轻量视频工作流 |
| 24 GB+ | 图片本地优先 | 更适合本地视频 |

AMD、NVIDIA 和不同操作系统的实际兼容性不同，检测结果必须允许用户手动覆盖。

## 4. 安装包与模型体积

- 默认安装包只包含程序、Schema、字体/导出资源和示例配置。
- Animagine XL/SDXL 完整 checkpoint 通常为数 GB，不进入默认安装包。
- 角色 LoRA 通常约几十到数百 MB，作为独立角色包安装。
- 视频模型为数 GB 或更大，只在用户启用视频功能时下载。
- 选择云端模式的用户不需要下载本地基础模型。

推荐数据目录：

```text
DoroToolData/
├─ models/
│  ├─ checkpoints/
│  ├─ loras/
│  └─ video/
├─ characters/
└─ downloads/
```

可扫描用户 `models/checkpoints`、`models/loras` 等目录，避免复制模型。额外路径通过配置声明，不移动或删除用户已有文件。

## 5. 第一版推荐模型

图片默认基座：

- 模型：Animagine XL 4.0。
- 权威页：`https://huggingface.co/cagliostrolab/animagine-xl-4.0`。
- 用途：动漫/卡通角色图片和表情图 LoRA 基座。
- 角色 LoRA 必须记录训练时使用的确切基座和 revision，不能与不兼容 checkpoint 混用。

通用基线：

- 模型：SDXL Base 1.0。
- 权威页：`https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0`。
- 用途：训练/推理对照，不与 Animagine 同时作为用户必装项。

视频实验：

- 模型：LTX-Video 官方发布。
- 权威页：`https://huggingface.co/Lightricks/LTX-Video`。
- 不进入 MVP 默认安装和自动下载清单。

## 6. 下载源与优先级

### Hugging Face 官方

- 地址：`https://huggingface.co`。
- 角色：权威元数据、许可证、模型说明和首选文件源。
- 私有/受限仓库 Token 只允许发送到官方域名。

### HF-Mirror

- 地址：`https://hf-mirror.com`。
- 角色：第三方公益 HF 兼容镜像，用于中国大陆网络回退。
- 标记为非官方，不发送 Hugging Face Token。
- 下载结果必须与清单中的 SHA-256 和文件大小一致。

### ModelScope 魔搭

- 地址：`https://modelscope.cn`。
- 角色：项目主动维护的国内副本。
- 使用 ModelScope SDK/适配器；它不是 `HF_ENDPOINT`。
- 只有清单提供了对应 `model_id`、revision 和文件名时才能使用。

### OpenCSG（后续可选）

- 地址：`https://opencsg.com`。
- 作为后续独立模型仓库适配器，不进入 MVP 必做范围。

自动下载顺序：Hugging Face 官方 → HF-Mirror → 项目维护的 ModelScope 副本 → 手动导入。切换来源前复用临时文件和断点信息。

## 7. 可信模型清单

应用不让普通用户在仓库文件列表中自行猜选文件。每个资产必须进入可信清单：

```json
{
  "id": "animagine-xl-4",
  "kind": "checkpoint",
  "license": "openrail++",
  "canonical_url": "https://huggingface.co/cagliostrolab/animagine-xl-4.0",
  "required_space_bytes": 8000000000,
  "sources": [
    {
      "adapter": "huggingface",
      "endpoint": "https://huggingface.co",
      "repo_id": "cagliostrolab/animagine-xl-4.0",
      "revision": "REPLACE_WITH_PINNED_COMMIT",
      "filename": "REPLACE_WITH_VERIFIED_FILENAME"
    },
    {
      "adapter": "huggingface",
      "endpoint": "https://hf-mirror.com",
      "repo_id": "cagliostrolab/animagine-xl-4.0",
      "revision": "REPLACE_WITH_PINNED_COMMIT",
      "filename": "REPLACE_WITH_VERIFIED_FILENAME",
      "allow_token": false
    },
    {
      "adapter": "modelscope",
      "model_id": "REPLACE_WITH_OWNED_MIRROR_ID",
      "revision": "REPLACE_WITH_PINNED_REVISION",
      "filename": "REPLACE_WITH_VERIFIED_FILENAME"
    }
  ],
  "sha256": "REPLACE_WITH_VERIFIED_SHA256"
}
```

占位值必须在开发时从选定文件实测填写，未填写完整的资产不得出现在“一键下载”中。

下载流程：检查空间 → 下载到临时文件 → 支持续传 → 校验大小和 SHA-256 → 原子移动到正式目录 → 更新本地索引。失败文件不得被工作流加载。

## 8. API Key 与下载安全

- Key 输入框使用密码模式，只存于当前会话内存。
- 不写入配置文件、数据库、日志、异常堆栈或分析服务。
- 提供“清除 Key”，退出时清理会话状态。
- 公共 Gradio 的 Python 回调运行在服务器，必须明确告知 Key 会经过该服务端；不能宣传“Key 永不离开设备”。
- 本地版直接调用云提供商时，Key 留在用户设备，是隐私推荐方案。
- 自定义模型端点仅允许 HTTPS，默认不携带任何 Token。
- 模型许可证和版权说明来自 canonical URL；镜像不能替代权威 Model Card。

## 9. 当前开发机基线

已确认的开发环境：RX 9070 XT（约 16 GB 显存）、Ryzen 7 7700、48 GB 内存；现有 PyTorch ROCm 环境能完成 FP16 GPU backward 基础测试。图片 LoRA 训练和本地图片推理具备试验条件。

Windows 原生 ROCm 训练兼容性仍需以实际脚本验证。稳定训练优先考虑 WSL2/Linux；产品不能把当前开发机的成功等同于所有 AMD 用户均可运行。

## 10. M5 启动与故障边界

- CPU 配置/演示入口：`scripts/start_dorofill.ps1 -DemoOnly`。该模式禁用生成按钮，不运行也不模拟 SDXL；仍可查看配置、上传样图、加字和导出。
- 本地模式在进程内加载 Diffusers，不新建常驻外部 GPU 服务。模型按文件系统与注入路径检测，不移动或删除已有文件。
- Doro V1 在可信清单中只有大小与 SHA-256，没有公开下载源，因此不进入一键下载；可用 `ModelManager.register_existing()` 校验并登记现有文件且不复制。
- SHA 不符时拒绝登记/导入；缺模型时只给出安装、手动导入或 Diffusers 资产路径指引。
- CPU 或无 GPU 环境不得选择本地 SDXL 作为可用后端；可以使用 CPU 演示入口或角色明确支持的 BYOK 云后端。

## 11. M6.5 Windows 后端 preflight

- 本地 Diffusers 资产就绪且 runtime 可用时优先；否则引导云 API 或安装 PyTorch。
- CUDA、Intel XPU、AMD ROCm/HIP 必须同时匹配硬件、PyTorch runtime 和小张量分配；检测阶段不加载完整模型。
- Intel Arc 的 XPU 优先于 Vulkan；Intel 核显的共享内存不当作独立显存，也不会据此自动推荐 SDXL。
- AMD 设备存在但 HIP 不可用时状态为 `setup_required`，明确提醒 Windows 下并非所有 AMD 卡都支持当前 ROCm 组合。
- CPU 只提供配置、Prompt、样图、加字与 PNG/GIF/ZIP，不自动运行 SDXL。
- BYOK 只复用 Hugging Face 适配器；角色缺少云端 LoRA 映射时为 `unsupported`，不退化成普通生成。

Vulkan 后端 ID 为 `local_sdcpp_vulkan`。上游固定为 [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp) commit `a8a91b24cdf18a3e415d7f2a28f69b5be8a17700`，MIT。M6.5 没有审计并信任任何预编译 Windows Vulkan 包，因此 canonical binary URL、大小和 SHA 留空并明确采用“独立环境从固定 commit 构建”；二进制不得进入 Git。调用始终使用参数数组和 `shell=False`，支持中文/空格路径，复用现有 safetensors checkpoint/LoRA，不做 GGUF 转换。状态保持 experimental/available_unverified。

## 12. M6.6 桌面壳与自助安装边界

- Windows 产品入口以 pywebview 内嵌本地 Gradio，托盘驻留；开发入口仍可用浏览器。
- 本地生成依赖（CUDA/ROCm runtime、Vulkan/sd.cpp、基座模型）由用户**自行安装**；应用只做探测、解释推荐与设置页引导，不提供应用内下载器。
- 界面专有名词保持英文原名（如 Hugging Face、CUDA、Diffusers）；顶栏标题为「Doro 表情生成器」，不附带副标题免责声明条。
