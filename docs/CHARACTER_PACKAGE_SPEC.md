# 可插拔角色包协议

状态：草案 v1

## 1. 设计目标

增加一个角色时，只新增一个角色目录，不修改核心 Python 业务代码。角色包负责声明自己的展示信息、基础模型、LoRA、Prompt、预设标签、默认参数和能力。

## 2. 推荐目录

```text
characters/
├─ doro/
│  ├─ character.json
│  ├─ preview.webp
│  ├─ lora.safetensors
│  └─ examples/
└─ original_pup/
   ├─ character.json
   ├─ preview.webp
   ├─ lora.safetensors
   └─ examples/
```

`lora.safetensors` 可以替换成远程资产引用。程序、角色包和基础模型分离；角色包不应复制一份基础 checkpoint。

## 3. v1 配置示例

```json
{
  "schema_version": 1,
  "id": "doro",
  "display_name": "Doro",
  "description": "白色身体、粉色蓬松头发的呆萌小动物",
  "preview": "preview.webp",
  "model": {
    "base_model": "cagliostrolab/animagine-xl-4.0",
    "base_model_revision": "PINNED_COMMIT",
    "lora_path": "lora.safetensors",
    "lora_repo": null,
    "lora_weight_name": "lora.safetensors",
    "lora_size_bytes": 123456,
    "lora_sha256": "64_HEX_CHARACTERS",
    "trigger_token": "drx_doro",
    "default_weight": 0.85
  },
  "prompt": {
    "template": "{trigger}, {base_prompt}, {user_prompt}, {action}, {emotion}, full body, four legs",
    "base_prompt": "a small white quadrupedal chibi creature with a pink hair tuft",
    "negative_prompt": "text, watermark, logo, malformed body, human hands, human fingers, fingers, human arms, human legs, humanoid, bipedal, anthropomorphic body, extra arms, extra legs, extra limbs, malformed limbs, messy hair, distorted hair, fused hair, misshapen head",
    "appearance_labels_zh": [
      {"match": "small white", "label_zh": "白色小型生物"},
      {"match": "pink hair tuft", "label_zh": "粉色毛簇"}
    ],
    "presentation_labels_zh": [
      {"match": "full body", "category": "composition", "label_zh": "全身"},
      {"match": "four legs", "category": "morphology", "label_zh": "四足"},
      {"match": "four legs", "category": "morphology", "label_zh": "非人形"}
    ]
  },
  "presets": {
    "emotions": {
      "开心": "happy expression, cheerful",
      "难过": "sad expression, crying",
      "生气": "angry expression",
      "无语": "speechless expression",
      "害怕": "frightened expression"
    },
    "actions": {
      "无指定动作": "",
      "打滚": "rolling on the ground",
      "吃饭": "eating food",
      "上班": "working in an office",
      "睡觉": "sleeping",
      "跳舞": "dancing"
    }
  },
  "defaults": {
    "width": 1024,
    "height": 1024,
    "steps": 28,
    "guidance_scale": 6.5,
    "sampler": "Euler a"
  },
  "capabilities": {
    "text_to_image": true,
    "image_to_image": true,
    "image_to_video": false
  },
  "backends": {
    "local_comfyui": {
      "workflow": "workflows/sdxl_lora.json",
      "checkpoint_id": "animagine-xl-4",
      "lora_asset_id": "doro-lora-v1"
    },
    "cloud": {
      "provider": null,
      "model": null,
      "lora_reference": null
    }
  },
  "distribution": {
    "status": "internal_eval_only",
    "license_cleared": false,
    "remote_asset_url": null,
    "notice": "角色资产权利说明"
  },
  "matching": {
    "aliases": ["example_alias"],
    "filename_tokens": ["example"],
    "trigger_words": ["drx_example"]
  }
}
```

可选字段 ``matching`` 供 LoRA 自动匹配：``aliases`` / ``filename_tokens`` / ``trigger_words``。
未配置时匹配器仍可用 ``id`` 与 ``model.trigger_token``。文件名仅完整词高置信；模糊子串不得启用专属配置。


> M2.6+：运行时本地生成使用 Diffusers（`model.lora_path` / 注入 checkpoint）。`backends.local_comfyui` 仅为遗留只读字段（逻辑 ID）；新导出可省略。

## 4. 核心接口约束

- `CharacterRegistry.discover(root)`：扫描角色目录并验证配置。
- `CharacterRegistry.get(character_id)`：按稳定 ID 获取配置。
- `PromptBuilder.build(character, user_input, emotion, action)`：只依赖配置对象。
- `BackendRouter.select(character, task, runtime)`：按本地能力和 BYOK 配置选择后端。
- `ModelManager.ensure_assets(character, backend)`：检查、下载或导入基础模型与 LoRA。
- `DownloadManager.fetch(asset, source)`：断点续传并校验固定 revision 和 SHA-256。
- `generate()` 接收 `character_id`，不得接受隐式写死的 Doro 设置。

## 5. 校验规则

- `schema_version` 必须是应用支持的版本。
- `id` 只能包含小写字母、数字、下划线和短横线，并且全局唯一。
- `display_name`、`model`、`prompt` 和 `capabilities` 必填。
- `backends` / `model.lora_path` / 云配置须能支撑所声明能力；本地运行时走 Diffusers，不依赖 Comfy 工作流。
- 本地 `lora_path` 与远程 `lora_repo` 至少配置一个，不能产生歧义。
- Prompt 模板中只能出现允许的占位符。
- 默认尺寸、步数和 LoRA 权重必须处于应用允许范围。
- 正式角色包应固定基础模型 revision，并记录 LoRA 文件名、字节数和 SHA-256；本地文件与远程引用都不得绕过哈希校验。
- `distribution` 独立声明角色资产状态；核心代码许可证不能覆盖该字段。`license_cleared=false` 时远程资产地址必须留空，不得提供一键公开下载。
- 配置错误不能导致整个应用无法启动；应跳过问题角色并记录清晰错误。

## 6. UI 行为

- 首页用卡片或下拉选择角色，并显示预览和简介。
- 主句根据角色显示为“{display_name} 正在____”。
- 仅展示角色声明支持的 Tab 和操作。
- 切换角色时保留用户输入，但清空不兼容的角色预设。
- V1 可以通过重启发现新角色；热加载按钮不属于 MVP。
- 当前后端不支持角色 LoRA 时禁用生成并显示配置指引，不得退化为不带角色的一般生成。
- 同人角色包应显示非官方、非商业及资产来源说明；核心程序不能默认假定所有角色都可公开分发。

## 7. MVP 验收测试

复制一个测试角色包，修改 ID、名称、Prompt 和模拟 LoRA 引用后：

1. 新角色能被注册器发现。
2. 新角色出现在 UI 选择器。
3. Prompt Builder 使用新角色配置。
4. 核心业务代码零修改。
5. 删除测试角色后，应用仍可正常启动。
