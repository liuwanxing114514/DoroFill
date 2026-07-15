from __future__ import annotations

import csv
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
V1 = ROOT / "data" / "doro" / "train" / "v1"
OUT = ROOT / "data" / "doro" / "train" / "m1_validation"
TRIGGER = "drx_doro"
ANIMAGINE_ID = "cagliostrolab/animagine-xl-4.0"
ANIMAGINE_REVISION = "2b7c1b397761bf5bd3cc42e5b39ec99314a75a96"
ANIMAGINE_LOCAL_FILE = "D:/app/models/animagine-xl-4.0/animagine-xl-4.0.safetensors/animagine-xl-4.0.safetensors"
SDXL_BASE_ID = "stabilityai/stable-diffusion-xl-base-1.0"


CAPTIONS: dict[str, str] = {
    "doro_0007": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, neutral expression, standing, white background, full body, side three-quarter view, 2d anime illustration",
    "doro_0015": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, neutral cute expression, standing, white background, full body, front three-quarter view, 2d anime illustration",
    "doro_0018": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, neutral expression, standing, gray background, full body, front three-quarter view, 2d anime illustration",
    "doro_0020": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, neutral expression, seated pose, gray background, small full body, side view, 2d anime illustration",
    "doro_0022": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, neutral expression, walking toward a wooden object, white background, rear view, 2d anime illustration",
    "doro_0026": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, focused expression, carrying an object while wearing a cap, plain background, rear view, 2d anime illustration",
    "doro_0032": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, confused expression, standing, white background, full body, front view, 2d anime illustration",
    "doro_0038": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, neutral expression, standing, black background, full body, front three-quarter view, 2d anime illustration",
    "doro_0041": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, neutral expression, standing, white background, full body, front three-quarter view, clean line art, 2d anime illustration",
    "doro_0055": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, neutral expression, posing, white background, face and upper body close-up, 2d anime illustration",
    "doro_0001": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, calm expression, resting in a dish, soft white cushions, centered composition, 2d anime illustration",
    "doro_0002": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, surprised expression, standing beside a tipped cup and spilled water, plain background, full body, 2d anime illustration",
    "doro_0004": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, cute expression, lying flat and peeking forward, plain ground, low angle composition, 2d anime illustration",
    "doro_0006": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, worried expression, floating in dark water, outdoor scene, centered composition, 2d anime illustration",
    "doro_0008": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, cautious expression, hiding inside a wooden crate, dim scene, close framing, 2d anime illustration",
    "doro_0009": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, happy expression, celebrating, pastel decorations on white background, full body, 2d anime illustration",
    "doro_0011": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, sleepy calm expression, sleeping beside a train window, warm indoor lighting, medium shot, 2d anime illustration",
    "doro_0016": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, busy expression, cooking beside rice and ingredients, kitchen scene, full body, 2d anime illustration",
    "doro_0017": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, happy expression, eating a bowl of ramen, white background, full body, 2d anime illustration",
    "doro_0019": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, determined expression, pulling on a thin line, white background, full body, 2d anime illustration",
    "doro_0023": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, teary expression, peeking over a wooden object, white background, close framing, 2d anime illustration",
    "doro_0024": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, tired expression, holding and reading a sheet of paper, plain background, full body, 2d anime illustration",
    "doro_0025": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, strained expression, carrying a heavy brown sack while wearing a cap, plain background, side view, 2d anime illustration",
    "doro_0028": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, cheerful expression, holding a shovel beside stacked sacks, work scene, full body, 2d anime illustration",
    "doro_0029": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, exhausted expression, resting after work with dirty body, plain background, medium shot, 2d anime illustration",
    "doro_0030": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, relieved expression, wiping sweat with a towel, plain background, close-up, 2d anime illustration",
    "doro_0033": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, curious expression, peeking around a wall, outdoor orange grove, partial body composition, 2d anime illustration",
    "doro_0034": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, focused expression, holding and eating an orange with dirty body, bottles nearby, medium shot, 2d anime illustration",
    "doro_0036": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, sleepy calm expression, lying in bed under a blanket, bedroom scene, medium shot, 2d anime illustration",
    "doro_0037": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, excited expression, crawling forward on a path, outdoor scene, low angle composition, 2d anime illustration",
    "doro_0042": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, surprised expression, flying forward with speed lines, plain background, dynamic composition, 2d anime illustration",
    "doro_0045": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, eager expression, being fed with a spoon, white background, full body, 2d anime illustration",
    "doro_0010": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, cheerful expression, holding a mug while wearing a pirate costume, plain background, full body, 2d anime illustration",
    "doro_0047": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, neutral expression, standing, gray studio background, full body, front three-quarter view, 3d render",
    "doro_0051": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, neutral expression, standing, mauve studio background, full body, rear view, 3d render",
    "doro_0057": "drx_doro, small white quadrupedal chibi creature, fluffy pink hair, purple eyes, happy open-mouth expression, standing on an indoor desk, front view, handmade figure photo",
}


PROMPTS = [
    ("standard", "front_full_body", "drx_doro, small white quadrupedal chibi creature with fluffy pink hair and purple eyes, standing, front view, full body, white background, 2d anime illustration"),
    ("standard", "front_three_quarter", "drx_doro, small white quadrupedal chibi creature with fluffy pink hair and purple eyes, standing, front three-quarter view, full body, white background, 2d anime illustration"),
    ("standard", "side_view", "drx_doro, small white quadrupedal chibi creature with fluffy pink hair and purple eyes, standing, side view, full body, white background, 2d anime illustration"),
    ("standard", "rear_view", "drx_doro, small white quadrupedal chibi creature with fluffy pink hair and purple eyes, walking away, rear view, full body, white background, 2d anime illustration"),
    ("standard", "upper_body_closeup", "drx_doro, small white quadrupedal chibi creature with fluffy pink hair and purple eyes, neutral expression, face and upper body close-up, white background, 2d anime illustration"),
    ("standard", "small_character", "drx_doro, small white quadrupedal chibi creature with fluffy pink hair and purple eyes, tiny full body, centered on white background, 2d anime illustration"),
    ("standard", "black_background", "drx_doro, small white quadrupedal chibi creature with fluffy pink hair and purple eyes, standing, full body, black background, 2d anime illustration"),
    ("standard", "gray_background", "drx_doro, small white quadrupedal chibi creature with fluffy pink hair and purple eyes, standing, full body, gray background, 2d anime illustration"),
    ("standard", "seated_side", "drx_doro, small white quadrupedal chibi creature with fluffy pink hair and purple eyes, seated pose, side view, white background, 2d anime illustration"),
    ("standard", "clean_line_art", "drx_doro, small white quadrupedal chibi creature with fluffy pink hair and purple eyes, standing, clean line art, full body, white background, 2d anime illustration"),
    ("emotion", "happy", "drx_doro, small white quadrupedal chibi creature with fluffy pink hair and purple eyes, happy expression, cheerful pose, white background, 2d anime illustration"),
    ("emotion", "sad_crying", "drx_doro, small white quadrupedal chibi creature with fluffy pink hair and purple eyes, sad expression, teary eyes, white background, 2d anime illustration"),
    ("emotion", "angry", "drx_doro, small white quadrupedal chibi creature with fluffy pink hair and purple eyes, angry expression, stomping, white background, 2d anime illustration"),
    ("emotion", "surprised", "drx_doro, small white quadrupedal chibi creature with fluffy pink hair and purple eyes, surprised expression, wide eyes, white background, 2d anime illustration"),
    ("emotion", "sleepy", "drx_doro, small white quadrupedal chibi creature with fluffy pink hair and purple eyes, sleepy expression, relaxed pose, white background, 2d anime illustration"),
    ("action", "eating_ramen", "drx_doro, small white quadrupedal chibi creature with fluffy pink hair and purple eyes, happy expression, eating a bowl of ramen, white background, 2d anime illustration"),
    ("action", "sleeping_bed", "drx_doro, small white quadrupedal chibi creature with fluffy pink hair and purple eyes, sleepy calm expression, lying in bed under a blanket, cozy bedroom, 2d anime illustration"),
    ("action", "cooking", "drx_doro, small white quadrupedal chibi creature with fluffy pink hair and purple eyes, busy expression, cooking beside rice and ingredients, kitchen scene, 2d anime illustration"),
    ("action", "carrying_sack", "drx_doro, small white quadrupedal chibi creature with fluffy pink hair and purple eyes, strained expression, carrying a heavy brown sack, side view, 2d anime illustration"),
    ("action", "holding_shovel", "drx_doro, small white quadrupedal chibi creature with fluffy pink hair and purple eyes, cheerful expression, holding a shovel beside stacked sacks, work scene, 2d anime illustration"),
    ("action", "wiping_sweat", "drx_doro, small white quadrupedal chibi creature with fluffy pink hair and purple eyes, relieved expression, wiping sweat with a towel, close-up, 2d anime illustration"),
    ("action", "hiding_crate", "drx_doro, small white quadrupedal chibi creature with fluffy pink hair and purple eyes, cautious expression, hiding inside a wooden crate, dim scene, 2d anime illustration"),
    ("action", "pulling_line", "drx_doro, small white quadrupedal chibi creature with fluffy pink hair and purple eyes, determined expression, pulling on a thin line, white background, 2d anime illustration"),
    ("action", "flying_speed_lines", "drx_doro, small white quadrupedal chibi creature with fluffy pink hair and purple eyes, surprised expression, flying forward with speed lines, dynamic composition, 2d anime illustration"),
    ("action", "being_fed", "drx_doro, small white quadrupedal chibi creature with fluffy pink hair and purple eyes, eager expression, being fed with a spoon, white background, 2d anime illustration"),
    ("hard", "rear_with_object", "drx_doro, small white quadrupedal chibi creature with fluffy pink hair and purple eyes, focused expression, carrying an object, rear view, white background, 2d anime illustration"),
    ("hard", "orange_grove_peek", "drx_doro, small white quadrupedal chibi creature with fluffy pink hair and purple eyes, curious expression, peeking around a wall, outdoor orange grove, partial body composition, 2d anime illustration"),
    ("hard", "spilled_cup", "drx_doro, small white quadrupedal chibi creature with fluffy pink hair and purple eyes, surprised expression, standing beside a tipped cup and spilled water, full body, 2d anime illustration"),
    ("hard", "pirate_mug", "drx_doro, small white quadrupedal chibi creature with fluffy pink hair and purple eyes, cheerful expression, wearing a pirate costume and holding a mug, full body, 2d anime illustration"),
    ("hard", "3d_style_check", "drx_doro, small white quadrupedal chibi creature with fluffy pink hair and purple eyes, neutral expression, standing, full body, front three-quarter view, 3d render"),
]


COMMON_EVAL = {
    "base_model": {
        "primary_id": ANIMAGINE_ID,
        "primary_revision": ANIMAGINE_REVISION,
        "primary_file": ANIMAGINE_LOCAL_FILE,
        "control_id": SDXL_BASE_ID,
        "control_revision": "FIXME_pin_exact_commit_before_control_training",
    },
    "width": 1024,
    "height": 1024,
    "sampler": "euler_ancestral",
    "scheduler": "normal",
    "steps": 28,
    "cfg_scale": 6.5,
    "negative_prompt": "text, watermark, logo, signature, malformed body, extra limbs, missing legs, bad anatomy, blurry, low quality",
    "lora_weight": 0.85,
}


TRAIN_CONFIG = """# M1 SDXL LoRA pipeline validation config for sd-scripts/kohya style training.
# Fill pretrained_model_name_or_path after the base model is present locally or approved for download.

[model]
base_model_id = "cagliostrolab/animagine-xl-4.0"
base_model_revision = "2b7c1b397761bf5bd3cc42e5b39ec99314a75a96"
control_base_model_id = "stabilityai/stable-diffusion-xl-base-1.0"
control_base_model_revision = "FIXME_pin_exact_commit_before_control_training"
pretrained_model_name_or_path = "D:/app/models/animagine-xl-4.0/animagine-xl-4.0.safetensors/animagine-xl-4.0.safetensors"

[data]
dataset_config = "data/doro/train/m1_validation/dataset.toml"
train_data_dir = "data/doro/train/m1_validation/images"
trigger_token = "drx_doro"
resolution = 1024
enable_bucket = true

[training]
output_dir = "data/doro/train/m1_validation/outputs/animagine_xl4_rank16_1000"
output_name = "doro_m1_animagine_xl4_rank16_step1000"
seed = 20260714
max_train_steps = 1000
save_every_n_steps = 200
train_batch_size = 1
gradient_accumulation_steps = 4
mixed_precision = "fp16"
save_precision = "fp16"
network_module = "networks.lora"
network_dim = 16
network_alpha = 16
learning_rate = 0.0001
unet_lr = 0.0001
text_encoder_lr = 0.0
train_text_encoder = false
optimizer_type = "AdamW"
lr_scheduler = "constant"
gradient_checkpointing = true
cache_latents = true
cache_latents_to_disk = true
bucket_no_upscale = false
min_bucket_reso = 256
max_bucket_reso = 2048
max_data_loader_n_workers = 0
persistent_data_loader_workers = false

[rocm]
preferred_attention = "sdpa"
notes = "Use PyTorch SDPA on ROCm first. Avoid xformers unless a compatible ROCm build is confirmed."
"""


RUN_PS1 = r"""param(
  [string]$SdScriptsDir = "D:\app\sd-scripts\sd-scripts-main",
  [string]$Python = "D:\app\envs\llm-rocm\Scripts\python.exe",
  [string]$BaseModel = "D:\app\models\animagine-xl-4.0\animagine-xl-4.0.safetensors\animagine-xl-4.0.safetensors"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Config = Join-Path $RepoRoot "configs\m1_sdxl_lora_animagine_xl4.toml"
$Dataset = Join-Path $RepoRoot "data\doro\train\m1_validation\dataset.toml"
$Output = Join-Path $RepoRoot "data\doro\train\m1_validation\outputs\animagine_xl4_rank16_1000"
$Records = Join-Path $RepoRoot "data\doro\train\m1_validation\records"
$LogFile = Join-Path $Records "m1_train_1000_console.log"

if (!(Test-Path -LiteralPath $Python)) {
  throw "Python environment not found or broken: $Python"
}
if (!(Test-Path -LiteralPath $SdScriptsDir)) {
  throw "sd-scripts directory not found: $SdScriptsDir"
}
if (!(Test-Path -LiteralPath $BaseModel)) {
  throw "Base model missing: $BaseModel. Do not download it without explicit approval."
}
$baseModelItem = Get-Item -LiteralPath $BaseModel
if ($baseModelItem.Length -lt 6000000000) {
  throw "Base model file is too small and likely still downloading or incomplete: $($baseModelItem.Length) bytes"
}

New-Item -ItemType Directory -Force -Path $Output | Out-Null
New-Item -ItemType Directory -Force -Path $Records | Out-Null
$env:TORCH_BLAS_PREFER_HIPBLASLT = "1"
$env:MIOPEN_FIND_MODE = "FAST"

Push-Location $SdScriptsDir
try {
  & $Python .\sdxl_train_network.py `
    --console_log_file=$LogFile `
    --dataset_config=$Dataset `
    --pretrained_model_name_or_path=$BaseModel `
    --output_dir=$Output `
    --output_name="doro_m1_animagine_xl4_rank16_step1000" `
    --network_module=networks.lora `
    --network_dim=16 `
    --network_alpha=16 `
    --network_train_unet_only `
    --optimizer_type=AdamW `
    --learning_rate=1e-4 `
    --unet_lr=1e-4 `
    --text_encoder_lr=0 `
    --max_train_steps=1000 `
    --save_every_n_steps=200 `
    --train_batch_size=1 `
    --gradient_accumulation_steps=4 `
    --mixed_precision=fp16 `
    --save_precision=fp16 `
    --gradient_checkpointing `
    --cache_latents `
    --cache_latents_to_disk `
    --sdpa `
    --seed=20260714
}
finally {
  Pop-Location
}
"""


CHECK_PS1 = r"""param(
  [string]$SdScriptsDir = "D:\app\sd-scripts\sd-scripts-main",
  [string]$Python = "D:\app\envs\llm-rocm\Scripts\python.exe",
  [string]$BaseModel = "D:\app\models\animagine-xl-4.0\animagine-xl-4.0.safetensors\animagine-xl-4.0.safetensors"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$Dataset = Join-Path $RepoRoot "data\doro\train\m1_validation\manifest.csv"
$Prompts = Join-Path $RepoRoot "data\doro\train\m1_validation\prompts\benchmark_prompts.json"
$TrainScript = Join-Path $SdScriptsDir "sdxl_train_network.py"

Write-Host "== Doro M1 preflight =="
Write-Host "Python: $Python"
& $Python --version
& $Python -c "import torch; print('torch', torch.__version__); print('hip', getattr(torch.version, 'hip', None)); print('cuda_available', torch.cuda.is_available()); print('device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'); print('memory', torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else 'none')"

if (!(Test-Path -LiteralPath $TrainScript)) {
  throw "Missing sd-scripts entrypoint: $TrainScript"
}
Write-Host "sd-scripts: $TrainScript"

if (!(Test-Path -LiteralPath $BaseModel)) {
  throw "Missing base model file: $BaseModel"
}
$modelItem = Get-Item -LiteralPath $BaseModel
Write-Host ("Base model: {0} bytes at {1}" -f $modelItem.Length, $modelItem.FullName)
if ($modelItem.Length -lt 6000000000) {
  throw "Base model file is too small and likely still downloading or incomplete: $($modelItem.Length) bytes"
}

& $Python -c "import csv,json; rows=list(csv.DictReader(open(r'$Dataset', encoding='utf-8'))); prompts=json.load(open(r'$Prompts', encoding='utf-8'))['prompts']; assert len(rows)==36, len(rows); assert len(prompts)==30, len(prompts); assert {r['caption'].split(',',1)[0] for r in rows} == {'drx_doro'}; print('dataset_rows', len(rows)); print('prompt_count', len(prompts)); print('trigger', 'drx_doro')"
Write-Host "Preflight OK"
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def load_v1_manifest() -> dict[str, dict[str, str]]:
    with (V1 / "manifest.csv").open("r", encoding="utf-8-sig", newline="") as f:
        return {row["id"]: row for row in csv.DictReader(f)}


def reset_output() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for child in ["images", "prompts", "configs"]:
        path = OUT / child
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True, exist_ok=True)
    (OUT / "records").mkdir(parents=True, exist_ok=True)


def write_dataset(v1_rows: dict[str, dict[str, str]]) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for image_id, caption in CAPTIONS.items():
        src_row = v1_rows[image_id]
        layer = src_row["layer"]
        src = ROOT / src_row["image"]
        dst_dir = OUT / "images" / layer
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_img = dst_dir / src.name
        dst_txt = dst_dir / f"{src.stem}.txt"
        shutil.copy2(src, dst_img)
        dst_txt.write_text(caption + "\n", encoding="utf-8")
        record = {
            "id": image_id,
            "image": rel(dst_img),
            "caption_file": rel(dst_txt),
            "source_v1_image": src_row["image"],
            "source_original": src_row["source"],
            "layer": layer,
            "style": "3d render" if caption.endswith("3d render") else ("photo" if caption.endswith("photo") else "2d illustration"),
            "width": int(src_row["width"]),
            "height": int(src_row["height"]),
            "caption": caption,
            "trigger_token": TRIGGER,
            "license_cleared": "false",
            "identity_score": 2,
            "quality_score": 2,
            "caption_score": 2,
            "sha256": sha256_file(dst_img),
            "split": "train",
        }
        records.append(record)
    return records


def write_manifest(records: list[dict[str, object]]) -> None:
    fields = [
        "id",
        "image",
        "caption_file",
        "source_v1_image",
        "source_original",
        "layer",
        "style",
        "width",
        "height",
        "caption",
        "trigger_token",
        "license_cleared",
        "identity_score",
        "quality_score",
        "caption_score",
        "sha256",
        "split",
    ]
    with (OUT / "manifest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    with (OUT / "metadata.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps({"file_name": r["image"], "text": r["caption"], **r}, ensure_ascii=False) + "\n")


def write_dataset_toml() -> None:
    image_root = (OUT / "images").as_posix()
    (OUT / "dataset.toml").write_text(
        f"""[general]
resolution = 1024
caption_extension = ".txt"
shuffle_caption = true
keep_tokens = 1
enable_bucket = true
bucket_no_upscale = false
min_bucket_reso = 256
max_bucket_reso = 2048

[[datasets]]
batch_size = 1

  [[datasets.subsets]]
  image_dir = "{image_root}/2d_core"
  num_repeats = 3

  [[datasets.subsets]]
  image_dir = "{image_root}/2d_action"
  num_repeats = 2

  [[datasets.subsets]]
  image_dir = "{image_root}/variant"
  num_repeats = 1

  [[datasets.subsets]]
  image_dir = "{image_root}/3d_render"
  num_repeats = 1

  [[datasets.subsets]]
  image_dir = "{image_root}/physical_photo"
  num_repeats = 1
""",
        encoding="utf-8",
    )


def write_prompts() -> None:
    prompt_records = []
    for index, (category, name, prompt) in enumerate(PROMPTS, start=1):
        item = {
            "id": f"m1_{index:02d}_{name}",
            "category": category,
            "prompt": prompt,
            "seed": 2026071400 + index,
            **COMMON_EVAL,
        }
        prompt_records.append(item)
    (OUT / "prompts" / "benchmark_prompts.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "trigger_token": TRIGGER,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "common": COMMON_EVAL,
                "prompts": prompt_records,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Doro M1 Prompt Benchmark",
        "",
        f"- Trigger token: `{TRIGGER}`",
        "- Count: 30",
        "- Shared settings: 1024x1024, Euler a, 28 steps, CFG 6.5, LoRA weight 0.85.",
        "- Negative prompt: `text, watermark, logo, signature, malformed body, extra limbs, missing legs, bad anatomy, blurry, low quality`",
        "",
        "| ID | Category | Seed | Prompt |",
        "|---|---|---:|---|",
    ]
    for item in prompt_records:
        lines.append(f"| `{item['id']}` | {item['category']} | {item['seed']} | {item['prompt']} |")
    (OUT / "prompts" / "BENCHMARK_PROMPTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_configs_and_records(records: list[dict[str, object]]) -> None:
    configs_dir = ROOT / "configs"
    configs_dir.mkdir(parents=True, exist_ok=True)
    (configs_dir / "m1_sdxl_lora_animagine_xl4.toml").write_text(TRAIN_CONFIG, encoding="utf-8")
    (OUT / "configs" / "m1_sdxl_lora_animagine_xl4.toml").write_text(TRAIN_CONFIG, encoding="utf-8")
    (ROOT / "scripts" / "run_m1_sdxl_lora_train.ps1").write_text(RUN_PS1, encoding="utf-8")
    (ROOT / "scripts" / "check_m1_sdxl_lora_preflight.ps1").write_text(CHECK_PS1, encoding="utf-8")

    layer_counts: dict[str, int] = {}
    for r in records:
        layer_counts[str(r["layer"])] = layer_counts.get(str(r["layer"]), 0) + 1
    summary = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_dataset": rel(V1),
        "total_images": len(records),
        "layer_counts": layer_counts,
        "trigger_token": TRIGGER,
        "caption_protocol": "trigger, subject features, expression, action, scene/props, composition, style",
        "license_cleared": False,
        "selection_policy": "10 2d_core + 22 2d_action + 1 variant + 2 3d_render + 1 physical_photo for M1 pipeline validation",
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    (OUT / "records" / "TRAINING_RUN_TEMPLATE.md").write_text(
        f"""# Doro M1 Training Run

## Run Identity

- Date:
- Operator:
- Git branch:
- Git commit:
- Dataset: `{rel(OUT)}`
- Trigger token: `{TRIGGER}`
- Base model: `{ANIMAGINE_ID}`
- Base model revision: `{ANIMAGINE_REVISION}`
- Base model file: `{ANIMAGINE_LOCAL_FILE}`
- Training config: `configs/m1_sdxl_lora_animagine_xl4.toml`
- Seed: `20260714`

## Environment

- GPU:
- Driver:
- Python:
- PyTorch:
- HIP/ROCm:
- sd-scripts commit:
- Attention backend: SDPA on ROCm

## Parameters

- Resolution: 1024 with bucket
- LoRA rank/alpha: 16/16
- UNet LR: 1e-4
- Text encoder: off
- Batch size: 1
- Gradient accumulation: 4
- Precision: FP16
- Gradient checkpointing: on
- Max steps: 1000
- Checkpoint interval: 200

## Results

| Step | Loss | VRAM peak | Elapsed | Checkpoint | Notes |
|---:|---:|---|---|---|---|
| 200 | | | | | |
| 400 | | | | | |
| 600 | | | | | |
| 800 | | | | | |
| 1000 | | | | | |

## Load Test

- LoRA file:
- Loader:
- Result:

## Evaluation Grid

- Prompt benchmark: `data/doro/train/m1_validation/prompts/benchmark_prompts.json`
- Grid output:

## Known Issues

- Character identity stability:
- White quadrupedal body:
- Pink hair and purple eyes:
- Action adherence:
- Limb/hair errors:
- 2D/3D style leakage:
- Overfit/underfit signs:
""",
        encoding="utf-8",
    )

    (OUT / "records" / "KNOWN_ISSUES.md").write_text(
        """# Doro M1 Known Issues Log

Evaluate these after the first 1000-step LoRA run:

- Character identity stability
- White quadrupedal body consistency
- Pink hair and purple eyes consistency
- Action adherence
- Limb and hair artifacts
- 2D versus 3D style leakage
- Overfitting signs
- Underfitting signs
""",
        encoding="utf-8",
    )

    status_path = OUT / "records" / "M1_STATUS.md"
    if not status_path.exists():
        status_path.write_text(
            f"""# Doro M1 Status

Updated: 2026-07-14

## Completed

- Audited the v1 mother set ledger: 60 images, with 10 `2d_core`, 31 `2d_action`, 8 `variant`, 8 `3d_render`, and 3 `physical_photo`.
- Froze an independent 36-image M1 validation set at `data/doro/train/m1_validation`.
- Preserved `data/doro/train/v1`; no source image was deleted or overwritten.
- Fixed the M1 trigger protocol to `{TRIGGER}`, following `characters/doro/character.json`.
- Rewrote all 36 M1 captions with controlled English ordering.
- Generated `manifest.csv`, `metadata.jsonl`, `summary.json`, `dataset.toml`, README, and training/evaluation records.
- Generated the fixed 30-prompt benchmark set in JSON and Markdown.
- Generated reproducible SDXL LoRA config and launcher scripts.

## Environment Findings

- Main GPU detected after reboot: AMD Radeon RX 9070 XT.
- PyTorch detected in `D:/app/envs/llm-rocm`: `2.9.1+rocm7.2.1`.
- HIP detected: `7.2.53211-158bd99533`.
- GPU memory reported by PyTorch: 17095983104 bytes.
- Animagine XL 4.0 revision pinned to `{ANIMAGINE_REVISION}`.
- Base model expected at `{ANIMAGINE_LOCAL_FILE}`.

## Pending Before Training

- User is manually downloading `{ANIMAGINE_LOCAL_FILE}`.
- `sd-scripts` must exist at `D:/app/sd-scripts/sd-scripts-main/sdxl_train_network.py`.
- Run `scripts/check_m1_sdxl_lora_preflight.ps1` after the download and sd-scripts placement.

## M1 Acceptance State

M1 is not complete yet. The validation dataset, caption protocol, prompt benchmark, training config, and environment detection are ready. The actual 1000-step SDXL LoRA run, LoRA load proof, evaluation grid, and post-run issue log remain pending.
""",
            encoding="utf-8",
        )


def write_readme() -> None:
    (OUT / "README.md").write_text(
        rf"""# Doro M1 Validation Dataset

This directory freezes the M1 pipeline validation subset from `data/doro/train/v1`.
The v1 mother set is not deleted or overwritten.

## Scope

- Images: 36
- Trigger token: `{TRIGGER}`
- Caption order: trigger, subject features, expression, action, scene/props, composition, style
- License state: `license_cleared=false`; non-commercial fan experiment only
- Base training target: SDXL LoRA on `cagliostrolab/animagine-xl-4.0`

## Composition

| Layer | Count | Repeats |
|---|---:|---:|
| `2d_core` | 10 | 3 |
| `2d_action` | 22 | 2 |
| `variant` | 1 | 1 |
| `3d_render` | 2 | 1 |
| `physical_photo` | 1 | 1 |

## Files

- `images/`: frozen training images and reviewed captions
- `dataset.toml`: sd-scripts/kohya dataset config
- `manifest.csv`: auditable source, caption, score, and hash ledger
- `metadata.jsonl`: machine-readable caption metadata
- `prompts/benchmark_prompts.json`: fixed 30-prompt evaluation set
- `prompts/BENCHMARK_PROMPTS.md`: human-readable benchmark set
- `records/TRAINING_RUN_TEMPLATE.md`: first-run log template
- `records/KNOWN_ISSUES.md`: issue categories to score after generation

## Preflight After Model Download

```powershell
.\scripts\check_m1_sdxl_lora_preflight.ps1
```

Expected model file:

```text
{ANIMAGINE_LOCAL_FILE}
```

## Rebuild

```powershell
python scripts/prepare_doro_m1_validation.py
```
""",
        encoding="utf-8",
    )


def main() -> None:
    v1_rows = load_v1_manifest()
    missing = sorted(set(CAPTIONS) - set(v1_rows))
    if missing:
        raise SystemExit(f"missing ids in v1 manifest: {missing}")
    reset_output()
    records = write_dataset(v1_rows)
    write_manifest(records)
    write_dataset_toml()
    write_prompts()
    write_configs_and_records(records)
    write_readme()
    print(f"wrote {len(records)} images to {OUT}")


if __name__ == "__main__":
    main()
