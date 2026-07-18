# Doro LoRA V1 Model Card

## Model summary

- Status: selected V1 technical candidate; `public_noncommercial_distribution`, `license_cleared=true` for the M6 Windows installer.
- Trigger: `drx_doro`.
- Selected checkpoint: 1500 steps.
- File size: 85,439,124 bytes.
- SHA-256: `D7366DABECC111AFF074E44D264D326F9E0B5F3A79198EE93E1399D54E40C1C0`.
- Base model: `cagliostrolab/animagine-xl-4.0`.
- Base revision: `2b7c1b397761bf5bd3cc42e5b39ec99314a75a96`.
- Architecture: SDXL LoRA, rank/alpha 16/16, U-Net-only.

## Intended use

This model is an unofficial, non-commercial fan experiment for generating static Doro-style reaction images. It is intended for local evaluation and integration testing of the Doro expression generator.

It is not an official character asset and must not be represented as official, licensed, or authorized. The maintainer's approval covers this repository release only and is not a grant of rights to Doro or any underlying source material.

## Recommended inference

- LoRA weight: 1.0 (product default after M2.2 freeze; 0.7 remains a weaker optional tier).
- Resolution: 1024×1024.
- Sampler: Euler a.
- Steps: 28.
- CFG: 6.5.
- Prompt starts with `drx_doro`.
- Negative prompt: `text, watermark, logo, signature, malformed body, extra limbs, missing legs, bad anatomy, blurry, low quality`.

## Training data

- Frozen version: `v1_20260716_r1_frozen`.
- Train: 72 images.
- Isolated test references: 18 images; never used for training.
- Train composition: 25 standard, 15 emotion, 20 action, 12 scene/prop.
- Exact duplicates: 0.
- dHash-256 near duplicates at distance ≤18: 0.
- Train/test source-family overlap: 0.
- Caption/trigger compliance: 90/90.
- Distribution state: internal evaluation only; no public distribution clearance.

## Training configuration

- 1024 aspect-ratio buckets.
- FP16, AdamW, U-Net learning rate `1e-4`.
- Batch size 1; gradient accumulation 4.
- PyTorch SDPA and gradient checkpointing.
- Seed `20260714`.
- Environment: PyTorch `2.9.1+rocm7.2.1`, HIP 7.2, AMD Radeon RX 9070 XT.

## Evaluation

The 1000-, 1500-, and 2000-step final checkpoints were compared with the same 30 prompts, seeds, and inference parameters. The selected 1500-step checkpoint won 24/30 direct comparisons.

- Identity pass: 30/30.
- Overall prompt pass: 25/30.
- Action/emotion pass: 13/15.
- Obvious anatomy errors: 2/30.
- Strict usable pass: 21/30.

The review is a model-assisted visual baseline; the human maintainer retains final authority.

## Limitations

- Rear views are unreliable.
- Props may attach to a nearby human or secondary subject instead of Doro.
- Extra people, hands, or duplicate Doro subjects can appear in difficult scenes.
- Cooking and holding a shovel are not consistently controlled.
- Anthropomorphic and costume bodies are intentionally represented in the frozen dataset and may appear during generation.
- Results are validated only with the pinned Animagine XL 4.0 revision and the documented inference protocol.

## Distribution boundary

The LoRA may be distributed only with the approved non-commercial M6 Windows installer; it must not be committed to normal Git history. The base model, training/test images, generated evaluations, latents, NPZ files, and raw logs are excluded. This Model Card does not grant rights to Doro or to any underlying source material and does not imply official authorization.
