"""Gradio 界面（M2–M3：运行时 / BYOK / 加字与导出）。

两栏生成流程保持不变；加字与导出为独立 CPU 模块，不经生成锁。
界面无水印开关；输出始终无水印。
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
import time
import webbrowser
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image

from dorofill.credentials import SessionCredentialStore
from dorofill.export_config import load_export_config
from dorofill.export_io import LocalHistoryStore, WATERMARK_ENABLED
from dorofill.fonts import resolve_font_path
from dorofill.generation import ASPECT_RATIOS, GenerateRequest, GenerationService
from dorofill.hardware.models import HardwareReport
from dorofill.hardware.service import HardwareEnvironmentService, format_report
from dorofill.inference.diffusers_lora import DiffusersPaths
from dorofill.model_manager.catalog import ModelCatalog
from dorofill.model_manager.manager import ModelManager
from dorofill.paths import layout_for
from dorofill.persistence.bootstrap import bootstrap_persistence
from dorofill.persistence.history_repo import record_generation
from dorofill.persistence.library_roots import models_loras_dirs
from dorofill.persistence.lora_resolve import resolve_lora_file
from dorofill.persistence.match import LoraMatchEvidenceV2
from dorofill.persistence.paths import is_frozen_runtime, resolve_user_data_paths
from dorofill.persistence.settings_repo import load_settings, merge_settings
from dorofill.registry import CharacterRegistry
from dorofill.runtime.config_migration import (
    migrate_runtime_settings,
    strip_comfy_fields_for_save,
)
from dorofill.runtime.diffusers_paths_resolve import resolve_diffusers_paths
from dorofill.runtime.local_engine import LocalEngine
from dorofill.runtime.modes import RuntimeMode
from dorofill.runtime.router import RouteDecision
from dorofill.runtime.settings_store import (
    DEFAULT_PRELOAD_MODEL_ON_STARTUP,
    PRELOAD_MODEL_ON_STARTUP_KEY,
    preload_enabled,
)
from dorofill.text_overlay import TextOverlayRequest
from dorofill.character_match import (
    build_match_evidence_for_lora_file,
    format_match_status_markdown,
)
from dorofill.generic_character import GENERIC_CHARACTER_ID
from dorofill.lora_metadata import read_safetensors_metadata
from dorofill.prompt_presentation import (
    build_prompt_presentation,
    fallback_presentation,
    format_prompt_summary_markdown,
    format_prompt_tags_markdown,
)
from dorofill.ui_builtin_assets import (
    build_builtin_asset_rows,
    format_builtin_asset_status_html,
    resolve_character_lora_asset,
)
from dorofill.ui_local_engine import validate_ui_lora_weight_for_engine
from dorofill.ui_prompt_preview import (
    PromptPreviewSnapshot,
    PromptPreviewState,
    build_preview_fingerprint,
    build_prompt_override_from_final_text,
    can_generate_from_preview,
    create_prompt_preview_snapshot,
    format_preview_metadata_line,
    mark_preview_stale_if_needed,
    prompt_preview_status_label,
)
from dorofill.ui_setup import (
    action_buttons_for_report,
    format_detect_status,
    format_status_pill,
    resolve_setup_guide,
    summary_for_report,
)

LOGGER = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_RESOURCE_ROOT = Path(__file__).resolve().parent / "_resources"
RESOURCE_ROOT = REPO_ROOT if (REPO_ROOT / "characters").is_dir() else PACKAGE_RESOURCE_ROOT
DEFAULT_CHARACTERS = RESOURCE_ROOT / "characters"
DEFAULT_CATALOG = RESOURCE_ROOT / "config" / "model_catalog.json"
DEFAULT_EXPORT_CONFIG = RESOURCE_ROOT / "config" / "export.json"
DEFAULT_HARDWARE_COMPATIBILITY = RESOURCE_ROOT / "config" / "hardware_compatibility.json"
DEFAULT_DATA_ROOT = resolve_user_data_paths().root
DEFAULT_HISTORY_ROOT = DEFAULT_DATA_ROOT / "history"

DEMO_ONLY_NOTICE = (
    "**CPU 配置/演示模式**：不会运行或模拟 SDXL，生成按钮已禁用。"
    "你仍可检测配置、查看内置资产就绪状态、上传本地样图、加字并导出 PNG/GIF/ZIP。"
)

UI_CSS = """
:root {
  --color-bg-page: #f7f2f5;
  --color-bg-card: #ffffff;
  --color-bg-soft: #fff9fb;
  --color-bg-brand-soft: #fdf2f8;
  --color-bg-brand: #fce7f3;
  --color-brand: #ec4899;
  --color-brand-hover: #db2777;
  --color-brand-active: #be185d;
  --color-text-primary: #242027;
  --color-text-secondary: #6f6670;
  --color-text-muted: #9b929b;
  --color-border: #e9e1e6;
  --color-divider: #f1eaee;
  --color-success: #16a34a;
  --color-success-bg: #f0fdf4;
  --color-warning-bg: #fffbeb;
  --color-danger: #dc2626;
  --color-danger-bg: #fef2f2;
  --radius-sm: 8px;
  --radius-md: 12px;
  --space-2: 8px;
  --space-3: 12px;
  --space-4: 16px;
  --space-5: 20px;
  --btn-h: 38px;
  --font-label: 14px;
}
:root, body, .gradio-container {
  font-family: "Microsoft YaHei", "PingFang SC", system-ui, -apple-system,
    "Segoe UI", Inter, BlinkMacSystemFont, sans-serif !important;
  color: var(--color-text-primary) !important;
  font-size: 14px !important;
}
html, body {
  height: auto !important;
  overflow-x: hidden !important;
  overflow-y: auto !important;
  margin: 0 !important;
}
/* Chromium / WebView2：保持可拖动的可见滚动条，避免双层裁切 */
* {
  scrollbar-width: thin;
  scrollbar-color: #d4a5b8 transparent;
}
*::-webkit-scrollbar {
  width: 12px !important;
  height: 12px !important;
}
*::-webkit-scrollbar-thumb {
  background: #d4a5b8 !important;
  border-radius: 8px !important;
  border: 3px solid transparent !important;
  background-clip: content-box !important;
}
*::-webkit-scrollbar-thumb:hover {
  background: #c4849e !important;
  background-clip: content-box !important;
}
*::-webkit-scrollbar-track {
  background: transparent !important;
}
.gradio-container, .gradio-container .prose, .gradio-container input,
.gradio-container textarea, .gradio-container select, .gradio-container button {
  font-size: 14px !important;
}
.gradio-container {
  width: 100% !important;
  max-width: min(1480px, 100%) !important;
  margin: 0 auto !important;
  background: var(--color-bg-page) !important;
  padding-top: 20px !important;
  padding-bottom: 28px !important;
  padding-left: clamp(20px, 2.8vw, 40px) !important;
  padding-right: clamp(20px, 2.8vw, 40px) !important;
  box-sizing: border-box !important;
}
.dorofill-app {
  background: transparent !important; gap: var(--space-4) !important; padding: 0 !important;
  width: 100% !important; max-width: 100% !important;
}
.dorofill-app.dorofill-settings {
  gap: var(--space-4) !important;
  max-width: min(1560px, 100%) !important;
  margin: 0 auto !important;
}

/* —— Header —— */
#dorofill-header {
  display: flex !important; align-items: center !important; margin: 0 !important;
  gap: 12px !important; flex-wrap: wrap !important;
}
.dorofill-header-brand {
  display: flex !important; align-items: center !important; gap: 10px !important;
  flex: 0 0 auto !important; min-width: 0 !important; margin: 0 !important;
  flex-wrap: nowrap !important;
}
.dorofill-header-logo {
  flex: 0 0 auto !important; width: 40px !important; max-width: 40px !important; margin: 0 !important;
}
.dorofill-header-logo, .dorofill-header-logo .image-container,
.dorofill-header-logo img {
  width: 40px !important; height: 40px !important; min-width: 40px !important;
  border-radius: 10px !important; overflow: hidden !important; padding: 0 !important;
  background: transparent !important; border: none !important; box-shadow: none !important;
}
.dorofill-header-title {
  flex: 0 0 auto !important; min-width: 10.5em !important; max-width: none !important;
  margin: 0 !important; justify-content: center !important;
}
.dorofill-title, .dorofill-title .prose, .dorofill-title h1 {
  white-space: nowrap !important; overflow: hidden !important; text-overflow: ellipsis !important;
}
.dorofill-title h1 {
  font-size: 20px !important; margin: 0 !important; color: var(--color-text-primary) !important;
  font-weight: 700 !important; letter-spacing: -0.02em !important; line-height: 1.2 !important;
}
.dorofill-header-status {
  display: flex !important; align-items: center !important; justify-content: flex-end !important;
  flex: 1 1 180px !important; min-width: 140px !important; margin: 0 !important;
}
.dorofill-header-actions {
  display: flex !important; align-items: center !important; justify-content: flex-end !important;
  flex: 0 0 auto !important; margin-left: auto !important;
}
.dorofill-header-actions button,
button.dorofill-btn-secondary {
  min-height: 36px !important; height: 36px !important; padding: 0 14px !important;
  border-radius: var(--radius-sm) !important; font-size: 13px !important; font-weight: 500 !important;
  background: var(--color-bg-card) !important; border: 1px solid var(--color-border) !important;
  color: var(--color-text-primary) !important; box-shadow: none !important;
}
.dorofill-header-actions button:hover,
button.dorofill-btn-secondary:hover {
  background: var(--color-bg-brand-soft) !important; border-color: #f0a8c8 !important;
}
.dorofill-status-pill,
.dorofill-status-pill.block,
.dorofill-status-pill .block,
.dorofill-status-pill .wrap {
  background: transparent !important; border: none !important; box-shadow: none !important;
  padding: 0 !important; margin: 0 !important; min-width: 0 !important;
}
.dorofill-status-pill-inner {
  display: inline-flex !important; align-items: center !important;
  border-radius: 999px !important;
  font-size: 13px !important; font-weight: 600 !important; line-height: 1.3 !important;
  padding: 6px 12px !important; text-align: left !important;
  white-space: nowrap !important; overflow: hidden !important; text-overflow: ellipsis !important;
  max-width: 100% !important; box-shadow: none !important;
}
.dorofill-status-pill .dorofill-status-pill-inner.dorofill-status-neutral {
  background: #ffffff !important; border: 1px solid var(--color-border) !important;
  color: var(--color-text-secondary) !important;
}
.dorofill-status-pill .dorofill-status-pill-inner.dorofill-status-success {
  background: var(--color-success-bg) !important; border: 1px solid #bbf7d0 !important;
  color: var(--color-success) !important;
}
.dorofill-status-pill .dorofill-status-pill-inner.dorofill-status-warning {
  background: var(--color-warning-bg) !important; border: 1px solid #fcd34d !important;
  color: #b45309 !important;
}
.dorofill-status-pill .dorofill-status-pill-inner.dorofill-status-brand {
  background: var(--color-bg-brand-soft) !important; border: 1px solid #f9a8d4 !important;
  color: var(--color-brand-active) !important;
}

/* —— Main two columns —— */
.dorofill-main-row {
  align-items: flex-start !important; gap: var(--space-4) !important; margin: 0 !important;
  flex-wrap: nowrap !important; flex-direction: row !important;
}
.dorofill-col-left {
  flex: 46 1 0 !important; min-width: 0 !important; max-width: none !important;
  width: auto !important;
}
.dorofill-col-right {
  flex: 54 1 0 !important; min-width: 0 !important; max-width: none !important;
  width: auto !important; gap: 12px !important;
}
.dorofill-col-right > .accordion {
  margin: 0 !important; border: 1px solid var(--color-border) !important;
  border-radius: var(--radius-sm) !important; overflow: hidden !important;
  background: var(--color-bg-card) !important;
}
.dorofill-col-right > .accordion > .label-wrap {
  min-height: 44px !important; height: auto !important; padding: 10px 12px !important;
  margin: 0 !important; align-items: center !important; font-size: 14px !important;
  font-weight: 600 !important;
}
.dorofill-col-right > .accordion .wrap {
  padding-top: 8px !important; padding-bottom: 8px !important;
}
.dorofill-card {
  background: var(--color-bg-card) !important; border: 1px solid var(--color-border) !important;
  border-radius: var(--radius-md) !important; padding: var(--space-4) !important;
  box-shadow: 0 1px 2px rgba(36, 32, 39, 0.04) !important; gap: var(--space-3) !important;
  height: auto !important; align-self: flex-start !important;
}
.dorofill-card .label-wrap {
  margin-bottom: 4px !important; font-size: var(--font-label) !important;
  color: var(--color-text-secondary) !important; font-weight: 500 !important;
  background: transparent !important; border: none !important; padding: 0 !important;
}
.dorofill-card .label-wrap span,
.dorofill-card [data-testid="block-info"] {
  color: var(--color-text-secondary) !important;
  background: transparent !important; border: none !important; box-shadow: none !important;
  padding: 0 !important; border-radius: 0 !important; font-size: var(--font-label) !important;
  font-weight: 500 !important; line-height: 1.4 !important;
}
.dorofill-choice-group { gap: 4px !important; margin-top: 0 !important; margin-bottom: 0 !important; }
.dorofill-choice-group [data-testid="block-info"] {
  color: var(--color-text-secondary) !important; font-size: 13px !important; font-weight: 500 !important;
  margin-bottom: 2px !important;
}
.dorofill-choice-group label {
  background: var(--color-bg-soft) !important; border: 1px solid var(--color-border) !important;
  color: var(--color-text-secondary) !important; border-radius: var(--radius-sm) !important;
  min-height: 28px !important; padding: 2px 10px !important; font-size: 12px !important;
}
.dorofill-choice-group label:has(input:checked),
.dorofill-choice-group label.selected {
  background: var(--color-bg-brand-soft) !important; border-color: #f0a8c8 !important;
  color: var(--color-brand-active) !important;
}
.dorofill-hint { margin: 0 !important; color: var(--color-text-muted) !important; font-size: 12px !important; }
.dorofill-hint p { margin: 0 !important; }
.dorofill-character { opacity: 0.92 !important; margin-top: 2px !important; margin-bottom: 0 !important; }
.dorofill-character [data-testid="block-info"],
.dorofill-character .label-wrap span {
  color: var(--color-text-muted) !important; font-size: 13px !important; font-weight: 500 !important;
}
.dorofill-status {
  margin: 0 !important; min-height: 0 !important;
}
.dorofill-status textarea {
  min-height: 28px !important; max-height: 40px !important;
  padding: 4px 8px !important; font-size: 12px !important;
  color: var(--color-text-muted) !important;
  background: transparent !important; border: 1px solid transparent !important;
  border-radius: var(--radius-sm) !important; box-shadow: none !important;
}
.dorofill-status:has(textarea:placeholder-shown) [data-testid="block-info"],
.dorofill-status:has(textarea:placeholder-shown) .label-wrap {
  display: none !important;
}
.dorofill-status:has(textarea:placeholder-shown) textarea {
  min-height: 0 !important; max-height: 0 !important; height: 0 !important;
  padding: 0 !important; margin: 0 !important; border: none !important;
  opacity: 0 !important; overflow: hidden !important;
}
.dorofill-status:has(textarea:not(:placeholder-shown)) textarea {
  color: var(--color-text-secondary) !important;
  background: var(--color-bg-soft) !important; border: 1px solid var(--color-border) !important;
  min-height: 36px !important; max-height: 56px !important; opacity: 1 !important;
}
.dorofill-scene { margin-top: 2px !important; }
.dorofill-scene [data-testid="block-info"],
.dorofill-scene .label-wrap span {
  color: var(--color-text-primary) !important; font-size: 15px !important; font-weight: 650 !important;
}
.dorofill-scene textarea,
.dorofill-scene input {
  min-height: 48px !important; font-size: 15px !important; line-height: 1.45 !important;
  border: 1.5px solid #f0a8c8 !important; background: #fff !important;
  border-radius: var(--radius-sm) !important;
}
.dorofill-scene textarea:focus,
.dorofill-scene input:focus {
  border-color: var(--color-brand) !important;
  box-shadow: 0 0 0 3px rgba(236, 72, 153, 0.12) !important;
}
.dorofill-guide {
  margin: 0 !important; gap: 0 !important;
}
.dorofill-guide textarea,
.dorofill-guide input {
  min-height: 36px !important; font-size: 14px !important; font-weight: 600 !important;
  color: var(--color-text-primary) !important; background: var(--color-bg-soft) !important;
  border: 1px solid var(--color-divider) !important; border-radius: var(--radius-sm) !important;
}
.dorofill-guide [data-testid="block-info"],
.dorofill-guide .label-wrap {
  display: none !important;
}

/* —— Buttons / export —— */
.dorofill-btn-row {
  align-items: stretch !important; gap: var(--space-2) !important; margin: 0 !important;
  flex-wrap: nowrap !important;
}
.dorofill-btn-row > * { flex: 1 1 0 !important; min-width: 0 !important; }
.dorofill-btn-row button,
.dorofill-export-primary button,
.dorofill-export-secondary button {
  min-height: var(--btn-h) !important; height: var(--btn-h) !important; width: 100% !important;
  border-radius: var(--radius-sm) !important; font-size: 13px !important;
}
.dorofill-export-primary button,
button.dorofill-export-primary {
  background: var(--color-bg-brand-soft) !important; border: 1.5px solid var(--color-brand) !important;
  color: var(--color-brand-active) !important; font-weight: 650 !important;
}
.dorofill-export-primary button:hover,
button.dorofill-export-primary:hover {
  background: var(--color-bg-brand) !important; border-color: var(--color-brand-hover) !important;
}
.dorofill-export-secondary button,
button.dorofill-export-secondary {
  background: var(--color-bg-card) !important; border: 1px solid var(--color-border) !important;
  color: var(--color-text-primary) !important; font-weight: 500 !important;
}
.dorofill-export-secondary button:hover,
button.dorofill-export-secondary:hover {
  background: var(--color-bg-soft) !important; border-color: #f0a8c8 !important;
}
button.dorofill-generate {
  background: var(--color-brand) !important; border: none !important; color: #fff !important;
  font-size: 16px !important; font-weight: 700 !important; letter-spacing: 0.02em !important;
  border-radius: var(--radius-sm) !important; min-height: 48px !important; height: 48px !important;
  margin-top: 4px !important; box-shadow: 0 2px 8px rgba(236, 72, 153, 0.22) !important;
}
button.dorofill-generate:hover { background: var(--color-brand-hover) !important; }
button.dorofill-btn-inline {
  width: auto !important; min-width: 96px !important; flex: 0 0 auto !important;
  background: var(--color-bg-card) !important; border: 1px solid var(--color-border) !important;
  color: var(--color-text-primary) !important;
}

/* —— Preview —— */
.dorofill-preview-wrap {
  position: relative !important; min-height: 280px !important; max-height: none !important;
  margin: 0 !important; gap: 0 !important;
}
.dorofill-preview-wrap > .block:has(.dorofill-preview-empty) {
  position: absolute !important; top: 28px !important; left: 0 !important; right: 0 !important;
  bottom: 0 !important; z-index: 2 !important; height: auto !important; min-height: 240px !important;
  margin: 0 !important; padding: 0 !important; border: none !important; background: transparent !important;
  box-shadow: none !important; pointer-events: none !important;
}
.dorofill-preview-wrap > .block:has(.dorofill-preview-empty) .html-container,
.dorofill-preview-wrap > .block:has(.dorofill-preview-empty) .prose {
  height: 100% !important; min-height: 240px !important; margin: 0 !important; padding: 0 !important;
  background: transparent !important; border: none !important;
}
.dorofill-preview-empty {
  position: relative !important; display: flex !important; flex-direction: column !important;
  align-items: center !important; justify-content: flex-start !important;
  pointer-events: none !important; text-align: center !important;
  background: var(--color-bg-soft) !important; border: 1px solid #f3d0e0 !important;
  border-radius: var(--radius-sm) !important; padding: 40px 20px 20px !important;
  height: 100% !important; min-height: 240px !important; box-sizing: border-box !important;
  gap: 10px !important;
}
.dorofill-preview-empty .icon {
  font-size: 56px !important; line-height: 1 !important; color: #f0a8c8 !important; margin: 0 0 2px !important;
}
.dorofill-preview-empty .title {
  font-size: 16px !important; font-weight: 700 !important; color: var(--color-text-primary) !important;
  margin: 0 !important;
}
.dorofill-preview-empty .sub {
  font-size: 13px !important; color: var(--color-text-secondary) !important; line-height: 1.5 !important;
  max-width: 220px !important; margin: 0 auto !important;
}
/* Hide empty when preview shows a real image (non-empty src) or canvas */
.dorofill-preview-wrap:has(.dorofill-preview img[src]:not([src=""])) > .block:has(.dorofill-preview-empty),
.dorofill-preview-wrap:has(.dorofill-preview canvas) > .block:has(.dorofill-preview-empty) {
  display: none !important;
}
.dorofill-preview {
  min-height: 260px !important; max-height: 380px !important;
  position: relative !important; z-index: 1 !important;
}
.dorofill-preview .image-container {
  border-radius: var(--radius-sm) !important; background: var(--color-bg-soft) !important;
  border: 1px solid #f3d0e0 !important; min-height: 240px !important;
  display: flex !important; align-items: center !important; justify-content: center !important;
}
.dorofill-preview img {
  border-radius: var(--radius-sm) !important; object-fit: contain !important;
  max-width: 100% !important; max-height: 360px !important; width: auto !important; height: auto !important;
}
.dorofill-preview .empty, .dorofill-preview .upload-container {
  background: transparent !important; border: none !important; min-height: 240px !important;
  opacity: 0 !important; pointer-events: none !important;
}

/* —— Advanced / Overlay groups —— */
.dorofill-group-title {
  margin: 8px 0 6px !important; padding: 0 0 4px !important;
  font-size: 14px !important; font-weight: 650 !important; color: var(--color-text-primary) !important;
  border-bottom: 1px solid var(--color-divider) !important; line-height: 1.4 !important;
}
.dorofill-group-title:first-child { margin-top: 0 !important; }
.dorofill-seed-row {
  align-items: flex-end !important; gap: var(--space-2) !important; margin: 0 !important;
}
.dorofill-advanced .block, .dorofill-overlay .block {
  padding-top: 2px !important; padding-bottom: 2px !important;
}
.dorofill-advanced input[type="range"],
.dorofill-overlay input[type="range"] {
  margin: 2px 0 !important;
}
.dorofill-advanced textarea {
  min-height: 64px !important; max-height: 96px !important;
}

/* —— Local album upload —— */
.dorofill-upload .image-container,
.dorofill-upload .upload-container,
.dorofill-upload [data-testid="image"] {
  min-height: 148px !important; max-height: 170px !important;
  background: var(--color-bg-soft) !important; border: 1px dashed #f0d0de !important;
  border-radius: var(--radius-sm) !important;
  display: flex !important; align-items: center !important; justify-content: center !important;
}
.dorofill-upload .empty {
  display: flex !important; flex-direction: column !important; align-items: center !important;
  justify-content: center !important; gap: 8px !important; opacity: 1 !important;
  pointer-events: auto !important; min-height: 148px !important; padding: 16px !important;
  background: transparent !important; border: none !important; text-align: center !important;
}
.dorofill-upload .empty svg { width: 28px !important; height: 28px !important; opacity: 0.5 !important; }
.dorofill-upload .empty img[alt],
.dorofill-upload .empty .icon-wrap,
.dorofill-upload .empty img:not([src*="data:"]):not([src^="blob:"]) {
  display: none !important;
}
.dorofill-upload .empty h4,
.dorofill-upload .empty .or,
.dorofill-upload .empty span,
.dorofill-upload .empty p {
  font-size: 14px !important; color: var(--color-text-secondary) !important;
  margin: 0 !important; text-align: center !important; line-height: 1.4 !important;
}
.dorofill-upload:has(img[src]:not([src=""])) .empty {
  display: none !important;
}
.dorofill-upload img {
  object-fit: contain !important; max-height: 150px !important;
}

/* —— History empty —— */
.dorofill-history-empty {
  display: flex !important; flex-direction: column !important; align-items: center !important;
  justify-content: center !important; gap: 8px !important; text-align: center !important;
  padding: 20px 12px !important; background: var(--color-bg-soft) !important;
  border: 1px dashed #f0c4d8 !important; border-radius: var(--radius-sm) !important;
  min-height: 100px !important; margin-bottom: 8px !important;
}
.dorofill-history-empty .icon {
  font-size: 28px !important; color: #f0a8c8 !important; line-height: 1 !important;
}
.dorofill-history-empty .title {
  font-size: 14px !important; font-weight: 650 !important; color: var(--color-text-primary) !important;
}
.dorofill-history-empty .sub {
  font-size: 12px !important; color: var(--color-text-secondary) !important;
}
.dorofill-history:has(.thumbnail-item) .dorofill-history-empty,
.dorofill-history:has(img[src]:not([src=""])) .dorofill-history-empty {
  display: none !important;
}

/* —— Settings —— */
.dorofill-settings { gap: var(--space-4) !important; max-width: 100% !important; }
.dorofill-settings-header {
  display: flex !important; align-items: center !important; justify-content: space-between !important;
  gap: var(--space-4) !important; margin: 0 !important; flex-wrap: wrap !important;
}
.dorofill-settings-title h2 {
  margin: 0 !important; font-size: 20px !important; font-weight: 700 !important;
  color: var(--color-text-primary) !important; line-height: 1.3 !important;
}
.dorofill-settings-title p {
  margin: 6px 0 0 !important; font-size: 14px !important; line-height: 1.5 !important;
  color: var(--color-text-secondary) !important;
}
.dorofill-settings-header button {
  min-height: 40px !important; height: 40px !important; padding: 0 16px !important;
  border-radius: var(--radius-sm) !important; font-size: 14px !important; font-weight: 600 !important;
  background: var(--color-brand) !important; border: 1px solid var(--color-brand) !important;
  color: #fff !important; width: auto !important; flex: 0 0 auto !important;
}
.dorofill-settings-header button:hover { background: var(--color-brand-hover) !important; border-color: var(--color-brand-hover) !important; }
.dorofill-setup-band {
  background: var(--color-bg-card) !important; border: 1px solid var(--color-border) !important;
  border-radius: var(--radius-md) !important; padding: var(--space-4) !important;
  box-shadow: 0 1px 2px rgba(36, 32, 39, 0.04) !important; gap: var(--space-3) !important;
}
.dorofill-setup-band-head {
  display: flex !important; align-items: center !important; justify-content: space-between !important;
  gap: var(--space-3) !important; margin: 0 0 var(--space-2) !important; flex-wrap: wrap !important;
}
.dorofill-setup-band-head h3 {
  margin: 0 !important; font-size: 16px !important; font-weight: 650 !important;
  color: var(--color-text-primary) !important;
}
.dorofill-badge {
  display: inline-flex !important; align-items: center !important; gap: 4px !important;
  padding: 4px 10px !important; border-radius: 999px !important; font-size: 13px !important;
  font-weight: 600 !important; line-height: 1.4 !important; white-space: nowrap !important;
}
.dorofill-badge-brand { background: var(--color-bg-brand) !important; color: var(--color-brand-active) !important; }
.dorofill-badge-success { background: var(--color-success-bg) !important; color: var(--color-success) !important; }
.dorofill-badge-danger { background: var(--color-danger-bg) !important; color: var(--color-danger) !important; }
.dorofill-setup-summary {
  display: flex !important; flex-direction: column !important; gap: 8px !important;
  padding: 12px 14px !important; background: var(--color-bg-soft) !important;
  border: 1px solid var(--color-border) !important; border-radius: var(--radius-sm) !important;
  color: var(--color-text-primary) !important; opacity: 1 !important;
}
.dorofill-setup-summary-wrap,
.dorofill-setup-summary-wrap .html-container,
.dorofill-setup-band .html-container,
.dorofill-detect-status-wrap,
.dorofill-detect-status-wrap .html-container {
  color: var(--color-text-primary) !important; opacity: 1 !important;
  background: transparent !important; border: none !important; padding: 0 !important;
}
.dorofill-setup-summary-wrap *, .dorofill-setup-summary * { opacity: 1 !important; }
.dorofill-setup-lead {
  margin: 0 !important; color: var(--color-text-primary) !important;
  font-size: 15px !important; font-weight: 650 !important; line-height: 1.5 !important;
}
.dorofill-setup-line, .dorofill-setup-next {
  margin: 0 !important; display: flex !important; flex-wrap: wrap !important;
  gap: 6px 12px !important; align-items: baseline !important;
  color: var(--color-text-primary) !important; font-size: 14px !important; line-height: 1.55 !important;
}
.dorofill-setup-summary .k {
  color: var(--color-text-secondary) !important; font-weight: 600 !important;
  min-width: 4.5em !important; flex: 0 0 auto !important; font-size: 13px !important;
}
.dorofill-setup-summary .v {
  color: var(--color-text-primary) !important; font-weight: 500 !important; font-size: 14px !important;
}
.dorofill-setup-steps {
  display: flex !important; flex-wrap: wrap !important; gap: var(--space-2) !important;
  margin: var(--space-2) 0 0 !important; padding: 0 !important; list-style: none !important;
}
.dorofill-setup-steps li {
  display: inline-flex !important; align-items: center !important; gap: 6px !important;
  background: var(--color-bg-brand-soft) !important; border: 1px solid var(--color-border) !important;
  color: var(--color-text-secondary) !important; border-radius: 999px !important;
  font-size: 13px !important; font-weight: 500 !important;
  padding: 5px 12px !important; margin: 0 !important;
}
.dorofill-setup-steps li::before {
  content: attr(data-step) !important; display: inline-flex !important;
  align-items: center !important; justify-content: center !important;
  width: 18px !important; height: 18px !important; border-radius: 999px !important;
  background: var(--color-brand) !important; color: #fff !important; font-size: 11px !important;
  font-weight: 700 !important;
}
.dorofill-detect-panel {
  display: flex !important; flex-direction: column !important; gap: var(--space-2) !important;
  margin: 0 !important; padding: 10px 12px !important;
  background: var(--color-bg-soft) !important; border: 1px solid var(--color-border) !important;
  border-radius: var(--radius-sm) !important;
}
.dorofill-detect-row, .dorofill-setup-actions, .dorofill-diag-row {
  align-items: center !important; gap: var(--space-2) !important; margin: 0 !important; flex-wrap: wrap !important;
}
.dorofill-detect-row button {
  min-height: 40px !important; height: 40px !important; padding: 0 18px !important;
  border-radius: var(--radius-sm) !important; font-size: 14px !important; font-weight: 600 !important;
  background: var(--color-brand) !important; border: 1px solid var(--color-brand) !important; color: #fff !important;
  width: auto !important; flex: 0 0 auto !important;
}
.dorofill-detect-row button:hover { background: var(--color-brand-hover) !important; }
.dorofill-detect-status {
  display: flex !important; align-items: flex-start !important; gap: 10px !important;
  margin: 0 !important; min-height: 44px !important;
}
.dorofill-detect-icon {
  width: 22px !important; height: 22px !important; line-height: 22px !important;
  text-align: center !important; font-size: 16px !important; flex: 0 0 auto !important;
  color: var(--color-brand) !important; margin-top: 1px !important;
}
.dorofill-detect-done .dorofill-detect-icon { color: var(--color-success) !important; }
.dorofill-detect-idle .dorofill-detect-icon { color: var(--color-text-muted) !important; }
.dorofill-detect-copy {
  display: flex !important; flex-direction: column !important; gap: 2px !important;
  color: var(--color-text-primary) !important; font-size: 14px !important; line-height: 1.45 !important;
}
.dorofill-detect-copy strong { font-weight: 650 !important; color: var(--color-text-primary) !important; font-size: 14px !important; }
.dorofill-detect-elapsed {
  color: var(--color-text-secondary) !important; font-size: 13px !important; font-weight: 500 !important;
}
.dorofill-setup-actions button,
.dorofill-diag-row button {
  min-height: var(--btn-h) !important; height: var(--btn-h) !important;
  padding: 0 12px !important; border-radius: var(--radius-sm) !important;
  font-size: 13px !important; font-weight: 500 !important;
  background: var(--color-bg-card) !important; border: 1px solid var(--color-border) !important;
  color: var(--color-text-primary) !important; box-shadow: none !important;
  flex: 0 1 auto !important; width: auto !important;
}
.dorofill-setup-actions button:hover,
.dorofill-diag-row button:hover {
  background: var(--color-bg-brand-soft) !important; border-color: #f0a8c8 !important;
}
.dorofill-setup-actions button:disabled {
  opacity: 0.58 !important; background: #f5f0f2 !important; color: #7a727a !important;
  border-color: #e5dde2 !important;
}
.dorofill-action-msg textarea, .dorofill-asset-msg textarea {
  background: var(--color-bg-soft) !important; border: 1px solid var(--color-border) !important;
  min-height: 40px !important; max-height: 56px !important;
  font-size: 13px !important; color: var(--color-text-secondary) !important; border-radius: var(--radius-sm) !important;
}
.dorofill-settings .accordion,
.dorofill-settings .label-wrap span {
  color: var(--color-text-primary) !important;
}
.dorofill-settings > .accordion {
  background: var(--color-bg-card) !important; border: 1px solid var(--color-border) !important;
  border-radius: var(--radius-md) !important; overflow: hidden !important;
}
.dorofill-settings > .accordion > .label-wrap {
  padding: 14px 16px !important; background: var(--color-bg-card) !important;
  font-size: 15px !important;
}
.dorofill-settings > .accordion > .label-wrap:hover {
  background: var(--color-bg-brand-soft) !important;
}
.dorofill-mode-section .dorofill-group-title { margin-top: 14px !important; }
.dorofill-mode-section input, .dorofill-mode-section textarea {
  min-height: 40px !important; font-size: 14px !important;
}

/* Assets */
.dorofill-asset-section > .label-wrap {
  margin-bottom: 0 !important; padding: 14px 16px !important;
  background: var(--color-bg-card) !important; border-bottom: 1px solid var(--color-divider) !important;
  font-size: 15px !important;
}
.dorofill-asset-shell {
  background: var(--color-bg-card) !important; border: none !important;
  border-radius: 0 0 var(--radius-md) var(--radius-md) !important;
  padding: var(--space-4) !important; gap: var(--space-3) !important; box-shadow: none !important;
}
.dorofill-asset-tip {
  margin: 0 !important; padding: 12px 14px !important;
  background: var(--color-bg-brand-soft) !important; border: 1px solid var(--color-border) !important;
  border-radius: var(--radius-sm) !important; color: var(--color-text-secondary) !important;
  font-size: 14px !important; line-height: 1.55 !important;
}
.dorofill-asset-tip p { margin: 0 !important; }
.dorofill-asset-tip code {
  font-family: ui-monospace, Consolas, monospace !important; font-size: 13px !important;
  background: var(--color-bg-card) !important; padding: 1px 5px !important; border-radius: 4px !important;
}
.dorofill-asset-panel {
  background: var(--color-bg-soft) !important; border: 1px solid var(--color-border) !important;
  border-radius: var(--radius-md) !important; padding: var(--space-4) !important; gap: var(--space-3) !important;
}
.dorofill-asset-toolbar,
.dorofill-asset-actions,
.dorofill-asset-head-row {
  align-items: center !important; gap: var(--space-2) !important; margin: 0 !important;
}
.dorofill-asset-section button,
.dorofill-asset-shell button {
  min-height: var(--btn-h) !important; height: var(--btn-h) !important;
  padding: 0 12px !important; border: 1px solid var(--color-border) !important;
  background: var(--color-bg-card) !important; color: var(--color-text-primary) !important;
  border-radius: var(--radius-sm) !important; box-shadow: none !important; font-size: 13px !important;
  font-weight: 500 !important;
}
.dorofill-asset-section button:hover {
  background: var(--color-bg-brand-soft) !important; border-color: #f0a8c8 !important;
}
.dorofill-asset-import button.secondary,
.dorofill-asset-import button.primary {
  background: var(--color-brand) !important; border-color: var(--color-brand) !important; color: #fff !important;
}
.dorofill-asset-md {
  overflow-x: auto !important; margin: 0 !important;
  border: 1px solid #f0e4ea !important; border-radius: var(--radius-sm) !important;
  background: var(--color-bg-card) !important; box-shadow: none !important;
}
.dorofill-asset-md table {
  width: 100% !important; border-collapse: collapse !important; border-spacing: 0 !important;
  font-size: 14px !important; line-height: 1.45 !important; margin: 0 !important;
  border: 0 !important; outline: none !important; box-shadow: none !important;
}
.dorofill-asset-md th, .dorofill-asset-md td {
  border: 0 !important; border-bottom: 1px solid #f3ecef !important;
  border-left: 0 !important; border-right: 0 !important;
  padding: 14px 14px !important; text-align: left !important; vertical-align: middle !important;
  color: var(--color-text-primary) !important; outline: none !important;
  max-width: 240px !important; overflow: hidden !important; text-overflow: ellipsis !important;
  white-space: nowrap !important; background: transparent !important; box-shadow: none !important;
  font-size: 14px !important;
}
.dorofill-asset-md tr:last-child td { border-bottom: none !important; }
.dorofill-asset-md th {
  background: #fdf2f8 !important; color: var(--color-text-secondary) !important;
  font-weight: 700 !important; font-size: 13px !important;
  border-bottom: 1px solid #f0e4ea !important;
}
.dorofill-asset-md tr:hover td { background: var(--color-bg-soft) !important; }
.dorofill-asset-md .empty {
  color: var(--color-text-muted) !important; text-align: left !important;
  padding: 14px !important; font-size: 14px !important; white-space: normal !important;
}
.dorofill-asset-head {
  display: flex !important; align-items: center !important; gap: var(--space-2) !important;
  margin: 0 !important; font-size: 15px !important; font-weight: 650 !important;
  color: var(--color-text-primary) !important; line-height: var(--btn-h) !important;
  min-height: var(--btn-h) !important;
}
.dorofill-asset-resources {
  display: grid !important; grid-template-columns: 1fr 1fr !important; gap: var(--space-4) !important;
  align-items: stretch !important;
}
.dorofill-asset-resources > .dorofill-asset-panel {
  display: flex !important; flex-direction: column !important; gap: var(--space-3) !important;
  padding: var(--space-4) !important; min-height: 100% !important;
}
.dorofill-asset-resources .dorofill-asset-head-row {
  align-items: center !important; justify-content: space-between !important;
  gap: var(--space-2) !important; margin: 0 !important; min-height: var(--btn-h) !important;
}
.dorofill-asset-resources .dorofill-asset-head-row button {
  min-width: 132px !important; height: var(--btn-h) !important; flex: 0 0 auto !important;
}
.dorofill-danger-zone {
  margin-top: var(--space-2) !important; padding: 12px !important;
  border: 1px solid #fecaca !important; background: #fff7f7 !important;
  border-radius: var(--radius-sm) !important; gap: 8px !important;
}
.dorofill-danger-title {
  margin: 0 !important; font-size: 14px !important; font-weight: 650 !important;
  color: var(--color-danger) !important; line-height: 1.4 !important;
}
.dorofill-danger-hint {
  margin: 0 !important; font-size: 12px !important; color: var(--color-text-secondary) !important;
  line-height: 1.45 !important;
}
.dorofill-danger-zone .label-wrap span,
.dorofill-danger-zone [data-testid="block-info"] {
  color: var(--color-text-secondary) !important; font-size: 13px !important;
}
.dorofill-danger-zone button.dorofill-btn-danger,
button.dorofill-btn-danger {
  color: #fff !important; border-color: var(--color-danger) !important;
  background: var(--color-danger) !important; width: auto !important; min-width: 96px !important;
  flex: 0 0 auto !important;
}
.dorofill-btn-danger:hover {
  background: #b91c1c !important; border-color: #b91c1c !important; color: #fff !important;
}
.dorofill-asset-section .block, .dorofill-asset-section .form,
.dorofill-asset-shell .block, .dorofill-asset-shell .form {
  padding: 0 !important; margin: 0 !important; background: transparent !important;
  border: none !important; box-shadow: none !important;
}
.dorofill-asset-section .label-wrap {
  margin-bottom: 4px !important; font-size: 13px !important; color: var(--color-text-secondary) !important;
}
.dorofill-asset-import {
  border: 1px dashed #f0a8c8 !important; background: var(--color-bg-brand-soft) !important;
  border-radius: var(--radius-sm) !important; padding: 14px !important; gap: 12px !important;
}
.dorofill-asset-import > .label-wrap { margin-bottom: 8px !important; }
.dorofill-import-stack { gap: 12px !important; margin: 0 !important; }
.dorofill-import-actions {
  align-items: flex-end !important; gap: 12px !important; margin: 0 !important; flex-wrap: wrap !important;
}
.dorofill-import-actions > *:last-child { margin-left: auto !important; }
.dorofill-asset-import .upload-container,
.dorofill-asset-import [data-testid="file-upload"],
.dorofill-asset-import .wrap.center.full,
.dorofill-asset-import .center.bounded,
.dorofill-asset-import .file-preview {
  min-height: 56px !important; max-height: none !important;
  padding: 10px 12px !important; border-radius: var(--radius-sm) !important;
  border-color: #f0a8c8 !important; background: var(--color-bg-card) !important;
}
.dorofill-settings input:focus, .dorofill-settings textarea:focus,
.dorofill-settings select:focus, .dorofill-asset-shell input:focus {
  border-color: var(--color-brand) !important; box-shadow: 0 0 0 3px rgba(236, 72, 153, 0.15) !important;
}

/* —— Responsive —— */
@media (max-width: 1024px) {
  .dorofill-col-left { flex-basis: 46% !important; }
  .dorofill-col-right { flex-basis: 54% !important; }
  .dorofill-header-status { flex-basis: 100% !important; justify-content: flex-start !important; order: 3 !important; }
  .dorofill-header-actions { order: 2 !important; margin-left: auto !important; }
  .dorofill-header-brand { order: 1 !important; }
  .dorofill-asset-resources { grid-template-columns: 1fr !important; }
}
@media (max-width: 800px) {
  .dorofill-main-row { flex-direction: column !important; flex-wrap: nowrap !important; }
  .dorofill-col-left, .dorofill-col-right {
    flex: 1 1 auto !important; width: 100% !important; max-width: 100% !important;
  }
  .dorofill-btn-row { flex-wrap: wrap !important; }
  .dorofill-btn-row > * { flex: 1 1 30% !important; }
  .gradio-container {
    padding-left: 16px !important; padding-right: 16px !important;
  }
}
@media (max-width: 700px) {
  .dorofill-settings-header { flex-direction: column !important; align-items: stretch !important; }
  .dorofill-settings-header button { width: 100% !important; }
  .dorofill-header-title { min-width: 0 !important; }
}
@media (prefers-reduced-motion: reduce) {
  .dorofill-settings * { transition: none !important; }
}
footer, .svelte-1ipelgc { display: none !important; }
"""



def resolve_branding_dir() -> Path:
    candidates = [
        REPO_ROOT / "assets" / "branding",
        PACKAGE_RESOURCE_ROOT / "branding",
        RESOURCE_ROOT / "branding",
        Path(sys.executable).resolve().parent / "resources" / "branding",
    ]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "resources" / "branding")
    for path in candidates:
        if (path / "doro-header.png").is_file() or (path / "doro-icon.png").is_file():
            return path
    return candidates[0]

MODE_CHOICES = [
    RuntimeMode.AUTO.ui_label(),
    RuntimeMode.LOCAL.ui_label(),
    RuntimeMode.CLOUD.ui_label(),
]

KEY_NOTICE_LOCAL = "Hugging Face Key 仅保存在当前会话内存，不写盘。"
KEY_NOTICE_PUBLIC = "公共页：Key 会经过本服务端再转发；请用可轮换密钥，结束后清除。"


def _character_choices(registry: CharacterRegistry) -> list[tuple[str, str]]:
    choices = [
        (f"{c.display_name} ({c.id})", c.id)
        for c in registry.list_characters()
        if c.id != GENERIC_CHARACTER_ID
    ]
    choices.append(("通用（未识别专属配置）", GENERIC_CHARACTER_ID))
    return choices


def _matchable_characters(registry: CharacterRegistry) -> list:
    return [
        c for c in registry.list_characters() if c.id != GENERIC_CHARACTER_ID
    ]


def _preset_choices(mapping: dict[str, str]) -> list[str]:
    return list(mapping.keys())


def _default_action_choice(actions: list[str]) -> str | None:
    """动作控件默认选「无指定动作」，绝不默认具体动作首项。"""
    if not actions:
        return None
    for key in ("无指定动作", "无", "None", "none"):
        if key in actions:
            return key
    return None


def pack_generate_ui_outputs(
    *,
    image: Image.Image | None,
    message: str,
    last_image: Image.Image | None,
    history_images: list[Any],
    keep_last_on_empty: bool = False,
) -> tuple[Image.Image | None, str, Image.Image | None, list[Any]]:
    """生成事件唯一 UI 回写：预览图、状态文案、last_image state、历史。

    不包含 Final Prompt / 参数控件 / Preview 状态机。
    """
    out_image = last_image if (keep_last_on_empty and image is None) else image
    return out_image, message, out_image, history_images


def character_presentation_label_tuples(
    character: Any,
) -> tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str, str], ...]]:
    """从角色包读取可选外观/展示标签；未配置则为空（不继承 Doro 约束）。"""
    appearance = tuple(
        (item.match, item.label_zh)
        for item in getattr(character.prompt, "appearance_labels_zh", ()) or ()
    )
    presentation = tuple(
        (item.match, item.category, item.label_zh)
        for item in getattr(character.prompt, "presentation_labels_zh", ()) or ()
    )
    return appearance, presentation


def render_prompt_presentation_outputs(
    *,
    display_name: str,
    final_positive: str,
    final_negative: str,
    snapshot: PromptPreviewSnapshot | None,
    appearance_labels: tuple[tuple[str, str], ...] = (),
    presentation_labels: tuple[tuple[str, str, str], ...] = (),
) -> tuple[str, str]:
    """UI 边界：组装中文摘要/标签 Markdown；异常时降级，不抛到 Preview/Generate。"""
    try:
        has_preview = snapshot is not None
        presentation = build_prompt_presentation(
            display_name=display_name or "",
            final_positive=final_positive or "",
            final_negative=final_negative or "",
            snapshot_positive=None if snapshot is None else snapshot.positive,
            snapshot_negative=None if snapshot is None else snapshot.negative,
            matched_hits=() if snapshot is None else snapshot.matched_hits,
            template_tags=() if snapshot is None else snapshot.template_tags,
            emotion_key=None if snapshot is None else snapshot.emotion_key,
            action_key=None if snapshot is None else snapshot.action_key,
            appearance_labels=appearance_labels,
            presentation_labels=presentation_labels,
            has_preview=has_preview,
        )
    except Exception:
        LOGGER.exception("prompt presentation failed; using fallback")
        presentation = fallback_presentation()
    return (
        format_prompt_summary_markdown(presentation),
        format_prompt_tags_markdown(presentation.tags_zh),
    )


def build_app(
    *,
    characters_root: Path | Sequence[Path] = DEFAULT_CHARACTERS,
    mock: bool = False,
    mock_force: bool = False,
    demo_only: bool = False,
    deployment: str = "local",
    data_root: Path = DEFAULT_DATA_ROOT,
    catalog_path: Path = DEFAULT_CATALOG,
    export_config_path: Path = DEFAULT_EXPORT_CONFIG,
    history_root: Path = DEFAULT_HISTORY_ROOT,
    resource_root: Path = RESOURCE_ROOT,
    hardware_compatibility_path: Path = DEFAULT_HARDWARE_COMPATIBILITY,
    diffusers_paths: DiffusersPaths | None = None,
) -> Any:
    import gradio as gr

    roots = [characters_root] if isinstance(characters_root, Path) else list(characters_root)
    primary_characters_root = Path(roots[0])
    # Prefer repo/install characters dir that actually contains character.json sources
    characters_source = primary_characters_root
    has_json = characters_source.is_dir() and any(
        characters_source.glob("*/character.json")
    )
    if not has_json:
        alt = REPO_ROOT / "characters"
        if alt.is_dir() and any(alt.glob("*/character.json")):
            characters_source = alt

    legacy_root = REPO_ROOT / "DoroToolData"
    persistence = bootstrap_persistence(
        user_data=Path(data_root),
        characters_source=characters_source,
        legacy_data_root=legacy_root if legacy_root.is_dir() else None,
        release=is_frozen_runtime(),
        library_root_candidates=[
            legacy_root / "models",
            REPO_ROOT / "models",
            Path(data_root) / "models",
        ],
    )
    registry = persistence.registry
    config_snapshot = persistence.snapshot
    if len([c for c in registry.ids() if c != GENERIC_CHARACTER_ID]) == 0:
        raise RuntimeError(
            "no valid characters in builtin.db; run scripts/build_builtin_db.py "
            "(dev) or ship resources/builtin.db (release)"
        )
    if persistence.safe_mode:
        LOGGER.error("persistence safe mode: %s", persistence.safe_mode_message)

    # Models stay under library_roots (e.g. DoroToolData/models or install models).
    # Do not force-create or migrate weights into %LOCALAPPDATA%.
    effective_data_root = (
        persistence.models_data_root
        if persistence.models_data_root is not None
        else (legacy_root if legacy_root.is_dir() else persistence.user_paths.root)
    )
    if (effective_data_root / "models").is_dir():
        models_base = effective_data_root / "models"
    elif (effective_data_root / "loras").is_dir() or (
        effective_data_root / "checkpoints"
    ).is_dir():
        models_base = effective_data_root
    else:
        models_base = effective_data_root / "models"
    models_loras_dir = models_base / "loras"
    models_checkpoints_dir = models_base / "checkpoints"
    lora_search_dirs = models_loras_dirs(persistence.library_roots)
    if models_loras_dir not in lora_search_dirs:
        lora_search_dirs = [*lora_search_dirs, models_loras_dir]

    effective_history_root = Path(history_root)
    if history_root == DEFAULT_HISTORY_ROOT or not Path(history_root).exists():
        effective_history_root = persistence.user_paths.history
    effective_history_root.mkdir(parents=True, exist_ok=True)

    credentials = SessionCredentialStore()

    def _read_settings() -> dict[str, Any]:
        if persistence.safe_mode:
            return dict(persistence.memory_settings)
        return load_settings(persistence.user_paths.user_db)

    def _write_settings(
        updates: dict[str, Any],
        *,
        defaults: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if persistence.safe_mode:
            if defaults:
                for key, value in defaults.items():
                    persistence.memory_settings.setdefault(key, value)
            persistence.memory_settings.update(updates)
            cleaned = strip_comfy_fields_for_save(persistence.memory_settings)
            persistence.memory_settings = cleaned
            return cleaned
        return merge_settings(
            persistence.user_paths.user_db,
            updates,
            defaults=defaults,
        )

    raw_settings = _read_settings()
    migrated_settings = migrate_runtime_settings(raw_settings)
    boot_engine = LocalEngine.parse(
        migrated_settings.get("local_engine", LocalEngine.DIFFUSERS.value)
    )
    boot_preload = preload_enabled(migrated_settings)
    cleaned_for_save = _write_settings(
        {
            "local_engine": boot_engine.value,
            PRELOAD_MODEL_ON_STARTUP_KEY: boot_preload,
        },
        defaults={
            PRELOAD_MODEL_ON_STARTUP_KEY: DEFAULT_PRELOAD_MODEL_ON_STARTUP,
        },
    )

    default_id_for_paths = next(
        cid for cid in registry.ids() if cid != GENERIC_CHARACTER_ID
    )
    resolved = resolve_diffusers_paths(
        data_root=effective_data_root,
        character=registry.get(default_id_for_paths),
        explicit=diffusers_paths,
        saved_checkpoint=migrated_settings.get("diffusers_checkpoint"),
        saved_config_dir=migrated_settings.get("diffusers_config_dir"),
    )
    effective_paths = resolved.paths if resolved.paths is not None else diffusers_paths
    if resolved.paths is not None and diffusers_paths is None:
        LOGGER.info(
            "diffusers_paths resolved reason=%s identity_candidates=%s",
            resolved.reason,
            resolved.candidates,
        )
    elif diffusers_paths is None:
        LOGGER.info(
            "diffusers_paths not auto-resolved reason=%s",
            resolved.reason,
        )

    service = GenerationService(
        registry,
        credentials=credentials,
        mock=mock,
        mock_force=bool(mock_force or demo_only),
        local_engine=boot_engine,
        diffusers_paths=effective_paths,
    )
    # Optional inject / discovery; missing paths still boots (local shows not ready).
    _diffusers_paths = effective_paths
    demo_settings_path = persistence.user_paths.user_db  # settings live in user.db
    _boot_preload = boot_preload

    export_cfg = load_export_config(export_config_path)
    if export_cfg.watermark or WATERMARK_ENABLED:
        raise RuntimeError("watermark must stay disabled")
    history = LocalHistoryStore(effective_history_root, config=export_cfg)
    style_choices = export_cfg.style_labels()
    style_id_by_label = {label: sid for label, sid in style_choices}
    style_ids = {sid for _, sid in style_choices}
    default_style = export_cfg.default_style_id
    font_path = resolve_font_path(export_cfg, repo_root=REPO_ROOT)
    has_cjk_font = font_path is not None
    font_note = (
        f"中文字体: {font_path}"
        if has_cjk_font
        else (
            "未找到中文字体：请将 NotoSansSC 等放入 assets/fonts/，"
            "或安装系统字体（Windows 微软雅黑等）。缺字时可能出现方框。"
        )
    )

    # Catalog / ModelManager 仍加载（逻辑 ID 与索引能力保留），设置页不再遍历展示。
    if catalog_path.is_file():
        try:
            catalog = ModelCatalog.load(catalog_path)
            ModelManager(
                effective_data_root,
                catalog,
                get_hf_token=lambda: credentials.get("huggingface"),
            )
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("model catalog unused: %s", type(exc).__name__)

    hardware_service = HardwareEnvironmentService(
        install_root=persistence.builtin_paths.install_root,
        model_root=models_base,
        compatibility_path=hardware_compatibility_path,
        checker=service.checker,
    )

    choices = _character_choices(registry)
    default_id = next(cid for cid in registry.ids() if cid != GENERIC_CHARACTER_ID)
    default_character = registry.get(default_id)
    is_public = deployment.strip().lower() == "public"
    key_notice = KEY_NOTICE_PUBLIC if is_public else KEY_NOTICE_LOCAL
    last_hw_report: HardwareReport | None = None
    last_route_decision: RouteDecision | None = None
    hw_detected = False

    def status_text(character_id: str, mode_label: str) -> str:
        """顶栏短胶囊；未检测前不访问 WMI/torch。"""
        mode = RuntimeMode.from_label(mode_label)
        service.set_mode(mode)
        if demo_only:
            return format_status_pill(demo_only=True)
        if not hw_detected:
            return format_status_pill(detected=False)
        return format_status_pill(
            last_route_decision,
            last_hw_report,
            detected=True,
            mock_force=mock_force,
        )

    def _button_updates(report: HardwareReport | None):
        by_key = {a.key: a for a in action_buttons_for_report(report)}
        return tuple(
            gr.update(interactive=by_key[key].enabled)
            for key in ("pytorch_cuda", "rocm", "vulkan", "huggingface")
        )

    def _open_setup_guide(guide_id: str) -> str:
        path = resolve_setup_guide(guide_id)
        if path is None:
            return "未找到安装说明书，请检查安装是否完整"
        try:
            webbrowser.open(path.as_uri())
            return f"已打开说明书：{path.name}"
        except Exception:  # noqa: BLE001
            LOGGER.warning("failed to open setup guide: %s", path)
            return f"无法打开说明书：{path}"

    def _evidence_v2_from_lora_path(path: Path | str) -> LoraMatchEvidenceV2:
        base = build_match_evidence_for_lora_file(path)
        sha = None
        meta_id = None
        try:
            meta = read_safetensors_metadata(Path(path))
            for key in ("sshs_model_hash", "modelspec.hash", "ss_session_id"):
                if key in meta and meta[key]:
                    meta_id = str(meta[key])
                    break
        except Exception:  # noqa: BLE001
            meta = {}
        for pack in _matchable_characters(registry):
            if pack.model.lora_sha256 and pack.model.lora_path:
                if Path(path).name == Path(pack.model.lora_path).name:
                    sha = pack.model.lora_sha256
                    break
        return LoraMatchEvidenceV2(
            filename=base.filename,
            path=base.path,
            sha256=sha,
            metadata_id=meta_id,
            trigger_words=base.trigger_words,
        )

    def character_match_status(character_id: str) -> str:
        """手动选择优先；并附带基于 LoRA metadata 的自动识别结果。"""
        cid = (character_id or "").strip() or default_id
        if cid == GENERIC_CHARACTER_ID:
            return "**角色配置：** 未识别到专属角色配置，当前使用通用优化。"

        manual = config_snapshot.match_lora(
            LoraMatchEvidenceV2(manual_character_id=cid)
        )
        lines = [format_match_status_markdown(manual)]

        try:
            pack = registry.get(cid)
        except KeyError:
            return lines[0]
        lora_row = resolve_character_lora_asset(
            pack, models_loras_dir=models_loras_dir
        )
        if lora_row.ready and lora_row.resolved_path is not None:
            evidence = _evidence_v2_from_lora_path(lora_row.resolved_path)
            auto = config_snapshot.match_lora(evidence)
            lines.append(f"**LoRA 自动识别：** {auto.message_zh}")
        else:
            lines.append(
                "**LoRA 自动识别：** 未找到可用 LoRA 文件，仅按手动选择启用配置。"
            )
        return "\n\n".join(lines)

    def on_character_change(character_id: str, mode_label: str):
        pack = registry.get(character_id)
        emotions = _preset_choices(pack.presets.emotions)
        actions = _preset_choices(pack.presets.actions)
        return (
            gr.update(
                choices=emotions,
                value=emotions[0] if emotions else None,
            ),
            gr.update(
                choices=actions,
                value=_default_action_choice(actions),
            ),
            gr.update(value=f"{pack.display_name} 正在"),
            pack.description or "",
            status_text(character_id, mode_label),
            float(pack.model.default_weight),
            int(pack.defaults.steps),
            float(pack.defaults.guidance_scale),
            builtin_asset_status(character_id),
            character_match_status(character_id),
        )

    def on_refresh_status(character_id: str, mode_label: str):
        """显式检测：硬件报告 + 路由，同步顶栏与设置页按钮。"""
        nonlocal last_hw_report, last_route_decision, hw_detected
        started = time.perf_counter()
        report = hardware_service.detect(registry.get(character_id))
        last_hw_report = report
        hw_detected = True
        mode = RuntimeMode.from_label(mode_label)
        service.set_mode(mode)
        decision: RouteDecision | None = None
        if not demo_only:
            decision = service.route(character_id, mode=mode)
            last_route_decision = decision
        pill = format_status_pill(
            decision,
            report,
            detected=True,
            demo_only=demo_only,
            mock_force=mock_force,
        )
        summary = summary_for_report(report, decision, detected=True)
        elapsed_s = max(0, int(round(time.perf_counter() - started)))
        detect_status = format_detect_status(phase="done", elapsed_s=elapsed_s)
        return (
            pill,
            summary,
            detect_status,
            "检测完成；请按硬件打开对应安装说明书。",
            *_button_updates(report),
        )

    def on_mode_change(mode_label: str, character_id: str) -> str:
        nonlocal last_route_decision
        mode = RuntimeMode.from_label(mode_label)
        service.set_mode(mode)
        if demo_only:
            return format_status_pill(demo_only=True)
        if not hw_detected:
            return format_status_pill(detected=False)
        decision = service.route(character_id, mode=mode)
        last_route_decision = decision
        return format_status_pill(
            decision,
            last_hw_report,
            detected=True,
            mock_force=mock_force,
        )


    def on_set_key(key: str) -> str:
        credentials.set("huggingface", key)
        if credentials.has("huggingface"):
            return "已保存 Hugging Face Key（仅当前会话内存）"
        return "Key 为空，未保存"

    def on_clear_key() -> tuple[str, str]:
        credentials.clear("huggingface")
        return "", "已清除会话中的 Hugging Face Key"

    def detect_hardware(character_id: str, mode_label: str):
        return on_refresh_status(character_id, mode_label)

    def export_error_report() -> str:
        """把诊断细节写入本地文件并打开，用户无需在设置页阅读。"""
        from datetime import datetime, timezone

        logs = Path(data_root) / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = logs / f"error-report-{stamp}.json"
        system, gpus, runtimes, assets, recommendation = (
            format_report(last_hw_report)
            if last_hw_report is not None
            else ("未检测", "", "", "", "")
        )
        payload = {
            "exported_at": stamp,
            "font_note": font_note,
            "route_reason": (
                last_route_decision.reason if last_route_decision is not None else None
            ),
            "route_backend": (
                last_route_decision.backend.backend_id
                if last_route_decision is not None and last_route_decision.backend
                else None
            ),
            "summary_text": {
                "system": system,
                "gpus": gpus,
                "runtimes": runtimes,
                "assets": assets,
                "recommendation": recommendation,
            },
            "hardware": last_hw_report.as_dict() if last_hw_report is not None else None,
            "diagnostic_json": hardware_service.json(),
        }
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        try:
            if os.name == "nt":
                os.startfile(str(path))  # type: ignore[attr-defined]
            else:
                webbrowser.open(path.as_uri())
        except Exception:  # noqa: BLE001
            LOGGER.debug("open error report skipped", exc_info=True)
        return f"已导出错误报告：{path}"

    def open_log_directory() -> str:
        path = Path(data_root) / "logs"
        path.mkdir(parents=True, exist_ok=True)
        try:
            if os.name == "nt":
                os.startfile(path)  # type: ignore[attr-defined]
                return "已打开日志目录"
            return f"日志目录：{path}"
        except Exception as exc:  # noqa: BLE001
            return f"无法打开日志目录：{type(exc).__name__}；目录为 {path}"

    def _fingerprint_for_form(
        character_id: str,
        user_input: str,
        emotion: str | None,
        action: str | None,
        seed: float,
        aspect: str,
        steps: float,
        cfg: float,
        lora_weight: float,
    ) -> tuple[str, int, int]:
        character = service.registry.get(character_id)
        size_req = GenerateRequest(
            character_id=character_id,
            aspect_ratio=aspect,
        )
        width, height = service.resolve_size(size_req, character)
        fingerprint = build_preview_fingerprint(
            character_id=character_id,
            user_input=user_input or "",
            emotion=emotion or None,
            action=action or None,
            lora_weight=float(lora_weight),
            seed=int(seed),
            aspect_ratio=aspect,
            width=width,
            height=height,
            steps=int(steps),
            guidance_scale=float(cfg),
        )
        return fingerprint, width, height

    def on_preview_prompt(
        character_id: str,
        user_input: str,
        emotion: str | None,
        action: str | None,
        seed: float,
        aspect: str,
        steps: float,
        cfg: float,
        lora_weight: float,
    ):
        """仅拼装最终提示词；不调用 service.generate / backend.generate。"""
        fingerprint, width, height = _fingerprint_for_form(
            character_id,
            user_input,
            emotion,
            action,
            seed,
            aspect,
            steps,
            cfg,
            lora_weight,
        )
        character = config_snapshot.get(character_id)
        lora_hit = resolve_lora_file(
            character,
            library_roots=persistence.library_roots,
            search_dirs=lora_search_dirs,
        )
        req = GenerateRequest(
            character_id=character_id,
            user_input=user_input or "",
            emotion=emotion or None,
            action=action or None,
            seed=int(seed),
            aspect_ratio=aspect,
            steps=int(steps),
            guidance_scale=float(cfg),
            lora_weight=float(lora_weight),
            character_override=character,
            lora_path_override=lora_hit.path,
        )
        built = service.build_prompt(req)
        snapshot = create_prompt_preview_snapshot(
            built=built,
            fingerprint=fingerprint,
            trigger=character.model.trigger_token,
            lora_weight=float(lora_weight),
            seed=int(seed),
            width=width,
            height=height,
            steps=int(steps),
            guidance_scale=float(cfg),
            character=character,
            lora_resolved_path=str(lora_hit.path) if lora_hit.path else None,
            lora_resolve_source=lora_hit.source,
        )
        state = PromptPreviewState.PREVIEWED
        return (
            built.positive,
            built.negative,
            prompt_preview_status_label(state),
            format_preview_metadata_line(snapshot),
            state.value,
            snapshot,
            "已预览最终提示词，可微调后点击「开始生成」。",
        )

    def update_prompt_presentation(
        character_id: str,
        final_positive: str,
        final_negative: str,
        preview_snapshot: PromptPreviewSnapshot | None,
    ):
        """只读中文展示；读取本次 Preview 写回后的 Final / snapshot。"""
        appearance_labels: tuple[tuple[str, str], ...] = ()
        presentation_labels: tuple[tuple[str, str, str], ...] = ()
        try:
            character = service.registry.get(character_id)
            display_name = character.display_name
            appearance_labels, presentation_labels = (
                character_presentation_label_tuples(character)
            )
        except Exception:
            display_name = str(character_id or "")
        return render_prompt_presentation_outputs(
            display_name=display_name,
            final_positive=final_positive or "",
            final_negative=final_negative or "",
            snapshot=preview_snapshot,
            appearance_labels=appearance_labels,
            presentation_labels=presentation_labels,
        )

    def on_preview_inputs_changed(
        character_id: str,
        user_input: str,
        emotion: str | None,
        action: str | None,
        seed: float,
        aspect: str,
        steps: float,
        cfg: float,
        lora_weight: float,
        preview_state: str | None,
        preview_snapshot: PromptPreviewSnapshot | None,
    ):
        fingerprint, _, _ = _fingerprint_for_form(
            character_id,
            user_input,
            emotion,
            action,
            seed,
            aspect,
            steps,
            cfg,
            lora_weight,
        )
        new_state = mark_preview_stale_if_needed(
            preview_state, preview_snapshot, fingerprint
        )
        return (
            new_state.value,
            prompt_preview_status_label(new_state),
        )

    def on_generate(
        character_id: str,
        user_input: str,
        emotion: str | None,
        action: str | None,
        seed: float,
        aspect: str,
        steps: float,
        cfg: float,
        lora_weight: float,
        mode_label: str,
        final_positive: str,
        final_negative: str,
        preview_state: str | None,
        preview_snapshot: PromptPreviewSnapshot | None,
        last_image: Image.Image | None,
    ):
        """生成：只更新图片/状态/历史；不回写 Final Prompt 与参数控件。"""
        mode = RuntimeMode.from_label(mode_label)
        service.set_mode(mode)

        def _result(
            image: Image.Image | None,
            msg: str,
            *,
            keep_last: bool = False,
        ):
            return pack_generate_ui_outputs(
                image=image,
                message=msg,
                last_image=last_image,
                history_images=history.list_recent_images(limit=8),
                keep_last_on_empty=keep_last,
            )

        fingerprint, _, _ = _fingerprint_for_form(
            character_id,
            user_input,
            emotion,
            action,
            seed,
            aspect,
            steps,
            cfg,
            lora_weight,
        )
        ok, err = can_generate_from_preview(
            preview_state, preview_snapshot, fingerprint
        )
        if not ok:
            return _result(None, err, keep_last=True)

        try:
            validate_ui_lora_weight_for_engine(
                service.local_engine, float(lora_weight)
            )
        except ValueError as exc:
            return _result(None, str(exc), keep_last=True)

        assert preview_snapshot is not None
        override = build_prompt_override_from_final_text(
            positive=final_positive or "",
            negative=final_negative or "",
            snapshot=preview_snapshot,
        )
        req = GenerateRequest(
            character_id=character_id,
            user_input=user_input or "",
            emotion=emotion or None,
            action=action or None,
            seed=int(seed),
            aspect_ratio=aspect,
            steps=int(steps),
            guidance_scale=float(cfg),
            lora_weight=float(lora_weight),
            mode=mode,
            prompt_override=override,
            character_override=preview_snapshot.character,
            lora_path_override=(
                Path(preview_snapshot.lora_resolved_path)
                if preview_snapshot.lora_resolved_path
                else None
            ),
        )
        try:
            result = service.generate(req)
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("generate failed")
            return _result(None, f"生成失败: {exc}", keep_last=True)

        explanation = result.prompt.explanation
        if result.ok:
            msg = (
                f"完成（backend={result.backend}, "
                f"{result.width}x{result.height}, seed={result.seed}）\n"
                f"{result.route_reason or ''}\n{explanation}"
            )
            try:
                out_path = history.export_png(
                    result.image,
                    character_id=character_id,
                    seed=int(result.seed),
                    overlay=TextOverlayRequest(),
                    repo_root=REPO_ROOT,
                )
                if not persistence.safe_mode:
                    try:
                        rel = str(
                            Path(out_path).resolve().relative_to(
                                persistence.user_paths.root.resolve()
                            )
                        )
                    except ValueError:
                        rel = str(out_path)
                    record_generation(
                        persistence.user_paths.user_db,
                        character_key=character_id,
                        seed=int(result.seed),
                        positive=override.positive,
                        negative=override.negative,
                        params={
                            "steps": int(steps),
                            "guidance_scale": float(cfg),
                            "lora_weight": float(lora_weight),
                            "aspect": aspect,
                        },
                        output_path_rel=rel,
                        fingerprint=preview_snapshot.fingerprint,
                        session_id=history.session_id,
                    )
            except Exception:  # noqa: BLE001
                LOGGER.debug("history preview save skipped", exc_info=True)
            return _result(result.image, msg)

        setup = ""
        if result.setup_steps:
            setup = "\n配置步骤:\n" + "\n".join(
                f"{i}. {s}" for i, s in enumerate(result.setup_steps, 1)
            )
        return _result(
            None,
            f"生成失败: {result.error}\n{explanation}{setup}",
            keep_last=True,
        )

    def on_random_seed() -> int:
        return random.randint(0, 2**31 - 1)

    def builtin_asset_status(character_id: str | None = None) -> str:
        """当前选中角色的内置资产就绪摘要（不含 catalog 总表）。"""
        cid = (character_id or "").strip() or default_id
        if cid == GENERIC_CHARACTER_ID:
            return (
                '<div class="dorofill-builtin-assets" style="padding:14px;color:#9b929b">'
                "通用模式：未绑定专属角色 LoRA；场景/动作仍使用通用 Prompt 规则。"
                "</div>"
            )
        try:
            pack = registry.get(cid)
        except KeyError:
            from html import escape

            return (
                '<div class="dorofill-builtin-assets" style="padding:14px;color:#9b929b">'
                f"未找到角色：{escape(cid)}</div>"
            )
        rows = build_builtin_asset_rows(
            pack,
            diffusers_paths=_diffusers_paths,
            models_loras_dir=models_loras_dir,
            models_checkpoints_dir=models_checkpoints_dir,
        )
        return format_builtin_asset_status_html(rows)

    def _open_dir(path: Path) -> str:
        path.mkdir(parents=True, exist_ok=True)
        try:
            if os.name == "nt":
                os.startfile(str(path))  # type: ignore[attr-defined]
            else:
                webbrowser.open(path.as_uri())
            return f"已打开：{path}"
        except Exception as exc:  # noqa: BLE001
            return f"无法打开目录：{exc}；路径：{path}"

    def open_loras_folder() -> str:
        return _open_dir(models_loras_dir)

    def open_checkpoints_folder() -> str:
        return _open_dir(models_checkpoints_dir)

    def _overlay_request(
        top_text: str,
        bottom_text: str,
        style_label_or_id: str,
        font_size: float,
        margin: float,
    ) -> TextOverlayRequest:
        if style_label_or_id in style_id_by_label:
            style_id = style_id_by_label[style_label_or_id]
        elif style_label_or_id in style_ids:
            style_id = style_label_or_id
        else:
            style_id = default_style
        return TextOverlayRequest(
            top_text=top_text or "",
            bottom_text=bottom_text or "",
            style_id=style_id,
            font_size=int(font_size),
            margin=int(margin),
        )

    def _resolve_source(
        last_image: Image.Image | None,
        sample_image: Image.Image | None,
    ) -> Image.Image | None:
        # 样图优先：便于无 GPU / mock 时只验证加字导出。
        if sample_image is not None:
            return sample_image
        return last_image

    def on_preview_overlay(
        last_image: Image.Image | None,
        sample_image: Image.Image | None,
        top_text: str,
        bottom_text: str,
        style_value: str,
        font_size: float,
        margin: float,
    ):
        source = _resolve_source(last_image, sample_image)
        if source is None:
            return None, "请先生成，或上传本地样图后再预览加字"
        try:
            req = _overlay_request(
                top_text, bottom_text, style_value, font_size, margin
            )
            out = history.prepare_image(source, req, repo_root=REPO_ROOT)
            note = "加字预览已更新（无水印）"
            if not has_cjk_font:
                note += "；警告：当前未解析到 CJK 字体"
            return out, note
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("overlay preview failed")
            # 失败时保留用户输入与上次预览来源，不清空控件。
            return last_image, f"加字预览失败: {exc}"

    def _open_exported_file(path: Path) -> None:
        """导出后直接交给系统打开/下载（桌面端优先；失败则依赖 File 控件）。"""
        try:
            if os.name == "nt":
                os.startfile(str(path))  # type: ignore[attr-defined]
            else:
                import subprocess

                subprocess.Popen(
                    ["xdg-open", str(path)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
        except Exception:  # noqa: BLE001
            LOGGER.debug("open exported file skipped", exc_info=True)

    def on_export(
        kind: str,
        last_image: Image.Image | None,
        sample_image: Image.Image | None,
        character_id: str,
        seed: float,
        top_text: str,
        bottom_text: str,
        style_value: str,
        font_size: float,
        margin: float,
    ):
        """CPU 导出：不调用 GenerationService，不占用生成锁。"""
        source = _resolve_source(last_image, sample_image)
        if source is None:
            return gr.update(value=None, visible=False), "无可用图片：请先生成或上传样图"
        try:
            req = _overlay_request(
                top_text, bottom_text, style_value, font_size, margin
            )
            seed_i = int(seed)
            if kind == "png":
                path = history.export_png(
                    source,
                    character_id=character_id,
                    seed=seed_i,
                    overlay=req,
                    repo_root=REPO_ROOT,
                )
                _open_exported_file(path)
                return (
                    gr.update(value=str(path), visible=True),
                    f"已导出 PNG（无水印）并打开：{path}",
                )
            if kind == "gif":
                path = history.export_gif(
                    source,
                    character_id=character_id,
                    seed=seed_i,
                    overlay=req,
                    repo_root=REPO_ROOT,
                )
                _open_exported_file(path)
                return (
                    gr.update(value=str(path), visible=True),
                    (
                        f"已导出循环 GIF（frames={export_cfg.gif_frame_count}, "
                        f"duration={export_cfg.gif_frame_duration_ms}ms, "
                        f"loop={export_cfg.gif_loop}）并打开：{path}"
                    ),
                )
            artifacts = history.export_bundle(
                source,
                character_id=character_id,
                seed=seed_i,
                overlay=req,
                repo_root=REPO_ROOT,
                include_png=True,
                include_gif=True,
                include_zip=True,
            )
            path = artifacts.zip_path or artifacts.png_path or artifacts.gif_path
            if path is None:
                return gr.update(value=None, visible=False), "导出失败：未生成文件"
            _open_exported_file(path)
            return (
                gr.update(value=str(path), visible=True),
                f"已导出 ZIP（会话 {history.session_id}）并打开：{path}",
            )
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("export failed")
            return gr.update(value=None, visible=False), f"导出失败: {exc}"

    brand_dir = resolve_branding_dir()
    header_icon = brand_dir / "doro-header.png"
    if not header_icon.is_file():
        header_icon = brand_dir / "doro-icon.png"
    favicon = brand_dir / "doro-icon.png"

    theme = gr.themes.Soft(
        primary_hue="pink",
        secondary_hue="rose",
        neutral_hue="stone",
    )

    def show_settings():
        return gr.update(visible=False), gr.update(visible=True)

    def show_main():
        return gr.update(visible=True), gr.update(visible=False)

    initial_actions = {a.key: a for a in action_buttons_for_report(None)}

    with gr.Blocks(
        title="DoroFill",
        fill_height=False,
        analytics_enabled=False,
    ) as demo:
        last_image_state = gr.State(None)
        prompt_preview_state = gr.State(PromptPreviewState.NONE.value)
        prompt_preview_snapshot = gr.State(None)

        with gr.Column(visible=True, elem_classes=["dorofill-app"]) as main_page:
            with gr.Row(elem_id="dorofill-header", elem_classes=["dorofill-header"]):
                with gr.Row(elem_classes=["dorofill-header-brand"]):
                    with gr.Column(
                        scale=0, min_width=40, elem_classes=["dorofill-header-logo"]
                    ):
                        if header_icon.is_file():
                            gr.Image(
                                value=str(header_icon),
                                show_label=False,
                                buttons=[],
                                container=False,
                                height=40,
                                width=40,
                                interactive=False,
                            )
                    with gr.Column(
                        scale=0, min_width=168, elem_classes=["dorofill-header-title"]
                    ):
                        gr.Markdown(
                            "# Doro 表情生成器", elem_classes=["dorofill-title"]
                        )
                with gr.Column(
                    scale=1, min_width=160, elem_classes=["dorofill-header-status"]
                ):
                    status = gr.HTML(
                        value=status_text(default_id, RuntimeMode.AUTO.ui_label()),
                        elem_classes=["dorofill-status-pill"],
                        container=False,
                    )
                with gr.Column(
                    scale=0, min_width=72, elem_classes=["dorofill-header-actions"]
                ):
                    open_settings_btn = gr.Button(
                        "设置",
                        variant="secondary",
                        size="sm",
                        elem_classes=["dorofill-btn-secondary"],
                    )

            if demo_only:
                gr.Markdown(DEMO_ONLY_NOTICE)

            with gr.Row(elem_classes=["dorofill-main-row"], equal_height=False):
                with gr.Column(
                    scale=46, elem_classes=["dorofill-card", "dorofill-col-left"]
                ):
                    input_label = gr.Textbox(
                        label="场景引导",
                        value=f"{default_character.display_name} 正在",
                        interactive=False,
                        lines=1,
                        max_lines=1,
                        elem_classes=["dorofill-guide"],
                    )
                    user_input = gr.Textbox(
                        label="场景描述",
                        placeholder="例如：办公室里偷偷摸鱼",
                        lines=2,
                        max_lines=3,
                        elem_classes=["dorofill-scene"],
                    )
                    emotion = gr.Radio(
                        label="情绪（可选）",
                        choices=_preset_choices(default_character.presets.emotions),
                        value=(
                            next(iter(default_character.presets.emotions), None)
                        ),
                        elem_classes=["dorofill-choice-group"],
                    )
                    action = gr.Radio(
                        label="动作（可选）",
                        choices=_preset_choices(default_character.presets.actions),
                        value=_default_action_choice(
                            _preset_choices(default_character.presets.actions)
                        ),
                        elem_classes=["dorofill-choice-group"],
                    )
                    character = gr.Dropdown(
                        label="当前角色",
                        choices=choices,
                        value=default_id,
                        type="value",
                        elem_classes=["dorofill-character"],
                    )
                    character_hint = gr.Markdown(
                        default_character.description or "",
                        elem_classes=["dorofill-hint"],
                    )
                    character_match_md = gr.Markdown(
                        value=character_match_status(default_id),
                        elem_classes=["dorofill-character-match"],
                    )
                    with gr.Row(elem_classes=["dorofill-btn-row"]):
                        preview_prompt_btn = gr.Button(
                            "预览提示词",
                            variant="secondary",
                            interactive=not demo_only,
                            elem_classes=["dorofill-btn-inline"],
                        )
                        generate_btn_idle_label = (
                            "开始生成（演示模式已禁用）"
                            if demo_only
                            else "开始生成"
                        )
                        generate_btn_busy_label = "生成中…"
                        generate_btn = gr.Button(
                            generate_btn_idle_label,
                            variant="primary",
                            interactive=not demo_only,
                            elem_classes=["dorofill-generate"],
                        )
                    _default_appearance, _default_presentation = (
                        character_presentation_label_tuples(default_character)
                    )
                    _empty_presentation = render_prompt_presentation_outputs(
                        display_name=default_character.display_name,
                        final_positive="",
                        final_negative="",
                        snapshot=None,
                        appearance_labels=_default_appearance,
                        presentation_labels=_default_presentation,
                    )
                    prompt_summary_md = gr.Markdown(
                        value=_empty_presentation[0],
                        elem_classes=["dorofill-prompt-summary"],
                    )
                    prompt_tags_md = gr.Markdown(
                        value=_empty_presentation[1],
                        elem_classes=["dorofill-prompt-tags"],
                    )
                    prompt_status = gr.Textbox(
                        label="Prompt 状态",
                        value=prompt_preview_status_label(PromptPreviewState.NONE),
                        interactive=False,
                        lines=1,
                        max_lines=1,
                    )
                    preview_meta = gr.Textbox(
                        label="预览元数据",
                        value="",
                        interactive=False,
                        lines=1,
                        max_lines=1,
                    )
                    with gr.Accordion(
                        "模型实际提示词",
                        open=False,
                        elem_classes=["dorofill-prompt-actual"],
                    ):
                        final_positive = gr.Textbox(
                            label="Final Positive Prompt",
                            lines=3,
                            max_lines=8,
                            interactive=True,
                            placeholder="点击「预览提示词」后显示，可微调",
                        )
                        final_negative = gr.Textbox(
                            label="Final Negative Prompt",
                            lines=2,
                            max_lines=6,
                            interactive=True,
                            placeholder="点击「预览提示词」后显示，可微调",
                        )
                    with gr.Accordion(
                        "高级设置", open=False, elem_classes=["dorofill-advanced"]
                    ):
                        gr.HTML('<div class="dorofill-group-title">画面参数</div>')
                        with gr.Row(elem_classes=["dorofill-seed-row"]):
                            seed = gr.Number(
                                label="Seed", value=42, precision=0, scale=3
                            )
                            random_seed_btn = gr.Button(
                                "换一个",
                                size="sm",
                                scale=0,
                                elem_classes=["dorofill-btn-inline"],
                            )
                        aspect = gr.Dropdown(
                            label="图片比例",
                            choices=list(ASPECT_RATIOS.keys()),
                            value="1:1",
                        )
                        gr.HTML('<div class="dorofill-group-title">采样参数</div>')
                        steps = gr.Slider(
                            label="Steps",
                            minimum=1,
                            maximum=60,
                            step=1,
                            value=default_character.defaults.steps,
                        )
                        cfg = gr.Slider(
                            label="CFG",
                            minimum=1.0,
                            maximum=15.0,
                            step=0.5,
                            value=default_character.defaults.guidance_scale,
                        )
                        gr.HTML('<div class="dorofill-group-title">模型参数</div>')
                        lora_weight = gr.Slider(
                            label="LoRA 强度",
                            minimum=0.0,
                            maximum=1.5,
                            step=0.05,
                            value=default_character.model.default_weight,
                        )

                with gr.Column(
                    scale=54, elem_classes=["dorofill-card", "dorofill-col-right"]
                ):
                    with gr.Column(elem_classes=["dorofill-preview-wrap"]):
                        gr.HTML(
                            '<div class="dorofill-preview-empty" aria-hidden="true">'
                            '<div class="icon">◇</div>'
                            '<div class="title">暂无生成结果</div>'
                            '<div class="sub">预览提示词并确认后，点击开始生成</div>'
                            "</div>"
                        )
                        # format=png：浏览器下载与应用「保存图片」统一为 PNG
                        #（Gradio 默认 webp，会导致下载扩展名与保存不一致）
                        preview = gr.Image(
                            label="预览",
                            type="pil",
                            format="png",
                            height=300,
                            elem_classes=["dorofill-preview"],
                            buttons=["download", "fullscreen"],
                            placeholder=(
                                "# 暂无生成结果\n"
                                "预览提示词并确认后，点击开始生成"
                            ),
                        )
                    message = gr.Textbox(
                        label="状态",
                        lines=1,
                        max_lines=2,
                        interactive=False,
                        placeholder=" ",
                        elem_classes=["dorofill-status"],
                    )
                    model_status = gr.Textbox(
                        label="模型",
                        value="模型未加载",
                        lines=1,
                        max_lines=1,
                        interactive=False,
                        elem_classes=["dorofill-model-status"],
                    )
                    with gr.Row():
                        top_text = gr.Textbox(
                            label="顶部文字",
                            placeholder="可选，例如：周一综合征",
                            lines=1,
                            max_lines=1,
                            scale=1,
                        )
                        bottom_text = gr.Textbox(
                            label="底部文字",
                            placeholder="可选，例如：(╯°□°)╯",
                            lines=1,
                            max_lines=1,
                            scale=1,
                        )
                    with gr.Row(elem_classes=["dorofill-btn-row"]):
                        png_btn = gr.Button(
                            "保存图片",
                            size="sm",
                            elem_classes=["dorofill-export-primary"],
                        )
                    with gr.Accordion(
                        "加字与导出", open=False, elem_classes=["dorofill-overlay"]
                    ):
                        gr.HTML('<div class="dorofill-group-title">文字样式</div>')
                        text_style = gr.Radio(
                            label="描边样式",
                            choices=style_choices,
                            value=default_style,
                        )
                        gr.HTML('<div class="dorofill-group-title">字体参数</div>')
                        with gr.Row():
                            font_size = gr.Slider(
                                label="字号",
                                minimum=12,
                                maximum=128,
                                step=1,
                                value=export_cfg.default_font_size,
                            )
                            text_margin = gr.Slider(
                                label="边距",
                                minimum=0,
                                maximum=120,
                                step=1,
                                value=export_cfg.default_margin,
                            )
                        gr.HTML('<div class="dorofill-group-title">预览加字</div>')
                        overlay_btn = gr.Button(
                            "预览加字",
                            size="sm",
                            elem_classes=["dorofill-btn-inline"],
                        )
                        overlay_preview = gr.Image(
                            label="加字预览",
                            type="pil",
                            height=160,
                            buttons=[],
                        )
                        with gr.Row(elem_classes=["dorofill-btn-row"]):
                            gif_btn = gr.Button(
                                "导出 GIF",
                                size="sm",
                                elem_classes=["dorofill-export-secondary"],
                            )
                            zip_btn = gr.Button(
                                "打包 ZIP",
                                size="sm",
                                elem_classes=["dorofill-export-secondary"],
                            )
                        export_msg = gr.Textbox(
                            label="导出说明 / 错误",
                            lines=1,
                            max_lines=2,
                            interactive=False,
                        )
                        export_file = gr.File(
                            label="导出文件（可再次下载）",
                            visible=False,
                            interactive=False,
                        )
                    with gr.Accordion(
                        "本地相册", open=False, elem_classes=["dorofill-album"]
                    ):
                        sample_image = gr.Image(
                            label="本地样图（可选）",
                            type="pil",
                            height=150,
                            sources=["upload"],
                            elem_classes=["dorofill-upload"],
                            placeholder="# 将图片拖放到此处\n或点击上传",
                        )
                    with gr.Accordion(
                        "历史记录", open=False, elem_classes=["dorofill-history"]
                    ):
                        gr.HTML(
                            '<div class="dorofill-history-empty" aria-hidden="true">'
                            '<div class="icon">◫</div>'
                            '<div class="title">暂无历史记录</div>'
                            '<div class="sub">生成成功后，本会话缩略图会出现在这里</div>'
                            "</div>"
                        )
                        history_gallery = gr.Gallery(
                            label="本会话历史",
                            value=history.list_recent_images(limit=8),
                            columns=4,
                            rows=1,
                            height=120,
                            object_fit="contain",
                            preview=False,
                            show_label=False,
                        )

        with gr.Column(
            visible=False, elem_classes=["dorofill-app", "dorofill-settings"]
        ) as settings_page:
            with gr.Row(elem_classes=["dorofill-settings-header"]):
                with gr.Column(scale=1, elem_classes=["dorofill-settings-title"]):
                    gr.HTML(
                        "<div class=\"dorofill-settings-title\">"
                        "<h2>设置</h2>"
                        "<p>管理运行环境与内置模型资产就绪状态</p>"
                        "</div>"
                    )
                back_main_btn = gr.Button("返回生成", variant="primary", size="sm")

            with gr.Column(elem_classes=["dorofill-setup-band"]):
                gr.HTML(
                    '<div class="dorofill-setup-band-head">'
                    "<h3>运行环境</h3>"
                    '<span class="dorofill-badge dorofill-badge-brand">打开设置后自动检测</span>'
                    "</div>"
                )
                setup_summary = gr.HTML(
                    value=summary_for_report(None, detected=False),
                    elem_classes=["dorofill-setup-summary-wrap"],
                )
                gr.HTML(
                    '<ul class="dorofill-setup-steps">'
                    '<li data-step="1">安装 PyTorch（CUDA / ROCm）</li>'
                    '<li data-step="2">确认 Diffusers 基座与角色 LoRA</li>'
                    '<li data-step="3">重新检测后生成</li>'
                    "</ul>"
                )
                with gr.Column(elem_classes=["dorofill-detect-panel"]):
                    with gr.Row(elem_classes=["dorofill-detect-row"]):
                        environment_detect_btn = gr.Button(
                            "重新检测", variant="primary", scale=0
                        )
                    detect_status = gr.HTML(
                        value=format_detect_status(phase="idle"),
                        elem_classes=["dorofill-detect-status-wrap"],
                    )
                with gr.Row(elem_classes=["dorofill-setup-actions"]):
                    setup_cuda_btn = gr.Button(
                        initial_actions["pytorch_cuda"].label,
                        interactive=initial_actions["pytorch_cuda"].enabled,
                        size="sm",
                    )
                    setup_rocm_btn = gr.Button(
                        initial_actions["rocm"].label,
                        interactive=initial_actions["rocm"].enabled,
                        size="sm",
                    )
                    setup_vulkan_btn = gr.Button(
                        initial_actions["vulkan"].label,
                        interactive=initial_actions["vulkan"].enabled,
                        size="sm",
                    )
                    setup_hf_btn = gr.Button(
                        initial_actions["huggingface"].label,
                        interactive=initial_actions["huggingface"].enabled,
                        size="sm",
                    )
                setup_action_msg = gr.Textbox(
                    label="操作提示",
                    value="",
                    interactive=False,
                    lines=1,
                    max_lines=1,
                    show_label=False,
                    elem_classes=["dorofill-action-msg"],
                )
                with gr.Row(elem_classes=["dorofill-diag-row"]):
                    export_report_btn = gr.Button("导出错误报告", size="sm")
                    open_logs_btn = gr.Button("打开日志目录", size="sm")

            with gr.Accordion(
                "生成方式与 Key（可选）",
                open=False,
                elem_classes=["dorofill-mode-section"],
            ):
                gr.HTML('<div class="dorofill-group-title">生成后端</div>')
                mode = gr.Radio(
                    label="生成方式",
                    choices=MODE_CHOICES,
                    value=RuntimeMode.AUTO.ui_label(),
                    show_label=False,
                )
                preload_checkbox = gr.Checkbox(
                    label="启动时预加载模型",
                    value=bool(_boot_preload),
                    info="关闭后仅影响下次启动；不会卸载当前已加载的模型。",
                )
                gr.HTML(
                    '<p style="margin:0 0 8px;color:#6f6670;font-size:13px">'
                    "本地生成使用进程内 Diffusers；自动模式为 Diffusers → 云端。"
                    "</p>"
                )
                gr.HTML('<div class="dorofill-group-title">云端 Key（可选）</div>')
                gr.Markdown(key_notice)
                with gr.Row(elem_classes=["dorofill-btn-row"]):
                    api_key = gr.Textbox(
                        label="Hugging Face API Key",
                        type="password",
                        placeholder="hf_…",
                        scale=3,
                    )
                    save_key_btn = gr.Button("保存 Key", scale=1, size="sm")
                    clear_key_btn = gr.Button("清除 Key", scale=1, size="sm")
                key_status = gr.Textbox(
                    label="Key 状态",
                    value="未配置",
                    interactive=False,
                    lines=1,
                    max_lines=1,
                )

            initial_builtin_assets = builtin_asset_status(default_id)

            with gr.Accordion(
                "内置角色与模型资产",
                open=True,
                elem_classes=["dorofill-asset-section"],
            ):
                with gr.Column(elem_classes=["dorofill-asset-shell"]):
                    gr.Markdown(
                        "角色与模型由应用内置。此处仅显示当前角色关联资产的就绪状态。",
                        elem_classes=["dorofill-asset-tip"],
                    )
                    builtin_assets = gr.HTML(value=initial_builtin_assets)
                    with gr.Row(elem_classes=["dorofill-asset-actions"]):
                        open_loras_btn = gr.Button(
                            "打开 loras 文件夹", size="sm", scale=0
                        )
                        open_checkpoints_btn = gr.Button(
                            "打开 checkpoints 文件夹", size="sm", scale=0
                        )
                    asset_message = gr.Textbox(
                        label="操作结果",
                        interactive=False,
                        lines=1,
                        max_lines=1,
                        show_label=False,
                        placeholder="操作结果",
                        elem_classes=["dorofill-asset-msg"],
                    )

        detect_outputs = [
            status,
            setup_summary,
            detect_status,
            setup_action_msg,
            setup_cuda_btn,
            setup_rocm_btn,
            setup_vulkan_btn,
            setup_hf_btn,
        ]
        open_settings_btn.click(
            fn=show_settings, inputs=None, outputs=[main_page, settings_page]
        ).then(
            fn=builtin_asset_status,
            inputs=[character],
            outputs=[builtin_assets],
        ).then(
            fn=lambda: format_detect_status(phase="running", elapsed_s=0),
            inputs=None,
            outputs=[detect_status],
            show_progress="hidden",
        ).then(
            fn=detect_hardware,
            inputs=[character, mode],
            outputs=detect_outputs,
            show_progress="minimal",
            show_progress_on=detect_status,
        )
        back_main_btn.click(
            fn=show_main, inputs=None, outputs=[main_page, settings_page]
        )
        character.change(
            fn=on_character_change,
            inputs=[character, mode],
            outputs=[
                emotion,
                action,
                input_label,
                character_hint,
                status,
                lora_weight,
                steps,
                cfg,
                builtin_assets,
                character_match_md,
            ],
        )
        open_loras_btn.click(
            fn=open_loras_folder, inputs=None, outputs=[asset_message]
        )
        open_checkpoints_btn.click(
            fn=open_checkpoints_folder, inputs=None, outputs=[asset_message]
        )
        mode.change(
            fn=on_mode_change,
            inputs=[mode, character],
            outputs=[status],
        )
        environment_detect_btn.click(
            fn=lambda: format_detect_status(phase="running", elapsed_s=0),
            inputs=None,
            outputs=[detect_status],
            show_progress="hidden",
        ).then(
            fn=detect_hardware,
            inputs=[character, mode],
            outputs=detect_outputs,
            show_progress="minimal",
            show_progress_on=detect_status,
        )
        setup_cuda_btn.click(
            fn=lambda: _open_setup_guide("pytorch_cuda"),
            inputs=None,
            outputs=[setup_action_msg],
        )
        setup_rocm_btn.click(
            fn=lambda: _open_setup_guide("rocm"),
            inputs=None,
            outputs=[setup_action_msg],
        )
        setup_vulkan_btn.click(
            fn=lambda: _open_setup_guide("vulkan"),
            inputs=None,
            outputs=[setup_action_msg],
        )
        setup_hf_btn.click(
            fn=lambda: _open_setup_guide("huggingface"),
            inputs=None,
            outputs=[setup_action_msg],
        )
        export_report_btn.click(
            fn=export_error_report, inputs=None, outputs=[setup_action_msg]
        )
        open_logs_btn.click(
            fn=open_log_directory, inputs=None, outputs=[setup_action_msg]
        )
        save_key_btn.click(fn=on_set_key, inputs=[api_key], outputs=[key_status])
        clear_key_btn.click(
            fn=on_clear_key, inputs=None, outputs=[api_key, key_status]
        )
        random_seed_btn.click(fn=on_random_seed, inputs=None, outputs=[seed])
        preview_prompt_inputs = [
            character,
            user_input,
            emotion,
            action,
            seed,
            aspect,
            steps,
            cfg,
            lora_weight,
        ]
        preview_prompt_btn.click(
            fn=on_preview_prompt,
            inputs=preview_prompt_inputs,
            outputs=[
                final_positive,
                final_negative,
                prompt_status,
                preview_meta,
                prompt_preview_state,
                prompt_preview_snapshot,
                message,
            ],
            api_name="preview_prompt",
        ).then(
            fn=update_prompt_presentation,
            inputs=[
                character,
                final_positive,
                final_negative,
                prompt_preview_snapshot,
            ],
            outputs=[prompt_summary_md, prompt_tags_md],
        )
        # 并行追加：手动改 Final 时刷新中文展示（不触碰 STALE）
        for final_control in (final_positive, final_negative):
            final_control.change(
                fn=update_prompt_presentation,
                inputs=[
                    character,
                    final_positive,
                    final_negative,
                    prompt_preview_snapshot,
                ],
                outputs=[prompt_summary_md, prompt_tags_md],
            )
        # 生成时仅更新图片/状态/历史；Final Prompt 与参数控件只作 inputs，不进 outputs，
        # 避免 Gradio 对其显示 loading。按钮临时禁用防重复提交。
        generate_inputs = [
            character,
            user_input,
            emotion,
            action,
            seed,
            aspect,
            steps,
            cfg,
            lora_weight,
            mode,
            final_positive,
            final_negative,
            prompt_preview_state,
            prompt_preview_snapshot,
            last_image_state,
        ]
        generate_outputs = [
            preview,
            message,
            last_image_state,
            history_gallery,
        ]

        def _generate_btn_busy():
            return gr.update(
                interactive=False,
                value=generate_btn_busy_label,
            )

        def _generate_btn_idle():
            return gr.update(
                interactive=not demo_only,
                value=generate_btn_idle_label,
            )

        generate_click = generate_btn.click(
            fn=_generate_btn_busy,
            inputs=None,
            outputs=[generate_btn],
            show_progress="hidden",
        ).then(
            fn=on_generate,
            inputs=generate_inputs,
            outputs=generate_outputs,
            api_name="generate",
            show_progress="minimal",
            show_progress_on=message,
            concurrency_limit=1,
        )
        generate_click.then(
            fn=_generate_btn_idle,
            inputs=None,
            outputs=[generate_btn],
            show_progress="hidden",
        )
        generate_click.failure(
            fn=_generate_btn_idle,
            inputs=None,
            outputs=[generate_btn],
            show_progress="hidden",
        )
        stale_inputs = [
            *preview_prompt_inputs,
            prompt_preview_state,
            prompt_preview_snapshot,
        ]
        stale_outputs = [prompt_preview_state, prompt_status]
        for control in (
            character,
            user_input,
            emotion,
            action,
            seed,
            aspect,
            steps,
            cfg,
            lora_weight,
        ):
            control.change(
                fn=on_preview_inputs_changed,
                inputs=stale_inputs,
                outputs=stale_outputs,
            )
        overlay_btn.click(
            fn=on_preview_overlay,
            inputs=[
                last_image_state,
                sample_image,
                top_text,
                bottom_text,
                text_style,
                font_size,
                text_margin,
            ],
            outputs=[overlay_preview, export_msg],
        )
        png_btn.click(
            fn=lambda *args: on_export("png", *args),
            inputs=[
                last_image_state,
                sample_image,
                character,
                seed,
                top_text,
                bottom_text,
                text_style,
                font_size,
                text_margin,
            ],
            outputs=[export_file, export_msg],
            api_name="export_png",
        )
        gif_btn.click(
            fn=lambda *args: on_export("gif", *args),
            inputs=[
                last_image_state,
                sample_image,
                character,
                seed,
                top_text,
                bottom_text,
                text_style,
                font_size,
                text_margin,
            ],
            outputs=[export_file, export_msg],
        )
        zip_btn.click(
            fn=lambda *args: on_export("zip", *args),
            inputs=[
                last_image_state,
                sample_image,
                character,
                seed,
                top_text,
                bottom_text,
                text_style,
                font_size,
                text_margin,
            ],
            outputs=[export_file, export_msg],
        )

        demo._dorofill_css = UI_CSS
        demo._dorofill_favicon = str(favicon) if favicon.is_file() else None
        demo._dorofill_theme = theme
        # 测试用：生成事件 outputs 白名单 / 禁止回写的可见控件标签
        demo._dorofill_generate_output_labels = (  # type: ignore[attr-defined]
            "预览",
            "状态",
        )
        demo._dorofill_generate_forbidden_output_labels = (  # type: ignore[attr-defined]
            "Final Positive Prompt",
            "Final Negative Prompt",
            "Prompt 状态",
            "预览元数据",
            "当前角色",
        )

        def refresh_model_status() -> str:
            return service.model_status_label()

        def on_preload_setting_change(enabled: bool) -> str:
            # Closing preload must not release / unload the current pipeline.
            _write_settings(
                {
                    "local_engine": service.local_engine.value,
                    PRELOAD_MODEL_ON_STARTUP_KEY: bool(enabled),
                },
            )
            return service.model_status_label()

        def on_app_load() -> str:
            if (
                _boot_preload
                and not demo_only
                and not mock_force
                and service.pipeline_runtime is not None
                and _diffusers_paths is not None
            ):
                service.preload_local_async()
            return service.model_status_label()

        preload_checkbox.change(
            fn=on_preload_setting_change,
            inputs=[preload_checkbox],
            outputs=[model_status],
        )
        demo.load(fn=on_app_load, inputs=None, outputs=[model_status])
        # Refresh model status on common user actions (no Timer / no message overwrite).
        open_settings_btn.click(
            fn=refresh_model_status,
            inputs=None,
            outputs=[model_status],
        )

        def release_local_runtime() -> dict[str, int | str] | None:
            try:
                service.shutdown_pipeline_runtime()
            except Exception:  # noqa: BLE001
                LOGGER.warning("pipeline runtime shutdown failed", exc_info=True)
            try:
                _write_settings({"local_engine": service.local_engine.value})
            except OSError as exc:
                LOGGER.warning(
                    "settings save on release skipped: %s",
                    type(exc).__name__,
                )
            return service.release_local()

        demo._dorofill_release_local = release_local_runtime
        demo._dorofill_settings_path = demo_settings_path  # type: ignore[attr-defined]
        demo._dorofill_preload_on_startup = _boot_preload  # type: ignore[attr-defined]
        unload = getattr(demo, "unload", None)
        if callable(unload):
            unload(release_local_runtime)

    return demo


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(
        description="DoroFill Gradio UI（生成 + 加字导出）"
    )
    parser.add_argument(
        "--characters", type=Path, default=DEFAULT_CHARACTERS, help="角色包根目录"
    )
    parser.add_argument(
        "--install-root",
        type=Path,
        help="Windows 安装根目录；启用 builtin + installed 双根及安装目录资源",
    )
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    parser.add_argument("--diagnostic", action="store_true", help="打印路径与资产诊断后退出")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="路由失败或后端错误时可回退 mock 占位图",
    )
    parser.add_argument(
        "--mock-force",
        action="store_true",
        help="强制 mock，不调用本地 Diffusers / 云 API",
    )
    parser.add_argument(
        "--demo-only",
        action="store_true",
        help="CPU 配置/演示入口：禁用生成，不运行或模拟 SDXL；保留加字导出",
    )
    parser.add_argument(
        "--deployment",
        choices=("local", "public"),
        default="local",
        help="local：Key 留在用户设备声明；public：声明 Key 经服务端",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="模型数据根目录（与程序分离）",
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=DEFAULT_CATALOG,
        help="可信模型清单 JSON",
    )
    parser.add_argument(
        "--export-config",
        type=Path,
        default=DEFAULT_EXPORT_CONFIG,
        help="加字/导出规格 JSON",
    )
    parser.add_argument(
        "--history-root",
        type=Path,
        default=DEFAULT_HISTORY_ROOT,
        help="本机导出历史根目录（按会话子目录隔离）",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args(argv)

    characters: Path | Sequence[Path] = args.characters
    resource_root = RESOURCE_ROOT
    if args.install_root:
        layout = layout_for(args.install_root)
        layout.ensure_writable_dirs()
        characters = layout.builtin_characters
        resource_root = layout.root / "resources"
        # User data stays under LOCALAPPDATA (or explicit --data-root), not install dir.
        if args.data_root == DEFAULT_DATA_ROOT:
            args.data_root = resolve_user_data_paths().root
        args.catalog = resource_root / "config" / "model_catalog.json"
        args.export_config = resource_root / "config" / "export.json"
        args.history_root = Path(args.data_root) / "history"
        if args.diagnostic:
            print(json.dumps({
                "install_root": str(layout.root),
                "characters": [str(p) for p in characters],
                "catalog": str(args.catalog),
                "models": str(layout.models),
                "logs": str(layout.logs),
                "outputs": str(layout.outputs),
            }, ensure_ascii=False, indent=2))
            return

    demo = build_app(
        characters_root=characters,
        mock=bool(args.mock or args.mock_force),
        mock_force=bool(args.mock_force),
        demo_only=bool(args.demo_only),
        deployment=args.deployment,
        data_root=args.data_root,
        catalog_path=args.catalog,
        export_config_path=args.export_config,
        history_root=args.history_root,
        resource_root=resource_root,
    )
    demo.queue(default_concurrency_limit=1)
    # Gradio launch 会对本机 startup-events 做 httpx 探测；系统代理会把它打歪导致 RemoteProtocolError
    bypass = "127.0.0.1,localhost"
    for name in ("NO_PROXY", "no_proxy"):
        current = os.environ.get(name, "")
        values = [value.strip() for value in current.split(",") if value.strip()]
        for value in bypass.split(","):
            if value not in values:
                values.append(value)
        os.environ[name] = ",".join(values)
    launch_kwargs = {
        "server_name": args.host,
        "server_port": args.port,
        "share": args.share,
        "inbrowser": not args.no_browser,
        "css": getattr(demo, "_dorofill_css", None),
        "favicon_path": getattr(demo, "_dorofill_favicon", None),
        "theme": getattr(demo, "_dorofill_theme", None),
    }
    demo.launch(**{k: v for k, v in launch_kwargs.items() if v is not None})


if __name__ == "__main__":
    main()
