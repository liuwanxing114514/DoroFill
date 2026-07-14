"""SDXL + LoRA 工作流加载与参数注入。"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from dorofill.comfyui.client import ComfyUIError

# 节点 title 约定：模板用 _meta.title 标记可注入点，便于换工作流文件
TITLE_CHECKPOINT = "DoroFill Checkpoint"
TITLE_LORA = "DoroFill LoRA"
TITLE_POSITIVE = "DoroFill Positive"
TITLE_NEGATIVE = "DoroFill Negative"
TITLE_EMPTY_LATENT = "DoroFill Empty Latent"
TITLE_SAMPLER = "DoroFill Sampler"


def load_workflow(path: str | Path) -> dict[str, Any]:
    workflow_path = Path(path)
    if not workflow_path.is_file():
        raise ComfyUIError(f"workflow file not found: {workflow_path}")
    try:
        data = json.loads(workflow_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ComfyUIError(
            f"invalid workflow JSON: {exc.msg} (line {exc.lineno})"
        ) from exc
    if not isinstance(data, dict):
        raise ComfyUIError("workflow root must be a JSON object (API format)")
    return data


def find_node_id_by_title(workflow: dict[str, Any], title: str) -> str:
    mapping = index_nodes_by_title(workflow)
    node_id = mapping.get(title)
    if node_id is None:
        raise ComfyUIError(f"workflow missing node with title {title!r}")
    return node_id


def index_nodes_by_title(workflow: dict[str, Any]) -> dict[str, str]:
    """一次扫描建立 title → node_id，避免注入时重复遍历。"""
    mapping: dict[str, str] = {}
    for node_id, node in workflow.items():
        if not isinstance(node, dict):
            continue
        meta = node.get("_meta") or {}
        title = meta.get("title")
        if isinstance(title, str) and title:
            mapping[title] = str(node_id)
    return mapping


def inject_txt2img_params(
    workflow: dict[str, Any],
    *,
    checkpoint_name: str,
    lora_name: str,
    lora_weight: float,
    positive: str,
    negative: str,
    width: int,
    height: int,
    seed: int,
    steps: int,
    cfg: float,
) -> dict[str, Any]:
    """深拷贝模板并写入生成参数；不修改磁盘上的工作流文件。"""
    prompt = copy.deepcopy(workflow)
    by_title = index_nodes_by_title(prompt)

    def require(title: str) -> str:
        node_id = by_title.get(title)
        if node_id is None:
            raise ComfyUIError(f"workflow missing node with title {title!r}")
        return node_id

    ckpt_id = require(TITLE_CHECKPOINT)
    lora_id = require(TITLE_LORA)
    pos_id = require(TITLE_POSITIVE)
    neg_id = require(TITLE_NEGATIVE)
    latent_id = require(TITLE_EMPTY_LATENT)
    sampler_id = require(TITLE_SAMPLER)

    prompt[ckpt_id]["inputs"]["ckpt_name"] = checkpoint_name
    prompt[lora_id]["inputs"]["lora_name"] = lora_name
    prompt[lora_id]["inputs"]["strength_model"] = float(lora_weight)
    prompt[lora_id]["inputs"]["strength_clip"] = float(lora_weight)
    prompt[pos_id]["inputs"]["text"] = positive
    prompt[neg_id]["inputs"]["text"] = negative
    prompt[latent_id]["inputs"]["width"] = int(width)
    prompt[latent_id]["inputs"]["height"] = int(height)
    prompt[sampler_id]["inputs"]["seed"] = int(seed)
    prompt[sampler_id]["inputs"]["steps"] = int(steps)
    prompt[sampler_id]["inputs"]["cfg"] = float(cfg)
    return prompt
