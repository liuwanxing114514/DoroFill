"""本地 ComfyUI 后端包。"""

from dorofill.comfyui.capability import CapabilityChecker, CapabilityReport
from dorofill.comfyui.client import ComfyImageRef, ComfyUIClient, ComfyUIError
from dorofill.comfyui.workflow import inject_txt2img_params, load_workflow

__all__ = [
    "CapabilityChecker",
    "CapabilityReport",
    "ComfyImageRef",
    "ComfyUIClient",
    "ComfyUIError",
    "inject_txt2img_params",
    "load_workflow",
]
