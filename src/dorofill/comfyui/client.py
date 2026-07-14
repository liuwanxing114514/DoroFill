"""ComfyUI HTTP 客户端：健康检查、工作流提交、轮询与取图。"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urljoin
from urllib.request import Request, urlopen


class ComfyUIError(Exception):
    """ComfyUI 通信或任务失败。"""


@dataclass(frozen=True, slots=True)
class ComfyImageRef:
    filename: str
    subfolder: str = ""
    folder_type: str = "output"


@dataclass
class ComfyUIClient:
    """薄封装：默认 ``http://127.0.0.1:8188``。

    不做 slots，便于单测 monkeypatch。探测超时默认较短，避免 UI 卡死。
    ``/models/*`` 与 ``/object_info`` 结果短时缓存，减轻状态栏重复探测。
    """

    base_url: str = "http://127.0.0.1:8188"
    timeout_sec: float = 5.0
    poll_interval_sec: float = 0.5
    # 模型列表缓存秒数；0 表示不缓存
    model_list_cache_sec: float = 30.0
    client_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    _model_cache: dict[str, tuple[float, list[str]]] = field(
        default_factory=dict, repr=False, compare=False
    )

    def _url(self, path: str) -> str:
        base = self.base_url.rstrip("/") + "/"
        return urljoin(base, path.lstrip("/"))

    def _request(
        self,
        method: str,
        path: str,
        *,
        data: bytes | None = None,
        headers: Mapping[str, str] | None = None,
        timeout: float | None = None,
    ) -> bytes:
        hdrs = {"Accept": "application/json", **(headers or {})}
        req = Request(self._url(path), data=data, headers=hdrs, method=method)
        try:
            with urlopen(req, timeout=timeout or self.timeout_sec) as resp:
                return resp.read()
        except HTTPError as exc:
            body = ""
            try:
                body = exc.read().decode("utf-8", errors="replace")
            except Exception:  # noqa: BLE001 — 错误体可读性优先，忽略二次失败
                pass
            raise ComfyUIError(
                f"ComfyUI HTTP {exc.code} on {path}: {body or exc.reason}"
            ) from exc
        except URLError as exc:
            raise ComfyUIError(
                f"ComfyUI unreachable at {self.base_url}: {exc.reason}"
            ) from exc
        except (TimeoutError, OSError, ConnectionError) as exc:
            # RemoteDisconnected / ConnectionReset 等不全是 URLError
            raise ComfyUIError(
                f"ComfyUI unreachable at {self.base_url}: {exc}"
            ) from exc

    def _get_json(self, path: str) -> Any:
        raw = self._request("GET", path)
        if not raw:
            return None
        return json.loads(raw.decode("utf-8"))

    def _post_json(self, path: str, payload: dict[str, Any]) -> Any:
        raw = self._request(
            "POST",
            path,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        return json.loads(raw.decode("utf-8"))

    def health_check(self) -> bool:
        """能连通且返回系统信息即视为健康。"""
        try:
            data = self._get_json("/system_stats")
            return isinstance(data, dict)
        except ComfyUIError:
            return False

    def system_stats(self) -> dict[str, Any]:
        data = self._get_json("/system_stats")
        if not isinstance(data, dict):
            raise ComfyUIError("unexpected /system_stats payload")
        return data

    def list_checkpoints(self) -> list[str]:
        return self._list_models("checkpoints")

    def list_loras(self) -> list[str]:
        return self._list_models("loras")

    def clear_model_cache(self) -> None:
        self._model_cache.clear()

    def _list_models(self, folder: str) -> list[str]:
        """优先 ``/models/{folder}``；失败时从 object_info 回退（体积大，故有缓存）。"""
        now = time.monotonic()
        cached = self._model_cache.get(folder)
        if (
            cached is not None
            and self.model_list_cache_sec > 0
            and now - cached[0] < self.model_list_cache_sec
        ):
            return list(cached[1])

        names: list[str] = []
        try:
            data = self._get_json(f"/models/{folder}")
            if isinstance(data, list):
                names = [str(x) for x in data]
        except ComfyUIError:
            names = self._models_from_object_info(folder)

        if self.model_list_cache_sec > 0:
            self._model_cache[folder] = (now, names)
        return list(names)

    def _models_from_object_info(self, folder: str) -> list[str]:
        # object_info 很大，仅作老版本 ComfyUI 回退
        info = self._get_json("/object_info")
        if not isinstance(info, dict):
            return []
        if folder == "checkpoints":
            node = info.get("CheckpointLoaderSimple") or {}
            key = "ckpt_name"
        elif folder == "loras":
            node = info.get("LoraLoader") or {}
            key = "lora_name"
        else:
            return []
        options = node.get("input", {}).get("required", {}).get(key, [[]])[0]
        return [str(x) for x in options] if isinstance(options, list) else []

    def queue_prompt(self, workflow: dict[str, Any]) -> str:
        payload = {"prompt": workflow, "client_id": self.client_id}
        result = self._post_json("/prompt", payload)
        if not isinstance(result, dict) or "prompt_id" not in result:
            raise ComfyUIError(f"unexpected /prompt response: {result!r}")
        node_errors = result.get("node_errors") or {}
        if node_errors:
            raise ComfyUIError(f"ComfyUI node_errors: {node_errors}")
        return str(result["prompt_id"])

    def get_history(self, prompt_id: str) -> dict[str, Any] | None:
        data = self._get_json(f"/history/{prompt_id}")
        if not isinstance(data, dict):
            return None
        entry = data.get(prompt_id)
        return entry if isinstance(entry, dict) else None

    def wait_for_images(
        self,
        prompt_id: str,
        *,
        timeout_sec: float = 300.0,
    ) -> list[ComfyImageRef]:
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            history = self.get_history(prompt_id)
            if history is not None:
                status = history.get("status") or {}
                msgs = status.get("messages") or []
                if status.get("status_str") == "error" or _has_execution_error(
                    msgs
                ):
                    raise ComfyUIError(f"ComfyUI execution_error: {msgs}")

                refs = _extract_image_refs(history.get("outputs") or {})
                if refs:
                    return refs
                if status.get("completed") is True:
                    raise ComfyUIError(
                        f"prompt {prompt_id} completed with no images"
                    )
            time.sleep(self.poll_interval_sec)
        raise ComfyUIError(
            f"timed out waiting for prompt {prompt_id} after {timeout_sec}s"
        )

    def download_image(self, ref: ComfyImageRef) -> bytes:
        query = urlencode(
            {
                "filename": ref.filename,
                "subfolder": ref.subfolder,
                "type": ref.folder_type,
            }
        )
        return self._request("GET", f"/view?{query}")


def _has_execution_error(messages: Any) -> bool:
    if not isinstance(messages, list):
        return False
    return any(
        isinstance(m, list) and m and m[0] == "execution_error" for m in messages
    )


def _extract_image_refs(outputs: Mapping[str, Any]) -> list[ComfyImageRef]:
    refs: list[ComfyImageRef] = []
    for node_out in outputs.values():
        if not isinstance(node_out, dict):
            continue
        for img in node_out.get("images") or []:
            if not isinstance(img, dict) or "filename" not in img:
                continue
            refs.append(
                ComfyImageRef(
                    filename=str(img["filename"]),
                    subfolder=str(img.get("subfolder") or ""),
                    folder_type=str(img.get("type") or "output"),
                )
            )
    return refs
