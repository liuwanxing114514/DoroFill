"""Frozen Windows launcher: mutex, free port, browser, tray, and crash logging."""

from __future__ import annotations

import argparse
import ctypes
import json
import logging
import os
import secrets
import socket
import sys
import threading
import time
import webbrowser
from logging.handlers import RotatingFileHandler
from pathlib import Path

from PIL import Image, ImageDraw

from dorofill.app import build_app
from dorofill.paths import layout_for

MUTEX_NAME = "Local\\DoroFill.Application.6"


def _free_port() -> int:
    for _ in range(128):
        candidate = 49152 + secrets.randbelow(65535 - 49152)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", candidate))
            except OSError:
                continue
            return candidate
    raise OSError("cannot find an available high local port")


def _message_box(title: str, message: str) -> None:
    if os.name == "nt":
        ctypes.windll.user32.MessageBoxW(None, message, title, 0x10)


def _acquire_mutex():
    if os.name != "nt":
        return None
    handle = ctypes.windll.kernel32.CreateMutexW(None, False, MUTEX_NAME)
    if not handle or ctypes.windll.kernel32.GetLastError() == 183:
        if handle:
            ctypes.windll.kernel32.CloseHandle(handle)
        return False
    return handle


def _tray_image() -> Image.Image:
    image = Image.new("RGBA", (64, 64), (252, 231, 243, 255))
    draw = ImageDraw.Draw(image)
    draw.ellipse((8, 8, 56, 56), fill=(244, 114, 182, 255))
    draw.text((20, 16), "D", fill="white")
    return image


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DoroFill Windows desktop launcher")
    p.add_argument("--install-root", type=Path)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--diagnostic", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    layout = layout_for(args.install_root)
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    bypass = "127.0.0.1,localhost"
    for name in ("NO_PROXY", "no_proxy"):
        current = os.environ.get(name, "")
        values = [value.strip() for value in current.split(",") if value.strip()]
        for value in bypass.split(","):
            if value not in values:
                values.append(value)
        os.environ[name] = ",".join(values)
    layout.ensure_writable_dirs()
    log_path = layout.logs / "dorofill.log"
    if sys.stdout is None:
        sys.stdout = log_path.open("a", encoding="utf-8", buffering=1)
    if sys.stderr is None:
        sys.stderr = log_path.open("a", encoding="utf-8", buffering=1)
    logging.basicConfig(
        level=logging.INFO,
        handlers=[RotatingFileHandler(log_path, maxBytes=2_000_000, backupCount=3, encoding="utf-8")],
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.diagnostic:
        print(json.dumps({
            "install_root": str(layout.root),
            "writable": os.access(layout.root, os.W_OK),
            "builtin_characters": str(layout.builtin_characters),
            "installed_characters": str(layout.installed_characters),
            "models": str(layout.models),
            "log": str(log_path),
        }, ensure_ascii=False, indent=2))
        return 0
    mutex = _acquire_mutex()
    if mutex is False:
        _message_box("DoroFill", "DoroFill 已经在运行。请使用系统托盘中的现有实例。")
        return 2
    try:
        resource_root = layout.root / "resources"
        port = _free_port()
        url = f"http://127.0.0.1:{port}"
        demo = build_app(
            characters_root=[layout.builtin_characters, layout.installed_characters],
            data_root=layout.root,
            catalog_path=resource_root / "config" / "model_catalog.json",
            export_config_path=resource_root / "config" / "export.json",
            history_root=layout.outputs / "history",
            resource_root=resource_root,
            hardware_compatibility_path=resource_root / "config" / "hardware_compatibility.json",
        )
        demo.queue(default_concurrency_limit=1)
        demo.launch(
            server_name="127.0.0.1",
            server_port=port,
            inbrowser=False,
            prevent_thread_lock=True,
            quiet=True,
        )
        if not args.no_browser:
            webbrowser.open(url)

        try:
            import pystray
        except ImportError:
            while True:
                time.sleep(1)

        def open_url(_icon=None, _item=None):
            webbrowser.open(url)

        def open_root(_icon=None, _item=None):
            os.startfile(layout.root)  # type: ignore[attr-defined]

        def open_models(_icon=None, _item=None):
            os.startfile(layout.models)  # type: ignore[attr-defined]

        def quit_app(icon, _item=None):
            demo.close()
            icon.stop()

        icon = pystray.Icon(
            "DoroFill",
            _tray_image(),
            "DoroFill",
            menu=pystray.Menu(
                pystray.MenuItem("打开 DoroFill", open_url, default=True),
                pystray.MenuItem("打开安装目录", open_root),
                pystray.MenuItem("打开模型目录", open_models),
                pystray.MenuItem("退出", quit_app),
            ),
        )
        icon.run()
        return 0
    except Exception as exc:  # noqa: BLE001
        logging.exception("unhandled launcher error")
        _message_box("DoroFill 启动失败", f"{exc}\n\n详细日志：{log_path}")
        return 1
    finally:
        if os.name == "nt" and mutex not in (None, False):
            ctypes.windll.kernel32.CloseHandle(mutex)


if __name__ == "__main__":
    raise SystemExit(main())
