"""Frozen Windows launcher: mutex, free port, pywebview shell, tray, crash logging."""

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

from PIL import Image

from dorofill.app import (
    DEFAULT_CATALOG,
    DEFAULT_EXPORT_CONFIG,
    DEFAULT_HARDWARE_COMPATIBILITY,
    RESOURCE_ROOT,
    build_app,
    resolve_branding_dir,
)
from dorofill.paths import layout_for

MUTEX_NAME = "Local\\DoroFill.Application.6"
LOGGER = logging.getLogger("dorofill.launcher")


def _close_demo(demo) -> None:
    """Release Diffusers runtime (idempotent) then close Gradio."""
    release = getattr(demo, "_dorofill_release_local", None)
    if callable(release):
        try:
            release()
        except Exception:  # noqa: BLE001
            LOGGER.debug("release_local before close failed", exc_info=True)
    demo.close()

# Logical CSS pixels (Per-Monitor V2). Defaults sized for Gradio dual-pane + settings tables.
DEFAULT_WINDOW_WIDTH = 1280
DEFAULT_WINDOW_HEIGHT = 860
MIN_WINDOW_WIDTH = 1024
MIN_WINDOW_HEIGHT = 700
GEOMETRY_FILENAME = "window_geometry.json"

# Viewport probe used by --desktop-audit (WebView2 / Chromium).
_VIEWPORT_JS = """
({
  innerWidth: window.innerWidth,
  innerHeight: window.innerHeight,
  devicePixelRatio: window.devicePixelRatio,
  clientWidth: document.documentElement.clientWidth,
  clientHeight: document.documentElement.clientHeight,
  scrollWidth: document.documentElement.scrollWidth,
  scrollHeight: document.documentElement.scrollHeight,
  scrollX: document.documentElement.scrollWidth > document.documentElement.clientWidth + 2,
  visualViewportScale: (window.visualViewport && window.visualViewport.scale) || 1,
  bodyFont: getComputedStyle(document.body).fontFamily,
  bodyFontSize: getComputedStyle(document.body).fontSize,
  containerMaxWidth: (function () {
    var el = document.querySelector('.gradio-container');
    return el ? getComputedStyle(el).maxWidth : null;
  })(),
  containerPadding: (function () {
    var el = document.querySelector('.gradio-container');
    return el ? getComputedStyle(el).paddingLeft + ' ' + getComputedStyle(el).paddingRight : null;
  })(),
  mq1100: window.matchMedia('(max-width: 1100px)').matches,
  mq1360: window.matchMedia('(max-width: 1360px)').matches
})
"""


def _set_dpi_awareness() -> str:
    """Prefer Per-Monitor V2 so WebView2 uses real CSS pixels without blurry bitmap scaling."""
    if os.name != "nt":
        return "n/a"
    # Must run before any HWND / WinForms creation (including pywebview.start).
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        fn = ctypes.windll.user32.SetProcessDpiAwarenessContext
        fn.argtypes = [ctypes.c_void_p]
        fn.restype = ctypes.c_bool
        if fn(ctypes.c_void_p(-4)):
            return "PerMonitorV2"
    except Exception:  # noqa: BLE001
        LOGGER.debug("SetProcessDpiAwarenessContext failed", exc_info=True)
    try:
        # PROCESS_PER_MONITOR_DPI_AWARE = 2
        if ctypes.windll.shcore.SetProcessDpiAwareness(2) == 0:
            return "PerMonitor"
    except Exception:  # noqa: BLE001
        LOGGER.debug("SetProcessDpiAwareness failed", exc_info=True)
    try:
        ctypes.windll.user32.SetProcessDPIAware()
        return "SystemDPIAware"
    except Exception:  # noqa: BLE001
        LOGGER.debug("SetProcessDPIAware failed", exc_info=True)
        return "unset"


def _system_dpi_scale() -> dict[str, float | int]:
    if os.name != "nt":
        return {"dpi": 96, "scale_percent": 100}
    try:
        hdc = ctypes.windll.user32.GetDC(0)
        dpi = int(ctypes.windll.gdi32.GetDeviceCaps(hdc, 88))  # LOGPIXELSX
        ctypes.windll.user32.ReleaseDC(0, hdc)
        if dpi <= 0:
            dpi = 96
        return {"dpi": dpi, "scale_percent": round(dpi / 96 * 100)}
    except Exception:  # noqa: BLE001
        return {"dpi": 96, "scale_percent": 100}


def _geometry_path(layout) -> Path:
    return Path(layout.state) / GEOMETRY_FILENAME


def _load_window_geometry(layout) -> dict[str, int] | None:
    path = _geometry_path(layout)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        width = int(data["width"])
        height = int(data["height"])
        if width < MIN_WINDOW_WIDTH or height < MIN_WINDOW_HEIGHT:
            return None
        if width > 10000 or height > 10000:
            return None
        geo: dict[str, int] = {"width": width, "height": height}
        if "x" in data and "y" in data:
            x, y = int(data["x"]), int(data["y"])
            # Reject off-screen coordinates (simple primary-work-area gate).
            if -100 <= x <= 8000 and -100 <= y <= 8000:
                geo["x"] = x
                geo["y"] = y
        return geo
    except Exception:  # noqa: BLE001
        return None


def _save_window_geometry(layout, window) -> None:
    try:
        width = int(getattr(window, "width"))
        height = int(getattr(window, "height"))
        if width < MIN_WINDOW_WIDTH or height < MIN_WINDOW_HEIGHT:
            return
        payload = {
            "width": width,
            "height": height,
            "x": int(getattr(window, "x", 0) or 0),
            "y": int(getattr(window, "y", 0) or 0),
        }
        path = _geometry_path(layout)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:  # noqa: BLE001
        LOGGER.debug("save window geometry skipped", exc_info=True)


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


def _message_box(title: str, message: str, flags: int = 0x40) -> int:
    """Default to information icon so users notice startup notices."""
    if os.name == "nt":
        return int(ctypes.windll.user32.MessageBoxW(None, message, title, flags))
    return 0


def _acquire_mutex():
    if os.name != "nt":
        return None
    handle = ctypes.windll.kernel32.CreateMutexW(None, False, MUTEX_NAME)
    if not handle or ctypes.windll.kernel32.GetLastError() == 183:
        if handle:
            ctypes.windll.kernel32.CloseHandle(handle)
        return False
    return handle


def _brand_candidates() -> list[Path]:
    brand = resolve_branding_dir()
    roots = [
        brand,
        Path(sys.executable).resolve().parent / "resources" / "branding",
    ]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        roots.append(Path(meipass) / "resources" / "branding")
    return roots


def _brand_icon_path(*, prefer_ico: bool = False) -> Path | None:
    names = ("doro-icon.ico", "doro-icon.png", "doro-header.png") if prefer_ico else (
        "doro-icon.png",
        "doro-header.png",
        "doro-icon.ico",
    )
    for root in _brand_candidates():
        for name in names:
            path = root / name
            if path.is_file():
                return path
    return None


def _tray_image() -> Image.Image:
    icon_path = _brand_icon_path(prefer_ico=False)
    if icon_path is not None:
        image = Image.open(icon_path).convert("RGBA")
        image.thumbnail((64, 64), Image.Resampling.LANCZOS)
        canvas = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        canvas.paste(image, ((64 - image.width) // 2, (64 - image.height) // 2), image)
        return canvas
    from PIL import ImageDraw

    image = Image.new("RGBA", (64, 64), (252, 231, 243, 255))
    draw = ImageDraw.Draw(image)
    draw.ellipse((8, 8, 56, 56), fill=(244, 114, 182, 255))
    draw.text((20, 16), "D", fill="white")
    return image


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="DoroFill Windows desktop launcher")
    p.add_argument("--install-root", type=Path)
    p.add_argument(
        "--no-browser",
        action="store_true",
        help="不打开桌面窗口（仍启动本地 Gradio，便于诊断/冒烟）",
    )
    p.add_argument("--diagnostic", action="store_true")
    p.add_argument(
        "--desktop-audit",
        type=Path,
        help="在 pywebview/WebView2 壳内采集窗口与 viewport 指标后退出（写入 JSON）",
    )
    p.add_argument(
        "--mock-force",
        action="store_true",
        help="桌面审计/开发时强制 mock 生成后端",
    )
    return p


def _wait_http(url: str, *, timeout_sec: float = 45.0) -> bool:
    import urllib.request

    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if 200 <= int(resp.status) < 500:
                    return True
        except Exception:  # noqa: BLE001
            time.sleep(0.25)
    return False


def _run_tray_blocking(url: str, layout, demo, *, show_cb=None, destroy_cb=None) -> None:
    try:
        import pystray
    except ImportError:
        LOGGER.warning("pystray missing; sleeping until killed")
        while True:
            time.sleep(1)
        return

    def open_url(_icon=None, _item=None):
        if show_cb is not None:
            show_cb()
        else:
            webbrowser.open(url)

    def open_root(_icon=None, _item=None):
        os.startfile(layout.root)  # type: ignore[attr-defined]

    def open_models(_icon=None, _item=None):
        os.startfile(layout.models)  # type: ignore[attr-defined]

    def quit_app(icon, _item=None):
        try:
            if destroy_cb is not None:
                destroy_cb()
        finally:
            try:
                _close_demo(demo)
            finally:
                icon.stop()

    icon = pystray.Icon(
        "DoroFill",
        _tray_image(),
        "DoroFill",
        menu=pystray.Menu(
            pystray.MenuItem("显示窗口", open_url, default=True),
            pystray.MenuItem("打开安装目录", open_root),
            pystray.MenuItem("打开模型目录", open_models),
            pystray.MenuItem("退出", quit_app),
        ),
    )
    icon.run()


def _run_desktop_audit(window, layout, demo, report_path: Path, *, dpi_mode: str) -> None:
    """Collect default / min / maximized viewport metrics then shut down cleanly."""
    import webview

    samples: list[dict] = []
    scale = _system_dpi_scale()

    def snap(label: str) -> None:
        try:
            payload = window.evaluate_js(_VIEWPORT_JS)
        except Exception as exc:  # noqa: BLE001
            payload = {"error": f"{type(exc).__name__}: {exc}"}
        samples.append(
            {
                "label": label,
                "window_width": getattr(window, "width", None),
                "window_height": getattr(window, "height", None),
                "window_x": getattr(window, "x", None),
                "window_y": getattr(window, "y", None),
                "viewport": payload,
            }
        )

    def sequence() -> None:
        try:
            time.sleep(1.5)
            snap("default")
            try:
                window.resize(MIN_WINDOW_WIDTH, MIN_WINDOW_HEIGHT)
                time.sleep(0.8)
                snap("min_size")
            except Exception as exc:  # noqa: BLE001
                samples.append({"label": "min_size", "error": str(exc)})
            try:
                window.maximize()
                time.sleep(0.8)
                snap("maximized")
                window.restore()
                time.sleep(0.8)
                snap("restored")
            except Exception as exc:  # noqa: BLE001
                samples.append({"label": "maximize", "error": str(exc)})
            try:
                window.resize(1100, 720)
                time.sleep(0.6)
                snap("manual_1100x720")
            except Exception as exc:  # noqa: BLE001
                samples.append({"label": "manual_1100x720", "error": str(exc)})
        finally:
            report = {
                "container": "pywebview+edgechromium (WebView2)",
                "pywebview": "installed",
                "dpi_awareness": dpi_mode,
                "system_dpi": scale,
                "defaults": {
                    "width": DEFAULT_WINDOW_WIDTH,
                    "height": DEFAULT_WINDOW_HEIGHT,
                    "min_size": [MIN_WINDOW_WIDTH, MIN_WINDOW_HEIGHT],
                    "resizable": True,
                    "zoomable": False,
                    "maximizable": True,
                },
                "samples": samples,
                "note": "关闭主窗口默认隐藏到托盘；本审计模式会完整退出进程。",
            }
            try:
                report_path.parent.mkdir(parents=True, exist_ok=True)
                report_path.write_text(
                    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                LOGGER.info("desktop audit written: %s", report_path)
            except Exception:  # noqa: BLE001
                LOGGER.exception("desktop audit write failed")
            try:
                _save_window_geometry(layout, window)
            except Exception:  # noqa: BLE001
                pass
            try:
                window.destroy()
            except Exception:  # noqa: BLE001
                LOGGER.debug("audit destroy failed", exc_info=True)
            try:
                _close_demo(demo)
            except Exception:  # noqa: BLE001
                LOGGER.debug("audit demo.close failed", exc_info=True)
            try:
                webview.windows.clear()
            except Exception:  # noqa: BLE001
                pass

    threading.Thread(target=sequence, name="dorofill-desktop-audit", daemon=True).start()


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    dpi_mode = _set_dpi_awareness()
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
    from dorofill.persistence.paths import resolve_user_data_paths

    user_paths = resolve_user_data_paths()
    user_paths.ensure_dirs()
    # Prefer user-data logs; keep install layout dirs for models only when writable.
    try:
        layout.ensure_writable_dirs()
    except OSError:
        pass
    log_path = user_paths.logs / "dorofill.log"
    if sys.stdout is None:
        sys.stdout = log_path.open("a", encoding="utf-8", buffering=1)
    if sys.stderr is None:
        sys.stderr = log_path.open("a", encoding="utf-8", buffering=1)
    logging.basicConfig(
        level=logging.INFO,
        handlers=[RotatingFileHandler(log_path, maxBytes=2_000_000, backupCount=3, encoding="utf-8")],
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    LOGGER.info("dpi_awareness=%s system=%s", dpi_mode, _system_dpi_scale())
    if args.diagnostic:
        print(json.dumps({
            "install_root": str(layout.root),
            "writable": os.access(layout.root, os.W_OK),
            "user_data": str(user_paths.root),
            "user_db": str(user_paths.user_db),
            "cache_db": str(user_paths.cache_db),
            "builtin_db": str(layout.root / "resources" / "builtin.db"),
            "builtin_characters": str(layout.builtin_characters),
            "installed_characters": str(layout.installed_characters),
            "models": str(layout.models),
            "log": str(log_path),
            "branding": str(resolve_branding_dir()),
            "brand_icon": str(_brand_icon_path(prefer_ico=True)),
            "dpi_awareness": dpi_mode,
            "system_dpi": _system_dpi_scale(),
            "window_defaults": {
                "width": DEFAULT_WINDOW_WIDTH,
                "height": DEFAULT_WINDOW_HEIGHT,
                "min_size": [MIN_WINDOW_WIDTH, MIN_WINDOW_HEIGHT],
            },
        }, ensure_ascii=False, indent=2))
        return 0
    mutex = _acquire_mutex()
    if mutex is False:
        _message_box(
            "DoroFill",
            "DoroFill 已经在运行。\n请查看系统托盘（右下角）中的小 Doro 图标，右键选择「显示窗口」。",
            0x40,
        )
        return 2
    try:
        frozen_or_install = bool(getattr(sys, "frozen", False) or args.install_root)
        data_root = user_paths.root
        history_root = user_paths.history
        if frozen_or_install:
            characters_root = layout.builtin_characters
            if not any(Path(characters_root).glob("*/character.json")):
                characters_root = RESOURCE_ROOT / "characters"
            resource_root = layout.root / "resources"
            catalog_path = resource_root / "config" / "model_catalog.json"
            export_config_path = resource_root / "config" / "export.json"
            hardware_path = resource_root / "config" / "hardware_compatibility.json"
        else:
            characters_root = RESOURCE_ROOT / "characters"
            resource_root = RESOURCE_ROOT
            catalog_path = DEFAULT_CATALOG
            export_config_path = DEFAULT_EXPORT_CONFIG
            hardware_path = DEFAULT_HARDWARE_COMPATIBILITY
        port = _free_port()
        url = f"http://127.0.0.1:{port}"
        LOGGER.info("building app; url=%s frozen=%s data_root=%s", url, frozen_or_install, data_root)
        demo = build_app(
            characters_root=characters_root,
            data_root=data_root,
            catalog_path=catalog_path,
            export_config_path=export_config_path,
            history_root=history_root,
            resource_root=resource_root,
            hardware_compatibility_path=hardware_path,
            mock_force=bool(args.mock_force),
            mock=bool(args.mock_force),
        )
        demo.queue(default_concurrency_limit=1)
        launch_kwargs = {
            "server_name": "127.0.0.1",
            "server_port": port,
            "inbrowser": False,
            "prevent_thread_lock": True,
            "quiet": True,
            "css": getattr(demo, "_dorofill_css", None),
            "favicon_path": getattr(demo, "_dorofill_favicon", None),
            "theme": getattr(demo, "_dorofill_theme", None),
        }
        demo.launch(**{k: v for k, v in launch_kwargs.items() if v is not None})
        if not _wait_http(url):
            raise RuntimeError(f"Gradio 未在时限内就绪: {url}")
        LOGGER.info("gradio ready: %s", url)

        if args.no_browser:
            _run_tray_blocking(url, layout, demo)
            return 0

        window_ref: dict[str, object] = {}
        audit_mode = args.desktop_audit is not None

        def show_window() -> None:
            window = window_ref.get("window")
            if window is not None:
                try:
                    window.show()  # type: ignore[attr-defined]
                    window.restore()  # type: ignore[attr-defined]
                    return
                except Exception:  # noqa: BLE001
                    LOGGER.exception("window show failed")
            webbrowser.open(url)

        def destroy_window() -> None:
            window = window_ref.get("window")
            if window is None:
                return
            try:
                _save_window_geometry(layout, window)
            except Exception:  # noqa: BLE001
                pass
            try:
                window.destroy()  # type: ignore[attr-defined]
            except Exception:  # noqa: BLE001
                LOGGER.exception("window destroy failed")

        # Keep a tray icon early so a failed/hidden webview is still reachable.
        # Audit mode skips tray so the process can exit cleanly.
        tray_thread: threading.Thread | None = None
        if not audit_mode:
            tray_thread = threading.Thread(
                target=_run_tray_blocking,
                args=(url, layout, demo),
                kwargs={"show_cb": show_window, "destroy_cb": destroy_window},
                name="dorofill-tray",
                daemon=True,
            )
            tray_thread.start()

        try:
            import webview
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("pywebview import failed")
            _message_box(
                "DoroFill",
                "无法加载桌面窗口组件（pywebview）。\n将使用系统浏览器打开。\n\n"
                f"{type(exc).__name__}: {exc}",
            )
            webbrowser.open(url)
            if tray_thread is not None:
                while tray_thread.is_alive():
                    time.sleep(0.5)
            return 0

        ico = _brand_icon_path(prefer_ico=True)
        geo = _load_window_geometry(layout) or {}
        width = int(geo.get("width", DEFAULT_WINDOW_WIDTH))
        height = int(geo.get("height", DEFAULT_WINDOW_HEIGHT))
        create_kwargs: dict[str, object] = {
            "width": width,
            "height": height,
            "min_size": (MIN_WINDOW_WIDTH, MIN_WINDOW_HEIGHT),
            "resizable": True,
            "fullscreen": False,
            "minimized": False,
            "maximized": False,
            "confirm_close": False,
            "text_select": True,
            # Keep Ctrl+/- zoom off; respect OS accessibility separately from page zoom.
            "zoomable": False,
        }
        if "x" in geo and "y" in geo:
            create_kwargs["x"] = geo["x"]
            create_kwargs["y"] = geo["y"]
        LOGGER.info(
            "starting webview gui=edgechromium icon=%s size=%sx%s min=%sx%s dpi=%s",
            ico,
            width,
            height,
            MIN_WINDOW_WIDTH,
            MIN_WINDOW_HEIGHT,
            dpi_mode,
        )
        window = webview.create_window("DoroFill", url, **create_kwargs)
        window_ref["window"] = window

        def on_closing() -> bool:
            try:
                _save_window_geometry(layout, window)
            except Exception:  # noqa: BLE001
                pass
            if audit_mode:
                return True
            # Hide to tray; process keeps running.
            try:
                window.hide()
            except Exception:  # noqa: BLE001
                LOGGER.debug("window hide failed", exc_info=True)
            return False

        try:
            window.events.closing += on_closing
        except Exception:  # noqa: BLE001
            LOGGER.debug("closing hook unavailable", exc_info=True)

        if audit_mode:
            assert args.desktop_audit is not None
            _run_desktop_audit(
                window, layout, demo, Path(args.desktop_audit), dpi_mode=dpi_mode
            )

        start_kwargs: dict[str, object] = {"gui": "edgechromium"}
        if ico is not None:
            start_kwargs["icon"] = str(ico)
        try:
            webview.start(**start_kwargs)
            LOGGER.info("webview event loop ended")
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("webview start failed")
            _message_box(
                "DoroFill",
                "桌面窗口启动失败（常见原因：缺少 Edge WebView2 Runtime）。\n"
                "将使用系统浏览器打开。\n\n"
                f"{type(exc).__name__}: {exc}\n\n日志：{log_path}",
            )
            webbrowser.open(url)
            if tray_thread is not None:
                while tray_thread.is_alive():
                    time.sleep(0.5)
        return 0
    except Exception as exc:  # noqa: BLE001
        logging.exception("unhandled launcher error")
        _message_box("DoroFill 启动失败", f"{exc}\n\n详细日志：{log_path}", 0x10)
        return 1
    finally:
        if os.name == "nt" and mutex not in (None, False):
            ctypes.windll.kernel32.CloseHandle(mutex)


if __name__ == "__main__":
    raise SystemExit(main())
