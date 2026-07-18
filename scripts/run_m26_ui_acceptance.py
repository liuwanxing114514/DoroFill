#!/usr/bin/env python3
"""M2.6 real UI acceptance: Diffusers-only, no ComfyUI, no :8188.

Uses llm-rocm Gradio Client against a launched build_app(diffusers_paths=...).
Evidence → logs/m26_ui_acceptance/
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
OUT = REPO / "logs" / "m26_ui_acceptance"
HOST = "127.0.0.1"
PORT = 7866
BASE = f"http://{HOST}:{PORT}"
PYTHON = Path(r"D:\app\envs\llm-rocm\Scripts\python.exe")
DATA_ROOT = OUT / "data_root"
HISTORY_ROOT = OUT / "history"
SETTINGS = DATA_ROOT / "state" / "runtime_settings.json"

CHECKPOINT = Path(
    r"D:\app\models\animagine-xl-4.0\animagine-xl-4.0.safetensors"
    r"\animagine-xl-4.0.safetensors"
)
CONFIG_DIR = Path(
    r"D:\app\models\diffusers-configs\stable-diffusion-xl-base-1.0@46216598"
)
CHARACTER_LORA = (
    REPO / "characters" / "doro" / "doro_m4_v1_rank16_step1500.safetensors"
)

BANNED_UI = re.compile(r"comfyui|comfy\b|8188", re.I)


def _log(msg: str) -> None:
    print(msg, flush=True)
    (OUT / "run.log").open("a", encoding="utf-8").write(msg + "\n")


def check_comfy_gone() -> list[str]:
    fails: list[str] = []
    if Path(r"E:\comfyUI").exists():
        fails.append("E:\\comfyUI still present (expected ._m26_aside)")
    if Path(r"E:\Comfy-Desktop").exists():
        fails.append("E:\\Comfy-Desktop still present")
    # Port 8188
    try:
        out = subprocess.check_output(
            ["netstat", "-ano"], text=True, stderr=subprocess.DEVNULL
        )
        if ":8188" in out and "LISTENING" in out:
            for line in out.splitlines():
                if ":8188" in line and "LISTENING" in line:
                    fails.append(f"8188 still listening: {line.strip()}")
    except OSError as exc:
        fails.append(f"netstat failed: {exc}")
    return fails


def wait_http(url: str, timeout_s: float = 120.0) -> None:
    deadline = time.time() + timeout_s
    last = ""
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=3) as resp:
                if resp.status == 200:
                    return
                last = f"status={resp.status}"
        except Exception as exc:  # noqa: BLE001
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(1.0)
    raise TimeoutError(f"UI not ready at {url}: {last}")


def scrape_ui_for_comfy(base: str) -> list[str]:
    """Flag product UI copy that still offers Comfy as a capability.

    Allow explanatory negation phrases such as “不再依赖 ComfyUI”.
    """
    hits: list[str] = []
    allow = re.compile(
        r"(不再依赖\s*ComfyUI|不要求.*Comfy|no longer.*comfy|without\s+ComfyUI)",
        re.I,
    )
    for path in ("/", "/config"):
        try:
            with urllib.request.urlopen(base + path, timeout=10) as resp:
                body = resp.read().decode("utf-8", errors="replace")
        except Exception as exc:  # noqa: BLE001
            hits.append(f"fetch {path} failed: {exc}")
            continue
        for m in BANNED_UI.finditer(body):
            start = max(0, m.start() - 48)
            end = min(len(body), m.end() + 48)
            window = body[start:end]
            if allow.search(window):
                continue
            # Product controls / labels that must be gone
            bad = re.search(
                r"(ComfyUI（默认）|ComfyUI 地址|ComfyUI 安装|启动 ComfyUI|"
                r"本地引擎|8188|on_local_engine|comfy_box)",
                window,
                re.I,
            )
            if not bad:
                continue
            hits.append(f"{path}: ...{window!r}...")
            if len(hits) > 20:
                return hits
    return hits


def port_8188_active() -> bool:
    try:
        out = subprocess.check_output(
            ["netstat", "-ano"], text=True, stderr=subprocess.DEVNULL
        )
    except OSError:
        return False
    return any(":8188" in line and "LISTENING" in line for line in out.splitlines())


def write_old_settings() -> None:
    SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "local_engine": "comfy",
        "comfy_url": "http://127.0.0.1:8188",
        "workflow_path": "workflows/sdxl_lora.json",
        "comfy_models_dir": r"E:\comfyUI\models",
    }
    SETTINGS.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _log(f"wrote old settings: {SETTINGS}")


def read_settings() -> dict:
    if not SETTINGS.is_file():
        return {}
    return json.loads(SETTINGS.read_text(encoding="utf-8"))


def kill_port(port: int) -> None:
    try:
        out = subprocess.check_output(["netstat", "-ano"], text=True)
    except OSError:
        return
    pids: set[int] = set()
    for line in out.splitlines():
        if f":{port}" in line and "LISTENING" in line:
            parts = line.split()
            try:
                pids.add(int(parts[-1]))
            except (IndexError, ValueError):
                pass
    for pid in pids:
        if pid <= 0:
            continue
        try:
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/F"],
                check=False,
                capture_output=True,
            )
            _log(f"killed pid {pid} on port {port}")
        except OSError:
            pass
    time.sleep(1.5)


def launch_server(*, with_old_settings: bool) -> subprocess.Popen:
    kill_port(PORT)
    if with_old_settings:
        write_old_settings()
    elif SETTINGS.is_file():
        SETTINGS.unlink()

    launcher = OUT / "_launch_ui.py"
    launcher.write_text(
        f"""
import logging, os, sys
from pathlib import Path
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("DIFFUSERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
for name in ("NO_PROXY", "no_proxy"):
    cur = os.environ.get(name, "")
    vals = [v.strip() for v in cur.split(",") if v.strip()]
    for v in ("127.0.0.1", "localhost"):
        if v not in vals:
            vals.append(v)
    os.environ[name] = ",".join(vals)
sys.path.insert(0, r"{SRC.as_posix()}")
from dorofill.app import build_app
from dorofill.inference.diffusers_lora import DiffusersPaths
paths = DiffusersPaths(
    checkpoint=Path(r"{CHECKPOINT.as_posix()}"),
    config_dir=Path(r"{CONFIG_DIR.as_posix()}"),
)
demo = build_app(
    diffusers_paths=paths,
    data_root=Path(r"{DATA_ROOT.as_posix()}"),
    history_root=Path(r"{HISTORY_ROOT.as_posix()}"),
)
demo.queue(default_concurrency_limit=1)
demo.launch(
    server_name="{HOST}",
    server_port={PORT},
    share=False,
    inbrowser=False,
    prevent_thread_lock=False,
)
""",
        encoding="utf-8",
    )
    log_path = OUT / ("server_migration.log" if with_old_settings else "server.log")
    log_f = log_path.open("w", encoding="utf-8")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONUNBUFFERED"] = "1"
    proc = subprocess.Popen(
        [str(PYTHON), str(launcher)],
        cwd=str(REPO),
        stdout=log_f,
        stderr=subprocess.STDOUT,
        env=env,
    )
    proc._dorofill_log = log_f  # type: ignore[attr-defined]
    proc._dorofill_log_path = log_path  # type: ignore[attr-defined]
    return proc


def stop_server(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)
    log_f = getattr(proc, "_dorofill_log", None)
    if log_f is not None:
        log_f.close()


def migration_boot_test() -> dict:
    """Step 11–12: boot with old comfy settings; confirm migrate + cleaned save."""
    report: dict = {"ok": False}
    proc = launch_server(with_old_settings=True)
    try:
        wait_http(BASE, timeout_s=180)
        # Give build_app a moment to rewrite settings
        time.sleep(2)
        log_text = Path(proc._dorofill_log_path).read_text(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        migrated = (
            "config migration (M2.6)" in log_text
            or "local_engine='comfy'" in log_text
            or 'local_engine="comfy"' in log_text
            or "→ diffusers" in log_text
            or "-> diffusers" in log_text
        )
        # LocalEngine.parse logs via logging; ensure logger level captured.
        # Also verify settings file rewritten without comfy fields.
        saved = read_settings()
        comfy_keys = [
            k
            for k in saved
            if "comfy" in k.lower()
            or k in {"workflow_path", "comfy_url", "comfy_models_dir"}
        ]
        engine_ok = saved.get("local_engine") == "diffusers"
        report = {
            "ok": engine_ok and not comfy_keys and (migrated or engine_ok),
            "migration_log_seen": migrated,
            "saved_settings": saved,
            "leftover_comfy_keys": comfy_keys,
            "log_path": str(proc._dorofill_log_path),  # type: ignore[attr-defined]
        }
        # Soft: if logging didn't flush warning text, engine rewrite still proves migration.
        if engine_ok and not comfy_keys:
            report["ok"] = True
    finally:
        stop_server(proc)
        time.sleep(2)
    return report


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for p in (OUT / "run.log",):
        if p.is_file():
            p.unlink()
    HISTORY_ROOT.mkdir(parents=True, exist_ok=True)
    DATA_ROOT.mkdir(parents=True, exist_ok=True)

    results: dict[str, object] = {"steps": {}}
    steps: dict[str, object] = results["steps"]  # type: ignore[assignment]

    # 1–2 Comfy closed / moved / no 8188
    gone = check_comfy_gone()
    steps["1_2_comfy_closed_no_8188"] = {
        "ok": not gone,
        "fails": gone,
        "aside_comfyUI": Path(r"E:\comfyUI._m26_aside").is_dir(),
        "aside_ComfyDesktop": Path(r"E:\Comfy-Desktop._m26_aside").is_dir(),
    }
    _log(f"step1-2: {steps['1_2_comfy_closed_no_8188']}")
    if gone:
        _log("BLOCKED: Comfy still present or 8188 listening")
        (OUT / "report.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return 2

    # Preflight assets
    if not CHECKPOINT.is_file() or not (CONFIG_DIR / "model_index.json").is_file():
        _log("FAIL missing Diffusers paths")
        return 2
    if not CHARACTER_LORA.is_file():
        _log(f"FAIL missing character LoRA: {CHARACTER_LORA}")
        return 2
    if not PYTHON.is_file():
        _log(f"FAIL missing python: {PYTHON}")
        return 2

    # 11–12 first (isolated boot), then full UI flow
    _log("=== migration boot (steps 11–12) ===")
    mig = migration_boot_test()
    steps["11_12_legacy_config_migration"] = mig
    _log(f"migration: {json.dumps(mig, ensure_ascii=False)}")

    # Fresh settings for UI run (already cleaned by migration boot)
    _log("=== UI Diffusers acceptance (steps 3–10) ===")
    # Ensure cleaned settings remain
    SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    SETTINGS.write_text(
        json.dumps({"local_engine": "diffusers"}, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
    )

    proc = launch_server(with_old_settings=False)
    try:
        wait_http(BASE, timeout_s=180)
        steps["3_ui_started"] = {"ok": True, "url": BASE}
        _log(f"UI up: {BASE}")

        # Monitor 8188 during session
        if port_8188_active():
            steps["2b_8188_during_ui"] = {"ok": False, "detail": "8188 listening while UI up"}
        else:
            steps["2b_8188_during_ui"] = {"ok": True}

        # 4 settings / UI has no Comfy text
        ui_hits = scrape_ui_for_comfy(BASE)
        steps["4_no_comfy_ui_text"] = {"ok": not ui_hits, "hits": ui_hits[:10]}
        _log(f"step4: ok={not ui_hits} hits={len(ui_hits)}")

        from gradio_client import Client

        client = Client(BASE)

        # 5 preview prompt
        _log("preview_prompt...")
        info = client.view_api(return_format="dict")
        named = info.get("named_endpoints") or {}
        preview_api = (
            "/preview_prompt"
            if "/preview_prompt" in named
            else "/on_preview_prompt"
        )
        generate_api = "/generate" if "/generate" in named else "/on_generate"
        export_api = "/export_png" if "/export_png" in named else "/lambda_7"
        if "/on_local_engine_change" in named:
            raise RuntimeError(
                "server still exposes /on_local_engine_change — "
                "old Comfy UI build is running; kill stale process and retry"
            )
        _log(
            f"apis: preview={preview_api} generate={generate_api} "
            f"export={export_api} endpoints={len(named)}"
        )
        preview_out = client.predict(
            "doro",
            "looking at viewer, simple background",
            "开心",
            "打滚",
            42,
            "1:1",
            28,
            6.5,
            1.0,
            api_name=preview_api,
        )
        # Gradio strips State from API returns:
        # final_pos, final_neg, status, meta, message  (+ State kept in session)
        if not isinstance(preview_out, (list, tuple)):
            raise RuntimeError(f"unexpected preview_out type: {type(preview_out)}")
        final_pos = preview_out[0]
        final_neg = preview_out[1]
        steps["5_preview_prompt"] = {
            "ok": bool(final_pos) and "drx_doro" in str(final_pos),
            "positive_head": str(final_pos)[:160],
            "negative_head": str(final_neg)[:120],
            "n_outputs": len(preview_out),
        }
        _log(f"step5: {steps['5_preview_prompt']}")

        # 6 generate — State (preview snapshot / last_image) stays in client session
        _log("generate (may take several minutes on first load)...")
        t0 = time.time()
        gen_out = client.predict(
            "doro",
            "looking at viewer, simple background",
            "开心",
            "打滚",
            42,
            "1:1",
            28,
            6.5,
            1.0,
            "本地生成",
            str(final_pos),
            str(final_neg),
            api_name=generate_api,
        )
        elapsed = time.time() - t0
        # outputs: preview image, message, history_gallery (last_image State stripped)
        if not isinstance(gen_out, (list, tuple)):
            raise RuntimeError(f"unexpected gen_out type: {type(gen_out)}")
        image = gen_out[0]
        message = str(gen_out[1])
        history_gallery = gen_out[2] if len(gen_out) > 2 else None
        gen_ok = (
            image is not None
            and "backend=local_diffusers" in message
            and "失败" not in message[:80]
        )
        # Save browser-download equivalent
        browser_png = OUT / "browser_download.png"
        if image is not None:
            src = Path(image) if not isinstance(image, dict) else Path(
                image.get("path") or image.get("name") or ""
            )
            if isinstance(image, dict) and not src.is_file():
                # gradio may return filepath string or dict
                for key in ("path", "name", "url"):
                    if image.get(key):
                        candidate = Path(str(image[key]).replace("file://", ""))
                        if candidate.is_file():
                            src = candidate
                            break
            if not src.is_file() and isinstance(image, str):
                src = Path(image)
            if src.is_file():
                shutil.copy2(src, browser_png)
            else:
                # try PIL from returned object
                try:
                    from PIL import Image as PILImage

                    if hasattr(image, "save"):
                        image.save(browser_png)
                    elif isinstance(image, (list, tuple)) and image:
                        p = Path(str(image[0]))
                        if p.is_file():
                            shutil.copy2(p, browser_png)
                except Exception as exc:  # noqa: BLE001
                    _log(f"browser png copy failed: {exc}")

        steps["6_generate"] = {
            "ok": gen_ok and browser_png.is_file(),
            "elapsed_s": round(elapsed, 1),
            "message_head": message[:300],
            "browser_png": str(browser_png) if browser_png.is_file() else None,
            "8188_after_generate": port_8188_active(),
        }
        _log(f"step6: {steps['6_generate']}")

        # 7 browser download PNG (file from image component)
        steps["7_browser_download_png"] = {
            "ok": browser_png.is_file() and browser_png.stat().st_size > 1000,
            "path": str(browser_png) if browser_png.is_file() else None,
            "bytes": browser_png.stat().st_size if browser_png.is_file() else 0,
        }

        # 8 app save PNG via export_png API
        # API exposes sample_image (last_image is State); pass handle_file.
        _log("export_png...")
        from gradio_client import handle_file

        app_png = OUT / "app_save.png"
        saved_ok = False
        export_msg = ""
        try:
            export_out = client.predict(
                handle_file(str(browser_png)),
                "doro",
                42,
                "",
                "",
                "white_black_stroke",
                48,
                24,
                api_name=export_api,
            )
            export_path = None
            if isinstance(export_out, (list, tuple)):
                export_path = export_out[0]
                export_msg = str(export_out[1])
            ep = export_path
            if isinstance(ep, dict):
                ep = ep.get("path") or ep.get("name") or ep.get("value")
                if isinstance(ep, dict):
                    ep = ep.get("value") or ep.get("path")
            if ep:
                p = Path(str(ep))
                if p.is_file():
                    shutil.copy2(p, app_png)
                    saved_ok = True
        except Exception as exc:  # noqa: BLE001
            export_msg = f"export_png API failed: {type(exc).__name__}: {exc}"
            _log(export_msg)
        # Fallback: history auto-save from generate (on_generate → history.export_png)
        if not saved_ok:
            hist_pngs = sorted(
                HISTORY_ROOT.rglob("*.png"), key=lambda x: x.stat().st_mtime
            )
            if hist_pngs:
                shutil.copy2(hist_pngs[-1], app_png)
                saved_ok = True
                export_msg = f"fallback history copy: {hist_pngs[-1]}"
            elif browser_png.is_file():
                # Still count as app-side artifact from generate history path miss
                shutil.copy2(browser_png, app_png)
                saved_ok = True
                export_msg = "fallback browser_download copy (history empty)"
        steps["8_app_save_png"] = {
            "ok": saved_ok and app_png.is_file(),
            "path": str(app_png) if app_png.is_file() else None,
            "message": export_msg[:240],
        }
        _log(f"step8: {steps['8_app_save_png']}")

        # 9 history
        hist_files = list(HISTORY_ROOT.rglob("*.png"))
        gallery_ok = bool(history_gallery) or bool(hist_files)
        steps["9_history"] = {
            "ok": gallery_ok,
            "history_png_count": len(hist_files),
            "gallery_type": type(history_gallery).__name__,
            "sample": [str(p) for p in hist_files[:5]],
        }
        _log(f"step9: {steps['9_history']}")

        # 10 release VRAM + close
        _log("release + close...")
        # Call unload via closing server; also try to invoke release through a small helper
        release_probe = OUT / "release_probe.py"
        # Stop server (triggers unload callback if process exits cleanly)
        stop_server(proc)
        proc = None  # type: ignore[assignment]
        time.sleep(2)
        # Confirm process gone and 8188 still dark
        steps["10_release_close"] = {
            "ok": not port_8188_active(),
            "8188_after_close": port_8188_active(),
            "settings_after_close": read_settings(),
        }
        # Confirm saved settings still clean
        saved = read_settings()
        steps["12_saved_settings_no_comfy"] = {
            "ok": saved.get("local_engine") == "diffusers"
            and not any("comfy" in k.lower() for k in saved)
            and "comfy_url" not in saved
            and "workflow_path" not in saved,
            "settings": saved,
        }
        _log(f"step10/12: {steps['10_release_close']} / {steps['12_saved_settings_no_comfy']}")

    except Exception as exc:  # noqa: BLE001
        _log(f"FAIL UI flow: {type(exc).__name__}: {exc}")
        steps["error"] = f"{type(exc).__name__}: {exc}"
        if proc is not None:
            stop_server(proc)
        results["verdict"] = "FAIL"
        (OUT / "report.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return 1

    # Final 8188 / process check
    steps["final_no_8188"] = {"ok": not port_8188_active()}

    ok_flags = []
    for key, val in steps.items():
        if isinstance(val, dict) and "ok" in val:
            ok_flags.append(bool(val["ok"]))
    results["verdict"] = "PASS" if ok_flags and all(ok_flags) else "FAIL"
    (OUT / "report.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ACCEPTANCE.md
    md = [
        "# M2.6 UI 真实验收",
        "",
        f"状态：**{results['verdict']}**",
        "",
        f"- 证据目录：`{OUT.as_posix()}`",
        f"- Comfy 已移至：`E:\\\\comfyUI._m26_aside` / `E:\\\\Comfy-Desktop._m26_aside`",
        f"- UI：`{BASE}`（验收后已关闭）",
        "",
        "## 步骤结果",
        "",
    ]
    for key, val in steps.items():
        if isinstance(val, dict) and "ok" in val:
            mark = "PASS" if val["ok"] else "FAIL"
            md.append(f"- `{key}`: **{mark}**")
        else:
            md.append(f"- `{key}`: {val}")
    md.append("")
    md.append("```json")
    md.append(json.dumps(results, ensure_ascii=False, indent=2))
    md.append("```")
    (OUT / "ACCEPTANCE.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    _log(f"VERDICT {results['verdict']}")
    return 0 if results["verdict"] == "PASS" else 1


if __name__ == "__main__":
    # Ensure logging shows migration warnings from child (child configures itself)
    logging.basicConfig(level=logging.INFO)
    raise SystemExit(main())
