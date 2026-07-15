from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from dorofill.direct_inference import (
    DirectInferencePaths,
    DirectInferenceRequest,
    SdScriptsDirectBackend,
)


def _paths(tmp_path: Path) -> DirectInferencePaths:
    python = tmp_path / "python.exe"
    sd_scripts = tmp_path / "sd-scripts"
    sd_scripts.mkdir()
    generator = sd_scripts / "sdxl_gen_img.py"
    base = tmp_path / "base.safetensors"
    lora = tmp_path / "lora.safetensors"
    for path in (python, generator, base, lora):
        path.write_bytes(b"x")
    return DirectInferencePaths(python, sd_scripts, base, lora, tmp_path / "outputs")


def _backend(paths: DirectInferencePaths, **kwargs) -> SdScriptsDirectBackend:
    return SdScriptsDirectBackend(
        paths,
        trigger="drx_doro",
        base_prompt="a small white quadrupedal chibi creature with fluffy pink hair and purple eyes",
        **kwargs,
    )


def test_prompt_has_exactly_one_leading_trigger() -> None:
    paths = DirectInferencePaths(Path("python"), Path("sd"), Path("base"), Path("lora"), Path("out"))
    prompt = _backend(paths).build_positive_prompt("drx_doro, happy, drx_doro waving")
    assert prompt.startswith("drx_doro, a small white quadrupedal")
    assert prompt.count("drx_doro") == 1


@pytest.mark.parametrize("width,height", [(513, 1024), (1024, 511), (1600, 1024)])
def test_invalid_dimensions_rejected(width: int, height: int) -> None:
    with pytest.raises(ValueError):
        SdScriptsDirectBackend.validate(
            DirectInferenceRequest(prompt="happy", width=width, height=height)
        )


def test_generate_records_reproducible_metadata(tmp_path: Path) -> None:
    paths = _paths(tmp_path)

    def fake_runner(command, **kwargs):
        outdir = Path(command[command.index("--outdir") + 1])
        Image.new("RGB", (64, 64), "pink").save(outdir / "im_000001.png")
        return subprocess.CompletedProcess(command, 0, stdout="loaded LoRA\n")

    backend = _backend(paths, runner=fake_runner)
    result = backend.generate(DirectInferenceRequest(prompt="happy", seed=42))
    record = json.loads(result.parameters_path.read_text(encoding="utf-8"))
    assert result.image_path.is_file()
    assert record["status"] == "succeeded"
    assert record["request"]["seed"] == 42
    assert record["positive_prompt"].startswith("drx_doro,")
    assert "--network_weights" in record["command"]
    assert result.log_path.read_text(encoding="utf-8") == "loaded LoRA\n"


def test_reserved_sd_scripts_prompt_switches_rejected() -> None:
    with pytest.raises(ValueError, match="保留参数"):
        SdScriptsDirectBackend.validate(
            DirectInferenceRequest(prompt="happy --n override")
        )
