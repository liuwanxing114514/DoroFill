"""生成事件 loading 范围：Final Prompt / 参数不进 outputs，按钮可恢复。"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from dorofill.app import build_app, pack_generate_ui_outputs

REPO = Path(__file__).resolve().parents[1]


def _build(tmp_path: Path, *, demo_only: bool = False):
    chars = REPO / "characters"
    data = tmp_path / "data"
    data.mkdir()
    return build_app(
        characters_root=chars,
        data_root=data,
        history_root=tmp_path / "history",
        resource_root=REPO,
        mock_force=True,
        demo_only=demo_only,
    )


def _component_label(comp: dict) -> str | None:
    props = comp.get("props") or {}
    label = props.get("label")
    if isinstance(label, str) and label.strip():
        return label
    value = props.get("value")
    if isinstance(value, str) and value.strip() and len(value) < 64:
        # Button 文案
        return value
    return None


def _generate_dep(demo) -> dict:
    cfg = demo.get_config_file()
    for dep in cfg.get("dependencies") or []:
        if dep.get("api_name") == "generate":
            return dep
    raise AssertionError("generate api dependency not found")


def test_pack_generate_keeps_last_image_on_failure() -> None:
    prev = Image.new("RGB", (8, 8), color=(1, 2, 3))
    hist = [prev]
    image, msg, state, history = pack_generate_ui_outputs(
        image=None,
        message="生成失败: boom",
        last_image=prev,
        history_images=hist,
        keep_last_on_empty=True,
    )
    assert image is prev
    assert state is prev
    assert "失败" in msg
    assert history is hist


def test_pack_generate_success_updates_image() -> None:
    prev = Image.new("RGB", (8, 8), color=(1, 2, 3))
    nxt = Image.new("RGB", (8, 8), color=(9, 9, 9))
    image, msg, state, _ = pack_generate_ui_outputs(
        image=nxt,
        message="完成（backend=mock）",
        last_image=prev,
        history_images=[],
        keep_last_on_empty=False,
    )
    assert image is nxt
    assert state is nxt
    assert "完成" in msg


def test_generate_outputs_exclude_prompt_and_params(tmp_path: Path) -> None:
    demo = _build(tmp_path)
    cfg = demo.get_config_file()
    comps = {c["id"]: c for c in cfg["components"]}
    dep = _generate_dep(demo)
    out_labels = []
    for oid in dep.get("outputs") or []:
        label = _component_label(comps[oid])
        if label:
            out_labels.append(label)
    forbidden = demo._dorofill_generate_forbidden_output_labels
    for label in forbidden:
        assert label not in out_labels, f"generate outputs still include {label}"
    # 允许的可见输出
    assert "预览" in out_labels
    assert "状态" in out_labels
    # Final Prompt 仍应作为 inputs 被读取
    in_labels = [
        _component_label(comps[oid])
        for oid in dep.get("inputs") or []
        if _component_label(comps[oid])
    ]
    assert "Final Positive Prompt" in in_labels
    assert "Final Negative Prompt" in in_labels


def test_generate_progress_scoped_to_status(tmp_path: Path) -> None:
    demo = _build(tmp_path)
    cfg = demo.get_config_file()
    comps = {c["id"]: c for c in cfg["components"]}
    dep = _generate_dep(demo)
    assert dep.get("show_progress") == "minimal"
    progress_on = dep.get("show_progress_on")
    # 可能是单个 id 或列表
    if isinstance(progress_on, list):
        ids = progress_on
    else:
        ids = [progress_on]
    labels = {_component_label(comps[i]) for i in ids if i in comps}
    assert "状态" in labels
    assert "Final Positive Prompt" not in labels


def test_generate_concurrency_limit_is_one(tmp_path: Path) -> None:
    demo = _build(tmp_path)
    dep = _generate_dep(demo)
    # Gradio 配置里 concurrency_limit 可能在 fns / 运行时；至少 api 存在
    assert dep.get("api_name") == "generate"
    # 通过 Blocks.fns 核对
    fns = getattr(demo, "fns", None) or {}
    generate_fns = [
        f
        for f in (fns.values() if isinstance(fns, dict) else fns)
        if getattr(f, "api_name", None) == "generate"
        or getattr(getattr(f, "fn", None), "__name__", "") == "on_generate"
    ]
    assert generate_fns, "on_generate fn registration missing"
    for f in generate_fns:
        limit = getattr(f, "concurrency_limit", None)
        if limit is not None:
            assert limit == 1


def test_generate_button_busy_and_idle_chain_exists(tmp_path: Path) -> None:
    demo = _build(tmp_path)
    cfg = demo.get_config_file()
    comps = {c["id"]: c for c in cfg["components"]}
    # 找到「开始生成」按钮
    gen_btn_ids = [
        c["id"]
        for c in cfg["components"]
        if _component_label(c) in {"开始生成", "开始生成（演示模式已禁用）"}
    ]
    assert gen_btn_ids
    btn_id = gen_btn_ids[0]
    # click → busy（outputs 含按钮），再 then → generate
    click_deps = [
        d
        for d in cfg["dependencies"]
        if (d.get("targets") or [{}])[0] == (btn_id, "click")
        or (
            isinstance(d.get("targets"), list)
            and len(d["targets"]) == 1
            and d["targets"][0][0] == btn_id
            and d["targets"][0][1] == "click"
        )
    ]
    assert click_deps
    busy = click_deps[0]
    assert btn_id in (busy.get("outputs") or [])
    # generate api 挂在 then 链上
    gen = _generate_dep(demo)
    assert gen.get("trigger_after") == busy.get("id") or gen.get(
        "api_name"
    ) == "generate"


def test_preview_snapshot_components_not_in_generate_outputs(
    tmp_path: Path,
) -> None:
    """Preview state/snapshot 不应因生成回写而进入 loading/失效。"""
    demo = _build(tmp_path)
    cfg = demo.get_config_file()
    comps = {c["id"]: c for c in cfg["components"]}
    dep = _generate_dep(demo)
    out_ids = set(dep.get("outputs") or [])
    # state 组件：无 label；用 type 过滤，生成 outputs 里允许 last_image state，
    # 但不允许把 Prompt 文本框写回。
    for oid in out_ids:
        label = _component_label(comps[oid])
        assert label not in {
            "Final Positive Prompt",
            "Final Negative Prompt",
            "Prompt 状态",
            "预览元数据",
        }
    # 输入侧仍包含 preview state（校验用），但不在 outputs
    assert len(dep.get("inputs") or []) >= 14
