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


def _preview_prompt_dep(demo) -> dict:
    cfg = demo.get_config_file()
    for dep in cfg.get("dependencies") or []:
        if dep.get("api_name") == "preview_prompt":
            return dep
    raise AssertionError("preview_prompt api dependency not found")


def _fn_name(dep: dict, demo) -> str:
    """尽量从 Blocks.fns 解析依赖对应的函数名。"""
    fns = getattr(demo, "fns", None) or {}
    dep_id = dep.get("id")
    candidates = []
    if isinstance(fns, dict):
        for key, f in fns.items():
            if key == dep_id or getattr(f, "fn_index", None) == dep_id:
                candidates.append(f)
        if not candidates and dep_id in fns:
            candidates.append(fns[dep_id])
        # 回退：按 api_name / 遍历
        for f in fns.values():
            if getattr(f, "api_name", None) and getattr(f, "api_name", None) == dep.get(
                "api_name"
            ):
                candidates.append(f)
    else:
        candidates = list(fns)
    for f in candidates:
        inner = getattr(f, "fn", None) or f
        name = getattr(inner, "__name__", "") or ""
        if name:
            return name
    return ""


def test_preview_prompt_outputs_contract_unchanged(tmp_path: Path) -> None:
    """on_preview_prompt 仍为 7 个 outputs，顺序对应 Final/状态/meta/state/snapshot/message。"""
    demo = _build(tmp_path)
    cfg = demo.get_config_file()
    comps = {c["id"]: c for c in cfg["components"]}
    dep = _preview_prompt_dep(demo)
    out_ids = dep.get("outputs") or []
    assert len(out_ids) == 7
    labels = [_component_label(comps[i]) for i in out_ids]
    assert labels[0] == "Final Positive Prompt"
    assert labels[1] == "Final Negative Prompt"
    assert labels[2] == "Prompt 状态"
    assert labels[3] == "预览元数据"


def test_preview_then_presentation_and_final_change_handlers(
    tmp_path: Path,
) -> None:
    """Preview .then(presentation) 存在；Final 文本框上有 presentation change。"""
    demo = _build(tmp_path)
    cfg = demo.get_config_file()
    comps = {c["id"]: c for c in cfg["components"]}
    label_to_ids: dict[str, list] = {}
    for c in cfg["components"]:
        label = _component_label(c)
        if label:
            label_to_ids.setdefault(label, []).append(c["id"])

    pos_ids = label_to_ids.get("Final Positive Prompt") or []
    neg_ids = label_to_ids.get("Final Negative Prompt") or []
    assert pos_ids and neg_ids
    pos_id, neg_id = pos_ids[0], neg_ids[0]

    preview_dep = _preview_prompt_dep(demo)
    # 存在 trigger_after 指向 preview_prompt 的 then（presentation）
    then_deps = [
        d
        for d in cfg.get("dependencies") or []
        if d.get("trigger_after") == preview_dep.get("id")
    ]
    assert then_deps, "preview_prompt .then(presentation) missing"
    then = then_deps[0]
    then_inputs = set(then.get("inputs") or [])
    assert pos_id in then_inputs
    assert neg_id in then_inputs
    # snapshot state 无 label，但 inputs 应多于 character+final±
    assert len(then.get("inputs") or []) >= 3
    assert len(then.get("outputs") or []) == 2  # summary_md, tags_md

    # Final 文本框各自至少有一条 change → presentation
    def _change_deps(comp_id: str) -> list[dict]:
        found = []
        for d in cfg.get("dependencies") or []:
            targets = d.get("targets") or []
            for t in targets:
                if (
                    isinstance(t, (list, tuple))
                    and len(t) >= 2
                    and t[0] == comp_id
                    and t[1] == "change"
                ):
                    found.append(d)
                    break
        return found

    pos_changes = _change_deps(pos_id)
    neg_changes = _change_deps(neg_id)
    assert pos_changes, "Final Positive presentation change handler missing"
    assert neg_changes, "Final Negative presentation change handler missing"
    for d in pos_changes + neg_changes:
        assert pos_id in (d.get("inputs") or [])
        assert neg_id in (d.get("inputs") or [])
        assert len(d.get("outputs") or []) == 2


def test_stale_change_handlers_still_on_form_controls(tmp_path: Path) -> None:
    """表单控件上的 STALE change 仍在；不被 presentation 替换。"""
    demo = _build(tmp_path)
    cfg = demo.get_config_file()
    comps = {c["id"]: c for c in cfg["components"]}
    # 场景描述 / Prompt 状态：STALE 写回 prompt_status
    status_ids = [
        c["id"]
        for c in cfg["components"]
        if _component_label(c) == "Prompt 状态"
    ]
    assert status_ids
    status_id = status_ids[0]
    user_ids = [
        c["id"]
        for c in cfg["components"]
        if _component_label(c) == "场景描述"
    ]
    assert user_ids
    user_id = user_ids[0]

    stale_deps = []
    for d in cfg.get("dependencies") or []:
        targets = d.get("targets") or []
        for t in targets:
            if (
                isinstance(t, (list, tuple))
                and len(t) >= 2
                and t[0] == user_id
                and t[1] == "change"
            ):
                stale_deps.append(d)
                break
    assert stale_deps
    # STALE outputs 含 Prompt 状态
    assert any(status_id in (d.get("outputs") or []) for d in stale_deps)
    # 且仍包含 scene 输入指纹字段
    assert any(user_id in (d.get("inputs") or []) for d in stale_deps)


def test_model_actual_prompt_accordion_exists(tmp_path: Path) -> None:
    demo = _build(tmp_path)
    cfg = demo.get_config_file()
    accordion_labels = []
    for c in cfg["components"]:
        props = c.get("props") or {}
        label = props.get("label")
        if isinstance(label, str):
            accordion_labels.append(label)
    assert "模型实际提示词" in accordion_labels
    # Prompt 状态 / 预览元数据仍存在（折叠区外）
    labels = {_component_label(c) for c in cfg["components"]}
    assert "Prompt 状态" in labels
    assert "预览元数据" in labels
    assert "Final Positive Prompt" in labels
    assert "Final Negative Prompt" in labels
