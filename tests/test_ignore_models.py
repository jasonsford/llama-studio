"""Ignoring a discovered model: hidden from the table, never re-discovered, reversible.

A model family can ship weight files that are never launched on their own (a
drafter GGUF beside its target — Muse Glimmer 1.5 30B's Dflash file, for one).
The scanner would otherwise keep offering them as model cards. The ignore list
(app.json: ignored_models) makes the scan skip such names — no card, no
skeleton — while scripts and weights on disk stay untouched, so un-ignoring
restores whatever was there.
"""

import asyncio
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

import engine_flags  # noqa: E402
from config_manager import AppConfig, ConfigManager  # noqa: E402
from launch_script import render_skeleton_script  # noqa: E402


def _app_json(tmp_path, *, models_dir, ignored=None, vllm_binary=None) -> Path:
    data = {
        "models_directory": str(models_dir),
        "logs_directory": str(tmp_path / "logs"),
        "llama_server_binary": "/nonexistent/llama-server",
    }
    if vllm_binary:
        data["vllm_binary"] = vllm_binary
    if ignored is not None:
        data["ignored_models"] = ignored
    path = tmp_path / "config" / "app.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))
    return path


def _manager(tmp_path, *, models_dir, ignored=None, vllm_binary=None) -> ConfigManager:
    app_path = _app_json(tmp_path, models_dir=models_dir, ignored=ignored, vllm_binary=vllm_binary)
    return ConfigManager(app_path, project_root=tmp_path)


def _llama_script(dest: Path, name: str, model_path: Path) -> None:
    """A parseable llama.cpp skeleton; the metadata is baked in so loading the
    script never needs to re-parse the (fake) GGUF."""
    dest.write_text(render_skeleton_script(
        display_name=name,
        model_path=str(model_path),
        llama_bin="/usr/bin/llama-server",
        block_count=32,
        max_context=4096,
        kv_cache_multiplier=1,
    ))
    dest.chmod(0o755)


def _scan(cm: ConfigManager) -> ConfigManager:
    asyncio.run(cm.load_app_config())
    asyncio.run(cm.load_all_models())
    return cm


# --- app.json validation ------------------------------------------------------


def test_ignored_models_validator_trims_and_dedupes():
    cfg = AppConfig(ignored_models=[" Flash-Draft ", "Flash-Draft", "Other"])
    assert cfg.ignored_models == ["Flash-Draft", "Other"]


def test_ignored_models_validator_rejects_bad_entries():
    with pytest.raises(ValueError):
        AppConfig(ignored_models=["ok", "   "])
    with pytest.raises(ValueError):
        AppConfig(ignored_models="not-a-list")


def test_startup_models_still_cleaned_by_shared_validator():
    cfg = AppConfig(startup_models=[" a ", "a", "b"])
    assert cfg.startup_models == ["a", "b"]


# --- persistence ---------------------------------------------------------------


def test_set_ignored_persists_and_removes(tmp_path):
    models_dir = tmp_path / "weights"
    models_dir.mkdir()
    app_path = _app_json(tmp_path, models_dir=models_dir, ignored=[])
    cm = ConfigManager(app_path, project_root=tmp_path)
    asyncio.run(cm.load_app_config())

    asyncio.run(cm.set_ignored("Flash-Draft", True))
    asyncio.run(cm.set_ignored("Other", True))
    asyncio.run(cm.set_ignored("Flash-Draft", True))  # idempotent

    # A fresh manager reads the list back from disk.
    cm2 = ConfigManager(app_path, project_root=tmp_path)
    asyncio.run(cm2.load_app_config())
    assert cm2.ignored_models == ["Flash-Draft", "Other"]
    assert cm2.is_ignored("Flash-Draft")
    assert not cm2.is_ignored("Nope")

    asyncio.run(cm2.set_ignored("Flash-Draft", False))
    cm3 = ConfigManager(app_path, project_root=tmp_path)
    asyncio.run(cm3.load_app_config())
    assert cm3.ignored_models == ["Other"]


# --- scan behaviour -------------------------------------------------------------


def test_scan_skips_ignored_scripts_but_keeps_them_on_disk(tmp_path):
    models_dir = tmp_path / "weights"
    models_dir.mkdir()
    gguf = models_dir / "fake.gguf"
    gguf.write_bytes(b"\0" * 16)
    scripts_dir = tmp_path / "config" / "models"
    scripts_dir.mkdir(parents=True)
    _llama_script(scripts_dir / "Visible.sh", "Visible", gguf)
    _llama_script(scripts_dir / "Hidden.sh", "Hidden", gguf)

    _scan(_manager(tmp_path, models_dir=models_dir, ignored=["Hidden"]))
    cm = _scan(_manager(tmp_path, models_dir=models_dir, ignored=[]))
    # Control: without the ignore entry both scripts load.
    assert set(cm.models) == {"Visible", "Hidden"}

    cm = _scan(_manager(tmp_path, models_dir=models_dir, ignored=["Hidden"]))
    assert set(cm.models) == {"Visible"}
    # Ignoring never touches the script itself.
    assert (scripts_dir / "Hidden.sh").exists()


def test_ignored_gguf_gets_no_skeleton(tmp_path, monkeypatch):
    models_dir = tmp_path / "weights"
    models_dir.mkdir()
    (models_dir / "Muse-Glimmer-30B-Dflash.gguf").write_bytes(b"\0" * 16)
    scripts_dir = tmp_path / "config" / "models"
    scripts_dir.mkdir(parents=True)

    # Record skeleton attempts instead of writing (the fake GGUF is unparseable).
    calls = []
    cm = _manager(tmp_path, models_dir=models_dir, ignored=["Muse-Glimmer-30B-Dflash"])
    monkeypatch.setattr(cm, "_generate_skeleton", lambda *a, **k: calls.append(a))
    _scan(cm)
    assert calls == []
    assert list(scripts_dir.glob("*.sh")) == []

    # Control: the same GGUF without the ignore entry does get a skeleton.
    cm2 = _manager(tmp_path, models_dir=models_dir, ignored=[])
    monkeypatch.setattr(cm2, "_generate_skeleton", lambda *a, **k: calls.append(a))
    _scan(cm2)
    assert len(calls) == 1


def test_ignored_vllm_dir_gets_no_skeleton(tmp_path, monkeypatch):
    monkeypatch.setattr(engine_flags, "get_vllm_serve_flags", lambda *a, **k: set())
    models_dir = tmp_path / "weights"
    drafter = models_dir / "org" / "Muse-Glimmer-Dflash"
    drafter.mkdir(parents=True)
    (drafter / "config.json").write_text(json.dumps({"architectures": ["Qwen3ForCausalLM"]}))
    (drafter / "model.safetensors").write_bytes(b"\0" * 16)
    scripts_dir = tmp_path / "config" / "models"
    scripts_dir.mkdir(parents=True)

    _scan(_manager(tmp_path, models_dir=models_dir,
                   ignored=["Muse-Glimmer-Dflash"], vllm_binary="/venv/bin/vllm"))
    assert list(scripts_dir.glob("*.sh")) == []

    cm = _scan(_manager(tmp_path, models_dir=models_dir,
                        ignored=[], vllm_binary="/venv/bin/vllm"))
    assert [p.name for p in scripts_dir.glob("*.sh")] == ["Muse-Glimmer-Dflash.sh"]
    assert "Muse-Glimmer-Dflash" in cm.models


def test_rescan_refuses_ignored_models(tmp_path):
    models_dir = tmp_path / "weights"
    models_dir.mkdir()
    gguf = models_dir / "fake.gguf"
    gguf.write_bytes(b"\0" * 16)
    scripts_dir = tmp_path / "config" / "models"
    scripts_dir.mkdir(parents=True)
    _llama_script(scripts_dir / "Hidden.sh", "Hidden", gguf)

    cm = _scan(_manager(tmp_path, models_dir=models_dir, ignored=["Hidden"]))
    assert "Hidden" not in cm.models
    # A rescan by name must not resurrect it.
    assert cm.rescan_model("Hidden") is None
    assert "Hidden" not in cm.models

    # Un-ignoring + rescan brings it back.
    asyncio.run(cm.set_ignored("Hidden", False))
    assert cm.rescan_model("Hidden") is not None
    assert "Hidden" in cm.models


# --- templates -------------------------------------------------------------------


def test_ignore_templates_render():
    from templates import jinja_env

    html = jinja_env.get_template("modals/ignore_confirm.html").render(
        model_name="Muse-Glimmer-30B-Dflash",
        display_name="Muse Glimmer Dflash",
        running=False,
    )
    assert "/api/ignore-model" in html
    assert "Muse Glimmer Dflash" in html

    # A loaded model gets the refusal variant, with no ignore button.
    html_running = jinja_env.get_template("modals/ignore_confirm.html").render(
        model_name="m", display_name="M", running=True,
    )
    assert "currently loaded" in html_running
    assert "/api/ignore-model" not in html_running

    html_manage = jinja_env.get_template("modals/ignored_models_modal.html").render(
        ignored_names=["A", "B-C"],
    )
    assert "A" in html_manage and "B-C" in html_manage
    assert html_manage.count("/api/unignore-model") == 2

    html_empty = jinja_env.get_template("modals/ignored_models_modal.html").render(
        ignored_names=[],
    )
    assert "No ignored models" in html_empty

    html_list = jinja_env.get_template("snippets/model_list.html").render(
        rows=[], ignored_names=["A"],
    )
    assert "Manage" in html_list
    assert "1 ignored model" in html_list  # singular

    html_list0 = jinja_env.get_template("snippets/model_list.html").render(
        rows=[], ignored_names=[],
    )
    assert "Manage" not in html_list0