"""tensor_budget: GGUF type geometry, --override-tensor parsing and budgeting."""

import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

import tensor_budget
from tensor_budget import (
    GIB,
    offload_budget,
    parse_override_specs,
    shard_paths,
    tensor_bytes,
    tensor_sizes,
)


# ---------- synthetic GGUF fixture ----------

def _write_gguf(path: Path, tensors) -> Path:
    """Minimal valid GGUF v3 file: header + tensor infos, no KV pairs.

    tensors: [(name, dims tuple, ggml type id)]. The parser reads the info
    section only; tensor data bytes are placeholders.
    """
    def s(b: str) -> bytes:
        e = b.encode()
        return struct.pack("<Q", len(e)) + e

    def tinfo(name, dims, typ, off):
        r = s(name) + struct.pack("<I", len(dims))
        r += b"".join(struct.pack("<Q", d) for d in dims)
        return r + struct.pack("<I", typ) + struct.pack("<Q", off)

    head = b"GGUF" + struct.pack("<I", 3) + struct.pack("<Q", len(tensors)) + struct.pack("<Q", 0)
    info_size = sum(len(tinfo(n, d, t, 0)) for n, d, t in tensors)
    data_start = (len(head) + info_size + 31) // 32 * 32
    off = data_start
    info = b""
    for name, dims, typ in tensors:
        info += tinfo(name, dims, typ, off)
        off += 512
    blob = head + info
    blob += b"\0" * (data_start - len(blob)) + b"\0" * 512 * len(tensors)
    path.write_bytes(blob)
    return path


# ---------- type sizes ----------

def test_iq4_nl_matches_real_qwen4_shard():
    # Qwen4-35B-A3B UD-IQ4_XS shard 2 is one per_layer_token_embd.weight
    # (128, 160003584) of type IQ4_NL; the shard file is 11,520,258,240 B
    # and the tensor accounts for all but the header.
    assert tensor_bytes((128, 160003584), 20) == 11_520_258_048


def test_common_type_sizes():
    assert tensor_bytes((4, 4), 0) == 64                    # F32
    assert tensor_bytes((2048, 248320), 13) == 349_634_560  # Q5_K, 5.5 bpw
    assert tensor_bytes((33,), 2) == 36                     # Q4_0 rounds to 2 blocks
    assert tensor_bytes((8,), 30) == 16                     # BF16
    assert tensor_bytes((), 1) == 2                         # scalar F16 = one block


def test_corrected_sizes_match_real_tensors():
    # Anchors from offset-diffs of real shards (Qwen4 UD-IQ4_XS, Qwen3.8
    # UD-Q4_K_S): the first table draft had Q6_K=216, IQ4_XS=144 and
    # IQ3_XXS=96 — all wrong; these are the values the files prove.
    assert tensor_bytes((2048, 248320), 14) == 417_177_600   # Q6_K 210 B/block
    assert tensor_bytes((2048, 512, 256), 23) == 142_606_336  # IQ4_XS 136 B/block
    assert tensor_bytes((5120, 17408), 18) == 34_119_680      # IQ3_XXS 98 B/block
    assert tensor_bytes((5120, 17408), 22) == 28_549_120      # IQ2_S 82 B/block


def test_unknown_type_is_none():
    assert tensor_bytes((4, 4), 39) is None   # MXFP4: not in the table
    assert tensor_bytes((4, 4), 34) is None   # TQ1_0: unverified, excluded
    assert tensor_bytes((4, 4), 99) is None


# ---------- override-tensor spec parsing ----------

def test_parse_specs_comma_list():
    specs, warns = parse_override_specs("per_layer_token_embd=CPU, blk.5.ffn_down_exps = SSD ")
    assert specs == [("per_layer_token_embd", "CPU"), ("blk.5.ffn_down_exps", "SSD")]
    assert warns == []


def test_parse_specs_malformed_entries_warn():
    specs, warns = parse_override_specs("noequals, =CPU, pat=")
    assert specs == []
    assert len(warns) == 3


def test_parse_specs_empty_and_none():
    assert parse_override_specs(None) == ([], [])
    assert parse_override_specs("") == ([], [])


# ---------- shard resolution ----------

def test_shard_paths_single_and_split(tmp_path):
    single = tmp_path / "m.gguf"
    assert shard_paths(single) == [single]
    split = tmp_path / "M-00002-of-00003.gguf"
    assert [p.name for p in shard_paths(split)] == [
        "M-00001-of-00003.gguf", "M-00002-of-00003.gguf", "M-00003-of-00003.gguf",
    ]


# ---------- tensor_sizes ----------

def test_tensor_sizes_synthetic_gguf(tmp_path):
    f = _write_gguf(tmp_path / "tiny.gguf", [
        ("a.weight", (4, 4), 0),        # F32 -> 64 B
        ("big.weight", (128, 32), 20),  # IQ4_NL -> 4096/32 blocks * 18 = 2304 B
        ("new.weight", (4, 4), 39),     # MXFP4 -> unknown
    ])
    sizes = dict(tensor_sizes(f))
    assert sizes["a.weight"] == 64
    assert sizes["big.weight"] == 2304
    assert sizes["new.weight"] is None


def test_tensor_sizes_missing_and_corrupt(tmp_path):
    assert tensor_sizes(tmp_path / "nope.gguf") == []
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(b"not a gguf at all")
    assert tensor_sizes(bad) is None


# ---------- offload_budget ----------

def _stub(monkeypatch, by_name):
    """Replace tensor_sizes with a name-keyed fake (None = parse failure)."""
    def fake(path):
        return by_name.get(Path(path).name, [])
    monkeypatch.setattr(tensor_budget, "tensor_sizes", fake)


def test_budget_sums_matches(monkeypatch):
    _stub(monkeypatch, {"m.gguf": [
        ("per_layer_token_embd.weight", 10 * GIB),
        ("blk.0.ffn_down_exps.weight", 2 * GIB),
        ("token_embd.weight", 1 * GIB),
    ]})
    budget = offload_budget([Path("m.gguf")], [], [("per_layer_token_embd", "CPU")], [])
    assert budget.offloaded_gb == 10.0
    assert budget.matched_bytes == 10 * GIB
    assert budget.warnings == []
    assert budget.applied_specs == [("per_layer_token_embd", "CPU")]


def test_budget_ssd_counts(monkeypatch):
    _stub(monkeypatch, {"m.gguf": [("embd.weight", 3 * GIB)]})
    budget = offload_budget([Path("m.gguf")], [], [("embd", "SSD")], [])
    assert budget.offloaded_gb == 3.0


def test_budget_non_offload_buffer_ignored(monkeypatch):
    _stub(monkeypatch, {"m.gguf": [("embd.weight", 3 * GIB)]})
    budget = offload_budget([Path("m.gguf")], [], [("embd", "GPU")], [])
    assert budget.offloaded_gb == 0.0
    assert budget.warnings == []   # not an error: the buffer just isn't an offload


def test_budget_unmatched_pattern_warns(monkeypatch):
    _stub(monkeypatch, {"m.gguf": [("token_embd.weight", 1 * GIB)]})
    budget = offload_budget([Path("m.gguf")], [], [("per_layer_token_embd", "CPU")], [])
    assert budget.offloaded_gb == 0.0
    assert any("matched no tensors" in w and "per_layer_token_embd" in w for w in budget.warnings)


def test_budget_draft_scoping(monkeypatch):
    # -ot applies to main+mmproj, -otd to the draft model only.
    _stub(monkeypatch, {
        "main.gguf": [("per_layer_token_embd.weight", 5 * GIB), ("blk.0.w", 1 * GIB)],
        "draft.gguf": [("per_layer_token_embd.weight", 7 * GIB)],
    })
    budget = offload_budget(
        [Path("main.gguf")], [Path("draft.gguf")],
        [("per_layer_token_embd", "CPU")], [("per_layer", "CPU")],
    )
    assert budget.offloaded_gb == 12.0   # 5 from main + 7 from draft


def test_budget_main_spec_does_not_touch_draft(monkeypatch):
    _stub(monkeypatch, {"draft.gguf": [("embd.weight", 7 * GIB)]})
    budget = offload_budget([], [Path("draft.gguf")], [("embd", "CPU")], [])
    assert budget.offloaded_gb == 0.0


def test_budget_unknown_type_not_subtracted(monkeypatch):
    _stub(monkeypatch, {"m.gguf": [("weird.weight", None)]})
    budget = offload_budget([Path("m.gguf")], [], [("weird", "CPU")], [])
    assert budget.offloaded_gb == 0.0
    assert any("newer than this build" in w for w in budget.warnings)


def test_budget_invalid_regex_warns_and_others_continue(monkeypatch):
    _stub(monkeypatch, {"m.gguf": [("embd.weight", 2 * GIB)]})
    budget = offload_budget(
        [Path("m.gguf")], [], [("[unclosed", "CPU"), ("embd", "CPU")], [],
    )
    assert budget.offloaded_gb == 2.0
    assert any("not a valid regex" in w for w in budget.warnings)


def test_budget_expands_split_shards(monkeypatch):
    _stub(monkeypatch, {
        "M-00001-of-00002.gguf": [("blk.0.w", 4 * GIB)],
        "M-00002-of-00002.gguf": [("per_layer_token_embd.weight", 10 * GIB)],
    })
    budget = offload_budget(
        [Path("M-00001-of-00002.gguf")], [], [("per_layer_token_embd", "CPU")], [],
    )
    assert budget.offloaded_gb == 10.0


def test_budget_unreadable_shard_warns(monkeypatch):
    _stub(monkeypatch, {"m.gguf": None})
    budget = offload_budget([Path("m.gguf")], [], [("embd", "CPU")], [])
    assert budget.offloaded_gb == 0.0
    assert any("could not read tensor sizes" in w for w in budget.warnings)


# ---------- scan integration: -ot shapes the VRAM budget ----------

import asyncio  # noqa: E402
import json  # noqa: E402

from config_manager import ConfigManager  # noqa: E402
from launch_script import META_BEGIN, META_END  # noqa: E402

# A Qwen4-35B-A3B-like layout: one giant IQ4_NL per-layer embedding table
# (the real shard-2 tensor, 11,520,258,048 B) plus a normal F32 embedding.
QWEN4_LIKE = [
    ("per_layer_token_embd.weight", (128, 160003584), 20),
    ("token_embd.weight", (2048, 248320), 0),
]


def _script(model: Path, extra: str = "") -> str:
    return (
        "#!/usr/bin/env bash\n"
        f"{META_BEGIN}\n"
        "# display_name: Qwen4 Test\n"
        "# engine: llamacpp\n"
        f"{META_END}\n"
        "LLAMA_BIN=/opt/llama/bin/llama-server\n"
        "export CUDA_VISIBLE_DEVICES=0,1\n"
        "\n"
        'exec "$LLAMA_BIN" \\\n'
        f"  -m {model} \\\n"
        "  --host 0.0.0.0 \\\n"
        "  --port 8135 \\\n"
        "  --ctx-size 4096 \\\n"
        f"  -ngl 999{extra}\n"
    )


def _scan(tmp_path, extra: str, tensors=QWEN4_LIKE):
    weights = tmp_path / "weights"
    weights.mkdir()
    model = _write_gguf(weights / "qwen4.gguf", tensors)
    (tmp_path / "config" / "models").mkdir(parents=True)
    (tmp_path / "config" / "app.json").write_text(json.dumps({
        "models_directory": str(weights),
        "llama_server_binary": "/opt/llama/bin/llama-server",
    }))
    script = tmp_path / "config" / "models" / "qwen4.sh"
    script.write_text(_script(model, extra))
    cm = ConfigManager(tmp_path / "config" / "app.json", project_root=tmp_path)
    asyncio.run(cm.load_app_config())
    asyncio.run(cm.load_all_models())
    return cm.get_model_config("qwen4")


@pytest.mark.parametrize("flag", [
    "-ot per_layer_token_embd=CPU",
    "--override-tensor per_layer_token_embd=CPU",
    '--override-tensor "per_layer_token_embd=CPU"',
])
def test_scan_subtracts_offloaded_tensor(tmp_path, flag):
    mc = _scan(tmp_path, " \\\n  " + flag)
    assert mc.offloaded_gb == pytest.approx(10.73, abs=0.005)
    assert mc.offload_specs == [("per_layer_token_embd", "CPU")]
    assert mc.offload_warnings == []
    # The synthetic file itself is tiny; the GPU-side weight need clamps at 0
    # and the total need follows it.
    assert mc.gpu_weight_gb == 0.0
    assert mc.total_need_gb == 0.0


def test_scan_without_ot_is_unchanged(tmp_path):
    mc = _scan(tmp_path, "")
    assert mc.offloaded_gb == 0.0
    assert mc.offload_specs == []
    assert mc.offload_warnings == []
    assert mc.gpu_weight_gb == (mc.size_gb or 0.0)


def test_scan_unmatched_pattern_warns(tmp_path):
    mc = _scan(tmp_path, " \\\n  -ot nonexistent_thing=CPU")
    assert mc.offloaded_gb == 0.0
    assert any("matched no tensors" in w for w in mc.offload_warnings)


def test_scan_bad_regex_warns_and_continues(tmp_path):
    mc = _scan(tmp_path, " \\\n  -ot \"[unclosed=CPU,per_layer_token_embd=CPU\"")
    # malformed entries are reported, the valid half still budgets
    assert mc.offloaded_gb == pytest.approx(10.73, abs=0.005)
    assert any("not a valid regex" in w or "no '=BUFFER'" in w for w in mc.offload_warnings)
