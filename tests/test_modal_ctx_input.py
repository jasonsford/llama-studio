"""Context Size in the llama.cpp config modal: exact numeric entry, not a slider.

The slider could only land on step multiples, which made it hard to dial in an
exact context window. The replacement box takes any integer and warns (orange)
when the typed value falls outside [512, the model's trained max]. These tests
pin the template structure the client-side check relies on: no slider, the
input carries the configured ctx (the backend falls back to 512 for scripts
without --ctx-size), the warning element and the bound are rendered, and an
unknown max_context disables the upper bound instead of guessing one.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from templates import jinja_env  # noqa: E402

BASE = dict(
    model_name="Test-Model",
    display_name="Test Model",
    port="9000",
    host="0.0.0.0",
    gpus={},
    llama_path="default",
    advanced_options={},
    option_schema={},
    llama_version="test",
    block_count=48,
    max_context=131072,
    kv_cache_multiplier=32,
    size_gb=10.0,
    offloaded_gb=0.0,
    offload_specs=[],
    offload_warnings=[],
    current_ctx="4096",
    current_ctk="f16",
    current_ctv="f16",
    health_timeout=None,
    default_health_timeout=120,
)


def _render(**overrides):
    return jinja_env.get_template("modals/config_modal_llama.html").render(
        **dict(BASE, **overrides)
    )


def test_slider_replaced_by_numeric_box():
    html = _render()
    assert "ctx-slider" not in html
    assert "ctx-display" not in html
    assert 'type="number"' in html
    assert 'id="ctx-input"' in html
    assert "Context Window Size" in html  # label wording (maintainer-specified)
    # The launch-args mirror row still carries the same value for serialization.
    assert 'id="table-ctx-size-value"' in html
    assert 'value="4096"' in html


def test_default_ctx_rendered_for_unconfigured_script():
    # main.py falls back to "512" when the script has no --ctx-size; whatever
    # the backend passes must reach both the box and the mirror row.
    html = _render(current_ctx="512")
    assert 'id="ctx-input"' in html
    assert html.count('value="512"') >= 2


def test_warning_element_bounds_and_wording_rendered():
    html = _render(max_context=262144)
    assert 'id="ctx-warning"' in html
    assert "text-orange-400" in html            # the warning color
    assert "262,144" in html                    # human-readable max in the hint
    assert "Maximum size supported by this model:" in html  # hint wording
    assert "const ctxMax = 262144;" in html     # bound embedded for JS validation
    assert "not supported by this model" in html  # user-facing warning wording


def test_unknown_max_context_disables_upper_bound():
    html = _render(max_context=None)
    assert "const ctxMax = 0;" in html  # 0 = unknown → JS skips the upper bound
    assert "unknown" in html            # hint does not invent a number