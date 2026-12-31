# llama-studio
Llama Studio is a Web UI for managing llama-server and vLLM inference sessions.

It launches models onto llama-server (and vLLM) sessions across multiple GPUs and saves each model configuration as a portable, executable shell script.

![Llama Studio dashboard showing GPU status, model cards, and startup options](docs/images/Dashboard_Screenshot.png)

# Why this fork exists
llama-studio was originally created by [m94301](https://github.com/m94301), but the upstream project appears to be abandoned. There has been no activity since November 2026, and open pull requests, including [#3](https://github.com/m94301/llama-studio/pull/3), which added the multi-GPU tensor-split tooling described below, have not been reviewed or responded to.

Rather than lose a useful tool, it was forked and is now maintained at [jasonsford/llama-studio](https://github.com/jasonsford/llama-studio). The pending upstream PR work has been merged into this fork's `main`, the project is versioned and released independently starting with 0.5.0, and new features are actively being added. All credit for the original project belongs to its author. See [Provenance & License](#provenance--license) at the bottom of this page for more information.

# What's new in version 0.7.2
- **Dashboard color-scheme toggle.** The header now carries a scheme selector beside the Settings button, so the look of the dashboard can be changed without going into Settings. Three options: **Default** (the current scheme, unchanged), **Light**, and **Dark** (darker than Default).
  - The choice is stored per browser (localStorage) and applied before the first paint, so a reload never flashes the wrong scheme. Nothing is stored on the server and no restart is involved.
  - The scheme covers the whole dashboard: the model and GPU panels, every modal (config, GPU pickers, confirmations, file browser), the log viewers, and the content that refreshes live over the WebSocket.
  - The chat page carries its own copy of the selector in its header and follows the same schemes; its code blocks switch to a light syntax-highlighting theme in Light mode.
  - Action colors stay constant across schemes: green LOAD, red UNLOAD and CANCEL, blue primary buttons, amber and orange warnings, and the status badges. Only backgrounds, borders, text grays, and tinted alert surfaces change, so a running model still reads green at a glance.

![Color-scheme selector in the dashboard header](docs/images/Theme_Toggle_Screenshot.png)

# What's new in version 0.7.1
- **Exact context-window entry replaces the slider.** The llama.cpp config modal sized the context window with a slider that snapped to step multiples, which made it hard to enter an exact value. The row is now an editable box labeled **Context Window Size**: type the exact token count you want.
  - The box opens with the script's current `--ctx-size`, or 512 when the script sets none, and the hint beside it states the maximum size the model supports, taken from the GGUF metadata ("unknown" when the metadata does not say).
  - A value above the model's maximum, below 512, or not a whole number raises an orange warning under the box as you type, and again when the modal opens, so a saved config that is out of range is flagged immediately. The warning never blocks saving; the one refused case is an empty box, because an empty `--ctx-size` would be written as a bare flag and break the script.
  - The VRAM preview and the batch advisor update live as you type, so both estimates always match the value you will launch with.

# What's new in version 0.7.0
- **Ignore models that are never launched on their own.** A model download can carry weight files that exist only to be referenced by another script, or that you simply never launch. For example, Muse Glimmer 1.5 30B ships a separate Dflash quantization beside the main model. The scanner already skipped files named `mmproj*` or `mtp*`, but anything else got a model card, and deleting the generated script did not help because the next rescan regenerated it. Now every config modal has an **IGNORE** action next to DELETE:
  - The model name goes into `ignored_models` in `config/app.json`. The scanner skips ignored names when rendering the model list and when generating skeletons for discovered GGUFs and vLLM directories, so they stay gone across rescans and restarts.
  - Nothing is deleted: the launch script and the model files stay on disk untouched, and the **Manage** list above the model table un-ignores an entry at any time, restoring exactly what was there.
  - Ignoring is refused while the model is loaded, the same rule as deleting its script, and startup auto-load skips ignored names with a logged reason.

# What's new in version 0.6.0
- **`--override-tensor`-aware VRAM budgeting.** This feature was added to support Qwen4-35B-A3B's per-layer lookup tables: its `per_layer_token_embd` n-gram embedding data (10.7 GiB in the UD-IQ4_XS quantization) is lookup, not compute, and llama.cpp can keep it in system RAM through `-ot`/`--override-tensor` `CPU`/`SSD` buffers (plus `-otd` for draft models). That frees the VRAM for KV cache, longer contexts, or keeping active MoE experts on the GPU. The scanner now measures those offloaded tensors' exact GGUF sizes (type geometry verified byte-exact against real model shards) and subtracts them from the GPU-side weight need:
  - Fit checks (load gate, GPU pickers, save check) use GPU-side weights only. Qwen4-35B-A3B's 10.7 GiB `per_layer_token_embd` lookup table no longer blocks a load that would actually run.
  - The config modal shows an **"Off GPU"** figure with the active patterns, and warns about unmatched patterns, unreadable shards, or tensor types too new to size; unprovable tensors are conservatively never subtracted.
  - `/api/calculate-vram` takes `offloaded_gb`; the modal's VRAM preview reflects it.
- **Chat endpoint resolution fix.** The chat page's server resolver now prefers IPv4 when `localhost` resolves to both address families. Linux resolvers often return IPv6 (`::1`) first, and llama-server and vLLM bind IPv4 by default, so chat could fail with the proxy targeting an address nothing listens on. Literal-IP and IPv6-only endpoints are unaffected, and the previously failing `test_chat_proxy.py` case now passes: the full suite is green on Linux.

# What's new in version 0.5.0
This is the first release maintained by the fork. It is independently versioned and MIT-licensed (see [Provenance & License](#provenance--license)).

- **Dynamic multi-GPU tensor split generator.** The config modal can compute proportional `--tensor-split` weights automatically from live NVML-reported free (or total) VRAM across any user-selected combination of GPUs, with configurable memory headroom. Weights follow `CUDA_VISIBLE_DEVICES` order and update the live launch arguments. This feature also adds an endpoint: `POST /api/calculate-tensor-split` (`backend/tensor_allocator.py`).
- **Batch & context sizing advisor.** Real-time validation of `--batch-size` / `--ubatch-size` against the target context length (`-c`), warning about configurations that risk CUDA scratch-buffer OOM on large (≥64k) contexts and recommending sensible values (including `--flash-attn`). New endpoint: `POST /api/validate-batch-advisor`.
- **Multi-GPU Allocation & Batch Advisor panel** in the llama.cpp config modal: per-GPU checkboxes, one-click "Auto-Calculate Split", and an "Apply Recommended Parameters" action for the advisor.

# Getting Started
## 1. Clone the repository
```bash
git clone https://github.com/jasonsford/llama-studio.git
cd llama-studio
```

## 2. Create a Python virtual environment
```bash
python3 -m venv venv
source venv/bin/activate
```

## 3. Install dependencies
```bash
pip install -r requirements.txt
```

## 4. Run the app
```bash
./start.sh
```

## Screenshots

### Main dashboard

Multi-GPU monitoring with model cards, ports, and estimated VRAM needs.

![Llama Studio dashboard showing GPU status, model cards, and startup options](docs/images/Dashboard_Screenshot.png)

### Model configuration modal

Multi-GPU tensor-split allocation, batch advisor, exact context-window entry, off-GPU tensor budgeting, and live VRAM preview.

![Edit Model Configuration modal showing tensor-split GPU selection, context window entry, and VRAM preview](docs/images/Model_Config_Modal.png)

# Requirements
- fastapi==0.115.5
- uvicorn[standard]==0.30.6
- pydantic==2.10.4
- pynvml>=12.0.0
- httpx==0.28.1
- python-multipart==0.0.9
- jinja2>=3.1.0
- gguf_parser>=0.0.6

# Development
- **Tests:** `python -m pytest tests/` from the repository root.

# Provenance & License
llama-studio was created by [m94301](https://github.com/m94301). This repository is a community-maintained fork of it. All credit for the original design and implementation belongs to the original author.

The upstream repository does not currently include a license file, which leaves the default "all rights reserved" copyright terms in place. This fork, covering the maintainer's contributions and derivative work, is distributed under the [MIT License](LICENSE), until such time that the original author of the project can be contacted to adjust the license as appropriate.
