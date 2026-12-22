# llama-studio
Web UI for managing llama-server and vLLM inference sessions

Llama Studio launches models onto `llama-server` (and vLLM) sessions across multiple GPUs,
right up to the VRAM limit, and saves every configuration as a portable, executable shell
script. It is built for the case where you want fixed models on fixed ports that other
toolsets can talk to — but it works just as well as a playground.

Tested on NVIDIA GPUs only; consider it an MVP (Minimum Viable Product).

# Why this fork exists
llama-studio was originally created by [m94301](https://github.com/m94301/llama-studio), but the
upstream project appears to be abandoned: there has been no activity since November 2026, and open
pull requests — including [#3](https://github.com/m94301/llama-studio/pull/3), which added the
multi-GPU tensor-split tooling described below — are no longer being reviewed.

Rather than lose a useful tool, it was forked and is now maintained at
[jasonsford/llama-studio](https://github.com/jasonsford/llama-studio). The pending upstream PR
work has been merged into this fork's `main`, the project is versioned and released
independently starting with 0.5.0, and new features are actively being added. All credit for the
original project belongs to its author — see [Provenance & License](#provenance--license) at the
bottom of this page.

# What's new in version 0.5.0
- **Fork release.** First release maintained by the fork: independently versioned and MIT-licensed (see [Provenance & License](#provenance--license)).
- **Dynamic multi-GPU tensor split generator.** The config modal can compute proportional `--tensor-split` weights automatically from live NVML-reported free (or total) VRAM across any user-selected combination of GPUs, with configurable memory headroom (default 768 MB). Weights follow `CUDA_VISIBLE_DEVICES` order and update the launch args live. New endpoint: `POST /api/calculate-tensor-split` (`backend/tensor_allocator.py`).
- **Batch & context sizing advisor.** Real-time validation of `--batch-size` / `--ubatch-size` against the target context length (`-c`), warning about configurations that risk CUDA scratch-buffer OOM on large (≥64k) contexts and recommending sensible values (including `--flash-attn`). New endpoint: `POST /api/validate-batch-advisor`.
- **Multi-GPU Allocation & Batch Advisor panel** in the llama.cpp config modal: per-GPU checkboxes, one-click "Auto-Calculate Split", and an "Apply Recommended Parameters" action for the advisor.

# Gallery
## Main Page
- **GPU Panel:** the status of every GPU — power, temperature, VRAM usage — plus the sessions running on it, each linked to llama-server's own web UI for quick testing.
- **Model Table:** every scanned model with its status. Click a model to load it, unload it, view its console log, or edit its configuration and launch args.
<p align="left">
<img width="512" alt="1_llama_server_main" src="https://github.com/user-attachments/assets/e9b666c9-6c32-4829-8777-2dd2a731562e" />
</p>

## Simple Setup
Point Llama Studio at your llama-server binary and a model directory. The binary is tested
with `-version` and `--help`, and every command-line argument it reports is stored for easy
configuration later. The model directory is scanned for GGUF files and added to the model
table, ready to configure and launch.
<p align="left">
<img width="512"  alt="1a_initial_setup" src="https://github.com/user-attachments/assets/bc59114c-f251-49ff-801d-12568205b48a" />

</p>

## GPU Selection
Clicking **Load** on a model lets you choose its GPUs — as many sessions as your hardware
will hold. In the example below, Qwen 3.6 is too large for GPU 0 & 1 alone but fits across
GPUs 2 & 3. Adjust KV quantization and context to pack more models onto each GPU, or
dedicate a whole GPU to maximize context.
<p align="left">
  <img width="512" alt="2_llama_server_gpu_selection" src="https://github.com/user-attachments/assets/c57a8a69-e7ee-4217-9487-e3808a88b554" />
</p> 

## Model Configuration
Configs are built around launch args, with a VRAM calculator to tune context and KV
quantization so you pack as much as possible into your GPUs — without endless failed loads.
<p align="left">
<img width="512" alt="3_model_config" src="https://github.com/user-attachments/assets/9c19e4dd-07c4-4a8d-b1ad-7a2a7652890d" />
</p>

## Option Browser
Generated from the real `llama-server --help` output: a clickable, searchable table of every
launch option. No need to memorize CLI flags.
<p align="left">
<img width="512" alt="4_option_browser" src="https://github.com/user-attachments/assets/33c6ee23-7471-41b9-b542-f58ae2a0b0d0" />
</p>


# Quickstart
## 1. Clone the repository
```bash
git clone https://github.com/jasonsford/llama-studio.git
cd llama-studio
```

## 2. Create a Python virtual environment
Keeps the app's dependencies out of your system Python.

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
The first run opens a setup guide that walks you through the Simple Setup above.

# Requirements
Deliberately light — pinned in `requirements.txt`:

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
- **Model scripts:** configurations are executable scripts in `config/models/*.sh`. The format
  rules (meta fence, single `exec` launch line, per-engine flag validation) are documented in
  `CLAUDE.md`; validate one script with
  `venv/bin/python backend/check_script.py config/models/NAME.sh`.
- **Refactor safety net:** after changing backend parsing or save logic, run
  `venv/bin/python tests/snapshot_real_scripts.py check` to confirm real model scripts still
  load and save identically (baseline workflow in `CLAUDE.md`).

# Provenance & License
llama-studio was created by [m94301](https://github.com/m94301/llama-studio); this repository is a
community-maintained fork of it. All credit for the original design and implementation belongs to
the original author.

The upstream repository does not currently include a license file, which leaves the default
"all rights reserved" copyright terms in place. The fork's maintainer has reached out to the
original author about adding an open-source license upstream. Until then, this fork — covering the
maintainer's contributions and derivative work — is distributed under the
[MIT License](LICENSE).
