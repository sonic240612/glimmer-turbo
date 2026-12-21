# glimmer-turbo (Q4_US Tuned Fork)

A layered-patch fork of [NevermindNilas/glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo) adding **`Q4_US` (`GGML_TYPE_Q4_US`)** INT4 Tensor Core acceleration for standard/dynamic `Q4_K` quantizations (such as Unsloth `UD-Q4_K_XL` and `Q4_K_M` drafter/mmproj), plus Windows CUDA/MSVC build & launch scripts.

The upstream `Q4_U` fast path (133 B/block for Meta's official `INT4-Q4_K` GGUF) is preserved intact, while the layered `patches/q4-us.patch` extends the same INT4 Tensor Core kernels and speculative draft-tree optimizations to `UD-Q4_K_XL` / `Q4_K_M` models at **2.30x** stock `llama.cpp` decode speed with GPU vision (`mmproj-Q4_K_M`) and 320K context inside 24 GB VRAM.

## What's New in `patches/q4-us.patch`

Applied cleanly on top of upstream `patches/glimmer-turbo.patch` (pinned to [llama.cpp](https://github.com/ggml-org/llama.cpp) commit `e922afc`):

- **`GGML_TYPE_Q4_US` (134 B per 256 weights)**: Extends `Q4_U` (133 B/block, single fixed scale) with an extra 1-byte arbitrary 6-bit scale `s` alongside min `m`, enabling runtime repacking and `sm_86` INT4 Tensor Core execution (`has_s=true`) for `UD-Q4_K_XL` and `Q4_K_M` weights.
- **DFlash2 lattice & norm-fusion improvements**: Extends `dflash2_rest` for `Q4_US`, relaxes `smallops` norm fusion when `Q4_U`/`Q4_US` consumes activations directly, and expands device tree-mask ops up front in `llama-graph.cpp` to avoid splitting the first SWA/full attention fusion.
- **Windows native support**: Adds `install.ps1` and `run.bat` tested on Windows + CUDA 13.2 + MSVC alongside updated Linux `install.sh` / `run.sh`.

## Benchmarks (RTX 3090 · 245 W · 320K Context)

Measured on RTX 3090 (245 W power limit, Windows, CUDA 13.2) with 327,680-token `q8_0` KV cache (`-c 327680 -ctk q8_0 -ctv q8_0 -b 1024 -ub 256`), `SPEC_TREE_N=32`, `SPEC_TREE_GROW=0.01,0.25,0.5`, `GGML_CUDA_U4_PREFETCH=2048`. Raw JSON measurements and `summary.csv` are in `bench/results/q4us/`.

| Metric | Stock `llama.cpp` (`UD-Q4_K_XL`, CPU mmproj) | Upstream `glimmer-turbo` (`INT4`, `Q4_U`, GPU mmproj) | **Tuned `glimmer-turbo` (`UD-Q4_K_XL`, `Q4_US`, GPU mmproj)** | Tuned vs. Stock |
|---|---:|---:|---:|---:|
| Model load time | 10.26 s | 13.31 s | **13.22 s** | 1.29x |
| Peak VRAM | 20,572 MiB | 22,164 MiB | **22,421 MiB** (no spill) | +1,849 MiB |
| Avg / Peak power | 229.8 / 245.8 W | 240.6 / 246.9 W | **240.4 / 247.4 W** | +10.6 W |
| Peak temperature | 74 °C | 73 °C | **73 °C** | -1 °C |
| **Short-prompt avg decode (5 tasks)** | 77.9 t/s | 179.7 t/s | **179.5 t/s** | **2.30x** |
| └ Korean chat (`conv_ko`) | 40.2 t/s | 94.5 t/s | **94.5 t/s** | 2.35x |
| └ Python coding (`code_py`) | 94.3 t/s | 182.5 t/s | **182.2 t/s** | 1.93x |
| └ Structured JSON (`struct_json`) | 123.0 t/s | 289.6 t/s | **289.3 t/s** (3/3 pass) | 2.35x |
| └ English prose (`prose_en`) | 63.5 t/s | 157.7 t/s | **156.0 t/s** | 2.46x |
| └ Korean reasoning (`thinking_ko`) | 68.5 t/s | 174.1 t/s | **175.7 t/s** | 2.56x |
| **Vision OCR (4/4 pass)** | 88.55 s (CPU) | 2.64 s (GPU) | **2.58 s (GPU)** | **34.3x faster** |
| **Long-context avg prefill (16K–240K)** | 837.5 t/s | 1,189.1 t/s | **1,225.3 t/s** | **1.46x** |
| └ 16K / 32K / 64K prefill | 948.1 / 902.0 / 864.6 t/s | 1,413.0 / 1,352.4 / 1,238.8 t/s | **1,462.7 / 1,397.3 / 1,277.9 t/s** | 1.54x / 1.55x / 1.48x |
| └ 120K / 240K prefill | 808.2 / 664.4 t/s | 1,087.4 / 854.1 t/s | **1,116.6 / 871.8 t/s** | 1.38x / 1.31x |
| └ 240K TTFT (NIAH 5/5 pass) | 368.38 s | 281.87 s | **276.20 s** | **-92.18 s** |
| **Long-context avg decode (16K–240K)** | 129.4 t/s | 244.4 t/s | **217.2 t/s** | **1.68x** |
| └ 16K / 32K / 64K decode | 159.4 / 133.4 / 143.2 t/s | 303.8 / 262.3 / 278.7 t/s | **265.3 / 255.9 / 234.7 t/s** | 1.66x / 1.92x / 1.64x |
| └ 120K / 240K decode | 104.3 / 106.6 t/s | 246.7 / 130.5 t/s | **182.3 / 147.8 t/s** | 1.75x / 1.39x |

![Q4_US Architecture and Speed Comparison](bench/reports/q4us_arch_and_speed_kr.png)

![Q4_US vs INT4 Context Scaling and VRAM](bench/reports/q4us_vs_int4_context_scaling_kr.png)

## Setup

### Requirements

- NVIDIA GPU with 24 GB VRAM and compute capability `>= 8.0` (tuned and tested on RTX 3090 / `sm_86`).
- Recent NVIDIA driver + [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) (tested on Windows with CUDA 13.2 + Visual Studio 2022 MSVC, and Linux with CUDA 13.5 + GCC).
- `git`, `cmake`, and `huggingface_hub` (`hf` / `huggingface-cli`) if auto-downloading the `ud` preset.

### Windows (PowerShell)

```powershell
git clone https://github.com/sonic240612/glimmer-turbo.git
cd glimmer-turbo

# Build llama-server with layered patches (glimmer-turbo.patch + q4-us.patch)
# and download UD-Q4_K_XL + dflash-Q4_K_M + mmproj-Q4_K_M:
.\install.ps1 -Preset ud

# Or build only if you already have the GGUF files:
.\install.ps1 -BuildOnly

# Run with tuned defaults (Q4_US + GPU mmproj + 320K context):
.\run.bat
```

To point `run.bat` at existing model directories or an optional LoRA adapter:

```cmd
set MODELS=C:\path\to\models
set MMPROJ_DIR=C:\path\to\mmproj
set LORA=C:\path\to\adapter.gguf
run.bat
```

### Linux

```bash
git clone https://github.com/sonic240612/glimmer-turbo.git
cd glimmer-turbo

# Default preset is 'ud' (UD-Q4_K_XL + Q4_K_M). Use PRESET=int4 for Meta's official INT4 GGUF.
./install.sh
./run.sh
```

Open `http://127.0.0.1:8080` for the web UI, or use `http://127.0.0.1:8080/v1` as an OpenAI-compatible API endpoint. Add `--api-key <secret>` before exposing `--host 0.0.0.0` on a network.

## Options & Tuning Defaults

| Environment variable | Default | Description |
|---|---|---|
| `MODEL` (`run.bat`) / `PRESET` (`run.sh`) | `ud` | `ud` (`UD-Q4_K_XL` + `Q4_K_M` via `Q4_US`) or `int4` (Meta `INT4-Q4_K` via `Q4_U`) |
| `CTX` | `327680` | Context size (`q8_0` KV cache). Lower if VRAM is shared with other apps |
| `SPEC_TREE_N` | `32` | Maximum adaptive draft tree nodes |
| `SPEC_TREE_GROW` | `0.01,0.25,0.5` | Draft tree growth thresholds |
| `GGML_CUDA_U4_PREFETCH` | `2048` | Weight prefetch tuning for `Q4_U` / `Q4_US` kernels |
| `LLAMA_ARG_BATCH` / `LLAMA_ARG_UBATCH` | `1024` / `256` | Prompt batch / micro-batch sizes |
| `MODELS` / `MMPROJ_DIR` | `./models` / `./mmproj` | Model and multimodal projector directories |
| `LORA` | *(unset)* | Optional path to a LoRA `.gguf` adapter |
| `PORT` / `HOST` | `8080` / `127.0.0.1` | Server bind address |

## Repository Layout

- `patches/glimmer-turbo.patch` — Upstream patch from `NevermindNilas/glimmer-turbo`
- `patches/glimmer-w8-attn.patch` — Upstream optional W=8 long-context attention patch (`GLIMMER_ATTN_W8=1`)
- `patches/q4-us.patch` — Layered `Q4_US` (`GGML_TYPE_Q4_US`) kernel, loader, DFlash2, and graph-fusion patch
- `versions.env` — Pinned `llama.cpp` commit and model preset definitions (`int4` and `ud`)
- `install.ps1` / `run.bat` — Windows build and launch scripts
- `install.sh` / `run.sh` — Linux build and launch scripts
- `bench/` — Upstream `bench.py` plus `bench/results/q4us/` JSONs, `summary.csv`, and `bench/reports/` charts

## Credits & License

- Built on [NevermindNilas/glimmer-turbo](https://github.com/NevermindNilas/glimmer-turbo) and [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp).
- Code and patches are MIT licensed (`LICENSE`, `LICENSE.llama.cpp`).
- Model weights are not included: Meta's official INT4 GGUF is on [Meta's Hugging Face page](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) (Apache 2.0 with Meta's usage policy), and `UD-Q4_K_XL` / `Q4_K_M` files are hosted at `unsloth/Muse-Glimmer-1.5-30B-GGUF`.
