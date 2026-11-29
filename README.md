# Relaxed Recursive Transformers (PyTorch + Triton)

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/tests-82%20unit%20tests-brightgreen.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **Language:** **English** | [Español](README.es.md) · **Full write-up & final benchmarks (upcoming):** [reezo912.github.io](https://reezo912.github.io)

A GPU-optimized PyTorch + Triton implementation of **Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA** ([Bae et al., 2024, arXiv:2410.20672](https://arxiv.org/abs/2410.20672)), extended with in-place Hugging Face compression (**Qwen3 / Qwen2 / Llama**), a single-16GB-GPU **Strong-to-Weak distillation pipeline** (`Qwen3-1.7B` $\rightarrow$ `1.24B` distilled from `Qwen3-4B int8`), custom **OpenAI Triton** kernels, **Continuous Depth-Wise Batching**, and a zero-dependency live web dashboard.

Recursive Transformers reduce model memory by looping a smaller stack of unique Transformer blocks $R$ times. To recover the capacity lost from strict weight tying, **Relaxed Recursive Transformers** attach lightweight, recursion-specific LoRA adapters $(A_k, B_k)$ (and optional per-channel DoRA magnitude scaling $m_k$) to every shared base weight $W$:

$$y_k = m_k \odot \left( x W^\top + \frac{\alpha}{r} (x A_k^\top) B_k^\top \right)$$

![Relaxed Recursive Transformer Live Distillation Dashboard (3-stage stitched pipeline: Stage 1 -> Stage 2 -> Stage 2 Long)](docs/assets/dashboard.png)
*Live zero-dependency dashboard stitching Stage 1 (`Qwen3-1.7B` self-heal), Stage 2 (`Qwen3-4B int8`), and the ongoing 9h Stage-2 continuation on a single RTX 4080 (16 GB).*

---

## Strong-to-Weak Compression Experiment (`Qwen3-1.7B` $\rightarrow$ `1.24B`)

Compressing **`Qwen/Qwen3-1.7B`** (`1.721B` total / `1,409.4M` layer params) with `middle_sequence`, $R=2$, `keep_first=3`, `keep_last=1`, uniform `r=128` + DoRA cuts layer weights to **`925.5M` (`65.7%`)** (`1.237B` total, `71.9%`). Everything trains on a single **NVIDIA RTX 4080 (16 GB)** in `bfloat16`:

| Stage | Teacher | Data Mix | Budget / Tokens | Peak VRAM / Speed | Val Mean KL | WikiText-2 PPL | SmolTalk PPL |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **Step 0 (post-ASVD)** | `Qwen3-1.7B` | — | `0m` / `0.0M` | — | `5.3881` | `1,711.36` | `583.67` |
| **Stage 1 (`s1`, EMA)** | `Qwen3-1.7B` (`bf16`) | `elite` | `36m` / `5.07M` | `10.60 GB` / `2,444 tok/s` | `1.1956`* | `56.97` | `9.71` |
| **Stage 2 (`s2_4b`, EMA)** | `Qwen3-4B` (`int8`) | `elite` | `90m` / `12.35M` | `12.59 GB` / `2,318 tok/s` | `1.0601` | `35.23` | `7.11` |
| **Stage 2 Long (`s2_long`, *in progress*)** | `Qwen3-4B` (`int8`) | `elite_v2` | `133m` / `17.17M` (step `2,100`) | `12.59 GB` / `2,170 tok/s` | **`0.9722`** | **`30.74`** | **`6.93`** (`6.86` @ 1.8k) |
| *Teacher Reference* | `Qwen3-4B` (`int8`) | — | — | — | `0.0000` | `14.60` | `9.92` |

*\*Stage 1 `Mean KL = 1.1956` is measured against `Qwen3-1.7B` (Teacher WT `18.40`, Chat `11.48`); evaluated against the stronger `Qwen3-4B int8` teacher at Stage-2 step 0, that checkpoint starts at `Mean KL = 1.4473`. Both Stage 1 and Stage 2 automatically promoted their zero-VRAM CPU-EMA model soups to `best.pt`.*

> **Status:** The 9-hour `s2_long` continuation (on `elite_v2`, adding Python coding and Spanish coverage) is currently running before its CPU-EMA (`70%`) and WSD cooldown (`85%`) phases. Full downstream benchmarks (`ARC-Easy`, `BoolQ`, `HellaSwag`, and Strict LoRA-OFF ablation) and the complete write-up will be published here and on [reezo912.github.io](https://reezo912.github.io) once the run completes.

### What Made Stage 2 Actually Improve (5 Engineering Fixes)

Getting the compressed student + `Qwen3-4B int8` teacher to fit in 16 GB was straightforward; getting Stage 2 to consistently beat Stage 1 instead of silently degrading required five targeted fixes (in [`src/rrt/distill.py`](src/rrt/distill.py) and [`scripts/distill.py`](scripts/distill.py)):

1. **Loss choice**: Reverse-skewed Generalized JSD ($\beta=0.25$) was too aggressive for a structurally compressed student and caused recovery to collapse. Switching Stage 2 back to **Forward KL (`0.85`, $T=1.5$) + CE (`0.15`)** stabilized monotonic convergence (JSD remains available via `--kl-type jsd`).
2. **On-policy rollouts (OPD)**: Rollouts previously ran independent full-LR optimizer steps on short 128-token sequences instead of accumulating weighted gradients into the main step. OPD is now gradient-accumulated cleanly and kept opt-in (`--on-policy-every`).
3. **Interior-only hidden-state alignment**: Aligning the final layer (`28`) via the cross-architecture DSKD projector fought the student's frozen `lm_head` inherited from `Qwen3-1.7B`. Restricting alignment to **6 interior layer pairs** (`include_final=False`: `(4, 5) … (24, 31)`) resolved the conflict, and trained projectors are saved and reloaded across `--init-from` continuations.
4. **Resuming hygiene (`--init-from`)**: Continuations previously replayed Stage 1's token stream seed and left `best_val_kl = inf`, allowing a checkpoint worse than step 0 to overwrite `best.pt`. Resumed runs now use distinct seeds and anchor `best_val_kl` to the step-0 evaluation.
5. **Memory & throughput**: Python kept full teacher/student hidden-state tuples alive during the chunked logit backward pass. Dropping those references raised Stage-2 throughput by **+24%** (`~2,308 tok/s` median) and cut peak VRAM to **`12.59 GB`** at `--chunk-tokens 256`.

---

## Highlights

- **Core RRT Library (`src/rrt/`)**: `cycle`, `sequence`, `middle_cycle`, and `middle_sequence` weight-sharing schedules; per-depth `RMSNorm`, RoPE, SwiGLU; automatic FLOP-optimal split/merge LoRA dispatch; multi-exit training.
- **In-Place Hugging Face Conversion (`src/rrt/hf_converter.py`)**: Compresses `Qwen3` / `Qwen2` / `Llama` models while keeping native per-layer KV cache, FlashAttention/SDPA, activation checkpointing, and `generate()` intact. Includes **condition-bounded diagonal ASVD**, exact **QR/SVD LoRA factor balancing** ($\|A\|_F = \|B\|_F$), asymmetric super-weight protection (`--keep-first`, `--keep-last`), optional **DoRA** scaling, and budget-preserving **U-shaped adaptive rank**.
- **Custom Triton Kernels (`src/rrt/kernels/`)**:
  - **Fused `TritonRMSNorm`** (persistent backward without global atomics, **7.40×** vs eager PyTorch).
  - **Zero-copy 2D strided `triton_swiglu`** operating directly on fused Gate+Up `.chunk()` views (**1.44×** vs eager).
  - **Grouped / Segmented LoRA SGMV** for mixed-depth Continuous Depth-Wise Batching (**up to 11.54×** vs Python loop).
- **Single-16GB-GPU Distillation Engine (`scripts/distill.py`)**: **Stochastic BF16 Adafactor**, memory-exact **chunked Forward KL / Generalized JSD**, symmetric per-channel **int8 weight-only Teacher** (`Qwen/Qwen3-4B`), **Ridge-initialized interior DSKD cross-architecture projectors** (persisted across continuations), **WSD** schedule, zero-VRAM **CPU Weight EMA**, and streaming PyArrow data mixes (`basic`, `elite`, and multilingual + coding **`elite_v2`** with leak-free held-out Python and Spanish validation splits).
- **Live Web Dashboard (`scripts/dashboard.py`)**: Zero-dependency local UI (`stdlib` + HTML5 Canvas) with auto-discovery, **N-stage pipeline stitching** (`s1 -> s2_4b -> s2_long`), auto-fit dual Y-axis charts, step-0 delta tracking, EMA smoothing, WSD-aware health diagnostics, zoom + PNG/Markdown export, interactive live generation samples timeline (EN / Python / ES), GPU sparkline, and ES/EN toggle.

---

## Repository Layout

```text
.
├── src/rrt/
│   ├── layers.py               # RelaxedLinear (split/merge/auto), RMSNorm, RoPE
│   ├── model.py                # RRTConfig, RelaxedRecursiveTransformer, QKV/Gate+Up fusion
│   ├── conversion.py           # Truncated SVD conversion for native models
│   ├── hf_converter.py         # In-place HF converter (ASVD, QR/SVD balance, DoRA, adaptive rank)
│   ├── distill.py              # StochasticBF16Adafactor, chunked KL/JSD, int8 teacher, DSKD Ridge, CPU-EMA
│   ├── depthwise.py            # ContinuousDepthwiseEngine (early exit + KV copy + Triton SGMV)
│   └── kernels/
│       ├── rmsnorm.py          # Fused Triton RMSNorm (fwd + atomic-free persistent bwd)
│       ├── swiglu.py           # Zero-copy 2D strided Triton SwiGLU
│       └── grouped_lora.py     # Grouped/Segmented LoRA SGMV (fwd + bwd)
├── scripts/
│   ├── distill.py              # Single-GPU Strong-to-Weak knowledge distillation engine
│   ├── run_2stage_distill.sh   # Ready-to-run 2-stage pipeline (Qwen3-1.7B -> Qwen3-4B int8)
│   ├── dashboard.py            # Live local training monitor & diagnostics web UI
│   ├── evaluate.py             # Quantitative benchmark suite (PPL, ARC-Easy, BoolQ, HellaSwag, ablation)
│   ├── chat.py                 # Interactive CLI chat (single RRT or side-by-side vs original HF model)
│   ├── benchmark_kernels.py    # Triton kernel & fused Transformer block micro-benchmarks
│   ├── demo_depthwise.py       # Multi-exit training + Continuous Depth-Wise Batching demo
│   ├── train_scratch.py        # From-scratch comparison: Standard vs Strict vs Relaxed
│   ├── uptrain_local.py        # Local truncated SVD vs zero-init uptraining experiment
│   └── uptrain_hf.py           # Quick HF SVD conversion + WikiText-2 uptraining (Qwen3-0.6B-Base)
├── docs/
│   ├── assets/dashboard.png    # Live 3-stage dashboard screenshot
│   ├── architecture.md         # RRT sharing schedules, ASVD + QR/SVD balancing, DoRA, Depth-Wise Batching
│   ├── triton-kernels.md       # Triton kernel design and RTX 4080 micro-benchmarks
│   └── distillation.md         # 2-stage Strong-to-Weak distillation recipe, fixes, and dashboard guide
├── tests/                      # 82 unit tests (41 CPU + 41 CUDA/Triton)
├── pyproject.toml
├── LICENSE
├── README.md
└── README.es.md
```

---

## Installation & Tests

Requires Python `3.11–3.13` and [`uv`](https://docs.astral.sh/uv/) (NVIDIA CUDA GPU recommended for Triton kernels and distillation).

```bash
uv sync --python 3.11

# Full suite (82 tests: CPU + CUDA/Triton kernels)
TRITON_DEFAULT_FP_FUSION=1 uv run pytest -v

# CPU-only subset (41 tests, safe to run alongside GPU training)
CUDA_VISIBLE_DEVICES="" uv run pytest -q
```

Verified on an **NVIDIA RTX 4080 (16 GB)** (`torch 2.15.0+cu132`, `triton 3.9.0`, `transformers 5.24.0`).

---

## Quick Start

### 1. 2-Stage Strong-to-Weak Distillation (`Qwen/Qwen3-1.7B` $\rightarrow$ `1.24B`)

Runs Stage 1 self-healing (`Qwen3-1.7B` teacher, Forward KL + same-arch hidden alignment + WSD + CPU-EMA) followed automatically by Stage 2 Strong-to-Weak distillation (`Qwen3-4B int8` teacher, Forward KL + CE + Ridge-initialized interior DSKD hidden projector + WSD + CPU-EMA) on the `elite_v2` English + Python + Spanish mix:

```bash
./scripts/run_2stage_distill.sh
# On desktop Linux, prevent suspend during long runs:
# systemd-inhibit --what=idle:sleep ./scripts/run_2stage_distill.sh
```

To continue training from an existing Stage-2 checkpoint (reloading its trained DSKD projector and anchoring `best_val_kl` at step 0), pass `--init-from`:

```bash
uv run python scripts/distill.py \
  --model Qwen/Qwen3-1.7B \
  --init-from checkpoints/qwen3_1.7b_rrt_s2_4b/best.pt \
  --teacher-model Qwen/Qwen3-4B --teacher-int8 \
  --dataset-mix elite_v2 --lr 5.0e-5 --lora-lr-mult 1.5 \
  --cross-arch-hidden --cross-arch-hidden-weight 0.25 \
  --lr-schedule wsd --ema-start 0.70 --max-hours 9.0 \
  --seed 2026 --out-dir checkpoints/qwen3_1.7b_rrt_s2_long
```

See [`docs/distillation.md`](docs/distillation.md) for all flags and options.

### 2. Live Web Dashboard

```bash
uv run python scripts/dashboard.py --port 7860
# Open http://localhost:7860
```

### 3. Benchmark & Chat with Compressed Checkpoints

```bash
# Objective comparison: Original Qwen3-1.7B vs RRT vs Strict (LoRA OFF) ablation
uv run python scripts/evaluate.py --checkpoint checkpoints/qwen3_1.7b_rrt_s2_long/best.pt --n-bench 200

# Interactive side-by-side chat
uv run python scripts/chat.py --checkpoint checkpoints/qwen3_1.7b_rrt_s2_long/best.pt --compare
```

### 4. Research Demos & GPU Kernel Benchmarks

```bash
# Standard vs Strict Recursive vs Relaxed Recursive from scratch
uv run python scripts/train_scratch.py --dataset shakespeare --steps 300 --eval-interval 100

# Truncated SVD vs zero-init uptraining (local model)
uv run python scripts/uptrain_local.py --pretrain-steps 400 --uptrain-steps 200 --lora-rank 32

# Quick HF uptraining on Qwen/Qwen3-0.6B-Base (WikiText-2)
uv run python scripts/uptrain_hf.py --model Qwen/Qwen3-0.6B-Base --sharing-strategy middle_sequence --num-recursions 2 --lora-rank 64 --steps 120

# Custom Triton kernels & fused Transformer block micro-benchmarks
TRITON_DEFAULT_FP_FUSION=1 uv run python scripts/benchmark_kernels.py

# Multi-exit training + Continuous Depth-Wise Batching with Triton SGMV
TRITON_DEFAULT_FP_FUSION=1 uv run python scripts/demo_depthwise.py
```

---

## Additional Verified Benchmarks (NVIDIA RTX 4080 16 GB, `bfloat16`)

### 1. Truncated SVD Initialization & Earlier Compression Baselines

**Local Transformer (`scripts/uptrain_local.py`, 12 virtual layers, 4× fewer unique blocks, `r=32`):**

| Variant | Parameters | Size vs Std | Val Loss @ Step 0 | Val Loss @ 200 Steps |
| :--- | ---: | ---: | ---: | ---: |
| `standard_source` | 9,509,376 | 100.0% | 1.5723 | 1.5723 |
| `strict_mean` | 2,394,624 | 25.2% | 6.1301 | 1.7836 |
| `relaxed_zero_init` | 4,268,544 | 44.9% | 6.1301 | 1.7491 |
| **`relaxed_svd_init`** | **4,268,544** | **44.9%** | **1.8976** | **1.5727** |

**Hugging Face Baselines:**
- **`Qwen/Qwen3-0.6B-Base`** (`scripts/uptrain_hf.py`, `middle_sequence`, $R=2$, `r=64`, WikiText-2): Layer params `440.5M` $\rightarrow$ **`273.5M` (62.1%)** (`7.42 GB` VRAM with `fp32` AdamW); WikiText-2 PPL drops from `4.46M` at step 0 to **`100.18`** in 120 steps (`76.2s`).
- **`Qwen/Qwen3-1.7B` single-stage `v1` baseline** (`10h`, `112.6M` tokens, `8.04 GB` VRAM, ~`3,150 tok/s`): Reached `Val KL = 0.6461` (`Val PPL = 9.96` vs Teacher `14.54`). Adding diagonal ASVD + QR/SVD balancing (`29.4s` conversion, `W-err 0.673 -> 0.527`, exact $\|A\|_F / \|B\|_F = 1.000$) cuts early recovery time sharply before Strong-to-Weak transfer.

### 2. Custom Triton Kernels & Structural Fusion (`scripts/benchmark_kernels.py`)

- **`TritonRMSNorm` (`4096 × 1024`, Fwd+Bwd):** `507.9 µs` (Eager) / `107.5 µs` (`torch.compile`) $\rightarrow$ **`68.6 µs`** (**7.40×** vs Eager, **1.57×** vs compile).
- **`triton_swiglu` (`4096 × 6144`, zero-copy `.chunk`, Fwd+Bwd):** `1539.3 µs` $\rightarrow$ **`1070.1 µs`** (**1.44×** vs Eager).
- **Grouped LoRA SGMV ($R=4, r=64$, reused metadata):**

| Shape `(M, D_in -> D_out)` | Base GEMM | PyTorch Loop | **Triton SGMV** | Speedup vs PyTorch |
| :--- | ---: | ---: | ---: | ---: |
| `(64, 1024 -> 1024)` | `14.3 µs` | `278.8 µs` | **`25.6 µs`** | **10.89×** |
| `(256, 1024 -> 1024)` | `11.3 µs` | `283.5 µs` | **`24.6 µs`** | **11.54×** |
| `(1024, 1024 -> 3072)` | `80.8 µs` | `405.7 µs` | **`106.5 µs`** | **3.81×** |

- **Full Transformer Block (`8 × 256 = 2048` tokens, `d=1024, d_ff=3072, r=64`):**
  - `relaxed_split_eager`: `1244.2 µs` Fwd / `3786.8 µs` Fwd+Bwd (`1.00×`)
  - `relaxed_fused_triton`: **`1002.7 µs` Fwd (1.24×)** / **`3094.5 µs` Fwd+Bwd (1.22×)**
  - `relaxed_fused_auto_compile`: **`822.3 µs` Fwd (1.51×)** / **`2725.9 µs` Fwd+Bwd (1.39×)**

### 3. Continuous Depth-Wise Batching with Early Exit (`scripts/demo_depthwise.py`, `B=64`, `R=4`)

| Mode | Avg Depth | Iterations | Time (ms) | Tok/s | Speedup | Exit Histogram (1..4) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Full Depth (no early exit) | `4.00/4` | `256` | `495.5` | `8,267` | `1.00×` | `[0, 0, 0, 4096]` |
| Early Exit ($\tau = 0.75$) | `3.08/4` | `220` | `481.3` | `8,510` | `1.03×` | `[1180, 99, 38, 2779]` |
| **Early Exit ($\tau = 0.60$)** | **`2.73/4`** | **`194`** | **`428.4`** | **`9,560`** | **`1.16×`** | **`[1679, 75, 24, 2318]`** |

*(In a static 64-sequence batch, wall-clock speedup is bounded by the slowest sequence; under continuous request arrival, throughput scales directly with $R / \text{avg depth}$, ~`1.47×` at $\tau=0.60$.)*

---

## Documentation

- [`docs/architecture.md`](docs/architecture.md): Layer sharing schedules, diagonal ASVD + QR/SVD factor balancing, DoRA scaling, in-place HF conversion, and Continuous Depth-Wise Batching.
- [`docs/triton-kernels.md`](docs/triton-kernels.md): Fused RMSNorm, zero-copy 2D SwiGLU, Grouped LoRA SGMV internals, and full RTX 4080 benchmarks.
- [`docs/distillation.md`](docs/distillation.md): 2-stage Strong-to-Weak distillation, Stage-2 debugging notes, Stochastic BF16 Adafactor, chunked KL/JSD, interior DSKD Ridge projector, `elite_v2` data mix, CPU-EMA, and Dashboard usage.

## Citation & License

Based on:

```bibtex
@article{bae2024relaxed,
  title   = {Relaxed Recursive Transformers: Effective Parameter Sharing with Layer-wise LoRA},
  author  = {Bae, Sangmin and Kim, Yujin and Bayat, Reza and Kim, Sungnyun and Ha, Jiyoun and Schuster, Tal and Fisch, Adam and Harutyunyan, Hrayr and Ji, Ziwei and Courville, Aaron and Yun, Se-Young},
  journal = {arXiv preprint arXiv:2410.20672},
  year    = {2024}
}
```

Released under the [MIT License](LICENSE).
