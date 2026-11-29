# 2-Stage Strong-to-Weak Distillation Pipeline

`scripts/distill.py` + `src/rrt/distill.py` implement a memory-efficient knowledge distillation pipeline engineered to compress **`Qwen/Qwen3-1.7B`** (`1.237B` total / `65.7%` layer params) on a single **16 GB GPU** while preserving—and recovering—downstream quality.

## 1. Two-Stage Recipe (`scripts/run_2stage_distill.sh`)

```text
Pretrained Qwen3-1.7B (1.721B)
   │
   ▼  [ASVD Diagonal Init + QR/SVD LoRA Balancing + DoRA]
Compressed RRT Student (1.237B total / 65.7% layer params)
   │
   ▼  [Stage 1: Self-Heal — Frozen Qwen3-1.7B Teacher (bf16)]
      • Forward KL (0.9, T=1.5) + CE (0.1) + Same-Arch Hidden Alignment (2.0)
      • Uniform r=128 + DoRA, LoRA+ (2x LR), WSD schedule, chunk-tokens=256, CPU-EMA @ 70%
   │
   ▼  [Stage 2: Strong-to-Weak — Frozen Qwen3-4B Teacher (int8 weight-only)]
      • Forward KL (0.85, T=1.5) + CE (0.15)  (Generalized JSD optional via --kl-type jsd)
      • Interior DSKD Cross-Arch Hidden Projector (2048 -> 2560, 6 interior pairs, Ridge-initialized)
      • Trained projector persisted in checkpoints & reloaded across --init-from continuations
      • Optional On-Policy Distillation rollouts (--on-policy-every, gradient-accumulated)
      • WSD schedule + Zero-VRAM CPU Weight EMA Model Soup @ 70%
```

### Why Two Stages?

1. **Stage 1 (Self-Heal)** rapidly repairs structural compression error using exact 1-to-1 same-architecture hidden supervision and mode-covering Forward KL against the original `Qwen3-1.7B` teacher (`10.60 GB` peak VRAM, `~2,444 tok/s` on RTX 4080).
2. **Stage 2 (Strong-to-Weak)** transfers higher-capacity reasoning, factuality, and multilingual/coding quality from **`Qwen/Qwen3-4B`** quantized on the fly to symmetric per-channel `int8` weight-only via `quantize_model_int8_weight_only`, cutting teacher decoder VRAM by ~50% with `< 2%` logit relative error (`12.59 GB` peak VRAM, `~2,308 tok/s` on RTX 4080).

### Stage-2 Debugging Notes (5 Fixes That Made Stage 2 Beat Stage 1)

1. **Forward KL + CE over reverse-skewed JSD ($\beta=0.25$)**: On a structurally compressed student, reverse-skewed JSD collapsed recovery. Reverting Stage 2 to Forward KL (`0.85`, $T=1.5$) + CE (`0.15`) restored clean monotonic validation KL reduction.
2. **Gradient-accumulated OPD**: On-policy rollouts previously took standalone full-LR optimizer steps on short 128-token sequences. They now accumulate weighted gradients cleanly into the main optimizer step and default to off (`--on-policy-every 0`) unless explicitly enabled.
3. **Interior-only DSKD alignment (`include_final=False`)**: Aligning final layer `28` against `Qwen3-4B` layer `36` pulled the student's final hidden state away from its frozen `Qwen3-1.7B` `lm_head`. Restricting taps to 6 interior pairs (`(4, 5), (8, 10), (12, 15), (16, 21), (20, 26), (24, 31)`) resolved the conflict.
4. **Clean `--init-from` continuations**: Resumed runs now use distinct dataset stream seeds, reload the trained DSKD projector weights from the parent checkpoint instead of re-solving Ridge from scratch, and anchor `best_val_kl` to the step-0 evaluation so a worse checkpoint can never overwrite `best.pt`.
5. **Dropping hidden-state references before logit backward**: Releasing teacher/student hidden-state tuples once auxiliary hidden loss is computed raised Stage-2 throughput by `+24%` (`~2,308 tok/s`) and lowered peak VRAM to `12.59 GB` with `--chunk-tokens 256`.

## 2. Core Algorithmic Components (`src/rrt/distill.py`)

### Stochastic BF16 Adafactor (`StochasticBF16Adafactor`)
- Keeps weights, gradients, and optional momentum (`beta1=0.9`) in `bfloat16` while computing factored row/column RMS second moments and parameter updates in `fp32` one tensor at a time.
- Writes updates back to `bfloat16` using **exact unbiased stochastic rounding** (`fp32_to_bf16_stochastic`), preventing small gradient updates from stalling under round-to-nearest truncation while fitting Student + Teacher + activations inside `10.6–12.6 GB` VRAM.

### Memory-Exact Chunked KL / JSD (`chunked_kl_ce_backward`)
- Qwen3's `151,936`-token vocabulary would consume gigabytes if full `(B, T, V)` `fp32` logits were materialized at once.
- `chunked_kl_ce_backward` projects hidden states through `lm_head` in slices (`--chunk-tokens 256`), accumulates exact `dL/dh_s` into a leaf tensor, and runs a single combined autograd backward pass with optional `aux_loss` (hidden-state alignment).
- Supports **Forward KL** (default) and **Generalized Jensen-Shannon Divergence** (`--kl-type jsd`, `JSD_beta`, GKD / DistiLLM):
  $$\operatorname{JSD}_\beta^{\text{norm}}(P_T \| P_S) = \frac{1}{\beta(1-\beta)} \Big[\beta \operatorname{KL}(P_T \| M) + (1-\beta)\operatorname{KL}(P_S \| M)\Big], \quad M = \beta P_T + (1-\beta) P_S$$
  Dividing by $\beta(1-\beta)$ normalizes second-order curvature near $P_S \approx P_T$ so gradient scale matches Forward KL across any $\beta \in (0, 1)$.

### Interior DSKD Cross-Architecture Hidden Alignment + Ridge Init (`CrossArchHiddenProjector`)
- Aligns 6 evenly spaced interior depth pairs (`(4, 5), (8, 10), (12, 15), (16, 21), (20, 26), (24, 31)` for `Qwen3-1.7B -> Qwen3-4B`, `include_final=False`) via training-only linear projectors (`2048 -> 2560`, discarded at inference: 0 extra params).
- Before step 1 of a fresh cross-arch run, `fit_ridge_()` solves the closed-form ridge regression $W_k = (H_t^\top H_s)(H_s^\top H_s + \lambda I)^{-1}$ on 4 calibration batches (`< 1s` on GPU), eliminating early random-projector gradient shock. When resuming with `--init-from`, existing projector weights are loaded directly from the checkpoint.

### Optional On-Policy Distillation (`--on-policy-every`)
- When enabled (`--on-policy-every N`), periodically samples real user prompts from SmolTalk, lets the student autoregressively generate its own responses (`use_cache=True`), grades **only generated assistant tokens** (`token_mask=response_mask`, `ce_weight=0`) against the frozen teacher using reverse-skewed JSD (`--on-policy-jsd-beta 0.1`), and accumulates the weighted gradients into the main step.

### Zero-VRAM CPU Weight EMA (`CPUWeightEMA`)
- Maintains an `fp32` exponential moving average (Model Soup) of deduplicated trainable weights on host RAM starting at `--ema-start 0.70` (during WSD stable + cosine decay).
- At run completion, evaluates the EMA soup on validation splits, saves `ema.pt`, and automatically promotes it to `best.pt` if it beats the best raw validation KL (both Stage 1 and Stage 2 saw measurable improvements and automatic EMA promotion).

## 3. Data Mixes & Multi-Domain Validation (`--dataset-mix`)

All datasets stream directly from locally cached Parquet shards via PyArrow (constant RAM footprint):

- **`elite_v2` (recommended for multilingual + coding coverage):**
  - `35%` FineWeb-Edu (`HuggingFaceFW/fineweb-edu`)
  - `14%` SmolTalk (`HuggingFaceTB/smoltalk`, Qwen3 chat template)
  - `12%` Cosmopedia-v2 (`HuggingFaceTB/smollm-corpus`)
  - `12%` OpenCodeInstruct (`nvidia/OpenCodeInstruct`, Python coding Q&A)
  - `9%` FineMath-4plus (`HuggingFaceTB/finemath`)
  - `8%` English Wikipedia (`wikimedia/wikipedia`)
  - `6%` Spanish Wikipedia (`wikimedia/wikipedia`)
  - `4%` Somos Clean Alpaca ES (`somosnlp/somos-clean-alpaca-es`, Spanish instruction chat)
- **`elite`:** FineWeb-Edu (`45%`), SmolTalk (`25%`), Cosmopedia-v2 (`15%`), FineMath-4plus (`10%`), English Wikipedia (`5%`).
- **`basic`:** FineWeb-Edu + SmolTalk (`--chat-prob 0.30`).

**Leak-free Multi-Domain Validation:** Every evaluation measures fixed WikiText-2 (`12` blocks) and SmolTalk (`12` blocks) validation splits, and when `code` or `chat_es` sources are active (e.g. `elite_v2`), `scripts/distill.py` reserves the tail `200` rows out of training (`skip_tail_rows`) to build fixed held-out Python (`code_kl`/`code_ppl`, `8` blocks) and Spanish (`es_kl`/`es_ppl`, `8` blocks) validation splits alongside live EN/Python/ES generation probes.

## 4. Live Web Dashboard (`scripts/dashboard.py`)

Zero-dependency local HTTP monitoring server (`stdlib` + HTML5 Canvas):

```bash
uv run python scripts/dashboard.py --port 7860
```

Features:
- Auto-discovers all runs under `checkpoints/` with **Auto-follow latest** and **N-stage pipeline stitching** (`s1 -> s2_4b -> s2_long`) across arbitrary `--init-from` chains.
- Defaults `Compare` to **None (Auto-fit Y)** with `0.75` EMA smoothing so baseline spikes never flatten the active run's curves, while preserving optional baseline comparison and token-budget cropping.
- **Dual Y-axis charts** (`[L]` / `[R]`) with colored ticks for Val PPL (`WikiText/ES` vs `SmolTalk/Python`), `LR` vs `LoRA Norm`, `Throughput` vs `Peak VRAM`, and `Hidden Alignment` (with linear trend line) vs `OPD`.
- **Progress vs run start** delta chips, `★ BEST` indicators, Step-0 Mean KL dashed reference line, and WSD-aware automatic health diagnostics (NaN/Inf, spikes, plateaus, throughput, VRAM/temperature, CPU-EMA promotions).
- **WSD decay (`85%`), CPU-EMA (`70%`), and stage boundary markers** across the progress bar and charts.
- **Drag-to-zoom & tail zoom presets (`All / 75% / 50% / 25%`)**, high-DPI PNG chart export, one-click Markdown summary copy, bilingual **ES/EN** toggle, interactive live generation samples timeline (EN / Python / ES), GPU telemetry sparkline, checkpoints summary, and live `.log` tail viewer.
