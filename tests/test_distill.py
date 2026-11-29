from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from rrt.distill import (
    CPUWeightEMA,
    CrossArchHiddenProjector,
    Int8WeightOnlyLinear,
    StochasticBF16Adafactor,
    chunked_kl_ce_backward,
    compute_layerwise_hidden_loss,
    compute_matched_layer_pairs,
    compute_projected_hidden_loss,
    fp32_to_bf16_stochastic,
    quantize_model_int8_weight_only,
)


def test_fp32_to_bf16_stochastic_is_unbiased_and_avoids_stalling() -> None:
    """Stochastic rounding must be unbiased and accumulate sub-ULP updates without stalling."""
    torch.manual_seed(0)
    # 1.0 + 1e-4 is well below bf16 half-ULP (~0.0039), so naive bf16 rounds to 1.0 every time
    val = torch.full((20000,), 1.0005, dtype=torch.float32)
    naive = val.to(torch.bfloat16).float().mean().item()
    stoch = fp32_to_bf16_stochastic(val).float().mean().item()
    assert naive == pytest.approx(1.0, abs=1e-6)
    assert stoch == pytest.approx(1.0005, abs=3e-4)

    # Also test negative values
    neg = torch.full((20000,), -1.001, dtype=torch.float32)
    stoch_neg = fp32_to_bf16_stochastic(neg).float().mean().item()
    assert stoch_neg == pytest.approx(-1.001, abs=3e-4)


@pytest.mark.parametrize("beta1", [0.0, 0.9])
def test_stochastic_bf16_adafactor_reduces_loss_on_bf16_params(beta1: float) -> None:
    """StochasticBF16Adafactor (with and without bf16 momentum) must minimize a quadratic cleanly."""
    torch.manual_seed(42)
    w = nn.Parameter(torch.ones(64, 64, dtype=torch.bfloat16))
    target = torch.full((64, 64), 0.75, dtype=torch.bfloat16)
    opt = StochasticBF16Adafactor([w], lr=1e-3, beta1=beta1, weight_decay=0.0)

    init_loss = F.mse_loss(w.float(), target.float()).item()
    for _ in range(150):
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(w.float(), target.float())
        loss.backward()
        opt.step()
    final_loss = F.mse_loss(w.float(), target.float()).item()
    assert final_loss < init_loss * 0.25


def test_chunked_kl_ce_backward_with_aux_hidden_loss_matches_full_exact() -> None:
    """Single-backward chunked KL+CE + layerwise hidden loss must match full backward exactly."""
    torch.manual_seed(3)
    bsz, seq_len, d_model, vocab = 2, 13, 32, 96
    l1_ref, l2_ref = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
    l1_chk, l2_chk = nn.Linear(d_model, d_model), nn.Linear(d_model, d_model)
    l1_chk.load_state_dict(l1_ref.state_dict())
    l2_chk.load_state_dict(l2_ref.state_dict())

    head = nn.Linear(d_model, vocab, bias=False)
    head.weight.requires_grad_(False)
    x_in = torch.randn(bsz, seq_len, d_model)
    t_h1 = torch.randn(bsz, seq_len, d_model)
    t_h2 = torch.randn(bsz, seq_len, d_model)
    ids = torch.randint(0, vocab, (bsz, seq_len))

    # Full-tensor reference
    s1_ref = l1_ref(x_in)
    s2_ref = l2_ref(s1_ref)
    aux_ref = 1.5 * compute_layerwise_hidden_loss((s1_ref, s2_ref), (t_h1, t_h2), [0, 1])
    s_log = head(s2_ref[:, :-1]).reshape(-1, vocab)
    t_log = head(t_h2[:, :-1]).reshape(-1, vocab)
    tgts = ids[:, 1:].reshape(-1)
    ce_ref = F.cross_entropy(s_log, tgts)
    kl_ref = F.kl_div(F.log_softmax(s_log / 1.5, dim=-1), F.softmax(t_log / 1.5, dim=-1), reduction="batchmean") * 2.25
    ((0.9 * kl_ref + 0.1 * ce_ref + aux_ref) / 2.0).backward()

    # Chunked single-backward
    s1_chk = l1_chk(x_in)
    s2_chk = l2_chk(s1_chk)
    aux_chk = (1.5 * compute_layerwise_hidden_loss((s1_chk, s2_chk), (t_h1, t_h2), [0, 1])) / 2.0
    chunked_kl_ce_backward(
        student_hidden=s2_chk,
        teacher_hidden=t_h2,
        student_lm_head=head,
        teacher_lm_head=head,
        input_ids=ids,
        kl_weight=0.9,
        ce_weight=0.1,
        temperature=1.5,
        chunk_tokens=5,
        grad_accum=2,
        aux_loss=aux_chk,
    )

    assert torch.allclose(l1_chk.weight.grad, l1_ref.weight.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(l2_chk.weight.grad, l2_ref.weight.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("train_head", [False, True])
def test_chunked_kl_ce_backward_matches_full_tensor_exactly(train_head: bool) -> None:
    """Chunked KL+CE backward must match full-sequence KL+CE gradients to machine precision."""
    torch.manual_seed(0)
    bsz, seq_len, d_model, vocab = 2, 17, 32, 128
    kl_w, ce_w, temp, grad_accum = 0.7, 0.3, 1.5, 2

    s_proj_ref = nn.Linear(d_model, d_model)
    s_proj_chk = nn.Linear(d_model, d_model)
    s_proj_chk.load_state_dict(s_proj_ref.state_dict())

    s_head_ref = nn.Linear(d_model, vocab, bias=False)
    s_head_chk = nn.Linear(d_model, vocab, bias=False)
    s_head_chk.load_state_dict(s_head_ref.state_dict())
    s_head_ref.weight.requires_grad_(train_head)
    s_head_chk.weight.requires_grad_(train_head)

    t_head = nn.Linear(d_model, vocab, bias=False)
    t_head.weight.requires_grad_(False)

    x_in = torch.randn(bsz, seq_len, d_model)
    t_hidden = torch.randn(bsz, seq_len, d_model)
    input_ids = torch.randint(0, vocab, (bsz, seq_len))

    # Full-sequence reference
    hs_ref = s_proj_ref(x_in)
    s_logits = s_head_ref(hs_ref[:, :-1, :]).reshape(-1, vocab)
    t_logits = t_head(t_hidden[:, :-1, :]).reshape(-1, vocab)
    targets = input_ids[:, 1:].reshape(-1)
    ce_ref = F.cross_entropy(s_logits, targets, reduction="mean")
    kl_ref = F.kl_div(
        F.log_softmax(s_logits / temp, dim=-1),
        F.softmax(t_logits / temp, dim=-1),
        reduction="batchmean",
    ) * (temp * temp)
    loss_ref = (kl_w * kl_ref + ce_w * ce_ref) / grad_accum
    loss_ref.backward()

    # Chunked exact implementation (chunk size 5 doesn't evenly divide 32 tokens)
    hs_chk = s_proj_chk(x_in)
    ce_chk, kl_chk = chunked_kl_ce_backward(
        student_hidden=hs_chk,
        teacher_hidden=t_hidden,
        student_lm_head=s_head_chk,
        teacher_lm_head=t_head,
        input_ids=input_ids,
        kl_weight=kl_w,
        ce_weight=ce_w,
        temperature=temp,
        chunk_tokens=5,
        grad_accum=grad_accum,
    )

    assert ce_chk == pytest.approx(ce_ref.item(), rel=1e-5, abs=1e-5)
    assert kl_chk == pytest.approx(kl_ref.item(), rel=1e-5, abs=1e-5)
    assert torch.allclose(s_proj_chk.weight.grad, s_proj_ref.weight.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(s_proj_chk.bias.grad, s_proj_ref.bias.grad, atol=1e-5, rtol=1e-5)
    if train_head:
        assert torch.allclose(s_head_chk.weight.grad, s_head_ref.weight.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("jsd_beta", [0.1, 0.5])
def test_chunked_jsd_matches_full_sequence_reference(jsd_beta: float) -> None:
    torch.manual_seed(77)
    bsz, seq_len, d_model, vocab = 2, 13, 16, 48
    temp, kl_w, ce_w = 1.5, 0.9, 0.1

    s_proj_ref = nn.Linear(d_model, d_model)
    s_proj_chk = nn.Linear(d_model, d_model)
    s_proj_chk.load_state_dict(s_proj_ref.state_dict())

    head = nn.Linear(d_model, vocab, bias=False)
    head.weight.requires_grad_(False)
    t_head = nn.Linear(d_model, vocab, bias=False)
    t_head.weight.requires_grad_(False)

    x_in = torch.randn(bsz, seq_len, d_model)
    t_hidden = torch.randn(bsz, seq_len, d_model)
    input_ids = torch.randint(0, vocab, (bsz, seq_len))

    hs_ref = s_proj_ref(x_in)
    s_logits = head(hs_ref[:, :-1, :]).reshape(-1, vocab)
    t_logits = t_head(t_hidden[:, :-1, :]).reshape(-1, vocab)
    targets = input_ids[:, 1:].reshape(-1)

    ce_ref = F.cross_entropy(s_logits, targets, reduction="mean")
    p_s = F.softmax(s_logits / temp, dim=-1)
    p_t = F.softmax(t_logits / temp, dim=-1)
    m = jsd_beta * p_t + (1.0 - jsd_beta) * p_s
    jsd_norm = 1.0 / (jsd_beta * (1.0 - jsd_beta))
    jsd_ref = (
        jsd_beta * (p_t * (p_t.clamp_min(1e-12).log() - m.clamp_min(1e-12).log())).sum(dim=-1).mean()
        + (1.0 - jsd_beta) * (p_s * (p_s.clamp_min(1e-12).log() - m.clamp_min(1e-12).log())).sum(dim=-1).mean()
    ) * (temp * temp * jsd_norm)
    (kl_w * jsd_ref + ce_w * ce_ref).backward()

    hs_chk = s_proj_chk(x_in)
    ce_chk, jsd_chk = chunked_kl_ce_backward(
        student_hidden=hs_chk,
        teacher_hidden=t_hidden,
        student_lm_head=head,
        teacher_lm_head=t_head,
        input_ids=input_ids,
        kl_weight=kl_w,
        ce_weight=ce_w,
        temperature=temp,
        chunk_tokens=7,
        grad_accum=1,
        kl_type="jsd",
        jsd_beta=jsd_beta,
    )

    assert ce_chk == pytest.approx(ce_ref.item(), rel=1e-5, abs=1e-5)
    assert jsd_chk == pytest.approx(jsd_ref.item(), rel=1e-5, abs=1e-5)
    assert torch.allclose(s_proj_chk.weight.grad, s_proj_ref.weight.grad, atol=1e-5, rtol=1e-5)


def test_int8_weight_only_linear_accuracy_and_memory() -> None:
    torch.manual_seed(9)
    lin = nn.Linear(128, 256, bias=True).to(torch.bfloat16)
    q_lin = Int8WeightOnlyLinear(lin)

    x = torch.randn(4, 16, 128, dtype=torch.bfloat16)
    y_ref = lin(x).float()
    y_q = q_lin(x).float()

    rel_err = (y_ref - y_q).norm() / y_ref.norm().clamp_min(1e-6)
    assert rel_err.item() < 0.015
    assert q_lin.weight_q.dtype == torch.int8
    assert q_lin.weight_q.numel() * q_lin.weight_q.element_size() < lin.weight.numel() * lin.weight.element_size()


def test_quantize_model_int8_weight_only_preserves_logits() -> None:
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(11)
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    model = Qwen3ForCausalLM(cfg).to(torch.bfloat16).eval()
    ids = torch.randint(0, 64, (2, 8))
    with torch.no_grad():
        ref_logits = model(input_ids=ids).logits.float()

    quantize_model_int8_weight_only(model, device="cpu")
    with torch.no_grad():
        q_logits = model(input_ids=ids).logits.float()

    rel_err = (ref_logits - q_logits).norm() / ref_logits.norm().clamp_min(1e-6)
    assert rel_err.item() < 0.02
    assert any(isinstance(m, Int8WeightOnlyLinear) for m in model.modules())
    assert all(not p.requires_grad for p in model.parameters())


def test_chunked_kl_token_mask_matches_masked_reference_exact() -> None:
    torch.manual_seed(88)
    bsz, seq_len, d_model, vocab = 2, 14, 16, 48
    temp, jsd_beta = 1.2, 0.1

    s_proj_ref = nn.Linear(d_model, d_model)
    s_proj_chk = nn.Linear(d_model, d_model)
    s_proj_chk.load_state_dict(s_proj_ref.state_dict())

    head = nn.Linear(d_model, vocab, bias=False)
    head.weight.requires_grad_(False)
    t_head = nn.Linear(d_model, vocab, bias=False)
    t_head.weight.requires_grad_(False)

    x_in = torch.randn(bsz, seq_len, d_model)
    t_hidden = torch.randn(bsz, seq_len, d_model)
    input_ids = torch.randint(0, vocab, (bsz, seq_len))
    # Simulate prompt (False) followed by generated response (True)
    token_mask = torch.zeros((bsz, seq_len), dtype=torch.bool)
    token_mask[0, 5:] = True
    token_mask[1, 8:12] = True

    hs_ref = s_proj_ref(x_in)
    m_flat = token_mask[:, 1:].reshape(-1)
    s_logits = head(hs_ref[:, :-1, :].reshape(-1, d_model)[m_flat])
    t_logits = t_head(t_hidden[:, :-1, :].reshape(-1, d_model)[m_flat])
    p_s = F.softmax(s_logits / temp, dim=-1)
    p_t = F.softmax(t_logits / temp, dim=-1)
    m = jsd_beta * p_t + (1.0 - jsd_beta) * p_s
    jsd_norm = 1.0 / (jsd_beta * (1.0 - jsd_beta))
    jsd_ref = (
        jsd_beta * (p_t * (p_t.clamp_min(1e-12).log() - m.clamp_min(1e-12).log())).sum(dim=-1).mean()
        + (1.0 - jsd_beta) * (p_s * (p_s.clamp_min(1e-12).log() - m.clamp_min(1e-12).log())).sum(dim=-1).mean()
    ) * (temp * temp * jsd_norm)
    jsd_ref.backward()

    hs_chk = s_proj_chk(x_in)
    _, jsd_chk = chunked_kl_ce_backward(
        student_hidden=hs_chk,
        teacher_hidden=t_hidden,
        student_lm_head=head,
        teacher_lm_head=t_head,
        input_ids=input_ids,
        kl_weight=1.0,
        ce_weight=0.0,
        temperature=temp,
        chunk_tokens=4,
        grad_accum=1,
        kl_type="jsd",
        jsd_beta=jsd_beta,
        token_mask=token_mask,
    )
    assert jsd_chk == pytest.approx(jsd_ref.item(), rel=1e-5, abs=1e-5)
    assert torch.allclose(s_proj_chk.weight.grad, s_proj_ref.weight.grad, atol=1e-5, rtol=1e-5)


def test_cross_arch_hidden_projector_maps_layers_and_backpropagates() -> None:
    pairs = compute_matched_layer_pairs(student_layers=28, teacher_layers=36, num_taps=6)
    assert pairs == [(5, 6), (9, 12), (14, 18), (19, 24), (23, 30), (28, 36)]
    interior_pairs = compute_matched_layer_pairs(student_layers=28, teacher_layers=36, num_taps=6, include_final=False)
    assert len(interior_pairs) == 6
    assert all(s < 28 and t < 36 for s, t in interior_pairs)

    torch.manual_seed(5)
    proj = CrossArchHiddenProjector(student_dim=32, teacher_dim=48, num_taps=len(pairs), dtype=torch.float32)
    s_base = nn.Parameter(torch.randn(2, 6, 32))
    s_hiddens = tuple(s_base * (1.0 + 0.01 * i) for i in range(29))
    t_hiddens = tuple(torch.randn(2, 6, 48) for _ in range(37))

    loss = compute_projected_hidden_loss(s_hiddens, t_hiddens, pairs, proj, norm_weight=0.2)
    loss.backward()
    assert s_base.grad is not None and s_base.grad.abs().sum() > 0
    assert all(p.weight.grad is not None and p.weight.grad.abs().sum() > 0 for p in proj.projs)

    # Closed-form ridge initialization must sharply reduce initial cross-arch hidden alignment loss
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(17)
    s_mod = Qwen3ForCausalLM(
        Qwen3Config(vocab_size=64, hidden_size=24, intermediate_size=48, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=6)
    ).eval()
    t_mod = Qwen3ForCausalLM(
        Qwen3Config(vocab_size=64, hidden_size=36, intermediate_size=72, num_hidden_layers=6, num_attention_heads=6, num_key_value_heads=2, head_dim=6)
    ).eval()
    small_pairs = compute_matched_layer_pairs(4, 6, num_taps=3)
    small_proj = CrossArchHiddenProjector(24, 36, len(small_pairs), dtype=torch.float32)
    calib = [torch.randint(0, 64, (4, 16)) for _ in range(3)]
    before, after = small_proj.fit_ridge_(s_mod, t_mod, small_pairs, calib, device="cpu", ridge=0.05)
    assert after < before * 0.5, f"Expected ridge init to slash projector loss, got {before:.4f} -> {after:.4f}"


def test_cpu_weight_ema_averages_deduplicated_params_and_restores() -> None:
    w_shared = nn.Parameter(torch.tensor([1.0, 2.0]))
    m = nn.Module()
    m.register_parameter("a", w_shared)
    m.register_parameter("b", w_shared)  # Tied duplicate must be tracked once
    m.register_parameter("c", nn.Parameter(torch.tensor([10.0, 20.0])))

    ema = CPUWeightEMA(decay=0.0)  # Uniform SWA
    ema.update(m)
    assert len(ema.shadow) == 2

    with torch.no_grad():
        m.a.copy_(torch.tensor([3.0, 4.0]))
        m.c.copy_(torch.tensor([30.0, 40.0]))
    ema.update(m)

    backup = ema.swap_into(m)
    assert torch.allclose(m.a, torch.tensor([2.0, 3.0]))
    assert torch.allclose(m.c, torch.tensor([20.0, 30.0]))

    ema.restore(m, backup)
    assert torch.allclose(m.a, torch.tensor([3.0, 4.0]))
    assert torch.allclose(m.c, torch.tensor([30.0, 40.0]))


def test_elite_v2_dataset_mix_and_multiformat_parquet_loader(tmp_path) -> None:
    import sys
    from pathlib import Path

    import pyarrow as pa
    import pyarrow.parquet as pq

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import distill as distill_script

    for mix_name in ("basic", "elite", "elite_v2"):
        w = distill_script.get_dataset_mix_weights(mix_name)
        assert sum(w.values()) == pytest.approx(1.0, abs=1e-6)
        assert all(v > 0 for v in w.values())
    w2 = distill_script.get_dataset_mix_weights("elite_v2")
    assert {"fw", "chat", "cosmo", "code", "math", "wiki", "wiki_es", "chat_es"} == set(w2.keys())

    class _FakeTokenizer:
        eos_token_id = 99

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False, enable_thinking=False):
            return "\n".join(f"{m['role']}: {m['content']}" for m in messages)

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [1 + (ord(ch) % 50) for ch in text]}

    tok = _FakeTokenizer()

    p_text = tmp_path / "text.parquet"
    pq.write_table(pa.table({"text": ["hello world from fineweb edu " * 4] * 3}), p_text)

    p_code = tmp_path / "code.parquet"
    pq.write_table(
        pa.table(
            {
                "input": ["Write is_palindrome(s) in Python."] * 3,
                "output": ["def is_palindrome(s): return s == s[::-1]"] * 3,
            }
        ),
        p_code,
    )

    p_es = tmp_path / "alpaca_es.parquet"
    pq.write_table(
        pa.table(
            {
                "inputs": [
                    {
                        "1-instruction": "Explica qué es la fotosíntesis.",
                        "2-input": "",
                        "3-output": "Es el proceso mediante el cual las plantas convierten luz solar en energía química.",
                    }
                ]
                * 3
            }
        ),
        p_es,
    )

    loader = distill_script.PackedStreamLoader(
        tokenizer=tok,
        seq_len=32,
        sources={
            "fw": ([str(p_text)], "text"),
            "code": ([str(p_code)], ("input", "output")),
            "chat_es": ([str(p_es)], "inputs"),
        },
        weights={"fw": 0.34, "code": 0.33, "chat_es": 0.33},
        seed=123,
    )
    batch = loader.next_batch(6)
    assert batch.shape == (6, 32)
    assert batch.dtype == torch.long
    assert (batch >= 1).all() and (batch <= 99).all()

    # Tail validation blocks & leak-free skip_tail_rows holdout
    p_tail = tmp_path / "tail.parquet"
    rows = [f"train row {i} " * 8 for i in range(40)] + [f"VALIDATION_TAIL_{i} " * 8 for i in range(10)]
    pq.write_table(pa.table({"text": rows}), p_tail)
    val_t = distill_script.build_parquet_tail_validation_blocks(
        tok, seq_len=32, paths=[str(p_tail)], column="text", num_blocks=4, max_tail_rows=10
    )
    assert val_t.shape == (4, 32)
    stream = distill_script._parquet_row_stream([str(p_tail)], column="text", seed=0, skip_tail_rows=10)
    seen = [next(stream) for _ in range(40)]
    assert all("VALIDATION_TAIL_" not in str(s) for s in seen)


def test_dashboard_multistage_pipeline_stitching_and_default_compare_none(tmp_path) -> None:
    import json
    import sys
    from pathlib import Path

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import dashboard as dash

    # Create a 3-stage chain: proj_s1 -> proj_s2_4b -> proj_s2_long
    def _write_run(name: str, parent: str | None, step_end: int, tok_end: float, el_end: float, kl: float) -> None:
        rdir = tmp_path / name
        rdir.mkdir(parents=True, exist_ok=True)
        with (rdir / "metrics.jsonl").open("w", encoding="utf-8") as f:
            f.write(json.dumps({"type": "meta", "model": f"m_{name}", "teacher_model": "Qwen/Qwen3-4B", "max_hours": 1.0}) + "\n")
            f.write(json.dumps({"type": "eval", "step": 0, "tokens_m": 0.0, "elapsed_min": 0.0, "wt_ppl": 40.0, "wt_kl": kl + 0.1, "chat_ppl": 8.0, "chat_kl": kl, "mean_kl": kl + 0.05, "lora_rel": 0.51}) + "\n")
            f.write(json.dumps({"type": "train", "step": step_end, "tokens_m": tok_end, "elapsed_min": el_end, "ce": 2.7, "kl": kl + 0.4, "hid": 0.18, "lr": 5e-5, "tps": 2200.0, "vram_gb": 12.5}) + "\n")
            f.write(json.dumps({"type": "eval", "step": step_end, "tokens_m": tok_end, "elapsed_min": el_end, "wt_ppl": 35.0, "wt_kl": kl, "chat_ppl": 7.0, "chat_kl": kl - 0.1, "code_ppl": 4.2, "code_kl": kl - 0.2, "es_ppl": 12.1, "es_kl": kl + 0.05, "mean_kl": kl - 0.05, "lora_rel": 0.516}) + "\n")
        if parent:
            (tmp_path / f"{name}.log").write_text(
                f"Inherited RRT architecture from checkpoints/{parent}/best.pt: strategy=middle_sequence\n"
                "Starting distillation: Hid=DSKDProj(0.25x6), OPD=OFF, CPU-EMA=start@70% (decay=0.97, every=10)\n",
                encoding="utf-8",
            )

    _write_run("proj_s1", None, 600, 5.0, 30.0, 1.40)
    _write_run("proj_s2_4b", "proj_s1", 1500, 12.0, 90.0, 1.10)
    _write_run("proj_s2_long", "proj_s2_4b", 900, 7.5, 55.0, 1.05)

    runs = dash.discover_runs(tmp_path, tmp_path / "proj_s1", None)
    pipe = [r for r in runs if r["kind"] == "pipeline" and r.get("stage_ids") == ["proj_s1", "proj_s2_4b", "proj_s2_long"]]
    assert len(pipe) == 1
    assert "3 stages" in pipe[0]["label"]
    assert "~" in pipe[0]["id"]

    by_id = {r["id"]: r for r in runs}
    stages = [
        (sid, dash.load_run_jsonl(Path(by_id[sid]["metrics_path"])), dash.parse_log_events(Path(by_id[sid]["log_path"]) if by_id[sid]["log_path"] else None))
        for sid in pipe[0]["stage_ids"]
    ]
    stitched, stitched_ev = dash.stitch_pipeline_chain(stages)
    assert stitched["meta"]["stage_count"] == 3
    assert len(stitched["meta"]["stage_boundaries"]) == 2
    assert stitched["meta"]["stage_boundaries"][0]["label"] == "S2: s2_4b (Qwen3-4B)"
    assert stitched["meta"]["stage_boundaries"][1]["label"] == "S3: s2_long (Qwen3-4B)"
    assert stitched_ev["opd_cfg"] == "OFF"
    assert stitched_ev["hid_cfg"] == "DSKDProj(0.25x6)"
    assert stitched["train"][-1]["step"] == 600 + 1500 + 900
    assert stitched["train"][-1]["tokens_m"] == pytest.approx(24.5, abs=1e-3)
    assert stitched["eval"][-1]["code_kl"] == pytest.approx(0.85, abs=1e-4)
    assert stitched["eval"][-1]["es_kl"] == pytest.approx(1.10, abs=1e-4)
