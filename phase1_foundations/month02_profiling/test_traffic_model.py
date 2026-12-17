"""Verification suite for Architecture Sprint 1 (traffic_model.py).

Tests cover both clean unit checks and real-silicon AI interconnect sizing scenarios
(Tesla T4, NVIDIA H100, Llama-3 70B GQA, Megatron TP, DeepSeek-style MoE incast,
and On-Die NoC / UCIe BDP credit buffer sizing).

Run:
    pytest phase1_foundations/month02_profiling/test_traffic_model.py -q
"""

import math
import pytest

from traffic_model import (
    allreduce_tx_bytes_per_rank,
    bdp_credit_buffer_flits,
    kv_cache_bytes,
    min_interconnect_bw_gbps_for_overlap,
    moe_alltoall_incast_bytes,
    roofline_step_time_ms,
    tp_allreduce_tx_bytes_per_layer,
    transformer_layer_flops,
)


# ======================= 1. Transformer FLOPs =======================

def test_transformer_layer_flops_inference_small():
    # B=1, S=16, d_model=64, d_ff=256 (4x d_model)
    # Projections: 8 * 1 * 16 * 64^2      = 524,288
    # Attention:   4 * 1 * 16^2 * 64      =  65,536
    # MLP:         4 * 1 * 16 * 64 * 256  = 1,048,576
    # Total fwd  = 1,638,400
    assert transformer_layer_flops(1, 16, 64, 256, training=False) == 1_638_400


def test_transformer_layer_flops_training_is_3x_forward():
    fwd = transformer_layer_flops(16, 256, 1024, 4096, training=False)
    trn = transformer_layer_flops(16, 256, 1024, 4096, training=True)
    assert trn == 3 * fwd


def test_transformer_layer_flops_llama70b_layer():
    # Llama-3 70B-like layer: B=1, S=4096, d_model=8192, d_ff=28672
    expected_fwd = (
        8 * 1 * 4096 * (8192**2)
        + 4 * 1 * (4096**2) * 8192
        + 4 * 1 * 4096 * 8192 * 28672
    )
    assert transformer_layer_flops(1, 4096, 8192, 28672, training=False) == expected_fwd
    assert transformer_layer_flops(1, 4096, 8192, 28672, training=True) == 3 * expected_fwd


# ======================= 2. KV-Cache Footprint =======================

def test_kv_cache_bytes_llama3_70b_gqa():
    # Llama-3 70B uses GQA (8 KV heads, head_dim=128, 80 layers, BF16=2B)
    # B=1, S=4096 -> 2 * 1 * 4096 * 80 * 8 * 128 * 2 = 1,342,177,280 B (1.25 GiB)
    got = kv_cache_bytes(batch=1, seq_len=4096, n_layers=80, n_kv_heads=8, head_dim=128, dtype_bytes=2)
    assert got == 1_342_177_280


def test_kv_cache_scales_with_batch_and_dtype():
    fp16 = kv_cache_bytes(batch=8, seq_len=2048, n_layers=32, n_kv_heads=8, head_dim=128, dtype_bytes=2)
    fp8 = kv_cache_bytes(batch=8, seq_len=2048, n_layers=32, n_kv_heads=8, head_dim=128, dtype_bytes=1)
    assert fp16 == 2 * fp8


# ======================= 3. Roofline Model =======================

def test_roofline_compute_bound_t4_gemm():
    # Month 2 Lab 1 Part 1 GEMM: 4096x4096 FP16 on Tesla T4 (65 TFLOPS, 320 GB/s)
    m = 4096
    flops = 2 * (m**3)
    bytes_moved = 3 * (m**2) * 2  # read A, read B, write C in FP16
    step_ms, ai, regime = roofline_step_time_ms(flops, bytes_moved, peak_tflops=65.0, peak_bw_gbps=320.0)
    assert regime == "compute-bound"
    assert math.isclose(ai, flops / bytes_moved, rel_tol=1e-9)
    assert math.isclose(step_ms, (flops / 65e12) * 1e3, rel_tol=1e-9)


def test_roofline_memory_bound_t4_copy():
    # Elementwise / low-AI op on T4 (ridge point = 65e12 / 320e9 = 203.125 FLOPs/B)
    flops = 64e6          # 1 FLOP per element
    bytes_moved = 256e6   # 4 bytes per element -> AI = 0.25 FLOPs/B
    step_ms, ai, regime = roofline_step_time_ms(flops, bytes_moved, peak_tflops=65.0, peak_bw_gbps=320.0)
    assert regime == "memory-bound"
    assert math.isclose(ai, 0.25, rel_tol=1e-9)
    assert math.isclose(step_ms, (256e6 / 320e9) * 1e3, rel_tol=1e-9)


def test_roofline_exact_ridge_point():
    # H100-like ridge point: 1000 TFLOPS / 3000 GB/s -> AI = 333.333...
    step_ms, ai, regime = roofline_step_time_ms(
        flops=1000e9, bytes_moved=3e9, peak_tflops=1000.0, peak_bw_gbps=3000.0
    )
    assert regime == "compute-bound"
    assert math.isclose(step_ms, 1.0, rel_tol=1e-9)
    assert math.isclose(ai, 1000.0 / 3.0, rel_tol=1e-9)


# ======================= 4. Ring vs. SHARP All-Reduce =======================

def test_allreduce_single_rank_is_zero():
    assert allreduce_tx_bytes_per_rank(1e9, num_ranks=1, algorithm="ring") == 0.0
    assert allreduce_tx_bytes_per_rank(1e9, num_ranks=1, algorithm="sharp") == 0.0


def test_allreduce_ring_vs_sharp_8_ranks():
    tensor_bytes = 64e6
    ring = allreduce_tx_bytes_per_rank(tensor_bytes, num_ranks=8, algorithm="ring")
    sharp = allreduce_tx_bytes_per_rank(tensor_bytes, num_ranks=8, algorithm="sharp")
    # Ring = 2 * (7/8) * 64 MB = 112 MB; SHARP = 64 MB (1.75x less TX traffic!)
    assert math.isclose(ring, 2 * (7 / 8) * 64e6, rel_tol=1e-9)
    assert math.isclose(sharp, 64e6, rel_tol=1e-9)
    assert math.isclose(ring / sharp, 1.75, rel_tol=1e-9)


def test_allreduce_invalid_inputs():
    with pytest.raises(ValueError):
        allreduce_tx_bytes_per_rank(1024, num_ranks=0)
    with pytest.raises(ValueError):
        allreduce_tx_bytes_per_rank(1024, num_ranks=8, algorithm="magic")


# ======================= 5. Megatron TP Wire Bytes =======================

def test_tp_allreduce_bytes_per_layer_fwd_and_training():
    # B=4, S=2048, d_model=8192, BF16 (2 B), TP=8
    # Activation = 4 * 2048 * 8192 * 2 = 134,217,728 B (128 MiB)
    act_bytes = 4 * 2048 * 8192 * 2
    fwd_ring = tp_allreduce_tx_bytes_per_layer(4, 2048, 8192, tp_degree=8, dtype_bytes=2, training=False, algorithm="ring")
    trn_ring = tp_allreduce_tx_bytes_per_layer(4, 2048, 8192, tp_degree=8, dtype_bytes=2, training=True, algorithm="ring")
    trn_sharp = tp_allreduce_tx_bytes_per_layer(4, 2048, 8192, tp_degree=8, dtype_bytes=2, training=True, algorithm="sharp")

    assert math.isclose(fwd_ring, 2 * 2 * (7 / 8) * act_bytes, rel_tol=1e-9)
    assert math.isclose(trn_ring, 2 * fwd_ring, rel_tol=1e-9)
    assert math.isclose(trn_sharp, 4 * act_bytes, rel_tol=1e-9)


# ======================= 6. Overlap Bandwidth Sizing =======================

def test_min_interconnect_bw_for_overlap():
    # Hide 400 MB (decimal 4e8 B) behind a 2.0 ms compute window -> need 200 GB/s
    assert math.isclose(min_interconnect_bw_gbps_for_overlap(4e8, 2.0), 200.0, rel_tol=1e-9)
    with pytest.raises(ValueError):
        min_interconnect_bw_gbps_for_overlap(4e8, 0.0)


# ======================= 7. MoE All-to-All Incast =======================

def test_moe_alltoall_incast_skew():
    # 4096 tokens, top_k=2, d_model=4096, BF16 (2B) -> total = 67,108,864 B (64 MiB)
    # EP=8 chips; hot chip absorbs 50% of all assignments -> 4x incast burst!
    uniform, hot, ratio = moe_alltoall_incast_bytes(
        num_tokens=4096,
        top_k=2,
        d_model=4096,
        ep_degree=8,
        hot_expert_fraction=0.5,
        dtype_bytes=2,
    )
    total = 4096 * 2 * 4096 * 2
    assert math.isclose(uniform, total / 8, rel_tol=1e-9)
    assert math.isclose(hot, total * 0.5, rel_tol=1e-9)
    assert math.isclose(ratio, 4.0, rel_tol=1e-9)


def test_moe_alltoall_invalid_inputs():
    with pytest.raises(ValueError):
        moe_alltoall_incast_bytes(1024, 2, 1024, ep_degree=0, hot_expert_fraction=0.5)
    with pytest.raises(ValueError):
        moe_alltoall_incast_bytes(1024, 2, 1024, ep_degree=8, hot_expert_fraction=1.2)


# ======================= 8. BDP Credit Buffer Flits =======================

@pytest.mark.parametrize(
    "link_bw_Gbps,rtt_ns,flit_bits,expected_flits",
    [
        # On-die NoC link: 512 Gbps (256-bit @ 2 GHz), RTT=4 ns (8 cycles), 256b flit -> 8 flits
        (512.0, 4.0, 256, 8),
        # Non-exact division must round UP so sender never starves:
        # 512 Gbps * 5 ns = 2560 bits; 2560 / 512 = 5 flits; 512 * 5.5 = 2816 / 512 = 5.5 -> 6 flits
        (512.0, 5.5, 512, 6),
        # UCIe D2D link: 1024 Gbps (128 GB/s), RTT=20 ns (adapter + retry loop), 256b flit -> 80 flits
        (1024.0, 20.0, 256, 80),
        # Zero latency / zero BW -> 0 flits
        (0.0, 10.0, 256, 0),
    ],
)
def test_bdp_credit_buffer_flits(link_bw_Gbps, rtt_ns, flit_bits, expected_flits):
    assert bdp_credit_buffer_flits(link_bw_Gbps, rtt_ns, flit_bits) == expected_flits


def test_bdp_credit_buffer_invalid_inputs():
    with pytest.raises(ValueError):
        bdp_credit_buffer_flits(-100.0, 5.0, 256)
    with pytest.raises(ValueError):
        bdp_credit_buffer_flits(512.0, -1.0, 256)
    with pytest.raises(ValueError):
        bdp_credit_buffer_flits(512.0, 5.0, 0)
