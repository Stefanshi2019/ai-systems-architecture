"""Architecture Sprint 1: AI Interconnect Traffic, Roofline & BDP Sizing Model.

Fill in every TODO in plain Python (standard library only — no torch needed).
These 8 functions are the exact first-principles sizing equations a front-end
AI Accelerator / NoC / Interconnect Architect uses to turn LLM & MoE workloads
into hardware specs (on-die NoC BW, UCIe shoreline, NVLink/SHARP BW, and
credit-based router / retry buffer depths).

Run tests:
    pytest phase1_foundations/month02_profiling/test_traffic_model.py -q
"""

import math


def transformer_layer_flops(
    batch: int,
    seq_len: int,
    d_model: int,
    d_ff: int,
    training: bool = True,
) -> int:
    """Total FLOPs for one standard Transformer block (attention + 2-matrix MLP).

    Model assumptions (standard Megatron-LM accounting):
      - Q, K, V, O linear projections: 4 GEMMs of (B*S, d_model) @ (d_model, d_model)
      - Attention Q@K^T and P@V:       2 batched GEMMs of (B, S, d_model)x(B, d_model, S)
                                       and (B, S, S)x(B, S, d_model)
      - 2-layer MLP (up + down):       2 GEMMs of (B*S, d_model) @ (d_model, d_ff)
                                       and (B*S, d_ff) @ (d_ff, d_model)
      - Each (M, K) @ (K, N) GEMM performs 2 * M * N * K FLOPs.
      - LayerNorm / Softmax / GELU FLOPs are neglected (<1% of GEMM FLOPs).
      - Backward pass = 2x forward FLOPs, so training (fwd + bwd) = 3x forward.
    """
    # TODO
    raise NotImplementedError


def kv_cache_bytes(
    batch: int,
    seq_len: int,
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    dtype_bytes: int = 2,
) -> int:
    """Total KV-cache memory footprint (in bytes) during LLM inference.

    Stores both K and V tensors for every layer, batch item, sequence token,
    KV head (supports GQA where n_kv_heads < n_q_heads), and head dimension.
    """
    # TODO
    raise NotImplementedError


def roofline_step_time_ms(
    flops: float,
    bytes_moved: float,
    peak_tflops: float,
    peak_bw_gbps: float,
) -> tuple[float, float, str]:
    """First-order Roofline model for a kernel or layer.

    Uses standard hardware datasheet decimal units:
      - peak_tflops:  10^12 FLOPs/sec
      - peak_bw_gbps: 10^9  Bytes/sec (GB/s)

    Returns (step_time_ms, arithmetic_intensity, regime):
      - arithmetic_intensity: flops / bytes_moved  (FLOPs per Byte)
      - step_time_ms:         max(compute_time_ms, memory_time_ms)
      - regime:               "compute-bound" if compute_time_ms >= memory_time_ms
                              else "memory-bound"
    """
    # TODO
    raise NotImplementedError


def allreduce_tx_bytes_per_rank(
    tensor_bytes: float,
    num_ranks: int,
    algorithm: str = "ring",
) -> float:
    """Unidirectional bytes transmitted (TX) by ONE rank into the interconnect
    during an All-Reduce of a `tensor_bytes` buffer across `num_ranks` chips.

    - If num_ranks == 1: returns 0.0 (no fabric traffic).
    - algorithm == "ring":  bandwidth-optimal Ring All-Reduce
                            (Reduce-Scatter + All-Gather).
    - algorithm == "sharp": switch-assisted in-network reduction (NVLS / SHARP)
                            where each rank transmits its tensor once to the
                            switch fabric and receives the multicast result.
    - Raise ValueError for num_ranks < 1 or unknown algorithm.
    """
    # TODO
    raise NotImplementedError


def tp_allreduce_tx_bytes_per_layer(
    batch: int,
    seq_len: int,
    d_model: int,
    tp_degree: int,
    dtype_bytes: int = 2,
    training: bool = True,
    algorithm: str = "ring",
) -> float:
    """Per-rank TX wire bytes per Transformer layer under Megatron Tensor Parallelism.

    In standard Megatron-LM TP:
      - Forward performs 2 All-Reduces per layer (after Attention O-proj and MLP down-proj),
        each over the (batch, seq_len, d_model) activation tensor.
      - Backward performs 2 additional All-Reduces per layer -> 4 total when training=True.
    """
    # TODO
    raise NotImplementedError


def min_interconnect_bw_gbps_for_overlap(
    comm_bytes: float,
    compute_time_ms: float,
) -> float:
    """Minimum unidirectional interconnect bandwidth (decimal GB/s, 10^9 B/s)
    needed to completely hide `comm_bytes` behind `compute_time_ms` (100% overlap).

    Raise ValueError if compute_time_ms <= 0.
    """
    # TODO
    raise NotImplementedError


def moe_alltoall_incast_bytes(
    num_tokens: int,
    top_k: int,
    d_model: int,
    ep_degree: int,
    hot_expert_fraction: float,
    dtype_bytes: int = 2,
) -> tuple[float, float, float]:
    """Model Mixture-of-Experts (MoE) All-to-All dispatch traffic & hot-chip incast.

    Across an Expert-Parallel (EP) group of `ep_degree` chips:
      - `num_tokens` tokens are each routed to `top_k` experts, sending a vector
        of `d_model * dtype_bytes` bytes per token-expert assignment.
      - Under perfectly uniform routing, each chip receives 1 / ep_degree of total bytes.
      - Under skewed routing, `hot_expert_fraction` (in [0.0, 1.0]) of ALL assignments
        converge onto 1 hot chip (creating switch/NoC incast congestion!).

    Returns (uniform_rx_bytes, hot_chip_rx_bytes, incast_ratio), where:
      incast_ratio = hot_chip_rx_bytes / uniform_rx_bytes.
    Raise ValueError if ep_degree < 1 or hot_expert_fraction not in [0.0, 1.0].
    """
    # TODO
    raise NotImplementedError


def bdp_credit_buffer_flits(
    link_bw_Gbps: float,
    rtt_ns: float,
    flit_bits: int,
) -> int:
    """Bandwidth-Delay Product (BDP) credit-buffer sizing for a NoC / D2D link.

    In a credit-based flow-control loop (on-die NoC router or UCIe retry/credit link),
    the receiver must buffer at least one round-trip worth of in-flight flits so the
    sender never stalls waiting for credit returns (100% link utilization).

    Units:
      - link_bw_Gbps: link bandwidth in Gigabits per second (10^9 bits/s)
      - rtt_ns:       credit round-trip latency in nanoseconds (10^-9 s)
      - flit_bits:    width of one flit in bits (e.g., 128, 256, 512)

    Returns the minimum integer number of flit buffer slots (rounded up with math.ceil).
    Raise ValueError if link_bw_Gbps < 0, rtt_ns < 0, or flit_bits <= 0.
    """
    # TODO
    raise NotImplementedError
