# AI NoC & High-Bandwidth Interconnect Chip Architecture

A 12-month hands-on engineering roadmap transitioning from **physical design (PD)** to **Front-End AI Accelerator Interconnect / NoC Architecture and Front-End RTL Design**.

## Strategy: T-Shaped Silicon Architect for AI Accelerators
- **Deep Core (Front-End Arch & RTL):** On-chip NoC architecture (topologies, VCs, deadlock-free routing, credit-based flow control, arbiters), cycle-accurate C++20 performance modeling, hand-written SystemVerilog RTL (Verilator-verified), chiplet D2D (UCIe), and scale-up/out switch fabrics (NVSwitch, UALink, SHARP, MoE incast).
- **Upward Wing (AI Workloads):** Enough PyTorch, Transformer, Roofline, TP, FSDP, and MoE literacy to translate frontier AI workloads directly into bytes-on-the-wire, latency, and bandwidth specs.
- **Downward Wing (Physical Silicon):** Grounding every architectural tradeoff in real physical feasibility (`pJ/bit`, die shoreline `Tbps/mm`, SRAM vs. FF area, wire congestion) without getting bogged down in PD/PnR tool closure.

---

## 12-Month Architecture-First Roadmap

### Phase 1: AI Workloads, GPU Memory & Interconnect Traffic Foundations (Months 1–3)
- **Month 1 — Autograd & Tensor Memory Mechanics (Done):**
  - Custom scalar autograd engine (`engine.py`, `practice_engine.py`) and PyTorch tensor stride/view/contiguity mechanics (`tensor_layout.py`) verified with `pytest`.
- **Month 2 — GPU Memory/Streams & AI Interconnect Traffic Modeling (In Progress):**
  - *Lab 1 (Done):* Real-silicon Tesla T4 measurements of async execution (`torch.cuda.Event`), coalesced vs. strided GDDR6 bandwidth (32 B sectors & L2 mechanics), Caching Allocator, pinned PCIe DMA + CUDA Streams overlap, and `torch.profiler` + Perfetto traces (`docs/Phase1_Month2_CUDA_Notes.md`).
  - *Sprint 1 (Current):* Code an **AI Interconnect Traffic, Roofline & BDP Sizing Model** (`traffic_model.py` + `pytest`) quantifying exact bytes-on-wire, operational intensity, TP `All-Reduce` (Ring vs. SHARP), FSDP overlap BW, MoE `All-to-All` incast skew, and credit-buffer flit sizing.
- **Month 3 — On-Chip SRAM Tiling & Roofline Demand (Short, ~2 weeks):**
  - Connect SM Shared Memory SRAM tiling to NoC/HBM bandwidth demand (`Bytes/FLOP`) and analytical `pJ/bit` / shoreline modeling.

### Phase 2: On-Chip NoC Microarchitecture & C++20 Cycle-Accurate Simulator (Months 4–6)
- Topologies (Crossbar, Ring, 2D Mesh, Torus, Butterfly/Clos), bisection BW, Wormhole vs. Cut-Through switching, **Virtual Channels (VCs)**, deadlock-free routing (XY / turn models / protocol VCs), **credit-based flow control**, Head-of-Line blocking, switch arbiters (Round-Robin / iSLIP), multicast & in-network reduction.
- **Deliverable:** Hand-written **C++20 Cycle-Accurate 2D Mesh / Ring NoC Simulator** (`phase2_noc_sim/`) driven by real AI traffic traces (TP All-Reduce, MoE All-to-All incast, GEMM multicast) generating latency-vs-injection saturation curves and analytical energy/buffer models.

### Phase 3: Lean VC Router Microarchitecture — SystemVerilog RTL + Verilator (Months 7–8)
- Write a concise **Micro-Architecture Spec (MAS)**, then hand-write a clean, parameterized **5-Port Credit-Based Wormhole VC Router** (`N/S/E/W/Local`) in SystemVerilog (`phase3_noc_rtl/`).
- Co-verify cycle-for-cycle against the C++ golden model using lightweight open-source **Verilator** (fast iteration, zero PD/PnR setup overhead).

### Phase 4: Chiplet D2D (UCIe), Switch Silicon & Architecture Capstone (Months 9–12)
- **Month 9 — Chiplet & Die-to-Die (UCIe / NV-HBI / UltraFusion):** Reticle limits, shoreline BW density (`Tbps/mm`), `pJ/bit`, dual-die mesh bridging, and hand-written SystemVerilog RTL for a **UCIe-style Link-Layer Flit Framer + CRC + Sliding-Window Retry Buffer** (Verilator-verified with wire bit-flip injection).
- **Month 10 — Scale-Up & Scale-Out Switch Silicon (NVSwitch / UALink / TPU ICI / Ultra Ethernet):** VOQ switches, Ring vs. Tree vs. **SHARP in-network reduction**, credit-based vs. PFC/ECN congestion control, per-packet spraying + OOO reassembly for MoE incast, plus a **Mini-SHARP Streaming Vector Reduction Switch** in SystemVerilog + Verilator.
- **Months 11–12 — Architecture Capstone:** End-to-end **AI Accelerator Interconnect Architecture Study** sizing the full hierarchy (On-Die NoC → UCIe D2D → Scale-Up Switch Fabric) for a frontier dense LLM + Sparse MoE workload.

---

## Repository Layout
```text
phase1_foundations/
├── month01_autograd/         # Custom autograd engine & tensor layout/stride suite (Done)
├── month02_profiling/        # GPU Lab 1 + AI Interconnect Traffic & Roofline Model (In Progress)
└── month03_roofline_sram/    # Compact SRAM tiling & NoC/HBM bandwidth demand study
phase2_noc_sim/               # C++20 cycle-accurate 2D Mesh/Ring NoC simulator + AI traffic traces
phase3_noc_rtl/               # Hand-written SystemVerilog 5-port VC Router + Verilator co-sim
phase4_chiplet_fabrics/       # UCIe shoreline/retry RTL, VOQ/SHARP switch sim & RTL, Capstone
docs/                         # Technical architecture notes, diagrams & setup guides
```
