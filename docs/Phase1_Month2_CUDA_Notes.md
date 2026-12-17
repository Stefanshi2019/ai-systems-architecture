# Phase 1, Month 2 — CUDA Execution, Memory, Streams & Profiling Notes

> Living study notes & Q&A log for [Month2_Lab1_CUDA_Memory_Streams_and_Profiler.ipynb](../phase1_foundations/month02_profiling/Month2_Lab1_CUDA_Memory_Streams_and_Profiler.ipynb).
> Updated as we work through each lab section, pairing hardware/systems fundamentals with questions and "aha!" clarifications from hands-on runs.

---

## Part 0: Hardware Fingerprint (Colab Tesla T4)

### Measured Environment
- **PyTorch / CUDA:** `2.14.1+cu130` (CUDA runtime `13.0`)
- **GPU:** `Tesla T4` (`SM 7.5`, Turing TU104 die)
- **Streaming Multiprocessors:** `40 SMs` (2,560 FP32 CUDA cores, 320 2nd-gen Tensor Cores)
- **VRAM Reported:** `14.56 GiB` (physically `16 GB` decimal GDDR6 = `14.90 GiB` binary, minus ~350 MB reserved by ECC/firmware)

### Datasheet Roofline Ceilings (Reference Baseline)
| Metric | Tesla T4 Spec | Notes |
| :--- | :--- | :--- |
| **FP16 Tensor Core Peak** | **~65 TFLOPS** | No native `bfloat16` (BF16 starts at Ampere `SM 8.0`) |
| **FP32 Peak** | **~8.1 TFLOPS** | Standard CUDA cores |
| **Memory Bandwidth** | **320 GB/s** | 256-bit GDDR6 bus (not HBM) |
| **Host Interconnect** | **PCIe Gen3 x16** | ~16 GB/s theoretical, ~11–13 GB/s real pinned DMA |
| **TDP** | **70 W** | Powered purely via PCIe slot (75 W max) |

### Q&A & Key Learnings
- **Q: Why is it called "Tesla"?**
  - Nothing to do with Tesla Motors. From 2007 to ~2020, NVIDIA branded its datacenter/compute GPUs **NVIDIA Tesla** (after Nikola Tesla: K80, P100, V100, T4). Starting with the A100 (2020), NVIDIA dropped the "Tesla" prefix to avoid brand confusion, so newer cards are just `A100`, `L4`, `H100`, `B200`. Because the T4 launched in 2018, its hardware device string still says `Tesla T4`.
- **Q: What does "low-profile" PCIe card mean?**
  - Physical form factor (**HHHL — half-height, half-length**, single-slot): ~69 mm tall instead of a standard ~111 mm full-height GPU, so it fits densely into slim 1U/2U datacenter servers.
  - Stays under the **75 W PCIe x16 slot power limit** (70 W on T4, 72 W on L4) → no external power cables and a **passive heatsink** cooled by server chassis airflow. That's why cloud providers pack them cheaply for inference and free Colab runtimes.

---

## Overall GPU Architecture (Silicon Floorplan Reference)

Think of a GPU die as **four hardware subsystems** working in parallel:

```mermaid
flowchart TD
    Host["Host CPU + System DRAM (DDR5)"] -->|"PCIe Gen3/4/5 (16–64 GB/s)"| FE
    subgraph FE["1. Front-End & I/O"]
        DMA["Copy Engines (DMA: H2D / D2H / NVLink)"]
        Giga["GigaThread Engine (Reads CUDA Stream FIFOs -> Dispatches Thread Blocks)"]
    end
    subgraph CF["2. Compute Fabric (T4: 40 SMs | H100: 132 SMs)"]
        SM0["SM 0"]
        SM1["SM 1"]
        SMN["SM N-1"]
    end
    Giga -->|"Async Thread Block Dispatch"| CF
    CF <-->|"On-Chip Crossbar / NoC"| L2["3. Shared L2 Cache (T4: 4 MB | H100: 50 MB) — Coherence Point"]
    DMA <-->|"Direct DMA Data Path"| L2
    L2 <-->|"Memory Controllers"| VRAM["4. Off-Chip VRAM (T4: 16 GB GDDR6 @ 320 GB/s | H100: 80 GB HBM3 @ 3,350 GB/s)"]
    NVL["NVLink / InfiniBand (Scale-Up / Scale-Out Multi-GPU — Phase 3)"] <--> VRAM
```

### Memory & Interconnect Hierarchy (Speed vs. Capacity)
| Level | Where It Lives | Typical Size | Bandwidth / Latency | Why It Matters |
| :--- | :--- | :--- | :--- | :--- |
| **Registers** | Inside each SM | 256 KB / SM | ~1 cycle, fastest | Holds active warp state → enables 0-cycle warp switching |
| **Shared Memory / L1** | Inside each SM | 64–256 KB / SM | ~20–30 cycles, TB/s aggregate | Programmer-managed SRAM scratchpad (tiling in Month 3 / FlashAttention) |
| **L2 Cache** | Shared across all SMs | 4 MB (T4) – 50 MB (H100) | ~150–200 cycles | Only hardware-coherent cache shared by all SMs |
| **GDDR6 / HBM (VRAM)** | Off-die package/board | 16 GB (T4) – 80+ GB (H100) | ~400–600 cycles; 320–3,350 GB/s | Main tensor storage; requires **128B coalesced bursts** (Part 2) |
| **NVLink** | GPU ↔ GPU | — | 900 GB/s bidirectional (H100) | Scale-up intra-node interconnect (Phase 3 collectives) |
| **PCIe** | CPU ↔ GPU | — | 16–64 GB/s unidirectional | Slow bottleneck! Must overlap DMA with SM compute (Part 4) |

### CPU vs. GPU Design Philosophy (1 Sentence)
- **CPU:** Spend transistors on **latency reduction** (huge out-of-order cores, branch predictors, giant caches) so a few threads finish fast.
- **GPU:** Spend transistors on **throughput** (thousands of simple ALU/Tensor lanes + giant register files) and **hide memory latency** by keeping dozens of 32-thread warps resident per SM and switching between them in 0 cycles whenever one waits on VRAM.

### Deep Dive: Inside the Compute Fabric (Physical Design View)

```mermaid
flowchart TD
    Die["GPU Die (GPCs -> TPCs -> SMs)"] --> SM["1 Turing SM (x40 on T4) — 4 Identical Sub-Partitions"]
    subgraph Sub["1 SM Sub-Partition (x4 per SM)"]
        WS["Warp Scheduler + Scoreboard (Picks 1 ready 32-thread warp / cycle)"]
        RF["64 KB Multi-Banked Register File + Operand Collector (256 KB / SM)"]
        WS --> RF
        RF --> FP32["16 FP32 CUDA Cores (Elementwise / Norm / AdamW)"]
        RF --> INT32["16 INT32 ALUs (Stride / Addr Math)"]
        RF --> TC["2 Tensor Cores (FP16/INT8 GEMM MMA)"]
        RF --> SFU["SFUs (exp / rsqrt / Softmax)"]
        RF --> LSU["LSUs (Coalesce 32T -> 128B)"]
    end
    SM --> Sub
    LSU <--> SRAM["64 KB Shared On-Chip SRAM: L1 + Shared Memory (32 Banks x 4 B, ~20 cyc)"]
    SRAM <--> L2Bus["Shared L2 Cache (4 MB) <-> GDDR6 (320 GB/s)"]
```

- **Die Floorplan Hierarchy (built for replication & yield binning):**
  - **GPC (Graphics Processing Cluster)** → contains multiple **TPCs (Texture Processing Clusters)** → each TPC holds **2 SMs** (defective TPCs can be fused off during manufacturing binning, which is why T4 has 40 active SMs on a TU104 die).
  - Each **SM** is physically split into **4 identical Sub-Partitions (quadrants)** to keep register-file ports, crossbar wire lengths, and clock skew manageable.
- **Inside 1 SM Sub-Partition (T4 Turing `SM 7.5`, ×4 per SM):**
  - **1 Warp Scheduler + Dispatch Unit:** Every cycle, checks a hardware scoreboard for a ready warp (not stalled on VRAM) and fires 1 instruction in lockstep across all 32 threads.
  - **64 KB Register File SRAM (256 KB / SM):** Heavily multi-banked SRAM with an **Operand Collector** staging buffer. Drives **occupancy**: if a kernel uses too many registers per thread, fewer warps physically fit in the register file → fewer warps available to hide 400-cycle VRAM latency.
  - **Execution Pipelines:**
    - **16 FP32 CUDA Cores** (FMA: `a*b + c`; a 32-thread warp pipelines across 2 cycles) + **16 INT32 ALUs** (run pointer/stride address math concurrently with FP32).
    - **2 Tensor Cores:** Hardwired **matrix-multiply-accumulate (MMA)** datapaths computing dense mini-matrix tiles (`D = A×B + C`) across a warp in a few cycles — why T4 hits **65 TFLOPS FP16** vs. **8.1 TFLOPS FP32** (8× jump from specialized silicon).
    - **SFU (Special Function Units):** Hardware `exp`, `rsqrt`, `sin`/`cos` (used in Softmax, GELU, LayerNorm).
    - **LSU (Load/Store Units):** Coalesces 32 warp thread addresses into 128-byte memory transactions.
- **Shared Across All 4 Quadrants of 1 SM:**
  - **64 KB Unified On-Chip SRAM (L1 Cache + Shared Memory on T4; up to 256 KB on H100):** Physically **32-banked SRAM** (4 bytes/bank, matched to 32-thread warps). Multiple threads hitting different addresses in the same bank cause **bank conflicts** (serialized access). Shared Memory is software-managed SRAM used to tile blocks from slow VRAM (~400 cycles) onto fast on-chip SRAM (~20 cycles) for reuse (how cuBLAS GEMM & FlashAttention work). Threads on *different* SMs cannot see each other's Shared Memory — they must communicate via L2/VRAM.
- **SIMT Gotcha — Warp Divergence:** Because 32 threads share one instruction fetch/decode, if an `if/else` splits a warp (16 threads take `if`, 16 take `else`), the hardware executes both branches serially with half the lanes predication-masked off.
- **Q: If Tensor Cores do most of the FLOPs, what do the CUDA Cores actually do?**
  - **FLOP split:** In Transformers/LLMs, **90%+ of raw FLOPs** are dense GEMMs (Linear layers, MLP, Attention `Q@K^T` and `P@V`), and those all run on **Tensor Cores**.
  - **Why CUDA Cores (+ SFUs) are still critical:** Tensor Cores are specialized one-trick ponies — they *only* execute fixed-tile matrix-multiply-accumulate (`D = A×B + C`). CUDA Cores execute **everything around the GEMMs** (often 20–50% of wall-clock time because they are memory-bandwidth bound):
    1. **Elementwise ops:** residual adds (`x + attn_out`), bias adds, GELU/SiLU/SwiGLU, RoPE, dropout.
    2. **Normalizations & Softmax:** LayerNorm/RMSNorm (mean/var/scale) and Attention Softmax (`max`, `exp` on SFU, `sum`, divide).
    3. **Optimizer & Loss (AdamW):** FP32 master-weight updates, momentum/variance (`m`, `v`), gradient clipping — 100% CUDA Cores.
    4. **Layout & Indexing:** `.contiguous()` transpose copies, embedding lookups, top-k sampling.
    5. **Distributed Collectives (Phase 3):** Summing incoming peer gradients in NCCL `All-Reduce` / `Reduce-Scatter` kernels (unless offloaded to NVSwitch SHARP).
  - **Architectural trend (why fusion matters):** Across generations (T4 → A100 → H100 → B200), Tensor Core TFLOPS scale much faster than CUDA Core throughput or HBM bandwidth (~15× ratio on H100: 989 FP16 Tensor TFLOPS vs. 67 FP32 CUDA TFLOPS). Non-GEMM CUDA-core ops like Softmax and LayerNorm therefore become major Amdahl bottlenecks — driving **kernel fusion** and **FlashAttention** (overlapping Tensor Core MMA with CUDA Core Softmax inside the SM).
- **Q: What is GEMM?**
  - **GEMM = General Matrix Multiply** (from the classic BLAS library naming: `SGEMM` = FP32, `HGEMM` = FP16, `BGEMM` = Batched GEMM):
    $$C = \alpha (A \times B) + \beta C \quad \text{for } A \in \mathbb{R}^{M \times K},\; B \in \mathbb{R}^{K \times N}$$
    When $\alpha = 1, \beta = 0$, it is literally `C = A @ B`.
  - **FLOP count:** Each of the $M \times N$ output elements performs $K$ multiplies + $K$ adds → **$2 M N K$ FLOPs** (the exact formula used in Part 1).
  - **Why AI systems talk about GEMM constantly:** Nearly every heavy Transformer layer (`nn.Linear`, Q/K/V/O projections, MLP, attention scores) lowers to a cuBLAS GEMM on Tensor Cores. Because GEMM does $O(N^3)$ math on $O(N^2)$ bytes of data, it has high **arithmetic intensity** (FLOPs/byte) — making it the canonical **compute-bound** workload when matrices are large.

---

## Part 1: Asynchronous Kernel Execution, Warmup & `torch.cuda.synchronize()`

### Core Hardware Mechanics
- The **CPU (Host)** and **GPU (Device)** are separate processors connected over PCIe via a FIFO command queue (**CUDA Stream**).
- Running `C = A @ B` in Python does **not** wait for the GPU to finish the matrix multiply. The CPU pushes a tiny kernel-launch command into the stream and returns to Python in ~5–20 microseconds.
- Wrapping GPU ops in `time.perf_counter()` without synchronization only measures **CPU launch latency**, not GPU compute time.
- Accurate GPU benchmarking uses:
  1. **Warmup iterations + `torch.cuda.synchronize()`** before timing.
  2. **`torch.cuda.Event(enable_timing=True)`**, which records hardware timestamps directly inside the GPU stream.

```mermaid
sequenceDiagram
    participant CPU as Host CPU (Python)
    participant Q as CUDA Stream FIFO
    participant GPU as GPU SMs (Tensor Cores)

    CPU->>Q: start_evt.record() (async)
    CPU->>Q: enqueue A @ B (~0.01–0.5 ms CPU time)
    Note over CPU: Naive perf_counter() stops HERE (WRONG!)
    CPU->>Q: end_evt.record() (async)
    Q->>GPU: Stamp GPU clock (t_start)
    Q->>GPU: Execute FP16 GEMM (~6.5 ms GPU time)
    CPU->>Q: torch.cuda.synchronize() (CPU blocks/waits)
    Q->>GPU: Stamp GPU clock (t_end)
    GPU-->>CPU: Queue drained -> CPU resumes & reads elapsed_time()
```

### Q&A & Key Learnings
- **Q: What is the warmup loop (`for _ in range(5): _ = A @ B; torch.cuda.synchronize()`)? Does it make following operations slower?**
  - **The exact opposite:** warmup makes the *timed* run **faster and accurate** (steady-state), by absorbing one-time startup penalties *before* the timer starts:
    1. **Lazy CUDA / cuBLAS init:** First `A @ B` creates the cuBLAS handle, allocates workspace scratchpad memory, and loads compiled SASS kernel binaries onto the GPU (can be 10–100× slower than steady state).
    2. **GPU DVFS / P-state clock ramp:** An idle GPU sits in a low-power state (~300 MHz). A few iterations wake the power controller up to full boost frequency (P0) — like letting a chip's PLL lock and caches warm before enabling performance counters.
    3. **Queue drain (`synchronize()`):** Without `synchronize()` after warmup, leftover warmup kernels would still be sitting in the GPU queue and bleed into the timed section (that's the only thing that would make the timed section look slower).
- **Q: What does `torch.cuda.synchronize()` do? Is it like a mutex lock?**
  - Yes, same "force the CPU to wait" intuition — more precisely, it's a **blocking barrier / thread `join()` / hardware fence** (rather than mutual exclusion). It pauses the CPU thread until every kernel and copy already queued on the GPU has completely finished.
- **Q: If the CPU moves to the next line before `A @ B` finishes, why doesn't `D = C + 1` right after it read garbage?**
  - Because both kernels go into the **same FIFO queue (the default CUDA stream)**. The GPU executes commands within a single stream **strictly in-order**, so `C + 1` will not start on the GPU until `A @ B` completes — even though the CPU enqueued both ahead of time.
  - You only need CPU-side synchronization when the **CPU itself** needs to read a result back (e.g., `loss.item()`, `.cpu()`, which sync implicitly) or stop a wall-clock timer.
  - **Training perf rule:** Avoid calling `synchronize()` or `loss.item()` every step inside hot training loops, because stalling the async pipeline leaves SMs idle.
- **Q: What is `time.perf_counter()`?**
  - Python's built-in **high-resolution, monotonic CPU stopwatch** (backed by OS/hardware counters like `CLOCK_MONOTONIC` / CPU TSC). It returns elapsed seconds as a float (with sub-microsecond resolution), never jumps backward if the system clock adjusts, and is the standard way to time **CPU** code (`(time.perf_counter() - t0) * 1e3` converts seconds → milliseconds).
  - **Why it fails for GPUs on its own:** It only reads the **CPU's clock**, so without `torch.cuda.synchronize()` it only times how long the CPU spent enqueueing the kernel (~0.01–0.05 ms). Even *with* `synchronize()`, it still includes host-side wakeup/driver jitter — which is why **`torch.cuda.Event(enable_timing=True)`** (GPU-side hardware timestamps inside the command stream) is preferred for clean kernel benchmarks.
- **Q: In Part 1, what's the actual difference between #1 (Naive) and #2 (Synced) — why does #2 call `synchronize()` at the beginning too?**
  - There are **two** differences, and the **ending** line order is the big one:
    - **In #1 (WRONG):** `naive_ms = (time.perf_counter() - t0) * 1e3` runs **before** `torch.cuda.synchronize()`. The stopwatch stops before the GPU computes anything! (The `synchronize()` on the line *after* is only cleanup so #1's matmul finishes before #2 starts.)
    - **In #2 (BETTER):** `torch.cuda.synchronize()` runs **before** `sync_ms = (time.perf_counter() - t0) * 1e3`, so the stopwatch doesn't stop until the GPU finishes `A @ B`.
  - **Why the leading `synchronize()` before `t0` in #2?** Defensive hygiene: if you drop that timing pattern anywhere in a script, syncing *before* `t0` guarantees no leftover GPU kernels from earlier code are still sitting in the queue when the stopwatch starts. (Here, #1's trailing sync already drained the queue, so the leading sync is just good standalone habit.)
- **Q: Why does measuring runtime / async execution even matter for AI Systems & Interconnect Architecture?**
  - It's not really about timing syntax — it's about the **host-to-device asynchronous pipeline**, which directly controls cluster efficiency:
    1. **False bottleneck attribution:** Without understanding async queues, profiling `all_reduce()` or a kernel with a CPU timer shows ~0.02 ms (launch time) while the actual 10+ ms NVLink/InfiniBand or HBM stall gets wrongly blamed on whichever later line triggers a sync (e.g., `loss.item()`).
    2. **Communication–compute overlap (Phases 2 & 3):** In FSDP / Tensor Parallelism, SMs compute Layer $N$ while NVLink/IB DMA engines run `All-Gather`/`Reduce-Scatter` for Layer $N+1$. That overlap *only* works if the CPU stays asynchronously ahead, feeding multiple CUDA streams. One accidental host sync (`loss.item()`, `.cpu()`, `cudaMalloc`, `.nonzero()`) drains the queues and creates **idle GPU/interconnect bubbles** that tank MFU across the whole cluster.
    3. **CUDA Events are a hardware dependency primitive, not just a timer:** In real distributed systems, `stream_B.wait_event(evt)` lets a compute stream wait on a PCIe/NVLink transfer directly on the GPU **without ever stalling the CPU**.
- **Q: What does `torch.cuda.Event` actually do?**
  - Physically, it's a tiny **hardware marker packet** inserted into a GPU's FIFO command queue (CUDA stream) when you call `evt.record()`.
  - `evt.record()` is **asynchronous** (the CPU doesn't wait). When the GPU reaches that marker in the FIFO — meaning every prior op in that stream has completed — the GPU trips the event (and records an on-chip GPU hardware clock timestamp if `enable_timing=True`).
  - **Two uses in AI systems:**
    1. **Clean GPU timing:** `start_evt.record()` → kernels → `end_evt.record()` → `synchronize()` → `start_evt.elapsed_time(end_evt)` measures `gpu_t_end - gpu_t_start` on-chip without CPU wakeup jitter.
    2. **Cross-stream hardware dependencies (no CPU stall):** `copy_done.record(copy_stream)` followed by `compute_stream.wait_event(copy_done)` tells the GPU scheduler to hold compute until the PCIe/NVLink transfer completes — like a hardware scoreboard between two queues, without blocking the CPU.

### Part 1 Measurements (Colab Tesla T4 — `4096×4096` FP16 GEMM)
| Metric | Measured | Hardware Interpretation |
| :--- | :--- | :--- |
| **Naive CPU timer (launch only)** | `0.5359 ms` | **~12.2× too fast** — only measured CPU/PyTorch/driver enqueue latency, not GPU compute |
| **Synced CPU timer** | `6.9154 ms` | Real GPU time + ~`0.37 ms` host-side `synchronize()` wakeup & dispatch jitter |
| **CUDA Event avg (20 runs)** | `6.5462 ms` | Clean on-chip GPU execution time |
| **Achieved FP16 GEMM Throughput** | **`21.00 TFLOPS`** | ~32% of 65 TFLOPS boost datasheet, but **~88% of base-clock peak (~23.9 TFLOPS at 585 MHz)** |

- **Key Silicon Takeaway (Why 21 TFLOPS vs. 65 TFLOPS Datasheet?):**
  - The T4's `65 TFLOPS` headline assumes all 40 SMs running at max boost (**1590 MHz**).
  - Under sustained `4096×4096` Tensor Core GEMMs, a **70 W low-profile card** immediately hits its power ceiling and DVFS-throttles clocks down near base clock (**585 MHz**, where peak is $65 \times \frac{585}{1590} \approx 23.9\text{ TFLOPS}$). Hitting **21 TFLOPS** means cuBLAS is actually driving the Tensor Cores near full efficiency for the power-throttled clock!

---

## Part 2: Coalesced vs. Uncoalesced Memory Access & Cache Mechanics

### 2.1 Hardware Units: SM, Warp, Sector & Cache Line
- **SM (Streaming Multiprocessor):** Replicated compute tile on the GPU die (**40 SMs** on Tesla T4; **132** on H100). Each Turing SM splits into 4 sub-partitions with **4 Warp Schedulers**, **64 FP32 CUDA Cores**, **64 INT32 ALUs**, **8 Tensor Cores**, **256 KB Register File** (enabling 0-cycle warp switching), **64 KB unified L1 / Shared Memory SRAM**, and **LSUs** (Load/Store Units).
  - *Software → Silicon:* `Thread` (1 lane) → `Warp` (32 threads on 1 scheduler) → `Thread Block` (pinned to 1 SM, sharing its 64 KB SRAM) → `Grid` (all 40 SMs).
- **Warp:** Fixed group of **32 threads** executed in lockstep (SIMT — 1 instruction fetch/decode across 32 ALU lanes). On a `float32` (4 B) load, all 32 lanes emit addresses on the same cycle: $32 \times 4\text{ B} = \mathbf{128\text{ B}}$.
- **Sector vs. Cache Line (Exact Terminology):**
  - **1 Sector ("box") = 32 bytes** (8 `float32`s or 16 `float16`s) — the **minimum physical GDDR6/HBM DRAM transfer burst**.
  - **1 Cache Line (1 cache entry) = 128 bytes = 4 Sectors** (`1 Tag` + `4 valid bits`, 1 bit per sector):
    ```text
    +-------------+----+----+----+----+---------------+---------------+-------+-------+
    |    1 Tag    | V0 | V1 | V2 | V3 | Sector 0 (32B)| Sector 1 (32B)| Sec 2 | Sec 3 |
    | (upper addr)|  1 |  0 |  0 |  0 | [valid data]  |    [empty]    |[empty]|[empty]|
    +-------------+----+----+----+----+---------------+---------------+-------+-------+
    ```
  - *Why sectored?* Keeps Tag SRAM area small (1 tag per 128 B instead of 4× tags/comparators) while letting a scattered miss fetch only **1 sector (32 B)** from DRAM instead of all 128 B.

### 2.2 Cache Geometry Refresher (Tag, Index, Offset & Associativity)
Every physical address slices into three fields:
```text
[    TAG (upper bits)    |    INDEX (selects Set)    |  OFFSET (7 bits = 0..127 B)  ]
```
- **Cache Hit** requires **both `Index` AND `Tag`** to match.
- **Same `Index` + Different `Tag` = Conflict MISS (collision/thrashing)** — two different VRAM addresses fighting for the same set!

| Placement Policy | Allowed Slots | Tag Comparators | Conflict Misses | Typical Use |
| :--- | :--- | :--- | :--- | :--- |
| **Direct-Mapped** (1-way) | 1 exact slot (`Index`) | 1 (cheapest) | High (power-of-2 thrashing) | Tiny embedded caches |
| **$N$-Way Set-Associative** | Any of **$N$ ways** inside 1 `Set` | $N$ in parallel (e.g., 16) | Low (absorbs up to $N$ collisions/set) | Real **CPU & GPU L1/L2** |
| **Fully Associative** | Any slot anywhere (0 `Index` bits) | All slots in parallel (CAM) | Zero | Tiny tables only (**TLBs**) |

```text
Same 8-Slot Cache Under All Three Placement Policies:
Direct-Mapped (8 sets x 1 way):     [0] [1] [2] [3] [4] [5] [6] [7]     <- 1 fixed slot per address
4-Way Set-Associative (2 sets x 4): [ Set 0: 4 ways ] [ Set 1: 4 ways ] <- pick set, sit in any of 4 ways
Fully Associative (1 set x 8 ways): [      Any of all 8 slots (CAM)   ] <- anywhere, expensive comparators
```

- **Exact Geometry Formulas** *(uses **Index** bits, not Tag bits)*:
  $$\text{Cache Size} = 2^{\text{index\_bits}} \times \text{Ways} \times 2^{\text{offset\_bits}} \implies \text{Ways} = \frac{\text{Cache Size}}{2^{\text{index\_bits}} \times \text{Line Size}}$$
  $$\text{tag\_bits} = \text{address\_bits} - \text{index\_bits} - \text{offset\_bits}$$
  - *Concrete check (T4 4 MB L2, 128 B lines, 16-way, 48-bit addr):* `32,768` lines ÷ `16` ways = `2,048` sets → `index_bits = 11`, `offset_bits = 7`, `tag_bits = 48 - 11 - 7 = 30`.

### 2.3 Part 2 Code Notes & Colab Tesla T4 Measurements (`8192×8192` FP32, 256 MiB, Peak = 320 GB/s)
- **PyTorch Layout Mechanics:**
  - `X_T = X.t()` is a zero-copy $O(1)$ metadata swap (verified identical `data_ptr = 134009052987392`, strides `(8192, 1)` → `(1, 8192)`).
  - **Element vs. Byte Stride Gotcha:** PyTorch `.stride()` is in **elements** (NumPy `.strides` is in bytes). Here `stride = 8192` FP32s = **$8192 \times 4\text{ B} = \mathbf{32{,}768\text{ B (32 KB)}}$** between rows!
  - `X_T.contiguous()` is a free no-op if already contiguous; otherwise it **allocates a brand-new 256 MB VRAM buffer** and launches a transpose-copy kernel moving **`2×` tensor bytes** (512 MB read + write). Calling `.t()`/`.permute()` only *defers* this cost until `.view()`, a custom kernel, or an **NCCL collective (Phase 3)** demands contiguous memory.
  - **Bandwidth Formula:** $\text{GB/s} = \frac{\text{bytes moved}}{\text{ms} \times 10^{-3}} \div 10^{9}$ (uses decimal `1e9` to match datasheet GB/s; `1×` bytes for `.sum()`, `2×` for `.clone()`/`.contiguous()`).

| Operation | Time | Effective BW | % of 320 GB/s Peak | Hardware Behavior |
| :--- | :--- | :--- | :--- | :--- |
| `X.sum(dim=1)` (row sum) | `0.993 ms` | **`270.4 GB/s`** | **84.5%** | Pure coalesced read — hits practical GDDR6 roofline |
| `X.sum(dim=0)` (col sum) | `1.028 ms` | **`261.2 GB/s`** | **81.6%** | Still coalesced! `T0..T31` read adjacent columns `X[r, 0..31]` each cycle |
| `X.clone()` (contig copy) | `2.218 ms` | **`242.1 GB/s`** | **75.7%** | Coalesced read + write (512 MB); slight drop from DRAM R/W turnaround |
| `X_T.contiguous()` (transpose) | `5.228 ms` | **`102.7 GB/s`** | **32.1%** | **2.36× slower than `clone()`** — strided access + L2 evictions / set conflicts |

### 2.4 Key Confusions Sorted Out ("Aha!" Checkpoints)

1. **Why was `sum(dim=0)` (`1.03 ms`) just as fast as `sum(dim=1)` (`0.99 ms`)? (CPU vs. GPU Mental Switch)**
   - *Naive CPU intuition:* 1 thread reads `X[0,0]`, wastes the other 31 floats in the cache line, and jumps 32 KB to `X[1,0]`.
   - *GPU Warp reality:* PyTorch maps Threads `T0..T31` to **32 adjacent columns** (`Col 0..31`). All 32 floats in Row 0 are eaten in 1 gulp, then all 32 threads jump to Row 1 together (each thread accumulates its column sum in a 1-cycle register):
   ```text
   CPU (1 thread):                           GPU Warp (32 threads in lockstep):
   Row 0: [X[0,0] | ...31 floats WASTED...]  Row 0: [T0:X[0,0] T1:X[0,1] ... T31:X[0,31]] -> 100% USED (4 sectors)
             | (jump 32 KB)                            |         |             | (all 32 jump together!)
   Row 1: [X[1,0] | ...31 floats WASTED...]  Row 1: [T0:X[1,0] T1:X[1,1] ... T31:X[1,31]] -> 100% USED (4 sectors)
   ```

2. **Why is worst-case uncoalesced FP32 `8×` slower (not `32×`), and why doesn't a 32 KB jump exceed `8×`?**
   - Count **32-byte sectors** (8 floats each — the smallest DRAM burst):
   ```text
   COALESCED (32 floats side-by-side -> 4 sectors = 128 B shipped, 100% used):
     Sec 0: [f0  f1  f2  f3  f4  f5  f6  f7 ]  (8/8 used)
     Sec 1: [f8  f9  f10 f11 f12 f13 f14 f15]  (8/8 used)
     Sec 2: [f16 f17 f18 f19 f20 f21 f22 f23]  (8/8 used)
     Sec 3: [f24 f25 f26 f27 f28 f29 f30 f31]  (8/8 used)

   STRIDED >= 32 B (32 scattered floats -> 32 sectors = 1,024 B shipped -> 32/4 = 8x traffic!):
     Sec 0  (Row 0):  [X[0,0]  | . . . . . . .]  (1/8 used, 7 passengers in L2)
     Sec 1  (Row 1):  [X[1,0]  | . . . . . . .]  (1/8 used, 7 passengers in L2)
     ...
     Sec 31 (Row 31): [X[31,0] | . . . . . . .]  (1/8 used, 7 passengers in L2)
   ```
   - Hardware does **not** fetch the empty gap between threads — once stride ≥ 32 B, every thread is already in its own sector (max 32 sectors = **`8×`** for FP32, **`16×`** FP16, **`32×`** INT8).
   - Across the entire 256 MB matrix (~8.4M sectors): both cases visit every sector, but **contiguous** ships each sector **1×** (`268 MB`), while worst-case **uncoalesced** can re-ship each sector **up to 8×** (`2.15 GB`, 1 float per column `Col 0..7`).

3. **How can a 256 MB matrix get L2 hits in a 4 MB L2, and why did `X_T.contiguous()` see `2.36×` instead of `8×`?**
   - **Address span ≠ L2 bytes occupied:** Empty 32 KB gaps are **not** loaded into L2 — only **32 sectors = `1 KB`** enter L2!
   - **Not speculative prefetching:** Those extra 7 floats (`X[0,1..7]`) arrive simply because 32 B is the minimum DRAM burst.
   - **L2 Survival vs. Eviction Timeline (`Sector 0 = [X[0,0] | X[0,1..7]]`):**
   ```mermaid
   sequenceDiagram
       participant W0 as Warp 0 (Col 0)
       participant SM as Other 39 SMs
       participant L2 as 4 MB Shared L2 Cache
       participant DRAM as GDDR6 (320 GB/s)
       participant W1 as Warp 1 (Col 1)

       W0->>L2: t=0: Read X[0,0] (Miss!)
       DRAM->>L2: Ship 32B Sector 0 [X[0,0], X[0,1]..X[0,7]]
       L2-->>W0: Return X[0,0] (7 other floats stay in L2)
       SM->>L2: t=1: Flood 4 MB L2 with other matrix sectors
       alt Sector 0 survives in L2 (Lucky!)
           W1->>L2: t=2: Read X[0,1] -> L2 HIT! (0 DRAM traffic)
       else Sector 0 evicted from L2 (Unlucky!)
           W1->>L2: t=2: Read X[0,1] -> L2 MISS!
           DRAM->>L2: Re-ship exact same Sector 0 (up to 8x total!)
       end
   ```
   - *Contiguous never gambles on L2:* at `t=0`, Warp 0 consumes **all 8 floats immediately**, so instant L2 eviction causes zero extra DRAM trips. Partial L2 survival is what softened `X_T.contiguous()` from `8×` down to **`2.36×`**.

4. **The Full Stride Spectrum (Why stride magnitude ≥ 32 B still matters as a 2nd-order effect):**
   - **Stride = 4 B (contiguous):** 4 sectors, 0 L2 gamble, full channel spread → **Best** (`242–270 GB/s`).
   - **Stride = 32 B – 1 KB (inside `Index` bits):** 32 sectors on initial cold miss (missing both L1 and L2 out to GDDR6), **but** spreads evenly across L2 sets & all 8 GDDR6 channels + tiny working set stays hot in L2 for reuse → **Middle**.
   - **Stride = 32 KB power-of-2 (`0x8000 = 2^15`, above `Index` bits):** 32 sectors **+** L2 eviction **+** **power-of-2 bit collision**:
     ```text
     T0:  0x00000 -> Tag 0x00 | lower 15 bits = 000...000 -> Same L2 Set 0 & DRAM Channel 0
     T1:  0x08000 -> Tag 0x01 | lower 15 bits = 000...000 -> Same L2 Set 0 & DRAM Channel 0 (CONFLICT!)
     ...
     T31: 0xF8000 -> Tag 0x1F | lower 15 bits = 000...000 -> 32 tags fighting for 16 ways!
     ```
     → **Worst** (`2.36×` slower in PyTorch; **`8–15×`+**, up to `30×` in pathological raw CUDA kernels). *(Modern DRAM controllers partially mitigate channel camping with XOR address hashing, whereas **32-bank Shared Memory SRAM** in Month 3 has no hash — transpose kernels fix both global coalescing & SRAM bank conflicts using a `32×33` padded Shared Memory tile!)*

### 2.5 How AI Systems Engineers Avoid This Problem
1. **Don't materialize `.contiguous()` if the kernel supports strides:** Operations like `x @ W.t()` or `Q @ K.t()` pass a `transB=True` flag straight into cuBLAS — no transpose copy needed!
2. **Stage transposes in on-chip Shared Memory SRAM (Month 3):** Load a `32×32` tile with **coalesced** global reads into fast SM Shared Memory (padded to `32×33` to avoid 32-bank SRAM conflicts), transpose on-chip (~20 cycles), and write back to VRAM with **coalesced** global writes.
3. **Map warp threads `T0..T31` to the stride-1 dimension:** Like PyTorch's `sum(dim=0)` kernel, always align adjacent warp lanes with adjacent memory addresses so every 32 B sector is 100% consumed on arrival.
4. **Fuse ops & keep NCCL-friendly layouts:** Avoid unnecessary `.permute().contiguous()` round-trips (each burns `+1×` VRAM + `2×` bus traffic); use `torch.compile` / Triton fusion and keep tensors contiguous before **NCCL collectives (Phase 3)**.

---

## Part 3: PyTorch CUDA Caching Allocator (`allocated` vs. `reserved`)

### Core Systems Mechanics
```mermaid
flowchart LR
    Py["Python Tensor (e.g., t1 = torch.empty(...))"] -->|"~microseconds (no GPU sync)"| Alloc["PyTorch CUDACachingAllocator (User-Space Pool)"]
    Alloc -->|"Only on cache miss: slow cudaMalloc() + sync"| Driver["NVIDIA CUDA Driver + GPU MMU / Page Tables"]
    Driver --> VRAM["Physical GPU VRAM (GDDR6 / HBM)"]
```

### Q&A & Key Learnings
- **Q: What is `malloc` (and `cudaMalloc`) used for?**
  - **`malloc(size)`** ("memory allocate") is the low-level C/C++ call that asks the OS for `size` bytes of unused **CPU RAM** and returns a pointer to it (`free(ptr)` returns it).
  - **`cudaMalloc(size)` / `cudaFree(ptr)`** is the GPU equivalent: it asks the **NVIDIA driver** to allocate raw **GPU VRAM** and update the GPU's MMU page tables.
  - **Why PyTorch avoids calling `cudaMalloc`/`cudaFree` per tensor:** A single training step creates and destroys thousands of temporary tensors. Every `cudaMalloc`/`cudaFree` is a slow driver call **and triggers an implicit device-wide sync** that stalls all running GPU streams!
  - **PyTorch's solution (`CUDACachingAllocator`):** Requests large segments from the driver once (**`memory_reserved`** — what `nvidia-smi` reports), hands out sub-blocks to tensors in microseconds (**`memory_allocated`**), and on `del t` puts blocks back into its **internal free pool** instead of calling `cudaFree`. Only `torch.cuda.empty_cache()` (or OOM retry pressure) releases unused segments back to the driver.
- **Q: So the Caching Allocator asks the OS/driver for big chunks once so PyTorch can manage VRAM itself and bypass the driver?**
  - **100% nailed it!** Analogy: rent the whole warehouse (`memory_reserved`) from the landlord (CUDA driver) once, then manage shelves (`memory_allocated`) yourself in microseconds.
  - **3 real-world AI systems consequences:**
    1. **`nvidia-smi` shows `reserved`, not `allocated`:** Seeing VRAM stay high after `del t` is *not* a memory leak — PyTorch is just holding free cached blocks for instant reuse.
    2. **Don't call `torch.cuda.empty_cache()` inside training loops:** It hands segments back to the driver (`cudaFree` + GPU sync), forcing the very next step to pay slow `cudaMalloc` + sync again (tanking throughput in FSDP / Phase 2!).
    3. **Fragmentation (`num_alloc_retries > 0`):** Mixing wildly varying tensor sizes (e.g., variable sequence lengths) can Swiss-cheese the pool so a large allocation fails even when total free memory looks sufficient — triggering a cache-flush stall (`num_alloc_retries`) or OOM. *(Fix in modern PyTorch: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.)*

### Part 3 Measurements (Colab Tesla T4)
| Step | `allocated` | `reserved` | What Happened |
| :--- | :--- | :--- | :--- |
| `0. Initial clean state` | `104.1 MB` | `116.0 MB` | Part 1 globals (`A, B, C` = `96 MB` + cuBLAS workspace) still alive in notebook |
| `1. After t1 (256 MB)` | `360.1 MB` | `372.0 MB` | `+256 MB` slab requested from CUDA driver (`cudaMalloc`) |
| `2. After t2 (256 MB)` | `616.1 MB` | `628.0 MB` | `+256 MB` slab requested from CUDA driver |
| `3. After del t1, t2` | **`104.1 MB`** | **`628.0 MB`** | **Warehouse stays open:** `-512 MB` allocated, `0 MB` returned to driver |
| `4. Re-allocated t3` | `360.1 MB` | `628.0 MB` | **Fast cache hit:** `reserved` unchanged — microseconds, zero `cudaMalloc`/sync |
| `5. empty_cache()` | `104.1 MB` | `116.0 MB` | Unused `512 MB` segments finally released via `cudaFree` |

- **Counters:** Peak allocated = `616.1 MB`, Peak reserved = `628.0 MB`, `num_alloc_retries = 0`, `num_ooms = 0`.

---

## Part 4: CUDA Streams & Overlapping PCIe DMA with Compute

### Core Interconnect Mechanics
```mermaid
flowchart LR
    subgraph A["Pageable Host RAM (Default — Slow 2-Step Detour)"]
        P1["Pageable RAM (OS can move/swap 4 KB pages)"] -->|"1. Blocking CPU memcpy"| Stg["Temp Pinned Staging Buffer"] -->|"2. PCIe DMA"| V1["GPU VRAM"]
    end
    subgraph B["Pinned / Page-Locked Host RAM (pin_memory=True — Direct DMA)"]
        P2["Pinned RAM (Locked physical 4 KB pages)"] -->|"Direct Async PCIe DMA (Copy Engine — CPU Free!)"| V2["GPU VRAM"]
    end
```

### Q&A & Key Learnings
- **Q: What is page-locked (pinned) host memory vs. non-locked (pageable) host memory?**
  - **Pageable (default, NOT locked):** The OS virtual-memory manager can relocate those 4 KB pages in physical RAM or swap them to disk at any time. Because the GPU's **PCIe DMA Copy Engine** reads raw physical DRAM addresses directly, it **cannot** safely pull from pageable memory. Instead, CUDA must first do a **blocking CPU `memcpy`** into a hidden temporary pinned staging buffer, *then* run PCIe DMA (2 steps, slower, blocks async overlap).
  - **Page-locked / Pinned (`pin_memory=True`):** Tells the OS: *"Lock these 4 KB pages at fixed physical RAM addresses — never move or swap them."* Now the GPU's Copy Engine pulls bytes **directly over PCIe** in 1 step with zero CPU copy:
    1. **Faster raw PCIe H2D transfer** even on a single stream (**A → B**).
    2. **Enables true `non_blocking=True` overlap:** The CPU enqueues H2D DMA on Stream 1 while the SMs run `x_gpu @ W` on Stream 0 simultaneously (**B → C**).
  - **Tradeoff (why not pin everything?):** Pinning shrinks the OS's pool of movable/swappable RAM — over-pinning starves the host OS. Pin only active transfer buffers (e.g., `DataLoader(..., pin_memory=True)`).
- **Q: Is physical RAM location only visible to the OS, not PCIe? Where does the temporary pinned staging buffer live?**
  - **Staging buffer location:** Inside **Host CPU DRAM** (a small pre-pinned pool owned by the NVIDIA CUDA driver), causing an extra Host→Host `memcpy` for pageable tensors.
  - **Virtual vs. Physical addresses:** Python/processes see **Virtual Addresses**; the **OS kernel** owns the **Page Table** mapping `Virtual → Physical` 4 KB pages. The GPU's PCIe DMA engine reads **Physical (Bus) Addresses** directly and cannot handle a CPU page fault if the OS moves or swaps a page mid-transfer. Calling `pin_memory=True` tells the OS to lock those physical frames and hand their fixed physical address list to the CUDA driver → PCIe DMA engine.
- **Q: How does `run_pinned_multistream()` overlap PCIe DMA with SM compute?**
  - **Key CUDA rule:** Within *one* stream, ops execute strictly **in-order** (`Copy i` finishes before `GEMM i` starts). Across *different* streams, independent hardware engines (**PCIe Copy Engine** + **SM Compute Engine**) execute **simultaneously**!
  - `s = streams[i % 2]` ping-pongs even chunks (`0, 2, 4, 6`) onto Stream 0 and odd chunks (`1, 3, 5, 7`) onto Stream 1. Because `non_blocking=True` returns immediately, the CPU enqueues all 8 chunks across both FIFOs in microseconds, letting the GPU pipeline them:
  ```text
  1 STREAM (Serial — Baseline B):
    PCIe Copy Engine:  [Copy 0]         [Copy 1]         [Copy 2]         ...
    SM Compute Engine:         [GEMM 0]         [GEMM 1]         [GEMM 2] ...

  2 STREAMS (Ping-Pong Overlap — Optimized C):
    PCIe Copy Engine:  [Copy 0][Copy 1][Copy 2][Copy 3]...
    SM Compute Engine:         [GEMM 0][GEMM 1][GEMM 2][GEMM 3]...
                               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                               Copy(i+1) overlaps with GEMM(i)!
  ```
  - `torch.cuda.synchronize()` at the end waits for both streams to drain before returning `outs`. *(Same double-buffering pattern used in Phase 2/3 FSDP to overlap NVLink/IB `All-Gather` with Transformer layer compute!)*
- **Q: What exactly is a CUDA Stream, and why `torch.cuda.Stream(...)` (capital `S`) vs. `with torch.cuda.stream(s):` (lowercase `s`)?**
  - **Hardware:** A CUDA Stream is an independent **FIFO command queue** from CPU to GPU. Two streams = two parallel queues feeding the GPU's scheduler (so Copy Engine can pull from Queue 1 while SMs execute Queue 0).
  - **`torch.cuda.Stream(...)` (Capital `S`):** Class constructor that **creates** a new FIFO queue object (`streams = [fifo_0, fifo_1]`).
  - **`with torch.cuda.stream(s):` (Lowercase `s`):** Context manager (like a **routing mux**) that temporarily directs all indented PyTorch ops into FIFO `s`, then switches back automatically when the `with` block exits.
- **Q: What happens if two adjacent chunks pushed to different streams have a data dependency?**
  - **Without synchronization → RAW (Read-After-Write) Data Race / Silent Corruption!** Different CUDA streams have **no** ordering guarantee; Stream 1 can read Stream 0's output before Stream 0 finishes writing it. *(In Part 4's benchmark, the 8 chunks are independent and only share read-only `W`, so there's no hazard.)*
  - **The right fix (GPU-side hardware scoreboard, ZERO CPU stall):** Use `torch.cuda.Event` (`ready.record(stream_0)` → `stream_1.wait_event(ready)`):
    - Independent work on Stream 1 (like `x1.to(device)`) **still overlaps** with Stream 0's `y0 = x0 @ W`.
    - Stream 1 pauses *on the GPU* right before reading `y0` until Stream 0 trips `ready`, without ever blocking the CPU.
    - *(PyTorch Caching Allocator safety tip: if a tensor allocated on Stream 0 is read on Stream 1 and then freed in Python, call `y0.record_stream(stream_1)` so the allocator doesn't recycle `y0`'s VRAM before Stream 1 finishes reading it!)*

### Part 4 Measurements (Colab Tesla T4 — PCIe Gen3 x16, 8 × 8 MiB FP16 chunks = 64 MiB)
| Mode | Measured Time | Speedup vs. A | Step-over-Step Speedup | Hardware Meaning |
| :--- | :--- | :--- | :--- | :--- |
| **A. Pageable + Serial (1 stream)** | `20.36 ms` | `1.00×` | — | Pays ~`9.9 ms` blocking CPU-to-staging copy + serial PCIe + serial SM compute |
| **B. Pinned + Serial (1 stream)** | `10.48 ms` | **`1.94×`** | **`1.94×` (A → B)** | Pure `pin_memory=True` win: eliminates CPU staging copy (~`5 ms` PCIe + ~`5.5 ms` compute serially) |
| **C. Pinned + 2 CUDA Streams** | **`6.29 ms`** | **`3.24×`** | **`1.67×` (B → C)** | Pure engine-overlap win: hides ~`5 ms` PCIe DMA almost completely behind SM Tensor Core compute! |

- **Roofline Sanity Check:**
  - Total FLOPs across 8 × `(2048×2048)` FP16 GEMMs = `137.4 GFLOPs` (identical to Part 1's single `4096×4096` GEMM → ~`5.5 ms` pure SM compute).
  - Serial pinned time (`10.48 ms`) − compute (`~5.5 ms`) ≈ **`5.0 ms` pure PCIe H2D** for `67.1 MB` → **`~13.4 GB/s`** (saturating PCIe Gen3 x16!).
  - Ideal overlap floor = $\max(T_{\text{PCIe}}, T_{\text{compute}}) + \text{1-chunk fill/drain} \approx 5.5 + 0.7 \approx \mathbf{6.2\text{ ms}}$ — matching the measured **`6.29 ms`** almost to the tenth of a millisecond!

---

## Part 5: `torch.profiler` & Perfetto Timeline Trace (`MiniTransformerBlock`, `d_model=1024`, `B=16`, `S=256`, FP16)

### Measured Profiler Highlights (Colab Tesla T4)
- **Totals:** `Self CPU time total = 46.279 ms` vs. **`Self CUDA time total = 27.593 ms`**
- **Top GPU Time Consumers:**
  - `aten::mm`: `12.081 ms` (**43.78%** of GPU time, 9 calls, `104.00 MB`)
  - `aten::addmm`: `4.078 ms` (**14.78%** of GPU time, 3 calls, `48.00 MB`)
  - `aten::copy_`: `2.553 ms` (**9.25%** of GPU time, 17 calls)
  - Backward ops (`AddmmBackward0` `8.325 ms` + `MmBackward0` `2.659 ms` + `ScaledDotProductBackward` `2.294 ms`) dominate compute (~2× forward because each Linear backward runs **2 GEMMs**: `dX = dY @ W^T` and `dW = X^T @ dY`).
- **Top GPU Memory Allocations:**
  - `aten::empty`: `280.33 MB` across 37 calls in **`8.8 µs` avg CPU time** (`0 µs` GPU time) — live proof of Part 3's Caching Allocator!
  - `aten::gelu` (`32.00 MB`) & `aten::gelu_backward` (`32.00 MB`): MLP `4×` expansion (`16 × 256 × 4096 × 2 B = 32 MiB`) held from forward until backward.
  - Negative `Self CUDA Mem` on backward (`AddmmBackward0: -88.00 MB`, `ScaledDotProductBackward: -40.13 MB`, `MmBackward0: -32.00 MB`): saved forward activations being **freed** as each backward node completes.

### Forensic Hardware Decoding (Connecting Parts 0–4 Live!)
1. **Decoding the Actual cuBLAS Tensor Core Kernel Name:**
   `turing_fp16_s1688gemm_fp16_128x128_ldg8_f2f_nn` (`3.649 ms`, 3 calls):
   - `turing`: Tesla T4 (`SM 7.5`) architecture
   - `s1688gemm`: **Tensor Core MMA** (`16×8×8` FP16 tile with FP32 accumulate `s`)
   - `128x128`: **Shared Memory SRAM tile** size
   - `ldg8`: vectorized **128-bit (`8 × FP16 = 16 B`) coalesced global loads** per thread
   - `nn`: No-transpose × No-transpose inputs
2. **Perfetto Visual Timeline Findings (Why You Always Open the Trace!):**
   - **Giant `cudaDeviceSynchronize` bar (~`25.5 ms → 41 ms` = `~15.5 ms`):** Live visual proof of Part 1's async queue! The CPU finished enqueuing all of `forward`, `backward`, and `optimizer_step` by `~25.5 ms`, then sat blocked inside `cudaDeviceSynchronize` for `~15.5 ms` waiting for the GPU stream (yellow track at bottom, active continuously `~9 ms → 41 ms`) to finish chewing through the queued kernels.
   - **Important lesson:** In the text summary table, `Self CPU (46.3 ms) > Self CUDA (27.6 ms)` initially looked purely CPU-bound, but Perfetto showed ~`15.5 ms` of that CPU time was just our explicit `torch.cuda.synchronize()` barrier waiting on the GPU, plus ~`7 ms` of CPU/Colab vCPU jitter inside the first `aten::layer_norm` dispatch!
   - **Dedicated C++ Autograd Worker Thread (`thread 1468`):** While `thread 1221` (main Python thread) waits inside `backward`, PyTorch's C++ autograd engine dispatches all backward ops (`MeanBackward`, `ScaledDotProductBackward`, `AddmmBackward`) from a separate worker thread (`thread 1468`).
3. **Why Non-GEMM Ops Matter:** `aten::mm` + `aten::addmm` account for ~**58.6%** of GPU time (Tensor Cores), while the remaining **~41%** is CUDA-core / memory-bandwidth work (`aten::copy_` 9.25%, `gelu`, `LayerNorm`, `Softmax`, `AdamW`).

---

## Part 6: Systems Architecture Reflection Log (Colab Tesla T4 Summary)

1. **Async Launch Overhead (Part 1):** The naive CPU timer (`0.5359 ms`) was **12.2× faster** than the true `torch.cuda.Event` GPU time (`6.5462 ms`). Achieved FP16 GEMM throughput was **`21.00 TFLOPS`** (~32% of T4's 65 TFLOPS boost peak, but **~88% of base-clock peak ~23.9 TFLOPS at 585 MHz** due to T4's 70 W low-profile power cap).
2. **Memory Wall & Coalescing (Part 2):** `X.sum(dim=1)` hit **`270.4 GB/s`** (**84.5%** of T4's 320 GB/s GDDR6 peak), `X.sum(dim=0)` stayed fast at **`261.2 GB/s`** (warp threads `T0..T31` read adjacent columns coalesced), `X.clone()` hit **`242.1 GB/s`** (75.7%), while `X_T.contiguous()` dropped **2.36×** to **`102.7 GB/s`** (32.1%) due to uncoalesced 32-byte sector traffic, L2 evictions, and power-of-2 set/channel conflicts.
3. **Caching Allocator (Part 3):** `memory_reserved` stayed at `628.0 MB` after `del t1, t2` (`allocated` dropped `616.1 → 104.1 MB`) because PyTorch returns freed blocks to its user-space pool rather than calling synchronizing `cudaFree`. Calling `torch.cuda.empty_cache()` every step in Phase 2 FSDP triggers `cudaFree` + full device sync, stalling all streams and forcing slow `cudaMalloc` + sync on the very next step.
4. **Streams, PCIe Overlap & Profiler (Parts 4–5):** Pinning host RAM alone gave **`1.94×`** (`20.36 → 10.48 ms`, removing ~9.9 ms CPU staging copy and saturating PCIe Gen3 x16 at ~13.4 GB/s), and adding 2 CUDA Streams gave another **`1.67×`** (`10.48 → 6.29 ms`, **`3.24×` total** — hiding ~5 ms PCIe DMA almost completely behind ~5.5 ms SM compute). In Part 5, **backward GEMMs** (`AddmmBackward0` + `MmBackward0` + `SDPA Backward`) dominated GPU time, while `Self CPU (46.3 ms) > Self CUDA (27.6 ms)` revealed CPU dispatch overhead on a tiny 1-block model.

