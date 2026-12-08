# Phase 1, Session 1: Tensor Memory Layouts, Strides & CUDA Memory Management

## 1. Hardware Intuition Bridge: The 1D Reality of Physical Memory

To a silicon hardware engineer, memory (whether HBM3 on an H100 or LPDDR5 on a mobile SoC) is fundamentally a **flat, 1D contiguous array of byte addresses** ($0\text{x}0000 \dots 0\text{x}FFFF$). 

There is no physical hardware concept of a "3D matrix" or "4D transformer activation tensor." Multi-dimensional tensors are purely **software abstractions** mapped onto 1D linear physical memory buffers.

```
Logical Tensor View (2D: 3x3 Matrix)
+---+---+---+
| A | B | C |
+---+---+---+
| D | E | F |
+---+---+---+
| G | H | I |
+---+---+---+

Physical HBM Allocation (1D Linear Buffer)
+---+---+---+---+---+---+---+---+---+
| A | B | C | D | E | F | G | H | I |  <-- Memory Address Offset 0 to 8
+---+---+---+---+---+---+---+---+---+
```

---

## 2. PyTorch Tensor Internals: `Storage` vs. `Tensor` Metadata

In PyTorch C++ (`c10::TensorImpl`), every tensor consists of two distinct components:

1. **`c10::Storage` (The Payload):** A pointer to the raw, 1D contiguous block of allocated memory on the GPU (HBM). It holds the raw bytes and knows the total byte size and the device allocator.
2. **`c10::TensorImpl` (The Metadata):** A small wrapper struct that defines how to interpret those raw bytes into a multi-dimensional array. It stores:
   * **Data Type (`dtype`):** e.g., `float32` (4 bytes), `bfloat16` (2 bytes), `int8` (1 byte).
   * **Offset:** The starting index in the `Storage` block.
   * **Shape (`size`):** A vector defining dimensions $(d_0, d_1, \dots, d_{k-1})$.
   * **Strides (`stride`):** A vector defining how many *elements* in 1D storage you must jump to move 1 step forward in dimension $i$.

---

## 3. Mathematical Mechanics of Strides

For a row-major (C-style contiguous) tensor with shape $(S_0, S_1, S_2)$, the 1D physical offset of element index $(i, j, k)$ is computed as:

$$\text{1D Memory Index} = \text{Offset} + (i \times \text{Stride}_0) + (j \times \text{Stride}_1) + (k \times \text{Stride}_2)$$

For a standard C-contiguous tensor, the strides are calculated backwards from the last dimension:

$$\text{Stride}_d = \prod_{m=d+1}^{K-1} \text{Shape}_m \quad \text{with } \text{Stride}_{K-1} = 1$$

### Example:
Consider a tensor with shape `(3, 4, 5)`:
* $\text{Stride}_2 = 1$
* $\text{Stride}_1 = 5$
* $\text{Stride}_0 = 4 \times 5 = 20$
* Stride tuple: `(20, 5, 1)`

To access element `(1, 2, 3)`:
$$\text{Index} = (1 \times 20) + (2 \times 5) + (3 \times 1) = 20 + 10 + 3 = 33 \text{ in 1D Storage}$$

---

## 4. Zero-Copy Pointer Arithmetic: Views vs. Copies

Because PyTorch separates metadata from storage, operations like **transpose**, **permute**, **narrowing/slicing**, and **unsqueezing** are **$O(1)$ Metadata Manipulation operations**:

* They **do not allocate new GPU memory**.
* They **do not perform any memory copy** across the PCIe/NVLink or HBM bus.
* They simply adjust the `shape`, `stride`, or `offset` fields in the `TensorImpl` metadata, pointing back to the **exact same physical `Storage` pointer**.

### The Transpose Operation ($O(1)$ Metadata Swap)
When you transpose a 2D matrix of shape `(3, 4)` and stride `(4, 1)`:
* The transposed tensor gets shape `(4, 3)` and stride `(1, 4)`.
* No data moves in HBM.

```python
import torch

# 1. Allocate 2D Tensor in GPU memory
X = torch.arange(12, dtype=torch.float32).reshape(3, 4).cuda()
print(f"X shape: {X.shape}, strides: {X.stride()}, contiguous: {X.is_contiguous()}")
# Output: X shape: torch.Size([3, 4]), strides: (4, 1), contiguous: True

# 2. Transpose (View operation)
X_T = X.t()
print(f"X_T shape: {X_T.shape}, strides: {X_T.stride()}, contiguous: {X_T.is_contiguous()}")
# Output: X_T shape: torch.Size([4, 3]), strides: (1, 4), contiguous: False

# 3. Both share the exact same physical storage address!
print(f"X storage address:   {X.untyped_storage().data_ptr()}")
print(f"X_T storage address: {X_T.untyped_storage().data_ptr()}")
```

---

## 5. Physical Hardware Impact: Non-Contiguous Tensors & Memory Coalescing

Why does non-contiguity matter to a GPU Hardware Architect?

### GPU Memory Coalescing & HBM Transaction Granularity
* High Bandwidth Memory (HBM) on GPUs accesses memory in fixed-size transaction bursts (typically **128 bytes** per memory request).
* A GPU **Warp** (32 threads executing SIMD/SIMT instructions) executes global memory load/store instructions (`LDG`/`STG`).
* **Coalesced Access (Contiguous Tensor):** If Thread 0 through 31 request adjacent memory addresses (e.g., contiguous float32 elements $0 \dots 31$), the memory controller fulfills all 32 requests in **one single 128-byte HBM transaction line**. Memory bandwidth utilization = **100%**.
* **Uncoalesced Access (Non-Contiguous Tensor):** If a tensor is non-contiguous (e.g., transposed strided access), adjacent threads in a warp request addresses spaced far apart in 1D memory space. The GPU memory controller must issue **multiple separate 128-byte transactions** to fetch tiny fragments of data, wasting HBM bus bandwidth.

```
Coalesced Access (Contiguous):
Thread 0   Thread 1   Thread 2   Thread 3
   |          |          |          |
   v          v          v          v
[Byte 0..3][Byte 4..7][Byte 8..11][Byte 12..15]
===============================================
==> 1 Single 128-Byte HBM Transaction (High Bandwidth Efficiency)

Uncoalesced Access (Non-Contiguous Strided):
Thread 0               Thread 1               Thread 2
   |                      |                      |
   v                      v                      v
[Byte 0..3] ... [Byte 128..131] ... [Byte 256..259]
===============================================
==> 3 Separate 128-Byte HBM Transactions (Massive Bandwidth Waste)
```

---

## 6. Resolving Non-Contiguity: `.contiguous()`

When an operation requires sequential memory access (like `.view()` or specific custom CUDA kernels), PyTorch throws an error on non-contiguous tensors:
`RuntimeError: view size is not compatible with input tensor's size and stride...`

Calling `.contiguous()` forces PyTorch to:
1. Allocate a **new `Storage` block** in HBM.
2. Launch a CUDA kernel to copy elements from the strided original memory into the new, sequentially ordered memory buffer.
3. Return a new tensor with strides restored to standard C-contiguous ordering.

---

## 7. Hands-on Diagnostic Exercises

To test your understanding, analyze the following scenario:

### Exercise 1: Stride Calculation
Given a 4D Transformer activation tensor $A$ with shape `(Batch=2, Heads=8, SeqLen=128, Dim=64)` in standard C-contiguous layout:
1. What are the strides for $A$?
2. What is the stride of $A$ after executing `A_permuted = A.permute(0, 2, 1, 3)` (a standard multi-head attention preparation step)?
3. Is `A_permuted` contiguous?
4. How much extra GPU memory did `A.permute()` allocate?

---

### Key Takeaway for Distributed AI Systems

In multi-GPU scale-out training (e.g., Tensor Parallelism or NCCL All-Gather), calling collective operations or passing tensors across NVLink requires **contiguous buffers**. If you pass a non-contiguous tensor view to an NCCL collective, it must either perform an implicit copy (costing latency and extra memory) or raise a memory fault. Always be conscious of layout contiguity!