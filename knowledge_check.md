# ML Systems Knowledge Check & Code Review Log

Status key: `[ ]` Needs review | `[~]` Shaky | `[x]` Solid

## Week 1: ML Workloads, Roofline & PyTorch Basics

| Status | Topic / Code | Concept / Question | Key Answer |
| :--- | :--- | :--- | :--- |
| [ ] | `import torch` | What is the Python package name for PyTorch? | `torch` |
| [ ] | `device = "cuda"` | What does `"cuda"` target, and why won't it run on a Google TPU? | Targets NVIDIA GPUs; TPUs require `torch_xla`. |
| [ ] | `K, N = 4096, 4096` | Are these bit sizes or matrix dimensions? What controls bit size? | Matrix dimensions (rows/cols). `dtype` (e.g., `torch.float16` = 2 bytes/elem) controls bit size. |
| [ ] | `torch.randn` vs `torch.rand` | What is the difference in output distribution? | `randn` = standard normal ($\mu=0, \sigma=1$); `rand` = uniform $[0, 1)$. |
| [ ] | `for _ in range(10):` | What is `_` and why run a warmup loop before timing? | `_` is a throwaway counter. Warmup wakes GPU clocks and initializes CUDA kernels. |
| [ ] | `torch.cuda.synchronize()` | Why is this required before reading the timer? | GPU calls are asynchronous; `synchronize()` forces the CPU to wait until the GPU finishes. |
| [ ] | `{ms:>12.3f}` | What does this f-string format spec do? | Right-aligns (`>`) in a 12-char column with 3 decimal places (`.3f`). |
| [ ] | `ms = start.elapsed_time(end) / iters` | Why divide by `iters`? | Converts total elapsed time across 50 runs into average latency per single matmul. |
| [ ] | Roofline Knee (T4) | Why did latency stay flat (~0.16 ms) from $M=1 \to 64$ then scale linearly from $M=256 \to 1024$? | Memory-bandwidth-bound ($\le 64$, hauling weight matrix $B$) vs. compute-bound ($\ge 256$, hitting TFLOP/s ceiling). |
| [ ] | Matmul FLOPs & Bytes (FP16) | For $(M, K) \times (K, N)$ in FP16 (2 bytes/elem), what are the formulas for FLOPs, bytes moved, and Arithmetic Intensity ($I$)? | $\text{FLOPs} = 2MKN$; $\text{Bytes} = 2(MK + KN + MN)$; $I = \frac{\text{FLOPs}}{\text{Bytes}}$. |
| [ ] | Weight-Loading Overhead ($B$) | At $K=N=4096$ (FP16), why does latency stay flat (~0.16 ms) from $M=1 \to 64$ despite $64\times$ more FLOPs? | Reading weight matrix $B$ ($33.55\text{ MB}$) is a fixed cost making up 99.95% ($M=1$) to 96.97% ($M=64$) of traffic; total bytes only grow 3.1%, so extra batch rows reuse loaded weights for free. |
| [ ] | Practical Ridge Point (T4) | How do you compute the practical ridge point, and what happens once $I$ crosses it ($M \ge 256$)? | $\text{Ridge} = \frac{\text{Peak TFLOP/s}}{\text{Peak GB/s}}$ ($\approx \frac{25.5}{240} \approx 106\text{ FLOPs/B}$ on T4). Above it, Tensor Cores saturate and latency scales linearly with $M$. |
| [ ] | LLM Decode vs. Batching | Why is single-user LLM decode slow, and how does continuous batching (e.g., vLLM) fix it? | Single-user decode sits at $M=1$ (99.95% weight-loading, memory-bound). Continuous batching raises $M$ toward the ridge point so multiple users share one weight read. |
| [ ] | FP16 vs. FP32 vs. BF16 | How do FP16 and BF16 differ in bit layout, and why is BF16 preferred for training? | Both are 2 bytes; FP16 is 1/5/10 (max $65{,}504$, risks overflow), while BF16 is 1/8/7 (same range as FP32, avoids overflow). |
| [ ] | Why FP16 on Tesla T4 | Give two hardware reasons FP16 beats FP32 on a T4, and why we didn't use BF16. | Unlocks Tensor Cores (65 vs. 8.1 TFLOP/s) and halves memory traffic (2 vs. 4 B/elem). T4 (Turing) lacks native BF16 hardware. |
| [ ] | Overhead-Bound Signature | What does an overhead-bound workload look like in Perfetto on the CPU and GPU lanes? | Wide white idle gaps between short GPU kernels on the CUDA stream while the CPU thread is busy dispatching Python/ATen ops. |
| [ ] | `cudaDeviceSynchronize` Bar | What does a long `cudaDeviceSynchronize` bar on the CPU thread indicate? | The workload is GPU-bound (compute or memory): the CPU finished queuing all kernels early and is blocked waiting for the GPU stream to drain. |
| [ ] | GEMM & `s1688gemm` | What is a GEMM, and what does the `s` in `turing_fp16_s1688gemm` tell you? | General Matrix Multiply ($C = \alpha AB + \beta C$). The `s` denotes FP32 accumulation on Turing Tensor Cores (halving peak TFLOP/s vs. FP16 accumulation). |
| [ ] | Top Transformer CUDA Ops | In a large-batch FP16 Transformer block, which ops dominate GPU time and which are memory-bound fusion targets? | Dense GEMMs (`aten::addmm`, `_addmm_activation`) and fused attention take >90% of GPU time; LayerNorm, residual adds, and elementwise ops (~7%) are memory-bound fusion targets. |
