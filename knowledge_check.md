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
