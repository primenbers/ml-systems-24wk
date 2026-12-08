# Week 1: ML Workloads & Roofline Model

**Hardware:** Google Colab (Tesla T4)  
**Target Op:** FP16 Matmul `(M, 4096) x (4096, 4096)`

## Session 2: FP16 Matmul Roofline Micro-Benchmark

| Batch Size (M) | Latency (ms) | Achieved TFLOP/s | Achieved BW (GB/s) | Arithmetic Intensity (FLOPs/B) | Bound Type |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | 0.160 | 0.21 | 209.6 | 1.0 | Memory-bound |
| 4 | 0.171 | 0.78 | 196.5 | 4.0 | Memory-bound |
| 16 | 0.178 | 3.01 | 189.7 | 15.9 | Memory-bound |
| 64 | 0.145 | 14.84 | 239.1 | 62.1 | Memory-bound |
| 256 | 0.345 | 24.92 | 109.5 | 227.6 | Compute-bound |
| 1024 | 1.343 | 25.58 | 37.5 | 682.7 | Compute-bound |

### Empirical T4 Baseline
- **Practical Compute Ceiling:** `~25.6 TFLOP/s` (vs. `65 TFLOP/s` datasheet — limited by 70W power throttling and FP32 accumulation in `s1688gemm`).
- **Practical Bandwidth Ceiling:** `~240 GB/s` (vs. `300 GB/s` datasheet — ~80% efficiency after ECC/DRAM overhead).
- **Practical Ridge Point:** $\frac{25.6\text{ TFLOP/s}}{0.240\text{ TB/s}} \approx \mathbf{107\text{ FLOPs/B}}$.
- **Weight-Loading Effect:** Reading matrix $B$ (`33.55 MB`) accounts for `99.95%` (`M=1`) to `96.97%` (`M=64`) of memory traffic, keeping latency flat (`~0.16 ms`) across a $64\times$ FLOP increase.

![Tesla T4 FP16 Roofline](t4_roofline_plot.png)

---

## Session 3: `torch.profiler` & Perfetto Trace Analysis

**Target:** `nn.TransformerEncoderLayer` (`d_model=1024`, `nhead=16`, `dim_feedforward=4096`, FP16) on Tesla T4.

### Top 3 CUDA Ops (`Self CUDA time total: 14.442 ms`)

| Rank | Op | CUDA Time | % of Total GPU | Bottleneck Regime |
| :--- | :--- | :--- | :--- | :--- |
| 1 | `aten::addmm` (6 calls) | 7.260 ms | 50.3% | Compute-bound (GEMMs) |
| 2 | `aten::_addmm_activation` (2 calls) | 3.686 ms | 25.5% | Compute-bound (FFN1 + fused ReLU) |
| 3 | `aten::_scaled_dot_product_efficient_attention` (2 calls) | 2.515 ms | 17.4% | Fused CUTLASS Attention |

### Regime Observations (Perfetto)
- **Overhead-bound (`SMALL_BATCH_B1_S64`):** GPU span lasted `3.603 ms`, with a `2.523 ms` (`~70%`) continuous idle gap while the CPU dispatched `aten::chunk`, `aten::split`, `aten::narrow`, and attention setup. Active GPU compute was `~0.285 ms`.
- **Compute-bound (`LARGE_BATCH_B16_S512`):** CPU queued the entire block in `0.811 ms` then blocked in `cudaDeviceSynchronize` while `stream 7` ran wall-to-wall for `14.157 ms` (`~17.5x` GPU/CPU ratio).
- **Hardware confirmation:** `turing_fp16_s1688gemm` kernels confirm FP32 accumulation (`s1688`), matching the empirical `~25.6 TFLOP/s` ceiling from Session 2.
