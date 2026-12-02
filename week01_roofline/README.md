# Week 1: ML Workloads & Roofline Model

**Hardware:** Google Colab (Tesla T4)  
**Target Op:** FP16 Matmul `(M, 4096) x (4096, 4096)`

| Batch Size (M) | Latency (ms) | Achieved TFLOP/s | Achieved BW (GB/s) | Arithmetic Intensity (FLOPs/B) | Bound Type |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | 0.160 | 0.21 | 209.6 | 1.0 | Memory-bound |
| 4 | 0.171 | 0.78 | 196.5 | 4.0 | Memory-bound |
| 16 | 0.178 | 3.01 | 189.7 | 15.9 | Memory-bound |
| 64 | 0.145 | 14.84 | 239.1 | 62.1 | Memory-bound |
| 256 | 0.345 | 24.92 | 109.5 | 227.6 | Compute-bound |
| 1024 | 1.343 | 25.58 | 37.5 | 682.7 | Compute-bound |
