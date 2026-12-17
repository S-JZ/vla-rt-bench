# vla-rt-bench

**19.5x speedup (`31.74 s -> 1.63 s` P50) and zero-starvation 30 Hz closed-loop execution of SmolVLA on a consumer ARM64 Qualcomm Oryon CPU (no GPU/NPU required).**

This repository benchmarks, profiles, and optimizes `lerobot/smolvla_base` (LeRobot 0.7.2) end to end on an ARM64 Snapdragon X / Oryon SoC under WSL2—isolating every bottleneck from cross-cluster L2 cache thrashing and silent INT4 quantization skips to unfused attention masks and closed-loop scheduling bounds.

---

## Hardware & Software Environment
- **SoC / CPU:** Qualcomm Oryon ARM64 (`aarch64`, 12 cores arranged in 3 clusters x 4 cores, 12 MB shared L2 per cluster)
- **GPU (Sim Probe):** Qualcomm Adreno X1-85 via WSL2 `/dev/dxg` (`GALLIUM_DRIVER=d3d12`)
- **Stack:** Ubuntu WSL2, `lerobot==0.7.2`, `torch==2.15.0`, `onnxruntime`, `mujoco==4.2.0`
- **Workload:** `lerobot/smolvla_base` (50-step action chunks, 30 Hz target = `33.33 ms/tick`, `1,666.7 ms` real-time chunk duration) on `lerobot/so101-blue-cube-mujoco`

---

## End-to-End Optimization Waterfall

![Optimization Waterfall](figures/01_optimization_waterfall.png)

| Stage | Runtime & Config | Threads / Pinning | P50 (ms) | Min (ms) | MAE vs. FP32 | Speedup |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| 0. Baseline | Stock PyTorch `default_bf16` | 12 (unpinned) | 31,743.1 | 31,140.2 | — | 1.0x |
| 1. Precision + Threads | PyTorch `pure_fp32` | 4 (unpinned) | 13,178.2 | 11,063.4 | 0.00000 | 2.4x |
| 2. Cluster Locality | PyTorch `pure_fp32` | 4 (`taskset -c 0-3`) | 5,960.6 | 5,919.3 | 0.00000 | 5.3x |
| 3. Partial INT4 | ONNX Runtime `MatMulNBits` (257 `Gemm` skipped) | 4 (`0-3`) | 4,922.5 | 4,701.5 | 0.08530 | 6.4x |
| 4. Full INT4 | Rewrite 257 `Gemm -> MatMul+Add` (0 skipped, 394 MB) | 4 (`0-3`) | 3,752.1 | 3,711.0 | 0.07596 | 8.5x |
| 5. Graph + Camera | Drop dead `camera3` + opset-23 fused `Attention` (`s10`) | 4 (`0-3`) | 1,920.6 | 1,917.3 | 0.08559 | 16.5x |
| 6. Euler Ablation | 2-cam + opset-23 `Attention` (`s5` Euler steps) | 4 (`0-3`) | 1,743.7 | 1,648.0 | 0.08114 | 18.2x |
| **7. Real-Time 30 Hz** | **2-cam + opset-23 `Attention` (`s4` Euler steps)** | **4 (`0-3`)** | **1,631.3** | **1,622.8** | **0.07861** | **19.5x** |

*Note: Stages 5–7 MAE is measured against the canonical 10-step PyTorch FP32 reference (`results/onnx_v2_steps_ablation.csv`).*

---

## Key Systems Findings

### 1. Oryon Cross-Cluster Cache Thrashing (4 Threads Beat 12 Threads by 2.2x–3.0x)
Spanning intra-op threads across multiple 4-core Oryon clusters triggers severe L2 coherence traffic and barrier overhead. Pinning inference strictly to **Cluster 0 (`0-3`)** cuts latency sharply across every backend and leaves Clusters 1–2 free for real-time control.

![Oryon Cluster Scaling](figures/02_oryon_cluster_scaling.png)

### 2. Silent `Gemm` Skip in `MatMulNBitsQuantizer` (45.8% Unquantized Latency)
ONNX Runtime's `MatMulNBitsQuantizer` only quantizes `MatMul` nodes and silently skips all 257 biased `Gemm` nodes exported from SigLIP and linear projections—leaving 673 MB of weights and nearly half the profiled runtime in FP32. Rewriting constant-weight `Gemm` nodes to `MatMul + Add` before quantization (`scripts/rewrite_gemm_and_quantize.py`) cuts model size by **41%** (`673 MB -> 394 MB`) and drops P50 latency by **24%** (`4,922.5 ms -> 3,752.1 ms` on the 3-camera graph) while improving numerical accuracy.

### 3. The 585 ms `Where` Tax & Opset-23 Fused `Attention`
`SmolVLMWithExpertModel.eager_attention_forward` applies boolean attention masks via `torch.where(mask, att_weights, big_neg)`. On ONNX Runtime CPU, unvectorized broadcast `Where` alone burned **585.3 ms (15.2%)**—4.3x slower than `Softmax`. Replacing boolean `torch.where` with an additive float bias inside `F.scaled_dot_product_attention` and exporting at **ONNX opset 23** (`scripts/export_fast_v2.py`) lowers straight to native fused `Attention`, cutting total attention runtime by **2.1x** (`1,431 ms -> 685 ms`) with `~1e-6` FP32 parity.

### 4. Fixed Prefill Floor & 4-Step INT4 Denoising Pareto Frontier
Sweeping Euler flow-matching steps (`10 -> 5 -> 4`) reveals a **~1,439 ms** fixed Vision + VLM KV-cache prefill floor and **~48.2 ms per denoising step**. Under INT4 weights, `s4` actually reduces action error relative to canonical 10-step FP32 (`MAE 0.0786` vs. `0.0856`) because fewer integration steps accumulate less 4-bit drift, while crossing the `1,666.7 ms` 30 Hz real-time threshold (`0.98x` RTF).

![Pareto and Operator Breakdown](figures/03_steps_pareto_and_ops.png)

### 5. Cluster-Isolated Async Closed-Loop Scheduling
Pinning the ONNX INT4 worker to **Cluster 0 (`0-3`)** and the control loop to **Cluster 1 (`4-7`)** eliminates inference interference completely (`InfP50` holds flat at `1,585-1,626 ms`) and empirically verifies both real-time chunking bounds for chunk horizon $H = 50$:

- **Continuous Queue-Refill Bound ($T_{\text{inf}} \le H / f$):** `s4` holds **29.90 Hz** at 30 Hz target with **0.00% starvation** and **34.4 ms Tick P99** (1.1 ms jitter); `s10` holds **24.94 Hz** at 25 Hz target with **0.00% starvation**.
- **Time-Aligned / RTC-Style Bound ($T_{\text{inf}} \le H / 2f$):** Skipping $d = \lceil T_{\text{inf}} \cdot f \rceil$ elapsed actions starves at 30 Hz ($H/2f = 833\text{ ms}$) but runs stall-free at **15 Hz** ($H/2f = 1,667\text{ ms}$: **15.08 Hz**, **0.00% starvation**, **67.4 ms Tick P99**).

![Closed-Loop Async Performance](figures/04_closed_loop_async.png)

| Model | Mode | Target Hz | Effective Hz | Starved % | Total Stall (ms) | Inf P50 (ms) | Tick P99 (ms) | Obs Age P50 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `v2_2cam_sdpa23_s4` | `sync` | 30 | 18.14 | 1.33% | 3,249.6 | 1,621.7 | 875.0 | 2,585.9 |
| `v2_2cam_sdpa23_s4` | `async_refill` | 30 | **29.90** | **0.00%** | **0.0** | 1,625.8 | **34.4** | 2,493.2 |
| `v2_2cam_sdpa23_s4` | `async_aligned` | 30 | 18.55 | 1.33% | 3,069.4 | 1,593.0 | 823.6 | 2,359.4 |
| `v2_2cam_sdpa23_s4` | `async_aligned` | 15 | **15.08** | **0.00%** | **0.0** | 1,584.5 | **67.4** | 2,344.4 |
| `v2_2cam_sdpa23_s10` | `async_refill` | 30 | 27.51 | 1.33% | 439.9 | 1,901.0 | 146.7 | 2,740.0 |
| `v2_2cam_sdpa23_s10` | `async_refill` | 25 | **24.94** | **0.00%** | **0.0** | 1,900.8 | **41.7** | 2,965.6 |

### 6. End-to-End Live MuJoCo Overhead & WSL2 Rendering Limit
Profiling live dual-camera 480x640 frames (`benchmarks/bench_mujoco_async.py`) confirms real non-sim overheads fit comfortably within real-time budgets (`Preprocess 24.2 ms`, `Postprocess 0.2 ms`, `mp.Queue IPC 35.2 ms`, `ONNX INT4 s4 1,610.8 ms`) and that `s4` matches `s10` on closed-loop joint smoothness (`Jerk 0.664` vs. `0.675`). Inside WSL2, MuJoCo rendering dominates simulation wall time:
- **`MUJOCO_GL=osmesa` (CPU `llvmpipe`):** `881.7 ms/step` P50 (~1.1 Hz)
- **`MUJOCO_GL=egl` + `GALLIUM_DRIVER=d3d12` (Adreno X1-85 via `/dev/dxg`):** `258.8 ms/step` P50 (~3.9 Hz, 3.4x faster, bounded by cross-VM `glReadPixels` readback)

---

## Reproducing the Benchmarks

```bash
# 1. Baseline & Oryon thread scaling
python benchmarks/bench_local_baseline.py
python benchmarks/bench_cpu_tuning.py

# 2. Export 2-camera opset-23 SDPA + Gemm rewrite + full INT4 (10 / 5 / 4 Euler steps)
python scripts/export_fast_v2.py --attn-mode sdpa23 --num-steps 10
python scripts/export_fast_v2.py --attn-mode sdpa23 --num-steps 5
python scripts/export_fast_v2.py --attn-mode sdpa23 --num-steps 4

# 3. Cluster-isolated async closed-loop benchmark (Cluster 0 = inference, Cluster 1 = control)
python benchmarks/bench_async_closed_loop.py

# 4. Live MuJoCo stage profiler & figure regeneration
python benchmarks/bench_mujoco_async.py
python scripts/plot_results.py
```

## Milestone Tracker
- [x] **M1:** Monotonic stage profiler & stock PyTorch ARM64 baseline (`31.74 s` P50)
- [x] **M2:** Oryon cluster-topology & thread-pinning characterization (`5.96 s` P50, 5.3x)
- [x] **M3:** ONNX INT4 + `Gemm->MatMul+Add` rewrite + 2-camera pruning + opset-23 fused `Attention` + Euler ablation (`1.63 s` P50, 19.5x)
- [x] **M4:** Cross-cluster async closed-loop scheduler verifying 0% starvation at 30 Hz (`s4`), 25 Hz (`s10`), and 15 Hz time-aligned
- [x] **M5:** Live MuJoCo stage profiling (`OSMesa` vs. WSL2 `EGL/D3D12` Adreno X1-85) & publication figures
