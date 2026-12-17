# vla-rt-bench

Real-time closed-loop latency, observation staleness, and edge runtime benchmark for Vision-Language-Action (VLA) policies (`SmolVLA` + LeRobot 0.7.2) on `lerobot/so101-blue-cube-mujoco`.

## Hardware & Environment
- **Host:** Linux ARM64 (`aarch64`, 12 CPU threads, WSL2, CPU-only)
- **Stack:** `lerobot==0.7.2`, `torch==2.15.0`, `mujoco==4.2.0`
- **Target Loop:** 30 Hz (33.33 ms/tick), 50-step action chunks (`lerobot/smolvla_base`)

## Baseline: Stock PyTorch FP32 Sync Loop (`MUJOCO_GL=osmesa`)
*1 warmup chunk + 3 measured chunks, 10 env steps/chunk (`benchmarks/bench_local_baseline.py`).*

| Metric | P50 (ms) | P95 (ms) | Max (ms) |
| :--- | ---: | ---: | ---: |
| Preprocess | 13.4 | 14.9 | 15.0 |
| Infer Chunk (`predict_action_chunk`) | 32,489.7 | 34,455.7 | 34,674.1 |
| Postprocess | 0.1 | 0.1 | 0.1 |
| Env Step (`so101-blue-cube-mujoco`) | 731.6 | 777.0 | 1,019.5 |
| Observation Age at Step | 35,818.1 | 40,944.1 | 41,992.3 |

### Initial Findings
1. **Inference stall & drift:** Stock PyTorch FP32 inference runs ~19.5x slower than a 50-step chunk duration (1.67s) and degrades monotonically (`25.1s -> 27.5s -> 32.5s -> 34.7s`).
2. **Software rendering bottleneck:** `osmesa` CPU rasterization of dual 480x640 cameras consumes ~732 ms/step, dominating simulation overhead.

## Optimization Roadmap
- [x] M1: Monotonic stage profiler & unoptimized ARM64 CPU baseline
- [ ] M2: Isolate hardware-accelerated sim rendering (`egl`/`glfw`) + CPU thread/ISA profiling
- [ ] M3: ONNX Runtime FP32 & TorchAO INT4 (`MatMulNBits` / KleidiAI) edge runtime swap
- [ ] M4: LeRobot 0.7.2 Zenoh `remote_inference` (`chunk` vs. `rtc_guided`) transport & staleness benchmark
