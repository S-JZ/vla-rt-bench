"""Benchmark ONNX Runtime FP32 vs INT4 MatMulNBits on ARM64 Oryon."""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

INPUT_NAMES = [
    "camera1",
    "camera2",
    "camera3",
    "state",
    "lang_tokens",
    "lang_attention_mask",
    "noise",
]


def bench_model(model_path: Path, feed: dict, ref_out: np.ndarray, threads: int, runs: int) -> dict:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
    times_ms: list[float] = []
    out = None
    for i in range(runs + 1):  # 1 warmup + `runs` timed
        t0 = time.perf_counter_ns()
        out = sess.run(["actions"], feed)[0]
        dt_ms = (time.perf_counter_ns() - t0) / 1e6
        if i > 0:
            times_ms.append(dt_ms)
        time.sleep(1.5)  # brief cool-down to avoid thermal creep

    return {
        "model": model_path.stem,
        "threads": threads,
        "p50_ms": round(float(np.median(times_ms)), 2),
        "min_ms": round(min(times_ms), 2),
        "max_ms": round(max(times_ms), 2),
        "mae_vs_torch": round(float(np.mean(np.abs(out - ref_out))), 5),
        "runs_ms": ", ".join(f"{t:.0f}" for t in times_ms),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()

    ref_npz = np.load("artifacts/reference_io.npz")
    feed = {k: ref_npz[k] for k in INPUT_NAMES}
    ref_out = ref_npz["ref_actions"]

    models = [
        Path("artifacts/onnx_fp32/smolvla_fp32.onnx"),
        Path("artifacts/onnx_int4/smolvla_int4.onnx"),
    ]

    rows: list[dict] = []
    print(f"{'Model':<16} {'Thr':<4} {'P50 (ms)':>10} {'Min (ms)':>10} {'Max (ms)':>10} {'MAE':>10}   Runs (ms)")
    print("-" * 82)
    for m in models:
        r = bench_model(m, feed, ref_out, threads=args.threads, runs=args.runs)
        rows.append(r)
        print(
            f"{r['model']:<16} {r['threads']:<4} {r['p50_ms']:>10.1f} {r['min_ms']:>10.1f} "
            f"{r['max_ms']:>10.1f} {r['mae_vs_torch']:>10.5f}   [{r['runs_ms']}]"
        )

    out_csv = Path(f"results/onnx_oryon_t{args.threads}.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved -> {out_csv}")


if __name__ == "__main__":
    main()
