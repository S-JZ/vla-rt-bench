"""Inspect ORT per-op latency breakdown and check MatMulNBits weight sharing."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import onnx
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


def inspect_graph(model_path: Path) -> None:
    model = onnx.load(str(model_path), load_external_data=False)
    op_counts = Counter(n.op_type for n in model.graph.node)
    nbits_nodes = [n for n in model.graph.node if n.op_type == "MatMulNBits"]
    unique_b_weights = {n.input[1] for n in nbits_nodes}

    init_bytes = 0
    nbits_init_bytes = 0
    for init in model.graph.initializer:
        try:
            dtype_size = onnx.helper.tensor_dtype_to_np_dtype(init.data_type).itemsize
        except Exception:
            dtype_size = 4
        nbytes = int(np.prod(init.dims)) * dtype_size if init.dims else dtype_size
        init_bytes += nbytes
        if init.name in unique_b_weights:
            nbits_init_bytes += nbytes

    print(f"=== Graph Structure: {model_path.name} ===")
    print(f"Total nodes            : {len(model.graph.node)}")
    print(f"MatMulNBits nodes      : {len(nbits_nodes)} (unique B weight tensors: {len(unique_b_weights)})")
    print(f"Remaining FP32 MatMul  : {op_counts['MatMul']} | Gemm: {op_counts['Gemm']} | Conv: {op_counts['Conv']}")
    print(f"Total initializer size : {init_bytes / (1024**2):.1f} MB (MatMulNBits B weights: {nbits_init_bytes / (1024**2):.1f} MB)")


def profile_runtime(model_path: Path, threads: int) -> None:
    ref_npz = np.load("artifacts/reference_io.npz")
    feed = {k: ref_npz[k] for k in INPUT_NAMES}

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.enable_profiling = True
    opts.profile_file_prefix = "artifacts/ort_profile"

    sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
    # Warmup then timed profile run
    sess.run(["actions"], feed)
    prof_path = Path(sess.end_profiling())

    events = json.loads(prof_path.read_text())
    # Grab only the second run (after warmup) by splitting on model_run events
    run_starts = [e["ts"] for e in events if e.get("name") == "model_run"]
    cutoff_ts = run_starts[-1] if run_starts else 0

    op_ms: dict[str, float] = defaultdict(float)
    op_calls: Counter[str] = Counter()
    for e in events:
        if e.get("cat") == "Node" and e.get("ts", 0) >= cutoff_ts:
            op = e.get("args", {}).get("op_name", "unknown")
            op_ms[op] += e.get("dur", 0) / 1000.0
            op_calls[op] += 1

    total_ms = sum(op_ms.values())
    print(f"\n=== ORT Operator Breakdown (last run, threads={threads}, sum={total_ms:.1f} ms) ===")
    print(f"{'Op Type':<26} {'Calls':>7} {'Total (ms)':>11} {'Share':>8}")
    print("-" * 56)
    for op, ms in sorted(op_ms.items(), key=lambda x: x[1], reverse=True)[:12]:
        print(f"{op:<26} {op_calls[op]:>7} {ms:>11.1f} {100.0 * ms / max(total_ms, 1e-6):>7.1f}%")

    prof_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="artifacts/onnx_int4/smolvla_int4.onnx")
    parser.add_argument("--threads", type=int, default=8)
    args = parser.parse_args()

    model_path = Path(args.model)
    inspect_graph(model_path)
    profile_runtime(model_path, threads=args.threads)


if __name__ == "__main__":
    main()
