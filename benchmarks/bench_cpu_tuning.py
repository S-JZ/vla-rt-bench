"""Isolate SmolVLA CPU inference latency across default (bf16 VLM) vs pure fp32 and thread counts."""

from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
import torch
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

MODEL_ID = "lerobot/smolvla_base"
TASK_PROMPT = "Put the blue cube in the green box."


def make_synthetic_batch(preprocess, img_keys: list[str]) -> dict:
    front = torch.rand(3, 480, 640, dtype=torch.float32)
    wrist = torch.rand(3, 480, 640, dtype=torch.float32)
    frame: dict = {
        "observation.state": torch.zeros(6, dtype=torch.float32),
        "task": TASK_PROMPT,
    }
    sources = [front, wrist]
    for idx, key in enumerate(img_keys):
        frame[key] = sources[idx] if idx < len(sources) else torch.zeros_like(front)
    return preprocess(frame)


def run_config(policy, batch: dict, threads: int, runs: int = 2) -> list[float]:
    torch.set_num_threads(threads)
    times_ms: list[float] = []
    for i in range(runs + 1):  # 1 warmup + `runs` timed
        t0 = time.perf_counter_ns()
        with torch.inference_mode():
            _ = policy.predict_action_chunk(batch)
        dt_ms = (time.perf_counter_ns() - t0) / 1e6
        if i > 0:
            times_ms.append(dt_ms)
    return times_ms


def main() -> None:
    policy = SmolVLAPolicy.from_pretrained(MODEL_ID).to("cpu").eval()
    preprocess, _ = make_pre_post_processors(
        policy.config,
        MODEL_ID,
        preprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    img_keys = [k for k in policy.config.input_features if k.startswith("observation.images.")]
    batch = make_synthetic_batch(preprocess, img_keys)

    dtypes = {}
    for p in policy.parameters():
        dtypes[str(p.dtype)] = dtypes.get(str(p.dtype), 0) + 1
    print(f"Loaded parameter dtypes: {dtypes}")

    rows: list[dict] = []
    print(f"\n{'Mode':<14} {'Threads':<8} {'P50 (ms)':>10} {'Min (ms)':>10} {'Max (ms)':>10} {'Runs (ms)'}")
    print("-" * 76)

    # 1. Default checkpoint dtypes (bf16 VLM + fp32 expert)
    for threads in (12, 6):
        times = run_config(policy, batch, threads=threads, runs=2)
        p50, tmin, tmax = float(np.median(times)), min(times), max(times)
        runs_str = ", ".join(f"{t:.0f}" for t in times)
        print(f"{'default_bf16':<14} {threads:<8} {p50:>10.1f} {tmin:>10.1f} {tmax:>10.1f}   [{runs_str}]")
        rows.append({"mode": "default_bf16", "threads": threads, "p50_ms": round(p50, 2), "min_ms": round(tmin, 2), "max_ms": round(tmax, 2), "runs_ms": runs_str})

    # 2. Pure FP32 (eliminates slow ARM64 eager bf16 kernels)
    policy = policy.float()
    for threads in (12, 8, 6, 4):
        times = run_config(policy, batch, threads=threads, runs=2)
        p50, tmin, tmax = float(np.median(times)), min(times), max(times)
        runs_str = ", ".join(f"{t:.0f}" for t in times)
        print(f"{'pure_fp32':<14} {threads:<8} {p50:>10.1f} {tmin:>10.1f} {tmax:>10.1f}   [{runs_str}]")
        rows.append({"mode": "pure_fp32", "threads": threads, "p50_ms": round(p50, 2), "min_ms": round(tmin, 2), "max_ms": round(tmax, 2), "runs_ms": runs_str})

    out = Path("results/cpu_tuning_oryon.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()
