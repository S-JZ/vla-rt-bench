"""Stage-level monotonic latency profiler for local SmolVLA + SO-101 MuJoCo."""

from __future__ import annotations

import argparse
import csv
import os
import platform
import time
from pathlib import Path

import numpy as np
import torch
from lerobot.envs import HubEnvConfig, make_env
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

TASK_PROMPT = "Put the blue cube in the green box."
TARGET_FPS = 30.0
BUDGET_MS = 1000.0 / TARGET_FPS


def to_chw_float(img: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Convert (1, H, W, C) or (H, W, C) uint8/float image to (C, H, W) float32 in [0, 1]."""
    t = torch.as_tensor(img)
    if t.ndim == 4:
        t = t[0]
    if t.shape[-1] == 3:
        t = t.permute(2, 0, 1)
    t = t.to(dtype=torch.float32)
    if t.max() > 1.0:
        t = t / 255.0
    return t.contiguous()


def build_smolvla_frame(obs: dict, expected_img_keys: list[str]) -> dict:
    """Map so101-blue-cube-mujoco keys (front, wrist) onto SmolVLA camera keys."""
    front = to_chw_float(obs["observation.images.front"])
    wrist = to_chw_float(obs["observation.images.wrist"])
    state = torch.as_tensor(obs["observation.state"], dtype=torch.float32)
    if state.ndim == 2:
        state = state[0]

    frame: dict = {
        "observation.state": state,
        "task": TASK_PROMPT,
    }
    sources = [front, wrist]
    for idx, key in enumerate(expected_img_keys):
        frame[key] = sources[idx] if idx < len(sources) else torch.zeros_like(front)
    return frame


def pct(values: list[float], p: float) -> float:
    return float(np.percentile(values, p)) if values else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="lerobot/smolvla_base")
    parser.add_argument("--warmup-chunks", type=int, default=1)
    parser.add_argument("--chunks", type=int, default=3)
    parser.add_argument("--steps-per-chunk", type=int, default=10)
    parser.add_argument("--out", default="results/baseline_cpu_sync.csv")
    args = parser.parse_args()

    os.environ.setdefault("MUJOCO_GL", "osmesa")
    device = "cpu"

    print(f"[env] Loading lerobot/so101-blue-cube-mujoco (MUJOCO_GL={os.environ['MUJOCO_GL']})...")
    envs = make_env(
        HubEnvConfig(hub_path="lerobot/so101-blue-cube-mujoco", trust_remote_code=True),
        n_envs=1,
    )
    env = next(iter(next(iter(envs.values())).values()))
    action_dim = env.action_space.shape[-1]

    print(f"[model] Loading {args.model_id} on {device} ({platform.machine()}, {os.cpu_count()} threads)...")
    policy = SmolVLAPolicy.from_pretrained(args.model_id).to(device).eval()
    preprocess, postprocess = make_pre_post_processors(
        policy.config,
        args.model_id,
        preprocessor_overrides={"device_processor": {"device": device}},
    )
    img_keys = [k for k in policy.config.input_features if k.startswith("observation.images.")]
    print(f"[model] Mapped image keys: {img_keys} | chunk_size={policy.config.chunk_size}")

    obs, _ = env.reset()
    rows: list[dict] = []

    total_chunks = args.warmup_chunks + args.chunks
    for c in range(total_chunks):
        is_warmup = c < args.warmup_chunks
        t_obs_ns = time.perf_counter_ns()

        t0 = time.perf_counter_ns()
        frame = build_smolvla_frame(obs, img_keys)
        batch = preprocess(frame)
        t_pre_ms = (time.perf_counter_ns() - t0) / 1e6

        t1 = time.perf_counter_ns()
        with torch.inference_mode():
            chunk = policy.predict_action_chunk(batch)
        t_inf_ms = (time.perf_counter_ns() - t1) / 1e6

        t2 = time.perf_counter_ns()
        chunk_post = postprocess(chunk)
        actions = torch.as_tensor(chunk_post).detach().cpu().numpy()
        if actions.ndim == 3:
            actions = actions[0]
        t_post_ms = (time.perf_counter_ns() - t2) / 1e6

        n_exec = min(args.steps_per_chunk, actions.shape[0])
        env_step_times: list[float] = []
        for s in range(n_exec):
            act = actions[s, :action_dim].astype(np.float32)[None, :]
            t_s = time.perf_counter_ns()
            obs, reward, term, trunc, info = env.step(act)
            step_ms = (time.perf_counter_ns() - t_s) / 1e6
            env_step_times.append(step_ms)

            obs_age_ms = (time.perf_counter_ns() - t_obs_ns) / 1e6
            if not is_warmup:
                rows.append(
                    {
                        "chunk_idx": c - args.warmup_chunks,
                        "step_in_chunk": s,
                        "preprocess_ms": round(t_pre_ms if s == 0 else 0.0, 3),
                        "infer_chunk_ms": round(t_inf_ms if s == 0 else 0.0, 3),
                        "postprocess_ms": round(t_post_ms if s == 0 else 0.0, 3),
                        "env_step_ms": round(step_ms, 3),
                        "obs_age_ms": round(obs_age_ms, 3),
                    }
                )
            if bool(np.any(term)) or bool(np.any(trunc)):
                obs, _ = env.reset()

        tag = "WARMUP" if is_warmup else f"CHUNK {c - args.warmup_chunks + 1}/{args.chunks}"
        print(
            f"[{tag}] pre={t_pre_ms:.1f}ms | infer={t_inf_ms:.1f}ms | "
            f"post={t_post_ms:.1f}ms | env_step_mean={np.mean(env_step_times):.1f}ms"
        )

    env.close()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    chunk_rows = [r for r in rows if r["step_in_chunk"] == 0]
    inf_ms = [r["infer_chunk_ms"] for r in chunk_rows]
    pre_ms = [r["preprocess_ms"] for r in chunk_rows]
    step_ms_all = [r["env_step_ms"] for r in rows]
    age_ms_all = [r["obs_age_ms"] for r in rows]

    print("\n=== Baseline Summary (30 Hz target = 33.33 ms/tick) ===")
    print(f"Preprocess (ms)   : P50={pct(pre_ms, 50):.1f} | P95={pct(pre_ms, 95):.1f} | Max={max(pre_ms):.1f}")
    print(f"Infer Chunk (ms)  : P50={pct(inf_ms, 50):.1f} | P95={pct(inf_ms, 95):.1f} | Max={max(inf_ms):.1f}")
    print(f"Env Step (ms)     : P50={pct(step_ms_all, 50):.1f} | P95={pct(step_ms_all, 95):.1f} | Max={max(step_ms_all):.1f}")
    print(f"Obs Age (ms)      : P50={pct(age_ms_all, 50):.1f} | P95={pct(age_ms_all, 95):.1f} | Max={max(age_ms_all):.1f}")
    print(f"Control Budget    : {BUDGET_MS:.2f} ms/tick | Saved trace -> {out_path}")


if __name__ == "__main__":
    main()
