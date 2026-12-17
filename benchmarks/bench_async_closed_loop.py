"""Benchmark Sync vs Async closed-loop action chunking with Oryon cluster isolation."""

from __future__ import annotations

import csv
import multiprocessing as mp
import os
import queue as pyqueue
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

INPUT_NAMES = ["camera1", "camera2", "state", "lang_tokens", "lang_attention_mask", "noise"]


def policy_worker(
    model_path: str,
    ref_path: str,
    worker_cores: list[int],
    req_q: mp.Queue,
    resp_q: mp.Queue,
) -> None:
    """Dedicated Cluster-0 worker running ORT INT4 with zero control-loop interference."""
    os.sched_setaffinity(0, set(worker_cores))

    ref = np.load(ref_path)
    base_feed = {k: ref[k] for k in INPUT_NAMES}
    noise_shape = ref["noise"].shape
    rng = np.random.default_rng(1234)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = len(worker_cores)
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
    # Warmup pass so first timed chunk reflects steady-state latency
    sess.run(["actions"], base_feed)
    resp_q.put(("READY", None))

    while True:
        item = req_q.get()
        if item is None:
            break
        obs_step, obs_ts = item
        feed = dict(base_feed)
        feed["noise"] = rng.standard_normal(noise_shape).astype(np.float32)

        t0 = time.perf_counter()
        actions = sess.run(["actions"], feed)[0][0]  # (chunk_size, action_dim)
        inf_ms = (time.perf_counter() - t0) * 1000.0
        resp_q.put(("CHUNK", (obs_step, obs_ts, actions, inf_ms)))


def run_closed_loop(
    tag: str,
    mode: str,
    fps: float,
    total_steps: int,
    worker_cores: list[int],
    ctrl_cores: list[int],
) -> dict:
    os.sched_setaffinity(0, set(ctrl_cores))
    model_path = f"artifacts/{tag}/int4/smolvla_int4.onnx"
    ref_path = f"artifacts/{tag}/reference_2cam.npz"

    ctx = mp.get_context("spawn")
    req_q: mp.Queue = ctx.Queue()
    resp_q: mp.Queue = ctx.Queue()
    proc = ctx.Process(
        target=policy_worker,
        args=(model_path, ref_path, worker_cores, req_q, resp_q),
        daemon=True,
    )
    proc.start()

    status, _ = resp_q.get()
    assert status == "READY"

    dt_target = 1.0 / fps
    # Bootstrap initial chunk before starting steady-state clock
    req_q.put((0, time.perf_counter()))
    _, (_, obs_ts0, chunk0, _) = resp_q.get()

    action_queue: list[tuple[np.ndarray, float]] = [(a, obs_ts0) for a in chunk0]
    buffered_next: tuple[np.ndarray, float] | None = None
    in_flight = False

    inf_times_ms: list[float] = []
    tick_dts_ms: list[float] = []
    obs_ages_ms: list[float] = []
    starved_ticks = 0
    stall_total_ms = 0.0
    skipped_actions = 0

    def dispatch(step_idx: int) -> None:
        nonlocal in_flight
        req_q.put((step_idx, time.perf_counter()))
        in_flight = True

    def poll_result(block: bool, current_step: int) -> None:
        nonlocal in_flight, buffered_next, action_queue, skipped_actions
        try:
            _, payload = resp_q.get(block=block)
        except pyqueue.Empty:
            return
        in_flight = False
        obs_step, obs_ts, chunk, inf_ms = payload
        inf_times_ms.append(inf_ms)

        if mode == "async_aligned":
            delay_steps = max(0, current_step - obs_step)
            if delay_steps < len(chunk):
                skipped_actions += delay_steps
                action_queue = [(a, obs_ts) for a in chunk[delay_steps:]]
            else:
                skipped_actions += len(chunk) - 1
                action_queue = [(chunk[-1], obs_ts)]
            dispatch(current_step)
        else:
            buffered_next = (chunk, obs_ts)

    t_start = time.perf_counter()
    prev_tick_t = t_start
    next_deadline = t_start

    # Kick off first background inference immediately for async modes
    if mode in ("async_refill", "async_aligned"):
        dispatch(0)

    for step in range(total_steps):
        # Pace to target control frequency
        now = time.perf_counter()
        if now < next_deadline:
            time.sleep(next_deadline - now)

        # Non-blocking check for completed background inference
        if in_flight:
            poll_result(block=False, current_step=step)

        # Swap buffered chunk or handle queue starvation
        if not action_queue:
            if buffered_next is not None:
                chunk, obs_ts = buffered_next
                buffered_next = None
                action_queue = [(a, obs_ts) for a in chunk]
                if mode == "async_refill" and not in_flight:
                    dispatch(step)
            else:
                starved_ticks += 1
                t_stall = time.perf_counter()
                if not in_flight:
                    dispatch(step)
                poll_result(block=True, current_step=step)
                stall_total_ms += (time.perf_counter() - t_stall) * 1000.0
                if buffered_next is not None:
                    chunk, obs_ts = buffered_next
                    buffered_next = None
                    action_queue = [(a, obs_ts) for a in chunk]
                    if mode == "async_refill" and not in_flight:
                        dispatch(step)

        _, action_obs_ts = action_queue.pop(0)
        tick_now = time.perf_counter()
        obs_ages_ms.append((tick_now - action_obs_ts) * 1000.0)
        if step > 0:
            tick_dts_ms.append((tick_now - prev_tick_t) * 1000.0)
        prev_tick_t = tick_now
        next_deadline = tick_now + dt_target

    elapsed_s = time.perf_counter() - t_start
    req_q.put(None)
    proc.join(timeout=5)

    return {
        "tag": tag,
        "mode": mode,
        "target_hz": fps,
        "effective_hz": round(total_steps / elapsed_s, 2),
        "starved_pct": round(100.0 * starved_ticks / total_steps, 2),
        "stall_total_ms": round(stall_total_ms, 1),
        "inf_p50_ms": round(float(np.median(inf_times_ms)), 1) if inf_times_ms else 0.0,
        "tick_p99_ms": round(float(np.percentile(tick_dts_ms, 99)), 1) if tick_dts_ms else 0.0,
        "obs_age_p50_ms": round(float(np.median(obs_ages_ms)), 1),
        "obs_age_max_ms": round(max(obs_ages_ms), 1),
        "chunks_completed": len(inf_times_ms),
    }


def main() -> None:
    worker_cores = [0, 1, 2, 3]  # Oryon Cluster 0 (12 MB shared L2)
    ctrl_cores = [4, 5, 6, 7]    # Oryon Cluster 1 (isolated control loop)

    scenarios = [
        ("v2_2cam_sdpa23_s4", "sync", 30.0, 150),
        ("v2_2cam_sdpa23_s4", "async_refill", 30.0, 150),
        ("v2_2cam_sdpa23_s4", "async_aligned", 30.0, 150),
        ("v2_2cam_sdpa23_s4", "async_aligned", 15.0, 100),
        ("v2_2cam_sdpa23_s10", "async_refill", 30.0, 150),
        ("v2_2cam_sdpa23_s10", "async_refill", 25.0, 150),
    ]

    rows: list[dict] = []
    hdr = (
        f"{'Model':<19} {'Mode':<14} {'TgtHz':>5} {'EffHz':>6} {'Starv%':>7} "
        f"{'Stall(ms)':>10} {'InfP50':>7} {'TickP99':>8} {'AgeP50':>7} {'AgeMax':>7}"
    )
    print(hdr)
    print("-" * len(hdr))

    for tag, mode, fps, steps in scenarios:
        r = run_closed_loop(tag, mode, fps, steps, worker_cores, ctrl_cores)
        rows.append(r)
        print(
            f"{r['tag']:<19} {r['mode']:<14} {r['target_hz']:>5.0f} {r['effective_hz']:>6.2f} "
            f"{r['starved_pct']:>6.2f}% {r['stall_total_ms']:>10.1f} {r['inf_p50_ms']:>7.1f} "
            f"{r['tick_p99_ms']:>8.1f} {r['obs_age_p50_ms']:>7.1f} {r['obs_age_max_ms']:>7.1f}"
        )
        time.sleep(2.0)

    out_csv = Path("results/closed_loop_async_oryon.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved -> {out_csv}")


if __name__ == "__main__":
    main()
