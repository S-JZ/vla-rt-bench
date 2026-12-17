"""End-to-end closed-loop benchmark: SO-101 MuJoCo (Cluster 1) + ONNX INT4 SmolVLA (Cluster 0)."""

from __future__ import annotations

import csv
import multiprocessing as mp
import os
import queue as pyqueue
import time
from pathlib import Path

# Keep OSMesa/llvmpipe and BLAS confined before importing mujoco/torch
os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("LP_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import onnxruntime as ort
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs import HubEnvConfig, make_env
from lerobot.policies.factory import make_pre_post_processors

MODEL_ID = "lerobot/smolvla_base"
ENV_ID = "lerobot/so101-blue-cube-mujoco"
TASK_PROMPT = "Put the blue cube in the green box."


def to_chw_float(img: np.ndarray | torch.Tensor) -> torch.Tensor:
    t = torch.as_tensor(img)
    if t.ndim == 4:
        t = t[0]
    if t.shape[-1] == 3:
        t = t.permute(2, 0, 1)
    t = t.to(dtype=torch.float32)
    if t.max() > 1.0:
        t = t / 255.0
    return t.contiguous()


def preprocess_obs(obs: dict, preprocess, img_keys_2cam: list[str], tok_key: str, mask_key: str) -> dict[str, np.ndarray]:
    """Run real LeRobot preprocessing on live MuJoCo frames -> ONNX feed dict (minus noise)."""
    front = to_chw_float(obs["observation.images.front"])
    wrist = to_chw_float(obs["observation.images.wrist"])
    state = torch.as_tensor(obs["observation.state"], dtype=torch.float32)
    if state.ndim == 2:
        state = state[0]

    frame = {
        "observation.state": state,
        "task": TASK_PROMPT,
        img_keys_2cam[0]: front,
        img_keys_2cam[1]: wrist,
    }
    batch = preprocess(frame)
    return {
        "camera1": batch[img_keys_2cam[0]].float().contiguous().numpy(),
        "camera2": batch[img_keys_2cam[1]].float().contiguous().numpy(),
        "state": batch["observation.state"].float().contiguous().numpy(),
        "lang_tokens": batch[tok_key].contiguous().numpy(),
        "lang_attention_mask": batch[mask_key].contiguous().numpy(),
    }


def policy_worker(
    model_path: str,
    noise_shape: tuple[int, ...],
    worker_cores: list[int],
    req_q: mp.Queue,
    resp_q: mp.Queue,
) -> None:
    """Isolated Cluster-0 process running ORT INT4 inference."""
    os.sched_setaffinity(0, set(worker_cores))
    rng = np.random.default_rng(1234)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = len(worker_cores)
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
    resp_q.put(("READY", None))

    while True:
        item = req_q.get()
        if item is None:
            break
        obs_step, obs_ts_ns, send_ts_ns, feed = item
        recv_ts_ns = time.perf_counter_ns()

        feed["noise"] = rng.standard_normal(noise_shape).astype(np.float32)
        t0_ns = time.perf_counter_ns()
        raw_chunk = sess.run(["actions"], feed)[0]  # (1, chunk_size, action_dim)
        t1_ns = time.perf_counter_ns()

        resp_q.put(
            (
                "CHUNK",
                (
                    obs_step,
                    obs_ts_ns,
                    raw_chunk,
                    (recv_ts_ns - send_ts_ns) / 1e6,  # ipc_in_ms
                    (t1_ns - t0_ns) / 1e6,            # infer_ms
                    t1_ns,                            # worker_done_ns
                ),
            )
        )


def pct(vals: list[float], p: float) -> float:
    return float(np.percentile(vals, p)) if vals else 0.0


def run_mujoco_scenario(
    env,
    preprocess,
    postprocess,
    img_keys_2cam: list[str],
    tok_key: str,
    mask_key: str,
    noise_shape: tuple[int, ...],
    action_dim: int,
    tag: str,
    mode: str,
    fps: float,
    total_steps: int,
    worker_cores: list[int],
) -> dict:
    model_path = f"artifacts/{tag}/int4/smolvla_int4.onnx"

    ctx = mp.get_context("spawn")
    req_q: mp.Queue = ctx.Queue()
    resp_q: mp.Queue = ctx.Queue()
    proc = ctx.Process(
        target=policy_worker,
        args=(model_path, noise_shape, worker_cores, req_q, resp_q),
        daemon=True,
    )
    proc.start()
    status, _ = resp_q.get()
    assert status == "READY"

    obs, _ = env.reset(seed=42)

    def submit_obs(step_idx: int, current_obs: dict) -> float:
        t_obs_ns = time.perf_counter_ns()
        t_p0 = time.perf_counter_ns()
        feed = preprocess_obs(current_obs, preprocess, img_keys_2cam, tok_key, mask_key)
        pre_ms = (time.perf_counter_ns() - t_p0) / 1e6
        req_q.put((step_idx, t_obs_ns, time.perf_counter_ns(), feed))
        return pre_ms

    def postprocess_chunk(raw_chunk: np.ndarray) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter_ns()
        chunk_post = postprocess(torch.from_numpy(raw_chunk))
        actions = torch.as_tensor(chunk_post).detach().cpu().numpy()
        if actions.ndim == 3:
            actions = actions[0]
        return actions[:, :action_dim].astype(np.float32), (time.perf_counter_ns() - t0) / 1e6

    # Warmup 1 pass + bootstrap initial chunk before steady-state clock
    submit_obs(0, obs)
    resp_q.get()
    submit_obs(0, obs)
    _, (_, obs_ts0_ns, raw0, _, _, _) = resp_q.get()
    chunk0, _ = postprocess_chunk(raw0)

    action_queue: list[tuple[np.ndarray, int, bool]] = [
        (a, obs_ts0_ns, i == 0) for i, a in enumerate(chunk0)
    ]
    buffered_next: tuple[np.ndarray, int] | None = None
    in_flight = False

    pre_times_ms: list[float] = []
    post_times_ms: list[float] = []
    ipc_times_ms: list[float] = []
    inf_times_ms: list[float] = []
    env_step_ms: list[float] = []
    tick_dts_ms: list[float] = []
    obs_ages_ms: list[float] = []
    exec_actions: list[np.ndarray] = []
    seam_jumps: list[float] = []

    starved_ticks = 0
    stall_total_ms = 0.0
    max_reward = -1e9
    total_reward = 0.0

    def dispatch(step_idx: int) -> None:
        nonlocal in_flight
        pre_ms = submit_obs(step_idx, obs)
        pre_times_ms.append(pre_ms)
        in_flight = True

    def poll_result(block: bool, current_step: int) -> None:
        nonlocal in_flight, buffered_next, action_queue
        try:
            _, payload = resp_q.get(block=block)
        except pyqueue.Empty:
            return
        recv_ctrl_ns = time.perf_counter_ns()
        in_flight = False
        obs_step, obs_ts_ns, raw_chunk, ipc_in_ms, inf_ms, worker_done_ns = payload
        ipc_out_ms = max(0.0, (recv_ctrl_ns - worker_done_ns) / 1e6)
        actions, post_ms = postprocess_chunk(raw_chunk)

        ipc_times_ms.append(ipc_in_ms + ipc_out_ms)
        inf_times_ms.append(inf_ms)
        post_times_ms.append(post_ms)

        if mode == "async_aligned":
            delay = max(0, current_step - obs_step)
            sliced = actions[delay:] if delay < len(actions) else actions[-1:]
            action_queue = [(a, obs_ts_ns, i == 0) for i, a in enumerate(sliced)]
            dispatch(current_step)
        else:
            buffered_next = (actions, obs_ts_ns)

    dt_target = 1.0 / fps
    t_start = time.perf_counter()
    prev_tick_t = t_start
    next_deadline = t_start

    if mode in ("async_refill", "async_aligned"):
        dispatch(0)

    for step in range(total_steps):
        now = time.perf_counter()
        if now < next_deadline:
            time.sleep(next_deadline - now)

        if in_flight:
            poll_result(block=False, current_step=step)

        if not action_queue:
            if buffered_next is not None:
                chunk, obs_ts_ns = buffered_next
                buffered_next = None
                action_queue = [(a, obs_ts_ns, i == 0) for i, a in enumerate(chunk)]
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
                    chunk, obs_ts_ns = buffered_next
                    buffered_next = None
                    action_queue = [(a, obs_ts_ns, i == 0) for i, a in enumerate(chunk)]
                    if mode == "async_refill" and not in_flight:
                        dispatch(step)

        act_vec, act_obs_ts_ns, is_chunk_start = action_queue.pop(0)
        if is_chunk_start and exec_actions:
            seam_jumps.append(float(np.linalg.norm(act_vec - exec_actions[-1])))
        exec_actions.append(act_vec)

        t_env0 = time.perf_counter_ns()
        obs, reward, term, trunc, info = env.step(act_vec[None, :])
        env_step_ms.append((time.perf_counter_ns() - t_env0) / 1e6)

        rew = float(np.asarray(reward).ravel()[0])
        total_reward += rew
        max_reward = max(max_reward, rew)

        tick_now = time.perf_counter()
        obs_ages_ms.append((time.perf_counter_ns() - act_obs_ts_ns) / 1e6)
        if step > 0:
            tick_dts_ms.append((tick_now - prev_tick_t) * 1000.0)
        prev_tick_t = tick_now
        next_deadline = tick_now + dt_target

        if bool(np.any(term)) or bool(np.any(trunc)):
            obs, _ = env.reset(seed=42)

    elapsed_s = time.perf_counter() - t_start
    req_q.put(None)
    proc.join(timeout=5)

    act_arr = np.stack(exec_actions, axis=0)
    vel = np.diff(act_arr, axis=0)
    acc = np.diff(vel, axis=0)
    step_delta_l2 = float(np.mean(np.linalg.norm(vel, axis=-1))) if len(vel) else 0.0
    jerk_l2 = float(np.mean(np.linalg.norm(acc, axis=-1))) if len(acc) else 0.0
    seam_jump_l2 = float(np.mean(seam_jumps)) if seam_jumps else 0.0

    return {
        "tag": tag,
        "mode": mode,
        "target_hz": fps,
        "effective_hz": round(total_steps / elapsed_s, 2),
        "starved_pct": round(100.0 * starved_ticks / total_steps, 2),
        "stall_ms": round(stall_total_ms, 1),
        "env_p50_ms": round(pct(env_step_ms, 50), 2),
        "pre_p50_ms": round(pct(pre_times_ms, 50), 2),
        "ipc_p50_ms": round(pct(ipc_times_ms, 50), 2),
        "inf_p50_ms": round(pct(inf_times_ms, 50), 1),
        "post_p50_ms": round(pct(post_times_ms, 50), 2),
        "tick_p99_ms": round(pct(tick_dts_ms, 99), 1),
        "obs_age_p50_ms": round(pct(obs_ages_ms, 50), 1),
        "step_delta_l2": round(step_delta_l2, 4),
        "seam_jump_l2": round(seam_jump_l2, 4),
        "jerk_l2": round(jerk_l2, 4),
        "max_reward": round(max_reward, 4),
    }


def main() -> None:
    worker_cores = [0, 1, 2, 3]  # Oryon Cluster 0: ONNX Runtime INT4
    ctrl_cores = [4, 5, 6, 7]    # Oryon Cluster 1: MuJoCo + OSMesa + pre/postprocess
    os.sched_setaffinity(0, set(ctrl_cores))
    torch.set_num_threads(len(ctrl_cores))

    print(f"[init] Loading config & processors for {MODEL_ID} (no PyTorch weights)...")
    cfg = PreTrainedConfig.from_pretrained(MODEL_ID)
    cfg.device = "cpu"
    preprocess, postprocess = make_pre_post_processors(
        cfg, MODEL_ID, preprocessor_overrides={"device_processor": {"device": "cpu"}}
    )
    img_keys_2cam = sorted(k for k in cfg.input_features if k.startswith("observation.images."))[:2]
    noise_shape = (1, cfg.chunk_size, cfg.max_action_dim)

    print(f"[init] Loading {ENV_ID} (MUJOCO_GL={os.environ['MUJOCO_GL']}) on Cluster 1 {ctrl_cores}...")
    envs = make_env(HubEnvConfig(hub_path=ENV_ID, trust_remote_code=True), n_envs=1)
    env = next(iter(next(iter(envs.values())).values()))
    action_dim = env.action_space.shape[-1]

    # Discover exact tokenizer keys once on initial frame
    obs0, _ = env.reset(seed=42)
    probe_batch = preprocess(
        {
            "observation.state": torch.as_tensor(obs0["observation.state"], dtype=torch.float32).squeeze(0),
            "task": TASK_PROMPT,
            img_keys_2cam[0]: to_chw_float(obs0["observation.images.front"]),
            img_keys_2cam[1]: to_chw_float(obs0["observation.images.wrist"]),
        }
    )
    tok_key = next(k for k in probe_batch if "language" in k and "token" in k)
    mask_key = next(k for k in probe_batch if "language" in k and "mask" in k)

    scenarios = [
        ("v2_2cam_sdpa23_s4", "sync", 30.0, 150),
        ("v2_2cam_sdpa23_s4", "async_refill", 30.0, 150),
        ("v2_2cam_sdpa23_s4", "async_aligned", 15.0, 100),
        ("v2_2cam_sdpa23_s10", "async_refill", 25.0, 150),
    ]

    rows: list[dict] = []
    hdr = (
        f"{'Model':<19} {'Mode':<13} {'Tgt':>3} {'EffHz':>6} {'Stv%':>6} "
        f"{'Env50':>6} {'Pre50':>6} {'IPC50':>6} {'Inf50':>7} {'Post':>5} "
        f"{'Tck99':>6} {'Seam':>6} {'Jerk':>6} {'Rew':>5}"
    )
    print("\n" + hdr)
    print("-" * len(hdr))

    for tag, mode, fps, steps in scenarios:
        r = run_mujoco_scenario(
            env=env,
            preprocess=preprocess,
            postprocess=postprocess,
            img_keys_2cam=img_keys_2cam,
            tok_key=tok_key,
            mask_key=mask_key,
            noise_shape=noise_shape,
            action_dim=action_dim,
            tag=tag,
            mode=mode,
            fps=fps,
            total_steps=steps,
            worker_cores=worker_cores,
        )
        rows.append(r)
        print(
            f"{r['tag']:<19} {r['mode']:<13} {r['target_hz']:>3.0f} {r['effective_hz']:>6.2f} "
            f"{r['starved_pct']:>5.1f}% {r['env_p50_ms']:>6.1f} {r['pre_p50_ms']:>6.1f} "
            f"{r['ipc_p50_ms']:>6.1f} {r['inf_p50_ms']:>7.1f} {r['post_p50_ms']:>5.2f} "
            f"{r['tick_p99_ms']:>6.1f} {r['seam_jump_l2']:>6.3f} {r['jerk_l2']:>6.3f} {r['max_reward']:>5.2f}"
        )
        time.sleep(2.0)

    env.close()

    out_csv = Path("results/mujoco_closed_loop_oryon.csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved -> {out_csv}")


if __name__ == "__main__":
    main()
