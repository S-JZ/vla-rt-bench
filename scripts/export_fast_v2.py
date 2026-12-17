"""Optimized 2-camera SmolVLA ONNX export + attention fusion + Gemm rewrite + INT4 MatMulNBits."""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from onnx import helper, numpy_helper
from onnxruntime.quantization.matmul_nbits_quantizer import (
    DefaultWeightOnlyQuantConfig,
    MatMulNBitsQuantizer,
)
from onnxruntime.quantization.quant_utils import load_model_with_shape_infer

MODEL_ID = "lerobot/smolvla_base"
TASK_PROMPT = "Put the blue cube in the green box."
INPUT_NAMES = ["camera1", "camera2", "state", "lang_tokens", "lang_attention_mask", "noise"]


class SmolVLA2CamWrapper(torch.nn.Module):
    """2-camera fixed-signature wrapper (drops dead camera3 cleanly)."""

    def __init__(self, policy: SmolVLAPolicy, img_keys: list[str], tok_key: str, mask_key: str) -> None:
        super().__init__()
        self.policy = policy
        self.img_keys = img_keys[:2]
        self.tok_key = tok_key
        self.mask_key = mask_key

    def forward(
        self,
        camera1: torch.Tensor,
        camera2: torch.Tensor,
        state: torch.Tensor,
        lang_tokens: torch.Tensor,
        lang_attention_mask: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        batch = {
            self.img_keys[0]: camera1,
            self.img_keys[1]: camera2,
            "observation.state": state,
            self.tok_key: lang_tokens,
            self.mask_key: lang_attention_mask,
        }
        return self.policy.predict_action_chunk(batch, noise=noise)


def patch_fast_attention(policy: SmolVLAPolicy, use_sdpa: bool) -> None:
    """Replace boolean torch.where masking with additive float mask (+ optional opset-23 SDPA)."""
    vlm_expert = policy.model.vlm_with_expert

    def fast_attention_forward(
        attention_mask, batch_size, head_dim, query_states, key_states, value_states
    ):
        num_att_heads = vlm_expert.num_attention_heads
        num_key_value_heads = vlm_expert.num_key_value_heads
        num_key_value_groups = num_att_heads // num_key_value_heads
        sequence_length = key_states.shape[1]

        key_states = (
            key_states[:, :, :, None, :]
            .expand(batch_size, sequence_length, num_key_value_heads, num_key_value_groups, head_dim)
            .reshape(batch_size, sequence_length, num_att_heads, head_dim)
        )
        value_states = (
            value_states[:, :, :, None, :]
            .expand(batch_size, sequence_length, num_key_value_heads, num_key_value_groups, head_dim)
            .reshape(batch_size, sequence_length, num_att_heads, head_dim)
        )

        q = query_states.to(dtype=torch.float32).transpose(1, 2)
        k = key_states.to(dtype=torch.float32).transpose(1, 2)
        v = value_states.to(dtype=torch.float32).transpose(1, 2)
        attn_bias = (attention_mask[:, None, :, :].to(dtype=torch.float32) - 1.0) * 1e9

        if use_sdpa:
            att_output = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=attn_bias, scale=head_dim**-0.5
            )
        else:
            att_weights = torch.matmul(q, k.transpose(2, 3)) * (head_dim**-0.5)
            probs = torch.nn.functional.softmax(att_weights + attn_bias, dim=-1)
            att_output = torch.matmul(probs, v)

        att_output = att_output.transpose(1, 2).reshape(batch_size, -1, num_att_heads * head_dim)
        return att_output.to(dtype=value_states.dtype)

    vlm_expert.eager_attention_forward = fast_attention_forward


def rewrite_gemm_to_matmul_add(model: onnx.ModelProto) -> int:
    graph = model.graph
    init_map = {init.name: init for init in graph.initializer}
    weight_cache: dict[tuple[str, int, float], str] = {}
    bias_cache: dict[tuple[str, float], str] = {}
    new_inits: list[onnx.TensorProto] = []
    new_nodes: list[onnx.NodeProto] = []
    rewritten = 0

    for idx, node in enumerate(graph.node):
        if node.op_type != "Gemm":
            new_nodes.append(node)
            continue
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        alpha = float(attrs.get("alpha", 1.0))
        beta = float(attrs.get("beta", 1.0))
        trans_a = int(attrs.get("transA", 0))
        trans_b = int(attrs.get("transB", 0))
        b_name = node.input[1]
        if trans_a != 0 or b_name not in init_map:
            new_nodes.append(node)
            continue

        w_key = (b_name, trans_b, alpha)
        if w_key not in weight_cache:
            b_arr = numpy_helper.to_array(init_map[b_name])
            if trans_b == 1:
                b_arr = np.ascontiguousarray(b_arr.T)
            if alpha != 1.0:
                b_arr = np.ascontiguousarray(b_arr * np.array(alpha, dtype=b_arr.dtype))
            new_b = f"{b_name}__gemm_t{trans_b}"
            new_inits.append(numpy_helper.from_array(b_arr, name=new_b))
            weight_cache[w_key] = new_b

        out_name = node.output[0]
        base = node.name or f"gemm_{idx}"
        if len(node.input) >= 3 and node.input[2]:
            c_name = node.input[2]
            if beta != 1.0 and c_name in init_map:
                b_key = (c_name, beta)
                if b_key not in bias_cache:
                    c_arr = np.ascontiguousarray(
                        numpy_helper.to_array(init_map[c_name]) * np.array(beta, dtype=np.float32)
                    )
                    new_c = f"{c_name}__gemm_beta"
                    new_inits.append(numpy_helper.from_array(c_arr, name=new_c))
                    bias_cache[b_key] = new_c
                c_name = bias_cache[b_key]
            mm_out = f"{out_name}__mm"
            new_nodes.append(helper.make_node("MatMul", [node.input[0], weight_cache[w_key]], [mm_out], name=f"{base}__mm"))
            new_nodes.append(helper.make_node("Add", [mm_out, c_name], [out_name], name=f"{base}__add"))
        else:
            new_nodes.append(helper.make_node("MatMul", [node.input[0], weight_cache[w_key]], [out_name], name=f"{base}__mm"))
        rewritten += 1

    del graph.node[:]
    graph.node.extend(new_nodes)
    graph.initializer.extend(new_inits)
    used = {inp for n in graph.node for inp in n.input} | {o.name for o in graph.output}
    kept = [init for init in graph.initializer if init.name in used]
    del graph.initializer[:]
    graph.initializer.extend(kept)
    return rewritten


def make_session(model_path: Path, threads: int = 4) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])


def dir_size_mb(path: Path) -> float:
    return sum(p.stat().st_size for p in path.glob("*")) / (1024 * 1024)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--attn-mode", choices=["sdpa23", "additive18"], default="sdpa23")
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()

    tag = args.tag or f"v2_2cam_{args.attn_mode}_s{args.num_steps}"
    base_dir = Path("artifacts") / tag
    raw_dir = base_dir / "raw"
    fp32_dir = base_dir / "fp32"
    int4_dir = base_dir / "int4"
    for d in (raw_dir, fp32_dir, int4_dir):
        d.mkdir(parents=True, exist_ok=True)
        for f in d.glob("*"):
            f.unlink()

    raw_path = raw_dir / "model.onnx"
    folded_path = fp32_dir / "folded.onnx"
    nogemm_path = fp32_dir / "smolvla_fp32.onnx"
    int4_path = int4_dir / "smolvla_int4.onnx"
    ref_path = base_dir / "reference_2cam.npz"

    print(f"[1/5] Loading {MODEL_ID} (2 cameras, empty_cameras=0, num_steps={args.num_steps})...")
    policy = SmolVLAPolicy.from_pretrained(MODEL_ID).to("cpu").float().eval()
    policy.config.empty_cameras = 0
    policy.config.num_steps = args.num_steps
    preprocess, _ = make_pre_post_processors(
        policy.config, MODEL_ID, preprocessor_overrides={"device_processor": {"device": "cpu"}}
    )

    gen = torch.Generator().manual_seed(42)
    img_keys = sorted(k for k in policy.config.input_features if k.startswith("observation.images."))
    frame = {
        "observation.state": torch.zeros(6, dtype=torch.float32),
        "task": TASK_PROMPT,
        img_keys[0]: torch.rand((3, 480, 640), generator=gen, dtype=torch.float32),
        img_keys[1]: torch.rand((3, 480, 640), generator=gen, dtype=torch.float32),
    }
    batch = preprocess(frame)
    tok_key = next(k for k in batch if "language" in k and "token" in k)
    mask_key = next(k for k in batch if "language" in k and "mask" in k)
    noise = torch.randn((1, policy.config.chunk_size, policy.config.max_action_dim), generator=gen, dtype=torch.float32)

    inputs = (
        batch[img_keys[0]].float().contiguous(),
        batch[img_keys[1]].float().contiguous(),
        batch["observation.state"].float().contiguous(),
        batch[tok_key].contiguous(),
        batch[mask_key].contiguous(),
        noise.contiguous(),
    )
    wrapper = SmolVLA2CamWrapper(policy, img_keys, tok_key, mask_key).eval()

    print("[2/5] Computing unmodified 2-camera PyTorch FP32 reference...")
    with torch.inference_mode():
        ref_out = wrapper(*inputs).detach().cpu().numpy()
    ref_dict = {n: t.detach().cpu().numpy() for n, t in zip(INPUT_NAMES, inputs, strict=True)}
    ref_dict["ref_actions"] = ref_out
    np.savez(ref_path, **ref_dict)

    use_sdpa = args.attn_mode == "sdpa23"
    opset = 23 if use_sdpa else 18
    patch_fast_attention(policy, use_sdpa=use_sdpa)

    # Verify patched PyTorch matches unmodified reference before exporting
    with torch.inference_mode():
        patched_out = wrapper(*inputs).detach().cpu().numpy()
    print(f"      Patched PyTorch parity ({args.attn_mode}) -> max_abs_diff={float(np.max(np.abs(patched_out - ref_out))):.6f}")

    print(f"[3/5] Exporting raw ONNX (opset={opset}, optimize=False)...")
    t0 = time.perf_counter()
    torch.onnx.export(
        wrapper,
        inputs,
        str(raw_path),
        dynamo=True,
        optimize=False,
        external_data=True,
        input_names=INPUT_NAMES,
        output_names=["actions"],
        opset_version=opset,
    )
    print(f"      Exported raw in {time.perf_counter() - t0:.1f}s")
    del policy, wrapper

    print("[4/5] Constant-folding in ORT C++ & rewriting Gemm -> MatMul + Add...")
    t1 = time.perf_counter()
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opts.optimized_model_filepath = str(folded_path)
    opts.add_session_config_entry("session.optimized_model_external_initializers_file_name", f"{folded_path.name}.data")
    ort.InferenceSession(str(raw_path), sess_options=opts, providers=["CPUExecutionProvider"])

    for f in raw_dir.glob("*"):
        f.unlink(missing_ok=True)
    model = onnx.load(str(folded_path), load_external_data=True)
    rewritten = rewrite_gemm_to_matmul_add(model)
    onnx.save_model(
        model,
        str(nogemm_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=f"{nogemm_path.name}.data",
        size_threshold=1024,
    )
    del model
    # Remove intermediate folded files to save disk
    for f in (folded_path, folded_path.with_name(f"{folded_path.name}.data")):
        f.unlink(missing_ok=True)
    print(f"      Folded + rewrote {rewritten} Gemm nodes in {time.perf_counter() - t1:.1f}s")

    feed = {k: ref_dict[k] for k in INPUT_NAMES}
    sess_fp32 = make_session(nogemm_path, threads=4)
    fp32_out = sess_fp32.run(["actions"], feed)[0]
    print(f"      FP32 ONNX Parity -> max_abs_diff={float(np.max(np.abs(fp32_out - ref_out))):.6f}")
    del sess_fp32

    print("[5/5] Quantizing to INT4 MatMulNBits (block_size=32, accuracy_level=4)...")
    t2 = time.perf_counter()
    model_inf = load_model_with_shape_infer(nogemm_path)
    algo = DefaultWeightOnlyQuantConfig(block_size=32, is_symmetric=True, accuracy_level=4)
    quant = MatMulNBitsQuantizer(model_inf, algo_config=algo)
    quant.process()
    op_counts = Counter(n.op_type for n in quant.model.model.graph.node)
    quant.model.save_model_to_file(str(int4_path), True)
    for f in fp32_dir.glob("*"):
        f.unlink(missing_ok=True)
    print(f"      Quantized in {time.perf_counter() - t2:.1f}s ({dir_size_mb(int4_dir):.1f} MB)")

    sess_q = make_session(int4_path, threads=4)
    q_out = sess_q.run(["actions"], feed)[0]
    report = {
        "tag": tag,
        "attn_mode": args.attn_mode,
        "num_steps": args.num_steps,
        "int4_dir_mb": round(dir_size_mb(int4_dir), 1),
        "op_counts": {k: op_counts[k] for k in ("MatMulNBits", "Attention", "Where", "Gemm", "Conv", "IsNaN")},
        "mae_vs_torch_fp32": round(float(np.mean(np.abs(q_out - ref_out))), 5),
        "max_abs_diff": round(float(np.max(np.abs(q_out - ref_out))), 5),
    }
    (base_dir / "report.json").write_text(json.dumps(report, indent=2))
    print("      Report:", json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
