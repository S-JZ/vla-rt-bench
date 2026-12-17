"""Export SmolVLA to FP32 ONNX (fast C++ folding), verify parity, and quantize to INT4 MatMulNBits."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from onnxruntime.quantization.matmul_nbits_quantizer import (
    DefaultWeightOnlyQuantConfig,
    MatMulNBitsQuantizer,
)
from onnxruntime.quantization.quant_utils import load_model_with_shape_infer

MODEL_ID = "lerobot/smolvla_base"
TASK_PROMPT = "Put the blue cube in the green box."


class SmolVLAOnnxWrapper(torch.nn.Module):
    """Fixed-signature wrapper around predict_action_chunk with explicit flow-matching noise."""

    def __init__(
        self,
        policy: SmolVLAPolicy,
        img_keys: list[str],
        lang_token_key: str,
        lang_mask_key: str,
    ) -> None:
        super().__init__()
        self.policy = policy
        self.img_keys = img_keys
        self.lang_token_key = lang_token_key
        self.lang_mask_key = lang_mask_key

    def forward(
        self,
        camera1: torch.Tensor,
        camera2: torch.Tensor,
        camera3: torch.Tensor,
        state: torch.Tensor,
        lang_tokens: torch.Tensor,
        lang_attention_mask: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        batch = {
            self.img_keys[0]: camera1,
            self.img_keys[1]: camera2,
            self.img_keys[2]: camera3,
            "observation.state": state,
            self.lang_token_key: lang_tokens,
            self.lang_mask_key: lang_attention_mask,
        }
        return self.policy.predict_action_chunk(batch, noise=noise)


def build_reference_inputs(policy: SmolVLAPolicy, preprocess):
    gen = torch.Generator().manual_seed(42)
    img_keys = sorted(k for k in policy.config.input_features if k.startswith("observation.images."))
    assert len(img_keys) == 3, f"Expected 3 camera keys for smolvla_base, found {img_keys}"

    front = torch.rand((3, 480, 640), generator=gen, dtype=torch.float32)
    wrist = torch.rand((3, 480, 640), generator=gen, dtype=torch.float32)
    frame = {
        "observation.state": torch.zeros(6, dtype=torch.float32),
        "task": TASK_PROMPT,
        img_keys[0]: front,
        img_keys[1]: wrist,
        img_keys[2]: torch.zeros_like(front),
    }
    batch = preprocess(frame)

    lang_token_key = next(k for k in batch if "language" in k and "token" in k)
    lang_mask_key = next(k for k in batch if "language" in k and "mask" in k)
    noise = torch.randn(
        (1, policy.config.chunk_size, policy.config.max_action_dim),
        generator=gen,
        dtype=torch.float32,
    )

    inputs = (
        batch[img_keys[0]].float().contiguous(),
        batch[img_keys[1]].float().contiguous(),
        batch[img_keys[2]].float().contiguous(),
        batch["observation.state"].float().contiguous(),
        batch[lang_token_key].contiguous(),
        batch[lang_mask_key].contiguous(),
        noise.contiguous(),
    )
    return inputs, img_keys, lang_token_key, lang_mask_key


def fold_constants_with_ort(src_path: Path, dst_path: Path) -> None:
    """Fold Transpose(W) and static subgraphs in C++ via ORT_ENABLE_BASIC."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    opts.optimized_model_filepath = str(dst_path)
    opts.add_session_config_entry(
        "session.optimized_model_external_initializers_file_name",
        f"{dst_path.name}.data",
    )
    ort.InferenceSession(str(src_path), sess_options=opts, providers=["CPUExecutionProvider"])


def make_ort_session(model_path: Path, threads: int = 4) -> ort.InferenceSession:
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
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--accuracy-level", type=int, default=4)
    parser.add_argument("--skip-export", action="store_true")
    args = parser.parse_args()

    raw_path = Path("artifacts/onnx_raw/smolvla_raw.onnx")
    fp32_path = Path("artifacts/onnx_fp32/smolvla_fp32.onnx")
    int4_path = Path("artifacts/onnx_int4/smolvla_int4.onnx")
    ref_path = Path("artifacts/reference_io.npz")
    for p in (raw_path, fp32_path, int4_path):
        p.parent.mkdir(parents=True, exist_ok=True)

    input_names = [
        "camera1",
        "camera2",
        "camera3",
        "state",
        "lang_tokens",
        "lang_attention_mask",
        "noise",
    ]

    if not args.skip_export:
        print(f"[1/5] Loading {MODEL_ID} in pure FP32...")
        policy = SmolVLAPolicy.from_pretrained(MODEL_ID).to("cpu").float().eval()
        preprocess, _ = make_pre_post_processors(
            policy.config,
            MODEL_ID,
            preprocessor_overrides={"device_processor": {"device": "cpu"}},
        )
        inputs, img_keys, tok_key, mask_key = build_reference_inputs(policy, preprocess)
        wrapper = SmolVLAOnnxWrapper(policy, img_keys, tok_key, mask_key).eval()

        print("[2/5] Computing PyTorch FP32 reference output...")
        with torch.inference_mode():
            ref_out = wrapper(*inputs).detach().cpu().numpy()

        ref_dict = {name: t.detach().cpu().numpy() for name, t in zip(input_names, inputs, strict=True)}
        ref_dict["ref_actions"] = ref_out
        np.savez(ref_path, **ref_dict)
        print(f"      Reference shape: {ref_out.shape} | Saved -> {ref_path}")

        print("[3/5] Exporting raw ONNX (dynamo=True, optimize=False, opset=18)...")
        t0 = time.perf_counter()
        torch.onnx.export(
            wrapper,
            inputs,
            str(raw_path),
            dynamo=True,
            optimize=False,
            external_data=True,
            input_names=input_names,
            output_names=["actions"],
            opset_version=18,
        )
        print(f"      Exported raw graph in {time.perf_counter() - t0:.1f}s ({dir_size_mb(raw_path.parent):.1f} MB)")
        del policy, wrapper

        print("[4/5] Constant-folding via ORT C++ (ORT_ENABLE_BASIC)...")
        t_fold = time.perf_counter()
        fold_constants_with_ort(raw_path, fp32_path)
        print(f"      Folded FP32 graph in {time.perf_counter() - t_fold:.1f}s ({dir_size_mb(fp32_path.parent):.1f} MB)")

        sess_fp32 = make_ort_session(fp32_path, threads=4)
        feed = {k: ref_dict[k] for k in input_names}
        ort_out = sess_fp32.run(["actions"], feed)[0]
        max_diff = float(np.max(np.abs(ort_out - ref_out)))
        mae = float(np.mean(np.abs(ort_out - ref_out)))
        passed = bool(np.allclose(ort_out, ref_out, atol=1e-3, rtol=1e-3))
        print(f"      FP32 Parity -> passed={passed} | max_abs_diff={max_diff:.6f} | mae={mae:.6f}")
        del sess_fp32

    print(f"[5/5] Quantizing FP32 ONNX -> INT4 MatMulNBits (block_size={args.block_size}, accuracy_level={args.accuracy_level})...")
    t1 = time.perf_counter()
    model = load_model_with_shape_infer(fp32_path)
    algo_config = DefaultWeightOnlyQuantConfig(
        block_size=args.block_size,
        is_symmetric=True,
        accuracy_level=args.accuracy_level,
    )
    quant = MatMulNBitsQuantizer(model, algo_config=algo_config)
    quant.process()
    nbits_nodes = sum(1 for n in quant.model.model.graph.node if n.op_type == "MatMulNBits")
    quant.model.save_model_to_file(str(int4_path), True)
    print(
        f"      Saved {int4_path} in {time.perf_counter() - t1:.1f}s "
        f"({dir_size_mb(int4_path.parent):.1f} MB | MatMulNBits nodes: {nbits_nodes})"
    )

    ref_npz = np.load(ref_path)
    feed = {k: ref_npz[k] for k in input_names}
    ref_out = ref_npz["ref_actions"]
    sess_int4 = make_ort_session(int4_path, threads=4)
    int4_out = sess_int4.run(["actions"], feed)[0]
    report = {
        "matmul_nbits_nodes": nbits_nodes,
        "fp32_dir_mb": round(dir_size_mb(fp32_path.parent), 1),
        "int4_dir_mb": round(dir_size_mb(int4_path.parent), 1),
        "int4_mae_vs_torch_fp32": float(np.mean(np.abs(int4_out - ref_out))),
        "int4_max_abs_diff": float(np.max(np.abs(int4_out - ref_out))),
        "output_shape": list(int4_out.shape),
    }
    Path("artifacts/quant_report.json").write_text(json.dumps(report, indent=2))
    print("      INT4 Report:", json.dumps(report))


if __name__ == "__main__":
    main()
