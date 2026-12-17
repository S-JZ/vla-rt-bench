"""Rewrite constant-weight Gemm -> MatMul + Add so MatMulNBitsQuantizer packs SigLIP/biased linears."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort
from onnxruntime.quantization.matmul_nbits_quantizer import (
    DefaultWeightOnlyQuantConfig,
    MatMulNBitsQuantizer,
)
from onnxruntime.quantization.quant_utils import load_model_with_shape_infer

INPUT_NAMES = [
    "camera1",
    "camera2",
    "camera3",
    "state",
    "lang_tokens",
    "lang_attention_mask",
    "noise",
]


def get_attr_map(node: onnx.NodeProto) -> dict:
    attrs = {}
    for a in node.attribute:
        attrs[a.name] = helper.get_attribute_value(a)
    return attrs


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

        attrs = get_attr_map(node)
        alpha = float(attrs.get("alpha", 1.0))
        beta = float(attrs.get("beta", 1.0))
        trans_a = int(attrs.get("transA", 0))
        trans_b = int(attrs.get("transB", 0))

        b_name = node.input[1]
        if trans_a != 0 or b_name not in init_map:
            new_nodes.append(node)
            continue

        # Pre-transpose (and scale by alpha if needed), deduplicating shared weights across cameras
        w_key = (b_name, trans_b, alpha)
        if w_key not in weight_cache:
            b_arr = numpy_helper.to_array(init_map[b_name])
            if trans_b == 1:
                b_arr = np.ascontiguousarray(b_arr.T)
            if alpha != 1.0:
                b_arr = np.ascontiguousarray(b_arr * np.array(alpha, dtype=b_arr.dtype))
            new_b_name = f"{b_name}__gemm_t{trans_b}"
            new_inits.append(numpy_helper.from_array(b_arr, name=new_b_name))
            weight_cache[w_key] = new_b_name

        mm_weight = weight_cache[w_key]
        out_name = node.output[0]
        base = node.name or f"gemm_{idx}"
        has_bias = len(node.input) >= 3 and bool(node.input[2])

        if has_bias:
            c_name = node.input[2]
            if beta != 1.0 and c_name in init_map:
                b_key = (c_name, beta)
                if b_key not in bias_cache:
                    c_arr = numpy_helper.to_array(init_map[c_name])
                    c_arr = np.ascontiguousarray(c_arr * np.array(beta, dtype=c_arr.dtype))
                    new_c_name = f"{c_name}__gemm_beta"
                    new_inits.append(numpy_helper.from_array(c_arr, name=new_c_name))
                    bias_cache[b_key] = new_c_name
                c_name = bias_cache[b_key]

            mm_out = f"{out_name}__mm"
            new_nodes.append(helper.make_node("MatMul", [node.input[0], mm_weight], [mm_out], name=f"{base}__mm"))
            new_nodes.append(helper.make_node("Add", [mm_out, c_name], [out_name], name=f"{base}__add"))
        else:
            new_nodes.append(helper.make_node("MatMul", [node.input[0], mm_weight], [out_name], name=f"{base}__mm"))

        rewritten += 1

    del graph.node[:]
    graph.node.extend(new_nodes)
    graph.initializer.extend(new_inits)

    # Prune dead original Gemm B initializers so they don't bloat external data
    used = {inp for n in graph.node for inp in n.input} | {o.name for o in graph.output}
    kept = [init for init in graph.initializer if init.name in used]
    del graph.initializer[:]
    graph.initializer.extend(kept)
    return rewritten


def dir_size_mb(path: Path) -> float:
    return sum(p.stat().st_size for p in path.glob("*")) / (1024 * 1024)


def make_session(model_path: Path, threads: int = 4) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])


def main() -> None:
    fp32_path = Path("artifacts/onnx_fp32/smolvla_fp32.onnx")
    nogemm_dir = Path("artifacts/onnx_fp32_nogemm")
    int4_dir = Path("artifacts/onnx_int4_full")
    nogemm_path = nogemm_dir / "smolvla_fp32_nogemm.onnx"
    int4_path = int4_dir / "smolvla_int4_full.onnx"

    for d in (nogemm_dir, int4_dir):
        d.mkdir(parents=True, exist_ok=True)
        for old in d.glob("*"):
            old.unlink()

    print("[1/3] Loading FP32 ONNX and rewriting Gemm -> MatMul + Add...")
    t0 = time.perf_counter()
    model = onnx.load(str(fp32_path), load_external_data=True)
    rewritten = rewrite_gemm_to_matmul_add(model)
    remaining_gemm = sum(1 for n in model.graph.node if n.op_type == "Gemm")
    onnx.save_model(
        model,
        str(nogemm_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=f"{nogemm_path.name}.data",
        size_threshold=1024,
    )
    del model
    print(f"      Rewrote {rewritten} Gemm nodes (remaining Gemm: {remaining_gemm}) in {time.perf_counter() - t0:.1f}s")

    # Verify rewritten FP32 graph still matches PyTorch reference
    ref_npz = np.load("artifacts/reference_io.npz")
    feed = {k: ref_npz[k] for k in INPUT_NAMES}
    ref_out = ref_npz["ref_actions"]
    sess_ng = make_session(nogemm_path, threads=4)
    ng_out = sess_ng.run(["actions"], feed)[0]
    print(f"      No-Gemm FP32 Parity -> max_abs_diff={float(np.max(np.abs(ng_out - ref_out))):.6f}")
    del sess_ng

    print("[2/3] Running shape inference & INT4 MatMulNBits quantization...")
    t1 = time.perf_counter()
    model_inf = load_model_with_shape_infer(nogemm_path)
    algo_config = DefaultWeightOnlyQuantConfig(block_size=32, is_symmetric=True, accuracy_level=4)
    quant = MatMulNBitsQuantizer(model_inf, algo_config=algo_config)
    quant.process()
    nbits_nodes = sum(1 for n in quant.model.model.graph.node if n.op_type == "MatMulNBits")
    quant.model.save_model_to_file(str(int4_path), True)
    print(
        f"      Saved {int4_path} in {time.perf_counter() - t1:.1f}s "
        f"({dir_size_mb(int4_dir):.1f} MB | MatMulNBits nodes: {nbits_nodes})"
    )

    print("[3/3] Checking full-INT4 numerical parity...")
    sess_q = make_session(int4_path, threads=4)
    q_out = sess_q.run(["actions"], feed)[0]
    report = {
        "rewritten_gemm_nodes": rewritten,
        "matmul_nbits_nodes": nbits_nodes,
        "int4_full_dir_mb": round(dir_size_mb(int4_dir), 1),
        "mae_vs_torch_fp32": round(float(np.mean(np.abs(q_out - ref_out))), 5),
        "max_abs_diff": round(float(np.max(np.abs(q_out - ref_out))), 5),
    }
    Path("artifacts/quant_full_report.json").write_text(json.dumps(report, indent=2))
    print("      Full-INT4 Report:", json.dumps(report))


if __name__ == "__main__":
    main()
