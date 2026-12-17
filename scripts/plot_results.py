"""Generate publication-ready benchmark charts from results/*.csv into figures/."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path("results")
FIGURES = Path("figures")
FIGURES.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "figure.dpi": 180,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
    }
)


def read_csv(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open() as f:
        return list(csv.DictReader(f))


def plot_waterfall() -> None:
    cpu_rows = read_csv("cpu_tuning_oryon.csv")
    t4_rows = read_csv("onnx_oryon_t4.csv")
    ab_rows = read_csv("onnx_v2_steps_ablation.csv")

    stock_bf16 = next(float(r["p50_ms"]) for r in cpu_rows if r["mode"] == "default_bf16" and r["threads"] == "12")
    fp32_4t_unpin = next(float(r["p50_ms"]) for r in cpu_rows if r["mode"] == "pure_fp32" and r["threads"] == "4")
    ort_int4_partial = next(float(r["p50_ms"]) for r in t4_rows if r["model"] == "smolvla_int4")
    s10 = next(float(r["p50_ms"]) for r in ab_rows if r["num_steps"] == "10")
    s5 = next(float(r["p50_ms"]) for r in ab_rows if r["num_steps"] == "5")
    s4 = next(float(r["p50_ms"]) for r in ab_rows if r["num_steps"] == "4")

    stages = [
        ("Stock PyTorch\nbf16 (12t)", stock_bf16, "#94a3b8"),
        ("PyTorch FP32\n(4t unpinned)", fp32_4t_unpin, "#64748b"),
        ("PyTorch FP32\n(4t Cluster 0)", 5960.6, "#475569"),
        ("ORT INT4 partial\n(257 Gemm FP32)", ort_int4_partial, "#f59e0b"),
        ("ORT INT4 full\n(0 Gemm, 3-cam)", 3752.1, "#ea580c"),
        ("2-cam + SDPA23\n(10 Euler steps)", s10, "#2563eb"),
        ("2-cam + SDPA23\n(5 Euler steps)", s5, "#0891b2"),
        ("2-cam + SDPA23\n(4 Euler steps)", s4, "#16a34a"),
    ]

    labels = [s[0] for s in stages]
    vals = [s[1] for s in stages]
    colors = [s[2] for s in stages]

    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    y = np.arange(len(stages))
    bars = ax.barh(y, vals, color=colors, height=0.62)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel("Chunk Inference Latency P50 (ms, log scale)")
    ax.set_title("SmolVLA Optimization Waterfall on ARM64 Oryon (19.5x Total Speedup)")
    ax.axvline(1666.7, color="#dc2626", linestyle="--", linewidth=1.6, label="30 Hz Real-Time Chunk Budget (1,667 ms)")

    for bar, v in zip(bars, vals, strict=True):
        sp = stock_bf16 / v
        ax.text(v * 1.07, bar.get_y() + bar.get_height() / 2, f"{v:,.0f} ms ({sp:.1f}x)", va="center", fontsize=9)

    ax.set_xlim(900, 95000)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURES / "01_optimization_waterfall.png")
    plt.close(fig)


def plot_cluster_scaling() -> None:
    cpu_rows = read_csv("cpu_tuning_oryon.csv")
    pt_pts = sorted((int(r["threads"]), float(r["p50_ms"])) for r in cpu_rows if r["mode"] == "pure_fp32")

    ort_fp32, ort_int4 = [], []
    for t in (4, 8, 12):
        rows = read_csv(f"onnx_oryon_t{t}.csv")
        ort_fp32.append((t, next(float(r["p50_ms"]) for r in rows if r["model"] == "smolvla_fp32")))
        ort_int4.append((t, next(float(r["p50_ms"]) for r in rows if r["model"] == "smolvla_int4")))

    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.plot([x for x, _ in pt_pts], [y for _, y in pt_pts], "o-", lw=2.2, color="#64748b", label="PyTorch pure_fp32")
    ax.plot([x for x, _ in ort_fp32], [y for _, y in ort_fp32], "s-", lw=2.2, color="#2563eb", label="ONNX Runtime FP32 (3-cam)")
    ax.plot([x for x, _ in ort_int4], [y for _, y in ort_int4], "^-", lw=2.4, color="#ea580c", label="ONNX Runtime INT4 partial (3-cam)")

    ax.axvspan(3.6, 4.4, color="#16a34a", alpha=0.12, label="1 Oryon Cluster (4 cores, 12 MB shared L2)")
    ax.set_xticks([4, 6, 8, 12])
    ax.set_xticklabels(["4\n(1 cluster)", "6\n(2 clusters)", "8\n(2 clusters)", "12\n(3 clusters)"])
    ax.set_ylabel("Chunk Inference Latency P50 (ms)")
    ax.set_xlabel("Intra-Op Thread Count Across Oryon Clusters")
    ax.set_title("Cross-Cluster L2 Cache Thrashing: 4 Threads Beat 12 Threads by 2.2x-3.0x")

    for pts, dy in ((ort_int4, -950), (pt_pts, 1100)):
        for x, y in pts:
            if x in (4, 12):
                ax.annotate(f"{y:,.0f} ms", (x, y), xytext=(0, 8 if dy > 0 else -14), textcoords="offset points", ha="center", fontsize=8.5)

    ax.legend(loc="upper left", frameon=True)
    fig.tight_layout()
    fig.savefig(FIGURES / "02_oryon_cluster_scaling.png")
    plt.close(fig)


def plot_pareto_and_ops() -> None:
    ab_rows = read_csv("onnx_v2_steps_ablation.csv")
    steps = [int(r["num_steps"]) for r in ab_rows]
    lat = [float(r["p50_ms"]) for r in ab_rows]
    mae_s10 = [float(r["mae_vs_s10_fp32"]) for r in ab_rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.5))

    # Left: Latency vs Canonical FP32 MAE
    ax1.plot(lat, mae_s10, "o-", color="#2563eb", lw=2.2, markersize=8)
    ax1.axvline(1666.7, color="#dc2626", linestyle="--", lw=1.5, label="30 Hz Limit (1,667 ms)")
    for s, x, y in zip(steps, lat, mae_s10, strict=True):
        ax1.annotate(f"s={s}\n({x:.0f} ms, MAE {y:.4f})", (x, y), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=8.5)
    ax1.set_xlabel("P50 Latency on Cluster 0 (ms)")
    ax1.set_ylabel("MAE vs. Canonical 10-Step PyTorch FP32")
    ax1.set_title("Euler Step Ablation: Latency vs. Action Error")
    ax1.set_xlim(1540, 2010)
    ax1.set_ylim(0.074, 0.092)
    ax1.legend(loc="lower right", frameon=True)

    # Right: Operator breakdown before vs after SDPA23 + 2-cam
    cats = ["MatMulNBits", "Attention\n(Fused / Unfused)", "Transpose", "LayerNorm", "Other Ops"]
    before = [1289.2, 585.3 + 397.3 + 313.2 + 135.3, 276.3, 125.2, 3860.1 - (1289.2 + 1431.1 + 276.3 + 125.2)]
    after = [1019.7, 684.7, 215.2, 77.6, 2190.2 - (1019.7 + 684.7 + 215.2 + 77.6)]

    x = np.arange(len(cats))
    w = 0.36
    ax2.bar(x - w / 2, before, w, color="#f59e0b", label="INT4 Full 3-cam (3,860 ms)")
    ax2.bar(x + w / 2, after, w, color="#2563eb", label="INT4 2-cam + SDPA23 s10 (2,190 ms)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(cats, fontsize=8.5)
    ax2.set_ylabel("ORT Profiled Time (ms)")
    ax2.set_title("Operator Breakdown: Killing the 585 ms Where Tax")
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    fig.savefig(FIGURES / "03_steps_pareto_and_ops.png")
    plt.close(fig)


def plot_closed_loop() -> None:
    rows = read_csv("closed_loop_async_oryon.csv")
    labels = [
        f"{r['tag'].split('_')[-1]} {r['mode'].replace('async_', 'a_')}\n({float(r['target_hz']):.0f} Hz)"
        for r in rows
    ]
    tgt = [float(r["target_hz"]) for r in rows]
    eff = [float(r["effective_hz"]) for r in rows]
    p99 = [float(r["tick_p99_ms"]) for r in rows]
    starved = [float(r["starved_pct"]) for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    x = np.arange(len(rows))
    colors = ["#16a34a" if s == 0.0 else "#dc2626" for s in starved]

    ax1.bar(x, tgt, width=0.58, color="#e2e8f0", edgecolor="#94a3b8", label="Target Hz")
    bars = ax1.bar(x, eff, width=0.42, color=colors, label="Effective Hz (Green = 0% Starvation)")
    for b, e, s in zip(bars, eff, starved, strict=True):
        ax1.text(b.get_x() + b.get_width() / 2, e + 0.6, f"{e:.1f}\n({s:.1f}%)", ha="center", va="bottom", fontsize=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.5)
    ax1.set_ylim(0, 35)
    ax1.set_ylabel("Control Frequency (Hz)")
    ax1.set_title("Effective Control Cadence & Starvation Rate")
    ax1.legend(loc="upper right", frameon=True, fontsize=8.5)

    bars2 = ax2.bar(x, p99, width=0.52, color=colors)
    ax2.set_yscale("log")
    for b, p in zip(bars2, p99, strict=True):
        ax2.text(b.get_x() + b.get_width() / 2, p * 1.12, f"{p:.1f} ms", ha="center", va="bottom", fontsize=8)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylim(10, 2200)
    ax2.set_ylabel("Control Tick P99 Latency (ms, log scale)")
    ax2.set_title("Closed-Loop Tick Jitter (Cluster 0 Inf / Cluster 1 Ctrl)")

    fig.tight_layout()
    fig.savefig(FIGURES / "04_closed_loop_async.png")
    plt.close(fig)


if __name__ == "__main__":
    plot_waterfall()
    plot_cluster_scaling()
    plot_pareto_and_ops()
    plot_closed_loop()
    print("Generated figures:", sorted(p.name for p in FIGURES.glob("*.png")))
