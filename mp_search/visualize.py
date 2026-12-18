#!/usr/bin/env python3
"""Generate the figures used by the mixed-precision release documentation.

The script reads the raw ``t_mp.py`` result JSONs under
``mytest/results/published`` (or ``--results``) and writes figures to
``mytest/mp_search/figures`` (or ``--out``).  It uses only the published JSONs;
no GPU, model weight, or ``fastmd`` import is required.

Examples::

    python mytest/mp_search/visualize.py
    python mytest/mp_search/visualize.py --format svg --dpi 180
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

# Keep Matplotlib's cache out of an unwritable home directory on cloud/CI hosts.
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "fastmd-matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS = HERE.parent / "results" / "published"
DEFAULT_OUT = HERE / "figures"

VRAM_TIERS = ((85.0, 96), (56.0, 64), (40.0, 48), (20.0, 24), (0.0, 11))
VRAM_SHORT = {
    "vram_11gb": "11 GiB",
    "vram_24gb": "24 GiB",
    "vram_48gb": "48 GiB",
    "vram_64gb": "64 GiB",
    "vram_96gb": "96 GiB",
}
VRAM_COLORS = {
    "vram_11gb": "#1f77b4",
    "vram_24gb": "#2ca02c",
    "vram_48gb": "#ff7f0e",
    "vram_64gb": "#d62728",
    "vram_96gb": "#9467bd",
}
VRAM_ORDER = list(VRAM_SHORT)
WORKLOAD_ORDER = ((7, 128), (7, 512), (64, 128), (64, 512), (128, 128))
OFF_COLOR = "#2c7fb8"
FP16_COLOR = "#e66101"


def _vram_id_from_doc(doc: dict[str, Any]) -> str:
    gpu = doc.get("gpu") or {}
    if gpu.get("vram_id"):
        return str(gpu["vram_id"])
    try:
        value = float(gpu.get("total_gib"))
    except (TypeError, ValueError):
        return "vram_unknown"
    for lower, nominal in VRAM_TIERS:
        if value >= lower:
            return f"vram_{nominal}gb"
    return "vram_unknown"


def _short_vram(name: str) -> str:
    return VRAM_SHORT.get(name, str(name).replace("vram_", "").replace("gb", " GiB"))


def _valid_run(run: dict[str, Any]) -> bool:
    if run.get("ok") is False or run.get("error"):
        return False
    if int(run.get("failed") or 0) > 0:
        return False
    if run.get("converged") is not None and run.get("max_steps_hit") is not None:
        if int(run.get("converged") or 0) + int(run.get("max_steps_hit") or 0) <= 0:
            return False
    if run.get("total_s") is None or run.get("per_structure_ms") is None:
        return False
    if run.get("precision") == "fp16":
        if run.get("precision_active") is False or run.get("precision_chosen") not in (None, "fp16"):
            return False
    return True


def load_documents(results_dir: Path) -> list[dict[str, Any]]:
    docs = []
    for path in sorted(results_dir.rglob("*.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not str(doc.get("schema", "")).startswith("t_mp_adaptive_scan/"):
            continue
        runs = [run for run in (doc.get("runs") or []) if _valid_run(run)]
        off = [run for run in runs if run.get("precision") == "off"]
        fp16 = [run for run in runs if run.get("precision") == "fp16"]
        if not off or not fp16:
            continue
        best_off = min(off, key=lambda run: float(run["per_structure_ms"]))
        best_fp16 = min(fp16, key=lambda run: float(run["per_structure_ms"]))
        paired = defaultdict(dict)
        for run in runs:
            paired[run.get("slots")][str(run.get("precision"))] = run
        run_speedups = []
        for group in paired.values():
            a, b = group.get("off"), group.get("fp16")
            if not a or not b or a.get("rows_per_union") != b.get("rows_per_union"):
                continue
            if a.get("run_s") and b.get("run_s"):
                run_speedups.append(float(a["run_s"]) / float(b["run_s"]))
        docs.append(
            {
                "path": path,
                "gpu": str((doc.get("gpu") or {}).get("name") or "unknown"),
                "vram": _vram_id_from_doc(doc),
                "model": Path(str((doc.get("model") or {}).get("path") or "unknown")).stem,
                "atoms": int((doc.get("data") or {}).get("atoms_per_struct") or 0),
                "structures": int((doc.get("data") or {}).get("structures") or 0),
                "runs": runs,
                "off": off,
                "fp16": fp16,
                "best_off": best_off,
                "best_fp16": best_fp16,
                "e2e_speedup": float(best_off["total_s"]) / float(best_fp16["total_s"]),
                "run_speedup_max": max(run_speedups) if run_speedups else None,
            }
        )
    return docs


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def plot_e2e_heatmap(docs: list[dict[str, Any]], out: Path, *, dpi: int) -> None:
    by_cell: dict[tuple[str, int, int], list[dict[str, Any]]] = defaultdict(list)
    for doc in docs:
        by_cell[(doc["vram"], doc["atoms"], doc["structures"])].append(doc)
    present_vrams = {doc["vram"] for doc in docs}
    vrams = [vram for vram in VRAM_ORDER if vram in present_vrams] + sorted(present_vrams - set(VRAM_ORDER))
    workloads = [w for w in WORKLOAD_ORDER if any((v, *w) in by_cell for v in vrams)]
    workloads += sorted({(d["atoms"], d["structures"]) for d in docs} - set(workloads))

    matrix = np.full((len(vrams), len(workloads)), np.nan)
    wins = np.zeros((len(vrams), len(workloads)), dtype=int)
    counts = np.zeros((len(vrams), len(workloads)), dtype=int)
    for i, vram in enumerate(vrams):
        for j, (atoms, structures) in enumerate(workloads):
            items = by_cell.get((vram, atoms, structures), [])
            if items:
                ratios = [max(x["e2e_speedup"], 1e-9) for x in items]
                matrix[i, j] = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
                wins[i, j] = sum(x["e2e_speedup"] > 1.0 for x in items)
                counts[i, j] = len(items)

    finite = matrix[np.isfinite(matrix)]
    span = max(0.15, float(np.max(np.abs(finite - 1.0))) if finite.size else 0.15)
    fig, ax = plt.subplots(figsize=(9.2, 4.3))
    image = ax.imshow(
        matrix,
        cmap="RdYlGn",
        norm=matplotlib.colors.TwoSlopeNorm(vmin=1.0 - span, vcenter=1.0, vmax=1.0 + span),
        aspect="auto",
    )
    ax.set_xticks(range(len(workloads)))
    ax.set_xticklabels([f"{a}×{s}" for a, s in workloads])
    ax.set_yticks(range(len(vrams)))
    ax.set_yticklabels([_short_vram(vram) for vram in vrams])
    ax.set_xlabel("Workload (atoms per structure × structures per batch)")
    ax.set_title(
        "FP16 end-to-end speedup across VRAM tiers and workloads\n"
        "Geometric mean of FP32 / FP16 total time; smaller text shows raw FP16 wins / checkpoints"
    )
    for i in range(len(vrams)):
        for j in range(len(workloads)):
            if not np.isfinite(matrix[i, j]):
                ax.text(j, i, "n/a", ha="center", va="center", color="0.3")
                continue
            label = f"{matrix[i, j]:.2f}×"
            if counts[i, j]:
                label += f"\n{wins[i, j]}/{counts[i, j]}"
            ax.text(j, i, label, ha="center", va="center", fontsize=9, color="black")
    colorbar = fig.colorbar(image, ax=ax, pad=0.02)
    colorbar.set_label("End-to-end speedup (>1: FP16 faster)")
    fig.tight_layout()
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def plot_run_vs_e2e(docs: list[dict[str, Any]], out: Path, *, dpi: int) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 5.4))
    present_vrams = {doc["vram"] for doc in docs}
    vrams = [vram for vram in VRAM_ORDER if vram in present_vrams] + sorted(present_vrams - set(VRAM_ORDER))
    plotted = [doc for doc in docs if doc["run_speedup_max"] is not None]
    y_values = [doc["e2e_speedup"] for doc in plotted]
    x_values = [doc["run_speedup_max"] for doc in plotted]
    for vram in vrams:
        items = [doc for doc in docs if doc["vram"] == vram and doc["run_speedup_max"] is not None]
        e2e_wins = [doc for doc in items if doc["e2e_speedup"] > 1.0]
        e2e_losses = [doc for doc in items if doc["e2e_speedup"] <= 1.0]
        color = VRAM_COLORS.get(vram, "#555555")
        label = _short_vram(vram)
        if e2e_losses:
            ax.scatter(
                [d["run_speedup_max"] for d in e2e_losses],
                [d["e2e_speedup"] for d in e2e_losses],
                s=42, marker="X", color=color, alpha=0.72, edgecolors="white",
                linewidths=0.4, label=f"{label} (FP32 e2e)",
            )
        if e2e_wins:
            ax.scatter(
                [d["run_speedup_max"] for d in e2e_wins],
                [d["e2e_speedup"] for d in e2e_wins],
                s=62, marker="o", color=color, alpha=0.9, edgecolors="black",
                linewidths=0.6, label=f"{label} (FP16 e2e)",
            )
    ax.axvline(1.0, color="0.45", linestyle="--", linewidth=1)
    ax.axhline(1.0, color="0.45", linestyle="--", linewidth=1)
    ax.axhspan(1.0, 1.45, color="#e8f5e9", alpha=0.45, zorder=0)
    ax.axhspan(0.55, 1.0, color="#fff3e0", alpha=0.45, zorder=0)
    box = {"facecolor": "white", "edgecolor": "none", "alpha": 0.82, "pad": 2.0}
    ax.text(0.985, 0.965, "FP16 wins\nend-to-end", transform=ax.transAxes,
            ha="right", va="top", color="#2e7d32", fontsize=9, bbox=box)
    ax.text(0.985, 0.035, "FP16 run faster,\nbut end-to-end slower", transform=ax.transAxes,
            ha="right", va="bottom", color="#b26a00", fontsize=9, bbox=box)
    x_min = min(0.95, (min(x_values) - 0.04) if x_values else 0.95)
    x_max = max(2.0, (max(x_values) + 0.08) if x_values else 2.0)
    y_min = min(0.58, (min(y_values) - 0.03) if y_values else 0.58)
    y_max = max(1.4, (max(y_values) + 0.06) if y_values else 1.4)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_xlabel("Best same-slot FP16 run speedup (FP32 / FP16)")
    ax.set_ylabel("Best FP16 end-to-end speedup (construct + run)")
    ax.set_title("Run-stage gain does not guarantee end-to-end gain")
    ax.grid(alpha=0.2, linestyle=":")
    ax.legend(fontsize=7.8, ncol=2, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def _docs_by_key(docs: list[dict[str, Any]]) -> dict[tuple[str, str, int, int], dict[str, Any]]:
    return {(d["vram"], d["model"], d["atoms"], d["structures"]): d for d in docs}


def plot_construct_vs_run(docs: list[dict[str, Any]], out: Path, *, dpi: int) -> None:
    keyed = _docs_by_key(docs)
    present_vrams = {doc["vram"] for doc in docs}
    vrams = [vram for vram in VRAM_ORDER if vram in present_vrams] + sorted(present_vrams - set(VRAM_ORDER))
    panels = ((64, 512, "MACE-large, 64×512"), (128, 128, "MACE-large, 128×128"))
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8), sharey=False)

    for ax, (atoms, structures, title) in zip(axes, panels):
        selected = [keyed[(vram, "mace-large", atoms, structures)] for vram in vrams
                    if (vram, "mace-large", atoms, structures) in keyed]
        if not selected:
            ax.set_visible(False)
            continue
        xs = np.arange(len(selected))
        width = 0.34
        for idx, doc in enumerate(selected):
            for offset, run, color in (
                (-width / 2, doc["best_off"], OFF_COLOR),
                (width / 2, doc["best_fp16"], FP16_COLOR),
            ):
                construct = float(run["construct_s"])
                run_s = float(run["run_s"])
                total = float(run["total_s"])
                ax.bar(
                    xs[idx] + offset, construct, width=width, color="#c7c7c7",
                    edgecolor="#666666", linewidth=0.6, hatch="///",
                )
                ax.bar(
                    xs[idx] + offset, run_s, width=width, bottom=construct,
                    color=color, edgecolor="white", linewidth=0.5,
                )
                ax.text(
                    xs[idx] + offset, total + 0.02 * max(total, 1.0),
                    f"{total:.1f}s",
                    ha="center", va="bottom", fontsize=8, color="#222222",
                )
        ax.set_xticks(xs)
        ax.set_xticklabels(
            [
                f"{_short_vram(doc['vram'])}\n"
                f"s{doc['best_off']['slots']} / s{doc['best_fp16']['slots']}"
                for doc in selected
            ],
            fontsize=8.5,
        )
        ax.set_title(title)
        ax.set_xlabel("VRAM tier (best slots: FP32 / FP16)")
        ax.set_ylabel("Wall time (s)")
        ax.grid(axis="y", alpha=0.2, linestyle=":")
        ax.set_ylim(0, max(float(doc["best_off"]["total_s"]) for doc in selected) * 1.28)

    legend_handles = [
        matplotlib.patches.Patch(facecolor="#c7c7c7", edgecolor="#666666", hatch="///", label="Construct / capture"),
        matplotlib.patches.Patch(facecolor=OFF_COLOR, label="Run: FP32 (off)"),
        matplotlib.patches.Patch(facecolor=FP16_COLOR, label="Run: FP16"),
    ]
    axes[-1].legend(handles=legend_handles, frameon=False, fontsize=8, loc="upper right")
    fig.suptitle(
        "Why FASTER GPUs lose the FP16 end-to-end benefit: run shrinks, construction does not",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def plot_slots_curves(docs: list[dict[str, Any]], out: Path, *, dpi: int) -> None:
    keyed = _docs_by_key(docs)
    present_vrams = {doc["vram"] for doc in docs}
    vrams = [vram for vram in VRAM_ORDER if vram in present_vrams] + sorted(present_vrams - set(VRAM_ORDER))
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.0))
    flat_axes = axes.ravel()
    for ax, vram in zip(flat_axes, vrams):
        doc = keyed.get((vram, "mace-large", 64, 512))
        if doc is None:
            ax.set_visible(False)
            continue
        for precision, color, marker in (("off", OFF_COLOR, "o"), ("fp16", FP16_COLOR, "s")):
            runs = [r for r in doc["runs"] if r.get("precision") == precision]
            runs.sort(key=lambda r: int(r.get("slots") or 0))
            x = [int(r["slots"]) for r in runs]
            y = [float(r["per_structure_ms"]) for r in runs]
            if not x:
                continue
            ax.plot(x, y, marker=marker, color=color, linewidth=1.8, markersize=6,
                    label="FP32 (off)" if precision == "off" else "FP16")
            best_i = int(np.argmin(y))
            ax.scatter([x[best_i]], [y[best_i]], marker="*", s=150, color=color,
                       edgecolors="black", linewidths=0.6, zorder=5)
        slots = sorted({int(r["slots"]) for r in doc["runs"] if r.get("slots")})
        if 32 in slots:
            ax.axvline(32, color="0.55", linestyle="--", linewidth=1)
            ax.text(32, 0.98, " 2048 rows", transform=ax.get_xaxis_transform(),
                    ha="left", va="top", fontsize=8, color="0.35")
        ax.set_xscale("log", base=2)
        ax.set_xticks(slots)
        ax.set_xticklabels([f"{s}\n({s * 64} rows)" for s in slots])
        ax.set_title(_short_vram(vram))
        ax.set_xlabel("Slots per union")
        ax.set_ylabel("Best end-to-end time (ms / structure)")
        ax.grid(alpha=0.2, linestyle=":")
        ax.legend(fontsize=8, frameon=False)
    if len(vrams) < len(flat_axes):
        for ax in flat_axes[len(vrams):]:
            ax.set_visible(False)
    fig.suptitle(
        "MACE-large, 64×512: end-to-end time vs slots\n"
        "Stars mark each precision's optimum; larger slots do not monotonically improve time",
        fontsize=12,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def plot_convergence(docs: list[dict[str, Any]], out: Path, *, dpi: int) -> None:
    totals: dict[tuple[int, int, str], list[int]] = defaultdict(lambda: [0, 0])
    for doc in docs:
        key_base = (doc["atoms"], doc["structures"])
        for run in doc["runs"]:
            precision = run.get("precision")
            if precision not in ("off", "fp16"):
                continue
            if run.get("converged") is None or run.get("max_steps_hit") is None:
                continue
            converged = int(run.get("converged") or 0)
            finished = converged + int(run.get("max_steps_hit") or 0) + int(run.get("failed") or 0)
            if finished:
                totals[(key_base[0], key_base[1], precision)][0] += converged
                totals[(key_base[0], key_base[1], precision)][1] += finished
    workloads = [w for w in WORKLOAD_ORDER if any((w[0], w[1], p) in totals for p in ("off", "fp16"))]
    workloads += sorted(
        {(d["atoms"], d["structures"]) for d in docs}
        - set(workloads)
    )
    xs = np.arange(len(workloads))
    width = 0.36
    off_rates = [
        totals[(a, s, "off")][0] / totals[(a, s, "off")][1] * 100
        if totals[(a, s, "off")][1] else 0.0
        for a, s in workloads
    ]
    fp16_rates = [
        totals[(a, s, "fp16")][0] / totals[(a, s, "fp16")][1] * 100
        if totals[(a, s, "fp16")][1] else 0.0
        for a, s in workloads
    ]
    fig, ax = plt.subplots(figsize=(8.4, 4.4))
    bars_off = ax.bar(xs - width / 2, off_rates, width, color=OFF_COLOR, label="FP32 (off)")
    bars_fp16 = ax.bar(xs + width / 2, fp16_rates, width, color=FP16_COLOR, label="FP16")
    for bars in (bars_off, bars_fp16):
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, height + 0.8, f"{height:.1f}%",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{a}×{s}" for a, s in workloads])
    ax.set_ylim(0, 115)
    ax.set_ylabel("Converged structures (%)")
    ax.set_xlabel("Workload (atoms per structure × structures per batch)")
    ax.set_title("Relaxation convergence rate across all valid runs")
    ax.grid(axis="y", alpha=0.2, linestyle=":")
    ax.legend(frameon=False, loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


def generate(docs: list[dict[str, Any]], out_dir: Path, *, dpi: int = 160,
             extension: str = "png") -> list[Path]:
    if not docs:
        raise ValueError("没有可用的 t_mp_adaptive_scan JSON 结果")
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f".{extension}"
    jobs = [
        ("e2e_speedup_heatmap", plot_e2e_heatmap),
        ("run_vs_e2e_speedup", plot_run_vs_e2e),
        ("construct_vs_run_mace_large", plot_construct_vs_run),
        ("slots_curve_mace_large_64x512", plot_slots_curves),
        ("convergence_rate", plot_convergence),
    ]
    paths = []
    for name, func in jobs:
        path = out_dir / f"{name}{suffix}"
        func(docs, path, dpi=dpi)
        paths.append(path)
    return paths


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--dpi", type=int, default=160)
    parser.add_argument("--format", choices=("png", "svg"), default="png")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _style()
    docs = load_documents(args.results)
    paths = generate(docs, args.out, dpi=args.dpi, extension=args.format)
    print(f"[读入] {len(docs)} 份原始 JSON：{args.results}")
    for path in paths:
        print(f"[图] {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
