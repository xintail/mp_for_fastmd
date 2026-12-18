"""多材料批量声子规模扫描 + 混合精度 A/B（mace-small，需要 CUDA）。

这是工作 2 的多系统声子模型求值时延基准：

* 从多个不同原子数/晶胞的材料各取位移结构，做轮询混排；
* 对 N = 1, 2, 4, ... 逐级增大批量，测“一次多槽位求值” vs “N 次单独求值”；
* 同时测每个精度的混合精度：off / fp16 / bf16 / auto；
  auto 对 MACE 在 union 行数 >= 2000 时选 fp16，低于阈值保持 fp32；
* 比较批量 vs 逐个的数值一致性，以及相对 FP32 的力/能量误差。

每个 N 都重新建 BatchEvaluator，并在预热后取 REPEAT 次中位数：
  * cold  ：包含首次建图、容量分配和首次 kernel 编译；由于编译/缓存是进程级且与
            precision 顺序相关，cold 只写入 CSV 作诊断，不用于跨 precision 比较；
  * steady：复用容量和已编译 kernel 后的稳态批量/逐个求值，作为主要指标。
扫描前先在最大批量上预热 GPU；每个 N 的稳态测量按正序/倒序交替，降低动态频率
和固定精度顺序带来的偏差。

口径：每个 precision 下 batch 和 serial 使用**同一个** precision plan，``speedup_steady``
测的是纯 batching 收益；混合精度本身的收益看同一 N 下 ``batch_steady_s(off)`` 与
``batch_steady_s(fp16/bf16/auto)`` 的比值。本脚本只覆盖 ``BatchEvaluator`` 的稳态模型求值，
不包含模型构造、CUDA 图捕获或完整声子流水线。

CSV 会保存当前 ``guard.manifest()`` 的关键字段（family/backend/active/group_precisions/
coverage）、设备名、REPEAT/WARMUP 与 benchmark_scope。仓库中已有的 CSV 是旧 schema 快照；
生成时间与重跑说明见 ``results/tables/README.md``。

输出：
  mytest-neb/results/tables/phonon_scale_results.csv
  mytest-neb/results/figures/phonon_scale.png

直接跑（必须 CUDA）：
    python -u ./mytest-neb/src/phonon_scale.py
"""
from __future__ import annotations

import csv
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
REPO_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch
from ase.io import read

from batch_eval import (
    BatchEvaluator,
    balanced_precision_orders,
    format_precision_plan,
    install_linear_precision_for_batch,
    precision_manifest_fields,
)
from fastmd.config import InferenceConfig, resolve_config
from fastmd.models import load_adapter

# ----------------------------------------------------------------- 参数
MODEL = "mace"
MODEL_PATH = REPO_ROOT / "pretrained" / "mace" / "mace-small.model"
DATA = PROJECT_ROOT / "data" / "disp_struct"
DEVICE = "cuda"

# 轮询使用，保证每个前缀 N 都包含多种原子数/晶胞，而不是只堆同一种材料。
MATERIALS = (
    "mp-1000",    # 64 atoms, 2 files
    "mp-13923",   # 80 atoms, 60 files
    "mp-14488",   # 80 atoms, 120 files
    "mp-16777",   # 88 atoms, 66 files
    "mp-12621",   # 108 atoms, 8 files
    "mp-10070",   # 112 atoms, 84 files
    "mp-13791",   # 120 atoms, 90 files
    "mp-886",     # 120 atoms, 25 files
    "mp-10009",   # 128 atoms, 6 files
    "mp-10233",   # 144 atoms, 30 files
    "mp-10497",   # 144 atoms, 10 files
    "mp-531340",  # 196 atoms, 406 files
)
N_LIST = (1, 2, 4, 8, 16, 24, 32, 48)
LINEAR_PRECISIONS = ("off", "fp16", "bf16", "auto")
LINEAR_PRECISION_MIN_UNION_ROWS = 2000
REPEAT = 5
WARMUP = 3
GPU_WARMUP_CALLS = 5
OUT_CSV = PROJECT_ROOT / "results" / "tables" / "phonon_scale_results.csv"
OUT_FIG = PROJECT_ROOT / "results" / "figures" / "phonon_scale.png"
AUTO_ROW_THRESHOLD = LINEAR_PRECISION_MIN_UNION_ROWS
BENCHMARK_SCOPE = "model_evaluation_steady"

_INT_COLUMNS = {
    "n_structures", "union_rows", "repeat", "warmup",
    "protected_modules", "patched_linear_modules", "cached_weight_bytes",
}
_FLOAT_COLUMNS = {
    "batch_cold_s", "batch_steady_s", "serial_cold_s", "serial_steady_s",
    "speedup_cold", "speedup_steady", "batch_vs_serial_force_rmse_meV",
    "precision_force_rmse_meV", "precision_energy_mae_meV_per_atom",
}
_BOOL_COLUMNS = {"installed", "active", "checkpoint_tensors_changed"}


def _sync():
    torch.cuda.synchronize()


def _timed(fn):
    _sync()
    started = time.perf_counter()
    out = fn()
    _sync()
    return time.perf_counter() - started, out


def _force_rmse_mev(forces_a, forces_b):
    a = np.concatenate([np.asarray(f, dtype=np.float64) for f in forces_a])
    b = np.concatenate([np.asarray(f, dtype=np.float64) for f in forces_b])
    return float(np.sqrt(((a - b) ** 2).mean()) * 1000.0)


def _energy_mae_mev_per_atom(energies_a, energies_b, atom_counts):
    delta = np.abs(np.asarray(energies_a) - np.asarray(energies_b))
    counts = np.asarray(atom_counts, dtype=np.float64)
    return float((delta / np.maximum(counts, 1.0)).mean() * 1000.0)


def build_pool(n_max):
    """按材料轮询读取最多 n_max 个位移结构，前缀包含不同原子数。"""
    file_lists = []
    for material in MATERIALS:
        files = sorted((DATA / material).glob("disp_*.extxyz"))
        if files:
            file_lists.append((material, files))
    if not file_lists:
        raise SystemExit(f"找不到位移结构：{DATA}")

    cursor = {material: 0 for material, _files in file_lists}
    pool = []
    while len(pool) < n_max:
        progressed = False
        for material, files in file_lists:
            if len(pool) >= n_max:
                break
            index = cursor[material]
            if index >= len(files):
                continue
            atoms = read(files[index])
            atoms.info["source_material"] = material
            atoms.info["source_file"] = files[index].name
            pool.append(atoms)
            cursor[material] = index + 1
            progressed = True
        if not progressed:
            break
    if len(pool) < n_max:
        raise SystemExit(f"材料池只凑出 {len(pool)} 个结构，需要 {n_max} 个")
    return pool


def _precisions_for_run():
    ordered = []
    for precision in ("off",) + tuple(LINEAR_PRECISIONS):
        if precision not in ordered:
            ordered.append(precision)
    if "off" not in LINEAR_PRECISIONS:
        print("[注] LINEAR_PRECISIONS 未含 'off'；自动加入 FP32 作为精度基准。")
    return tuple(ordered)


def _write_csv(results):
    OUT_CSV.parent.mkdir(exist_ok=True)
    with open(OUT_CSV, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)


def load_results_csv(path=OUT_CSV):
    """读取已有 CSV，并把数值列转回 Python 数值，供无 GPU 时重画图。"""
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in list(row):
            value = row.get(key)
            if value is None or value == "":
                continue
            if key in _INT_COLUMNS:
                row[key] = int(float(value))
            elif key in _FLOAT_COLUMNS:
                row[key] = float(value)
            elif key in _BOOL_COLUMNS:
                row[key] = str(value).strip().lower() == "true"
    return rows


def plot_results(results):
    """从结果行画 2×2 汇总图（可在无 GPU 时对已有 CSV 重画）。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    if not results:
        raise ValueError("plot_results needs at least one result row")
    precisions = []
    for row in results:
        if row["precision"] not in precisions:
            precisions.append(row["precision"])
    colors = {"off": "tab:gray", "fp16": "tab:blue",
              "bf16": "tab:green", "auto": "tab:red"}
    markers = {"off": "o", "fp16": "s", "bf16": "^", "auto": "D"}
    current_schema = any("benchmark_scope" in row for row in results)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    ax_time, ax_speed, ax_err, ax_consistency = axes.ravel()
    for precision in precisions:
        subset = [r for r in results if r["precision"] == precision]
        subset.sort(key=lambda r: r["union_rows"])
        rows = [r["union_rows"] for r in subset]
        marker = markers.get(precision, "o")
        color = colors.get(precision)
        ax_time.plot(rows, [r["batch_steady_s"] * 1000 for r in subset],
                     marker=marker, color=color, label=precision)
        ax_speed.plot(rows, [r["speedup_steady"] for r in subset],
                      marker=marker, color=color, label=precision)
        ax_consistency.plot(
            rows, [r["batch_vs_serial_force_rmse_meV"] for r in subset],
            marker=marker, color=color, label=precision)
        if precision != "off":
            ax_err.plot(rows, [r["precision_force_rmse_meV"] for r in subset],
                        marker=marker, color=color, label=precision)

    for axis in (ax_time, ax_speed, ax_err, ax_consistency):
        axis.axvline(AUTO_ROW_THRESHOLD, color="black", ls=":", lw=1)
        axis.grid(alpha=0.3)
        axis.set_xlabel("union rows")
        axis.legend(fontsize=8)
    ax_time.set_ylabel("batch steady wall (ms)")
    ax_time.set_title("Steady image-batch model-evaluation latency")
    ax_time.set_yscale("log")
    ax_speed.axhline(1.0, color="gray", ls="--", lw=1)
    ax_speed.set_ylabel("serial / batch (same precision)")
    ax_speed.set_title("Steady batching speedup")
    ax_err.set_ylabel("force RMSE vs FP32 (meV/Å)")
    ax_err.set_title("Fixed-input force RMSE vs FP32")
    ax_err.set_yscale("symlog", linthresh=1e-3)
    ax_consistency.set_ylabel("force RMSE batch vs serial (meV/Å)")
    ax_consistency.set_title("Batch vs serial consistency (same precision)")
    ax_consistency.set_yscale("symlog", linthresh=1e-3)
    fig.suptitle("Multi-material phonon model evaluation (mace-small)",
                 fontsize=13)
    scope_note = (
        "Steady-state model evaluation only; construct, CUDA-graph capture, "
        "and full phonon pipeline are excluded."
    )
    if not current_schema:
        scope_note += " Historical pre-sync snapshot (legacy schema, REPEAT=3)."
    fig.text(0.5, 0.012, scope_note, ha="center", va="bottom",
             fontsize=8, color="0.3")
    fig.tight_layout(rect=(0.0, 0.045, 1.0, 1.0))
    fig.savefig(OUT_FIG, dpi=150)
    plt.close(fig)
    print(f"[图] 已写 {OUT_FIG}")


def main():
    if not torch.cuda.is_available():
        raise SystemExit("phonon_scale 需要 CUDA 设备")
    if not Path(MODEL_PATH).exists():
        raise SystemExit(f"找不到模型权重：{MODEL_PATH}")
    device_name = torch.cuda.get_device_name(0)

    n_max = max(N_LIST)
    pool = build_pool(n_max)
    atom_counts = Counter(len(atoms) for atoms in pool)
    print(f"[材料池] {len(pool)} 个结构，来自 {len(MATERIALS)} 个候选材料；"
          f"原子数分布 {dict(sorted(atom_counts.items()))}")
    for index in range(min(len(pool), 12)):
        atoms = pool[index]
        print(f"  {index:02d}  {atoms.info['source_material']:>10s}  "
              f"{len(atoms):3d} atoms  {atoms.get_chemical_formula()}")

    adapter = load_adapter(
        MODEL, model_path=str(MODEL_PATH), device=DEVICE,
        optimization_profile="topology")
    precisions = _precisions_for_run()
    print(f"[配置] N={N_LIST}  precisions={precisions}  repeat={REPEAT}  "
          f"warmup={WARMUP}  auto_threshold={AUTO_ROW_THRESHOLD}")
    print(f"[设备] {device_name}  scope={BENCHMARK_SCOPE}")
    print("[口径] speedup_steady 在同一 precision plan 下比较 batch/serial；"
          "混合精度收益看不同 precision 的 batch_steady_s。")
    print("[口径] 本脚本只测模型求值稳态时延，不包含 construct、图捕获或完整声子流水线。")
    print("[注] cold 受首次 JIT/缓存顺序影响，不作跨 precision 比较；结论看 steady。")

    warm_structures = pool[:max(N_LIST)]
    warm_evaluator = BatchEvaluator(adapter, DEVICE)
    for _ in range(GPU_WARMUP_CALLS):
        warm_evaluator.evaluate(warm_structures)
    _sync()
    del warm_evaluator
    torch.cuda.empty_cache()
    print(f"[预热] 最大批量 {len(warm_structures)} 结构求值 {GPU_WARMUP_CALLS} 次，"
          "用于稳定 GPU 时钟与分配器状态。")

    orders = balanced_precision_orders(precisions, REPEAT)
    print("[顺序] 稳态测量按以下精度顺序轮换："
          + " -> ".join("/".join(order) for order in orders))

    results = []
    for n_structures in N_LIST:
        structures = pool[:n_structures]
        union_rows = sum(len(atoms) for atoms in structures)
        print(f"\n{'=' * 84}\n[N={n_structures}]  {union_rows} union rows  "
              f"atoms={sorted(len(a) for a in structures)}")

        states = {}
        for precision in precisions:
            resolved = resolve_config(InferenceConfig(
                linear_precision=precision, optimization_profile="topology",
                linear_precision_min_union_rows=LINEAR_PRECISION_MIN_UNION_ROWS))
            with resolved.scope():
                guard = install_linear_precision_for_batch(
                    adapter, resolved, union_rows=union_rows)
                with guard:
                    plan = guard.manifest()
                    fields = precision_manifest_fields(plan)
                    batch_evaluator = BatchEvaluator(adapter, DEVICE)
                    serial_evaluator = BatchEvaluator(adapter, DEVICE)

                    cold_batch_s, _ = _timed(
                        lambda: batch_evaluator.evaluate(structures))
                    cold_serial_s, _ = _timed(
                        lambda: [serial_evaluator.evaluate([atoms]) for atoms in structures])

                    # 稳态前预热多次（冷调用已经建好容量）
                    for _ in range(WARMUP):
                        batch_evaluator.evaluate(structures)
                        [serial_evaluator.evaluate([atoms]) for atoms in structures]
                    _sync()
            states[precision] = {
                "plan": plan,
                "fields": fields,
                "resolved": resolved,
                "batch_evaluator": batch_evaluator,
                "serial_evaluator": serial_evaluator,
                "cold_batch_s": cold_batch_s,
                "cold_serial_s": cold_serial_s,
            }

        batch_samples = {precision: [] for precision in precisions}
        serial_samples = {precision: [] for precision in precisions}
        outputs = {}
        for order in orders:
            for precision in order:
                state = states[precision]
                with state["resolved"].scope():
                    guard = install_linear_precision_for_batch(
                        adapter, state["resolved"], union_rows=union_rows)
                    with guard:
                        batch_s, (e_batch, f_batch) = _timed(
                            lambda: state["batch_evaluator"].evaluate(structures))
                        serial_s, serial_results = _timed(
                            lambda: [state["serial_evaluator"].evaluate([atoms])
                                     for atoms in structures])
                f_serial = [result[1][0] for result in serial_results]
                batch_samples[precision].append(batch_s)
                serial_samples[precision].append(serial_s)
                outputs[precision] = (e_batch, f_batch, f_serial)

        fp32_ref = outputs["off"]
        for precision in precisions:
            state = states[precision]
            plan = state["plan"]
            fields = state["fields"]
            e_batch, f_batch, f_serial = outputs[precision]

            batch_steady_s = float(np.median(batch_samples[precision]))
            serial_steady_s = float(np.median(serial_samples[precision]))
            speedup_steady = serial_steady_s / batch_steady_s
            speedup_cold = state["cold_serial_s"] / state["cold_batch_s"]
            consistency_rmse = _force_rmse_mev(f_batch, f_serial)
            precision_rmse = _force_rmse_mev(f_batch, fp32_ref[1])
            precision_energy = _energy_mae_mev_per_atom(
                e_batch, fp32_ref[0], [len(atoms) for atoms in structures])

            row = {
                "n_structures": n_structures,
                "union_rows": union_rows,
                "precision": precision,
                "requested": plan["requested"],
                "chosen": plan["chosen"],
                "family": fields["family"],
                "backend": fields["backend"],
                "installed": bool(plan["installed"]),
                "active": fields["active"],
                "group_precisions": fields["group_precisions"],
                "protected_modules": fields["protected_modules"],
                "patched_linear_modules": fields["patched_linear_modules"],
                "cached_weight_bytes": fields["cached_weight_bytes"],
                "checkpoint_tensors_changed":
                    fields["checkpoint_tensors_changed"],
                "reason": plan["reason"],
                "device_name": device_name,
                "repeat": REPEAT,
                "warmup": WARMUP,
                "benchmark_scope": BENCHMARK_SCOPE,
                "batch_cold_s": state["cold_batch_s"],
                "batch_steady_s": batch_steady_s,
                "serial_cold_s": state["cold_serial_s"],
                "serial_steady_s": serial_steady_s,
                "speedup_cold": speedup_cold,
                "speedup_steady": speedup_steady,
                "batch_vs_serial_force_rmse_meV": consistency_rmse,
                "precision_force_rmse_meV": precision_rmse,
                "precision_energy_mae_meV_per_atom": precision_energy,
            }
            results.append(row)
            _write_csv(results)  # 逐点落盘，后续规模 OOM 时前面的结果不丢
            print(f"  [{precision}] {format_precision_plan(plan)}")
            print(
                f"       batch={batch_steady_s * 1000:8.2f} ms  "
                f"serial={serial_steady_s * 1000:8.2f} ms  "
                f"steady={speedup_steady:5.2f}x  cold={speedup_cold:5.2f}x  "
                f"batch/serial RMSE={consistency_rmse:.4f} meV/Å  "
                f"vs fp32={precision_rmse:.4f} meV/Å")

        del states
        torch.cuda.empty_cache()

    print(f"\n[表] 已写 {OUT_CSV}")

    plot_results(results)

    # ---- 汇总：只打印跨过 auto 阈值的规模 ----
    print("\n[汇总] union_rows >= 2000 的批量/精度结果：")
    print(f"{'N':>4s} {'rows':>6s} {'prec':>5s} {'chosen':>5s} "
          f"{'batch ms':>10s} {'serial ms':>10s} {'speedup':>8s} "
          f"{'vs fp32 meV/Å':>14s}")
    for row in results:
        if row["union_rows"] >= AUTO_ROW_THRESHOLD:
            print(f"{row['n_structures']:4d} {row['union_rows']:6d} "
                  f"{row['precision']:>5s} {row['chosen']:>5s} "
                  f"{row['batch_steady_s'] * 1000:10.2f} "
                  f"{row['serial_steady_s'] * 1000:10.2f} "
                  f"{row['speedup_steady']:8.2f} "
                  f"{row['precision_force_rmse_meV']:14.4f}")


if __name__ == "__main__":
    main()
