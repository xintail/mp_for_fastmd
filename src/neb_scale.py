"""NEB image 批量规模扫描 + 混合精度 A/B（mace-small，需要 CUDA）。

本脚本只测 **NEB 每步的模型求值 + 宿主侧投影** 的时延，不跑真实势垒：

* 用 ``mp-1000`` 的 ``disp_000``/``disp_001`` 沿最小镜像线性插值出 M 个 image；
* M 取 3, 5, 9, 17, 33, 49；33 个 image = 2112 行，刚好越过 MACE 的 2000 行
  ``auto`` 混合精度阈值；
* 对每个 M 测批量一次求值 vs M 次逐个求值，以及 off/fp16/bf16/auto 的精度误差；
* 单独记录宿主侧 ``neb_forces`` 投影耗时，避免把 CPU 投影和 GPU 求值混在一起。

口径：每个 precision 下 batch 和 serial 使用同一个 precision plan，``speedup_steady``
测纯 batching 收益；混合精度本身的收益看同一 M 下 ``batch_steady_s(off)`` 与
``batch_steady_s(fp16/bf16/auto)`` 的比值。本脚本只覆盖模型求值稳态和宿主投影，
不包含模型构造、CUDA 图捕获或完整 NEB 迭代。

cold 计时受首次 kernel 编译/缓存顺序影响，只写入 CSV 作诊断；主指标是预热后的 steady。
扫描前先在最大 image 批量上预热 GPU；每个 M 的稳态测量按正序/倒序交替。宿主投影
先单独预热，再按 REPEAT 次中位数记录，避免首次调用尖峰混入投影时延。

当前端点数据只用于链路/时延基准；物理 NEB 能垒需要真正的反应初末态。

CSV 会保存当前 ``guard.manifest()`` 的关键字段（family/backend/active/group_precisions/
coverage）、设备名、REPEAT/WARMUP 与 benchmark_scope。仓库中已有的 CSV 是旧 schema 快照；
生成时间与重跑说明见 ``results/tables/README.md``。

输出：
  mytest-neb/results/tables/neb_scale_results.csv
  mytest-neb/results/figures/neb_scale.png

直接跑（必须 CUDA）：
    python -u ./mytest-neb/src/neb_scale.py
"""
from __future__ import annotations

import csv
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
REPO_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch

from batch_eval import (
    BatchEvaluator,
    balanced_precision_orders,
    format_precision_plan,
    install_linear_precision_for_batch,
    precision_manifest_fields,
)
from fastmd.config import InferenceConfig, resolve_config
from fastmd.models import load_adapter
import neb_multi as nm

# ----------------------------------------------------------------- 参数
MODEL = "mace"
MODEL_PATH = REPO_ROOT / "pretrained" / "mace" / "mace-small.model"
DEVICE = "cuda"
N_IMAGES_LIST = (3, 5, 9, 17, 33, 49)
LINEAR_PRECISIONS = ("off", "fp16", "bf16", "auto")
LINEAR_PRECISION_MIN_UNION_ROWS = 2000
REPEAT = 5
WARMUP = 3
GPU_WARMUP_CALLS = 5
OUT_CSV = PROJECT_ROOT / "results" / "tables" / "neb_scale_results.csv"
OUT_FIG = PROJECT_ROOT / "results" / "figures" / "neb_scale.png"
AUTO_ROW_THRESHOLD = LINEAR_PRECISION_MIN_UNION_ROWS
BENCHMARK_SCOPE = "neb_model_evaluation_plus_host_projection_steady"

_INT_COLUMNS = {
    "n_images", "union_rows", "repeat", "warmup",
    "protected_modules", "patched_linear_modules", "cached_weight_bytes",
}
_FLOAT_COLUMNS = {
    "batch_cold_s", "batch_steady_s", "serial_cold_s", "serial_steady_s",
    "speedup_cold", "speedup_steady", "projection_ms",
    "batch_plus_projection_ms", "batch_vs_serial_force_rmse_meV",
    "neb_force_batch_vs_serial_rmse_meV", "precision_force_rmse_meV",
    "precision_energy_mae_meV_per_atom",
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


def _host_timed(fn):
    """只测宿主函数，避免为纯 CPU 投影额外加入 CUDA 同步。"""
    started = time.perf_counter()
    out = fn()
    return time.perf_counter() - started, out


def _force_rmse_mev(forces_a, forces_b):
    a = np.concatenate([np.asarray(f, dtype=np.float64) for f in forces_a])
    b = np.concatenate([np.asarray(f, dtype=np.float64) for f in forces_b])
    return float(np.sqrt(((a - b) ** 2).mean()) * 1000.0)


def _energy_mae_mev_per_atom(energies_a, energies_b, atom_counts):
    delta = np.abs(np.asarray(energies_a) - np.asarray(energies_b))
    counts = np.asarray(atom_counts, dtype=np.float64)
    return float((delta / np.maximum(counts, 1.0)).mean() * 1000.0)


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
    current_schema = any("benchmark_scope" in row for row in results)
    colors = {"off": "tab:gray", "fp16": "tab:blue",
              "bf16": "tab:green", "auto": "tab:red"}
    markers = {"off": "o", "fp16": "s", "bf16": "^", "auto": "D"}

    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5))
    ax_time, ax_speed, ax_err, ax_proj = axes.ravel()
    for precision in precisions:
        subset = [r for r in results if r["precision"] == precision]
        if not subset:
            continue
        subset.sort(key=lambda r: r["union_rows"])
        rows = [r["union_rows"] for r in subset]
        ax_time.plot(rows, [r["batch_steady_s"] * 1000 for r in subset],
                     marker=markers.get(precision, "o"), color=colors.get(precision),
                     label=precision)
        ax_speed.plot(rows, [r["speedup_steady"] for r in subset],
                      marker=markers.get(precision, "o"), color=colors.get(precision),
                      label=precision)
        if precision != "off":
            ax_err.plot(rows, [r["precision_force_rmse_meV"] for r in subset],
                        marker=markers.get(precision, "o"), color=colors.get(precision),
                        label=precision)
    for axis in (ax_time, ax_speed, ax_err):
        axis.axvline(AUTO_ROW_THRESHOLD, color="black", ls=":", lw=1)
        axis.grid(alpha=0.3)
        axis.set_xlabel("union rows")
        axis.legend(fontsize=8)
    ax_time.set_ylabel("batch steady wall (ms)")
    ax_time.set_title("Steady image-batch model-evaluation latency")
    ax_time.set_yscale("log")
    ax_speed.axhline(1.0, color="gray", ls="--", lw=1)
    ax_speed.set_ylabel("serial / batch (same precision)")
    ax_speed.set_title("Steady image-batch speedup")
    ax_err.set_ylabel("force RMSE vs FP32 (meV/Å)")
    ax_err.set_title("Fixed-input force RMSE vs FP32")
    ax_err.set_yscale("symlog", linthresh=1e-3)

    # 投影耗时：按 M 取 off 版本即可（宿主投影与精度无关）
    off_rows = sorted([r for r in results if r["precision"] == "off"],
                      key=lambda r: r["n_images"])
    ax_proj.plot([r["n_images"] for r in off_rows],
                 [r["batch_plus_projection_ms"] for r in off_rows],
                 "o-", label="batch eval + projection")
    ax_proj.plot([r["n_images"] for r in off_rows],
                 [r["projection_ms"] for r in off_rows],
                 "s--", label="host projection only")
    ax_proj.set_xlabel("number of images (M)")
    ax_proj.set_ylabel("wall time (ms)")
    ax_proj.set_title("Batch evaluation + host NEB projection (FP32)")
    ax_proj.grid(alpha=0.3)
    ax_proj.legend(fontsize=8)
    fig.suptitle("NEB image-batch model evaluation + host projection "
                 "(mp-1000 link path, mace-small)", fontsize=13)
    scope_note = (
        "Steady model evaluation and host projection only; construct, "
        "CUDA-graph capture, and full NEB iterations are excluded."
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
        raise SystemExit("neb_scale 需要 CUDA 设备")
    if not Path(MODEL_PATH).exists():
        raise SystemExit(f"找不到模型权重：{MODEL_PATH}")
    device_name = torch.cuda.get_device_name(0)

    initial, final = nm.load_endpoints()
    n_atoms = len(initial)
    print(f"[数据] {nm.MATERIAL}  {n_atoms} 原子；基准路径只用于时延/精度测试，"
          "不用于物理能垒")

    adapter = load_adapter(
        MODEL, model_path=str(MODEL_PATH), device=DEVICE,
        optimization_profile="topology")
    precisions = _precisions_for_run()
    print(f"[配置] M={N_IMAGES_LIST}  precisions={precisions}  repeat={REPEAT}  "
          f"warmup={WARMUP}  auto_threshold={AUTO_ROW_THRESHOLD}")
    print(f"[设备] {device_name}  scope={BENCHMARK_SCOPE}")
    print("[口径] speedup_steady 在同一 precision plan 下比较 batch/serial；"
          "混合精度收益看不同 precision 的 batch_steady_s。")
    print("[口径] 本脚本只测模型求值稳态时延和宿主投影，不包含 construct、图捕获或完整 NEB 迭代。")
    print("[注] cold 受首次 JIT/缓存顺序影响，只作诊断；结论看 steady。")

    warm_images = nm.interpolate(initial, final, max(N_IMAGES_LIST))
    warm_evaluator = BatchEvaluator(adapter, DEVICE)
    for _ in range(GPU_WARMUP_CALLS):
        warm_evaluator.evaluate(warm_images)
    _sync()
    del warm_evaluator
    torch.cuda.empty_cache()
    print(f"[预热] 最大批量 {len(warm_images)} 个 image 求值 {GPU_WARMUP_CALLS} 次，"
          "用于稳定 GPU 时钟与分配器状态。")

    orders = balanced_precision_orders(precisions, REPEAT)
    print("[顺序] 稳态测量按以下精度顺序轮换："
          + " -> ".join("/".join(order) for order in orders))

    results = []
    for n_images in N_IMAGES_LIST:
        images = nm.interpolate(initial, final, n_images)
        positions = [image.get_positions() for image in images]
        cell = images[0].get_cell()
        union_rows = n_images * n_atoms
        print(f"\n{'=' * 84}\n[M={n_images}]  {union_rows} union rows  "
              f"({n_atoms} atoms/image)")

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
                        lambda: batch_evaluator.evaluate(images))
                    cold_serial_s, _ = _timed(
                        lambda: [serial_evaluator.evaluate([image])
                                 for image in images])

                    # 稳态前预热多次
                    for _ in range(WARMUP):
                        batch_evaluator.evaluate(images)
                        [serial_evaluator.evaluate([image]) for image in images]
                    _sync()

                    # 宿主投影单独预热，避免首次调用把初始化抖动算进稳态。
                    e_batch, f_batch = batch_evaluator.evaluate(images)
                    for _ in range(2):
                        nm.neb_forces(positions, e_batch, f_batch, cell=cell)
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
        projection_samples = {precision: [] for precision in precisions}
        outputs = {}
        for order in orders:
            for precision in order:
                state = states[precision]
                with state["resolved"].scope():
                    guard = install_linear_precision_for_batch(
                        adapter, state["resolved"], union_rows=union_rows)
                    with guard:
                        batch_s, (e_batch, f_batch) = _timed(
                            lambda: state["batch_evaluator"].evaluate(images))
                        serial_s, serial_results = _timed(
                            lambda: [state["serial_evaluator"].evaluate([image])
                                     for image in images])
                        e_serial = [result[0][0] for result in serial_results]
                        f_serial = [result[1][0] for result in serial_results]
                        projection_s, (neb_batch, _tangents) = _host_timed(
                            lambda: nm.neb_forces(
                                positions, e_batch, f_batch, cell=cell))
                        neb_serial, _ = nm.neb_forces(
                            positions, e_serial, f_serial, cell=cell)
                batch_samples[precision].append(batch_s)
                serial_samples[precision].append(serial_s)
                projection_samples[precision].append(projection_s)
                outputs[precision] = (
                    e_batch, f_batch, e_serial, f_serial, neb_batch, neb_serial)

        fp32_ref = outputs["off"]
        for precision in precisions:
            state = states[precision]
            plan = state["plan"]
            fields = state["fields"]
            e_batch, f_batch, _e_serial, f_serial, neb_batch, neb_serial = outputs[precision]

            batch_steady_s = float(np.median(batch_samples[precision]))
            serial_steady_s = float(np.median(serial_samples[precision]))
            projection_s = float(np.median(projection_samples[precision]))
            speedup_steady = serial_steady_s / batch_steady_s
            speedup_cold = state["cold_serial_s"] / state["cold_batch_s"]
            consistency_rmse = _force_rmse_mev(f_batch, f_serial)
            neb_consistency = _force_rmse_mev(
                neb_batch[1:-1], neb_serial[1:-1])
            precision_rmse = _force_rmse_mev(f_batch, fp32_ref[1])
            precision_energy = _energy_mae_mev_per_atom(
                e_batch, fp32_ref[0], [n_atoms] * n_images)

            row = {
                "n_images": n_images,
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
                "projection_ms": projection_s * 1000.0,
                "batch_plus_projection_ms":
                    batch_steady_s * 1000.0 + projection_s * 1000.0,
                "batch_vs_serial_force_rmse_meV": consistency_rmse,
                "neb_force_batch_vs_serial_rmse_meV": neb_consistency,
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
                f"proj={projection_s * 1000:7.2f} ms  "
                f"force RMSE={consistency_rmse:.4f} meV/Å  "
                f"vs fp32={precision_rmse:.4f} meV/Å")

        del states
        torch.cuda.empty_cache()

    print(f"\n[表] 已写 {OUT_CSV}")

    plot_results(results)

    print("\n[汇总] union_rows >= 2000 的 image-batch 结果：")
    print(f"{'M':>4s} {'rows':>6s} {'prec':>5s} {'chosen':>5s} "
          f"{'batch ms':>10s} {'serial ms':>10s} {'speedup':>8s} "
          f"{'vs fp32 meV/Å':>14s}")
    for row in results:
        if row["union_rows"] >= AUTO_ROW_THRESHOLD:
            print(f"{row['n_images']:4d} {row['union_rows']:6d} "
                  f"{row['precision']:>5s} {row['chosen']:>5s} "
                  f"{row['batch_steady_s'] * 1000:10.2f} "
                  f"{row['serial_steady_s'] * 1000:10.2f} "
                  f"{row['speedup_steady']:8.2f} "
                  f"{row['precision_force_rmse_meV']:14.4f}")


if __name__ == "__main__":
    main()
