"""Measure cold-start construction and adapter-reuse warm latency.

The regular ``t_mp.py`` search starts a fresh process for every
``(slots, precision, drain)`` row.  That is useful for isolating OOM failures,
but it hides two separate questions behind one ``construct_s`` number:

* how much is paid once when the process loads MACE / cuEquivariance; and
* how much is paid again for each graph capture, especially the first FP16
  capture in a process.

This diagnostic keeps one adapter alive inside a worker and runs the same
relaxation several times.  The first run still pays the precision's initial
kernel setup, while later runs measure the truly reusable warm-session cost.
The model load is timed separately so a cold one-shot total can be reconstructed
as ``model_load_s + first construct_s + run_s``.

The script does not change the search policy.  Use it to compare:

* ``warmup=3`` (default) against ``warmup=1`` or ``2``;
* ``steps_per_launch=5`` against ``1`` or ``2``;
* the first run in a process against later runs that reuse the model.

Example on the cloud host:

    export FASTMD_REPO_ROOT="$PWD/fastmd"
    export REPO_ROOT="$PWD/fastmd"
    export FASTMD_DATA_ROOT="$PWD/data"
    export PYTHONPATH="$PWD/fastmd:${PYTHONPATH:-}"

    python -u mp_for_fastmd/mp_search/t_mp_construct.py \
        --structures 1024 --slots 32 --precision off,fp16 \
        --warmups 3,1 --repeats 3
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import t_mp  # noqa: E402


DEFAULT_OUT = HERE / "results" / "construct_profile.json"


def _parse_ints(text: str) -> list[int]:
    values = []
    for part in str(text).split(","):
        part = part.strip()
        if part:
            values.append(int(part))
    if not values or any(value < 1 for value in values):
        raise argparse.ArgumentTypeError("需要逗号分隔的正整数")
    return values


def _parse_precisions(text: str) -> list[str]:
    values = []
    for part in str(text).split(","):
        part = part.strip().lower()
        if part and part not in values:
            if part not in ("off", "fp16"):
                raise argparse.ArgumentTypeError("precision 只支持 off 和 fp16")
            values.append(part)
    if not values:
        raise argparse.ArgumentTypeError("precision 不能为空")
    return values


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, default=Path(t_mp.MODEL_PATH))
    parser.add_argument("--dataset", nargs="*", default=list(t_mp.DATASET))
    parser.add_argument("--atoms", type=int, default=64)
    parser.add_argument("--structures", type=int, default=1024)
    parser.add_argument("--slots", type=_parse_ints, default=[32])
    parser.add_argument("--precision", type=_parse_precisions, default=["off", "fp16"])
    parser.add_argument("--warmups", type=_parse_ints, default=[3, 1])
    parser.add_argument("--steps-per-launch", type=_parse_ints, default=[5])
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--fmax", type=float, default=0.05)
    parser.add_argument("--cell-filter", choices=("frechet", "none"), default="frechet")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--fresh-control", action="store_true",
                        help="额外用独立进程各跑一次，区分适配器复用与 GPU 弛豫路径差异")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--worker-json", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.structures < 1 or args.atoms < 1 or args.repeats < 1:
        parser.error("structures、atoms、repeats 必须为正整数")
    if not args.model_path.is_file():
        parser.error(f"找不到模型：{args.model_path}")
    return args


def _sync():
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _state_fingerprint(module) -> str:
    """Hash frozen parameters/buffers; confirms reuse never mutates model weights."""
    import torch

    digest = hashlib.sha256()
    with torch.no_grad():
        for name, tensor in module.state_dict().items():
            digest.update(name.encode("utf-8"))
            cpu = tensor.detach().cpu().contiguous()
            if cpu.dtype == torch.bfloat16:
                cpu = cpu.float()
            array = cpu.numpy()
            digest.update(array.tobytes())
    return digest.hexdigest()


def _summary(relax) -> dict:
    stats = relax.stats()
    finished = stats.get("finished") or {}
    return {
        "capture_s": round(float(sum(sum(part) for part in (stats.get("capture_seconds") or []))), 6),
        "capture_phases_s": [
            [round(float(value), 6) for value in part]
            for part in (stats.get("capture_seconds") or [])
        ],
        "row_steps": int(stats.get("evaluated_row_steps") or 0),
        "windows": int(stats.get("relaxation_windows") or 0),
        "recaptures": int(stats.get("recaptures") or 0),
        "compactions": int(stats.get("compactions") or 0),
        "converged": int(finished.get("converged") or 0),
        "max_steps_hit": int(finished.get("max_steps") or 0),
        "failed": int(finished.get("failed") or 0),
    }


def _add_output_differences(record: dict) -> None:
    """Summarize repeat-to-repeat differences without treating convergence noise as failure."""
    repeats = [item for item in (record.get("repeats") or []) if item.get("ok")]
    sums = [float(item["energy_sum"]) for item in repeats]
    spread = max(sums) - min(sums) if sums else float("inf")
    per_structure = spread / max(1, int(record.get("structures") or 1))
    record["energy_spread_total_eV"] = round(spread, 9)
    record["energy_sum_spread_per_structure_eV"] = round(per_structure, 9)
    arrays = [item["energies"] for item in repeats if item.get("energies") is not None]
    step_arrays = [item["steps"] for item in repeats if item.get("steps") is not None]
    status_arrays = [item["statuses"] for item in repeats if item.get("statuses") is not None]
    if len(arrays) > 1:
        count = len(arrays[0])
        energy_ranges = [max(values) - min(values) for values in zip(*arrays)]
        energy_deltas = [
            abs(value - arrays[0][index])
            for values in arrays[1:]
            for index, value in enumerate(values)
        ]
        step_deltas = [
            abs(value - step_arrays[0][index])
            for values in step_arrays[1:]
            for index, value in enumerate(values)
        ]
        record["energy_spread_max_per_structure_eV"] = round(max(energy_ranges), 9)
        record["energy_spread_mean_per_structure_eV"] = round(sum(energy_ranges) / count, 9)
        record["energy_delta_rms_vs_first_eV"] = round(
            math.sqrt(sum(value * value for value in energy_deltas) / max(1, len(energy_deltas))), 9
        )
        record["step_spread_max"] = int(max(step_deltas, default=0))
        if len(status_arrays) > 1:
            status_changes = sum(
                1 for values in zip(*status_arrays) if len(set(values)) > 1
            )
            record["status_change_count"] = int(status_changes)
            record["max_steps_hit_by_repeat"] = [
                sum(value == "max_steps" for value in values) for values in status_arrays
            ]
        else:
            record["status_change_count"] = 0
            record["max_steps_hit_by_repeat"] = []
    else:
        record["energy_spread_max_per_structure_eV"] = 0.0
        record["energy_spread_mean_per_structure_eV"] = 0.0
        record["energy_delta_rms_vs_first_eV"] = 0.0
        record["step_spread_max"] = 0
        record["status_change_count"] = 0
        record["max_steps_hit_by_repeat"] = []


def worker(cfg: dict) -> int:
    import torch

    from fastmd import CapacityConfig, InferenceConfig, MultiSystemRelaxation
    from fastmd.models import load_adapter

    record = dict(
        ok=False,
        stage="load",
        slots=cfg["slots"],
        precision=cfg["precision"],
        warmup=cfg["warmup"],
        steps_per_launch=cfg["steps_per_launch"],
        structures_requested=cfg["structures_requested"],
        structures=0,
        atoms=0,
        model_load_s=None,
        repeats=[],
        error=None,
        original_adapter_state={},
    )
    adapter = None
    try:
        structures = t_mp._load_structures(cfg["cache"], cfg["n_structures"])
        record["structures"] = len(structures)
        record["atoms"] = len(structures[0])
        torch.cuda.reset_peak_memory_stats()
        _sync()
        started = time.perf_counter()
        adapter = load_adapter(
            "mace",
            model_path=cfg["model_path"],
            device="cuda",
            optimization_profile="topology",
        )
        _sync()
        record["model_load_s"] = time.perf_counter() - started
        record["gpu"] = torch.cuda.get_device_name(torch.cuda.current_device())
        record["kernel"] = getattr(adapter, "kernel", None)
        record["kernel_reason"] = getattr(adapter, "kernel_reason", None)
        record["load_timings"] = {
            key: round(float(value), 6)
            for key, value in (getattr(adapter, "load_timings", {}) or {}).items()
        }
        record["state_hash_before"] = _state_fingerprint(adapter.module)
        record["original_adapter_state"] = {
            "module_id": id(adapter.module),
            "dtype": str(next(adapter.module.parameters()).dtype),
            "training": bool(adapter.module.training),
        }
        record["stage"] = "construct"

        for repeat in range(1, cfg["repeats"] + 1):
            item = None
            cell_filter = None if cfg["cell_filter"] == "none" else cfg["cell_filter"]
            config = InferenceConfig(
                execution="whole_step",
                optimization_profile="topology",
                linear_precision=cfg["precision"],
                capacity=CapacityConfig(warmup=int(cfg["warmup"])),
            )
            torch.cuda.reset_peak_memory_stats()
            _sync()
            started = time.perf_counter()
            relax = MultiSystemRelaxation(
                adapter,
                structures,
                fmax=float(cfg["fmax"]),
                max_steps=int(cfg["max_steps"]),
                cell_filter=cell_filter,
                config=config,
                model_path=cfg["model_path"],
                device="cuda",
                slots=int(cfg["slots"]),
                drain=False,
                steps_per_launch=int(cfg["steps_per_launch"]),
                self_check=False,
                measure_memory=False,
                validate_queued=False,
            )
            _sync()
            construct_s = time.perf_counter() - started
            plan = relax.linear_precision_summary() or {}
            want_active = cfg["precision"] == "fp16"
            if bool(plan.get("active")) != want_active:
                raise RuntimeError(
                    f"精度计划未按请求生效：request={cfg['precision']!r} plan={plan!r}"
                )
            started = time.perf_counter()
            try:
                results = relax.run()
                _sync()
                run_s = time.perf_counter() - started
                stats = _summary(relax)
                energies = [float(result.energy) for result in results]
                steps = [int(result.steps) for result in results]
                fmaxs = [float(result.fmax) for result in results]
                statuses = [str(result.status) for result in results]
                energy_sum = float(sum(energies))
                item = {
                    "repeat": repeat,
                    "ok": True,
                    "construct_s": round(construct_s, 6),
                    "run_s": round(run_s, 6),
                    "total_s": round(construct_s + run_s, 6),
                    "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 4),
                    "precision_active": bool(plan.get("active")),
                    "precision_chosen": plan.get("chosen"),
                    "energy_sum": energy_sum,
                    "energies": energies,
                    "steps": steps,
                    "fmax": fmaxs,
                    "statuses": statuses,
                    **stats,
                }
            finally:
                relax.close()
                del relax
                gc.collect()
                _sync()
                if adapter is not None and item is not None:
                    item["state_hash_after"] = _state_fingerprint(adapter.module)
            record["repeats"].append(item)
        record["state_unchanged"] = all(
            item.get("state_hash_after") == record["state_hash_before"]
            for item in record["repeats"]
        )
        _add_output_differences(record)
        record["stage"] = "done"
        record["ok"] = all(item["ok"] for item in record["repeats"])
    except BaseException as error:  # noqa: BLE001 - diagnostics report the failure
        record["error"] = f"{type(error).__name__}: {str(error)[:500]}"
    finally:
        if adapter is not None:
            try:
                record["adapter_after"] = {
                    "module_id": id(adapter.module),
                    "dtype": str(next(adapter.module.parameters()).dtype),
                    "training": bool(adapter.module.training),
                }
            except BaseException:
                pass
        print("@@CONSTRUCT@@" + json.dumps(record, ensure_ascii=False), flush=True)
    return 0


def _run_worker(cfg: dict) -> dict:
    command = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker-json", json.dumps(cfg)]
    completed = subprocess.run(command, capture_output=True, text=True, cwd=os.getcwd())
    for line in completed.stdout.splitlines():
        if line.startswith("@@CONSTRUCT@@"):
            return json.loads(line[len("@@CONSTRUCT@@"):])
    tail = (completed.stderr or completed.stdout or "").strip().splitlines()
    return {
        "ok": False,
        "error": f"worker exit {completed.returncode}: {' | '.join(tail[-4:])[:600]}",
        "slots": cfg["slots"],
        "precision": cfg["precision"],
        "warmup": cfg["warmup"],
        "steps_per_launch": cfg["steps_per_launch"],
        "structures": 0,
        "repeats": [],
    }


def _metrics(record: dict) -> dict:
    repeats = record.get("repeats") or []
    if not record.get("ok") or not repeats:
        return {}
    first = repeats[0]
    later = repeats[1:]
    model_load = float(record["model_load_s"])
    construct_first = float(first["construct_s"])
    run_first = float(first["run_s"])
    if later:
        construct_warm = statistics.median(float(item["construct_s"]) for item in later)
        run_warm = statistics.median(float(item["run_s"]) for item in later)
    else:
        construct_warm = construct_first
        run_warm = run_first
    warm_per_job = construct_warm + run_warm
    cold_equiv = model_load + construct_first + run_first
    all_jobs = [model_load + sum(float(item["construct_s"]) + float(item["run_s"]) for item in repeats)]
    amortized = all_jobs[0] / len(repeats)
    return {
        "model_load_s": model_load,
        "construct_first_s": construct_first,
        "capture_first_s": float(first.get("capture_s") or 0.0),
        "run_first_s": run_first,
        "cold_equiv_e2e_s": cold_equiv,
        "construct_warm_s": construct_warm,
        "capture_warm_s": (
            statistics.median(float(item.get("capture_s") or 0.0) for item in later)
            if later else float(first.get("capture_s") or 0.0)
        ),
        "run_warm_s": run_warm,
        "warm_e2e_s": warm_per_job,
        "amortized_e2e_s": amortized,
        "cold_run_speedup_run_only": run_first / run_warm if run_warm else None,
    }


def _compare(records: list[dict]) -> list[dict]:
    groups = {}
    for record in records:
        if not record.get("ok"):
            continue
        key = (record["warmup"], record["slots"], record["steps_per_launch"])
        groups.setdefault(key, {})[record["precision"]] = _metrics(record)
    rows = []
    for key, values in sorted(groups.items()):
        if "off" not in values or "fp16" not in values:
            continue
        base, half = values["off"], values["fp16"]
        rows.append({
            "warmup": key[0],
            "slots": key[1],
            "steps_per_launch": key[2],
            "cold_off_s": base["cold_equiv_e2e_s"],
            "cold_fp16_s": half["cold_equiv_e2e_s"],
            "cold_e2e_speedup": base["cold_equiv_e2e_s"] / half["cold_equiv_e2e_s"],
            "warm_off_s": base["warm_e2e_s"],
            "warm_fp16_s": half["warm_e2e_s"],
            "warm_e2e_speedup": base["warm_e2e_s"] / half["warm_e2e_s"],
            "amortized_off_s": base["amortized_e2e_s"],
            "amortized_fp16_s": half["amortized_e2e_s"],
            "amortized_e2e_speedup": base["amortized_e2e_s"] / half["amortized_e2e_s"],
        })
    return rows


def _print_results(records: list[dict], comparisons: list[dict]) -> None:
    print("\n[构造分解与复用测试]")
    gpus = sorted({str(record.get("gpu")) for record in records if record.get("gpu")})
    if gpus:
        print(f"GPU: {', '.join(gpus)}")
    print(
        f"{'slots':>5} {'prec':>5} {'warmup':>6} {'steps':>5} "
        f"{'load':>7} {'C1':>7} {'cap1':>7} {'R1':>7} {'cold':>7} "
        f"{'Cwarm':>7} {'capw':>7} {'Rwarm':>7} {'warm':>7} {'amort':>7} "
        f"{'ok':>3} {'sum/str':>9} {'meanDE':>9} {'maxDE':>9} {'dSteps':>6}"
    )
    for record in records:
        metrics = _metrics(record)
        if not metrics:
            print(
                f"{record.get('slots', '?'):>5} {record.get('precision', '?'):>5} "
                f"{record.get('warmup', '?'):>6} {record.get('steps_per_launch', '?'):>5} "
                f"失败：{record.get('error')}"
            )
            continue
        print(
            f"{record['slots']:>5} {record['precision']:>5} {record['warmup']:>6} "
            f"{record['steps_per_launch']:>5} "
            f"{metrics['model_load_s']:>7.2f} {metrics['construct_first_s']:>7.2f} "
            f"{metrics['capture_first_s']:>7.2f} "
            f"{metrics['run_first_s']:>7.2f} {metrics['cold_equiv_e2e_s']:>7.2f} "
            f"{metrics['construct_warm_s']:>7.2f} {metrics['capture_warm_s']:>7.2f} "
            f"{metrics['run_warm_s']:>7.2f} "
            f"{metrics['warm_e2e_s']:>7.2f} {metrics['amortized_e2e_s']:>7.2f} "
            f"{'yes' if record.get('ok') else 'no':>3} "
            f"{float(record.get('energy_sum_spread_per_structure_eV') or 0.0):>9.2e} "
            f"{float(record.get('energy_spread_mean_per_structure_eV') or 0.0):>9.2e} "
            f"{float(record.get('energy_spread_max_per_structure_eV') or 0.0):>9.2e} "
            f"{int(record.get('step_spread_max') or 0):>6d}"
        )
    if comparisons:
        print("\n[FP32 / FP16 对照]")
        print(
            f"{'slots':>5} {'warmup':>6} {'steps':>5} "
            f"{'cold off':>9} {'cold fp16':>9} {'cold x':>7} "
            f"{'warm off':>9} {'warm fp16':>9} {'warm x':>7} {'amort x':>7}"
        )
        for row in comparisons:
            print(
                f"{row['slots']:>5} {row['warmup']:>6} {row['steps_per_launch']:>5} "
                f"{row['cold_off_s']:>9.2f} {row['cold_fp16_s']:>9.2f} {row['cold_e2e_speedup']:>6.2f}x "
                f"{row['warm_off_s']:>9.2f} {row['warm_fp16_s']:>9.2f} {row['warm_e2e_speedup']:>6.2f}x "
                f"{row['amortized_e2e_speedup']:>6.2f}x"
            )
    load_rows = [record for record in records if record.get("ok") and record.get("load_timings")]
    if load_rows:
        print("\n[模型加载分项]")
        for record in load_rows:
            parts = record["load_timings"]
            ordered = ("checkpoint_s", "torch_load_s", "to_device_s", "adapter_init_s", "select_kernel_s",
                       "kernel_import_s", "kernel_convert_s", "kernel_align_s",
                       "kernel_freeze_s", "kernel_warmup_s")
            text = " ".join(
                f"{name.removesuffix('_s')}={parts[name]:.2f}s"
                for name in ordered if parts.get(name) is not None
            )
            print(
                f"  slots={record['slots']} prec={record['precision']} "
                f"warmup={record['warmup']} steps={record['steps_per_launch']}: {text}"
            )
        print("  模型参数/缓冲区未改变: " + ", ".join(
            f"{record['precision']}/w{record['warmup']}="
            f"{'yes' if record.get('state_unchanged') else 'no'}"
            for record in load_rows
        ))
    fresh_rows = [record for record in records if record.get("fresh_control")]
    if fresh_rows:
        print("\n[适配器复用 vs 独立进程对照]")
        print(
            f"  {'slots':>5} {'prec':>5} {'warmup':>6} {'steps':>5} "
            f"{'reuse mean/max ΔE':>22} {'fresh mean/max ΔE':>22} {'stepΔ':>7}"
        )
        for record in fresh_rows:
            fresh = record["fresh_control"]
            print(
                f"  {record['slots']:>5} {record['precision']:>5} {record['warmup']:>6} "
                f"{record['steps_per_launch']:>5} "
                f"{record.get('energy_spread_mean_per_structure_eV', 0.0):>10.3e}/"
                f"{record.get('energy_spread_max_per_structure_eV', 0.0):<10.3e} "
                f"{fresh.get('mean_per_structure_eV', 0.0):>10.3e}/"
                f"{fresh.get('max_per_structure_eV', 0.0):<10.3e} "
                f"{fresh.get('step_spread_max', 0):>7d}"
            )
    flips = [record for record in records if record.get("status_change_count")]
    if flips:
        print("\n[重复运行状态变化]")
        for record in flips:
            print(
                f"  {record['precision']}/w{record['warmup']}: "
                f"{record['status_change_count']} 个结构在 converged/max_steps 之间改变状态；"
                f"各次 max_steps 数={record.get('max_steps_hit_by_repeat')}"
            )
    print(
        "\n读法：cold = load + 首次构造 + 首次 run；warm = 同一常驻进程后续任务的构造 + run；"
        "amort = 模型只加载一次时，本 worker 内全部重复任务的平均端到端成本。"
    )


def _write_outputs(out: Path, records: list[dict], comparisons: list[dict]) -> None:
    payload = {
        "schema": "t_mp_construct/v1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "records": records,
        "comparisons": comparisons,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    csv_path = out.with_suffix(".csv")
    fields = [
        "slots", "precision", "warmup", "steps_per_launch", "structures", "atoms",
        "ok", "model_load_s", "construct_first_s", "capture_first_s", "run_first_s",
        "cold_equiv_e2e_s", "construct_warm_s", "capture_warm_s", "run_warm_s",
        "warm_e2e_s", "amortized_e2e_s",
        "energy_sum_spread_per_structure_eV",
        "energy_spread_mean_per_structure_eV",
        "energy_spread_max_per_structure_eV",
        "energy_delta_rms_vs_first_eV",
        "step_spread_max", "status_change_count", "max_steps_hit_by_repeat", "error",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            metrics = _metrics(record)
            writer.writerow({
                "slots": record.get("slots"),
                "precision": record.get("precision"),
                "warmup": record.get("warmup"),
                "steps_per_launch": record.get("steps_per_launch"),
                "structures": record.get("structures"),
                "atoms": record.get("atoms"),
                "ok": record.get("ok"),
                **{key: metrics.get(key) for key in (
                    "model_load_s", "construct_first_s", "capture_first_s", "run_first_s",
                    "cold_equiv_e2e_s", "construct_warm_s", "capture_warm_s", "run_warm_s",
                    "warm_e2e_s", "amortized_e2e_s",
                )},
                "energy_sum_spread_per_structure_eV": record.get("energy_sum_spread_per_structure_eV"),
                "energy_spread_mean_per_structure_eV": record.get("energy_spread_mean_per_structure_eV"),
                "energy_spread_max_per_structure_eV": record.get("energy_spread_max_per_structure_eV"),
                "energy_delta_rms_vs_first_eV": record.get("energy_delta_rms_vs_first_eV"),
                "step_spread_max": record.get("step_spread_max"),
                "status_change_count": record.get("status_change_count"),
                "max_steps_hit_by_repeat": record.get("max_steps_hit_by_repeat"),
                "error": record.get("error"),
            })
    print(f"\n[输出] {out}\n[输出] {csv_path}")


def main() -> int:
    args = parse_args()
    if args.worker_json:
        return worker(json.loads(args.worker_json))

    t_mp.DATASET = tuple(args.dataset)
    t_mp.ATOMS_PER_STRUCT = args.atoms
    t_mp.STRUCTURES = args.structures
    cache, found, atoms = t_mp.prepare()
    if found < args.structures:
        print(f"[注意] 数据只找到 {found} 个结构，本次按 {found} 个测；请求值为 {args.structures}", flush=True)

    records = []
    for warmup in args.warmups:
        for slots in args.slots:
            for steps_per_launch in args.steps_per_launch:
                for precision in args.precision:
                    cfg = {
                        "cache": cache,
                        "n_structures": found,
                        "structures_requested": args.structures,
                        "model_path": str(args.model_path.resolve()),
                        "slots": slots,
                        "precision": precision,
                        "warmup": warmup,
                        "steps_per_launch": steps_per_launch,
                        "max_steps": args.max_steps,
                        "fmax": args.fmax,
                        "cell_filter": args.cell_filter,
                        "repeats": args.repeats,
                    }
                    print(
                        f"[运行] slots={slots} precision={precision} warmup={warmup} "
                        f"steps_per_launch={steps_per_launch} repeats={args.repeats}",
                        flush=True,
                    )
                    record = _run_worker(cfg)
                    if args.fresh_control and record.get("ok"):
                        fresh_items = []
                        for _ in range(args.repeats):
                            fresh = _run_worker(dict(cfg, repeats=1))
                            if fresh.get("ok"):
                                fresh_items.extend(fresh.get("repeats") or [])
                        if fresh_items:
                            helper = {
                                "ok": True,
                                "structures": record.get("structures"),
                                "repeats": fresh_items,
                            }
                            _add_output_differences(helper)
                            record["fresh_control"] = {
                                "runs": len(fresh_items),
                                "energy_sum_spread_per_structure_eV": helper["energy_sum_spread_per_structure_eV"],
                                "mean_per_structure_eV": helper["energy_spread_mean_per_structure_eV"],
                                "max_per_structure_eV": helper["energy_spread_max_per_structure_eV"],
                                "step_spread_max": helper["step_spread_max"],
                                "status_change_count": helper["status_change_count"],
                                "max_steps_hit_by_repeat": helper["max_steps_hit_by_repeat"],
                            }
                    records.append(record)
                    if not record.get("ok"):
                        print(f"  !! {record.get('error')}", flush=True)
    comparisons = _compare(records)
    _print_results(records, comparisons)
    _write_outputs(args.out, records, comparisons)
    return 0 if all(record.get("ok") for record in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
