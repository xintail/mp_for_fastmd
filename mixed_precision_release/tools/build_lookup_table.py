#!/usr/bin/env python3
"""Build the compact mixed-precision policy table from ``t_mp.py`` result JSONs.

The raw search output contains every ``slots x precision`` run.  This script turns a
directory of those files into a small, reviewable lookup table indexed by:

    (VRAM tier, checkpoint, atoms per structure, structures per batch)

VRAM tiers are 11/24/48/64/96 GiB, matching ``t_mp_search.sh --grid auto``.
GPU model names and measured capacities are retained only as provenance, so two
different GPUs with the same tier contribute to one aggregate cell.

Both the literal end-to-end winner and a conservative recommendation are stored.  The
conservative recommendation only enables FP16 when it improves ``construct + run`` by at
least ``--min-gain`` (default 5%), avoiding decisions driven by timing noise.

Usage examples::

    python build_lookup_table.py
    python build_lookup_table.py \
        --results ../../results/published \
        --out ../policy/mace_mptrj_policy.json
    python build_lookup_table.py --check
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
from pprint import pformat
import statistics
import sys
from tempfile import NamedTemporaryFile
from typing import Any


SCHEMA = "fastmd.mixed_precision.lookup/v2"
ANCHOR_KEYS = (
    "execution",
    "profile",
    "cell_filter",
    "steps_per_launch",
    "union_rows",
    "drain_mode",
    "perturb",
    "seed",
    "max_steps",
    "fmax",
    "self_check",
    "measure_memory",
    "self_check_evidence",
    "validate_queued",
)

#: Shared VRAM buckets (lower threshold GiB, nominal tier GiB).  The policy
#: lookup key is the tier, never the GPU model.  Exact model names and measured
#: memory remain in the table as provenance.
VRAM_TIERS = ((85.0, 96), (56.0, 64), (40.0, 48), (20.0, 24), (0.0, 11))


def vram_tier_info(gib: Any) -> dict[str, Any]:
    value = _finite(gib)
    if value is None or value <= 0:
        raise ValueError(f"无效的显存容量：{gib!r}")
    for index, (lower, nominal) in enumerate(VRAM_TIERS):
        if value >= lower:
            upper = VRAM_TIERS[index - 1][0] if index > 0 else None
            return {
                "vram_id": f"vram_{nominal}gb",
                "vram_gib": nominal,
                "vram_range_gib": [lower, upper],
            }
    raise ValueError(f"无效的显存容量：{gib!r}")


def _slug(text: str) -> str:
    out = []
    for char in text.lower():
        if char.isalnum():
            out.append(char)
        elif not out or out[-1] != "_":
            out.append("_")
    return "".join(out).strip("_") or "unknown"


def _architecture(name: str) -> str:
    lower = name.lower()
    if "rtx 2080" in lower or "rtx 2070" in lower or "t4" in lower:
        return "turing"
    if "rtx 4090" in lower or "rtx 4080" in lower or "rtx 4060" in lower:
        return "ada"
    if "rtx pro 6000" in lower or "rtx 5090" in lower:
        return "blackwell"
    if "h20" in lower or "h100" in lower or "h200" in lower:
        return "hopper"
    if "a100" in lower or "a10" in lower or "a6000" in lower:
        return "ampere"
    return "unknown"


def _model_id(model_path: str) -> str:
    return Path(model_path).stem or _slug(model_path)


def _finite(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _round(value: Any, digits: int = 3) -> float | None:
    number = _finite(value)
    return None if number is None else round(number, digits)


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
    precision = run.get("precision")
    if precision == "fp16":
        active = run.get("precision_active")
        chosen = run.get("precision_chosen")
        if active is False or chosen not in (None, "fp16"):
            return False
    return True


def _compact_config(run: dict[str, Any] | None) -> dict[str, Any] | None:
    if run is None:
        return None
    return {
        "slots": run.get("slots"),
        "planned_slots": run.get("planned_slots"),
        "rows_per_union": _round(run.get("rows_per_union"), 1),
        "precision": run.get("precision"),
        "precision_active": run.get("precision_active"),
        "drain": bool(run.get("drain")),
        "construct_s": _round(run.get("construct_s")),
        "run_s": _round(run.get("run_s")),
        "total_s": _round(run.get("total_s")),
        "per_structure_ms": _round(run.get("per_structure_ms")),
        "peak_gib": _round(run.get("peak_gib")),
        "converged": run.get("converged"),
        "max_steps_hit": run.get("max_steps_hit"),
    }


def _anchors(doc: dict[str, Any]) -> dict[str, Any]:
    config = doc.get("config") or {}
    drains = config.get("drains")
    if isinstance(drains, list) and len(drains) == 1:
        drain_mode: Any = bool(drains[0])
    else:
        drain_mode = drains
    anchors = {
        "execution": config.get("execution"),
        "profile": config.get("profile"),
        "cell_filter": config.get("cell_filter"),
        "steps_per_launch": config.get("steps_per_launch"),
        "union_rows": config.get("union_rows"),
        "drain_mode": drain_mode,
        "perturb": config.get("perturb"),
        "seed": config.get("seed"),
        "max_steps": config.get("max_steps", (doc.get("data") or {}).get("max_steps")),
        "fmax": config.get("fmax", (doc.get("data") or {}).get("fmax")),
        "self_check": config.get("self_check"),
        "measure_memory": config.get("measure_memory"),
        "self_check_evidence": config.get("self_check_evidence"),
        "validate_queued": config.get("validate_queued"),
    }
    datasets = (doc.get("data") or {}).get("dataset") or []
    anchors["datasets"] = [Path(str(path)).name for path in datasets]
    return anchors


def _find_best(runs: list[dict[str, Any]], precision: str, metric: str) -> dict[str, Any] | None:
    selected = [run for run in runs if run.get("precision") == precision]
    if not selected:
        return None
    key = "per_structure_ms" if metric == "end_to_end" else "run_s"
    return min(
        selected,
        key=lambda run: (
            float(run.get(key)),
            float(run.get("total_s") or float("inf")),
            int(run.get("slots") or 10**9),
        ),
    )


def _paired_speedups(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, Any], dict[str, dict[str, Any]]] = defaultdict(dict)
    for run in runs:
        grouped[(run.get("slots"), bool(run.get("drain")))][str(run.get("precision"))] = run
    pairs: list[dict[str, Any]] = []
    for (slots, drain), group in sorted(grouped.items(), key=lambda item: str(item[0])):
        off = group.get("off")
        half = group.get("fp16")
        if not off or not half:
            continue
        if off.get("rows_per_union") != half.get("rows_per_union"):
            continue
        if not off.get("run_s") or not half.get("run_s"):
            continue
        pair = {
            "slots": slots,
            "rows_per_union": _round(off.get("rows_per_union"), 1),
            "drain": drain,
            "run_wall_speedup": _round(float(off["run_s"]) / float(half["run_s"]), 3),
        }
        if off.get("us_per_row") and half.get("us_per_row"):
            pair["run_compute_speedup"] = _round(
                float(off["us_per_row"]) / float(half["us_per_row"]), 3
            )
        pairs.append(pair)
    return pairs


_MEDIAN_RUN_FIELDS = (
    "construct_s", "run_s", "host_s", "total_s", "per_structure_ms",
    "rows_per_union", "us_per_row", "peak_gib", "peak_construct_gib",
    "row_steps", "capture_s", "mean_steps",
)
_MEDIAN_INT_FIELDS = (
    "slots", "planned_slots", "windows", "unions", "batches",
    "recaptures", "compactions", "drains", "converged",
    "max_steps_hit",
)


def _median_row(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Collapse repeated runs/GPUs of one configuration to a coherent median row."""
    ordered = sorted(rows, key=lambda row: (float(row.get("total_s") or float("inf")),
                                            repr(row.get("source_file") or "")))
    merged = dict(ordered[len(ordered) // 2])
    for field in _MEDIAN_RUN_FIELDS:
        values = [value for value in (_finite(row.get(field)) for row in rows) if value is not None]
        if values:
            merged[field] = statistics.median(values)
    for field in _MEDIAN_INT_FIELDS:
        values = [value for value in (_finite(row.get(field)) for row in rows) if value is not None]
        if values:
            merged[field] = int(round(statistics.median(values)))
    merged["failed"] = max((int(row.get("failed") or 0) for row in rows), default=0)
    merged["ok"] = all(row.get("ok") is not False and not row.get("error") for row in rows)
    merged["error"] = next((row.get("error") for row in rows if row.get("error")), None)
    merged["source_count"] = len(rows)
    return merged


def _aggregate_runs(items: list[tuple[Path, dict[str, Any]]]) -> list[dict[str, Any]]:
    """Aggregate the same ``(slots, precision, drain)`` across sources in one VRAM tier."""
    groups: dict[tuple[Any, Any, Any], list[dict[str, Any]]] = defaultdict(list)
    kernels = set()
    for _, doc in items:
        for run in doc.get("runs") or []:
            if not _valid_run(run):
                continue
            if run.get("kernel") is not None:
                kernels.add(run.get("kernel"))
            groups[(run.get("slots"), run.get("precision"), bool(run.get("drain")))].append(run)
    if len(kernels) > 1:
        raise ValueError(
            f"同一显存档位下混用了不同 kernel：{sorted(kernels)}；请分开存放或统一 optimization_profile"
        )
    merged = []
    for key in sorted(groups, key=lambda item: (str(item[1]), int(item[0] or 0), item[2])):
        rows = groups[key]
        precision = rows[0].get("precision")
        active = {bool(row.get("precision_active")) for row in rows}
        chosen = {row.get("precision_chosen") for row in rows}
        if len(active) != 1 or len(chosen) != 1:
            raise ValueError(f"同一配置的精度状态不一致：slots={key[0]} precision={precision}")
        merged.append(_median_row(rows))
    return merged


def _merge_documents(items: list[tuple[Path, dict[str, Any]]]) -> dict[str, Any]:
    docs = [doc for _, doc in items]
    gpu = docs[0].get("gpu") or {}
    names = sorted({str((doc.get("gpu") or {}).get("name") or "unknown") for doc in docs})
    capacities = sorted(
        value for value in (_finite((doc.get("gpu") or {}).get("total_gib")) for doc in docs)
        if value is not None
    )
    if not capacities:
        raise ValueError("缺少有效的 GPU 总显存")
    tier = vram_tier_info(statistics.median(capacities))
    merged = dict(docs[0])
    merged["gpu"] = {
        **gpu,
        "name": names[0] if len(names) == 1 else ", ".join(names),
        "total_gib": statistics.median(capacities),
        **tier,
        "gpu_names": names,
        "gpu_gib_values": capacities,
    }
    merged["runs"] = _aggregate_runs(items)
    return merged


def _cell_record(doc: dict[str, Any], min_gain: float, *, guarded=False, grid=False) -> dict[str, Any]:
    data = doc.get("data") or {}
    gpu = doc.get("gpu") or {}
    model = doc.get("model") or {}
    config = doc.get("config") or {}
    warmup = int((doc.get("execution_options") or {}).get("capacity_warmup", 3))
    if grid and warmup != 1:
        raise ValueError('1000 步网格只接受 capacity_warmup=1')
    if not grid and warmup != 3:
        raise ValueError(
            f"capacity_warmup={warmup} 是实验配置，不能写入默认策略表；"
            "先用原始 JSON 比较，确认后再把新默认值写入正式版本"
        )
    runs = [run for run in (doc.get("runs") or []) if _valid_run(run)]
    off_e2e = _find_best(runs, "off", "end_to_end")
    fp16_e2e = _find_best(runs, "fp16", "end_to_end")
    off_run = _find_best(runs, "off", "run")
    fp16_run = _find_best(runs, "fp16", "run")
    pairs = _paired_speedups(runs)

    if off_e2e is None or fp16_e2e is None:
        raise ValueError(
            f"{gpu.get('name')} / {model.get('path')} / "
            f"atoms={data.get('atoms_per_struct')} structures={data.get('structures')} "
            "缺少有效的 off 或 fp16 端到端测点"
        )

    off_total = float(off_e2e["total_s"])
    fp16_total = float(fp16_e2e["total_s"])
    speedup = off_total / fp16_total if fp16_total else None
    raw_winner = "fp16" if fp16_total < off_total else "off"
    raw_gain = (off_total - fp16_total) / off_total if off_total else None
    recommended_precision = "fp16" if raw_gain is not None and raw_gain >= min_gain else "off"
    candidate = fp16_e2e
    if guarded:
        minimum = off_e2e['converged'] - 0.01 * data['structures']
        candidate = _find_best([run for run in runs if run['converged'] >= minimum], 'fp16', 'end_to_end')
        eligible = candidate is not None and candidate['total_s'] < off_total and candidate['total_s'] <= (1 - min_gain) * off_total
        recommended_precision = 'fp16' if eligible else 'off'
    chosen = candidate if recommended_precision == "fp16" else off_e2e

    run_winner = "fp16" if (fp16_run and off_run and fp16_run["run_s"] < off_run["run_s"]) else "off"
    run_wall = [item["run_wall_speedup"] for item in pairs if item.get("run_wall_speedup")]
    run_compute = [item["run_compute_speedup"] for item in pairs if item.get("run_compute_speedup")]

    gpu_name = str(gpu.get("name") or "unknown")
    gpu_names = sorted({str(name) for name in (gpu.get("gpu_names") or [gpu_name])})
    raw_caps = gpu.get("gpu_gib_values")
    if raw_caps is None:
        raw_caps = [gpu.get("total_gib")]
    measured_caps = sorted(
        value for value in (_finite(capacity) for capacity in raw_caps)
        if value is not None
    )
    if not measured_caps:
        raise ValueError(f"缺少有效显存容量：{gpu_name}")
    tier = vram_tier_info(gpu.get("vram_gib") or gpu.get("total_gib"))
    if gpu.get("vram_id") and gpu["vram_id"] != tier["vram_id"]:
        raise ValueError(f"显存档位与容量不一致：{gpu}")
    model_path = str(model.get("path") or "unknown")
    cell = {
        "vram_id": tier["vram_id"],
        "vram_gib": tier["vram_gib"],
        "vram_range_gib": tier["vram_range_gib"],
        "gpu_names": gpu_names,
        "gpu_gib_values": [_round(value, 2) for value in measured_caps],
        # ``gpu_id`` is kept as a migration alias equal to the VRAM tier.  The
        # model name and measured capacities below are provenance only.
        "gpu_id": tier["vram_id"],
        "gpu_name": gpu_name,
        "gpu_gib": _round(statistics.median(measured_caps), 2),
        "model_id": _model_id(model_path),
        "model_family": model.get("family"),
        "model_checkpoint": Path(model_path).name,
        "atoms_per_struct": data.get("atoms_per_struct"),
        "structures": data.get("structures"),
        "structures_requested": data.get("structures_requested"),
        "off_best": _compact_config(off_e2e),
        "fp16_best": _compact_config(fp16_e2e),
        "off_run_best": _compact_config(off_run),
        "fp16_run_best": _compact_config(fp16_run),
        "comparison": {
            "raw_end_to_end_winner": raw_winner,
            "end_to_end_speedup_off_over_fp16": _round(speedup, 4),
            "fp16_end_to_end_gain_fraction": _round(raw_gain, 4),
            "run_only_winner": run_winner,
            "paired_run_wall_speedup_min": min(run_wall) if run_wall else None,
            "paired_run_wall_speedup_median": _round(statistics.median(run_wall), 3) if run_wall else None,
            "paired_run_wall_speedup_max": max(run_wall) if run_wall else None,
            "paired_run_compute_speedup_max": max(run_compute) if run_compute else None,
        },
        "recommendation": {
            "precision": recommended_precision,
            "slots": chosen.get("slots"),
            "target_union_rows": _round(chosen.get("rows_per_union"), 1),
            "expected_end_to_end_speedup": _round(speedup, 4) if recommended_precision == "fp16" else 1.0,
            "min_gain": min_gain,
            "reason": (
                f"FP16 端到端收益 {raw_gain * 100:.1f}% >= 安全余量 {min_gain * 100:.0f}%"
                if recommended_precision == "fp16"
                else f"FP16 端到端收益 {raw_gain * 100:.1f}% < 安全余量 {min_gain * 100:.0f}%"
            ),
        },
        "source_schema": doc.get("schema"),
        "source_file": None,  # filled by build_table
    }
    if guarded:
        cell['eligible_fp16'] = _compact_config(candidate)
        cell['recommendation'].update(
            expected_end_to_end_speedup=_round(off_total / chosen['total_s'], 4),
            reason=f"收敛率最多下降 1 个百分点，FP16 端到端至少节时 {min_gain:.1%}，选择 {recommended_precision}",
        )
    return cell


def _summarize(cells: list[dict[str, Any]]) -> dict[str, Any]:
    def stats(items: list[dict[str, Any]]) -> dict[str, Any]:
        speedups = [
            float(item["comparison"]["paired_run_wall_speedup_max"])
            for item in items
            if item["comparison"].get("paired_run_wall_speedup_max") is not None
        ]
        return {
            "cells": len(items),
            "raw_fp16_end_to_end_wins": sum(
                item["comparison"]["raw_end_to_end_winner"] == "fp16" for item in items
            ),
            "recommended_fp16_end_to_end": sum(
                item["recommendation"]["precision"] == "fp16" for item in items
            ),
            "run_only_speedup_median": _round(statistics.median(speedups), 3) if speedups else None,
            "run_only_speedup_mean": _round(statistics.mean(speedups), 3) if speedups else None,
            "run_only_speedup_max": _round(max(speedups), 3) if speedups else None,
        }

    by_vram: dict[str, dict[str, Any]] = {}
    vram_ids = sorted({cell["vram_id"] for cell in cells})
    for vram_id in vram_ids:
        items = [cell for cell in cells if cell["vram_id"] == vram_id]
        by_vram[vram_id] = {
            "name": vram_id,
            "vram_gib": items[0]["vram_gib"],
            "vram_range_gib": items[0]["vram_range_gib"],
            "gpu_names": sorted({name for item in items for name in item.get("gpu_names", [])}),
            "gpu_gib_values": sorted({
                value for item in items for value in item.get("gpu_gib_values", [])
            }),
            **stats(items),
        }

    by_model: dict[str, dict[str, Any]] = {}
    model_ids = sorted({cell["model_id"] for cell in cells})
    for model_id in model_ids:
        items = [cell for cell in cells if cell["model_id"] == model_id]
        by_model[model_id] = {
            "family": items[0]["model_family"],
            "checkpoint": items[0]["model_checkpoint"],
            **stats(items),
        }

    return {"overall": stats(cells), "by_vram": by_vram, "by_model": by_model}


def _cell_key(cell):
    return (cell['vram_id'], cell['model_id'], cell['atoms_per_struct'], cell['structures'])


def _document_key(doc: dict[str, Any]) -> tuple[Any, ...]:
    data = doc.get("data") or {}
    model = doc.get("model") or {}
    gpu = doc.get("gpu") or {}
    tier = gpu.get("vram_id") or vram_tier_info(gpu.get("total_gib"))["vram_id"]
    return (tier, _model_id(str(model.get("path") or "unknown")),
            data.get("atoms_per_struct"), data.get("structures"))


def _update_runs(doc):
    data = doc['data']
    count = data['structures']
    capacity = _finite(doc['gpu'].get('total_gib'))
    if (not doc['gpu'].get('name') or not doc['model'].get('path') or not data.get('atoms_per_struct')
            or capacity is None or capacity <= 0):
        raise ValueError('结果缺少有效的 GPU、显存、模型路径或原子数')
    if count != data.get('structures_requested', count) or doc['model']['family'] != 'mace':
        raise ValueError('增量更新只接受达到请求结构数的 MACE 搜索结果')
    valid = [run for run in doc['runs'] if _valid_run(run) and run.get('ok')
             and run.get('slots') and 0 < run['slots'] <= count
             and run['precision'] in ('off', 'fp16')
             and run.get('precision_active') == (run['precision'] == 'fp16')
             and run['converged'] + run['max_steps_hit'] == count
             and all((_finite(run.get(field)) or 0) > 0 for field in ('run_s', 'total_s', 'per_structure_ms'))]
    if len({(run.get('kernel'), run['drain']) for run in valid}) > 1:
        raise ValueError('同一负载混用了不同内核或排空模式，请分开建表')
    return valid


def build_table(results_dir: Path, *, min_gain: float = 0.05,
                allow_mixed_anchors: bool = False, previous=None, guarded=False, grid=False) -> dict[str, Any]:
    if not 0.0 <= min_gain < 1.0:
        raise ValueError("--min-gain 必须在 [0, 1) 内")
    paths = [results_dir] if results_dir.is_file() else sorted(results_dir.rglob("*.json"))
    if not paths:
        raise ValueError(f"结果目录里没有 JSON：{results_dir}")

    docs: list[tuple[Path, dict[str, Any]]] = []
    for path in paths:
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            if guarded:
                raise
            continue
        if isinstance(doc, dict) and str(doc.get("schema", "")).startswith("t_mp_adaptive_scan/"):
            docs.append((path, doc))
    if not docs:
        raise ValueError(f"没有找到 schema=t_mp_adaptive_scan/* 的原始结果：{results_dir}")
    if grid:
        guarded = True
        unique = {}
        for path, doc in docs:
            digest = hashlib.sha256(path.read_bytes()).digest()
            if digest in unique:
                print(f'[重复副本] {unique[digest][0]}，保留 {path}')
            unique[digest] = (path, doc)
        docs = list(unique.values())

    anchor_sets: dict[str, tuple[dict[str, Any], list[str]]] = {}
    for path, doc in docs:
        try:
            anchors = _anchors(doc)
            if grid:
                anchors['capacity_warmup'] = doc.get('execution_options', {}).get('capacity_warmup')
                if anchors['max_steps'] != 1000 or anchors['capacity_warmup'] != 1:
                    raise ValueError('网格要求 max_steps=1000、capacity_warmup=1')
        except Exception as exc:  # pragma: no cover - diagnostic path
            raise ValueError(f"读取锚点失败：{path}: {exc}") from exc
        signature = json.dumps(anchors, sort_keys=True, ensure_ascii=False)
        if signature not in anchor_sets:
            anchor_sets[signature] = (anchors, [])
        anchor_sets[signature][1].append(str(path))
    if len(anchor_sets) > 1 and not allow_mixed_anchors:
        details = []
        for anchors, sources in anchor_sets.values():
            details.append(f"  {len(sources)} 份：{anchors}")
        raise ValueError(
            "输入 JSON 的实验锚点不一致，不能合成同一张策略表。请按锚点拆目录，"
            "或显式使用 --allow-mixed-anchors。\n" + "\n".join(details)
        )

    if guarded:
        docs = [
            (path, dict(doc, runs=_update_runs(doc)))
            for path, doc in docs
        ]

    grouped: dict[tuple[Any, ...], list[tuple[Path, dict[str, Any]]]] = defaultdict(list)
    for path, doc in docs:
        grouped[_document_key(doc)].append((path, doc))

    cells: list[dict[str, Any]] = []
    seen: dict[tuple[Any, ...], str] = {}
    for key, items in sorted(grouped.items(), key=lambda pair: repr(pair[0])):
        doc = _merge_documents(items) if len(items) > 1 else items[0][1]
        cell = _cell_record(doc, min_gain, guarded=guarded, grid=grid)
        sources = [
            path.name if results_dir.is_file() else str(path.relative_to(results_dir))
            for path, _ in items
        ]
        cell["source_file"] = sources[0]
        cell["source_files"] = sources
        cell["gpu_names"] = sorted({
            str((item_doc.get("gpu") or {}).get("name") or "unknown")
            for _, item_doc in items
        })
        cell["gpu_gib_values"] = sorted({
            round(value, 2)
            for value in (_finite((item_doc.get("gpu") or {}).get("total_gib"))
                          for _, item_doc in items)
            if value is not None
        })
        actual_key = _cell_key(cell)
        if actual_key in seen:
            raise ValueError(f"同一单元格有重复结果：{actual_key} <- {seen[actual_key]} 与 {sources}")
        seen[actual_key] = ", ".join(sources)
        cells.append(cell)

    first_anchors = next(iter(anchor_sets.values()))[0]
    anchor_mixed = len(anchor_sets) > 1
    if previous is not None:
        if (previous.get('schema') != SCHEMA or not previous['scope']['anchors_consistent'] or anchor_mixed
                or previous['scope']['anchors'] != first_anchors
                or previous['selection_policy']['min_end_to_end_gain_for_fp16'] != min_gain):
            raise ValueError('策略表与新结果的实验条件或收益门槛不一致，请改用新的 --out 和 --csv-out')
        cells.extend(cell for cell in previous['cells'] if _cell_key(cell) not in seen)
    cells.sort(key=_cell_key)
    for cell in cells:
        for capacity in cell.get("gpu_gib_values") or []:
            actual = vram_tier_info(capacity)["vram_id"]
            if actual != cell["vram_id"]:
                raise ValueError(
                    f"显存容量 {capacity} 被分到 {actual}，与 {cell['vram_id']} 不一致"
                )
    table: dict[str, Any] = {
        "schema": SCHEMA,
        "description": (
            "MACE MPtrj 多体系弛豫的端到端（construct + run）性能查找表；"
            "按显存档位组织，GPU 型号只作为来源信息保留；"
            "raw_* 记录严格最小时间，recommendation 记录带安全余量的稳定选择。"
        ),
        "objective": "end_to_end",
        "selection_policy": {
            "min_end_to_end_gain_for_fp16": min_gain,
            "tie_breaker": "off",
            "fallback": {
                "precision": "off",
                "slots": None,
                "target_union_rows": None,
                "policy": "runtime_planner",
            },
        },
        "scope": {
            "model_family": "mace",
            "benchmark": "MPtrj relaxation",
            "gpu_grouping": "vram_tier",
            "vram_tiers_gib": [nominal for _, nominal in reversed(VRAM_TIERS)],
            "search_mode": "FAST",
            "anchors": first_anchors,
            "anchors_consistent": not anchor_mixed,
            "skipped_slot_notes": (
                "11 GiB 档位的 6 个高显存槽位点因预算/实测峰值被跳过；"
                "对应配置仍使用该档位可行槽位中最快者。"
            ),
        },
        "gpu_grouping": {
            "dimension": "vram_tier",
            "lower_thresholds_gib": [lower for lower, _ in reversed(VRAM_TIERS)],
            "nominal_tiers_gib": [nominal for _, nominal in reversed(VRAM_TIERS)],
            "note": "策略键为显存档位；gpu_names/gpu_gib_values 仅记录来源设备",
        },
        "vram_profiles": {},
        "model_profiles": {},
        "cells": cells,
        "summary": _summarize(cells),
        "source": {
            "result_json_count": len(docs),
            "cell_count": len(cells),
            "cell_digest_sha256": hashlib.sha256(
                json.dumps(cells, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
        },
    }
    table["vram_profiles"] = table["summary"]["by_vram"]
    if guarded:
        table['source']['updated_keys'] = [list(key) for key in sorted(seen)]
        table['scope']['skipped_slot_notes'] = '仅比较有效测点。含 eligible_fp16 的记录已按收敛率筛选。'
    table["model_profiles"] = table["summary"]["by_model"]
    return table


def _dump(table: dict[str, Any]) -> str:
    return json.dumps(table, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _dump_csv(table: dict[str, Any]) -> str:
    fields = [
        "vram_id",
        "vram_gib",
        "gpu_names",
        "gpu_gib_values",
        "model_id",
        "model_checkpoint",
        "atoms_per_struct",
        "structures",
        "raw_winner",
        "raw_end_to_end_speedup",
        "recommended_precision",
        "recommended_slots",
        "target_union_rows",
        "off_total_s",
        "fp16_total_s",
        "fp16_gain_percent",
        "run_speedup_median",
        "run_speedup_max",
        "run_speedup_compute_max",
    ]
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for cell in table["cells"]:
        comparison = cell["comparison"]
        recommendation = cell["recommendation"]
        writer.writerow(
            {
                "vram_id": cell["vram_id"],
                "vram_gib": cell["vram_gib"],
                "gpu_names": ";".join(cell.get("gpu_names") or []),
                "gpu_gib_values": ";".join(str(value) for value in cell.get("gpu_gib_values") or []),
                "model_id": cell["model_id"],
                "model_checkpoint": cell["model_checkpoint"],
                "atoms_per_struct": cell["atoms_per_struct"],
                "structures": cell["structures"],
                "raw_winner": comparison.get("raw_end_to_end_winner"),
                "raw_end_to_end_speedup": comparison.get("end_to_end_speedup_off_over_fp16"),
                "recommended_precision": recommendation.get("precision"),
                "recommended_slots": recommendation.get("slots"),
                "target_union_rows": recommendation.get("target_union_rows"),
                "off_total_s": cell["off_best"].get("total_s"),
                "fp16_total_s": cell["fp16_best"].get("total_s"),
                "fp16_gain_percent": _round(
                    100.0 * float(comparison.get("fp16_end_to_end_gain_fraction") or 0.0), 2
                ),
                "run_speedup_median": comparison.get("paired_run_wall_speedup_median"),
                "run_speedup_max": comparison.get("paired_run_wall_speedup_max"),
                "run_speedup_compute_max": comparison.get("paired_run_compute_speedup_max"),
            }
        )
    return stream.getvalue()


def _runtime_grid(table: dict) -> str:
    lines = ['"""Generated by build_lookup_table.py --grid. Exact relaxation recommendations."""',
             '', f'VRAM_TIERS = {VRAM_TIERS!r}', 'GRID = {']
    for cell in table['cells']:
        key = (cell['vram_gib'], cell['model_id'], cell['atoms_per_struct'], cell['structures'])
        choice = cell['recommendation']
        value = (choice['precision'], choice['slots'])
        lines.append(f'    {key!r}: {value!r},')
    references = {}
    for cell in table['cells']:
        key = (cell['vram_gib'], cell['model_checkpoint'], cell['atoms_per_struct'], cell['structures'])
        choice = cell['recommendation']
        references[key] = dict(target_union_rows=choice['target_union_rows'],
                               expected_speedup=choice['expected_end_to_end_speedup'],
                               cell_source=cell['source_files'])
    names = {cell['vram_gib']: cell['gpu_names'] for cell in table['cells']}
    return '\n'.join([*lines, '}', f'ANCHORS = {pformat(table["scope"]["anchors"])}',
                      f'GPU_NAMES = {pformat(names)}', f'REFERENCES = {pformat(references)}', ''])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    here = Path(__file__).resolve()
    package = here.parents[1]
    search = package.parent / "results"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=search, help="原始 t_mp.py JSON 目录")
    parser.add_argument(
        "--out",
        type=Path,
        default=package / "policy" / "mace_mptrj_policy.json",
        help="输出策略表 JSON",
    )
    parser.add_argument(
        "--csv-out",
        type=Path,
        help="输出便于审阅的 CSV 单元格汇总",
    )
    parser.add_argument("--min-gain", type=float, default=0.05, help="启用 FP16 的最小端到端收益比例")
    parser.add_argument("--allow-mixed-anchors", action="store_true")
    parser.add_argument("--check", action="store_true", help="只检查现有 --out 是否与重建结果一致")
    parser.add_argument('--update', action='store_true', help='从单份 JSON 或目录增量更新策略，保留其他测点')
    parser.add_argument('--grid', action='store_true', help='从 results 重建独立的 1000 步、预热 1 次策略表')
    args = parser.parse_args(argv)
    args.runtime_grid = None
    if args.grid:
        if args.allow_mixed_anchors or args.update:
            parser.error('--grid 使用全部同条件原始数据重建，不能与 --update 或 --allow-mixed-anchors 合用')
        default = package / 'policy/mace_mptrj_policy.json'
        if args.out == default:
            args.out = default.with_name('mace_mptrj_1000_w1.json')
            args.runtime_grid = package / 'src/fastmd/accuracy/_lookup_grid.py'
    return args


def _replace_file(path: Path, text: str) -> None:
    with NamedTemporaryFile('w', dir=path.parent, encoding='utf-8', delete=False) as stream:
        temp = Path(stream.name)
        stream.write(text)
    temp.chmod(path.stat().st_mode if path.exists() else 0o644)
    temp.replace(path)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.csv_out = args.csv_out or args.out.with_suffix('.csv')
    if args.out.resolve() == args.csv_out.resolve():
        raise ValueError('JSON 和 CSV 输出路径必须不同')
    previous = None
    if args.update:
        if args.allow_mixed_anchors:
            raise ValueError('增量更新要求实验条件一致')
        if args.out.exists():
            previous = json.loads(args.out.read_text(encoding='utf-8'))
    table = build_table(
        args.results.resolve(),
        min_gain=args.min_gain,
        allow_mixed_anchors=args.allow_mixed_anchors,
        previous=previous, guarded=args.update, grid=args.grid,
    )
    text = _dump(table)
    csv_text = _dump_csv(table)
    if args.runtime_grid and args.csv_out.resolve() == args.runtime_grid.resolve():
        raise ValueError('CSV 与内置表输出路径必须不同')
    if args.check:
        if args.runtime_grid and (not args.runtime_grid.exists() or
                                  args.runtime_grid.read_text(encoding='utf-8') != _runtime_grid(table)):
            print(f'[不同步] {args.runtime_grid}', file=sys.stderr)
            return 1
        if not args.out.exists():
            print(f"[错误] 查找表不存在：{args.out}", file=sys.stderr)
            return 1
        current = json.loads(args.out.read_text(encoding="utf-8"))
        if current != table:
            print(f"[不同步] {args.out} 与 {args.results} 的当前内容不一致", file=sys.stderr)
            return 1
        if not args.csv_out.exists() or args.csv_out.read_text(encoding="utf-8") != csv_text:
            print(f"[不同步] {args.csv_out} 与 {args.results} 的当前内容不一致", file=sys.stderr)
            return 1
        print(f"[通过] {args.out} / {args.csv_out} 与 {len(table['cells'])} 个单元格一致")
        return 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.csv_out.parent.mkdir(parents=True, exist_ok=True)
    _replace_file(args.csv_out, csv_text)
    _replace_file(args.out, text)
    if args.runtime_grid:
        args.runtime_grid.parent.mkdir(parents=True, exist_ok=True)
        _replace_file(args.runtime_grid, _runtime_grid(table))
    summary = table["summary"]["overall"]
    print(
        f"[写入] {args.out}：{summary['cells']} 个单元格 | "
        f"FP16 原始端到端胜出 {summary['raw_fp16_end_to_end_wins']} 个 | "
        f"{args.min_gain:.0%} 余量推荐 {summary['recommended_fp16_end_to_end']} 个 | "
        f"run 加速中位数 {summary['run_only_speedup_median']}x"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
