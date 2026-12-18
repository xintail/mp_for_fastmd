#!/usr/bin/env python3
"""Query the measured MACE mixed-precision policy table.

The script is deliberately dependency-free (standard library only), so it can be used
from the release package before or after the source overlay is synchronized into the
``fastmd`` repository.

Examples::

    python query_policy.py --vram 48 --model mace-large \
        --atoms 64 --structures 512
    python query_policy.py --gpu "RTX 2080 Ti" --model mace-small \
        --atoms 64 --structures 512 --objective run --json
    python query_policy.py --list vrams
    python query_policy.py --list cells
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys
from typing import Any


DEFAULT_TABLE = Path(__file__).with_name("mace_mptrj_policy.json")
OBJECTIVES = ("end_to_end", "run")
SCHEMAS = ("fastmd.mixed_precision.lookup/v1", "fastmd.mixed_precision.lookup/v2")
VRAM_TIERS = ((85.0, 96), (56.0, 64), (40.0, 48), (20.0, 24), (0.0, 11))


def load_table(path: Path = DEFAULT_TABLE) -> dict[str, Any]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("schema") not in SCHEMAS:
        raise ValueError(f"不支持的策略表 schema：{doc.get('schema')!r}")
    return doc


def _norm(text: str) -> str:
    return "".join(char for char in text.lower() if char.isalnum())


def vram_tier_id(gib: float) -> str:
    """Map a measured total VRAM in GiB to the shared VRAM-tier key."""
    try:
        value = float(gib)
    except (TypeError, ValueError):
        raise ValueError(f"无效的显存容量：{gib!r}") from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"无效的显存容量：{gib!r}")
    for lower, nominal in VRAM_TIERS:
        if value >= lower:
            return f"vram_{nominal}gb"
    raise ValueError(f"无效的显存容量：{gib!r}")


def _is_vram_table(table: dict[str, Any]) -> bool:
    return table.get("schema") == "fastmd.mixed_precision.lookup/v2" or "vram_profiles" in table


def _profiles(table: dict[str, Any]) -> dict[str, Any]:
    return table.get("vram_profiles") if _is_vram_table(table) else table.get("gpu_profiles") or {}


def _profile_gpu_names(profile: dict[str, Any]) -> list[str]:
    names = profile.get("gpu_names") or profile.get("measured_gpu_names") or []
    if isinstance(names, str):
        names = [names]
    if profile.get("name"):
        names = list(names) + [str(profile["name"])]
    return [str(name) for name in names if name]


def resolve_vram(table: dict[str, Any], query: float | int | str) -> str:
    """Resolve actual VRAM (or an unambiguous GPU alias) to a VRAM-tier key."""
    profiles = _profiles(table)
    if not profiles:
        raise ValueError("策略表中没有显存配置")
    if not _is_vram_table(table):
        return resolve_gpu(table, str(query))

    guess = None
    if isinstance(query, (int, float)) and not isinstance(query, bool):
        guess = vram_tier_id(query)
    else:
        text = str(query).strip()
        match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:g|gb|gib)?", text, flags=re.IGNORECASE)
        if match:
            guess = vram_tier_id(float(match.group(1)))
    if guess is not None:
        if guess not in profiles:
            raise KeyError(f"策略表中没有显存档位 {guess}；可用：{sorted(profiles)}")
        return guess

    query_norm = _norm(str(query))
    exact_tiers = [
        vram_id for vram_id, profile in profiles.items()
        if _norm(vram_id) == query_norm or _norm(str(profile.get("name", ""))) == query_norm
    ]
    if len(exact_tiers) == 1:
        return exact_tiers[0]
    if len(exact_tiers) > 1:
        raise ValueError(f"显存查询 {query!r} 匹配到多个档位：{exact_tiers}")

    exact_aliases = [
        vram_id for vram_id, profile in profiles.items()
        if any(_norm(name) == query_norm for name in _profile_gpu_names(profile))
    ]
    if len(exact_aliases) == 1:
        return exact_aliases[0]
    if len(exact_aliases) > 1:
        raise ValueError(
            f"型号 {query!r} 同时出现在多个显存档位 {exact_aliases}；"
            "请改用 --vram <实际显存GiB>"
        )

    partial = [
        vram_id for vram_id, profile in profiles.items()
        if any(query_norm and (
            query_norm in _norm(name) or _norm(name) in query_norm
        ) for name in _profile_gpu_names(profile))
    ]
    if len(partial) == 1:
        return partial[0]
    if len(partial) > 1:
        raise ValueError(
            f"型号查询 {query!r} 有歧义，匹配到多个显存档位：{partial}；"
            "请改用 --vram <实际显存GiB>"
        )
    raise KeyError(f"策略表中没有显存档位或唯一型号 {query!r}；可用：{sorted(profiles)}")


def resolve_gpu(table: dict[str, Any], query: str) -> str:
    if _is_vram_table(table):
        return resolve_vram(table, query)
    profiles = table.get("gpu_profiles") or {}
    if not profiles:
        raise ValueError("策略表中没有 GPU 配置")
    query_norm = _norm(query)
    exact = [
        gpu_id
        for gpu_id, profile in profiles.items()
        if _norm(gpu_id) == query_norm or _norm(str(profile.get("name", ""))) == query_norm
    ]
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        raise ValueError(f"GPU 查询 {query!r} 匹配到多个精确条目：{exact}")
    partial = [
        gpu_id
        for gpu_id, profile in profiles.items()
        if query_norm in _norm(str(profile.get("name", ""))) or _norm(str(profile.get("name", ""))) in query_norm
    ]
    if len(partial) == 1:
        return partial[0]
    if len(partial) > 1:
        raise ValueError(f"GPU 查询 {query!r} 有歧义，匹配到：{partial}")
    raise KeyError(f"策略表中没有 GPU {query!r}；可用：{sorted(profiles)}")


def resolve_model(table: dict[str, Any], query: str) -> str:
    profiles = table.get("model_profiles") or {}
    if not profiles:
        raise ValueError("策略表中没有模型配置")
    query_path = Path(query)
    query_candidates = {_norm(query), _norm(query_path.stem), _norm(query_path.name)}
    exact = []
    for model_id, profile in profiles.items():
        values = {
            _norm(model_id),
            _norm(str(profile.get("checkpoint", ""))),
            _norm(Path(str(profile.get("checkpoint", ""))).stem),
        }
        if values & query_candidates:
            exact.append(model_id)
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        raise ValueError(f"模型查询 {query!r} 匹配到多个检查点：{exact}")
    q = _norm(query_path.stem or query)
    partial = [
        model_id
        for model_id in profiles
        if q and (q in _norm(model_id) or _norm(model_id) in q)
    ]
    if len(partial) == 1:
        return partial[0]
    if len(partial) > 1:
        raise ValueError(f"模型查询 {query!r} 有歧义，匹配到：{partial}")
    raise KeyError(f"策略表中没有模型 {query!r}；可用：{sorted(profiles)}")


def _cell_vram_id(cell: dict[str, Any]) -> str | None:
    return cell.get("vram_id") or cell.get("gpu_id")


def _exact_cell(table: dict[str, Any], gpu_id: str, model_id: str,
                atoms: int, structures: int) -> dict[str, Any] | None:
    for cell in table.get("cells") or []:
        if (
            _cell_vram_id(cell) == gpu_id
            and cell.get("model_id") == model_id
            and int(cell.get("atoms_per_struct") or -1) == int(atoms)
            and int(cell.get("structures") or -1) == int(structures)
        ):
            return cell
    return None


def _nearest_cell(table: dict[str, Any], gpu_id: str, model_id: str,
                  atoms: int, structures: int) -> dict[str, Any] | None:
    candidates = [
        cell
        for cell in table.get("cells") or []
        if _cell_vram_id(cell) == gpu_id and cell.get("model_id") == model_id
    ]
    if not candidates:
        return None

    def distance(cell: dict[str, Any]) -> tuple[float, int]:
        a = max(int(cell.get("atoms_per_struct") or 1), 1)
        s = max(int(cell.get("structures") or 1), 1)
        return (
            abs(math.log(max(atoms, 1) / a)) + 0.5 * abs(math.log(max(structures, 1) / s)),
            int(cell.get("atoms_per_struct") or 0),
        )

    return min(candidates, key=distance)


def _fallback(reason: str, *, objective: str, min_gain: float) -> dict[str, Any]:
    return {
        "status": "fallback",
        "policy": "runtime_planner",
        "objective": objective,
        "min_gain": min_gain,
        "precision": "off",
        "slots": None,
        "target_union_rows": None,
        "expected_speedup": 1.0,
        "confidence": "none",
        "reason": reason,
        "recommended_action": (
            "保持 FP32，并把 slots/union_rows 留给运行时规划器；"
            "如需为当前负载生成精确策略，请使用 mytest/mp_search 重新搜索。"
        ),
    }


def recommend(
    table: dict[str, Any],
    *,
    gpu: str | None = None,
    vram_gib: float | None = None,
    model: str,
    atoms: int,
    structures: int,
    objective: str = "end_to_end",
    min_gain: float | None = None,
    allow_nearest: bool = False,
) -> dict[str, Any]:
    """Return a configuration recommendation for one workload.

    Exact cells use the measured off/FP16 results.  Missing cells fall back to FP32 + the
    runtime planner unless ``allow_nearest=True``, in which case a low-confidence nearest
    measured workload is returned with the matched cell recorded explicitly.
    """
    if objective not in OBJECTIVES:
        raise ValueError(f"objective 必须是 {OBJECTIVES}，得到 {objective!r}")
    if int(atoms) < 1 or int(structures) < 1:
        raise ValueError("atoms 和 structures 必须为正整数")
    default_gain = float(
        (table.get("selection_policy") or {}).get("min_end_to_end_gain_for_fp16", 0.05)
    )
    gain = default_gain if min_gain is None else float(min_gain)
    if not 0.0 <= gain < 1.0:
        raise ValueError("min_gain 必须在 [0, 1) 内")

    is_vram = _is_vram_table(table)
    try:
        if vram_gib is not None:
            if is_vram:
                gpu_id = resolve_vram(table, vram_gib)
            else:
                # Legacy table: choose the device whose measured memory maps to
                # the same shared tier, if there is exactly one.
                wanted = vram_tier_id(vram_gib)
                matches = [
                    key for key, profile in (table.get("gpu_profiles") or {}).items()
                    if profile.get("total_gib") and vram_tier_id(profile["total_gib"]) == wanted
                ]
                if len(matches) != 1:
                    raise KeyError(f"旧策略表中没有唯一匹配 {wanted} 的设备：{matches}")
                gpu_id = matches[0]
        elif gpu is not None:
            gpu_id = resolve_gpu(table, gpu)
        else:
            raise ValueError("需要指定 --vram（显存 GiB）或可唯一解析的 --gpu")
        model_id = resolve_model(table, model)
    except (KeyError, ValueError) as exc:
        reason = str(exc.args[0]) if exc.args else str(exc)
        return _fallback(reason, objective=objective, min_gain=gain)

    cell = _exact_cell(table, gpu_id, model_id, atoms, structures)
    status = "exact"
    if cell is None and allow_nearest:
        cell = _nearest_cell(table, gpu_id, model_id, atoms, structures)
        status = "nearest"
    if cell is None:
        return _fallback(
            f"没有精确测点：vram={gpu_id}, model={model_id}, "
            f"atoms={atoms}, structures={structures}",
            objective=objective,
            min_gain=gain,
        )

    off = cell["off_best"]
    half = cell["fp16_best"]
    off_total = float(off["total_s"])
    half_total = float(half["total_s"])
    e2e_ratio = off_total / half_total if half_total else 1.0
    e2e_raw_winner = "fp16" if half_total < off_total else "off"
    e2e_raw_slots = half["slots"] if e2e_raw_winner == "fp16" else off["slots"]
    if objective == "end_to_end":
        candidate = cell.get('eligible_fp16', half)
        candidate_total = candidate['total_s'] if candidate else None
        use_fp16 = bool(candidate and candidate_total < off_total and candidate_total <= (1 - gain) * off_total)
        if 'eligible_fp16' in cell and min_gain is None:
            use_fp16 = cell['recommendation']['precision'] == 'fp16'
        chosen = candidate if use_fp16 else off
        expected = off_total / chosen['total_s']
        raw_winner = e2e_raw_winner
        raw_speedup = e2e_ratio
        raw_slots = e2e_raw_slots
        if candidate is None:
            reason = '没有满足收敛率约束的 FP16 配置，使用 FP32'
        else:
            reason = f'FP16 端到端节时 {1 - candidate_total / off_total:.1%}，安全余量 {gain:.1%}'
    else:
        off_run = cell["off_run_best"]
        half_run = cell["fp16_run_best"]
        if off_run is None or half_run is None:
            return _fallback(
                "该单元格缺少 off 或 fp16 的 run 测点",
                objective=objective,
                min_gain=gain,
            )
        run_ratio = float(off_run["run_s"]) / float(half_run["run_s"])
        gain_fraction = run_ratio - 1.0
        run_raw_winner = "fp16" if float(half_run["run_s"]) < float(off_run["run_s"]) else "off"
        run_raw_slots = half_run["slots"] if run_raw_winner == "fp16" else off_run["slots"]
        use_fp16 = gain_fraction >= gain and run_raw_winner == "fp16"
        chosen = half_run if use_fp16 else off_run
        expected = run_ratio if use_fp16 else 1.0
        raw_winner = run_raw_winner
        raw_speedup = run_ratio
        raw_slots = run_raw_slots
        e2e_note = (
            "该选择针对稳态 run；按端到端 construct+run 口径，"
            + (
                "FP16 仍然更快。"
                if e2e_raw_winner == "fp16"
                else "FP16 会被构造/捕获成本拖慢。"
            )
        )
        reason = (
            f"FP16 run 加速 {run_ratio:.3f}x，扣除安全余量后选择 "
            f"{'fp16' if use_fp16 else 'off'}；{e2e_note}"
        )

    profile = (table.get("vram_profiles" if is_vram else "gpu_profiles") or {}).get(gpu_id, {})
    vram_id = gpu_id if is_vram else (
        vram_tier_id(profile["total_gib"]) if profile.get("total_gib") else None
    )
    vram_gib_value = profile.get("vram_gib") if is_vram else None
    if vram_gib_value is None and profile.get("total_gib"):
        vram_gib_value = int(vram_id.split("_")[1].removesuffix("gb")) if vram_id else None
    result: dict[str, Any] = {
        "status": status,
        "policy": table.get("schema"),
        "objective": objective,
        "min_gain": gain,
        "vram_id": vram_id,
        "vram_gib": vram_gib_value,
        # Kept for callers written against the v1 schema.
        "gpu_id": gpu_id,
        "gpu_name": cell.get("gpu_name"),
        "gpu_names": cell.get("gpu_names") or ([cell.get("gpu_name")] if cell.get("gpu_name") else []),
        "model_id": model_id,
        "model_checkpoint": cell.get("model_checkpoint"),
        "atoms_per_struct": cell.get("atoms_per_struct"),
        "structures": cell.get("structures"),
        "precision": "fp16" if use_fp16 else "off",
        "slots": chosen.get("slots"),
        "target_union_rows": chosen.get("rows_per_union"),
        "expected_speedup": round(expected, 4),
        "confidence": "measured" if status == "exact" else "low",
        "reason": reason,
        "raw_best": {
            "objective": objective,
            "winner": raw_winner,
            "precision": raw_winner,
            "slots": raw_slots,
            "speedup": round(raw_speedup, 4),
        },
        "end_to_end_raw_winner": {
            "winner": e2e_raw_winner,
            "precision": e2e_raw_winner,
            "slots": e2e_raw_slots,
            "speedup": round(e2e_ratio, 4),
        },
        "off_best": off,
        "fp16_best": half,
        "eligible_fp16": cell.get('eligible_fp16', half),
        "run_only": {
            "winner": cell["comparison"].get("run_only_winner"),
            "speedup_max": cell["comparison"].get("paired_run_wall_speedup_max"),
            "speedup_median": cell["comparison"].get("paired_run_wall_speedup_median"),
        },
        "caveats": [
            "弛豫性能推荐不代表数值误差达标，请在目标任务上复测。",
            "适用锚点见策略表 scope.anchors；更换 fmax、max_steps、drain 或数据分布后需要重新搜索。",
        ],
    }
    if status == "nearest":
        result["reason"] = (
            f"没有精确测点；使用最近负载 {cell.get('atoms_per_struct')}×{cell.get('structures')}，"
            f"置信度低。原始判断：{reason}"
        )
    return result


def _print_table_listing(table: dict[str, Any]) -> None:
    print(
        f"{'vram_id':<16} {'model_id':<24} {'atoms':>5} {'structs':>7} "
        f"{'raw':>5} {'rec':>5} {'slots':>6} {'rows/u':>7} {'e2e x':>7} {'run max':>7}"
    )
    for cell in table.get("cells") or []:
        comparison = cell.get("comparison") or {}
        recommendation = cell.get("recommendation") or {}
        print(
            f"{str(_cell_vram_id(cell) or '-'):<16} {cell['model_id']:<24} "
            f"{cell['atoms_per_struct']:>5} {cell['structures']:>7} "
            f"{comparison.get('raw_end_to_end_winner', '-'):>5} "
            f"{recommendation.get('precision', '-'):>5} "
            f"{str(recommendation.get('slots', '-')):>6} "
            f"{str(recommendation.get('target_union_rows', '-')):>7} "
            f"{str(comparison.get('end_to_end_speedup_off_over_fp16', '-')):>7} "
            f"{str(comparison.get('paired_run_wall_speedup_max', '-')):>7}"
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    source.add_argument('--grid', action='store_const', dest='table',
                        const=DEFAULT_TABLE.with_name('mace_mptrj_1000_w1.json'), help='查询 1000 步网格表')
    parser.add_argument(
        "--vram", "--vram-gib", dest="vram_gib", type=float,
        help="实际可用显存 GiB；按 11/24/48/64/96 GiB 档位查询",
    )
    parser.add_argument(
        "--gpu",
        help="兼容入口：仅在型号唯一对应一个显存档位时使用；RTX 4090 等歧义型号请用 --vram",
    )
    parser.add_argument("--model")
    parser.add_argument("--atoms", type=int)
    parser.add_argument("--structures", type=int)
    parser.add_argument("--objective", choices=OBJECTIVES, default="end_to_end")
    parser.add_argument("--min-gain", type=float, default=None)
    parser.add_argument(
        "--allow-nearest",
        action="store_true",
        help="没有精确负载时使用同 GPU/模型下的最近测点（低置信度）",
    )
    parser.add_argument("--json", action="store_true", help="输出纯 JSON")
    parser.add_argument("--list", choices=("vrams", "gpus", "models", "cells"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    table = load_table(args.table)
    if args.list:
        if args.list in ("vrams", "gpus"):
            payload: Any = table.get("vram_profiles") or table.get("gpu_profiles") or {}
        elif args.list == "models":
            payload = table.get("model_profiles") or {}
        else:
            _print_table_listing(table)
            return 0
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    missing = [name for name in ("model", "atoms", "structures") if getattr(args, name) is None]
    if args.vram_gib is None and args.gpu is None:
        missing.append("vram")
    if missing:
        print(
            "[错误] 需要给出 --vram（或唯一可解析的 --gpu）以及 --model --atoms --structures；"
            "或使用 --list vrams/models/cells。缺少：" + ", ".join(missing),
            file=sys.stderr,
        )
        return 2
    result = recommend(
        table,
        gpu=args.gpu,
        vram_gib=args.vram_gib,
        model=args.model,
        atoms=args.atoms,
        structures=args.structures,
        objective=args.objective,
        min_gain=args.min_gain,
        allow_nearest=args.allow_nearest,
    )
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(f"状态: {result['status']} | 置信度: {result['confidence']}")
        print(f"建议: precision={result['precision']} slots={result['slots']} "
              f"target_union_rows={result['target_union_rows']} "
              f"expected_speedup={result['expected_speedup']}x")
        print(f"原因: {result['reason']}")
        for caveat in result.get("caveats") or []:
            print(f"提示: {caveat}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
