"""多槽位一次求值底座：M 个结构各占一个槽位，一次模型调用算完全部能量与力。

``neb_multi.py``（M 个 NEB image）与 ``phonon_batch.py``（N 个位移结构）共用这一份，
不再各抄一遍。

调用链与早期 ``StillMDModel.forward`` 实验实现保持一致：

    SlotLayout → slot_union_demand → slot_union_builder → build
    （溢出就按实测需求重分配，headroom=0.5，最多 4 次）→ system_energy_derivative

用法::

    evaluator = BatchEvaluator(adapter, device="cuda")
    energies, forces = evaluator.evaluate([atoms_a, atoms_b, ...])
    # energies: (S,) float64；forces: list[np.ndarray(n_i, 3)] float64
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from fastmd.execution.replica_batch import union_capacity, union_triplet_capacity
from fastmd.execution.system_batch import (
    SlotLayout,
    slot_union_builder,
    slot_union_demand,
    system_energy_derivative,
)

#: 候选邻居的 skin（Å）。与 ``fastmd/config.py:450`` 的默认值一致。
CANDIDATE_SKIN = 2.0

#: 容量溢出后重分配时给的余量，以及最多重试次数（照抄 ``StillMDModel.forward``）。
HEADROOM = 0.5
MAX_OVERFLOW_RETRIES = 4


class _Union:
    def __init__(self, builder):
        self.builder = builder
        self.capture = None
        self.outputs = None

    def derivative(self, adapter, graph, replay):
        if not replay:
            return system_energy_derivative(adapter, self.builder.batch, graph, stress=False)
        if self.capture is None:
            stream = torch.cuda.Stream(device=self.builder.device)
            stream.wait_stream(torch.cuda.current_stream(self.builder.device))
            with torch.cuda.stream(stream):
                system_energy_derivative(adapter, self.builder.batch, graph, stress=False)
            stream.synchronize()
            capture = torch.cuda.CUDAGraph()
            with torch.cuda.graph(capture, stream=stream):
                self.outputs = system_energy_derivative(adapter, self.builder.batch, graph, stress=False)
            self.capture = capture
        self.capture.replay()
        return self.outputs


class BatchEvaluator:
    """把一批结构作为槽位，一次 ``system_energy_derivative`` 算完全部能量与力。

    按槽位布局、原子种类顺序及晶胞复用最近四个构造器。每次更新坐标并筛选邻居，
    候选失效时重建，容量溢出时重新分配。可选重放固定缓冲区上的求力计算。
    """

    def __init__(self, adapter, device, candidate_skin=CANDIDATE_SKIN, *, slots=None, replay=False):
        if slots is not None and slots < 1:
            raise ValueError('slots must be positive')
        self.slots = slots
        self.adapter = adapter
        self.device = device
        self.candidate_skin = float(candidate_skin)
        self.line_graph = adapter.topology_spec().triplet_cutoff is not None
        self.replay = replay
        self._unions = OrderedDict()
        self.stats = dict(builders=0, hits=0, refreshes=0, captures=0, replays=0)

    # ------------------------------------------------------------- 内部
    def _demand(self, positions, layout, cells, numbers, atoms, headroom=0.0):
        """按当前几何实测一次邻居需求，返回 (u_capacity, t_capacity)。"""
        pairs, triplets = slot_union_demand(
            self.adapter, positions, layout=layout, cells=cells,
            atomic_numbers=numbers, atoms=atoms,
            candidate_skin=self.candidate_skin, device=self.device)
        return (union_capacity(pairs, line_graph=self.line_graph, headroom=headroom),
                union_triplet_capacity(triplets, headroom=headroom)
                if self.line_graph else 0)

    # ------------------------------------------------------------- 对外
    def evaluate(self, structures):
        """structures: list[ase.Atoms] → (energies (S,) float64, forces list[np.ndarray])。"""
        if not structures:
            raise ValueError("BatchEvaluator.evaluate needs at least one structure")
        if self.slots and len(structures) > self.slots:
            chunks = [self.evaluate(structures[start:start + self.slots])
                      for start in range(0, len(structures), self.slots)]
            return np.concatenate([energy for energy, _ in chunks]), [
                force for _, forces in chunks for force in forces]
        device = self.device
        atoms = [len(a) for a in structures]
        if any(n < 1 for n in atoms):
            raise ValueError("every structure needs at least one atom")
        layout = SlotLayout(tuple(atoms))
        if not all(structure.pbc.all() for structure in structures):
            raise ValueError('Slot unions require periodic structures in all three directions')
        species = np.concatenate([structure.numbers for structure in structures]).astype(np.int32)
        lattice = np.stack([structure.cell.array for structure in structures])
        key = (tuple(atoms), species.tobytes(), lattice.tobytes())
        positions = torch.as_tensor(
            np.concatenate([structure.positions for structure in structures]),
            dtype=torch.float32, device=device).contiguous()
        union = self._unions.pop(key, None)
        if union is not None:
            graph, status = union.builder.build(positions, rebuild_candidates=False)
            if bool(status.overflow.item()):
                self.stats['refreshes'] += 1
                graph, status = union.builder.build(positions)
                if bool(status.overflow.item()):
                    union = None
        if union is None:
            if len(self._unions) >= 4:
                self._unions.popitem(last=False)
            numbers = torch.as_tensor(species, dtype=torch.int32, device=device)
            cells = torch.as_tensor(lattice, dtype=torch.float64, device=device)
            for attempt in range(MAX_OVERFLOW_RETRIES):
                u_capacity, t_capacity = self._demand(
                    positions, layout, cells, numbers, atoms, headroom=HEADROOM if attempt else 0.0)
                builder = slot_union_builder(
                    self.adapter, layout=layout, cells=cells, atomic_numbers=numbers,
                    atoms=atoms, u_capacity=u_capacity, t_capacity=t_capacity,
                    candidate_skin=self.candidate_skin, device=device)
                graph, status = builder.build(positions)
                if not bool(status.overflow.item()):
                    break
            else:
                raise RuntimeError('BatchEvaluator: the slot union kept overflowing its capacity')
            union = _Union(builder)
            self.stats['builders'] += 1
        else:
            self.stats['hits'] += 1
        self._unions[key] = union
        if self.replay:
            self.stats['captures'] += int(union.capture is None)
            self.stats['replays'] += 1
        energies, forces = union.derivative(self.adapter, graph, self.replay)
        energies = energies.reshape(-1).cpu().numpy().astype(np.float64)
        forces = forces.cpu().numpy().astype(np.float64)

        # 按槽位行区间切回每个结构
        out = []
        for start, count in zip(layout.starts, atoms):
            out.append(forces[start:start + count])
        return energies, out


def install_linear_precision_for_batch(adapter, resolved, *, union_rows: int):
    """按真实 union 行数安装 ``ResolvedConfig.linear_precision``。

    ``BatchEvaluator`` 直接走 eager 的 ``system_energy_derivative``，不会经过
    ``MultiSystemMolecularDynamics`` 的入口安装逻辑。因此 NEB / 声子脚本必须显式调用这里，
    否则 ``LINEAR_PRECISION`` 只是请求，模型实际仍按 FP32 计算。

    返回 ``LinearPrecisionGuard``；调用方应放在 ``with guard:`` 中，退出时恢复模型。
    ``with`` 入口会调用 ``guard.validate()``，确认模型仍处于冻结的 eval 状态。
    """
    from fastmd.accuracy.mixed_precision import (
        RECOMMENDED_MIN_UNION_ROWS,
        install_linear_precision,
    )

    module = getattr(adapter, "module", adapter)
    min_union_rows = getattr(
        resolved, "linear_precision_min_union_rows", RECOMMENDED_MIN_UNION_ROWS)
    return install_linear_precision(
        module,
        getattr(resolved, "linear_precision", "off"),
        union_rows=int(union_rows),
        min_union_rows=int(min_union_rows),
    )


def precision_manifest_fields(plan: Mapping[str, Any]) -> dict[str, Any]:
    """把 ``guard.manifest()`` 中适合写入 CSV 的字段展开成标量。"""
    coverage = plan.get("coverage")
    if isinstance(coverage, Mapping):
        protected_modules = int(coverage.get("protected_modules", 0) or 0)
        patched_linear_modules = int(coverage.get("patched_linear_modules", 0) or 0)
    else:
        protected_modules = ""
        patched_linear_modules = ""
    group_precisions = plan.get("group_precisions") or {}
    return {
        "family": plan.get("family") or "",
        "backend": plan.get("backend") or "",
        "active": bool(plan.get("active", False)),
        "group_precisions": ";".join(
            f"{name}={precision}" for name, precision in sorted(group_precisions.items())
        ),
        "protected_modules": protected_modules,
        "patched_linear_modules": patched_linear_modules,
        "cached_weight_bytes": int(plan.get("cached_weight_bytes", 0) or 0),
        "checkpoint_tensors_changed": bool(
            plan.get("checkpoint_tensors_changed", False)
        ),
    }


def format_precision_plan(plan: Mapping[str, Any]) -> str:
    """把精度计划压成一行，供脚本日志审阅。"""
    fields = precision_manifest_fields(plan)
    coverage = plan.get("coverage")
    if isinstance(coverage, Mapping):
        coverage_text = (
            f"protected_modules={fields['protected_modules']}, "
            f"patched_linear_modules={fields['patched_linear_modules']}"
        )
    else:
        coverage_text = "none"
    return (
        f"requested={plan.get('requested')!r} chosen={plan.get('chosen')!r} "
        f"family={fields['family']!r} backend={fields['backend']!r} "
        f"installed={bool(plan.get('installed'))} active={fields['active']} "
        f"group_precisions={fields['group_precisions'] or '{}'} "
        f"coverage=({coverage_text}) reason={plan.get('reason')}"
    )


def balanced_precision_orders(
    precisions,
    cycles: int,
) -> list[tuple[str, ...]]:
    """生成正序、倒序交替的精度测量顺序。

    扫描时 GPU 频率、温度与分配器状态会随运行时间变化。若每个规模都固定按
    off -> fp16 -> bf16 -> auto 测量，靠后的精度可能系统性偏快。按周期交错各精度的
    测量顺序，使同一精度在奇偶轮次分别处于靠前与靠后位置，可以减少这种顺序误差。
    """
    ordered = tuple(dict.fromkeys(precisions))
    cycles = int(cycles)
    if cycles < 0:
        raise ValueError("cycles must be nonnegative")
    if not ordered or cycles == 0:
        return []
    reverse = tuple(reversed(ordered))
    return [ordered if index % 2 == 0 else reverse for index in range(cycles)]
