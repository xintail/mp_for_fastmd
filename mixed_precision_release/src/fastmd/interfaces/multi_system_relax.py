"""在整步(whole-step)CUDA 图的槽位中对众多体系做结构弛豫：每个体系用 ASE 的 FIRE，晶胞固定或使用 ASE 的
FrechetCellFilter，结构在槽位之间持续流入流出。

:class:`MultiSystemRelaxation` 对一串结构逐个完成 ASE 那样的弛豫
（``FIRE(atoms).run(fmax, steps)``，变胞时用 ``FIRE(FrechetCellFilter(atoms))``；ASE 的默认参数）：既支持 MatRIS，
也支持由引擎求导、且声明其体系可作为**一个不相交并集**一起求值（或让每个体系在自身原子上做池化）、并接受引擎
逐边位移(per-edge shift)的模型（MACE 的 ``ScaleShiftMACE``、SevenNet、CHGNet 与 ORB v3，同
:class:`~fastmd.interfaces.multi_system_md.MultiSystemMolecularDynamics`）。最多 ``slots`` 个结构同时在各个
union（并集）的槽位里弛豫（:mod:`fastmd.execution.system_relax`）：一个 union 的全部结构，每个 FIRE 步只做一次
建图、一次模型调用和一次反向传播；``steps_per_launch`` 个步被捕获成一张 CUDA 图；优化器状态和每个体系的收敛判定
都留在设备上。每个窗口结束时读取一次各体系的相位(phase)；已收敛、达到步数上限或失败的结构离开它的槽位，下一个
放得下的结构被**原位**写入该槽位，无需重新捕获(recapture)（即 in-flight 批处理）。结果按输入结构逐个返回。
"""
from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, replace
import gc
import math
import time

import numpy as np
import torch
from ase import Atoms

from ..execution.replica_batch import DEFAULT_UNION_ROWS
from ..execution.system_relax import (
    ACTIVE,
    FINISHED,
    IDLE,
    PENDING,
    PHASES,
    FIREParameters,
    SlotRelaxationRunner,
    SystemFIRE,
    relaxation_builder,
)
from ..adapters.protocol import NegotiationError
from .multi_system_md import (UNION_THROUGHPUT_SLACK, MultiSystemMolecularDynamics, _ran_out_of_memory,
                              _SlotUnion, step_seconds_at)
from .replica_md import _COUNTERS

# 相邻槽位尺寸档(size class)之间的比值：一个结构被放进能容纳它的最小一档，因此当它所属的那一档还有结构在排队时，
# 一个槽位里最多有五分之一的空行（若按此网格分出的档数多于槽位数，比值会翻倍，直到每一档都分到一个槽位，
# 空置比例的上界也随之翻倍）。
SLOT_CLASS_RATIO = 1.25
# 默认槽位数（``slots`` 与 ``union_rows`` 均为 None 时）：在所有被测 union 中，取"实测每秒行数"落在最优 union 的
# 1 - UNION_THROUGHPUT_SLACK 倍以内（见 multi_system_md 中的注释）的**最小** union，条件是：结构数量足够时它至少有
# 这么多槽位，且它的一个窗口耗时不低于 IN_FLIGHT_MIN_WINDOW_SECONDS；否则就让每个结构各占一个槽位（#79 的默认行为）。
# 更小的 union 能把自己的行一直留给仍在弛豫的结构（有结构收敛就把下一个结构接进来），结束时留给最后排空(drain)的
# 结构也更少；因此当每秒行数已经走平、而单步耗时相对"窗口之间的主机工作"和"排空时的重新捕获"又较长时，小 union 更优
# （ORB v3 用 IEEE FP32、MatRIS 10M 跑 #79 的 WBM 数据集：从几百行起，20k 行/s 和 10k 行/s 就已走平，64 个槽位的一个
# 窗口就要 0.7 s 以上；ORB 的最优槽位数正是 64，实测区间为 32 到 256）。若每秒行数一路增长到"所有结构都在跑"
# （MACE-MPA-0、SevenNet-0）仍未见平台，或单步耗时很短，那就让每个结构各占一个槽位。
THROUGHPUT_MIN_SLOTS = 64
# in-flight union 的最短窗口时长（秒）：窗口之间的主机侧工作（取回已完成结构的结果、把新结构写进空出来的槽位、
# 一次候选(candidate)刷新：GB200 主机上 64 个槽位约 10-20 ms/窗口）以及各个排空时的重新捕获，对快模型的小 union 来说，
# 代价超过它那些"已经跑完的行"的代价（CHGNet 0.3.0 与开 TF32 的 ORB v3，窗口约 0.1 s 时：64 个槽位比早先的默认慢
# 4-7%，而那时是每个结构各占一个槽位）。
IN_FLIGHT_MIN_WINDOW_SECONDS = 0.2
# 排空(drain)：把 union 重新捕获一次，只保留其中**仍在弛豫**的体系（在此之前，已完成体系每一步都跟着其他体系一起被
# 求值；若已没有结构可写入，则每个体系各自占一个按其自身原子数分配的槽位；在此之前，仍在弛豫的体系保留原槽位，只把
# "已没有任何排队结构放得下"的那些槽位剔掉）。触发条件是该操作能赚回 DRAIN_PAYBACK 倍于估算的重新捕获耗时：
# 其收益为"仍在弛豫的体系预计还要走的步数"乘以"实测步时减去较小 union 的步时"（实测步时按构建期的探针 ``step_seconds_at``
# 缩放），或者为"自该 union 接收这些体系以来，已完成体系的行所花掉的时间"（队列刚空时，仍在弛豫的多是刚开始的体系，
# 它们已走步数的中位数会低估后续所需步数）。它们还剩多少步是未知的：就按其中位数已走的步数估计（一组里最慢的结构，
# 步数可达中位数的数倍：WBM、MACE-MPA-0、变胞情形下，中位数 37，最大 914）。快模型的重新捕获代价相当于它很多步的
# 节省（SevenNet-0 在 #79 的 WBM 集上：0.64-0.72 s，而每步只省 3-15 ms），因此它在尾部的排空可能"花得比省得多"；
# 上述回本倍数正是在兜住这一点。小到无法做探针测量的 union 被视为"等它的 kernel 启动"，不排空。步时随行数增长的模型，
# 每完成一个结构都能省很多，会早早排空，并且只要还划算就再排空（ORB v3 用 IEEE FP32 在 #79 的 WBM 集上：排空四次）；
# 快模型每步只省几毫秒，只在尾部（如果会的话）才排空。这个决策读取的是实测时间，因此一个 union 是否排空、何时排空，
# 可能每次运行都不同（随之改变的还有那些被移动的体系的分组(rounding)：``drain=False`` 则保持 union 不变）。
DRAIN_PAYBACK = 2.0
# ……而且每次排空最多只把行数降到原来的这一比例：每次排空至少让 union 减半，因此尾部会排空若干次（直到只剩一个结构的
# union）。若一次排空留下的行还是太多，它在下次排空之前省不下什么，而这点是那些仍在弛豫的体系的步数无法预见的
# （ORB v3 用 IEEE FP32、变胞、256 个 WBM 结构：六次这类排空中有五次，在下次排空之前花掉的时间超过了省下的）。
DRAIN_FRACTION = 0.5
# 只有在仍有至少这么多个体系在弛豫时，才把"预计剩余步数"计入收益：样本太少时其中位数说明不了剩下要多久，而且尾部最后
# 几个结构实际走的步数会远少于它们迄今为止的步数（SevenNet-0、变胞、#79 的 WBM 集：最后一个结构在第 464-494 步
# （总 542-545 步）时排空了一个 1,409-1,499 行的 union，耗时 0.65 s，却只省下 0.1-0.25 s）。样本更少时，只按
# "已完成的行已花掉的时间"决定是否排空。
DRAIN_MIN_SYSTEMS = 4
# 变胞弛豫时晶胞可能收缩：union 的排序键里存的是排队晶胞按此系数压缩后的尺寸。
CELL_FILTER_COMPRESSION = 0.8


@dataclass
class RelaxationResult:
    """单个结构的弛豫结果：``atoms`` 是最终结构（位置；若用了晶胞过滤器，还包括其晶胞），并挂了一个
    ``SinglePointCalculator`` 携带它的能量、力（以及应力）；``fmax`` 是优化器意义上的最大力行（用晶胞过滤器时
    取过滤器的，且包含晶胞那几行：这正是 ASE 的收敛判据）；``steps`` 是它走过的 FIRE 步数（相当于 ASE 的
    ``nsteps``）；``status`` 为 "converged"、"max_steps" 或 "failed"（能量或力非有限：给出该步的位置、那些非有限
    值，且 ``fmax`` 为 inf）；``trajectory``（配合 ``trajectory_interval``）是以该间隔挂在 ASE 观察者上的那些状态
    （``SystemRecords.read``：``steps``、``energies``、``positions``、``forces``、``stresses`` 与 ``cells``）。"""

    index: int
    atoms: Atoms
    energy: float
    forces: np.ndarray
    stress: np.ndarray | None
    fmax: float
    steps: int
    status: str
    trajectory: dict | None = None

    @property
    def converged(self) -> bool:
        return self.status == "converged"


def plan_slots(sizes: Sequence[int], slots: int) -> tuple[list[int], list[int], list[list[int]]]:
    """为 ``slots`` 个同时运行、原子数分别为 ``sizes`` 的结构给出 ``(ceilings, first, queues)``：结构数量不超过
    ``slots`` 时，每个结构各占一个槽位（每个槽位的上限就是它自己的原子数）；否则按比值为 ``SLOT_CLASS_RATIO`` 的
    等比网格划分尺寸档（每个结构进能容纳它的最小一档，每档的上限取该档中最大的结构；若档数多于槽位数，则比值翻倍），
    槽位再按各档的原子总数比例分配（先每档一个，之后每个新增槽位给"每槽原子数"最多的那一档，槽位数始终不超过结构数）。
    ``first``：每个槽位里第一个放入的结构；``queues``：每档其余结构按输入顺序排成的队列，每档一个队列，
    最小的档在前。"""
    sizes = [int(n) for n in sizes]
    if len(sizes) <= slots:
        return list(sizes), list(range(len(sizes))), []
    ratio = SLOT_CLASS_RATIO
    while True:
        grid, value = [], min(sizes)
        while value < max(sizes) and ratio * min(sizes) < max(sizes):
            grid.append(value)
            value = max(value + 1, math.ceil(value * ratio))
        grid.append(max(value, max(sizes)))  # one class holds them all once the ratio spans the sizes
        members: dict[int, list[int]] = {}
        for index, n in enumerate(sizes):
            members.setdefault(next(c for c in grid if c >= n), []).append(index)
        if len(members) <= slots:
            break
        ratio *= 2.0
    classes = sorted(members)
    work = [sum(sizes[i] for i in members[c]) for c in classes]
    share = [1] * len(classes)
    for _ in range(slots - len(classes)):  # each next slot to the class with the most atoms per slot
        open_classes = [k for k, c in enumerate(classes) if share[k] < len(members[c])]
        if not open_classes:
            break
        share[max(open_classes, key=lambda k: (work[k] / share[k], -k))] += 1
    ceilings, first, queues = [], [], []
    for k, c in enumerate(classes):
        queue = list(members[c])
        count = share[k]
        ceiling = max(sizes[i] for i in queue)
        ceilings += [ceiling] * count
        first += queue[:count]
        queues.append(queue[count:])
    return ceilings, first, queues


class _SlotRelaxationEngine(MultiSystemMolecularDynamics):
    """承担 :class:`~fastmd.interfaces.multi_system_md.MultiSystemMolecularDynamics` 的槽位 union 职责（协商、
    自检、实测显存、共享一个 graph pool 的多个 union、捕获与容量增长），但每个 union 的积分器换成
    :class:`~fastmd.execution.system_relax.SystemFIRE`、运行器换成
    :class:`~fastmd.execution.system_relax.SlotRelaxationRunner`。私有类：弛豫流程的驱动器。"""

    _entry = "MultiSystemRelaxation"

    def __init__(self, model, systems, *, relaxation: dict, admit_cells, structures=None, planner=None, first=None,
                 drain: bool = True, in_flight: bool = False, **options) -> None:
        self._relaxation = relaxation
        self._drain = drain
        self._admit_cells = admit_cells
        # 若槽位交给运行时决定：所有结构、给定行数下 union 的槽位规划器（即 ``plan_slots`` 的
        # ``(ceilings, first, queues)``），以及作为 ``systems`` 传入的那些结构（即 ``first``）。
        self._structures, self._planner, self._first = structures, planner, first
        self.in_flight = in_flight  # 结构为槽位排队（别的结构结束时被写进这些槽位）
        self.slot_plan = None  # 规划器算出的槽位（若规划器运行过）
        # union 被重新捕获时以 (旧 union, [(新 union, 它承接的旧 union 槽位), ...]) 调用。
        self.moved = lambda old, parts: None
        # MD 构造函数的恒温器参数在此无用：积分器是 FIRE（它的 float64 状态，与 Nose-Hoover 链的一样，
        # 对 float64 模型同样适用）。
        super().__init__(model, systems, ensemble="nvt_nhc", **options)

    def _union_rows(self, union_rows):
        """弛豫场景下的"每个 union 的行数"（对应 ``MultiSystemMolecularDynamics._union_rows``）：槽位交给运行时决定
        （有规划器）时，取实测每秒行数落在最优值 ``UNION_THROUGHPUT_SLACK`` 比例之内的最小 union，且至少有
        ``THROUGHPUT_MIN_SLOTS`` 个槽位，同时它的一个窗口耗时不低于 ``IN_FLIGHT_MIN_WINDOW_SECONDS``
        （槽位按规划分配，且各自的首个结构已就位）；否则按规划让每个结构各占一个槽位；若槽位数或行数是显式给出的，
        就照给定值。探针测量同时为排空定价（``MultiSystemRelaxation._drain``）：它们也按给定的槽位数或行数运行，
        上限为该 union 的行数，除非完全不排空。"""
        rows = DEFAULT_UNION_ROWS if union_rows is None else union_rows
        requested = min(int(rows), max(sum(self.ceilings), 1))
        if self._planner is None and not self._drain:  # nothing to choose or price
            self._step_seconds = []
            return requested, None
        # （每步的应力：用晶胞过滤器时取过滤器的；晶胞固定时取轨迹记录里的应力）
        stress = bool(self._relaxation["cell_filter"] or self._relaxation.get("record_stress"))
        points = self._step_seconds = self._probe_step_seconds(min(sum(self.ceilings), requested), stress=stress,
                                                               stop_when_level=True)
        if self._planner is None or len(points) < 2:
            return requested, None
        best = max(size / seconds for size, seconds, *_ in points)
        chosen = min(size for size, seconds, *_ in points if size / seconds >= (1.0 - UNION_THROUGHPUT_SLACK) * best)
        window = self.steps_per_launch * step_seconds_at(points, sum(self._planner(chosen, True)[0]))
        if window < IN_FLIGHT_MIN_WINDOW_SECONDS:  # every structure in a slot (as planned: all that fit)
            return rows, {**self._throughput_record(points, sum(self.ceilings)), "in_flight_window_s": round(window, 4)}
        return self._plan_slots(chosen), {**self._throughput_record(points, chosen),
                                          "in_flight_window_s": round(window, 4)}

    def _plan_slots(self, rows: int, *, at_least: bool = True) -> int:
        """规划器为 ``rows`` 行的 union 给出的槽位（``at_least`` 为真时不少于 ``THROUGHPUT_MIN_SLOTS`` 个），
        并把各自的首个结构放进去（其余结构排队）；返回"能一次容纳这些槽位的每个 union 行数"。"""
        ceilings, first, queues = self.slot_plan = self._planner(rows, at_least)
        self.in_flight = bool(queues)
        if (list(first), list(ceilings)) != (self._first, self.ceilings):
            self.ceilings, self.systems, self._first = list(ceilings), len(first), list(first)
            self._system_tables([self._structures[index] for index in first])
        return max(sum(ceilings), 1) if queues else DEFAULT_UNION_ROWS

    def _size_unions(self, plan, union_rows: int):
        """对应 ``MultiSystemMolecularDynamics._size_unions``；区别在于：当槽位是规划器给的、而实测显存只允许比
        这些槽位所需更少的行时，就改成一个 union 里少放几个槽位、该 union 用显存允许的行数（而不是拆成若干个各含这些
        槽位的 union：更小的 union 结束时留给排空的结构更少，而每个 union 的增长都意味着一次捕获）。"""
        chosen, plan = super()._size_unions(plan, union_rows)
        if self._planner is None or self.slot_plan is None or chosen >= sum(self.ceilings):
            return chosen, plan
        rows = self._plan_slots(chosen, at_least=False)
        self._capacity_tiers()  # MatRIS 的余量(headroom)随槽位中的体系变化
        plan.decisions[-1].evidence["slots"] = len(self.ceilings)
        return rows, plan

    def _start_union(self, union, positions: list, momenta: list) -> None:
        """为 ``union`` 建起 FIRE 积分器，其各体系在 ``positions`` 处处于 pending 状态，并建起它的第一个运行器。"""
        union.atoms = [len(self._numbers[index]) for index in range(union.start, union.stop)]
        union.carried = False
        union.cells = torch.as_tensor(np.stack(self._cells[union.start:union.stop]), dtype=torch.float64,
                                      device=self.device)
        union.numbers, coordinates = self._union_tables(union, positions)
        integrator = SystemFIRE(union.layout, device=self.device, **self._relaxation)
        for slot, index in enumerate(range(union.start, union.stop)):
            integrator.write_system(slot, positions=positions[slot], cell=self._cells[index])
        integrator.sync()
        union.integrator = integrator
        # 处于 in-flight 模式时，从一开始就为成对项(pair)预留增长余量：被写进释放槽位的结构会改变 union 的计数，而弛豫
        # 最初的几步使原子（和晶胞）移动最多（ORB v3 用 IEEE FP32、64 个槽位：它的第一个窗口就撑大了 union，耗时 1.7 s）。
        # 三元组(triplet)保留模型自己的分档（每个补位的三元组都会跑线图(line graph)的角网络）；当每个结构都占一个槽位时，
        # 成对项也一样要留（SevenNet-0、变胞：不留余量时它的 union 增长不上去）。
        self._set_demand_capacities(union, coordinates, first=True)
        self._capture(union, coordinates, integrator.momenta.to(torch.float32), forces=None)

    def _capture(self, union, positions, momenta, *, forces) -> None:
        """按 ``union`` 当前容量建一个运行器（若给出 ``forces``，即该状态已缓存好的力，则不是首次捕获而是重新捕获），
        其 builder 使用积分器当前的晶胞。"""
        torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        self._keep_graph_pool_alive()
        integrator = union.integrator
        builder = relaxation_builder(
            self._adapter, cell_filter=integrator.cell_filter, layout=union.layout,
            cells=integrator.cells if integrator.cell_filter else union.cells, atomic_numbers=union.numbers,
            atoms=union.atoms, u_capacity=union.u_capacity, t_capacity=union.t_capacity,
            candidate_skin=self.candidate_skin, device=self.device, admit_cells=self._admit_cells)
        union.runner = SlotRelaxationRunner(
            model=self._adapter, builder=builder, integrator=integrator, positions=positions, momenta=momenta,
            forces=forces, steps_per_launch=self.steps_per_launch, warmup=self._config.capacity.warmup,
            graph_pool=self._graph_pool, config=self._config, recapture=forces is not None,
            validate_isolated_atoms=not self._config.handle_isolated_atoms)
        torch.cuda.synchronize(self.device)
        union.capture_seconds.append(time.perf_counter() - started)

    @torch.no_grad()
    def write_structure(self, union, slot: int, atoms: Atoms) -> None:
        """把 ``atoms``（构造时已校验过）**原位**写入 ``union`` 的第 ``slot`` 个槽位：在 builder 里更新它的元素种类、
        晶胞和原子数，在积分器里放入一个 pending 状态、带全新优化器的体系。调用方随后需要调用
        :meth:`commit_writes`。"""
        builder = union.runner.builder
        numbers = np.asarray(atoms.get_atomic_numbers(), dtype=np.int32)
        cell = np.asarray(atoms.cell.array, dtype=np.float64)
        cell64 = builder.check_cell(cell)
        builder.write_system(slot, atomic_numbers=torch.as_tensor(numbers), cell=cell64, fill_number=int(numbers[0]))
        union.integrator.write_system(slot, positions=atoms.get_positions(), cell=cell)
        index = union.start + slot
        self._numbers[index], self._cells[index] = numbers, cell
        self.masses[index] = np.asarray(atoms.get_masses(), dtype=np.float64)
        self.templates[index] = atoms.copy()
        self._writes[index] += 1
        union.atoms[slot] = len(numbers)
        union.cells[slot].copy_(cell64)
        union.numbers.copy_(builder.atomic_numbers_real)

    @torch.no_grad()
    def compact(self, position: int, keep: list[int], *, own_size: bool = True) -> None:
        """把 ``_unions`` 中位置 ``position`` 处的 union 换成只含其 ``keep`` 这些槽位的体系（仍在弛豫的那些）的新 union：
        每个体系占一个按其自身原子数分配的槽位（``own_size``）或沿用原槽位的上限，优化器状态随之迁移
        （:meth:`SystemFIRE.take_systems`），并重新捕获；它其余槽位的体系视为已完成并被收集。捕获失败会抛异常且
        不改变任何东西：旧的 union、它的运行器以及各体系的表都保持原样。"""
        old = self._unions[position]
        union = self._carry(old, keep, own_size=own_size)
        for name in _COUNTERS:
            union.accumulated[name] = old.accumulated[name] + old.runner.stats()[name]
        union.recaptures = old.recaptures + 1
        union.capture_seconds = old.capture_seconds + union.capture_seconds
        self._unions[position] = union
        self.moved(old, [(union, keep)])
        old.runner = old.integrator = None

    def _split(self, union, positions, momenta, forces, why: str):
        """``union`` 增长时 CUDA 显存不够（``why``）：把它仍在弛豫的体系（状态不为 idle 的槽位）改为在两个各占约一半
        行数的 union 里继续（若某一部分又显存不足，就再分成四个、八个……），每个槽位保留原上限、体系的优化器状态随之
        迁移（``_carry``），按各部分的需求加上增长余量捕获，并替换掉 ``union`` 的位置；若某个体系单独一个都放不下，
        则抛出 :class:`~fastmd.adapters.protocol.NegotiationError`。返回这些部分。"""
        slots = [slot for slot, phase in enumerate(union.integrator.phase.tolist()) if int(phase) != IDLE]
        position, count, length = self._unions.index(union), 2, len(self._numbers)

        def release(parts) -> None:  # 释放目前为止已捕获的各部分及其对应的各体系表
            for part in parts:
                part.runner = part.integrator = None
            for table in (self._numbers, self._cells, self.templates, self.masses, self._writes, self.ceilings):
                del table[length:]
            self.systems = length

        while True:
            groups = [[slots[k] for k in group] for group in
                      self._split_groups([union.layout.ceilings[slot] for slot in slots], count)]
            if max(sum(union.layout.ceilings[slot] for slot in group) for group in groups) >= union.layout.rows:
                raise NegotiationError(f"MultiSystemRelaxation: {why}, and it holds one structure: relax it with "
                                       "less memory in use")
            parts, failure = [], None
            try:
                for group in groups:
                    parts.append(self._carry(union, group, own_size=False))
            except (torch.OutOfMemoryError, RuntimeError) as error:
                if not _ran_out_of_memory(error):  # a cueq kernel's out-of-memory is a RuntimeError
                    release(parts)
                    raise
                failure = str(error).splitlines()[0][:160]
            except BaseException:
                release(parts)
                raise
            if failure is None:
                break
            release(parts)  # 在 except 块之外调用：否则异常的 traceback 会一直占住失败部分的缓冲区
            parts = []
            gc.collect()
            torch.cuda.empty_cache()
            if len(groups) == len(slots):
                raise NegotiationError(f"MultiSystemRelaxation: {why}, and a union of one structure ran out of CUDA "
                                       f"memory too ({failure}): relax them with less memory in use")
            count *= 2
        parts[0].accumulated = dict(union.accumulated)
        parts[0].recaptures = union.recaptures + 1
        parts[0].capture_seconds = union.capture_seconds + parts[0].capture_seconds
        parts[0].max_edge_count, parts[0].max_triplet_count = union.max_edge_count, union.max_triplet_count
        self._unions[position:position + 1] = parts
        self.splits.append((union.layout.rows, [part.layout.rows for part in parts], why))
        self.moved(union, list(zip(parts, groups)))
        union.runner = union.integrator = None
        return parts

    def _carry(self, old, slots: list[int], *, own_size: bool) -> _SlotUnion:
        """由 ``old`` 中 ``slots`` 这些槽位的体系组成一个新 union：每个体系占一个按其自身原子数分配的槽位
        （``own_size``）或沿用原槽位的上限，优化器状态随之迁移（:meth:`SystemFIRE.take_systems`），按它们的需求加上
        增长余量捕获，并把各体系的表追加到末尾。捕获失败会抛异常且不改变任何东西。"""
        integrator = old.integrator
        atoms = [integrator.host_atoms[slot] for slot in slots]
        ceilings = atoms if own_size else [old.layout.ceilings[slot] for slot in slots]
        start = len(self._numbers)
        union = _SlotUnion(start, start + len(slots), ceilings)
        union.carried = True
        cells = integrator.cells if integrator.cell_filter else old.cells
        union.atoms = list(atoms)
        union.cells = cells.index_select(0, torch.as_tensor(slots, device=self.device)).clone()
        union.numbers = torch.cat([old.numbers[old.layout.starts[slot]:old.layout.starts[slot] + n]
                                   for slot, n in zip(slots, ceilings)])
        union.integrator = SystemFIRE(union.layout, device=self.device, **self._relaxation)
        union.integrator.take_systems(integrator, slots)
        union.integrator.sync()
        positions = union.integrator.positions.to(torch.float32)
        self._set_demand_capacities(union, positions)
        self._capture(union, positions, union.integrator.momenta.to(torch.float32), forces=union.integrator.forces)
        for slot in slots:  # 新 union 中这些体系的各体系表（行范围为 start..stop）
            index = old.start + slot
            for table in (self._numbers, self._cells, self.templates, self.masses, self._writes):
                table.append(table[index])
        self.ceilings += ceilings
        self.systems += len(slots)
        return union

    def _set_demand_capacities(self, union, positions, *, first: bool = False) -> None:
        """按 ``positions`` 处的需求，为 ``union`` 设定带增长余量的容量（``_set_capacities``；若是它的 ``first``
        次捕获，则只给成对项留余量），并记录这次需求测量所花的时间（``demand_seconds``：即对 union 做一次 eager
        构建的时间，也是重新捕获开销的一部分）。"""
        torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        self._set_capacities(union, positions, **({"pair_headroom": self.in_flight} if first else {"grown": True}))
        torch.cuda.synchronize(self.device)
        union.demand_seconds = time.perf_counter() - started

    @torch.no_grad()
    def commit_writes(self, union) -> None:
        """写入 ``union`` 之后要做的事：更新积分器的派生状态、运行器的镜像量，以及该 union 的候选列表
        （所有写入共用一次刷新）。"""
        integrator, runner = union.integrator, union.runner
        integrator.sync()
        runner.reset(positions=integrator.positions.to(torch.float32), momenta=integrator.momenta.to(torch.float32),
                     forces=integrator.forces.to(runner.forces.dtype), potential_energy=integrator.potential_energy,
                     reset_counters=False)


class MultiSystemRelaxation:
    """对 ``structures`` 中的结构逐个做弛豫（见模块 docstring）。

    Parameters
    ----------
    model:
        一个 adapter，或一个由 :func:`~fastmd.adapters.load_adapter` 加载的名字/检查点路径（``model_path``、
        ``model_dtype`` 的用法与之相同）；可用的模型同 ``MultiSystemMolecularDynamics``（若模型既未声明
        ``"union"`` 也未声明 ``"segments"``，或没有声明接受引擎的逐边位移，则抛出
        :class:`~fastmd.adapters.protocol.NegotiationError`）。
    structures:
        ASE 的 atoms，三维全周期，各自带自己的晶胞，且不含约束(constraints)；在构造时校验（连同模型支持的元素一起：
        把"未进入槽位的那些结构"所含的元素集中到一个结构上测一次）。
    fmax, max_steps:
        对应 ASE 的 ``run(fmax, steps)``：当一个结构的最大力行低于 ``fmax`` 时判定收敛（单位 eV/Å；用晶胞过滤器时
        取过滤器的行，其中包含晶胞那几行），走满 ``max_steps`` 步仍未收敛则停止。
    cell_filter:
        None（晶胞固定）或 ``"frechet"``：即 ASE 的 ``FrechetCellFilter`` 及其默认参数（以原子数作为晶胞因子、
        不加压强、包含所有应变分量）。
    fire:
        :class:`~fastmd.execution.system_relax.FIREParameters`；默认取 ASE ``FIRE`` 的默认参数。
    slots:
        显式设置 ``InferenceConfig(linear_precision="auto")`` 且未指定槽位、并集行数或自定义阈值时，
        优先按显存、检查点、原子数和结构数查表；未命中时保持 FP32 并按吞吐规划槽位。
        同时弛豫的结构数；默认（``union_rows`` 也为 None）时由模型实测吞吐决定（见 ``THROUGHPUT_MIN_SLOTS`` 的注释）：
        当每秒行数已走平且这样的一个窗口耗时够长时，一个 union 里至少放 64 个槽位（实测显存允许的行数更少时相应减少），
        否则让每个结构各占一个槽位；给了 ``union_rows`` 时，则按规划的槽位上限能放进该行数的个数来定。结构数多于槽位数时，
        槽位按尺寸档分配（``plan_slots``），一个槽位空出来就由同档的下一个结构补入，本档没有了就取"能放下的最大的一档"。
    steps_per_launch:
        每次捕获的窗口里包含多少个 FIRE 步：一个结构在它的窗口结束时才离开槽位。默认 5：弛豫初期原子（和晶胞）移动快，
        若一个窗口的位移超出候选列表的 skin 就会被重放（变胞弛豫最初的几个窗口里，10 步的窗口确实如此）；而重新捕获
        （排空）时，窗口是在它的 warmup 里跑完的；一个窗口只让主机读一次。
    drain:
        在"能回本"时（见 ``DRAIN_PAYBACK`` 的注释；队列未空之前只剔除"已没有排队结构放得下"的槽位），把 union 重新
        捕获为只含其仍在弛豫的结构；它读的是实测时间，因此是否发生、何时发生可能在多次运行之间不同。
    union_rows, capacity_headroom, config, device, self_check:
        同 :class:`~fastmd.interfaces.multi_system_md.MultiSystemMolecularDynamics`（``union_rows`` 限制每个 union
        中槽位的总行数；自检在"一开始就占槽位的结构"上运行，用默认槽位时则在所有结构上运行，且都在槽位规划之前完成；
        一个 union 的首次捕获带增长余量，若增长时 CUDA 显存不足则分裂，其仍在弛豫的体系的优化器状态随之迁移）。
    trajectory_interval, trajectory_stress:
        按"挂在它优化器上、``interval = trajectory_interval`` 的 ASE 观察者"所看到的样子记录每个结构的状态
        （每走该步数的整数倍记录一次，含起始步；``<= 0`` 时只记录第 ``-trajectory_interval`` 步）：位置、模型给出的力、
        能量、晶胞（用晶胞过滤器时），以及应力（用晶胞过滤器或开启 ``trajectory_stress`` 时）；这些量在设备上随每一步
        求值产生，并在该结构离开槽位时一次读回（``RelaxationResult.trajectory``）。晶胞固定但开启 ``trajectory_stress``
        时，每一步都会求应力。显存预分配：``max_steps // trajectory_interval + 1`` 条记录再加一条临时记录，每条按
        "每个槽位行 48 字节 + 每个槽位 160 字节"计（另外每个槽位 72 字节存最后一条应力）。
    enable_compile:
        用 ``torch.compile`` 编译 FIRE 优化器自己的步进热路径（``SystemFIRE.step_pre_force`` /
        ``step_post_force``）：模型层的 ``enable_compile`` 只覆盖求值，而 FIRE 的每系统点积、时间步/混合更新和晶胞
        过滤器的矩阵指数是一长串浮点 64 的小内核（一次变胞步约 400 个内核），启动受限且从未被融合过；编译后熔成约 147 个，
        步进单独提速约 3–4 倍，且能在槽位运行器的整步 CUDA 图里正常捕获（不重编译）。默认关闭：编译引入一次性的 warmup
        成本与机器精度级的浮点重排（位置仍逐位一致），对需要严格逐位复现的场景保持关闭。
    measure_memory:
        ``False`` 跳过构造期的 eager/capture 显存拟合探针，直接按给定槽位/union 行数捕获；
        若真实捕获 OOM，仍由启动回退将 union 行数减半。适合多配置隔离搜索，不建议作为生产默认。
    validate_queued:
        是否在构造时额外检查尚未进入槽位的结构：模型支持元素与候选邻居容量（默认 True）。
        搜索扫描已固定同一数据集/模型时可设 False 省掉每个候选的一次额外模型求值。

    未一开始进入槽位的结构，会在主机上接受与槽位构建相同的检查（模型支持的元素、候选缓冲区、以及配置拒绝孤立原子时的
    孤立原子检查）。弛豫之后才出现的情况（变胞后压缩到超出这些检查所容许的尺度，或比 union 排序键所容许的更薄）会从
    :meth:`run` 抛出；此时已得到的结果仍留在 ``results`` 里。
    """

    def __init__(self, model, structures: Sequence[Atoms], *, fmax: float = 0.05, max_steps: int = 1000,
                 cell_filter: str | None = None, fire: FIREParameters | None = None, slots: int | None = None,
                 steps_per_launch: int = 5, union_rows: int | None = None, capacity_headroom: float | None = None,
                 drain: bool = True, config=None, model_path: str | None = None, model_dtype: str | None = None,
                 device=None, self_check: bool = True, trajectory_interval: int | None = None,
                 trajectory_stress: bool = False, enable_compile: bool = False,
                 measure_memory: bool = True, validate_queued: bool = True) -> None:
        where = "MultiSystemRelaxation"
        if isinstance(fmax, bool) or not isinstance(fmax, (int, float)) or not math.isfinite(fmax) or fmax <= 0:
            raise ValueError(f"{where}: fmax must be finite and positive")
        for name, value, low in (("max_steps", max_steps, 0), ("steps_per_launch", steps_per_launch, 1)):
            if isinstance(value, bool) or not isinstance(value, int) or value < low:
                raise ValueError(f"{where}: {name} must be an integer >= {low}")
        if cell_filter not in (None, "frechet"):
            raise ValueError(f"{where}: cell_filter must be None or 'frechet', got {cell_filter!r}")
        if fire is not None and not isinstance(fire, FIREParameters):
            raise ValueError(f"{where}: fire must be FIREParameters")
        if slots is not None and (isinstance(slots, bool) or not isinstance(slots, int) or slots < 1):
            raise ValueError(f"{where}: slots must be a positive integer")
        if trajectory_interval is not None and (isinstance(trajectory_interval, bool)
                                                or not isinstance(trajectory_interval, int)):
            raise ValueError(f"{where}: trajectory_interval must be None or an integer")
        if not isinstance(enable_compile, bool):
            raise ValueError(f"{where}: enable_compile must be a bool")
        if not isinstance(measure_memory, bool):
            raise ValueError(f"{where}: measure_memory must be a bool")
        if not isinstance(validate_queued, bool):
            raise ValueError(f"{where}: validate_queued must be a bool")
        structures = list(structures)
        if not structures or not all(isinstance(atoms, Atoms) and len(atoms) > 0 for atoms in structures):
            raise ValueError(f"{where}: structures must be one or more ASE Atoms with atoms")
        for index, atoms in enumerate(structures):
            MultiSystemMolecularDynamics._check_system(atoms, f"{where}: structure {index}")
            if atoms.constraints:  # ASE 的优化器每一步都会应用约束；批量路径不会
                raise ValueError(f"{where}: structure {index} has constraints "
                                 f"({', '.join(type(c).__name__ for c in atoms.constraints)}), which it does not apply")
        self._structures = [atoms.copy() for atoms in structures]
        for atoms in self._structures:
            atoms.calc = None
        sizes = [len(atoms) for atoms in structures]
        self.lookup_recommendation = None
        if (getattr(config, 'linear_precision', None) == 'auto' and slots is None and union_rows is None
                and config.linear_precision_min_union_rows is None):
            from fastmd.accuracy.lookup_policy import Recommendation, recommend_config

            choice = Recommendation('off', None, 'fallback')
            if isinstance(model, str) and model.lower() == 'mace' and model_path and len(set(sizes)) == 1:
                choice = recommend_config(model_path, sizes[0], len(sizes),
                                          device='cuda' if device is None else device)
            self.lookup_recommendation = choice
            config = replace(config, linear_precision=choice.precision)
            slots = choice.slots
        planner = None
        if slots is None and union_rows is None:  # 按吞吐决定：引擎先测量模型，再规划槽位
            planner = lambda rows, at_least: plan_slots(sizes, max(self._fitting_slots(sizes, rows), min(
                THROUGHPUT_MIN_SLOTS if at_least else 1, len(sizes))))
        if slots is None:  # 先按"每个结构一个槽位"，否则取"规划的槽位上限能放进一个 union 行数里"的槽位数
            slots = self._fitting_slots(sizes, DEFAULT_UNION_ROWS if union_rows is None else int(union_rows))
        ceilings, first, queues = plan_slots(sizes, slots)
        self.cell_filter = cell_filter
        self.fmax, self.max_steps = float(fmax), int(max_steps)
        cells = np.stack([np.asarray(atoms.cell.array, dtype=np.float64) for atoms in structures])
        admit = cells * CELL_FILTER_COMPRESSION if cell_filter else cells
        self._engine = _SlotRelaxationEngine(
            model, [self._structures[index] for index in first], slot_atoms=ceilings, union_rows=union_rows,
            steps_per_launch=steps_per_launch, capacity_headroom=capacity_headroom, config=config,
            model_path=model_path, model_dtype=model_dtype, device=device, self_check=self_check,
            measure_memory=measure_memory,
            relaxation=dict(fmax=float(fmax), max_steps=int(max_steps), parameters=fire,
                            cell_filter=cell_filter is not None, record_interval=trajectory_interval,
                            record_stress=bool(trajectory_stress), enable_compile=bool(enable_compile)),
            admit_cells=torch.as_tensor(admit),
            structures=self._structures if planner is not None else None, planner=planner, first=list(first),
            drain=bool(drain), in_flight=bool(queues))
        if self._engine.slot_plan is not None:
            ceilings, first, queues = self._engine.slot_plan
        try:
            self._occupant = {}  # (union, 槽位) -> 结构索引
            for system, index in enumerate(first):
                union = next(union for union in self._engine._unions if union.start <= system < union.stop)
                self._occupant[(union, system - union.start)] = index
            self._engine.moved = self._moved
            # 各队列与尺寸档一一对应，最小的档在前；一档的上限（该档中最大的结构）就是它那些槽位的上限。
            self._queues = [deque(queue) for queue in queues]
            self._class_ceilings = sorted(set(ceilings)) if queues else []
            if validate_queued:
                self._check_elements(set(range(len(structures))) - set(first))
                self._check_neighbours(set(range(len(structures))) - set(first))
        except BaseException:
            self.close()
            raise
        self.results: list[RelaxationResult | None] = [None] * len(structures)
        self.windows = 0
        self.writes = 0
        self.compactions = 0
        self.row_steps = 0  # 各窗口求值的行数乘以它们的步数
        self.drain = bool(drain)
        self.drain_failures: list[str] = []  # 失败的重新捕获（union 照原样继续跑）
        self.drains: list[dict] = []  # 每一次"行数更少的重新捕获"及其各项数字
        self._kept: set = set()  # 重新捕获失败过的 union：不再尝试
        self._window_seconds: dict = {}  # union -> 它最后几个窗口的墙上时间
        self._waste: dict = {}  # union -> 自它接收这些体系以来，已完成体系的行所花掉的秒数
        self.turnover_seconds = 0.0

    @staticmethod
    def _fitting_slots(sizes: list[int], rows: int) -> int:
        """若所有结构都能放下就返回结构数，否则返回"规划的槽位上限（``plan_slots``）能放进 ``rows`` 行"的最大槽位数。"""
        slots = len(sizes)
        while slots > 1 and sum(plan_slots(sizes, slots)[0]) > rows:
            slots = max(1, min(slots - 1, int(slots * rows / sum(plan_slots(sizes, slots)[0]))))
        return slots

    def _check_elements(self, queued: set[int]) -> None:
        """对模型自身做输入校验（即它的 ``prepare``）：把"排队结构里有、而任何槽位中的结构都没有的"那些元素集中到
        一个结构上测一次；若模型拒绝，则抛出 ValueError 并点名含有被拒元素的结构。"""
        engine = self._engine
        known = set(int(z) for numbers in engine._numbers for z in numbers)
        missing = sorted({int(z) for index in queued for z in self._structures[index].get_atomic_numbers()} - known)
        if not missing:
            return
        side = math.ceil(len(missing) ** (1.0 / 3.0))
        spacing = 2.5
        grid = np.array([(i, j, k) for i in range(side) for j in range(side) for k in range(side)][:len(missing)])
        cell = np.eye(3) * spacing * side
        try:
            with engine._config.scope():
                engine._evaluate_alone(np.asarray(missing, dtype=np.int32), grid * spacing, cell, False,
                                       "MultiSystemRelaxation")
        except ValueError as error:
            rejected = set()
            for z in missing:  # which elements: each alone, two atoms 2.5 A apart
                try:
                    with engine._config.scope():
                        engine._evaluate_alone(np.asarray([z, z], dtype=np.int32), np.array([[0.0] * 3, [2.5, 0, 0]]),
                                               np.eye(3) * 5.0, False, "MultiSystemRelaxation")
                except ValueError:
                    rejected.add(z)
            bad = sorted(index for index in queued
                         if set(map(int, self._structures[index].get_atomic_numbers())) & (rejected or set(missing)))
            raise ValueError(f"MultiSystemRelaxation: the model rejects elements {sorted(rejected) or missing} of "
                             f"structures {bad[:16]}{' ...' if len(bad) > 16 else ''}: {error}") from error

    def _check_neighbours(self, queued: set[int]) -> None:
        """对"未一开始进入槽位"的结构（稍后才会被写进已捕获的 union）在主机上做与槽位构建相同的检查：每个原子在
        candidate cutoff 内的邻居数要装得下 union 的候选缓冲区；若该 union 拒绝孤立原子，则每个原子在 cutoff 内
        必须至少有一个邻居（用 ASE 的邻居列表）。不通过则抛出 ValueError 并点名这些结构。"""
        if not queued:
            return
        from ase.neighborlist import neighbor_list

        runner = self._engine._unions[0].runner
        builder = runner.builder
        dense, lone = [], []
        for index in sorted(queued):
            atoms = self._structures[index]
            if np.bincount(neighbor_list("i", atoms, builder.candidate_cutoff), minlength=len(atoms)).max() > \
                    builder.buffer_max:
                dense.append(index)
            if runner.validate_isolated_atoms and not np.bincount(
                    neighbor_list("i", atoms, builder.atom_graph_cutoff), minlength=len(atoms)).all():
                lone.append(index)
        for bad, why in ((dense, f"more than {builder.buffer_max} neighbours within {builder.candidate_cutoff} A "
                                 "(the candidate buffer)"),
                         (lone, f"an atom without a neighbour within {builder.atom_graph_cutoff} A")):
            if bad:
                raise ValueError(f"MultiSystemRelaxation: structures {bad[:16]}{' ...' if len(bad) > 16 else ''} have "
                                 f"{why}")

    # ------------------------------------------------------------------ the run
    def run(self) -> list[RelaxationResult]:
        """弛豫所有结构；按输入顺序返回它们的结果（同时也保存在 ``results`` 里）。"""
        engine = self._engine
        with engine._config.scope():
            while True:
                live = [union for union in engine._unions if self._live(union)]
                if not live:
                    break
                for union in live:  # 每个仍活跃的 union 跑一个窗口；若溢出增长，则它会重新捕获自己
                    started = time.perf_counter()
                    self.row_steps += union.layout.rows * engine.steps_per_launch
                    engine._window(union)
                    # 最近几个窗口的墙上时间（取最小值：增长过或刷新过的窗口开销更大）
                    self._window_seconds.setdefault(union, []).append(time.perf_counter() - started)
                    del self._window_seconds[union][:-4]
                self.windows += 1
                started = time.perf_counter()
                for union in list(engine._unions):  # 运行过的那些（若某 union 因增长而被拆分，则是它的各部分）
                    self._turnover(union)
                if self.drain:
                    for u in range(len(engine._unions)):
                        self._drain(u)
                self.turnover_seconds += time.perf_counter() - started
        missing = [index for index, result in enumerate(self.results) if result is None]
        if missing:
            raise RuntimeError(f"MultiSystemRelaxation: structures {missing[:16]} were never relaxed")
        return list(self.results)

    def _live(self, union) -> bool:
        phases = union.runner.phases or tuple(union.integrator.phase.tolist())
        return any(int(phase) not in FINISHED + (IDLE,) for phase in phases)

    def _next(self, ceiling: int) -> int | None:
        """为空出来的、上限为 ``ceiling`` 行的槽位挑选下一个排队结构：在"每个结构都放得下、且队列非空"的尺寸档中取
        最大的一档（本档优先）。"""
        for size, queue in zip(reversed(self._class_ceilings), reversed(self._queues)):
            if size <= ceiling and queue:
                return queue.popleft()
        return None

    def _turnover(self, union) -> None:
        """``union`` 中已完成的结构离开它们的槽位（取回它们的结果），接下来的结构补进来。"""
        finished = [slot for slot, phase in enumerate(union.runner.phases) if int(phase) in FINISHED]
        if not finished:
            return
        self._collect(union, finished)
        engine, wrote = self._engine, False
        for slot in finished:
            index = self._next(union.layout.ceilings[slot])
            if index is None:
                union.integrator.release(slot)
                continue
            engine.write_structure(union, slot, self._structures[index])
            self._occupant[(union, slot)] = index
            self.writes += 1
            wrote = True
        if wrote:
            engine.commit_writes(union)
        union.runner.phases = tuple(union.integrator.phase.tolist())  # 已写入和已释放的槽位的新相位

    def _drain(self, u: int) -> None:
        """在"能回本"时（见 ``DRAIN_PAYBACK`` 的注释；实现见 ``_SlotRelaxationEngine.compact``）把第 ``u`` 个 union
        重新捕获为只含其仍在弛豫的体系：若已没有结构可写入，则每个体系各占一个按其自身原子数分配的槽位；否则保留原槽位
        （它们会接收本档的下一个结构），只把"已没有任何排队结构放得下"的槽位剔除。"""
        union = self._engine._unions[u]
        live = [slot for slot, phase in enumerate(union.runner.phases) if int(phase) in (PENDING, ACTIVE)]
        queued = any(self._queues)
        rows = sum((union.layout.ceilings if queued else union.integrator.host_atoms)[slot] for slot in live)
        seconds = self._window_seconds.get(union)
        if not live or rows >= union.layout.rows or not seconds or not union.capture_seconds:
            return
        step = min(seconds) / self._engine.steps_per_launch
        saving = step - self._step_seconds(union, rows, step)
        # 自该 union 接收这些体系以来，已完成体系的行所花掉的时间
        self._waste[union] = waste = self._waste.get(union, 0.0) + saving * self._engine.steps_per_launch
        if rows > DRAIN_FRACTION * union.layout.rows or union in self._kept:
            return
        steps = float(np.median(union.integrator.state.steps[live].cpu().numpy()))
        cost = self._recapture_seconds(union, rows)
        expected = steps if len(live) >= DRAIN_MIN_SYSTEMS else 0.0
        if max(expected * saving, waste) < DRAIN_PAYBACK * cost:
            return
        failure = None
        try:
            self._engine.compact(u, live, own_size=not queued)
            self.drains.append({"rows": union.layout.rows, "kept": rows, "queued": queued, "steps": steps,
                                "saving_s": saving, "waste_s": waste, "estimated_s": cost,
                                "capture_s": self._engine._unions[u].capture_seconds[-1],
                                "demand_s": self._engine._unions[u].demand_seconds})
        except Exception as error:  # noqa: BLE001 - 这只是一项优化：union 照原样继续跑
            failure = f"{type(error).__name__}: {str(error).splitlines()[0][:200] if str(error) else ''}"
        if failure is not None:  # 在 except 块之外处理：否则异常的 traceback 会一直占住失败捕获的显存
            gc.collect()
            torch.cuda.empty_cache()
            self.drain_failures.append(failure)
            self._kept.add(union)
            return
        self._window_seconds.pop(union, None)
        self._waste.pop(union, None)
        union = self._engine._unions[u]
        union.runner.phases = tuple(union.integrator.phase.tolist())
        self.compactions += 1

    def _moved(self, old, parts) -> None:
        """把 ``old`` 各槽位中的结构登记到承接它们的新 union 上（``parts``：``(union, 它按自身槽位顺序承接的旧槽位)``）。"""
        for union, slots in parts:
            for slot, old_slot in enumerate(slots):
                self._occupant[(union, slot)] = self._occupant.pop((old, old_slot))

    def _step_seconds(self, union, rows: int, step: float) -> float:
        """``rows`` 行的 union 的步时，由 ``union`` 实测的 ``step`` 估算：按构建期探针（``step_seconds_at``）缩放；
        若没有探针数据（union 太小无法测量，或一次都没测到），就直接用 ``step``：这么小的 union 被视为"在等它的
        kernel 启动"，任何排空都不划算。"""
        points = self._engine._step_seconds
        if not points:
            return step
        return step * step_seconds_at(points, rows) / step_seconds_at(points, union.layout.rows)

    def _recapture_seconds(self, union, rows: int | None = None) -> float:
        """估算把 ``union`` 用只留 ``rows`` 行重新捕获一次所需的时间：它需要跑的部分（第一次求值和 warmup 窗口是
        eager 跑的，以及窗口的捕获——按探针在 ``rows`` 下的 eager 单步耗时与捕获耗时估算）、``union`` 上一次捕获的
        其余部分（builder、缓冲区、图的实例化：其实测耗时减去探针已跑掉的部分）以及之前的需求测量次数（其实测耗时）。
        若没有探针数据：用上次捕获的耗时，并从它那次捕获的 warmup 窗口数按比例缩放到重新捕获时的 warmup 窗口数。"""
        from ..engine.capacity_policy import CapturePolicy

        engine, warmups = self._engine, CapturePolicy.from_config().recapture_warmup
        points, steps = engine._step_seconds, engine.steps_per_launch
        # 上次捕获时的 warmup 窗口数（被承接过来的 union，其首次捕获本身就是一次重新捕获）
        last = warmups if union.recaptures or union.carried else engine._config.capacity.warmup
        if not points:
            return union.capture_seconds[-1] * (1.0 if union.recaptures else (warmups + 1) / (last + 1))
        ran = lambda size, windows: ((1 + windows * steps) * step_seconds_at(points, size, 2)
                                     + steps * step_seconds_at(points, size, 3))
        rest = max(union.capture_seconds[-1] - ran(union.layout.rows, last), 0.0)
        return union.demand_seconds + rest + ran(union.layout.rows if rows is None else rows, warmups)

    def _collect(self, union, slots: list[int]) -> None:
        from ase.calculators.singlepoint import SinglePointCalculator
        from ase.stress import full_3x3_to_voigt_6_stress

        integrator = union.integrator
        state = integrator.state
        positions = integrator.positions.cpu().numpy()
        forces = integrator.forces.cpu().numpy()
        energy, fmax, steps, phase = torch.stack((state.energy, state.fmax, state.steps, state.phase)).cpu().numpy()
        cells = integrator.cells.cpu().numpy() if integrator.cell_filter else None
        stress = state.stress.cpu().numpy() if integrator.cell_filter else None
        for slot in slots:
            index = self._occupant.pop((union, slot))
            start, n = union.layout.starts[slot], integrator.host_atoms[slot]
            atoms = self._structures[index].copy()
            if cells is not None:
                atoms.set_cell(cells[slot], scale_atoms=False)
            atoms.set_positions(positions[start:start + n])
            properties = dict(energy=float(energy[slot]), forces=forces[start:start + n].copy())
            if stress is not None:
                properties["stress"] = full_3x3_to_voigt_6_stress(stress[slot])
            atoms.calc = SinglePointCalculator(atoms, **properties)
            records = (None if integrator.records is None else
                       integrator.records.read(slot, start, n, int(steps[slot])))
            self.results[index] = RelaxationResult(
                index=index, atoms=atoms, energy=float(energy[slot]), forces=properties["forces"],
                stress=None if stress is None else stress[slot].copy(), fmax=float(fmax[slot]), steps=int(steps[slot]),
                status=PHASES[int(phase[slot])], trajectory=records)

    # ------------------------------------------------------------------ records
    def stats(self) -> dict:
        """各 union 的计数器（对应 ``MultiSystemMolecularDynamics.stats``：启动的窗口数、候选刷新次数、回退窗口数、
        重新捕获次数、容量及其填充率、捕获耗时），以及本次弛豫的窗口数、写入次数（把结构写进空出来的槽位）和窗口之间的
        主机耗时（秒），还有迄今为止按状态分类的结果统计。"""
        done = [result for result in self.results if result is not None]
        statuses = {name: sum(result.status == name for result in done) for name in ("converged", "max_steps",
                                                                                     "failed")}
        unions = {key: value for key, value in self._engine.stats().items() if key not in ("systems", "writes")}
        return {**unions, "relaxation_windows": self.windows, "structure_writes": self.writes,
                "compactions": self.compactions, "drain_failures": list(self.drain_failures),
                "evaluated_row_steps": self.row_steps, "drains": [dict(drain) for drain in self.drains],
                "turnover_seconds": self.turnover_seconds, "finished": statuses, "structures": len(self.results)}

    def plan_record(self):
        """The negotiated plan (:class:`~fastmd.adapters.negotiate.EnginePlanRecord`)."""
        return self._engine.plan_record()

    def linear_precision_summary(self) -> dict:
        """The reduced-linear plan the engine installed (``InferenceConfig.linear_precision``): requested
        and chosen precision, the group decision, the patched module paths and whether it is still installed.
        Default ``off`` reports ``active=False``."""
        return self._engine.linear_precision_summary()

    @property
    def adapter(self):
        return self._engine.adapter

    def close(self) -> None:
        """Release the model adapter and owner callbacks; context exit closes too.

        Keep results and statistics readable, but break the engine's references back to this driver so dropping
        it immediately releases its runners, CUDA graphs and trajectory buffers without waiting for cyclic GC.
        """
        try:
            self._engine.close()
        finally:
            self._engine.moved = None
            self._engine._planner = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
