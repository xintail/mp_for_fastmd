"""
对照组的 FastMD MACE → TorchSim ``ModelInterface``。

这份实现与早期实验脚本里的 ``StillMDModel`` 使用**同一套逻辑**：同一套
``SlotUnionGraphBuilder``、同样的 ``slot_union_demand`` 容量分配与溢出重试、同样的
``system_energy_derivative`` 求值、同样的 energy / forces / stress 输出。相对基准版只做了
**一处**改动：

    并集构造器按 ``atoms`` 布局缓存，每步只就地把晶胞写回去，不再重建。

为什么只改这一处：``ts.optimize`` 每步只调一次 ``model(state)``，而重建一个槽位并集要
分配约二十个定容张量、逐槽位写晶胞（每个槽一次 3x3 求逆 + 一次 far-self-loop 的 host
计算）—— 100 个体系就是每步上百次主机往返，恰好抵消并集相对"官方实现逐体系建邻居表"
（``torch_sim/models/mace.py`` 里那个 ``for b in range(n_systems)``）的全部好处。
缓存之后每步只剩：批量写晶胞（六个 ``copy_``，纯 GPU）+ 一次 ``build`` + 两次容量检查。

用法::

    from stillmd_torchsim import StillMDModel

    model = StillMDModel(model=adapter, device="cuda")   # adapter 来自 fastmd.adapters.load_adapter
    out = model(state)                                   # {"energy", "forces", "stress"}
"""
from __future__ import annotations

from typing import Any

import torch
from torch import Tensor
from torch_sim.models.interface import ModelInterface
from torch_sim.state import SimState

from fastmd.adapters import as_adapter, load_adapter
from fastmd.adapters.protocol import ModelAdapter
from fastmd.config import InferenceConfig
from fastmd.engine.energy_derivative import engine_derivative, geometry_dtype
from fastmd.execution.replica_batch import graph_builder_options, union_capacity, union_triplet_capacity
from fastmd.execution.system_batch import (
    SlotLayout,
    SlotUnionGraphBuilder,
    slot_union_demand,
    system_energy_derivative,
)
from fastmd.graph.fixed_capacity_builder import allocate_cell_list, estimate_batch_cell_list_sizes

# 溢出后重新分配容量时多留的比例：一次溢出要重测需求 + 重建构造器，比多留些填充边贵得多。
_HEADROOM = 0.0
# 缓存的并集构造器个数。torch_sim 的 ``next_batch`` 每 ``steps_between_swaps`` 步换一批体系，
# ``atoms`` 布局的元组种类数就是它的上界（这里只是留个上限，超出就丢最早的一项）。
_UNION_CACHE = 8


# ---------------------------------------------------------------- 快速 Frechet 导数
def _make_fast_expm_frechet(original: Any) -> Any:
    """把 ``expm_frechet`` 包成"每体系一次批量 6x6 矩阵指数"的等价实现。

    ``torch_sim.optimizers._ase_fire_step`` 的晶胞力是::

        for b_idx in range(n_systems):
            for direction in 9 个单位基:
                tsm.expm_frechet(logm_F_new[b_idx], direction, compute_expm=False)

    每个方向一次 Padé 级数、Python 逐个串行 —— 每步 ``9 * n_systems`` 次 kernel，
    100 个体系约 1 s/步，是 ``ts.optimize`` 端到端的大头。而 ``L(A, E)`` 正是
    ``[[A, E], [0, A]]`` 矩阵指数的右上块，于是 9 个方向可以堆成 ``[9, 6, 6]``
    一次算完（``E_k`` 就是 ``eye(9).reshape(9, 3, 3)``，与 ``_ase_fire_step`` 里
    ``for mu in range(3) for nu in range(3)`` 的顺序一致）。

    调用序列严格是"同一步的同一次 ``expm_frechet`` 循环里，被 ``n_systems`` 个体系
    各调用 9 次"，所以按 ``调用计数 % 9`` 分组：组内第一次把 9 个方向一起算好并缓存，
    其余 8 次直接取切片。``compute_expm=True`` 或形状/设备不符时回退原实现。

    数值与 ``torch_sim`` 的实现一致到 ~5e-7（float32 精度内），900 次调用快约 14 倍。
    """
    state: dict[str, Any] = {"n": 0, "cache": None}

    def expm_frechet(A: Tensor, E: Tensor, compute_expm: bool = False) -> Tensor:
        if compute_expm or A.shape != (3, 3) or E.shape != (3, 3):
            return original(A, E, compute_expm)          # 非常规调用：原路返回
        k = state["n"] % 9
        if k == 0:
            top = A.unsqueeze(0).expand(9, 3, 3)
            directions = torch.eye(9, device=A.device, dtype=A.dtype).reshape(9, 3, 3)
            zeros = torch.zeros_like(top)
            block = torch.cat((torch.cat((top, directions), -1),
                               torch.cat((zeros, top), -1)), -2)
            state["cache"] = torch.linalg.matrix_exp(block)[..., :3, 3:]
        else:
            cache = state["cache"]
            if cache is None or cache.device != A.device or cache.dtype != A.dtype:
                return original(A, E, compute_expm)      # 组内换了设备/精度：原路返回
        state["n"] += 1
        return state["cache"][k]

    expm_frechet._stillmd_fast = True                      # type: ignore[attr-defined]
    return expm_frechet


def install_fast_frechet() -> bool:
    """给 ``torch_sim.math.expm_frechet`` 装上上面的批量实现（幂等）。

    ``torch_sim.optimizers`` 是 ``import torch_sim.math as tsm``，所以替换模块上的这个
    纯函数属性即可让 ``_ase_fire_step`` 用上新实现，不需要改 torch_sim 的源码。
    返回是否由本次调用完成替换。
    """
    import torch_sim.math as tsm

    if getattr(tsm.expm_frechet, "_stillmd_fast", False):
        return False
    tsm.expm_frechet = _make_fast_expm_frechet(tsm.expm_frechet)  # type: ignore[assignment]
    return True


def _module_device(module: torch.nn.Module) -> torch.device:
    """模型参数所在设备（无参数时为 CPU）。"""
    parameter = next(iter(module.parameters()), None)
    return torch.device("cpu") if parameter is None else parameter.device


class StillMDModel(ModelInterface):
    """把 fastmd 的模型适配器接成 torch_sim 的 ``ModelInterface``（stillmd 侧）。

    与早期 ``StillMDModel`` 逻辑相同，唯一区别是并集构造器跨步复用（见模块 docstring）。
    ``forward`` 一次只做一次模型前向，torch_sim 的 FIRE 循环负责步进。
    """

    def __init__(
        self,
        model: torch.nn.Module | ModelAdapter | str,
        compute_stress: bool = True,
        compute_magmom: bool = False,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
        enable_compile: bool = True,
        config: InferenceConfig | None = None,
    ) -> None:
        super().__init__()
        # 只在本模型被实例化时装上批量 Frechet：case 3 用的是官方 MaceModel、不经过这里，
        # 因此它的 ``ts.optimize`` 仍走 torch_sim 原实现（同一进程里混跑也不会互相影响计时）。
        install_fast_frechet()
        if compute_magmom:
            raise NotImplementedError("StillMDModel: magnetic moments are not wired yet")
        settings = config if config is not None else InferenceConfig()
        if isinstance(model, str):
            self._adapter = load_adapter(
                model,
                device=None if device is None else str(device),
                enable_compile=enable_compile,
                enable_checkpoint=settings.checkpoint_enabled,
            )
        else:
            self._adapter = as_adapter(model)
            # 与 MLIPModel 同一约定：外部传入的实例在这里原地打开/关闭编译。
            self._adapter.module.enable_compile = enable_compile
            for block in getattr(self._adapter.module, "interaction_block", ()):
                block.enable_compile = enable_compile
        module = self._adapter.module
        self._device = torch.device(device) if device is not None else _module_device(module)
        self._dtype = dtype
        self._compute_stress = bool(compute_stress)
        self._compute_forces = True
        self.model = module.to(self._device)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

        # None：模型自求导（MatRIS，adapter.evaluate）；否则引擎对模型的能量抽头求导（MACE/CHGNet/…）。
        self._derivative = engine_derivative(self._adapter)
        spec = self._adapter.topology_spec()
        self._line_graph = spec.triplet_cutoff is not None
        self._cutoff = float(spec.cutoff)
        # 引擎求导且几何为 float64 的模型（如 NequIP）读 float64 位置，与 MLIPCalculator 的判定同一口径。
        self._positions_dtype = (geometry_dtype(self._adapter)
                                 if self._derivative is not None else torch.float32)
        self._candidate_skin = 0.0
        # atoms 布局 → 已构造好的并集（见模块 docstring）。
        self._unions: dict[tuple[tuple[int, ...], bytes], SlotUnionGraphBuilder] = {}
        self._pbc_checked = False  # 并集要求全方向周期；只在第一次 forward 查一次（避免每步同步）

    @property
    def memory_scales_with(self) -> str:
        return "n_atoms_x_density"

    # ------------------------------------------------------------------ 缓存的并集
    def _make_builder(self, layout: SlotLayout, cells: Tensor, numbers: Tensor, atoms: list[int],
                      u_capacity: int, t_capacity: int) -> SlotUnionGraphBuilder:
        """按给定容量造一个槽位并集（与 ``slot_union_builder`` 相同，只是这里要自己传参）。"""
        return SlotUnionGraphBuilder(
            layout=layout, cells=cells, atomic_numbers=numbers, atoms=atoms,
            u_capacity=u_capacity, atom_graph_cutoff=self._cutoff,
            candidate_cutoff=self._cutoff + self._candidate_skin,
            device=self._device, padding=self._adapter.padding_rule(),
            prepare=self._adapter.prepare, **graph_builder_options(self._adapter, t_capacity))

    def _open(self, key: tuple[tuple[int, ...], bytes], layout: SlotLayout, positions: Tensor, numbers: Tensor,
              cells: Tensor, atoms: list[int]) -> tuple[SlotUnionGraphBuilder, Any]:
        """首次见到这个布局、或旧构造器溢出/装不下时：按实测需求分配容量、构造、build、缓存。"""
        for _ in range(4):
            pairs, triplets = slot_union_demand(
                self._adapter, positions, layout=layout, cells=cells, atomic_numbers=numbers,
                atoms=atoms, candidate_skin=self._candidate_skin, device=self._device)
            u_capacity = union_capacity(pairs, line_graph=self._line_graph, headroom=_HEADROOM)
            t_capacity = (union_triplet_capacity(triplets, headroom=_HEADROOM)
                          if self._line_graph else 0)
            builder = self._make_builder(layout, cells, numbers, atoms, u_capacity, t_capacity)
            graph, status = builder.build(positions)
            if not bool(status.overflow.item()):
                break
            # FIRE 的步把几何带出了容量：按这次实测重新分配，headroom 留给后续涨落。
        else:
            raise RuntimeError("StillMDModel: the slot union kept overflowing its capacity")
        self._unions.pop(key, None)
        self._unions[key] = builder
        while len(self._unions) > _UNION_CACHE:
            self._unions.pop(next(iter(self._unions)))
        return builder, graph

    def _write_cells(self, builder: SlotUnionGraphBuilder, cells: Tensor) -> None:
        """把 ``(S, 3, 3)`` float64 晶胞批量写进缓存的并集，并刷新 cell list 的搜索半径。

        这几个 ``copy_`` 对应 ``SlotUnionGraphBuilder._set_cell`` 的整张表：float32 搜索晶胞
        与其逆、模型的晶胞、逐行的副本，以及 ``batch.cell``。批量写比逐槽位 ``_set_cell``
        少掉每槽一次的 far-self-loop 主机计算。
        """
        cells32 = cells.to(torch.float32)
        inverse = torch.linalg.inv(cells32)
        ceilings = torch.as_tensor(builder.layout.ceilings, device=cells32.device)
        builder.cell.copy_(cells32)
        builder.inv_cells.copy_(inverse)
        builder.systems.cells.copy_(cells32)
        builder.batch.cell.copy_(cells32[0])
        builder.row_cells.copy_(cells32.repeat_interleave(ceilings, 0))
        builder.row_inv_cells.copy_(inverse.repeat_interleave(ceilings, 0))
        if builder.row_model_cells is not None:
            builder.row_model_cells.copy_(cells.repeat_interleave(ceilings, 0))
        # 晶胞收缩 → 每个体系的搜索半径变大；bins 不够时重分配（即 ``_set_occupancy`` 的那两行）。
        needed, radius = estimate_batch_cell_list_sizes(
            builder.cells, builder.pbc, builder.candidate_cutoff)
        if int(needed) > builder._cell_list_cells:
            builder._cell_list_cells = int(needed)
            builder.cell_list_cache = allocate_cell_list(
                builder.n_real, int(needed), radius, cells32.device)
        else:
            builder.cell_list_cache[1].copy_(radius)

    # ------------------------------------------------------------------ forward
    def forward(self, state: SimState | dict, **kwargs) -> dict[str, torch.Tensor]:
        if not isinstance(state, SimState):
            state = SimState(**state)
        if not self._pbc_checked:
            if state.pbc is not None and not bool(torch.as_tensor(state.pbc).all()):
                raise ValueError(
                    "StillMDModel: the slot union needs every system periodic in all three "
                    "directions (a molecular, non-periodic system has no image set)")
            self._pbc_checked = True
        device = self._device
        # 并集要求同一体系的原子连续排列：稳定排序一次（无 host 同步），之后把力映回原顺序。
        order = torch.argsort(state.system_idx, stable=True)
        positions = state.positions.detach().index_select(0, order).to(
            dtype=self._positions_dtype, device=device).contiguous()
        numbers = state.atomic_numbers.detach().index_select(0, order).to(
            torch.int32).to(device).contiguous()
        # torch_sim 的 cell 是 ASE/MatRIS 行向量约定下的**转置**（见 torch_sim/io.py 的 "Transpose cell
        # from ASE convention to torchsim convention"），交给 fastmd 的图构造器前必须转回来。
        cells = state.cell.detach().transpose(-1, -2).to(torch.float64).to(device).contiguous()
        atoms = [int(count) for count in torch.bincount(
            state.system_idx.to(torch.int64), minlength=state.n_systems).tolist()]
        layout = SlotLayout(tuple(atoms))  # 不留填充行：每个 slot 恰好等于该体系的原子数

        key = (tuple(atoms), numbers.cpu().numpy().tobytes())
        builder = self._unions.get(key)
        graph = None
        if builder is not None:
            self._write_cells(builder, cells)   # 变胞弛豫：晶胞每步都变
            # 晶胞缩到排序键的界之外时只能重建（排序键在构造期就定死了）。
            if builder._image_bound(cells.to(torch.float32)) > builder.sort_key_max_image:
                builder = None
            else:
                graph, status = builder.build(positions)   # 每步重建候选：与基准版同一正确性
                if bool(status.overflow.item()):
                    builder = None                        # 溢出：重测容量并重建（容量只涨不缩）
        if builder is None:
            builder, graph = self._open(key, layout, positions, numbers, cells, atoms)

        if self._compute_stress:
            energies, forces, stresses = system_energy_derivative(
                self._adapter, builder.batch, graph, stress=True)
        else:
            energies, forces = system_energy_derivative(self._adapter, builder.batch, graph)

        rows = state.positions.shape[0]
        forces = forces[:rows].to(state.positions.dtype)
        output = {
            "energy": energies.reshape(-1).to(state.positions.dtype),
            "forces": torch.zeros_like(state.positions).index_copy(0, order, forces),
        }
        if self._compute_stress:
            output["stress"] = stresses.reshape(-1, 3, 3).to(state.positions.dtype)
        return output


class tsMaceMLIPModel(StillMDModel):
    """MACE 的 stillmd torch_sim 接口：实现即 ``StillMDModel``（fastmd 适配器 + slot union 求值）。"""


