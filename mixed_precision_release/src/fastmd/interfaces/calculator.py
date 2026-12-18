from __future__ import annotations
import pickle
from contextlib import nullcontext
from copy import deepcopy

from dataclasses import replace
import warnings

from ase import Atoms, units
from ase.calculators.calculator import Calculator, PropertyNotImplementedError, all_changes, all_properties
import numpy as np
import torch

from fastmd.adapters import ModelAdapter, load_adapter
from fastmd.adapters.negotiate import can_capture, negotiated
from fastmd.config import ConfigurationWarning, InferenceConfig
from fastmd.engine.entry_config import (apply_checkpoint, configure_entrypoint, config_summary, current_adapter,
                                   release_adapter, scoped_call, use_adapter)
from fastmd.engine.energy_derivative import engine_derivative
from fastmd.engine import saved_recompute

from pymatgen.io.ase import AseAtomsAdaptor
from fastmd.graph import RadiusGraph
from fastmd.graph.fixed_capacity_builder import line_graph_batch

from ase.optimize import (
    BFGS, BFGSLineSearch, 
    FIRE, LBFGS, 
    LBFGSLineSearch, MDMin
)

names = [
    "BFGS", "BFGSLineSearch", 
    "FIRE", "LBFGS", 
    "LBFGSLineSearch", "MDMin"
]

OPTIMIZERS = {name: globals()[name] for name in names}


def require_finite_geometry(positions, cell, where: str) -> None:
    """在构建图之前拒绝非有限的主机坐标。

    因为 NaN 距离会导致所有的截断测试失败，所以带有 NaN 的原子会被静默地当作孤立原子处理：
    在 isolated_atoms='reference' 设置下，模型会返回有限的参考能量和零受力。
    在主机侧，每 1 万个原子大约耗时 10 微秒。
    """
    finite = np.isfinite(positions)
    if not finite.all():
        bad = np.flatnonzero(~finite.all(axis=1))
        raise ValueError(
            f"{where}: {bad.size} of {len(finite)} atoms have non-finite positions "
            f"(first index {bad[0]})"
        )
    if not np.isfinite(cell).all():
        raise ValueError(f"{where}: the cell is not finite: {np.asarray(cell).tolist()}")


class MLIPCalculator(Calculator):
    """用于 ASE 应用程序的 MatRIS 计算器。"""
    
    implemented_properties = ("energy", "forces", "stress", "magmoms")  # type: ignore
    
    @configure_entrypoint("calculator")
    def __init__(
        self,
        model_path: str = None,
        model: torch.nn.Module | ModelAdapter | str = "matris_10m_oam",
        task: str = "efs",
        device: str = "cpu",
        enable_compile: bool = False,
        config: InferenceConfig | None = None,
        auto_policy: str = "throughput",
        **kwargs,
    ) -> None:
        """
        参数：
            model (MatRIS)：MatRIS 模型的实例。如果设置为 None，则加载默认的 MatRIS。
                如果提供的是模型适配器（`fastmd.adapters`），则按原样使用；如果其模型仅读取边（不读取三元组），
                则在 CPU 上使用 ASE 邻居列表，在 CUDA 上使用 GPU 图构建器（这要求晶胞在所有三个方向上都是周期性的）。
            task (str)：预测任务。可以是 'e'、'em'、'ef'、'efs'、'efsm'。
            device (str)：用于预测的设备。
            enable_compile (bool)：是否编译交互块。
            auto_policy：`"throughput"`（默认）允许进行在线内存校准以实现自动图执行。`"latency"` 适用于短时 ASE 任务：
                当有可用的兼容测量边界时它会复用，否则保持即时执行（eager），而不进行多点 CUDA 内存探测。
                MatRIS 现有的校准准入机制保持可用。显式的 `config.execution="eager"` 或 `"model_graph"` 保持不变。
                选入的 `"latency_trial"` 也会跳过未校准的探测，但在进行保守的当前内存检查后，可能会尝试一次正常的桶捕获。
                每个新桶都会被检查和测量；捕获失败的会回退到即时执行。此策略保持自动拓扑复用关闭。
            config：统一的执行、优化、检查点、孤立原子和容量设置。默认为即时执行、参考孤立原子处理以及关闭检查点。
                当传递已经构建好的 MatRIS 模型时，这些设置同样适用。加载或提供的模型会被置于评估（eval）模式，其参数被冻结；
                提供的实例会被原地修改，如同 GPUResidentMolecularDynamics 和分布式评估器所做的那样。
            stress_unit (float)：将 GPa（MatRIS 默认）转换为 eV/A^3 的转换因子。
            **kwargs：传递给 Calculator 父类。
        """
        if auto_policy not in ("throughput", "latency", "latency_trial"):
            raise ValueError("auto_policy must be 'throughput', 'latency' or 'latency_trial'")
        self.auto_policy = auto_policy
        from fastmd.execution._capture_trial import new_trial_stats
        self._capture_trial_stats = new_trial_stats()
        self._trial_capture_enabled = False
        self._memory_probe_stats = {"cache_hits": 0, "measurements": 0, "skipped": 0,
                                    "last": "not_requested"}
        super().__init__(**kwargs)
        self.task=task
        self.device = device
        self.handle_isolated_atoms = self._inference_config.handle_isolated_atoms
        enable_checkpoint = self._inference_config.checkpoint_enabled
        self._adapter = load_adapter(
            model,
            model_path=model_path,
            device=self.device,
            enable_compile=enable_compile,
            enable_checkpoint=enable_checkpoint,
            optimization_profile=self._inference_config.optimization_profile,
        )
        use_adapter(self, model)  # 通过名称加载的适配器会在其最后一个用户关闭时被关闭（在下面的失败情况中也是如此）
        # 模型声明的容量步长，在此配置中保持默认值。
        from fastmd.engine.capacity_policy import declared_capacity
        self._inference_config = declared_capacity(self._adapter, self._inference_config)
        self.model = self._adapter.module
        if self.model is model or self._adapter is model:  # 外部提供，而非加载
            if model_path is not None:
                raise ValueError("Pass either model=MatRIS(...) or model_path, not both")
            self.model = self.model.to(self.device)
            apply_checkpoint(self.model, enable_checkpoint)
        # 对于已编译/已检查点的模型，会在此处报错，而不是在第一次调用时。
        saved_recompute.check_model(
            self.model, saved_recompute.explicit_mode(self._inference_config.saved_tensor_recompute))
        saved_recompute.note_entry_point(self.model)
        # 推理：评估模式（Dropout 是恒等映射，BatchNorm 使用其运行时的统计量，就像其他所有入口点一样）
        # 并且参数被冻结：力/应力是对坐标/应变求导的 autograd，绝不是对参数。
        # 冻结参数避免在反向传播中计算未使用的参数梯度（减少了反向传播工作量，并启用了融合 LN+act 的仅 dx 快速路径）。
        self.model.eval()
        for _p in self.model.parameters():
            _p.requires_grad_(False)
        # Opt-in reduced precision of the frozen interaction linears (InferenceConfig.linear_precision):
        # installed here, after eval/freeze and before any compile or CUDA graph capture, and restored by
        # close() once the runners that reference it are destroyed. Default: "off" (no plan, no change).
        self._linear_precision_guard = None
        from fastmd.accuracy.mixed_precision import install_for_entry
        install_for_entry(self, self.model)
        # 没有三元组的模型直接读取由 ASE 原子构建的仅边图批次，而不是 MatRIS 转换器的图。
        self._edges_only = self.adapter.topology_spec().triplet_cutoff is None
        # None：模型自我求导（adapter.evaluate）；否则由引擎拥有导数（应力以 eV/A^3 为单位；float64 模型读取 float64 图批次）。
        self._derivative = engine_derivative(self._adapter)
        from fastmd.engine.energy_derivative import geometry_dtype
        self._float64 = self._derivative is not None and geometry_dtype(self.adapter) == torch.float64
        # 具有引擎求导的线图模型读取 GPU 图构建器的图，作为带有位置的图批次（line_graph_batch），而不是 MatRIS 转换器的。
        self._line_graph_batches = self._derivative is not None and not self._edges_only
        self._cpu_graph = self._edges_only and torch.device(self.device).type == "cpu"
        if self._cpu_graph:
            self._gpu_graph = False
        elif self._edges_only or self._line_graph_batches:
            from fastmd.graph.gpu_graph_builder import op_available
            if not (op_available and torch.cuda.is_available() and torch.device(self.device).type == "cuda"):
                from fastmd.graph.neighbor_list_backend import UNAVAILABLE_REASON
                kind = "reads edges only" if self._edges_only else "has a line graph the engine differentiates"
                raise ValueError(
                    f"MLIPCalculator: a model that {kind} needs a CUDA device and the GPU "
                    f"graph builder (nvalchemiops); got device {self.device!r}"
                    + ("" if op_available else f" ({UNAVAILABLE_REASON})")
                )
            self._gpu_graph = True
        else:
            # GPU 图在设备上保留孤立节点并屏蔽它们的学习读取，避免了传统的每步 pymatgen 邻居列表扫描。
            self._gpu_graph = (
                getattr(self.model.graph_converter, "algorithm", "legacy") == "gpu"
                and torch.cuda.is_available()
            )
        if self._edges_only and self.adapter.topology_spec().max_neighbors is not None:
            # 两个不规则（ragged）构建器都会报告每个邻居；在 CPU 上也要保留上限警告。
            self._neighbor_count_max = torch.zeros(1, dtype=torch.int64, device=self.device)

        # execution="auto"（默认）：在适用重放的地方使用 model_graph
        # （GPU 图转换器，未编译；CUDA 且无检查点的情况已由 configure_entrypoint 检查过）。
        # 系统的首次调用（按原子数）以即时执行运行并测量它；重复调用会切换到 model_graph（如果设备能容纳）（_auto_decide），
        # 因此对多个结构进行单点循环永远不会触发捕获。
        self._auto = None
        # 为什么 execution auto 会保持每次调用都是即时执行（None：它按系统决定，或者没有 auto）。
        self._auto_static = "CPU or checkpoint (no CUDA graph)" if self._execution_auto else None
        if self._execution_auto and self._inference_config.execution == "model_graph":
            # （其他模型的编译模块会计入，除非其契约声明它们是捕获安全的。）
            compiled = enable_compile or (self.adapter.compiled and not (
                negotiated(self.adapter) and can_capture(self.adapter)))
            if self._gpu_graph and not compiled and self._inference_config.capacity.warmup >= 1:
                from collections import deque
                self._auto = {"n": None, "rows": None, "eager_peak": None, "mode": "eager", "reason": None,
                              "decisions": deque(maxlen=64), "decision_count": 0}
            self._auto_static = (None if self._auto is not None else "no GPU graph converter" if not self._gpu_graph
                                 else "compiled model" if compiled else "capacity.warmup=0 (a capture needs a warmup)")
            self._inference_config = replace(self._inference_config, execution="eager")
        self._engine_plan = None  # 另一个模型的协商计划：(adapter, EnginePlanRecord)
        self._initial_plan = None  # 构建时的该计划（新系统的第一次调用）
        if negotiated(self.adapter):
            # 另一个模型：其协商计划决定了模型允许的显式执行
            # （自动：在系统的首次重复调用时，_auto_decide）以及前向传播的精度。
            self._negotiate_plan()

        # 可选的（无同步的）前向+反向的桶状 CUDA 图重放。
        self._graph_runner = None
        if (
            self._inference_config.execution == "model_graph"
            and self._gpu_graph
            and torch.cuda.is_available()
        ):
            from fastmd.execution.cuda_graph import BucketedGraphRunner
            capacity = self._inference_config.capacity
            self._graph_runner = BucketedGraphRunner(
                self.adapter, task=self.task,
                u_step=capacity.u_step, t_step=capacity.t_step,
                n_dummy=capacity.n_dummy, min_pad_u=capacity.min_pad_u,
                warmup=capacity.warmup,
                enable_model_fusions=self._inference_config.optimization_profile != "generic",
                config=self._inference_config,
            )

        # 步骤 C7：皮肤-纪元拓扑复用（InferenceConfig.topology_reuse）。
        # 当前系统的运行器在其首次符合条件的调用时创建；
        # ``_skin_off_reason`` 记录了为什么某次调用使用了每次调用重建的方式（如果没有发生，则为 None）。
        self._skin = None
        self._skin_cell = None      # 最后一次周期性调用的晶胞
        self._skin_n = None         # 其原子数
        self._skin_hold = 0         # 晶胞改变后剩余的重新构建调用次数
        self._skin_episodes = 0     # 到目前为止的晶胞改变事件次数
        self._skin_unavailable = None  # （原子数，晶胞）皮肤路径无法评估的对象
        self._skin_static = self._skin_static_reason(enable_compile)
        self._skin_off_reason = self._skin_static
        self._skin_last = "off"
        self._skin_fallbacks = 0

        from fastmd.engine.energy_derivative import stress_unit_scale

        self.stress_unit = stress_unit_scale(self.adapter)
        key = ["atoms_per_graph", "ref_energy"]
        for t in task:
            key.append(t)
        self.key = set(key)

    adapter = property(current_adapter)
    _closed = False
    # 具有邻居上限（TopologySpec.max_neighbors）的模型：构建中每个原子的最大边数，一个
    # [1] int64 设备最大值（无上限时为 None），以及是否对其超出发出了警告。
    _neighbor_count_max = None
    _neighbor_cap_warned = False
    _checked_numbers = None  # 模型输入检查最后一次通过的原子序数（_check_new_numbers）

    def close(self) -> None:
        """释放此计算器捕获的图及其模型适配器：按名称加载的（在此处或由另一个入口点加载）
        会在其最后一个用户关闭时关闭（其上游补丁被还原）；调用者传入的适配器或模型保持打开。
        幂等；后续计算会报错。上下文退出也会关闭，被丢弃的计算器在最终确定时会释放其适配器。"""
        self._closed = True
        try:
            self._drop_skin()
            runner, self._graph_runner = self._graph_runner, None
            if runner is not None and runner.cache:
                runner._release_pool()
        finally:
            # Only after the runners (and their captured graphs) are gone: the plan's forwards are
            # what those graphs replay, and an old graph cannot be invalidated here.
            from fastmd.accuracy.mixed_precision import release_for_entry
            release_for_entry(self)
            release_adapter(self)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def config_summary(self) -> dict:
        """请求的/解析的配置以及观察到的执行状态。"""
        summary = config_summary(self)
        summary["effective"]["auto_policy"] = self.auto_policy
        summary["effective"]["memory_probes"] = dict(self._memory_probe_stats)
        summary["effective"]["capture_trials"] = self.capture_trial_summary()
        return summary

    def capture_trial_summary(self) -> dict:
        """实际的桶捕获试验，与拟合内存探测分开。"""
        return {"auto_policy": self.auto_policy, **deepcopy(self._capture_trial_stats)}

    def memory_probe_summary(self) -> dict:
        """观察到的内存校准/缓存使用情况（无性能分析或设备读取）。"""
        return {"auto_policy": self.auto_policy, **self._memory_probe_stats}

    def plan_record(self, op_plan=None):
        """引擎计划记录（``fastmd.adapters.EnginePlanRecord``；``as_dict()``/``to_json()``）：
        每个运行时决策（邻居列表、拓扑复用、填充、内核、执行、精度、重计算、多 GPU）
        及其原因和证据，模型的指纹和准确度类别。对于 MatRIS，它记录在此处做出的决策；它不改变任何东西。
        ``op_plan``：一个 ``OpPlanRecorder``（或其快照）用于链接运行。"""
        from fastmd.adapters import entry_plan_record
        record = entry_plan_record(self, op_plan=op_plan)
        if self._cpu_graph:
            pbc = [bool(axis) for axis in self.atoms.pbc] if self.atoms is not None else None
            record = replace(record, decisions=[
                replace(decision, reason="ASE CPU radius graph, rebuilt every evaluation",
                        evidence={**decision.evidence, "builder": "ase.neighbor_list", "pbc": pbc,
                                  "geometry_dtype": str(self._cpu_geometry_dtype())})
                if decision.id == "neighbor_list" else decision for decision in record.decisions])
        return record

    def _cpu_geometry_dtype(self):
        """几何精度可能超过神经网络权重的精度（例如 NequIP）。"""
        from fastmd.engine.energy_derivative import geometry_dtype
        return geometry_dtype(self.adapter)

    def _skin_static_reason(self, enable_compile) -> str | None:
        """为什么拓扑复用从未应用于此计算器（None：它可能适用）。"""
        mode = self._inference_config.topology_reuse
        if mode == "off":
            return "topology_reuse='off'"
        if self.adapter.name in {"orb_v3", "orb_graph"}:
            return "ORB requires upstream capped KNN and minimal-supercell selection on every geometry; model_graph remains available"
        if self._execution_auto and self.auto_policy == "latency_trial" and negotiated(self.adapter):
            return "latency_trial guards bucket captures only; topology reuse disabled"
        if self._cpu_graph:
            return "CPU ASE neighbor lists rebuild every call"
        contract = self._engine_plan[1].contract if self._engine_plan is not None else None
        if contract is not None and not (contract.exact_cutoff or contract.exact_at_cutoff):
            return "no exact cutoff declared (a stale or kNN list is never reused)"
        if not self._gpu_graph:
            return "no GPU graph converter"
        if self._float64:
            return "a float64 model (the skin runner reads float32 coordinates)"
        parameter = next(iter(self.model.parameters()), None)
        if not isinstance(parameter, torch.Tensor) or parameter.device.type != "cuda":
            return "the model is not on a CUDA device"
        from fastmd.graph.fixed_capacity_builder import _fixed_builder_available
        from fastmd.graph.fixed_capacity_builder import _fixed_builder_unavailable
        if not _fixed_builder_available:
            return f"fixed-capacity builder unavailable: {_fixed_builder_unavailable}"
        if mode == "auto" and enable_compile:
            return "auto: enable_compile"
        if self._inference_config.capacity.candidate_skin <= 0:
            return "capacity.candidate_skin is 0"
        return None

    def neighbor_cap_summary(self) -> dict | None:
        """对于每个原子最多保留 ``max_neighbors`` 个邻居的模型（其自身的图会丢弃
        最远的那些）：上限，到目前为止某次调用中一个原子在截断范围内拥有的最大邻居数（从设备读取），
        以及它是否超过了上限，如果超过，计算器会评估每一对（模型的意图，而不是其截断的图），
        并且这会发出一次警告（每次调用都会检查）。无上限时为 None。"""
        if self._neighbor_count_max is None:
            return None
        topology = self.adapter.topology_spec()
        cap, largest = topology.max_neighbors, int(self._neighbor_count_max.item())
        if largest > cap and not self._neighbor_cap_warned:
            self._neighbor_cap_warned = True
            warnings.warn(f"model {self.adapter.name!r} keeps at most {cap} neighbours per atom in its own graph; "
                          f"an atom had {largest} within the {topology.cutoff:g} A cutoff, and the calculator "
                          "evaluated every pair", RuntimeWarning, stacklevel=2)
        return {"max_neighbors": cap, "largest": largest, "exceeded": largest > cap}

    def topology_reuse_summary(self) -> dict:
        """拓扑复用：请求的模式、最后一次调用使用的内容和原因、运行器计数器。"""
        return {
            "requested": self._inference_config.topology_reuse,
            "last_call": self._skin_last,
            "reason": self._skin_off_reason,
            "fallbacks": self._skin_fallbacks,
            "runner": None if self._skin is None else self._skin.stats(),
        }

    def _drop_skin(self) -> None:
        if self._skin is not None:
            self._skin.close()
            self._skin = None

    def _skin_runner(self, atoms):
        """本次调用系统的皮肤运行器，或 None（每次调用重建）。

        运行器按（原子数，晶胞）保存；相同原子的新原子序数会被原地设置。
        相同原子数但晶胞改变（晶胞弛豫、应变扫描）会丢弃运行器并在每次调用时重建，
        直到晶胞在 STABLE_CELL_CALLS 次调用中保持不变（model_graph：每次晶胞改变事件 4 次，
        最高到 STABLE_CELL_CALLS_MAX，因此晶胞弛豫或对一个原子数不同晶胞的循环保持在重建路径上，
        而不是每隔几次调用就重新捕获）。
        """
        if self._skin_static is not None:
            self._skin_off_reason = self._skin_static
            return None
        from fastmd.execution.skin_topology import (SkinTopologyRunner, STABLE_CELL_CALLS, STABLE_CELL_CALLS_EAGER,
                                               STABLE_CELL_CALLS_MAX)
        if self._inference_config.topology_reuse == "auto" and self._graph_runner is None:
            # 即时执行在固定需求下获得 1-2% 的收益，并随着需求漂移（加热）重新键控其填充桶；
            # "skin" 会显式选择它。
            self._skin_off_reason = "auto: eager execution rebuilds per call"
            return None
        pbc = atoms.get_pbc()
        if not pbc.all():
            self._skin_off_reason = "not periodic in all directions"
            return None
        cell = np.array(atoms.cell.array, dtype=np.float64)
        n = len(atoms)
        if n != self._skin_n:
            self._drop_skin()
            # 即时执行：新系统的首次调用会重建（单点循环永远不会设置运行器）；model_graph 无论如何都会在它上面捕获。
            self._skin_hold = 0 if self._graph_runner is not None else 1
        elif not np.array_equal(cell, self._skin_cell):
            self._drop_skin()
            self._skin_episodes += 1
            if self._graph_runner is None:
                self._skin_hold = STABLE_CELL_CALLS_EAGER
            else:
                self._skin_hold = min(STABLE_CELL_CALLS << min(2 * (self._skin_episodes - 1), 8),
                                      STABLE_CELL_CALLS_MAX)
        self._skin_n, self._skin_cell = n, cell
        if self._skin_hold > 0:
            self._skin_hold -= 1
            self._skin_off_reason = "a new system or cell within the last calls"
            return None
        if self._skin_unavailable is not None and self._skin_unavailable[0] == n and np.array_equal(
                self._skin_unavailable[1], cell):
            self._skin_off_reason = "candidate list overflow for this system"
            return None
        numbers = atoms.get_atomic_numbers()
        if self._skin is None:
            if self._graph_runner is not None and self._graph_runner.cache:
                # 一次一个池：重建路径的桶会被释放。
                self._graph_runner._release_pool()
                self._graph_runner._tight.clear()
                self._graph_runner._envelope = None
            self._skin = SkinTopologyRunner(
                self.adapter, task=self.task, atomic_numbers=numbers, cell=cell, pbc=pbc,
                skin=self._inference_config.capacity.candidate_skin,
                capture=self._graph_runner is not None,
                check_isolated_atoms=not self.handle_isolated_atoms or self.adapter.isolated_atom_policy() == "error",
                handle_isolated_atoms=self.handle_isolated_atoms,
                device=self._model_device(),
                enable_model_fusions=self._inference_config.optimization_profile != "generic",
                composition=atoms.get_chemical_formula(),
                config=self._inference_config,
                **({"max_neighbor_count": self._neighbor_count_max} if self._neighbor_count_max is not None else {}),
            )
        else:
            self._skin.set_atomic_numbers(numbers)
        self._skin_off_reason = None
        return self._skin

    def _skin_predict(self, skin, atoms):
        """皮肤路径的预测，或者在回退到重建后返回 None。"""
        from fastmd.execution.skin_topology import SkinTopologyUnavailable
        try:
            out = skin.evaluate(atoms.get_positions(), atoms=atoms)
        except SkinTopologyUnavailable as error:
            self._skin_unavailable = (self._skin_n, self._skin_cell)
            self._skin_off_reason = f"skin topology unavailable: {error}"
            self._skin_fallbacks += 1
            self._drop_skin()
            return None
        return {key: out[key] for key in self.key if key in out}

    def _get_isolated_atom_indices(self, structure) -> np.ndarray:
        center_index, _, _, _ = structure.get_neighbor_list(
            r=self.model.graph_converter.atom_graph_cutoff,
            sites=structure.sites,
            numerical_tol=1e-8,
        )
        return np.setdiff1d(
            np.arange(len(structure), dtype=int),
            np.unique(center_index),
            assume_unique=True,
        )

    def _get_atomic_reference_energy(self, atomic_numbers: np.ndarray) -> float:
        if len(atomic_numbers) == 0:
            return 0.0
        if self.adapter.isolated_atom_policy() == "error":
            raise ValueError(
                "Cannot add isolated atomic energy because this model has no "
                "reference_energy table."
            )

        reference_energies = self.adapter.reference_energies()
        atomic_numbers = np.asarray(atomic_numbers, dtype=int)
        max_num_elements = reference_energies.shape[1]
        if np.any(atomic_numbers < 1) or np.any(atomic_numbers > max_num_elements):
            raise ValueError(
                f"Atomic numbers must be in [1, {max_num_elements}] to use "
                "reference atomic energies."
            )

        ref_weights = reference_energies.detach().cpu().numpy()[0]
        return float(ref_weights[atomic_numbers - 1].sum())

    def _as_numpy_prediction(self, value):
        if isinstance(value, (list, tuple)):
            value = value[0]
        elif hasattr(value, "ndim") and value.ndim > 0:
            value = value[0]

        if hasattr(value, "cpu"):
            return value.cpu().detach().numpy()
        return np.array(value)

    def _model_device(self):
        """模型参数的设备（对于没有任何参数的模块，则为计算器的设备）。"""
        parameter = next(iter(self.model.parameters()), None)
        return torch.device(self.device) if parameter is None else parameter.device

    def _check_new_numbers(self, graph, atoms) -> None:
        """模型自身的输入检查（其元素范围，在 ``adapter.prepare`` 中），针对模型图桶原地接受的原子序数
        （其输入在捕获时已准备好一次）：每次遇到新的原子序数集合时，在此次调用的图上进行
        （即时路径在每次调用时准备图）。"""
        numbers = atoms.get_atomic_numbers()
        if self._checked_numbers is not None and np.array_equal(numbers, self._checked_numbers):
            return
        self.adapter.prepare(graph if self._edges_only else line_graph_batch(graph))
        self._checked_numbers = numbers.copy()

    def _per_call_graph(self, structure, atoms):
        """本次调用的不规则图（重建路径）：MatRIS 的图转换器的，或者对于仅读边的模型，
        是由 ``atoms`` 直接构建的 CPU 或 GPU ``GraphBatch``。"""
        check_isolated_atoms = not self.handle_isolated_atoms or self.adapter.isolated_atom_policy() == "error"
        if self._edges_only:
            if self.adapter.name in {"orb_v3", "orb_graph"} and atoms.pbc.all():
                from fastmd.graph.orb_graph import atoms_to_orb_graph
                base = getattr(self.adapter, "_base", self.adapter)
                batch = atoms_to_orb_graph(atoms, base._cutoff, base._max_neighbors, self.device,
                                           positions_dtype=self._cpu_geometry_dtype(),
                                           check_isolated_atoms=check_isolated_atoms)
            elif self._cpu_graph:
                from fastmd.graph.cpu_graph_builder import atoms_to_edges_cpu
                batch = atoms_to_edges_cpu(atoms, self.adapter.topology_spec().cutoff,
                                           check_isolated_atoms=check_isolated_atoms,
                                           positions_dtype=self._cpu_geometry_dtype())
            else:
                from fastmd.graph.gpu_graph_builder import atoms_to_edges_gpu
                batch = atoms_to_edges_gpu(atoms, self.adapter.topology_spec().cutoff, self.device,
                                           check_isolated_atoms=check_isolated_atoms,
                                           **({"positions_dtype": torch.float64} if self._float64 else {}))
            if self._neighbor_count_max is not None:
                centres = batch.edge_index[:, 0].long()
                counts = torch.zeros(batch.n_real, dtype=torch.int64, device=centres.device)
                counts.index_add_(0, centres, torch.ones_like(centres))
                torch.maximum(self._neighbor_count_max, counts.max().reshape(1), out=self._neighbor_count_max)
            return batch
        if self._line_graph_batches:
            from fastmd.graph.gpu_graph_builder import atoms_to_graph_gpu
            topology = self.adapter.topology_spec()
            return atoms_to_graph_gpu(atoms, topology.cutoff, topology.triplet_cutoff, self.device,
                                      check_isolated_atoms=check_isolated_atoms)
        return self.model.graph_converter(
            structure, atoms=atoms, check_isolated_atoms=check_isolated_atoms,
        ).to(self.device)

    def _new_graph_runner(self):
        from fastmd.execution.cuda_graph import BucketedGraphRunner
        capacity = self._inference_config.capacity
        return BucketedGraphRunner(
            self.adapter, task=self.task,
            u_step=capacity.u_step, t_step=capacity.t_step,
            n_dummy=capacity.n_dummy, min_pad_u=capacity.min_pad_u,
            warmup=capacity.warmup,
            enable_model_fusions=self._inference_config.optimization_profile != "generic",
            config=self._inference_config,
        )

    def _set_execution(self, mode: str, reason: str) -> None:
        """execution="auto"：记录一个决策并在 eager 和 model_graph 之间切换，如果它改变了模式
        （首先释放旧模式的图和池）。"""
        import gc
        auto = self._auto
        auto["mode"], auto["reason"] = mode, reason
        auto["decisions"].append({"n": auto["n"], "mode": mode, "reason": reason})
        auto["decision_count"] += 1
        if (mode == "model_graph") == (self._graph_runner is not None):
            return
        if mode == "eager":
            self._drop_skin()
            runner, self._graph_runner = self._graph_runner, None
            if runner is not None and runner.cache:
                runner._release_pool()
            del runner
        gc.collect()
        # 无论哪种方式，旧模式的缓存块都会回到设备（即时执行的调用否则会一直保留在图池旁边）。
        torch.cuda.empty_cache()
        # 在运行器之前：其捕获根据此配置决定是否重计算。
        self._inference_config = replace(self._inference_config, execution=mode)
        if mode == "model_graph":
            self._graph_runner = self._new_graph_runner()

    def _auto_decide(self, atoms) -> tuple[str, str]:
        """对测量系统（其 eager 调用的行）使用 model_graph 或 eager：
        capacity_policy.graph_execution，即 GPU 驻留 MD 共享的规则（该模型的 K6 model_graph 预测，
        在 eager 采用的重计算级别下，必须适合预算的 AUTO_THRESHOLD；完全在测量包络之外的模型，
        或者没有预测的配置，以 eager 运行）。准入关闭：model_graph（OOM 安全网仍然存在）。
        另一个模型：其协商计划（``_negotiated_decide``，针对 ``atoms``）。"""
        if negotiated(self.adapter):
            return self._negotiated_decide(atoms)
        from fastmd.engine.capacity_policy import graph_execution
        graph, reason = graph_execution(self.model, self._inference_config, self._auto["rows"] or 0,
                                        self._model_device(), admission_off_trusts_any_model=True)
        return ("model_graph" if graph else "eager"), reason

    def _negotiate_plan(self) -> None:
        """另一个模型在构建时的计划（``fastmd.adapters.negotiate``），保留用于 ``plan_record()``：
        在模型允许的地方请求显式执行，前向传播的精度（除非要求 TF32，否则为 IEEE FP32）；
        在执行自动 eager 下，直到系统首次重复调用做出决定（``_negotiated_decide``）。"""
        from fastmd.adapters.negotiate import can_capture
        from fastmd.adapters.negotiate import negotiate
        from fastmd.graph.fixed_capacity_builder import _fixed_builder_available
        config = self._inference_config
        requested = replace(config, execution="auto") if self._execution_auto else config
        plan = negotiate(self.adapter, requested, entry="calculator", device=self._model_device())
        execution = plan.decision("execution")
        reason = None
        if (self._auto is not None and (self._edges_only or self._line_graph_batches) and _fixed_builder_available
                and can_capture(self.adapter)):
            reason = ("auto: a system's first call runs eager; its first repeat call decides, with "
                      + ("a cached bound or guarded single capture (latency_trial policy)" if self.auto_policy == "latency_trial"
                         else "a cached memory bound only (latency policy)" if self.auto_policy == "latency"
                         else "a cached or measured memory bound on the system"))
        elif self._execution_auto and self._auto is None:
            reason = f"auto: {self._auto_static}: eager"
        elif not self._execution_auto and execution.chosen != config.execution:
            warnings.warn(f"MLIPCalculator: execution={config.execution!r} for model {self.adapter.name!r}: "
                          f"{execution.reason}", ConfigurationWarning, stacklevel=4)
        if reason is not None:
            plan.decisions = [replace(decision, reason=reason) if decision.id == "execution" else decision
                              for decision in plan.decisions]
        self._engine_plan = self._initial_plan = (self.adapter, plan)
        self._inference_config = replace(config, matmul_precision=plan.matmul_precision,
                                         **({} if self._execution_auto else {"execution": execution.chosen}))

    def _system_memory(self, atoms, config, capacity, runs_factory):
        """复用有界拟合；短任务不需要为新校准付费。"""
        from fastmd.adapters.memory import MeasuredMemoryModel
        from fastmd.execution._memory_probe import measured_memory
        from fastmd.execution._memory_probe_cache import cached_memory, probe_cache_key
        device = self._model_device()
        key = probe_cache_key(self.adapter, atoms, config, task=self.task, device=device)
        edges, triplets = capacity["edges"], capacity.get("triplets")
        memory = cached_memory(self.model, key, edges, triplets)
        if memory is not None:
            self._memory_probe_stats["cache_hits"] += 1
            self._memory_probe_stats["last"] = "cache_hit"
            return memory
        if self.auto_policy in ("latency", "latency_trial"):
            self._memory_probe_stats["skipped"] += 1
            self._memory_probe_stats["last"] = "latency_cache_miss"
            return MeasuredMemoryModel.failed(
                f"{self.auto_policy} policy: no compatible cached memory bound; online probes skipped",
                triplets=triplets is not None)
        self._memory_probe_stats["measurements"] += 1
        self._memory_probe_stats["last"] = "measured"
        return measured_memory(MeasuredMemoryModel, runs_factory(), edges, device, triplets,
                               cache_owner=self.model, cache_key=key)

    def _negotiated_decide(self, atoms) -> tuple[str, str]:
        """对于另一个模型，在系统的首次重复调用时执行 auto：在模型图将捕获的容量
        （皮肤路径的桶，会增加最小填充）下再次决定计划的执行，基于模型自身对该系统的评估
        （仅边，或者对于引擎求导的模型使用线图：也在桶的三元组容量下；K6 没有针对它的校准）测量内存模型；
        计划保留用于 ``plan_record()``。"""
        from fastmd.adapters.negotiate import can_capture
        from fastmd.adapters.negotiate import negotiate
        from fastmd.adapters.negotiate import renegotiate_execution
        from fastmd.graph.fixed_capacity_builder import _fixed_builder_available
        from fastmd.execution._memory_probe import edges_only_memory_runs
        from fastmd.execution._memory_probe import line_graph_memory_runs
        from fastmd.engine.capacity_policy import CapturePolicy
        config = replace(self._inference_config, execution="auto")
        device = self._model_device()
        plan = (self._engine_plan[1] if self._engine_plan is not None and self._engine_plan[0] is self.adapter
                else negotiate(self.adapter, config, entry="calculator", device=device))
        capacity = memory = None
        pbc = tuple(bool(axis) for axis in atoms.get_pbc())
        if self._edges_only and _fixed_builder_available and can_capture(self.adapter):
            with self._inference_config.scope():
                batch = self._per_call_graph(None, atoms)
                # 有向封顶 kNN 图不一定包含反向对。
                # 匹配 cuda_graph._demand：奇数边必须适合放入桶中。
                u = (int(batch.edge_index.shape[0]) + 1) // 2
                capacity = {"edges": 2 * CapturePolicy.from_config(config.capacity).bucket_key(
                    u + config.capacity.min_pad_u, 0)[0]}
                n = batch.n_real
                memory = self._system_memory(atoms, config, capacity, lambda: edges_only_memory_runs(
                    self.adapter, cell=batch.cell, atomic_numbers=batch.species[:n],
                    pbc=torch.tensor(pbc, device=device), positions=batch.positions[:n], n_real=n,
                    device=device, task=self.task, n_dummy=config.capacity.n_dummy,
                    candidate_skin=config.capacity.candidate_skin if self._skin_static is None else 0.0))
                del batch
        elif self._line_graph_batches and _fixed_builder_available and can_capture(self.adapter):
            with self._inference_config.scope():
                batch = line_graph_batch(self._per_call_graph(None, atoms))
                u, t = int(batch.pair_u2d.shape[0]), int(batch.triplets.shape[0])
                key = CapturePolicy.from_config(config.capacity).bucket_key(u + config.capacity.min_pad_u,
                                                                             t + config.capacity.min_pad_t)
                capacity = {"edges": 2 * key[0], "triplets": key[1]}
                memory = self._system_memory(atoms, config, capacity, lambda: line_graph_memory_runs(
                    self.adapter, cell=batch.cell, atomic_numbers=batch.species, pbc=torch.tensor(pbc, device=device),
                    positions=batch.positions, n_real=batch.n_real, device=device, task=self.task,
                    n_dummy=config.capacity.n_dummy,
                    candidate_skin=config.capacity.candidate_skin if self._skin_static is None else 0.0))
                del batch
        plan = renegotiate_execution(plan, self.adapter, config, entry="calculator", device=device, pbc=pbc,
                                     capacity=capacity, memory=memory)
        if (self.auto_policy == "latency_trial" and capacity is not None and memory is not None
                and not memory.valid and self._memory_probe_stats["last"] == "latency_cache_miss"):
            # 显式模式协商保留了能力/填充/精度检查。
            # 启发式永远不会被冒充为拟合边界：实际的捕获在 BucketedGraphRunner._capture 处受到保护，包括后续的增长。
            plan = renegotiate_execution(plan, self.adapter, replace(config, execution="model_graph"),
                                         entry="calculator", device=device, pbc=pbc, capacity=capacity, memory=memory)
            if plan.decision("execution").chosen == "model_graph":
                self._trial_capture_enabled = True
                plan.decisions = [replace(item, reason="latency_trial: guarded normal bucket capture pending",
                                         evidence={**item.evidence, "requested": "auto", "auto_policy": "latency_trial"})
                                  if item.id == "execution" else item for item in plan.decisions]
        self._engine_plan = (self.adapter, plan)
        execution = plan.decision("execution")
        self._trial_capture_enabled = self.auto_policy == "latency_trial" and execution.chosen == "model_graph"
        return execution.chosen, execution.reason

    def _auto_before_call(self, atoms) -> None:
        """execution="auto"：新系统的调用以 eager 运行（并被测量：它会重置 PyTorch 的 CUDA 峰值内存统计）；
        其成功调用后的首次重复将决定（_auto_decide）。"""
        auto = self._auto
        n = len(atoms)
        if n != auto["n"]:
            self._trial_capture_enabled = False
            auto.update(n=n, rows=None, eager_peak=None)
            if self._initial_plan is not None:
                self._engine_plan = self._initial_plan  # 此系统的首次调用：在它重复之前保持即时执行
            if self._graph_runner is not None or auto["mode"] != "eager":
                self._set_execution("eager", f"new system ({n} atoms): eager first call")
            auto["mode"], auto["measure"] = "eager", True
            auto.pop("decided", None)
            device = self._model_device()
            auto["baseline"] = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        elif not auto.get("decided") and auto["rows"] is not None and auto["eager_peak"] is not None:
            # （决策返回后即决定：它拒绝的调用，例如模型之外的元素，会留给下一次重复调用去决定。）
            mode, reason = self._auto_decide(atoms)
            auto["decided"] = True
            self._set_execution(mode, reason)

    def _auto_after_call(self) -> None:
        auto = self._auto
        if auto.pop("measure", False):
            device = self._model_device()
            auto["eager_peak"] = torch.cuda.max_memory_allocated(device) - auto["baseline"]

    def _auto_capture(self, run):
        """``run()`` 在图形路径上；在 execution="auto" 下，CUDA OOM 或捕获失败会将此系统切换到 eager
        （一个 RuntimeWarning）。返回 (结果, 是否运行了)。"""
        if self._auto is None:
            return run(), True
        message = None
        try:
            guard = nullcontext()
            trials_before = None
            if getattr(self, "_trial_capture_enabled", False) and self._graph_runner is not None:
                from fastmd.execution._capture_trial import guarded_bucket_captures
                trials_before = self._capture_trial_stats["attempts"]
                guard = guarded_bucket_captures(self._graph_runner, device=self._model_device(),
                                               eager_peak=self._auto.get("eager_peak"),
                                               stats=self._capture_trial_stats)
            with guard:
                result = run()
            if trials_before is not None and self._capture_trial_stats["attempts"] > trials_before:
                record = self._capture_trial_stats["records"][-1]
                reason = f"latency_trial: captured in {record['seconds']:.6f}s within the measured budget"
                self._auto["reason"] = reason
                if getattr(self, "_engine_plan", None) is not None:
                    plan = self._engine_plan[1]
                    plan.decisions = [replace(item, reason=reason) if item.id == "execution" else item
                                      for item in plan.decisions]
            return result, True
        except torch.OutOfMemoryError as error:
            message = str(error)
        except RuntimeError as error:
            if "out of memory" not in str(error).lower() and "capture" not in str(error).lower():
                raise
            message = str(error)
        # 在 except 块之外：其回溯会固定住图池。
        reason = f"model_graph failed ({message.splitlines()[0][:160] if message else ''}); eager"
        self._set_execution("eager", reason)
        self._auto["decided"] = True
        warnings.warn(f"execution auto: {reason}", RuntimeWarning, stacklevel=4)
        return None, False

    def _predict_structure(self, structure, atoms=None):
        if self._auto is None or atoms is None:
            return self._predict_structure_scoped(structure, atoms=atoms)
        self._auto_before_call(atoms)
        if self._graph_runner is None:
            result = self._predict_structure_scoped(structure, atoms=atoms)
            self._auto_after_call()
            return result
        result, ran = self._auto_capture(lambda: self._predict_structure_scoped(structure, atoms=atoms))
        return result if ran else self._predict_structure_scoped(structure, atoms=atoms)

    @scoped_call
    def _predict_structure_scoped(self, structure, atoms=None):
        # atoms!=None 直接从 ASE 原子构建图，
        # 跳过了 ASE<->pymatgen 的往返。
        skin = self._skin_runner(atoms) if atoms is not None else None
        result = self._skin_predict(skin, atoms) if skin is not None else None
        self._skin_last = "skin" if result is not None else "off"
        if result is not None:
            return result
        if self._skin is not None:
            # 此调用重建：一次一个池。
            self._drop_skin()
        if self._graph_runner is not None and atoms is not None:
            # 前向+反向的桶状 CUDA 图重放（填充，假接收器屏蔽 -> 在 n_real 个真实原子上精确；
            # 仅边：由适配器的填充规则填充）。
            g = self._per_call_graph(None, atoms)
            if self._edges_only or self._line_graph_batches:
                self._check_new_numbers(g, atoms)
            out, n_real = self._graph_runner.run(g)
            result = {}
            if "e" in self.key:
                result["e"] = float(out["e"][0])
            if "ref_energy" in self.key and "ref_energy" in out:
                re = out["ref_energy"]
                result["ref_energy"] = float(re[0]) if torch.is_tensor(re) else float(re)
            if "f" in self.key and "f" in out:
                result["f"] = out["f"][0][:n_real].detach().cpu().numpy()
            if "s" in self.key and "s" in out:
                result["s"] = out["s"][0].detach().cpu().numpy()
            if "m" in self.key and "m" in out:
                result["m"] = out["m"][0][:n_real].detach().cpu().numpy()
            return result

        graph = self._per_call_graph(structure, atoms)
        if self._edges_only:
            graphs = [self.adapter.prepare(graph)]  # 模型在此次调用的图批次上的自身输入
        elif self._line_graph_batches:
            graph = line_graph_batch(graph)  # 在此次调用的图上的图批次，带有位置
            graphs = [self.adapter.prepare(graph)]
        else:
            graphs = [graph] if isinstance(graph, RadiusGraph) else graph
        if self._auto is not None:
            # 主机已知形状（仅读取边的模型没有三元组行）。
            self._auto["rows"] = (0 if self._edges_only else int(graph.triplets.shape[0]) if self._line_graph_batches
                                  else int(sum(g.line_graph.shape[0] for g in graphs)))

        if self._derivative is None:
            model_prediction = self.adapter.evaluate(
                graphs,
                task = self.task,
                is_training = False,
                handle_isolated_atoms=self.handle_isolated_atoms,
            )
        else:
            model_prediction = self._derivative(graph, graphs[0], task=self.task)

        return {
            key: self._as_numpy_prediction(model_prediction[key])
            for key in self.key & set(model_prediction.keys())
        }
     
    @scoped_call
    def precapture(self, atoms, n_steps: int = 120, temperature: float = 300.0,
                   timestep: float = 1.0) -> None:
        """通过在 `atoms` 的一个**副本**上驱动一个丢弃的 NVT 轨迹，来提前预热 CUDA 图桶缓存。
        这涵盖了单次热化漂移加上边/三元组计数的平衡涨落，因此生产运行重放时不会出现运行中捕获的尖峰。
        除非 execution='model_graph' 处于活动状态，或者 execution auto 为这些原子选择了它，否则此操作为空操作。"""
        if self._graph_runner is None and self._auto is None:
            return
        if (self._auto is not None and self._auto["n"] == len(atoms) and self._auto.get("decided")
                and self._graph_runner is None):
            return  # execution auto 已经让这些原子保持即时执行
        from ase.md.nvtberendsen import NVTBerendsen
        from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
        probe = atoms.copy()
        MaxwellBoltzmannDistribution(probe, temperature_K=temperature, force_temp=True)
        probe.calc = self
        dyn = NVTBerendsen(probe, timestep=timestep * units.fs,
                           temperature_K=temperature, taut=100 * units.fs)
        dyn.run(n_steps)
        if self._skin is not None and self._skin_last == "skin":
            # 探针在皮肤路径上运行：它在最终需求周围的桶。
            skin = self._skin
            if self._auto_capture(lambda: skin.precapture(proactive=True))[1]:
                print(f"CUDA-graph precapture: {skin.captures} graphs / "
                      f"{len(skin.cache)} buckets (skin topology)")
            return
        if self._graph_runner is None:
            return  # execution auto 让这些原子保持即时执行
        # 主动在最终状态周围 ±1 个邻居桶
        g = self._per_call_graph(None, probe)
        runner = self._graph_runner
        if self._auto_capture(lambda: runner.precapture(g, proactive=True))[1]:
            print(f"CUDA-graph precapture: {runner.captures} graphs / {len(runner.cache)} buckets")

    @scoped_call
    def calculate(
        self,
        atoms: Atoms,
        properties: list,
        system_changes: list,
    ) -> None:
        
        if self._closed:
            raise RuntimeError("MLIPCalculator: the calculator is closed")
        properties = properties or all_properties
        system_changes = system_changes or all_changes
        super().calculate(
            atoms=atoms,
            properties=properties,
            system_changes=system_changes,
        )
        require_finite_geometry(atoms.positions, atoms.cell.array, "MLIPCalculator")
        if self._cpu_graph and "s" in self.task and abs(np.linalg.det(atoms.cell.array)) <= 0:
            raise ValueError("MLIPCalculator: stress requires a nonzero cell volume; use task='ef' for a cell-free molecule")

        pbc = atoms.get_pbc()
        if not self._cpu_graph and ((not pbc[0]) or (not pbc[1]) or (not pbc[2])):
            if self._edges_only or self._line_graph_batches:
                # 下面的扩展晶胞包裹了非周期性方向的坐标，
                # 这些方向的边在晶胞面上没有镜像。
                kind = "reads edges only" if self._edges_only else "has a line graph the engine differentiates"
                raise ValueError(f"MLIPCalculator: a model that {kind} needs a cell periodic in "
                                 f"all three directions; got pbc={pbc.tolist()}")
            pos = atoms.get_positions()
            cell = np.array(atoms.get_cell())
            
            pbc_x = pbc[0]
            pbc_y = pbc[1]
            pbc_z = pbc[2]
            identity = np.identity(3, dtype=float)
            max_positions = np.max(np.absolute(pos)) + 1
            
            topology = self.adapter.topology_spec()
            cutoff = topology.cutoff
            expand = max(5, topology.num_interactions)

            # 在非周期性方向扩展晶胞
            if not pbc_x:
                cell[0, :] = max_positions * expand * cutoff * identity[0, :]
            if not pbc_y:
                cell[1, :] = max_positions * expand * cutoff * identity[1, :]
            if not pbc_z:
                cell[2, :] = max_positions * expand * cutoff * identity[2, :]
            
            # 更新
            atoms.set_cell(cell, scale_atoms=False)
        
        total_atoms = len(atoms)
        active_indices = np.arange(total_atoms, dtype=int)
        isolated_indices = np.array([], dtype=int)
        isolated_ref_energy = 0.0

        use_direct_graph = self._gpu_graph or self._cpu_graph
        if use_direct_graph:
            # 直接从 ASE 原子构建图（没有 ASE->pymatgen
            # ->ASE 的往返）。孤立节点保留在适配器声明的处理位置；
            # 严格的孤立原子策略由构建器检查。
            structure = None
            pred_structure = None
            pred_atoms = atoms
        else:
            structure = AseAtomsAdaptor.get_structure(atoms)
            pred_structure = structure
            pred_atoms = None
            # "model"：模型自己评估孤立原子（没有参考能量替换）。
            if self.handle_isolated_atoms and self.adapter.isolated_atom_policy() != "model":
                isolated_indices = self._get_isolated_atom_indices(structure)
                if len(isolated_indices) != 0:
                    active_indices = np.setdiff1d(
                        active_indices, isolated_indices, assume_unique=True
                    )
                    isolated_ref_energy = self._get_atomic_reference_energy(
                        atoms.get_atomic_numbers()[isolated_indices]
                    )
                    pred_structure = (
                        AseAtomsAdaptor.get_structure(atoms[active_indices])
                        if len(active_indices) != 0
                        else None
                    )

        model_predictions = {}
        forces = None
        stress = None
        magmoms = None
        ref_energy = isolated_ref_energy
        energy = isolated_ref_energy

        do_predict = (pred_structure is not None) or (pred_atoms is not None)
        if do_predict:
            model_predictions = self._predict_structure(pred_structure, atoms=pred_atoms)

            n_atoms = len(active_indices)
            energy_of = self.adapter if self._derivative is None else self._derivative
            if "ref_energy" in model_predictions:  # 没有参考能量的模型可能不报告任何内容
                ref_energy += float(energy_of.extensive_energy(model_predictions["ref_energy"], n_atoms))
            energy += float(energy_of.extensive_energy(model_predictions["e"], n_atoms))
            forces = model_predictions.get("f", None)
            stress = model_predictions.get("s", None)
            magmoms = model_predictions.get("m", None)

            if len(isolated_indices) != 0:
                if forces is not None:
                    full_forces = np.zeros((total_atoms, 3), dtype=forces.dtype)
                    full_forces[active_indices] = forces
                    forces = full_forces
                if magmoms is not None:
                    full_magmoms = np.zeros(total_atoms, dtype=magmoms.dtype)
                    full_magmoms[active_indices] = magmoms
                    magmoms = full_magmoms
        else:
            if "f" in self.task:
                forces = np.zeros((total_atoms, 3), dtype=float)
            if "s" in self.task:
                stress = np.zeros((3, 3), dtype=float)
            if "m" in self.task:
                magmoms = np.zeros(total_atoms, dtype=float)

        if stress is not None:
            stress = stress * self.stress_unit
        if self._neighbor_count_max is not None:
            self.neighbor_cap_summary()  # 如果原子超过了模型的邻居上限，则发出一次警告

        self.results.update(
            ref_energy=ref_energy,
            energy=energy,  # 总能量
            forces=forces,
            # 应力：GPa -> eV/A^3
            stress=stress,
            magmoms=magmoms,
        )


class TrajectoryObserver:
    # 参考：https://github.com/CederGroupHub/chgnet

    def __init__(self, atoms: Atoms) -> None:
        
        self.atoms = atoms
        self.energies: list[float] = []
        self.forces: list[np.ndarray] = []
        self.stresses: list[np.ndarray | None] = []
        self.magmoms: list[np.ndarray | None] = []
        self.atom_positions: list[np.ndarray] = []
        self.cells: list[np.ndarray] = []

    def __call__(self) -> None:
        """在弛豫过程中保存原子属性的逻辑。"""
        self.energies.append(self.compute_energy())
        self.forces.append(self.atoms.get_forces())
        self.stresses.append(self.optional_property("stress"))
        self.magmoms.append(self.optional_property("magmoms"))
        self.atom_positions.append(self.atoms.get_positions())
        self.cells.append(self.atoms.get_cell()[:])

    def optional_property(self, name: str) -> np.ndarray | None:
        """读取可选结果，而无需应力或磁矩预测。

        ``MLIPCalculator`` 声明了这两个属性，但 ``ef`` 任务会省略它们，
        而且一些适配器根本不预测磁矩。在这种情况下，ASE 的
        ``Atoms.get_stress`` 无法使用 ``None`` 结果。
        缺少的可选值在每一帧轨迹中保留一个 ``None`` 条目。
        """
        calculator = self.atoms.calc
        if name not in calculator.implemented_properties:
            return None
        task = getattr(calculator, "task", None)
        if isinstance(task, str) and {"stress": "s", "magmoms": "m"}[name] not in task:
            return None
        if name in calculator.results and calculator.results[name] is None:
            return None
        getter = self.atoms.get_stress if name == "stress" else self.atoms.get_magnetic_moments
        try:
            return getter()
        except PropertyNotImplementedError:
            return None

    def __len__(self) -> int:
        """轨迹中的步数。"""
        return len(self.energies)

    def compute_energy(self) -> float:
        """计算势能。

        返回：
            energy (float)：势能。
        """
        return self.atoms.get_potential_energy()

    def save(self, filename: str) -> None:
        """将轨迹保存到文件。

        参数：
            filename (str)：保存轨迹的文件名
        """
        out_pkl = {
            "energy": self.energies,
            "forces": self.forces,
            "stresses": self.stresses,
            "magmoms": self.magmoms,
            "atom_positions": self.atom_positions,
            "cell": self.cells,
            "atomic_number": self.atoms.get_atomic_numbers(),
        }
        with open(filename, "wb") as file:
            pickle.dump(out_pkl, file)


class CrystalFeasObserver:
    # 参考：https://github.com/CederGroupHub/chgnet

    def __init__(self, atoms: Atoms) -> None:
        """从 Atoms 对象创建一个 CrystalFeasObserver。"""
        self.atoms = atoms
        self.crystal_feature_vectors: list[np.ndarray] = []

    def __call__(self) -> None:
        """在 MD/弛豫步骤后记录原子的晶体特征向量。"""
        self.crystal_feature_vectors.append(self.atoms._calc.results["crystal_fea"])

    def __len__(self) -> int:
        """记录的步数。"""
        return len(self.crystal_feature_vectors)

    def save(self, filename: str) -> None:
        """将晶体特征向量以 pickle 格式保存到 filename。"""
        out_pkl = {"crystal_feas": self.crystal_feature_vectors}
        with open(filename, "wb") as file:
            pickle.dump(out_pkl, file)