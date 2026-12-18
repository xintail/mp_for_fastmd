from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, replace
import copy
import gc
import itertools
import math
import time
import warnings
import weakref

import numpy as np
import torch
from ase import Atoms, units
from ase.io import Trajectory
from pymatgen.core import Molecule, Structure
from pymatgen.io.ase import AseAtomsAdaptor
from torch import Tensor

from fastmd.adapters import ModelAdapter, load_adapter
from fastmd.adapters.negotiate import negotiated
from fastmd.graph import FixedCapacityGraphBuilder
from fastmd.graph import TensorGraphBuilder
from fastmd.graph.fixed_capacity_builder import line_graph_batch
from fastmd.config import ConfigurationWarning, InferenceConfig, env_value
from fastmd.engine.entry_config import (
    apply_checkpoint, configure_entrypoint, config_summary, current_adapter, release_adapter, scoped_call,
    use_adapter,
)
from fastmd.engine import saved_recompute
from fastmd.interfaces.calculator import require_finite_geometry
from fastmd.engine.capacity_policy import CapacityKey, JointCapacityPolicy, declared_capacity, held_demand, thermal_factors
from fastmd.execution.cuda_graph import BucketedGraphRunner
from fastmd.engine.energy_derivative import edges_only_builder_options
from fastmd.engine.energy_derivative import engine_derivative
from fastmd.engine.energy_derivative import stress_unit_scale
from fastmd.execution.gpu_integrator import GPUIntegrator
from fastmd.execution.gpu_integrator import SlotVelocityVerlet
from fastmd.execution.gpu_integrator import StatefulIntegrator
from fastmd.execution.gpu_integrator import default_fix_com
from fastmd.execution.gpu_integrator import kinetic_energy_fp64
from fastmd.execution.gpu_logging import AsyncGPUMDLogger
from fastmd.execution.gpu_nhc import GPUNoseHooverChainNVT
from fastmd.execution.gpu_nhc import NHCState
from fastmd.execution.md_protocol import ENSEMBLES
from fastmd.execution.md_protocol import _ERRORS
from fastmd.execution.md_protocol import HeatingRamp
from fastmd.execution.md_protocol import MDOutputs
from fastmd.execution.md_protocol import RestartData
from fastmd.execution.md_protocol import read_restart
from fastmd.execution.md_protocol import resume_mismatch
from fastmd.execution.whole_step_cuda_graph import FixedCapacityOverflow
from fastmd.execution.whole_step_cuda_graph import WholeStepGraphRunner


def _env_flag(name: str, default: str = "0") -> bool:
    return env_value(name, default) == "1"


# S8：整步层级缓存 —— 以 (u_capacity, t_capacity) 为键保留被替换容量的图，
# 它们共用一个图池，在事务边界处相互切换；与其在瞬时致密化尖峰之后
# 长期支付填充（padding）开销，不如按滞回（hysteresis）收缩。
_WHOLE_STEP_TIER_CACHE = _env_flag("MATRIS_WHOLE_STEP_TIER_CACHE")
_WHOLE_STEP_MAX_TIERS = int(env_value("MATRIS_WHOLE_STEP_MAX_TIERS", "3"))
_TIER_HYSTERESIS_WINDOW = int(env_value("MATRIS_TIER_HYSTERESIS_WINDOW", "2000"))
_TIER_HYSTERESIS_SIGMA = float(env_value("MATRIS_TIER_HYSTERESIS_SIGMA", "3.0"))
_TIER_CHECK_INTERVAL = int(env_value("MATRIS_TIER_CHECK_INTERVAL", "256"))
# 由溢出触发向上切换之后，在这么多次重放内禁止收缩，使以长于窗口的周期
# 反复出现的需求尖峰无法驱动无界的下/上抖动（默认值：两个滞回窗口）。
_TIER_DOWN_COOLDOWN = int(
    env_value("MATRIS_TIER_DOWN_COOLDOWN", str(2 * _TIER_HYSTERESIS_WINDOW))
)
# 层级捕获的设备内存保护。共享池上按层级归属字节既依赖路径又定义不清，
# 因此预算直接询问设备：捕获某层级之前，要求 mem_get_info 的空闲字节
# 足以覆盖一份保守的独立估算加上此下限。若不足，先触发池重置阀；
# 若仍然不足，则照常捕获，OOM 会经由异常安全的切换路径回退。
_TIER_MIN_FREE_GIB = float(env_value("MATRIS_TIER_MIN_FREE_GIB", "6.0"))
_TIER_COST_MARGIN = 1.25
# S9：晶格冷启动会低估热化阶段的三元组需求（实测 Si-1000 在热化 0.3 ps
# 内即高出 20%）；在校准阶段乘一个放大系数，可避免早期不断增长-重捕获的链条。
_CAPACITY_THERMAL_FACTOR = float(env_value("MATRIS_CAPACITY_THERMAL_FACTOR", "1.0"))


@dataclass
class GPUMDState:
    positions: Tensor
    momenta: Tensor
    forces: Tensor | None
    potential_energy: Tensor | None


class GPUResidentMolecularDynamics:
    """模拟状态驻留于单块 CUDA 设备上的分子动力学。

    adapter 提供拓扑与能量/导数能力；运行时负责图构建、拓扑复用、积分与日志。
    支持的系综为 nve、Berendsen nvt 与 Nose-Hoover 链 nvt_nhc。
    InferenceConfig 选择 eager、model_graph、whole_step 或自动执行；
    只有在 adapter 允许的地方才使用整步捕获。

    timestep、taut 与 tdamp 的单位为 fs，temperature 的单位为 K。在 adapter 的
    能量接口声明该性质之处，力是保守的。轨迹与热力学/重启输出由 close() 刷新；
    把本对象用作上下文管理器可确保写入器被清理。

    log_stress 需要轨迹与全周期晶胞。应力只对写入日志的帧计算，并以 ASE 单位
    (eV/Angstrom^3) 存储。steps_per_launch 可在一次整步发射中积分多步；
    run(steps) 要求步数是这些窗口的整数倍。
    """

    # 为日志器暂存的整步帧（_stage_frame）：（状态副本、应力副本、事件、恒温器质量
    # 副本）缓冲，暂存帧所属的步（None：没有）及其恒温器常数。类默认值：
    # 这些缓冲由原生捕获/日志路径按需填充。
    _staged = None
    _staged_step = None
    _staged_constants = None
    # 带邻居上限的模型（TopologySpec.max_neighbors）：迄今各次构建中单个原子的最大边数，
    # 一个 [1] 的 int64 设备最大值（无上限时为 None），以及超限是否已告警。
    _neighbor_count_max = None
    _neighbor_cap_warned = False
    # 释放本 driver 对入口点按名字加载的 adapter 的使用（_config.use_adapter）；None：没有
    # （由调用方传入，或来自 from_evaluator 的 driver）。
    _adapter_finalizer = None
    # run() 中在未结算窗口之后接着发射的整步窗口数，以及其中被回滚的个数。
    _windows_ahead = 0
    _windows_rolled_back = 0

    @configure_entrypoint("gpu_md")
    def __init__(
        self,
        atoms: Atoms | Structure | Molecule,
        model_path: str | None = None,
        model: torch.nn.Module | ModelAdapter | str = "matris_10m_oam",
        task: str = "efsm",
        device: torch.device | str = "cuda",
        ensemble: str = "nvt",
        temperature: float = 300.0,
        timestep: float = 1.0,
        taut: float = 100.0,
        trajectory: str | Trajectory | None = None,
        logfile: str | None = None,
        loginterval: int = 1,
        append_trajectory: bool = False,
        logger_ring: int = 8,
        precapture_steps: int = 0,
        config: InferenceConfig | None = None,
        tdamp: float | None = None,
        tchain: int = 3,
        tloop: int = 1,
        fix_com: bool | None = None,
        ramp: HeatingRamp | None = None,
        output_dir=None,
        thermo_interval: int = 0,
        xyz_interval: int = 0,
        restart_interval: int = 0,
        total_steps: int | None = None,
        restart: RestartData | None = None,
        steps_per_launch: int = 1,
        log_stress: bool = False,
    ) -> None:
        if restart is not None and not isinstance(restart, RestartData):
            raise TypeError("GPUResidentMolecularDynamics: restart must be a RestartData (see from_restart)")
        if not isinstance(log_stress, bool):
            raise TypeError("GPUResidentMolecularDynamics: log_stress must be a bool")
        if log_stress and trajectory is None:
            raise ValueError("GPUResidentMolecularDynamics: log_stress=True writes the stress into the "
                             "trajectory frames; pass a trajectory")
        intervals = (thermo_interval, xyz_interval, restart_interval, 0 if total_steps is None else total_steps)
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in intervals):
            raise ValueError("GPUResidentMolecularDynamics: output intervals and total_steps must be "
                             "nonnegative integers")
        if ramp is not None and not isinstance(ramp, HeatingRamp):
            raise TypeError("GPUResidentMolecularDynamics: ramp must be a HeatingRamp")
        if isinstance(steps_per_launch, bool) or not isinstance(steps_per_launch, int) or steps_per_launch < 1:
            raise ValueError("GPUResidentMolecularDynamics: steps_per_launch must be a positive integer")
        if steps_per_launch > 1:
            # 每个输出步和日志步都必须结束一个窗口（窗口内部的步永远不可见）。
            logs = trajectory is not None or logfile is not None
            ramp_steps = ramp.total_steps if total_steps is None and ramp is not None else total_steps
            cadence = {"loginterval": max(int(loginterval), 1) if logs else 0, "thermo_interval": thermo_interval,
                       "xyz_interval": xyz_interval, "restart_interval": restart_interval,
                       "total_steps": ramp_steps or 0, "restart step": 0 if restart is None else int(restart.step)}
            off = {name: value for name, value in cadence.items() if value % steps_per_launch}
            if off:
                raise ValueError(f"GPUResidentMolecularDynamics: steps_per_launch={steps_per_launch} must divide "
                                 f"{off} (a multi-step window's inner steps are not visible)")
        if ramp is not None and ensemble.lower() == "nve":
            raise ValueError("GPUResidentMolecularDynamics: a heating ramp needs a thermostat (nvt or nvt_nhc)")
        if ensemble.lower() == "nvt_nhc" and fix_com:
            raise ValueError(
                "GPUResidentMolecularDynamics: ensemble='nvt_nhc' has no centre-of-mass "
                "correction (ASE NoseHooverChainNVT); fix_com must be None or False"
            )
        if restart is not None and restart.temperature_K is not None:
            # 保存的目标会被延续（有升温斜坡时：其当前设定点）；常数目标则必须与之相等。
            if ramp is None and temperature != restart.temperature_K:
                raise ValueError(f"GPUResidentMolecularDynamics: temperature {temperature} K cannot resume a "
                                 f"restart file at {restart.temperature_K} K (without a ramp the target is "
                                 "the saved one)")
            temperature = restart.temperature_K
        if isinstance(atoms, (Structure, Molecule)):
            atoms = AseAtomsAdaptor().get_atoms(atoms)
        if log_stress and not atoms.get_pbc().all():
            raise ValueError("GPUResidentMolecularDynamics: log_stress needs a cell periodic in all three "
                             "directions (the stress is per cell volume)")
        # 只在主存上检查初始状态。之后变为非有限值的轨迹，无需额外同步，
        # 由整步重放的位移回读和日志器的帧回读捕获
        # (gpu_logging)；没有日志器的 eager/model-graph 步不做检查。
        require_finite_geometry(atoms.positions, atoms.cell.array, "GPUResidentMolecularDynamics")
        if atoms.has("momenta") and not np.isfinite(atoms.get_momenta()).all():
            raise ValueError("GPUResidentMolecularDynamics: non-finite initial momenta")
        self.atoms_template = atoms.copy()
        self.ramp = ramp
        self.steps_per_launch = steps_per_launch
        self._window_targets = None  # 多步整步窗口的逐步目标（恒温器）
        self.task = task
        self.force_task = "ef"
        self.log_stress = log_stress
        self._stress_at = None  # (步, 应力/GPa)：被日志记录状态的应力
        # 每个整步窗口都终止于一个被日志记录的步：其 runner 只捕获该记录窗口。
        self._stress_every_window = log_stress and max(int(loginterval), 1) == steps_per_launch
        self.timestep = float(timestep)
        self.fix_com = default_fix_com(ensemble) if fix_com is None else bool(fix_com)
        self.nsteps = 0
        self._logged_initial = False
        self.device = torch.device(device)
        if self.device.index is None and self.device.type == "cuda":
            self.device = torch.device(f"cuda:{torch.cuda.current_device()}")
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)

        self._adapter = load_adapter(
            model,
            model_path=model_path,
            device=str(self.device),
            enable_checkpoint=self._inference_config.checkpoint_enabled,
            optimization_profile=self._inference_config.optimization_profile,
        )
        use_adapter(self, model)  # 按名字加载的 adapter 与其最后一个使用者一同关闭（下方失败时亦然）
        # 配置沿用默认值处，使用模型声明的容量步长，以及随其声明的
        # 热放大因子（_capture_factors）。
        self._inference_config = declared_capacity(self._adapter, self._inference_config)
        self._thermal_factors = thermal_factors(self._adapter, self._inference_config)
        self.model = self._adapter.module
        if self.model is model or self._adapter is model:  # 由调用方传入，而非加载得到
            self.model = self.model.to(self.device)
            apply_checkpoint(self.model, self._inference_config.checkpoint_enabled)
        self.model.eval()
        saved_recompute.check_model(
            self.model, saved_recompute.explicit_mode(self._inference_config.saved_tensor_recompute))
        saved_recompute.note_entry_point(self.model)
        for param in self.model.parameters():
            param.requires_grad_(False)
        # 可选的冻结交互层低精度（InferenceConfig.linear_precision）：在 eval/冻结之后、任何
        # torch.compile 或 CUDA 图捕获之前安装；close() 在 runner 释放之后还原。默认 "off"。
        self._linear_precision_guard = None
        from fastmd.accuracy.mixed_precision import install_for_entry
        install_for_entry(self, self.model)
        # None：模型自行求导（adapter.evaluate）；否则使用引擎自带的导数。
        self._derivative = engine_derivative(self._adapter)
        # 即使保存的神经权重是 float32（NequIP），几何也可以是 float64。
        # 位置、晶胞、导数与日志值都保持该声明的精度。
        from fastmd.engine.energy_derivative import geometry_dtype
        self._float64 = self._derivative is not None and geometry_dtype(self._adapter) == torch.float64
        if self._float64 and ensemble.lower() != "nvt_nhc":
            raise ValueError("GPUResidentMolecularDynamics: float64 geometry needs ensemble='nvt_nhc' (the "
                             "integrator with a float64 state); nve and nvt keep a float32 state")

        self.atomic_numbers = torch.as_tensor(
            atoms.get_atomic_numbers(), dtype=torch.int32, device=self.device
        )
        self.cell = torch.as_tensor(
            atoms.get_cell().array, dtype=torch.float32, device=self.device
        )
        self.pbc = torch.as_tensor(atoms.get_pbc(), dtype=torch.bool, device=self.device)
        # 模型读取的晶胞（构建器的批次、写入日志的帧）：float64 模型即为 float64。
        self._model_cell = (torch.as_tensor(atoms.get_cell().array, dtype=torch.float64, device=self.device)
                            if self._float64 else self.cell)
        self._positions_dtype = {"positions_dtype": torch.float64} if self._float64 else {}
        self.masses = torch.as_tensor(
            atoms.get_masses(), dtype=torch.float32, device=self.device
        )
        self.n_atoms = int(self.atomic_numbers.shape[0])
        self.composition = atoms.get_chemical_formula()

        positions = torch.as_tensor(
            atoms.get_positions(), dtype=torch.float32, device=self.device
        )
        if atoms.has("momenta"):
            momenta_np = atoms.get_momenta()
        else:
            momenta_np = np.zeros((self.n_atoms, 3), dtype=np.float32)
        momenta = torch.as_tensor(momenta_np, dtype=torch.float32, device=self.device)
        self.state = GPUMDState(
            positions=positions,
            momenta=momenta,
            forces=None,
            potential_energy=None,
        )

        if ensemble.lower() == "nvt_nhc":
            # 由 float64 的 ASE 数组构建 float64 状态（与 ASE 完全一致的动力学）
            self.integrator = GPUNoseHooverChainNVT(
                atoms.get_masses(),
                atoms.get_positions(),
                atoms.get_momenta(),
                temperature_K=temperature,
                timestep=self.timestep * units.fs,
                tdamp=(100.0 * self.timestep if tdamp is None else float(tdamp))
                * units.fs,
                tchain=tchain,
                tloop=tloop,
                device=self.device,
                force_dtype=torch.float64 if self._float64 else torch.float32,
            )
            self.integrator.warmup_compile()
        else:
            self.integrator = GPUIntegrator(
                self.masses,
                dt_fs=timestep,
                ensemble=ensemble,
                temperature=temperature,
                taut_fs=taut,
                fix_com=self.fix_com,
                degrees_of_freedom=self.n_atoms * 3,
            )
        self.stateful_integrator = (
            self.integrator
            if isinstance(self.integrator, StatefulIntegrator)
            else None
        )
        # 重启文件的 "parameters"（from_evaluator driver 的键；原生引擎并不
        # 遵循其 NHC 选项 scalar_sync/ke2_update）。
        self.parameters = {
            "ensemble": ensemble.lower(), "dt_fs": self.timestep,
            "tdamp_fs": float(100.0 * self.timestep if tdamp is None else tdamp), "taut_fs": float(taut),
            "tchain": tchain, "tloop": tloop, "fix_com": self.fix_com,
            "ramp": None if ramp is None else asdict(ramp), "scalar_sync": "broadcast",
            "ke2_update": "scaled",
            "total_steps": ramp.total_steps if total_steps is None and ramp is not None else total_steps,
        }
        if restart is not None:
            self._seed_restart(restart, atoms)
        self.whole_step_cuda_graph = self._inference_config.execution == "whole_step"
        self.enable_model_fusions = self._inference_config.optimization_profile != "generic"
        self.validate_isolated_atoms = (
            not self._inference_config.handle_isolated_atoms
            or self.adapter.isolated_atom_policy() == "error"
        )
        self.candidate_skin = self._inference_config.capacity.candidate_skin
        self.runner = None
        self._stress_runner = None  # model_graph 且 log_stress：被日志记录各步的 runner（任务 "efs"）
        self.whole_step_runner = None
        self.whole_step_recaptures = 0
        self._whole_step_accumulated = {
            "launches": 0,
            "candidate_refreshes": 0,
            "fallback_windows": 0,
            "recovery_replays": 0,
            "max_edge_count": 0,
            "max_triplet_count": 0,
            "max_displacement": 0.0,
        }
        self.whole_step_capacity_history: list[tuple[int, int]] = []
        self.capacity_policy: JointCapacityPolicy | None = None
        self._tier_runners: dict[CapacityKey, WholeStepGraphRunner] = {}
        self._tier_lru: list[CapacityKey] = []
        self._tier_pool = None
        self._tier_demand_u: deque[int] = deque(maxlen=_TIER_HYSTERESIS_WINDOW)
        self._tier_demand_t: deque[int] = deque(maxlen=_TIER_HYSTERESIS_WINDOW)
        self._tier_switch_up = 0
        self._tier_switch_down = 0
        self._tier_captures = 0
        self._tier_evictions = 0
        self._tier_check_counter = 0
        self._tier_replay_counter = 0
        self._tier_last_up_at = -(10**18)
        self._tier_cost_per_triplet = 0.0
        self._tier_pool_resets = 0
        topology = self.adapter.topology_spec()
        self.atom_graph_cutoff = float(topology.cutoff)
        # 不含三元组的模型只读边（构建器"仅边"模式的图批次）。
        self._edges_only = topology.triplet_cutoff is None
        self.line_graph_cutoff = None if self._edges_only else float(topology.triplet_cutoff)
        # 该模型的整步构建器选项（MatRIS 没有）：float64 位置，以及对只需把边行按中心原子
        # 分组的模型，不再在每次构建时排序。
        self._fixed_builder_options = edges_only_builder_options(self.adapter) if self._edges_only else {}
        if self._edges_only and topology.max_neighbors is not None:
            # 各次构建列举截断半径内的每一对，并把其中最大的单原子边数折叠进这个
            # 设备侧最大值（不回读主存）；neighbor_cap_summary() 报告它。
            self._neighbor_count_max = torch.zeros(1, dtype=torch.int64, device=self.device)
            self._fixed_builder_options["max_neighbor_count"] = self._neighbor_count_max
        # 由引擎求导的线图模型读取带位置的图批次（位置即其叶子张量）：整步构建器会发布
        # 它们，而 eager 路径则直接视图化 MatRIS 的图。
        self._line_graph_batches = self._derivative is not None and not self._edges_only
        if self._line_graph_batches:
            self._fixed_builder_options["publish_positions"] = True
        self.graph_builder = TensorGraphBuilder(
            cell=self._model_cell,
            atomic_numbers=self.atomic_numbers,
            pbc=self.pbc,
            atom_graph_cutoff=self.atom_graph_cutoff,
            line_graph_cutoff=self.line_graph_cutoff,
            device=self.device,
            composition=self.composition,
            check_isolated_atoms=self.validate_isolated_atoms,
            **self._positions_dtype,
        )
        self._auto_reason = None  # execution="auto" 为何选了该模式，或为何离开 whole_step（CUDA OOM）
        self._auto_choice = None  # execution="auto" 在此处选定的模式
        self._engine_plan = None  # 另一个模型协商出的计划：(adapter, EnginePlanRecord)
        if negotiated(self.adapter):
            # 另一个模型：由其协商出的计划决定执行模式与前向的精度。
            plan = self._negotiate_plan()
            execution = plan.decision("execution")
            if self._execution_auto:
                self._auto_reason, self._auto_choice = execution.reason, execution.chosen
            self._inference_config = replace(self._inference_config, execution=execution.chosen,
                                             matmul_precision=plan.matmul_precision)
            self.whole_step_cuda_graph = execution.chosen == "whole_step"
        elif self._execution_auto:
            mode, self._auto_reason = self._auto_mode(ensemble)
            self._auto_choice = mode
            self._inference_config = replace(self._inference_config, execution=mode)
            self.whole_step_cuda_graph = mode == "whole_step"
        if self.whole_step_cuda_graph:
            try:
                self.enable_whole_step_cuda_graph(precapture_steps=precapture_steps)
            except torch.OutOfMemoryError as error:
                if not self._execution_auto:
                    raise
                self._whole_step_to_eager(error)
        elif self._inference_config.execution == "model_graph":
            failed = None
            try:
                self.enable_model_cuda_graph(precapture_steps=precapture_steps)
            except torch.OutOfMemoryError as error:
                # 另一个模型的 execution auto（实测上界，而非 K6 的）回退到 eager。
                if not (self._execution_auto and self._engine_plan is not None):
                    raise
                failed = str(error).splitlines()[0][:160]
            if failed is not None:  # 放在 except 块之外：其 traceback 会钉住图池
                self._drop_model_graph()
                self._auto_reason = f"model_graph ran out of CUDA memory ({failed}); eager"
                warnings.warn(self._auto_reason, RuntimeWarning, stacklevel=2)
        from fastmd.engine.comm import LocalCommunicator

        self.comm = LocalCommunicator()  # 输出按 ID 汇聚（ids = arange(N)）
        # 先建输出：被拒绝的续算不得打开（截断）轨迹。
        self.logger = None
        self.outputs = MDOutputs(self, output_dir, thermo_interval, xyz_interval, restart_interval,
                                 self.parameters["total_steps"], None if restart is None else restart.offsets,
                                 engine="native")
        try:
            self.logger = self._native_logger(trajectory, logfile, loginterval, append_trajectory, logger_ring)
        except BaseException:
            self.outputs.close_quietly()
            raise
        # 被丢弃的 driver（未调用 close()）仍会停止其日志器的写线程。
        self._finalizer = weakref.finalize(self, _close_quietly, self.logger, self.outputs)

    def _native_logger(self, trajectory, logfile, loginterval, append_trajectory, logger_ring):
        return AsyncGPUMDLogger(
            atoms_template=self.atoms_template,
            device=self.device,
            trajectory=trajectory,
            logfile=logfile,
            loginterval=loginterval,
            append_trajectory=append_trajectory,
            ring=logger_ring,
            **({"stress": True} if self.log_stress else {}),
            # float64 模型：帧中的力、晶胞与应力均为 float64
            **({"value_dtype": torch.float64} if self._float64 else {}),
            # nvt_nhc：记录 float64 状态与恒温器变量
            **(
                {
                    "state_dtype": torch.float64,
                    "extras": {
                        "nhc_eta": self.integrator.tchain,
                        "nhc_p_eta": self.integrator.tchain,
                        "nhc_conserved_energy": 1,
                    },
                }
                if isinstance(self.integrator, GPUNoseHooverChainNVT)
                else {}
            ),
        )

    def _seed_restart(self, data: RestartData, atoms: Atoms) -> None:
        """续算重启文件：其步数、缓存力/能量与恒温器状态（在任何捕获之前）。"""
        if len(data.ids) != self.n_atoms or not np.array_equal(
                np.asarray(data.numbers), atoms.get_atomic_numbers()):
            raise ValueError("GPUResidentMolecularDynamics: the restart file's atoms differ from the structure")
        # 只要任一侧是原生引擎：就不比较分解链的选项。
        changed = resume_mismatch(data.parameters, self.parameters, ignore=("scalar_sync", "ke2_update"))
        if changed:
            raise ValueError("GPUResidentMolecularDynamics: MD parameters differ from the restart file's "
                             f"(saved, requested): {changed}")
        forces = torch.as_tensor(np.asarray(data.forces, dtype=np.float32), device=self.device)
        energy = torch.as_tensor(np.asarray(data.energy, dtype=np.float32), device=self.device).reshape(())
        if self.stateful_integrator is not None:
            self.stateful_integrator.set_forces(forces, energy=energy.reshape(1))
            if data.nhc_state is not None:
                self.integrator.load_state_dict(data.nhc_state)
        self.state.forces, self.state.potential_energy = forces.reshape(self.n_atoms, 3), energy
        self.nsteps = int(data.step)

    @classmethod
    def from_restart(cls, path, *, model: torch.nn.Module | ModelAdapter | str = "matris_10m_oam",
                     model_path: str | None = None, **kwargs) -> "GPUResidentMolecularDynamics":
        """在单块 GPU 上从重启文件续算（一个兼容的单设备模拟）。

        结构取自文件（numbers、cell、pbc、masses、float64 的位置与动量）；MD 选项默认
        取文件中的 ``parameters``，此处给出的选项必须与文件一致，``total_steps`` 以及
        分解链的 ``scalar_sync``/``ke2_update`` 除外。恒温目标用保存的那个：有升温斜坡
        时斜坡从它继续（此处给出的 ``temperature`` 不会被使用），没有斜坡时，与之不同
        的 ``temperature`` 会被拒绝。其他关键字都是构造函数的（``config``、``trajectory``、
        ``output_dir`` 等）；``output_dir`` 续写其 md_pyrolysis 文件（截断到文件记录的
        偏移处）。
        """
        data = read_restart(path)
        atoms = Atoms(numbers=np.asarray(data.numbers), positions=np.asarray(data.positions, dtype=np.float64),
                      cell=np.asarray(data.cell, dtype=np.float64), pbc=np.asarray(data.pbc, dtype=bool))
        atoms.set_masses(np.asarray(data.masses, dtype=np.float64))
        atoms.set_momenta(np.asarray(data.momenta, dtype=np.float64))
        saved = data.parameters
        defaults = {"ensemble": saved["ensemble"], "timestep": saved["dt_fs"], "taut": saved["taut_fs"],
                    "tdamp": saved["tdamp_fs"], "tchain": saved["tchain"], "tloop": saved["tloop"],
                    "fix_com": saved["fix_com"], "total_steps": saved.get("total_steps"),
                    "ramp": None if saved.get("ramp") is None else HeatingRamp(**saved["ramp"])}
        if data.temperature_K is not None:
            defaults["temperature"] = data.temperature_K
        for key, value in defaults.items():
            kwargs.setdefault(key, value)
        return cls(atoms, model_path=model_path, model=model, restart=data, **kwargs)

    adapter = property(current_adapter)

    def config_summary(self) -> dict:
        """请求的/解析后的配置，以及观测到的执行状态。"""
        return config_summary(self)

    def plan_record(self, op_plan=None):
        """引擎计划记录（``fastmd.adapters.EnginePlanRecord``；``as_dict()``/``to_json()``）：
        每一项运行时决策（邻居表、拓扑复用、填充、kernel、执行方式、精度、重算、多 GPU）
        及其理由与证据，以及模型的指纹和精度等级。对 MatRIS，它记录此处做出的决策，
        但不改变任何决策。``op_plan``：要关联的运行所对应的 ``OpPlanRecorder``（或其快照）。"""
        from fastmd.adapters import entry_plan_record
        return entry_plan_record(self, op_plan=op_plan)

    @scoped_call
    def enable_model_cuda_graph(self, precapture_steps: int = 0) -> None:
        """从当前驻留 GPU 的 MD 状态启用仅模型重放。"""
        if self.device.type != "cuda":
            raise ValueError("model CUDA graph capture requires a CUDA device")
        if self.whole_step_runner is not None:
            raise ValueError("cannot enable model replay with a whole-step runner")
        if self.runner is not None:
            return
        capacity = self._inference_config.capacity
        self.runner = BucketedGraphRunner(
            self.adapter,
            task=self.force_task,
            enable_model_fusions=self.enable_model_fusions,
            u_step=capacity.u_step, t_step=capacity.t_step,
            n_dummy=capacity.n_dummy, min_pad_u=capacity.min_pad_u,
            warmup=capacity.warmup,
            config=self._inference_config,
        )
        self._inference_config = replace(self._inference_config, execution="model_graph")
        self.runner._inference_config = self._inference_config
        if self.log_stress:
            # 被日志记录各步的 runner：它有自己的图和池。两条捕获流在此背靠背创建：
            # torch 池中相邻分配的流永不重叠，因此一个 runner 释放池时，不会释放另一个
            # runner 的图正在使用的 cuBLAS 工作区。
            self._stress_runner = BucketedGraphRunner(
                self.adapter, task=self.force_task + "s", enable_model_fusions=self.enable_model_fusions,
                u_step=capacity.u_step, t_step=capacity.t_step, n_dummy=capacity.n_dummy,
                min_pad_u=capacity.min_pad_u, warmup=capacity.warmup, config=self._inference_config)
            self._stress_runner._inference_config = self._inference_config
            for runner in (self.runner, self._stress_runner):
                runner._capture_stream = torch.cuda.Stream()
        self.precapture(steps=precapture_steps, proactive=True)

    @scoped_call
    def enable_whole_step_cuda_graph(self, precapture_steps: int = 0) -> None:
        """从当前驻留 GPU 的 MD 状态捕获整步路径。"""
        if self.device.type != "cuda":
            raise ValueError("whole-step CUDA graph capture requires a CUDA device")
        if self.whole_step_runner is not None:
            return
        if self.runner is not None:
            raise ValueError("cannot replace an active bucketed CUDA graph runner")

        self.whole_step_cuda_graph = True
        sample_graph = self.graph_builder.build(self.state.positions)
        capacity = self._inference_config.capacity
        self.capacity_policy = JointCapacityPolicy(
            u_step=capacity.u_step, t_step=capacity.t_step,
            min_pad_u=capacity.min_pad_u, min_pad_t=capacity.min_pad_t,
            triplets=not self._edges_only,
        )
        if self._edges_only:
            u_demand, t_demand = sample_graph.edge_index.shape[0] // 2, 0
        else:
            u_demand = sample_graph.undirected2directed.shape[0]
            t_demand = sample_graph.line_graph.shape[0]
        if _CAPACITY_THERMAL_FACTOR != 1.0:
            t_demand = int(round(t_demand * _CAPACITY_THERMAL_FACTOR))
        # 大系统的首次捕获本身已带整步余量（_whole_step_headroom）：否则起始结构的热
        # 涨落会在最初若干步内就把它增大（重捕获）（300 K 下 10,752 个原子的 RDX：
        # 23 步内两次）。声明了热放大因子时，系统越大保留的余量越多。
        u_factor, t_factor = self._capture_factors(first=True)
        initial_capacity = self.capacity_policy.start(
            held_demand(u_demand, self._whole_step_headroom(u_demand, capacity.u_step), u_factor),
            held_demand(t_demand, self._whole_step_headroom(t_demand, capacity.t_step), t_factor))
        self._whole_u_capacity = initial_capacity.u_capacity
        self._whole_t_capacity = initial_capacity.t_capacity
        self.whole_step_capacity_history.append(
            (self._whole_u_capacity, self._whole_t_capacity)
        )
        if _WHOLE_STEP_TIER_CACHE and self._tier_pool is None:
            self._tier_pool = torch.cuda.graph_pool_handle()
        while True:
            try:
                self.whole_step_runner = self._make_whole_step_runner(
                    positions=self.state.positions,
                    momenta=self.state.momenta,
                    forces=self.state.forces,
                )
                break
            except FixedCapacityOverflow as overflow:
                # 尺寸图来自动态构建器；如果同一状态的固定容量构建放不下
                # （例如有一对恰好落在截断半径上），就在首次捕获之前先增长容量，
                # 而不是带着替代拓扑勉强运行。
                current = CapacityKey(self._whole_u_capacity, self._whole_t_capacity)
                grown = self.capacity_policy.grow(
                    current, (overflow.edge_count + 1) // 2, overflow.triplet_count
                )
                if grown == current:
                    raise
                self._whole_u_capacity = grown.u_capacity
                self._whole_t_capacity = grown.t_capacity
                self.whole_step_capacity_history.append(
                    (self._whole_u_capacity, self._whole_t_capacity)
                )
        initial_capacity = CapacityKey(self._whole_u_capacity, self._whole_t_capacity)
        self._inference_config = replace(self._inference_config, execution="whole_step")
        self.whole_step_runner._inference_config = self._inference_config
        if _WHOLE_STEP_TIER_CACHE:
            self._tier_runners[initial_capacity] = self.whole_step_runner
            if initial_capacity in self._tier_lru:
                self._tier_lru.remove(initial_capacity)
            self._tier_lru.append(initial_capacity)
        self._sync_whole_state()
        if self.log_stress:
            # 当前状态的应力（runner 的初始评估值），复制一份：仅记录输出的 runner 在
            # 预捕获重放时会覆盖 runner 的缓冲，而首个帧还要用到它。
            self._stress_at = (self.nsteps, self.whole_step_runner.stress.clone())
        if precapture_steps <= 0:
            return

        initial = (
            self.state.positions.clone(),
            self.state.momenta.clone(),
            self.state.forces.clone(),
            self.state.potential_energy.clone(),
        )
        integrator_initial = (
            self.stateful_integrator.snapshot()
            if self.stateful_integrator is not None
            else None
        )
        try:
            for _ in range(int(precapture_steps)):
                self._replay_whole_step()
        except BaseException:
            # 失败（例如 execution auto 随后会以 eager 继续的 CUDA OOM）留下的是
            # 输入状态，而非试探过程的状态。
            if integrator_initial is not None:
                self.stateful_integrator.load_snapshot(integrator_initial)
            if self.whole_step_runner is not None:
                self.whole_step_runner.reset(positions=initial[0], momenta=initial[1], forces=initial[2],
                                             potential_energy=initial[3])
            else:
                self.state = GPUMDState(positions=initial[0], momenta=initial[1], forces=initial[2],
                                        potential_energy=initial[3])
            raise
        if integrator_initial is not None:
            self.stateful_integrator.load_snapshot(integrator_initial)
        self.whole_step_runner.reset(
            positions=initial[0],
            momenta=initial[1],
            forces=initial[2],
            potential_energy=initial[3],
        )
        self._sync_whole_state()
        self.capacity_policy.reset_observations()
        # 预捕获轨迹已被回滚；其需求采样也不得作为生产滞回窗口的初始数据。
        self._tier_demand_u.clear()
        self._tier_demand_t.clear()
        self._tier_check_counter = 0

    @scoped_call
    def _make_whole_step_runner(
        self,
        *,
        positions: Tensor,
        momenta: Tensor,
        forces: Tensor | None = None,
        recapture: bool = False,
    ) -> WholeStepGraphRunner:
        fixed_builder = FixedCapacityGraphBuilder(
            cell=self._model_cell,
            atomic_numbers=self.atomic_numbers,
            pbc=self.pbc,
            u_capacity=self._whole_u_capacity,
            t_capacity=self._whole_t_capacity,
            atom_graph_cutoff=self.atom_graph_cutoff,
            line_graph_cutoff=self.line_graph_cutoff,
            candidate_cutoff=self.atom_graph_cutoff + self.candidate_skin,
            device=self.device,
            composition=self.composition,
            n_dummy=self._inference_config.capacity.n_dummy,
            padding=self.adapter.padding_rule(),
            prepare=self.adapter.prepare,
            **self._fixed_builder_options,
        )
        return WholeStepGraphRunner(
            model=self.adapter,
            builder=fixed_builder,
            integrator=self.integrator,
            positions=positions,
            momenta=momenta,
            forces=forces,
            task=self.force_task,
            steps_per_launch=self.steps_per_launch,
            step_targets=self._step_targets(),
            enable_model_fusions=self.enable_model_fusions,
            graph_pool=self._tier_pool,
            validate_isolated_atoms=self.validate_isolated_atoms,
            warmup=self._inference_config.capacity.warmup,
            config=self._inference_config,
            recapture=recapture,
            **({"record_stress": True, "record_every_window": self._stress_every_window} if self.log_stress else {}),
        )

    def _capture_factors(self, first: bool = False) -> tuple[float, float]:
        """模型声明的（pair, triplet）热放大因子（capacity_policy.thermal_factors、held_demand）；
        首次捕获时，若 MATRIS_CAPACITY_THERMAL_FACTOR 被设为 1 以外的值，则改用它来缩放
        三元组需求。"""
        u_factor, t_factor = self._thermal_factors
        return u_factor, 1.0 if first and _CAPACITY_THERMAL_FACTOR != 1.0 else t_factor

    def _whole_step_headroom(self, capacity: int, step: int) -> int:
        """整步捕获在其需求之上的余量：按 CapturePolicy 的增长比例折算为整数个整步，不足 128 步时为零。
        与 model-graph 的分桶不同，这里没有"至少一步"的下限：小系统的填充步在每个 MD 步上的
        代价高于它偶发的重捕获（GB200、ABBA：RDX 1,344 原子 +1%，Si 1,000 每步 +2%），
        而大系统的涨落否则会每隔几步就重捕获它。"""
        from fastmd.engine.capacity_policy import CapturePolicy
        fraction = CapturePolicy.from_config(self._inference_config.capacity).growth_headroom
        return int(capacity * fraction) // step * step

    def _step_targets(self) -> "_WindowTargets | None":
        """多步窗口（nvt、nvt_nhc）的逐步目标表，由该 MD 的所有 runner 共享。

        以当前目标创建；重捕获（窗口内增长）保留该窗口的各行。"""
        if self.steps_per_launch == 1 or self.temperature_target is None:
            return None
        if self._window_targets is None:
            self._window_targets = _WindowTargets(self.integrator, self.steps_per_launch, self.device)
            self._window_targets.fill([self.temperature_target] * self.steps_per_launch)
        return self._window_targets

    def _set_window_targets(self, start: int) -> None:
        """自步 ``start`` 起的整步窗口之前：设定其恒温目标（多步窗口用目标表，否则用斜坡的设定点）。"""
        if self._window_targets is not None:
            self._load_window_targets(start)
        elif self.ramp is not None:
            setpoint = self.ramp.setpoint(start)
            if setpoint is not None:
                self.set_temperature(setpoint)

    def _load_window_targets(self, start: int) -> None:
        """多步窗口之前：把每一步的目标（斜坡的设定点，否则沿用当前目标）写入目标表；
        积分器在主存上的目标变为该窗口的最后一个（图在装载该值时结束）。"""
        targets, target = [], self.temperature_target
        for k in range(self.steps_per_launch):
            setpoint = None if self.ramp is None else self.ramp.setpoint(start + k)
            target = target if setpoint is None else setpoint
            targets.append(target)
        self._window_targets.fill(targets)
        if targets[-1] != self.temperature_target:
            self.set_temperature(targets[-1])

    def _sync_whole_state(self) -> None:
        assert self.whole_step_runner is not None
        whole_state = self.whole_step_runner.state
        self.state = GPUMDState(
            positions=whole_state.positions,
            momenta=whole_state.momenta,
            forces=whole_state.forces,
            potential_energy=whole_state.potential_energy[0],
        )

    def set_activation_checkpoint(self, enabled: bool | None) -> None:
        """在捕获之前更新推理检查点设置，而不重新加载权重。"""
        if enabled is not None and not isinstance(enabled, bool):
            raise TypeError("enabled must be bool or None")
        captured = self.whole_step_runner is not None or any(
            runner is not None and runner.captures > 0 for runner in (self.runner, self._stress_runner)
        )
        if captured:
            raise ValueError("Changing checkpoint policy does not change already captured CUDA graphs; create a new instance with the desired config")
        if enabled is not False and self._inference_config.saved_tensor_recompute in ("on", "deep"):
            raise ValueError(f"saved_tensor_recompute={self._inference_config.saved_tensor_recompute!r} "
                             "excludes checkpoint: use checkpoint off")
        apply_checkpoint(self.model, enabled)
        self._inference_config = replace(self._inference_config, checkpoint_enabled=enabled)
        for runner in (self.runner, self._stress_runner):
            if runner is not None:
                runner._inference_config = self._inference_config

    def _clone_state(self) -> tuple[GPUMDState, int, object, float | None]:
        return (
            GPUMDState(
                positions=self.state.positions.clone(),
                momenta=self.state.momenta.clone(),
                forces=None if self.state.forces is None else self.state.forces.clone(),
                potential_energy=(
                    None
                    if self.state.potential_energy is None
                    else self.state.potential_energy.clone()
                ),
            ),
            self.nsteps,
            (
                self.stateful_integrator.snapshot()
                if self.stateful_integrator is not None
                else None
            ),
            self.temperature_target,
        )

    def _restore_dynamic_state(self, checkpoint: tuple[GPUMDState, int, object, float | None]) -> None:
        state, nsteps, integrator_state, target = checkpoint
        if integrator_state is not None:
            self.stateful_integrator.load_snapshot(integrator_state)
        if target is not None and target != self.temperature_target:
            self.set_temperature(target)
        self.state = GPUMDState(
            positions=state.positions.clone(),
            momenta=state.momenta.clone(),
            forces=None if state.forces is None else state.forces.clone(),
            potential_energy=(
                None
                if state.potential_energy is None
                else state.potential_energy.clone()
            ),
        )
        self.nsteps = int(nsteps)

    def _timed_trial(self, steps: int) -> list[float]:
        samples_ms = []
        torch.cuda.synchronize(self.device)
        for _ in range(steps):
            started = time.perf_counter()
            self.step()
            torch.cuda.synchronize(self.device)
            samples_ms.append((time.perf_counter() - started) * 1.0e3)
        return samples_ms

    @scoped_call
    def select_whole_step_cuda_graph(
        self,
        *,
        warmup_steps: int = 5,
        min_speedup: float = 1.01,
        baseline: str = "eager",
    ) -> dict[str, object]:
        """在状态匹配的前提下，在动态执行与整步重放之间做选择。``baseline`` 为
        "model_graph" 时改为计时 model-graph 重放而非 eager，并在 whole_step 未快出 ``min_speedup``
        时保留它（必要时重捕获）（此时 "dynamic" 字段存的是它的采样）。"""
        if warmup_steps <= 0:
            raise ValueError("warmup_steps must be positive")
        if min_speedup < 1.0:
            raise ValueError("min_speedup must be at least 1.0")
        if baseline not in ("eager", "model_graph"):
            raise ValueError("baseline must be 'eager' or 'model_graph'")
        if self.whole_step_runner is not None or self.runner is not None:
            raise ValueError("execution-path selection requires uncaptured GPU MD")
        if self.logger.enabled:
            raise ValueError("execution-path selection requires logging to be disabled")

        self._ensure_forces()
        initial = self._clone_state()
        if baseline == "model_graph":
            self.enable_model_cuda_graph()
        dynamic_samples = self._timed_trial(warmup_steps)
        dynamic_final = self._clone_state()
        if baseline == "model_graph":
            self._drop_model_graph()

        self._restore_dynamic_state(initial)
        self.enable_whole_step_cuda_graph()
        graph_samples = self._timed_trial(warmup_steps)
        graph_trial_stats = self.whole_step_stats()
        dynamic_median = float(np.median(dynamic_samples))
        graph_median = float(np.median(graph_samples))
        graph_speedup = dynamic_median / graph_median
        selected_path = "whole_step_cuda_graph"
        if graph_speedup < min_speedup:
            self._drop_whole_step()
            self._restore_dynamic_state(dynamic_final)
            selected_path = "dynamic_gpu"
            if baseline == "model_graph":
                self.enable_model_cuda_graph()
                selected_path = "model_graph"

        return {
            "baseline": baseline,
            "warmup_steps": warmup_steps,
            "min_speedup": min_speedup,
            "dynamic_samples_ms": dynamic_samples,
            "graph_samples_ms": graph_samples,
            "dynamic_median_ms": dynamic_median,
            "graph_median_ms": graph_median,
            "graph_speedup": graph_speedup,
            "selected_path": selected_path,
            "graph_trial_stats": graph_trial_stats,
        }

    def _drop_whole_step(self) -> None:
        """释放整步 runner（图与池）：回到 eager。层级记账也一并清掉：runner 注册在层级
        缓存中，否则会钉住其图与工作区，并在之后重新启用时留下重复的 LRU 条目。"""
        runner = self.whole_step_runner
        self.whole_step_runner = None
        self.whole_step_cuda_graph = False
        self._inference_config = replace(self._inference_config, execution="eager")
        self.capacity_policy = None
        self._tier_runners.clear()
        self._tier_lru.clear()
        self._tier_pool = None
        self._tier_demand_u.clear()
        self._tier_demand_t.clear()
        self._tier_check_counter = 0
        del runner
        gc.collect()
        torch.cuda.empty_cache()

    def _negotiate_plan(self):
        """另一个模型的计划（``fastmd.adapters.negotiate``），在构造时生成并留给 ``plan_record()`` 使用。
        其精度自此后生效（除非要求 TF32，否则为 IEEE FP32）。在 execution auto 下，运行时可能捕获
        （``can_capture``）的、只读边的模型，或由引擎求导的线图模型，会在该精度下得到一份基于其自身
        评估实测的内存模型（K6 没有为它校准），容量取两条图路径首次捕获中较大者（含三元组时：
        最大的边容量与三元组容量），并与 model_graph 做整步试验（``_whole_step_trial``，它留下初始
        状态且不留下任何图）；带 ``log_stress`` 时 model_graph 的上界涵盖其两个 runner 的池
        （只有放得下时才做该试验）。模型允许时，显式给出的执行方式会被保留。"""
        from fastmd.adapters.memory import MeasuredMemoryModel
        from fastmd.adapters.negotiate import can_capture
        from fastmd.adapters.negotiate import negotiate
        from fastmd.adapters.negotiate import renegotiate_execution
        from fastmd.graph.fixed_capacity_builder import _fixed_builder_available
        from fastmd.execution._memory_probe import edges_only_memory_runs
        from fastmd.execution._memory_probe import measured_memory
        config = self._inference_config
        # 记录的是请求的配置，而不是 configure_entrypoint 把 auto 解析成的模式。
        requested = replace(config, execution="auto") if self._execution_auto else config
        pbc = tuple(bool(axis) for axis in self.pbc.tolist())
        # model_graph 且 log_stress 时持有两个 runner 的图池（被日志记录各步的池与普通池并列）。
        pools = 2 if self.log_stress else 1
        plan = negotiate(self.adapter, requested, entry="gpu_md", device=self.device, pbc=pbc,
                         model_graph_pools=pools)
        self._inference_config = replace(config, matmul_precision=plan.matmul_precision)
        # （configure_entrypoint 在无 CUDA 或开启检查点时会把 auto 解析为 eager。）
        if (self._execution_auto and config.execution != "eager" and self._edges_only and _fixed_builder_available
                and can_capture(self.adapter)):
            capacity = config.capacity
            with self._inference_config.scope():
                u_demand = int(self.graph_builder.build(self.state.positions).edge_index.shape[0]) // 2
                u_factor, _ = self._capture_factors(first=True)
                policy = JointCapacityPolicy(u_step=capacity.u_step, t_step=capacity.t_step,
                                             min_pad_u=capacity.min_pad_u, triplets=False)
                # whole_step 的首次捕获，或 model_graph 预捕获的上包络（比其分桶高一步）。
                target = 2 * max(policy.key_for(held_demand(u_demand, self._whole_step_headroom(
                                                    u_demand, capacity.u_step), u_factor), 0).u_capacity,
                                 policy.key_for(held_demand(u_demand, 0, u_factor), 0).u_capacity + capacity.u_step)
                runs = edges_only_memory_runs(
                    self.adapter, cell=self.cell, atomic_numbers=self.atomic_numbers, pbc=self.pbc,
                    positions=self.state.positions, n_real=self.n_atoms, device=self.device,
                    task=self.force_task + ("s" if self.log_stress else ""), candidate_skin=self.candidate_skin,
                    n_dummy=capacity.n_dummy)
                memory = measured_memory(MeasuredMemoryModel, runs, target, self.device)
                plan = renegotiate_execution(plan, self.adapter, requested, entry="gpu_md", device=self.device,
                                             pbc=pbc, capacity={"edges": target}, memory=memory,
                                             whole_step_trial=self._whole_step_trial, model_graph_pools=pools)
        elif (self._execution_auto and config.execution != "eager" and self._line_graph_batches
                and _fixed_builder_available and can_capture(self.adapter)):
            with self._inference_config.scope():
                target, runs = self._line_graph_memory_runs()
                memory = measured_memory(MeasuredMemoryModel, runs, target["edges"], self.device, target["triplets"])
                plan = renegotiate_execution(plan, self.adapter, requested, entry="gpu_md", device=self.device,
                                             pbc=pbc, capacity=target, memory=memory,
                                             whole_step_trial=self._whole_step_trial, model_graph_pools=pools)
        execution = plan.decision("execution")
        if not self._execution_auto and execution.chosen != config.execution:
            warnings.warn(f"GPUResidentMolecularDynamics: execution={config.execution!r} for model "
                          f"{self.adapter.name!r}: {execution.reason}", ConfigurationWarning, stacklevel=4)
        self._engine_plan = (self.adapter, plan)
        return plan

    def _line_graph_memory_runs(self):
        """execution auto 为引擎求导的线图模型所测量的容量（whole_step 首次捕获与 model_graph
        预捕获包络中较大的边容量与三元组容量，各自比其分桶高一步）以及探测运行的配置。"""
        from fastmd.engine.capacity_policy import tier
        from fastmd.execution._memory_probe import line_graph_memory_runs
        capacity = self._inference_config.capacity
        graph = self.graph_builder.build(self.state.positions)
        u_demand, t_demand = int(graph.undirected2directed.shape[0]), int(graph.line_graph.shape[0])
        if _CAPACITY_THERMAL_FACTOR != 1.0:
            t_demand = int(round(t_demand * _CAPACITY_THERMAL_FACTOR))
        u_factor, t_factor = self._capture_factors(first=True)
        policy = JointCapacityPolicy(u_step=capacity.u_step, t_step=capacity.t_step, min_pad_u=capacity.min_pad_u,
                                     min_pad_t=capacity.min_pad_t, triplets=True)
        first = policy.start(held_demand(u_demand, self._whole_step_headroom(u_demand, capacity.u_step), u_factor),
                             held_demand(t_demand, self._whole_step_headroom(t_demand, capacity.t_step), t_factor))
        target = {"edges": 2 * max(first.u_capacity, tier(held_demand(u_demand, 0, u_factor), capacity.u_step,
                                                          capacity.min_pad_u) + capacity.u_step),
                  "triplets": max(first.t_capacity, tier(held_demand(t_demand, 0, t_factor), capacity.t_step, 0)
                                  + capacity.t_step)}
        runs = line_graph_memory_runs(
            self.adapter, cell=self._model_cell, atomic_numbers=self.atomic_numbers, pbc=self.pbc,
            positions=self.state.positions, n_real=self.n_atoms, device=self.device,
            task=self.force_task + ("s" if self.log_stress else ""), candidate_skin=self.candidate_skin,
            n_dummy=capacity.n_dummy)
        return target, runs

    # 整步试验除状态之外还会改变的内容（试验后恢复）。
    _TRIAL_KEPT = ("whole_step_capacity_history", "whole_step_recaptures", "_whole_step_accumulated", "_tier_switch_up",
                   "_tier_switch_down", "_tier_captures", "_tier_evictions", "_tier_replay_counter", "_tier_last_up_at",
                   "_tier_cost_per_triplet", "_tier_pool_resets", "_stress_at", "_evaluated_stress", "_window_targets")

    def _whole_step_trial(self, windows: int = 5) -> float:
        """execution auto 针对 MatRIS 以外的模型所做的整步试验：以 model_graph 跑一个
        ``steps_per_launch`` 窗口的中位时间除以 whole_step 的，每个 ``windows`` 窗口都从当前状态
        出发，且在 :meth:`step` 会计算应力的每个窗口上都计算应力（``log_stress`` 下每个窗口都记录）。
        两个 runner 都不保留；状态（及其力：来自这次 eager 评估）与整步记账都被恢复，且不记录也不
        计入任何一步。CUDA OOM 会使试验失败（NaN：即 model_graph，其自身的捕获随后回退到 eager）。"""
        window, stress = self.steps_per_launch, self._stress_every_window

        def model_graph_window() -> None:
            for k in range(window):
                self._dynamic_step(stress=stress and k == window - 1)

        missing = object()
        self._ensure_forces()
        initial = self._clone_state()
        kept = {name: getattr(self, name, missing) for name in self._TRIAL_KEPT}
        kept = {name: copy.copy(value) if isinstance(value, (list, dict, deque)) else value
                for name, value in kept.items()}
        try:
            self.enable_model_cuda_graph()
            baseline = self._trial_times(windows, model_graph_window)
            self._drop_model_graph()
            self._restore_dynamic_state(initial)
            self.enable_whole_step_cuda_graph()
            speedup = float(np.median(baseline) / np.median(
                self._trial_times(windows, lambda: self._replay_whole_step(record=stress))))
        except torch.OutOfMemoryError:
            speedup = float("nan")
        self._drop_model_graph()
        self._drop_whole_step()
        for name, value in kept.items():
            if value is missing:
                self.__dict__.pop(name, None)
            else:
                setattr(self, name, value)
        self._restore_dynamic_state(initial)
        return speedup

    def _trial_times(self, steps: int, step) -> list[float]:
        """对 ``step`` 的 ``steps`` 次调用各同步一次所测的墙钟时间（ms）。"""
        times = []
        torch.cuda.synchronize(self.device)
        for _ in range(steps):
            started = time.perf_counter()
            step()
            torch.cuda.synchronize(self.device)
            times.append((time.perf_counter() - started) * 1e3)
        return times

    def _drop_model_graph(self) -> None:
        """释放 model-graph 的 runner（图与池）：回到 eager。"""
        for runner in (self.runner, self._stress_runner):
            if runner is not None and runner.cache:
                runner._release_pool()
        self.runner = self._stress_runner = None
        self._inference_config = replace(self._inference_config, execution="eager")
        gc.collect()
        torch.cuda.empty_cache()

    def _accumulate_whole_step_stats(self, runner: WholeStepGraphRunner) -> None:
        old_stats = runner.stats()
        for name in (
            "launches",
            "candidate_refreshes",
            "fallback_windows",
            "recovery_replays",
        ):
            self._whole_step_accumulated[name] += old_stats[name]
        for name in ("max_edge_count", "max_triplet_count", "max_displacement"):
            self._whole_step_accumulated[name] = max(
                self._whole_step_accumulated[name], old_stats[name]
            )

    def _tier_capture_estimate_bytes(self, key: CapacityKey) -> int:
        """为捕获某层级所做的保守独立体积估算。"""
        if self._tier_cost_per_triplet <= 0.0:
            return 0
        return int(
            self._tier_cost_per_triplet * key.t_capacity * _TIER_COST_MARGIN
        )

    @scoped_call
    def reset_whole_step_graph_pool(self) -> None:
        """整池重置：唯一真正释放显存的手段。

        共享池中的驱逐只能复用（删除一幅图是把它的块还给池，而不是还给设备），
        所以真正回收图显存需要丢弃共享该池的每一个 runner、清空缓存，并把当前
        层级重新捕获到全新的池中。预期的触发时机：层级捕获之前的预算压力、协议
        阶段边界（例如各退火段之间），以及切换到关闭检查点的重放之前。若重捕获
        失败，gpu_md.state 会从快照恢复，异常照常抛出，此时没有整步 runner 处于
        活动状态；调用方可以回退到动态路径。
        """
        if self.whole_step_runner is None:
            return
        state = self.whole_step_runner.state
        snapshot = (
            state.positions.clone(),
            state.momenta.clone(),
            state.forces.clone(),
            state.potential_energy.clone(),
        )
        self._accumulate_whole_step_stats(self.whole_step_runner)
        self.whole_step_runner = None
        self._tier_runners.clear()
        self._tier_lru.clear()
        gc.collect()
        torch.cuda.empty_cache()
        self._tier_pool = (
            torch.cuda.graph_pool_handle() if _WHOLE_STEP_TIER_CACHE else None
        )
        self._tier_pool_resets += 1
        key = CapacityKey(self._whole_u_capacity, self._whole_t_capacity)
        try:
            runner = self._make_whole_step_runner(
                positions=snapshot[0],
                momenta=snapshot[1],
                forces=snapshot[2],
                recapture=True,
            )
        except BaseException:
            self.state = GPUMDState(
                positions=snapshot[0],
                momenta=snapshot[1],
                forces=snapshot[2],
                potential_energy=snapshot[3][0],
            )
            raise
        self.whole_step_runner = runner
        if _WHOLE_STEP_TIER_CACHE:
            self._tier_runners[key] = runner
            self._tier_lru.append(key)
        self._sync_whole_state()

    def _switch_whole_step_tier(self, key: CapacityKey) -> None:
        """切换当前的整步层级，首次访问时先捕获它。

        层级切换只发生在事务之间：调用方持有已提交（或已恢复）的状态，因此把它
        搬进另一层级的持久缓冲，正是预捕获之后那条路径本来就依赖的重置模式。
        各缓存层级互斥地重放，并共享同一个图显存池。
        """
        assert self.whole_step_runner is not None
        current = CapacityKey(self._whole_u_capacity, self._whole_t_capacity)
        if key == current:
            return
        old_runner = self.whole_step_runner
        old_state = old_runner.state
        # 把所有可能失败的操作（捕获可能 OOM，候选断言可能抛出）都放在
        # 提交任何记账之前执行，这样异常发生时旧层级仍完整有效且自洽。
        cached = self._tier_runners.get(key)
        created = cached is None
        if created:
            # 先驱逐再捕获：池的驱逐只是复用（删除一幅图只把它的块还给共享池，
            # 而不是还给设备），因此只有在驱逐先发生的前提下，新的捕获才能用到
            # 那些被释放的块 —— 反过来则会额外长出一整个层级，并让被驱逐的块悬
            # 置无用。若随后的捕获失败而丢失一个缓存层级，那是可以接受的：活动的
            # runner 与所有记账仍然自洽。
            while len(self._tier_runners) >= _WHOLE_STEP_MAX_TIERS:
                evict_key = next(
                    (k for k in self._tier_lru if k != current), None
                )
                if evict_key is None:
                    break
                self._tier_lru.remove(evict_key)
                evicted = self._tier_runners.pop(evict_key)
                del evicted
                self._tier_evictions += 1
                gc.collect()
                torch.cuda.empty_cache()
            # 预算保护：问设备，而不是查账本。若空闲显存不足以覆盖新层级的
            # 保守估算，就在捕获之前先触发池重置阀（它还会重新注册活动层级，
            # 并刷新 old_state 所依托的 runner）。
            estimate = self._tier_capture_estimate_bytes(key)
            floor_bytes = int(_TIER_MIN_FREE_GIB * (1 << 30))
            if estimate:
                free, _ = torch.cuda.mem_get_info()
                if free < estimate + floor_bytes:
                    self.reset_whole_step_graph_pool()
                    old_runner = self.whole_step_runner
                    old_state = old_runner.state
            self._whole_u_capacity = key.u_capacity
            self._whole_t_capacity = key.t_capacity
            free_before, _ = torch.cuda.mem_get_info()
            try:
                cached = self._make_whole_step_runner(
                    positions=old_state.positions,
                    momenta=old_state.momenta,
                    forces=old_state.forces,
                    recapture=True,
                )
            except BaseException:
                self._whole_u_capacity = current.u_capacity
                self._whole_t_capacity = current.t_capacity
                raise
            free_after, _ = torch.cuda.mem_get_info()
            consumed = max(0, free_before - free_after)
            if key.t_capacity > 0 and consumed > 0:
                self._tier_cost_per_triplet = max(
                    self._tier_cost_per_triplet,
                    consumed / key.t_capacity,
                )
            self._tier_runners[key] = cached
        else:
            cached.reset(
                positions=old_state.positions,
                momenta=old_state.momenta,
                forces=old_state.forces,
                potential_energy=old_state.potential_energy,
                reset_counters=True,
            )
            cached.builder.assert_candidate_capacity()
            self._whole_u_capacity = key.u_capacity
            self._whole_t_capacity = key.t_capacity
        self._accumulate_whole_step_stats(old_runner)
        self.whole_step_capacity_history.append(
            (key.u_capacity, key.t_capacity)
        )
        if created:
            self.whole_step_recaptures += 1
            self._tier_captures += 1
        self.whole_step_runner = cached
        if key in self._tier_lru:
            self._tier_lru.remove(key)
        self._tier_lru.append(key)
        while len(self._tier_runners) > _WHOLE_STEP_MAX_TIERS:
            evict_key = next((k for k in self._tier_lru if k != key), None)
            if evict_key is None:
                break
            self._tier_lru.remove(evict_key)
            evicted = self._tier_runners.pop(evict_key)
            del evicted
            self._tier_evictions += 1
            gc.collect()
        self._tier_demand_u.clear()
        self._tier_demand_t.clear()
        self._sync_whole_state()

    def _maybe_switch_down_tier(self) -> None:
        """需求稳定回落后，收缩到更小的层级。

        滞回：窗口必须已满，按桶取整的 p95 加上按 sigma 缩放的余量必须能选中一个
        严格更小的层级，且窗口最大值在最小填充下仍能放进该层级。每次切换都会清空
        窗口，因此相邻两次切换至少相隔一整个窗口。
        """
        maxlen = self._tier_demand_t.maxlen
        if not maxlen or len(self._tier_demand_t) < maxlen:
            return
        if self._tier_replay_counter - self._tier_last_up_at < _TIER_DOWN_COOLDOWN:
            return
        assert self.capacity_policy is not None
        u_values = sorted(self._tier_demand_u)
        t_values = sorted(self._tier_demand_t)
        index = int(0.95 * (len(u_values) - 1))
        mean_u = sum(u_values) / len(u_values)
        mean_t = sum(t_values) / len(t_values)
        std_u = (sum((v - mean_u) ** 2 for v in u_values) / len(u_values)) ** 0.5
        std_t = (sum((v - mean_t) ** 2 for v in t_values) / len(t_values)) ** 0.5
        # 只加 sigma 余量；key_for 自身已经保证 min_pad 的余量，若在这里再折算
        # min_pad 就会重复计算填充，还可能把候选层级向上取整到当前层级之上，
        # 从而使所有收缩都被阻止。
        margin_u = int(_TIER_HYSTERESIS_SIGMA * std_u)
        margin_t = int(_TIER_HYSTERESIS_SIGMA * std_t)
        candidate = self.capacity_policy.key_for(
            u_values[index] + margin_u,
            t_values[index] + margin_t,
        )
        current = CapacityKey(self._whole_u_capacity, self._whole_t_capacity)
        if candidate == current:
            return
        if (
            candidate.u_capacity > current.u_capacity
            or candidate.t_capacity > current.t_capacity
        ):
            return
        # 固定容量构建器至少需要一个填充用的无向对（u == u_capacity 即视为溢出），
        # 即使 min_pad_u == 0 也是如此。
        if (
            candidate.u_capacity
            < u_values[-1] + max(self.capacity_policy.min_pad_u, 1)
            or candidate.t_capacity < t_values[-1] + self.capacity_policy.min_pad_t
        ):
            return
        self._tier_switch_down += 1
        self._switch_whole_step_tier(candidate)

    def _grow_whole_step_runner(self, overflow: FixedCapacityOverflow) -> None:
        assert self.whole_step_runner is not None
        assert self.capacity_policy is not None
        old_runner = self.whole_step_runner
        old_state = old_runner.state
        if not _WHOLE_STEP_TIER_CACHE:
            # 层级缓存出现之前的顺序：统计在下方"无法增长则重新抛出"之前累加
            # （默认路径的行为完全一致）。
            self._accumulate_whole_step_stats(old_runner)
        required_u = (overflow.edge_count + 1) // 2
        self.capacity_policy.record_overflow(required_u, overflow.triplet_count)
        # 增长的维度会获得整步余量：否则大系统预热时，每个增长步每隔几步就要
        # 重捕获一次（10,752 个原子的 RDX：300 步内 6 次），此外还要乘上声明的热放大因子。
        needed = self.capacity_policy.key_for(required_u, overflow.triplet_count)
        u_step, t_step = self.capacity_policy.u_step, self.capacity_policy.t_step
        u_factor, t_factor = self._capture_factors()
        grown = self.capacity_policy.grow(
            CapacityKey(self._whole_u_capacity, self._whole_t_capacity),
            held_demand(required_u, self._whole_step_headroom(needed.u_capacity, u_step), u_factor)
            if needed.u_capacity > self._whole_u_capacity else required_u,
            held_demand(overflow.triplet_count, self._whole_step_headroom(needed.t_capacity, t_step), t_factor)
            if needed.t_capacity > self._whole_t_capacity else overflow.triplet_count,
        )
        if (
            grown.u_capacity <= self._whole_u_capacity
            and grown.t_capacity <= self._whole_t_capacity
        ):
            raise overflow
        if _WHOLE_STEP_TIER_CACHE:
            self._tier_switch_up += 1
            self._tier_last_up_at = self._tier_replay_counter
            self._switch_whole_step_tier(grown)
            return
        self._whole_u_capacity = grown.u_capacity
        self._whole_t_capacity = grown.t_capacity
        self.whole_step_recaptures += 1
        self.whole_step_capacity_history.append(
            (self._whole_u_capacity, self._whole_t_capacity)
        )
        # 先释放旧的 runner（图与池），再捕获增长后的那个：两者并存需要
        # 两套工作集。状态被保留下来。
        self.state = GPUMDState(
            positions=old_state.positions.clone(), momenta=old_state.momenta.clone(),
            forces=old_state.forces.clone(), potential_energy=old_state.potential_energy.clone())
        self.whole_step_runner = None
        del old_runner, old_state
        gc.collect()
        torch.cuda.empty_cache()
        self.whole_step_runner = self._make_whole_step_runner(
            positions=self.state.positions,
            momenta=self.state.momenta,
            forces=self.state.forces,
            recapture=True,
        )
        self._sync_whole_state()

    def _replay_whole_step(self, record: bool = False, settle: tuple | None = None) -> None:
        """一个整步窗口（``record``：记录窗口），必要时不断增大容量直到放得下。
        ``settle``：该窗口已经发射过（:meth:`run`），其后没有别的窗口在跑：结算它，
        ``settle[0]`` 是它在主存侧的标志（None：从设备读取）。"""
        assert self.whole_step_runner is not None
        while True:
            try:
                if settle is not None:
                    flags, settle = settle[0], None
                    self.whole_step_runner.settle(record=record or self.whole_step_runner.record_every_window,
                                                  flags=flags)
                else:
                    self.whole_step_runner.replay(strict=True, **({"record": True} if record else {}),
                                                  **({"launched": self._log_staged}
                                                     if self._staged_step is not None else {}))
                break
            except FixedCapacityOverflow as error:
                overflow = error
            # 在 except 块之外增长，且不带着 traceback：否则其栈帧会在新的捕获
            # 期间让旧的 runner（图与池）保持存活（同时占用两套工作集）。
            overflow.__traceback__ = None
            self._grow_whole_step_runner(overflow)
            del overflow
        if record:  # 本 runner 的缓冲（下面的层级切换可能替换 runner）
            self._stress_at = (self.nsteps + self.steps_per_launch, self.whole_step_runner.stress)
        self._after_window()

    def _after_window(self) -> None:
        """整步窗口结算之后：容量策略的观测、层级缓存的需求（及其收缩检查），
        以及状态的视图。"""
        assert self.capacity_policy is not None
        self.capacity_policy.observe(
            self.whole_step_runner.last_edge_count // 2,
            self.whole_step_runner.last_triplet_count,
            CapacityKey(self._whole_u_capacity, self._whole_t_capacity),
        )
        if _WHOLE_STEP_TIER_CACHE:
            self._tier_replay_counter += 1
            self._tier_demand_u.append(self.whole_step_runner.last_edge_count // 2)
            self._tier_demand_t.append(self.whole_step_runner.last_triplet_count)
            self._tier_check_counter += 1
            if self._tier_check_counter >= _TIER_CHECK_INTERVAL:
                self._tier_check_counter = 0
                try:
                    self._maybe_switch_down_tier()
                except torch.OutOfMemoryError as error:
                    if not self._execution_auto:
                        raise
                    # 步已提交；只是较小层级的捕获失败了。活动层级保持不变
                    # （冷却结束前不再尝试收缩），除非池重置阀已丢弃所有图
                    # （其快照就是这一步的状态）。
                    self._tier_last_up_at = self._tier_replay_counter
                    self._tier_demand_u.clear()
                    self._tier_demand_t.clear()
                    if self.whole_step_runner is None:
                        self._whole_step_to_eager(error, rollback=False)
                        return
        self._sync_whole_state()

    @scoped_call
    def build_graph(self, positions: Tensor):
        graph = self.graph_builder.build(positions)
        if self._neighbor_count_max is not None:
            centres = graph.edge_index[:, 0].long()
            counts = torch.zeros(self.n_atoms, dtype=torch.int64, device=centres.device)
            counts.index_add_(0, centres, torch.ones_like(centres))
            torch.maximum(self._neighbor_count_max, counts.max().reshape(1), out=self._neighbor_count_max)
        return graph

    def neighbor_cap_summary(self) -> dict | None:
        """对每个原子至多保留 ``max_neighbors`` 个邻居的模型（其自身的图会丢弃最远的那些）：
        返回该上限、迄今各次构建中某个原子在截断半径内拥有过的最大邻居数（从设备读取），
        以及是否曾超限；超限时引擎评估了每一对（依照模型的意图，而非它自己截断后的图），
        并就此告警一次。无上限时返回 None。"""
        if self._neighbor_count_max is None:
            return None
        cap = self.adapter.topology_spec().max_neighbors
        largest = int(self._neighbor_count_max.item())
        if largest > cap and not self._neighbor_cap_warned:
            self._neighbor_cap_warned = True
            warnings.warn(f"model {self.adapter.name!r} keeps at most {cap} neighbours per atom in its own graph; "
                          f"an atom had {largest} within the {self.atom_graph_cutoff:g} A cutoff, and the engine "
                          "evaluated every pair", RuntimeWarning, stacklevel=2)
        return {"max_neighbors": cap, "largest": largest, "exceeded": largest > cap}

    @scoped_call
    def evaluate(self, positions: Tensor, stress: bool = False) -> tuple[Tensor, Tensor]:
        """``positions`` 处的力与能量；``stress``：任务 "efs"，其应力（模型给出的 GPa，
        或由引擎自带导数得到的 eV/A^3）会留给该帧使用。"""
        graph = self.build_graph(positions)
        runner = self._stress_runner if stress else self.runner
        if runner is not None:
            out, n_real = runner.run(graph)
            forces = out["f"][0][:n_real]
        else:
            batch = graph
            if self._edges_only:
                graph = self.adapter.prepare(graph)  # 模型针对本次构建批次的输入
            elif self._line_graph_batches:
                batch = line_graph_batch(graph)  # 覆盖本次构建图的图批次，带位置
                graph = self.adapter.prepare(batch)
            if self._derivative is None:
                out = self.adapter.evaluate(
                    [graph], task=self.force_task + "s" if stress else self.force_task, is_training=False,
                    handle_isolated_atoms=not self.validate_isolated_atoms,
                )
            else:
                out = self._derivative(batch, graph, task=self.force_task + "s" if stress else self.force_task)
            forces = out["f"][0] if isinstance(out["f"], (list, tuple)) else out["f"]
        if stress:
            self._evaluated_stress = out["s"][0].detach()

        energy = (self.adapter if self._derivative is None else self._derivative).extensive_energy(
            out["e"].reshape(-1)[0], self.n_atoms)
        return forces.detach(), energy.detach()

    def force_fn(self, positions: Tensor, stress: bool = False) -> Tensor:
        forces, energy = self.evaluate(positions, stress=True) if stress else self.evaluate(positions)
        self.state.potential_energy = energy
        return forces

    def _ensure_forces(self, stress: bool = False) -> None:
        if self.state.forces is None:
            force_fn = (lambda positions: self.force_fn(positions, stress=True)) if stress else self.force_fn
            if self.stateful_integrator is not None:
                # 在 float64 位置上计算 F(q_0)（构建器会转成 fp32）
                forces = force_fn(self.stateful_integrator.positions)
                self.stateful_integrator.set_forces(
                    forces, energy=self.state.potential_energy.reshape(1)
                )
                self.state.forces = forces
            else:
                self.state.forces = force_fn(self.state.positions)
            if stress:
                self._stress_at = (self.nsteps, self._evaluated_stress)

    def _stress_due(self, step: int) -> bool:
        """``step`` 处状态的力评估是否要计算其应力（即该帧写入日志）。"""
        return self.log_stress and self.logger.should_log(step)

    def _logged_stress(self, step: int | None = None) -> Tensor:
        """当前状态用于其帧的应力，单位 eV/A^3（对应 MLIPCalculator 中 float32 的 GPa 换算）：
        取自被日志记录那一步的评估；仅当首帧的力已存在（续算，或在第一步之前已评估过力）
        时才在此刻做一次评估。``step``：该状态所在的步（默认 ``nsteps``；尚未结算的窗口
        结束于更晚的步）。"""
        step = self.nsteps if step is None else step
        if self._stress_at is None:
            source = self.stateful_integrator if self.stateful_integrator is not None else self.state
            self.evaluate(source.positions, stress=True)
            self._stress_at = (step, self._evaluated_stress)
        if self._stress_at[0] != step:
            raise RuntimeError(f"GPUResidentMolecularDynamics: no stress was computed for the logged step "
                               f"{step} (last: step {self._stress_at[0]})")
        scale = stress_unit_scale(self.adapter)
        return self._stress_at[1] if scale == 1.0 else self._stress_at[1] * scale

    def _kinetic_energy(self) -> Tensor:
        if self.stateful_integrator is not None:
            return self.stateful_integrator.kinetic_energy()
        return kinetic_energy_fp64(self.state.momenta, self.masses)

    def _log_current(self) -> None:
        if not self.logger.enabled:
            return
        self._log_staged()  # 帧按步序排列
        self._ensure_forces(**({"stress": True} if self.log_stress else {}))
        assert self.state.forces is not None
        assert self.state.potential_energy is not None
        # 有状态积分器的 float64 状态，否则为 float32 状态
        source = (
            self.stateful_integrator
            if self.stateful_integrator is not None
            else self.state
        )
        extras = None
        if isinstance(self.integrator, GPUNoseHooverChainNVT):
            extras = {
                "nhc_eta": self.integrator.eta,
                "nhc_p_eta": self.integrator.p_eta,
                "nhc_conserved_energy": self.integrator.conserved_energy(),
            }
        self.logger.enqueue(
            step=self.nsteps,
            time_ps=self.nsteps * self.timestep / 1000.0,
            positions=source.positions,
            momenta=source.momenta,
            forces=self.state.forces,
            cell=self._model_cell,
            potential_energy=self.state.potential_energy,
            kinetic_energy=self._kinetic_energy(),
            temperature=self.temperature(),
            extras=extras,
            **({"stress": self._logged_stress()} if self.log_stress else {}),
        )

    def _stages_frames(self) -> bool:
        """Nose-Hoover 链上的整步 MD：被日志记录窗口的帧先在设备上暂存，等下一个窗口发射后再
        入队；其恒温器求和与设备到主存的复制在日志器的复制流上执行，从而与那个窗口重叠，而不是
        让 GPU 在窗口之间空转。（float32 模型的 float32 力与能量在 float64 的暂存状态中依然精确。）"""
        return (self.whole_step_runner is not None
                and isinstance(self.integrator, GPUNoseHooverChainNVT) and self.logger.enabled)

    def _stage_frame(self, step: int | None = None) -> None:
        """在前一帧对日志器复制流上那些副本的读取完成之后，复制当前（被日志记录的）状态：
        积分器的扁平状态、其恒温器质量与应力（在 MD 流上复制），以及目标的 kT 与 3N kT
        （主存值）；一个事件为复制流标记这些副本。该帧的恒温器求和读取的是这份快照，而不是
        之后某个目标的常数。``step``：该状态所在的步（默认 ``nsteps``）。"""
        step = self.nsteps if step is None else step
        integrator = self.stateful_integrator
        if self._staged is None:
            self._staged = (NHCState.allocate(self.n_atoms, integrator.tchain, self.device),
                            torch.zeros((3, 3), dtype=torch.float64, device=self.device) if self.log_stress else None,
                            torch.cuda.Event(), torch.empty_like(integrator.Q))
        state, stress, staged, masses = self._staged
        md_stream = torch.cuda.current_stream(self.device)
        if self.logger.copy_stream is not None:
            md_stream.wait_stream(self.logger.copy_stream)
        state.flat.copy_(integrator.state.flat)
        masses.copy_(integrator.Q)
        if stress is not None:
            stress.copy_(self._logged_stress(step))
        staged.record(md_stream)
        self._staged_step = step
        self._staged_constants = (integrator.kT, integrator.ndof_kT, masses)

    def _log_staged(self) -> None:
        """把已暂存的帧（如果有）入队（也就是 :meth:`_log_current` 从副本中记录的内容）：
        排队到日志器的复制流上、暂存复制之后，这样 MD 流上的工作不必等它。"""
        if self._staged_step is None:
            return
        step, self._staged_step = self._staged_step, None
        state, stress, staged, _ = self._staged
        constants = self._staged_constants
        stream = self.logger.copy_stream
        if stream is None:
            self._enqueue_staged(step, state, stress, constants)
            return
        stream.wait_event(staged)
        with torch.cuda.stream(stream):
            self._enqueue_staged(step, state, stress, constants)

    def _enqueue_staged(self, step: int, state: NHCState, stress: Tensor | None, constants: tuple) -> None:
        integrator = self.stateful_integrator
        self.logger.enqueue(
            step=step,
            time_ps=step * self.timestep / 1000.0,
            positions=state.positions,
            momenta=state.momenta,
            forces=state.forces,
            cell=self._model_cell,
            potential_energy=state.potential_energy[0],
            kinetic_energy=integrator.kinetic_energy(state),
            temperature=integrator.temperature(state),
            extras={
                "nhc_eta": state.eta,
                "nhc_p_eta": state.p_eta,
                "nhc_conserved_energy": integrator.conserved_energy(state=state, constants=constants),
            },
            **({"stress": stress} if stress is not None else {}),
        )

    def _log_initial_if_needed(self) -> None:
        if self.logger.enabled and not self._logged_initial:
            self._log_current()
            self._logged_initial = True

    @scoped_call
    def precapture(self, steps: int = 0, proactive: bool = True) -> None:
        if self.whole_step_runner is not None:
            return
        if self.runner is None:
            return
        if steps > 0 and self.stateful_integrator is not None:
            integrator = self.stateful_integrator
            saved = integrator.snapshot()
            try:
                with self.runner.exact_capacity_capture():
                    forces, energy = self.evaluate(integrator.positions)
                    integrator.set_forces(forces, energy=energy.reshape(1))
                    for _ in range(steps):
                        forces, energy = self.evaluate(integrator.step_pre_force())
                        integrator.step_post_force(forces, energy=energy.reshape(1))
                sample_positions = integrator.positions.to(torch.float32)
            finally:
                integrator.load_snapshot(saved)
        elif steps > 0:
            positions = self.state.positions.clone()
            momenta = self.state.momenta.clone()
            with self.runner.exact_capacity_capture():
                forces, _ = self.evaluate(positions)
                force_fn = lambda pos: self.evaluate(pos)[0]
                for _ in range(steps):
                    positions, momenta, forces = self.integrator.step(
                        positions, momenta, forces, force_fn
                    )
            sample_positions = positions
        else:
            sample_positions = self.state.positions
        sample_graph = self.build_graph(sample_positions)
        self.runner.precapture(sample_graph, proactive=proactive)
        if self._stress_runner is not None:  # 同一采样图的分桶（不是探测运行中那些精确的桶）
            self._stress_runner.precapture(sample_graph, proactive=proactive)

    def _auto_mode(self, ensemble: str) -> tuple[str, str]:
        """execution="auto"（默认）：返回 (模式, 理由)。适用时用 whole_step，否则 model_graph，
        再否则 eager；只有在计算器的规则允许时才捕获（capacity_policy.graph_execution：
        一份实测的 K6 校准给出该模型的上界，且其 model_graph 预测在 eager 所采用的重算等级下
        能装进设备）。"""
        from fastmd.graph.fixed_capacity_builder import _fixed_builder_available
        from fastmd.graph.fixed_capacity_builder import _fixed_builder_unavailable
        from fastmd.engine.capacity_policy import graph_execution
        config = self._inference_config
        if config.execution == "eager":
            return "eager", "CPU or checkpoint (no CUDA graph)"
        if self.adapter.compiled:
            return "eager", "compiled model"
        if config.capacity.warmup < 1:
            return "eager", "capacity.warmup=0 (a capture needs a warmup)"
        rows = 0 if self._edges_only else int(self.graph_builder.build(self.state.positions).line_graph.shape[0])
        graph, reason = graph_execution(self.model, config, rows, self.device)
        if not graph:
            return "eager", reason
        if not bool(self.pbc.all()) or self.candidate_skin <= 0 or not _fixed_builder_available:
            return "model_graph", (f"{reason}; whole_step needs full PBC, a skin and the fixed-capacity builder"
                                   + ("" if _fixed_builder_available else f" ({_fixed_builder_unavailable})"))
        return "whole_step", reason

    def _whole_step_to_eager(self, error, rollback: bool = True) -> None:
        """execution="auto"：整步捕获（构造时、容量增长时）中的 CUDA OOM 会转到 eager 路径继续。
        失败的窗口已回滚到其起点（runner 的备份，以及有状态积分器的备份），该起点成为 eager
        状态；图与池被丢弃。"""
        runner = self.whole_step_runner
        if runner is not None:
            if rollback and runner.launches:
                runner._restore_backup()
            self._sync_whole_state()
            state = self.state
            self.state = GPUMDState(
                positions=state.positions.clone(), momenta=state.momenta.clone(),
                forces=None if state.forces is None else state.forces.clone(),
                potential_energy=None if state.potential_energy is None else state.potential_energy.clone())
        self.whole_step_runner = None
        self.whole_step_cuda_graph = False
        self._inference_config = replace(self._inference_config, execution="eager")
        self.capacity_policy = None
        self._tier_runners.clear()
        self._tier_lru.clear()
        self._tier_pool = None
        self._tier_demand_u.clear()
        self._tier_demand_t.clear()
        del runner
        gc.collect()
        torch.cuda.empty_cache()
        self._auto_reason = ("whole_step ran out of CUDA memory "
                               f"({str(error).splitlines()[0][:160]}); eager")
        warnings.warn(self._auto_reason, RuntimeWarning, stacklevel=3)

    @property
    def temperature_target(self) -> float | None:
        """恒温器目标（K）；nve 时为 None。"""
        if isinstance(self.integrator, GPUNoseHooverChainNVT):
            return float(self.integrator.temperature_K)
        return self.integrator.temperature_target if self.integrator.ensemble == "nvt" else None

    def set_temperature(self, temperature: float) -> None:
        """在下一步之前设定新的恒温器目标（无同步；图在重放时读取它）。"""
        if self.temperature_target is None:
            raise ValueError("GPUResidentMolecularDynamics: nve has no thermostat temperature")
        self.integrator.set_temperature(float(temperature))

    @scoped_call
    def step(self) -> GPUMDState:
        if self.whole_step_runner is None:
            self._log_staged()
        self._log_initial_if_needed()
        window = self.steps_per_launch
        if self.whole_step_runner is not None:
            start_target = self.temperature_target
            self._set_window_targets(self.nsteps)
            try:
                if self._stress_due(self.nsteps + window):
                    self._replay_whole_step(record=True)
                else:
                    self._replay_whole_step()
            except torch.OutOfMemoryError as error:
                if not self._execution_auto:
                    raise
                self._whole_step_to_eager(error)
                if self._window_targets is not None:
                    self.set_temperature(start_target)
            else:
                self.nsteps += window
                if self.logger.should_log(self.nsteps):
                    if self._stages_frames():
                        self._stage_frame()
                    else:
                        self._log_current()
                return self.state
        for k in range(window):
            if self.ramp is not None:
                setpoint = self.ramp.setpoint(self.nsteps)
                if setpoint is not None:
                    self.set_temperature(setpoint)
            if k == window - 1 and self._stress_due(self.nsteps + 1):
                self._dynamic_step(stress=True)
                self._stress_at = (self.nsteps + 1, self._evaluated_stress)
            else:
                self._dynamic_step()
            self.nsteps += 1
        if self.logger.should_log(self.nsteps):
            self._log_current()
        return self.state

    def _dynamic_step(self, stress: bool = False) -> None:
        """一次 eager 或 model-graph 步；``stress``：其力评估同时计算应力。"""
        self._ensure_forces()
        if self.stateful_integrator is not None:
            self._stateful_step(**({"stress": True} if stress else {}))
        else:
            positions, momenta, forces = self.integrator.step(
                self.state.positions,
                self.state.momenta,
                self.state.forces,
                (lambda positions: self.force_fn(positions, stress=True)) if stress else self.force_fn,
            )
            self.state = GPUMDState(
                positions=positions,
                momenta=momenta,
                forces=forces,
                potential_energy=self.state.potential_energy,
            )

    def _stateful_step(self, stress: bool = False) -> None:
        """有状态积分器的动态（eager 或 model-graph）步：
        受力前的一半 -> 一次力评估 -> 受力后的一半。"""
        integrator = self.stateful_integrator
        positions = integrator.step_pre_force()
        forces = self.force_fn(positions, stress=True) if stress else self.force_fn(positions)
        energy = self.state.potential_energy
        integrator.step_post_force(forces, energy=energy.reshape(1))
        self.state = GPUMDState(
            positions=positions.to(torch.float32),
            momenta=integrator.momenta.to(torch.float32),
            forces=forces,
            potential_energy=energy,
        )

    @scoped_call
    def run(self, steps: int) -> GPUMDState:
        """执行 ``steps`` 个 MD 步（须为 ``steps_per_launch`` 的整数倍：每个 :meth:`step` 推进一个窗口）。"""
        if int(steps) % self.steps_per_launch:
            raise ValueError(f"GPUResidentMolecularDynamics.run: {steps} steps are not whole windows of "
                             f"steps_per_launch={self.steps_per_launch}")
        windows = int(steps) // self.steps_per_launch
        while windows:
            if self.whole_step_runner is not None and windows > 1:
                windows -= self._run_windows(windows)
            else:
                self.step()
                windows -= 1
        self._log_staged()
        return self.state

    def _run_windows(self, count: int) -> int:
        """在 :meth:`run` 中运行最多 ``count`` 个整步窗口，每个窗口都在主存读取本窗口标志之前
        就发射下一个，使 MD 流在窗口之间不必等待主存。每个窗口都按 :meth:`step` 的方式、
        依据其标志的一份主存副本结算。当某个窗口其后还跟着一个已发射的窗口、而它需要的不止主存
        记账（候选刷新、溢出、非有限状态）时，两者都回滚到它的起点，并由 :meth:`step` 当作两者
        都未发射过那样运行它（若很可能发生刷新，其后不发射窗口）。若被日志记录窗口的帧未暂存
        在设备上，或层级缓存要在其后检查需求，则其后不发射窗口。返回实际运行的窗口数（一旦
        CUDA OOM 让整步路径退出，该数会变少）。"""
        window = self.steps_per_launch
        self._log_initial_if_needed()
        # ahead：紧跟本窗口之后发射的那一窗口所用的标志槽位；staged：本窗口的帧，在发射前已暂存；
        # target、target_ahead：本窗口设定各步目标之前、以及下一窗口设定之前（下一窗口的目标基于它）
        # 的恒温器目标，回滚时一并恢复
        done, ahead, runner, staged, target, target_ahead = 0, None, None, False, None, None
        try:
            while done < count and self.whole_step_runner is not None:
                runner, start = self.whole_step_runner, self.nsteps
                record = self._stress_due(start + window)
                if ahead is None:
                    target = self.temperature_target
                    self._set_window_targets(start)
                    slot = runner.launch(record=record)
                    if record:
                        self._stress_at = (start + window, runner.stress)
                    self._log_staged()  # 在本窗口之前暂存、并在它运行期间入队的帧
                else:
                    slot, ahead, target = ahead, None, target_ahead
                logged = self.logger.should_log(start + window)
                staged = False
                if done + 1 < count and self._launches_behind(runner, logged):
                    if logged:  # before the next window overwrites the state
                        self._stage_frame(start + window)
                        staged = True
                    target_ahead = self.temperature_target
                    self._set_window_targets(start + window)
                    record_next = self._stress_due(start + 2 * window)
                    ahead = runner.launch(record=record_next, behind=True)
                    if record_next:
                        self._stress_at = (start + 2 * window, runner.stress)
                    self._windows_ahead += 1
                flags = runner.launched_flags(slot)
                work = runner.settling_work(flags)
                if ahead is not None and work is not None:
                    # 就像两个窗口都未发射过：由 step() 运行这一个（其刷新、回退、
                    # 增长或 eager 步）。任何局部引用都不得让增长所替换的 runner 存活。
                    runner.rewind()
                    ahead = runner = None
                    self._windows_rolled_back += 1
                    if staged:  # 被回滚窗口的帧
                        self._staged_step, staged = None, False
                    if target != self.temperature_target:
                        self.set_temperature(target)
                    self.step()
                    done += 1
                    continue
                if ahead is not None:  # 仅主存记账；后面那个窗口照旧保留
                    runner.settle(record=record, flags=flags)
                    self._after_window()
                else:  # 按 step() 的方式结算（溢出后从设备读标志）；CUDA OOM 则转 eager
                    runner = None
                    if not self._settle_window(record, None if work == "overflow" else flags, target):
                        self.step()  # 本窗口的 eager 步
                        done += 1
                        continue
                self.nsteps += window
                if logged:
                    if staged:
                        staged = False
                        self._log_staged()
                    elif self._stages_frames():
                        self._stage_frame()
                    else:
                        self._log_current()
                done += 1
        except BaseException:
            if ahead is not None:  # 回到已结算（或正在结算）窗口的状态
                runner.drop()
                if target_ahead != self.temperature_target:
                    self.set_temperature(target_ahead)
            if staged:  # 未提交窗口的帧
                self._staged_step = None
            raise
        return done

    def _settle_window(self, record: bool, flags: tuple | None, target) -> bool:
        """:meth:`step` 对 :meth:`run` 最后发射、其后无窗口的窗口所做的检查（``flags``：其主存副本；
        None：溢出后从设备读取），以及其容量增长。返回 False：execution auto 下的 CUDA OOM 让整步
        路径退出，窗口已回滚到其起点，并为其 eager 步恢复了 ``target``（设定各步目标之前的恒温器目标）。"""
        try:
            self._replay_whole_step(record, settle=(flags,))
        except torch.OutOfMemoryError as error:
            if not self._execution_auto:
                raise
            self._whole_step_to_eager(error)
            if self._window_targets is not None:
                self.set_temperature(target)
            return False
        return True

    def _launches_behind(self, runner: WholeStepGraphRunner, logged: bool) -> bool:
        """决定 :meth:`run` 是否在这个未结算窗口之后接着发射下一个：本窗口的帧未暂存在设备上时
        （``_log_current`` 会读取活动状态）不发射，层级缓存随后要检查需求时（切换会搬动状态）
        不发射，很可能会刷新候选时也不发射。"""
        if logged and not self._stages_frames():
            return False
        if _WHOLE_STEP_TIER_CACHE and self._tier_check_counter + 1 >= _TIER_CHECK_INTERVAL:
            return False
        return runner.refresh_unlikely()

    def temperature(self) -> Tensor:
        """2 Ekin / (3N kB)，在任何系综下都以 float64 归约。"""
        if self.stateful_integrator is not None:
            return self.stateful_integrator.temperature()
        return 2.0 * self._kinetic_energy() / (self.integrator.degrees_of_freedom * units.kB)

    def conserved_energy(self) -> Tensor:
        """NHC 的守恒量 E_pot + E_kin + E_thermostat（``nvt_nhc``）。"""
        if not isinstance(self.integrator, GPUNoseHooverChainNVT):
            raise ValueError("conserved_energy is defined for ensemble='nvt_nhc'")
        self._ensure_forces()
        return self.integrator.conserved_energy()

    @scoped_call
    def whole_step_stats(self, *, capacity_plan: bool = True) -> dict[str, object] | None:
        """整步 runner 的统计；``capacity_plan=False`` 时不包含容量策略的观测摘要与建议键
        （那需要在每次重放的需求上做一次 Python 搜索）。"""
        if self.whole_step_runner is None:
            return None
        stats: dict[str, object] = self.whole_step_runner.stats()
        for name in (
            "launches",
            "candidate_refreshes",
            "fallback_windows",
            "recovery_replays",
        ):
            stats[name] += self._whole_step_accumulated[name]
        for name in ("max_edge_count", "max_triplet_count", "max_displacement"):
            stats[name] = max(stats[name], self._whole_step_accumulated[name])
        stats["capacity_recaptures"] = self.whole_step_recaptures
        stats["pool_resets"] = self._tier_pool_resets
        stats["windows_launched_ahead"] = self._windows_ahead
        stats["windows_rolled_back"] = self._windows_rolled_back
        stats["capacity_history"] = list(self.whole_step_capacity_history)
        if self.capacity_policy is not None and capacity_plan:
            stats["capacity_policy"] = self.capacity_policy.stats()
        if _WHOLE_STEP_TIER_CACHE:
            stats["tier_cache"] = {
                "tiers_cached": len(self._tier_runners),
                "tier_keys": [
                    (key.u_capacity, key.t_capacity) for key in self._tier_lru
                ],
                "switch_up": self._tier_switch_up,
                "switch_down": self._tier_switch_down,
                "captures": self._tier_captures,
                "evictions": self._tier_evictions,
            }
        return stats

    def model_graph_stats(self) -> dict[str, object] | None:
        """分桶 runner 的统计；带 log_stress 时还包括其被日志记录各步的 runner（"stress_runner"）。"""
        if self.runner is None:
            return None
        stats = self.runner.stats()
        if self._stress_runner is not None:
            stats["stress_runner"] = self._stress_runner.stats()
        return stats

    def snapshot_atoms(self) -> Atoms:
        atoms = self.atoms_template.copy()
        source = self.stateful_integrator if self.stateful_integrator is not None else self.state
        atoms.set_positions(source.positions.detach().cpu().numpy())
        atoms.set_momenta(source.momenta.detach().cpu().numpy())
        return atoms

    def flush_log(self) -> None:
        """等待已排队的轨迹与日志帧写入各自文件。"""
        self._log_staged()
        for logger in (self.outputs.logger, self.logger):
            if logger is not None:
                logger.flush()

    def close(self) -> None:
        """刷新输出，并在最后一个使用者关闭之后释放已加载的 adapter。"""
        try:
            self._close()
        finally:
            release_adapter(self)


    def _close(self) -> None:
        self._finalizer.detach()
        try:
            if self.logger is not None:
                self._log_staged()
                self.logger.close()
        finally:
            try:
                self.outputs.close()
                if self._neighbor_count_max is not None:
                    self.neighbor_cap_summary()
            finally:
                # 释放已捕获的 runner 之后还原低精度计划：本条实例不再计算，旧的图也不能在此失效。
                from fastmd.accuracy.mixed_precision import release_for_entry
                release_for_entry(self)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            self._close()
        finally:
            release_adapter(self)
        return False

    # --- 输出（MDOutputs：rank 0 拥有文件；每个 rank 都参与汇聚）---
    def write_outputs(self) -> dict | None:
        """当前步应当写出的热力学行、帧与重启文件（每步之后调用）。

        有任一输出到期时返回热力学数据，否则返回 None。最后一步（``total_steps``）
        总会得到热力学行和重启文件。
        """
        return self.outputs.write()

    def log_frame(self, thermo: dict | None = None) -> None:
        """把当前帧按 ID 汇聚进 rank 0 的 EXTXYZ 日志器（异步写文件）。"""
        self.outputs.log_frame(thermo)

    def save_restart(self, path=None) -> None:
        """把当前状态写入 rank 0 的、与进程数 P 无关的重启文件（默认在 ``output_dir``）。

        只做一次 gather_by_id；各行按 ID 排序，包含缓存的力与能量（续算时不必重新
        评估）、晶胞、步数、``parameters``、恒温器状态、各输出文件的偏移，以及
        ``engine``（历史文件为 "domain"，FastMD 且 ``ids = arange(N)`` 时为 "native"）。
        """
        self.outputs.save_restart(path)


    def md_fields(self) -> dict:
        """当前单设备状态用于输出与重启的视图。"""
        return self._native_fields()

    def _native_fields(self) -> dict:
        """原生引擎的 md_fields：全部原子，``ids = arange(N)``（力缺失时先评估）。"""
        self._ensure_forces()
        integrator = self.stateful_integrator  # nvt_nhc 的 float64 状态
        source = self.state if integrator is None else integrator
        if integrator is None:
            masses = self.masses
        else:
            if getattr(self, "_masses64", None) is None:
                self._masses64 = torch.as_tensor(self.atoms_template.get_masses(), dtype=torch.float64,
                                                 device=self.device)
            masses = self._masses64
        table = self.adapter.reference_energies()
        reference = (self.state.potential_energy.new_zeros(()) if table is None else
                     table[0, self.atomic_numbers.long() - 1].sum().detach().to(torch.float32))
        return {"ids": torch.arange(self.n_atoms, device=self.device), "numbers": self.atomic_numbers,
                "positions": source.positions, "momenta": source.momenta, "masses": masses,
                "forces": self.state.forces, "energy": self.state.potential_energy.reshape(()),
                "reference_energy": reference}

    def thermostat_state(self) -> dict:
        """复制的恒温器状态（主存值；nvt_nhc 时会下载 eta/p_eta）。"""
        if self.thermostat is not None:
            return self.thermostat.state_dict()
        if self.integrator.ensemble == 'nvt':
            return {'temperature_K': float(self.integrator.temperature_target)}
        return {}

    def collective_check(self, error: str | None) -> None:
        """输出协议中错误检查的本地实现。"""
        if error:
            raise ValueError(f"GPUResidentMolecularDynamics outputs: {error}")

    @property
    def thermostat(self) -> GPUNoseHooverChainNVT | None:
        """Nose-Hoover 链积分器（nvt_nhc），否则为 None。"""
        return self.integrator if isinstance(self.integrator, GPUNoseHooverChainNVT) else None

    @property
    def temperature_K(self) -> float | None:
        """恒温器当前的目标温度（nve 时为 None）。"""
        return self.temperature_target

    def target_temperature(self) -> float | None:
        """热力学列：有升温斜坡时取当前步的斜坡值，否则取恒温器目标。"""
        return self.ramp.target(self.nsteps) if self.ramp is not None else self.temperature_K

    def thermodynamics(self) -> dict:
        """当前状态的全局可观测量：一次融合的 allreduce 加一次下载（集合操作）。

        每个 rank 上的结果完全相同，均为 Python 数值：step、time_fs、
        target_temperature、potential_energy、kinetic_energy、total_energy、
        temperature、momentum（总动量，3 个浮点数）、dof（3N；温度所用的自由度），
        以及 nvt_nhc 时的 eta、p_eta、thermostat_energy 与 conserved_energy
        （对应 ASE 的 ``get_conserved_energy``）。动能取自 float64 的
        ``kinetic_energy_fp64``。
        """
        fields = self.md_fields()  # 来自领域侧：预测的状态与能量
        momenta, masses = fields["momenta"], fields["masses"]
        totals = torch.cat((kinetic_energy_fp64(momenta, masses).reshape(1),
                            momenta.to(torch.float64).sum(dim=0)))
        self.comm.allreduce_sum_(totals)
        values = [fields["energy"].to(torch.float64).reshape(1), totals]
        thermostat = self.thermostat
        if thermostat is not None:
            values += [thermostat.eta.reshape(-1), thermostat.p_eta.reshape(-1),
                       thermostat.thermostat_energy().to(torch.float64).reshape(1)]
        host = torch.cat(values).cpu().tolist()
        potential, kinetic = host[0], host[1]
        dof = 3 * self.n_atoms
        result = {"step": self.nsteps, "time_fs": self.nsteps * self.timestep,
                  "target_temperature": self.target_temperature(), "potential_energy": potential,
                  "kinetic_energy": kinetic, "total_energy": potential + kinetic,
                  "temperature": 2 * kinetic / (dof * units.kB), "momentum": host[2:5], "dof": dof}
        if thermostat is not None:
            tchain = self.parameters["tchain"]
            energy = host[5 + 2 * tchain]
            result.update(eta=host[5:5 + tchain], p_eta=host[5 + tchain:5 + 2 * tchain],
                          thermostat_energy=energy, conserved_energy=potential + kinetic + energy)
        return result





class _WindowTargets:
    """多步整步窗口（``steps_per_launch > 1``）的逐步恒温目标。

    设备上目标表的第 k 行存放第 k 步目标的积分器 ``target_row``；被捕获的窗口在第 k 步之前
    装载它（``load_target_row``），因此窗口内的升温斜坡与每次只跑一步时遵循完全相同（逐位一致）
    的目标。只有当窗口的目标发生变化时，主存才会在两次重放之间重填该表（pin 内存，无同步）。
    """

    def __init__(self, integrator, steps: int, device) -> None:
        from fastmd.execution.gpu_integrator import _PinnedUpload
        self.integrator = integrator
        width = len(integrator.target_row(1.0))
        self.rows = torch.empty((steps, width), dtype=torch.float64, device=device)
        self._upload = _PinnedUpload(self.rows)
        self._loaded = None

    def fill(self, temperatures) -> None:
        temperatures = tuple(float(value) for value in temperatures)
        if temperatures != self._loaded:
            self._upload([self.integrator.target_row(value) for value in temperatures])
            self._loaded = temperatures

    def apply(self, k: int) -> None:
        self.integrator.load_target_row(self.rows[k])


def _close_quietly(*closables) -> None:
    """被丢弃 driver 的 weakref.finalize 回调：停止其写线程（不抛出错误）。"""
    for closable in closables:
        try:
            if closable is not None:
                closable.close()
        except Exception:  # noqa: BLE001 - 已无人可抛
            pass


