"""多系统 MD 四种跑法的对比：串行 / torch_sim 官方 / torch_sim+fastmd / 多系统整步图。

沿用项目早期对比脚本的 caseMode 写法（一个 mode 一个 runner，默认全跑）：

  caseMode 1  串行 ``GPUResidentMolecularDynamics``：逐个体系跑单系统 GPU 图 —— 最朴素的基线
  caseMode 2  ``torch_sim`` 官方 ``MaceModel`` + ``ts.integrate``：宿主 torch_sim，模型官方实现
  caseMode 3  ``torch_sim`` + fastmd slot-union 模型：宿主 torch_sim，求值走 fastmd
  caseMode 4  ``MultiSystemMolecularDynamics``：fastmd 自己的多系统 MD，整步 CUDA 图

计时口径（四个模式完全一致）：构造 / 图捕获 / 自检都**不计时**，跑 ``WARMUP_STEPS`` 步把冷
启动吃掉，再计时跑 ``STEPS`` 步，取 ``REPEATS`` 次里最快的一次。所以比的是**稳态步进吞吐**，
不是启动速度。加速比以 caseMode 1 为 1.0。

规模扫描：顶部的 ``SWEEP`` 是一串 ``(体系组倍数, 超胞边长)``。默认只有 ``(1, 1)``，即原样跑一遍；
多写几组就是一次跑完整个规模曲线，末尾自动打一张汇总表：

    SWEEP = ((1, 1), (2, 1), (3, 1), (1, 2))

  * ``(2, 1)`` 6 体系 / 632 原子 —— 验证「体系越多，加速比越高」（报告 §4 预测①）
  * ``(3, 1)`` 9 体系 / 948 原子 —— 预测①的拐点：涨幅应当比 3→6 那一步小
  * ``(1, 2)`` 3 体系但每个做 2×2×1 超胞（432/352/480 = 1264 原子）—— 验证
    「单体系越大，加速比越低」（报告 §4 预测②）

多组扫描时 ``SWEEP_MODES`` 留 ``None`` 即可：脚本自动只跑 ``(1, 2, 4)``——跳过已证明是负收益
的 case 3、保留 case 2 供一致性对照。四组 × 三种跑法 × (10 预热 + 100 计时) 步 × 2 次重复，
A6000 上大约 2–5 分钟。每轮会打印 ``[显存] 本轮峰值``，顶到显存就减小倍数或
``STEPS_PER_LAUNCH``。

精度口径：在**初始几何**上取三份力（torch_sim 官方 / fastmd 求值 / 多系统 MD），与 extxyz 里
内嵌的 PBE 力比 RMSE，再两两比一次 —— 后者才是「多系统批处理有没有改动数值」的答案。
MD 一开跑几何就变，PBE 参考力只对输入几何成立，所以力必须在 ``run`` 之前取。
超胞那几轮没有 PBE 参考（``Atoms.repeat`` 不带 calculator），会自动跳过「vs PBE」两列，
但「批处理 vs 官方 MACE」的一致性行照样有。

数据：``mytest-neb/data/disp_struct/<材料>/disp_000.extxyz``（自带 PBE 的能量/力/应力）。
产出：无图，只有终端汇总表。

实测结果与结论见 ``mytest-neb/docs/多系统MD对比报告.md``（本脚本只负责产出终端汇总表）。

直接跑（必须 CUDA）：
    python -u ./mytest-baselines/src/md_compare.py
"""
from __future__ import annotations

import sys
import time
import warnings
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
REPO_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / 'mytest-neb/src'))
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch
from ase.io import read

from batch_eval import format_precision_plan
from fastmd import GPUResidentMolecularDynamics, InferenceConfig, MultiSystemMolecularDynamics

# ----------------------------------------------------------------- 参数都写死在这里
MODEL = "mace"
MODEL_PATH = str(REPO_ROOT / "pretrained" / "mace" / "mace-small.model")
DATA = REPO_ROOT / 'mytest-neb/data/disp_struct'
SYSTEMS = [("mp-12621", "disp_000"), ("mp-16777", "disp_000"), ("mp-886", "disp_000")]
MODES = (1, 2, 3, 4)    # 想只跑一种就改成 (4,)
STEPS = 100             # 计时步数
WARMUP_STEPS = 10       # 预热步数（不计时）；必须是 STEPS_PER_LAUNCH 的整数倍
STEPS_PER_LAUNCH = 10   # fastmd 一张 CUDA 图里装几步（一个「窗口」）
REPEATS = 2             # 计时重复次数，取最快的一次
# 规模扫描：(体系组倍数, 超胞边长)。(1, 1) 就是原样跑一遍，结果与报告 §2 完全可比。
SWEEP = ((1, 1),)       # 想看曲线就写 ((1, 1), (2, 1), (3, 1), (1, 2))
# 扫描多个规模时跑哪几种 caseMode。None 时自动定：只有一组规模 → 用 MODES；
# 多组 → 用 (1, 2, 4)，即跳过已证明是负收益的 case 3，但留着 case 2 供一致性对照
# （torch_sim 那两路随规模线性变慢，扫规模时性价比最低；精确数字留在单组那一轮里）。
SWEEP_MODES = None
ENSEMBLE = "nvt_nhc"    # fastmd 侧默认；与 torch_sim 侧 TS_INTEGRATOR 不同时会在输出中注明
# torch_sim 侧用哪个恒温器。默认 langevin：0.3.0 的 nvt_nose_hoover 在 md.py:373 有个上游
# bug（p_xi[0] 被当标量 expand），跑两步就 RuntimeError，跟我们的调用无关。因此默认结果是
# “端到端”对比，而不是同恒温器的纯后端 A/B；要做严格对齐，同时设 ENSEMBLE="nve" 和
# TS_INTEGRATOR="nve"。
TS_INTEGRATOR = "nvt_langevin"
TEMPERATURE = 300.0     # K
TIMESTEP_FS = 1.0       # fs（torch_sim 内部换算成 ps）
DEVICE = "cuda"
# 混合精度：显式 fp16/bf16 会同时装到 case1（单系统整步图）和 case4（多系统整步图），
# 可做同精度 A/B。auto 只在能拿到真实 union 行数的入口生效：case4 会按捕获行数决定，
# 而 GPUResident case1 没有 union_rows，会保持 FP32；case3 的 StillMDModel 不安装此补丁。
LINEAR_PRECISION = "off"   # "off" | "fp32" | "fp16" | "bf16" | "auto"
CONFIG = InferenceConfig(
    execution="auto", optimization_profile="topology",
    linear_precision=LINEAR_PRECISION)


# ----------------------------------------------------------------- 小工具
def sync() -> None:
    """GPU 是异步的：只有在设备空闲时读墙钟才有意义。"""
    torch.cuda.synchronize()


class Timer:
    def __enter__(self):
        sync()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        sync()
        self.elapsed = time.perf_counter() - self.t0
        return False


def best(run) -> float:
    """重复 REPEATS 次取最快的一次（秒）。"""
    elapsed = []
    for _ in range(REPEATS):
        with Timer() as timer:
            run()
        elapsed.append(timer.elapsed)
    return min(elapsed)


def force_errors(predicted, reference) -> tuple[float, float]:
    """一组力的误差：(RMSE, max|ΔF|)，单位 meV/Å。"""
    delta = (np.asarray(predicted) - np.asarray(reference)) * 1000.0
    return float(np.sqrt((delta ** 2).mean())), float(np.abs(delta).max())


def rmse(a, b) -> float:
    delta = (np.asarray(a) - np.asarray(b)) * 1000.0
    return float(np.sqrt((delta ** 2).mean()))


def build_systems(group: int, cell: int):
    """这一轮要用的体系与 PBE 参考力：``group`` 把 SYSTEMS 重复几遍，``cell`` 每个做超胞。

    每轮都从磁盘重读并逐个 ``.copy()``：既保证上一轮的 MD 不会污染下一轮，也保证重复出来
    的体系是各自独立的对象。参考力直接从刚读出来的原子取（extxyz 自带 SinglePointCalculator），
    因为 ``Atoms.repeat`` 不带 calculator，超胞那几轮没有参考力，返回 ``None`` 跳过该栏。
    """
    base = [read(DATA / material / f"{frame}.extxyz") for material, frame in SYSTEMS]
    reference = None if cell > 1 else [atoms.get_forces() for atoms in base]
    systems = []
    for _ in range(group):
        for atoms in base:
            systems.append((atoms.repeat((cell, cell, 1)) if cell > 1 else atoms).copy())
    if reference is not None:      # 重复出来的体系和原体系逐一对齐
        reference = [reference[i % len(base)] for i in range(len(systems))]
    return systems, reference


# ----------------------------------------------------------------- 四个 caseMode
def case_serial(systems):
    """1：逐个体系跑单系统 GPU 图。构造（含图捕获）在计时之外，只比稳态步进。"""
    if len(systems) > 4:
        print(f"  （串行基线要为 {len(systems)} 个体系各捕获一张 CUDA 图，常驻显存随之上升）")
    engines = [
        GPUResidentMolecularDynamics(
            atoms.copy(), model_path=MODEL_PATH, model=MODEL, ensemble=ENSEMBLE,
            temperature=TEMPERATURE, timestep=TIMESTEP_FS, steps_per_launch=STEPS_PER_LAUNCH,
            config=CONFIG)
        for atoms in systems
    ]
    # GPUResidentMolecularDynamics 没有状态读数接口（gpu_md.py 里只有 run/close 这一类控制面），
    # 所以这一路不取初始力；「批处理没改物理」由 case 3/4 对 case 2 的一致性行回答。
    for engine in engines:      # 预热同时吃掉了每台引擎的图捕获
        engine.run(WARMUP_STEPS)

    def run():
        for engine in engines:
            engine.run(STEPS)

    def close():
        for engine in engines:
            engine.close()

    return "串行单系统 GPU 图", run, close, None


def case_torchsim(systems, *, stillmd: bool):
    """2 / 3：torch_sim 当宿主。stillmd=True 时求值走 fastmd 的 slot union。"""
    import torch_sim as ts
    # torch_sim 的积分器都是「工厂函数」：(*, model, dt, kT, ...) -> (init_fn, update_fn)，
    # 由 ts.integrate 负责调用。0.3.0 的 __init__ 只导出 nvt_langevin / npt_langevin / nve，
    # Nose-Hoover 链在子模块 torch_sim.integrators.nvt 里，得自己去拿。
    from torch_sim.integrators.nvt import nvt_nose_hoover

    integrators = {
        "nvt_langevin": ts.nvt_langevin,
        "nvt_nose_hoover": nvt_nose_hoover,
        "nve": getattr(ts, "nve", None),
    }
    if integrators.get(TS_INTEGRATOR) is None:
        raise SystemExit(f"未知或当前 torch_sim 不支持的 TS_INTEGRATOR={TS_INTEGRATOR!r}")
    integrator = integrators[TS_INTEGRATOR]

    from fastmd import load_adapter

    adapter = load_adapter(model=MODEL, model_path=MODEL_PATH, device=DEVICE)
    if stillmd:
        from stillmd_torchsim import tsMaceMLIPModel
        model = tsMaceMLIPModel(model=adapter, device=DEVICE, config=CONFIG)
    else:
        from torch_sim.models.mace import MaceModel
        model = MaceModel(model=adapter.module, device=DEVICE, dtype=torch.float32)

    def integrate(atoms, steps):
        # 宿主每次从当前这帧 Atoms 起重拼 SimState；返回最后的状态再转回 Atoms 续跑。
        state = ts.integrate(
            system=atoms, model=model, integrator=integrator, n_steps=steps,
            temperature=TEMPERATURE, timestep=TIMESTEP_FS / 1000.0)  # ps
        atoms = state.to_atoms()
        return list(atoms) if isinstance(atoms, (list, tuple)) else atoms

    # 初始几何上的力（PBE 参考只对这一帧成立，必须先取）
    state = ts.initialize_state(systems, torch.device(DEVICE), torch.float32)
    forces = [f.detach().cpu().numpy()
              for f in torch.split(model(state)["forces"], [len(a) for a in systems])]

    current = integrate(systems, WARMUP_STEPS)
    current = integrate(current, WARMUP_STEPS)   # 第二次才排除掉 lazy 编译/JIT

    def run():
        nonlocal current
        current = integrate(current, STEPS)

    def close():
        # MACEAdapter（fastmd/models/mace.py:254）没有 close：MACE 是纯 eager，没有要还原的补丁
        # 或显存池。有就调，没有就跳过——别的后端（orb/chgnet/matris）才有 close。
        for closable in (model, adapter):
            shutdown = getattr(closable, "close", None)
            if callable(shutdown):
                shutdown()

    title = "torch_sim + fastmd slot-union" if stillmd else "torch_sim 官方 MaceModel"
    return title, run, close, forces


def case_multi(systems):
    """4：fastmd 自己的多系统 MD，整步 CUDA 图。"""
    md = MultiSystemMolecularDynamics(
        MODEL, systems, model_path=MODEL_PATH, device=DEVICE, ensemble=ENSEMBLE,
        temperature=TEMPERATURE, timestep=TIMESTEP_FS, steps_per_launch=STEPS_PER_LAUNCH,
        seed=0, config=CONFIG)
    plan = md.linear_precision_summary()
    print(f"  [case4 precision] {format_precision_plan(plan)}", flush=True)
    forces = md.get_forces()      # 构造时已算过一次：初始几何上的力
    md.run(WARMUP_STEPS)

    def run():
        md.run(STEPS)

    return "MultiSystemMolecularDynamics", run, md.close, forces


def build(mode, systems):
    if mode == 1:
        return case_serial(systems)
    if mode == 2:
        return case_torchsim(systems, stillmd=False)
    if mode == 3:
        return case_torchsim(systems, stillmd=True)
    if mode == 4:
        return case_multi(systems)
    raise SystemExit(f"未知 caseMode {mode}")


# ----------------------------------------------------------------- 一轮 = 一种规模，跑完 MODES
def describe(systems) -> None:
    total = sum(len(atoms) for atoms in systems)
    spread = dict(Counter(len(atoms) for atoms in systems))
    formula = Counter(atoms.get_chemical_formula() for atoms in systems)
    print(f"[系统] {len(systems)} 个体系 / {total} 原子，原子数分布 {spread}，"
          f"化学式 {'、'.join(sorted(formula))}")


def run_round(systems, modes, reference) -> dict:
    """在给定体系上跑完 modes，打印并返回 {mode: 秒}。"""
    describe(systems)
    print(f"[口径] {len(modes)} 种跑法 × {STEPS} 步（预热 {WARMUP_STEPS} 步不计时，"
          f"取 {REPEATS} 次最快）；fastmd ensemble={ENSEMBLE}，"
          f"torch_sim integrator={TS_INTEGRATOR}，linear_precision={LINEAR_PRECISION!r}，"
          f"{TEMPERATURE:.0f} K，{TIMESTEP_FS} fs")
    aligned = ((ENSEMBLE == "nvt_nhc" and TS_INTEGRATOR == "nvt_nose_hoover")
               or (ENSEMBLE == "nve" and TS_INTEGRATOR == "nve"))
    if not aligned:
        print("  [注] fastmd 与 torch_sim 当前不是同一恒温器；跨后端的 step/s 属于端到端对比。"
              "要严格对齐，可同时设 ENSEMBLE='nve'、TS_INTEGRATOR='nve'。")
    print(flush=True)

    timings, forces, titles = {}, {}, {}
    for mode in modes:
        try:
            title, run, close, initial = build(mode, systems)
            try:
                timings[mode] = best(run)
            finally:
                close()
        except RuntimeError as error:   # 多半是规模拉太大、显存或槽位容量不够
            raise SystemExit(f"[case {mode}] 失败：{error}\n"
                             f"  规模调小再跑：减小 SWEEP 里这一组的倍数，或把 "
                             f"STEPS_PER_LAUNCH 调小。") from error
        forces[mode], titles[mode] = initial, title
        print(f"[case {mode}] {title:<28s} {timings[mode]:7.3f} s  "
              f"{STEPS / timings[mode]:7.1f} step/s", flush=True)
        torch.cuda.empty_cache()

    # ---- 速度：以 caseMode 1 串行为 1.0 ----
    base = timings.get(1)
    print(f"\n{'case':>4s}  {'跑法':<28s} {'墙钟(s)':>8s} {'step/s':>8s} "
          f"{'相对case1':>9s}")
    for mode in timings:
        ratio = f"{base / timings[mode]:6.2f}×" if base else "—"
        print(f"{mode:>4d}  {titles[mode]:<28s} {timings[mode]:8.3f} {STEPS / timings[mode]:8.1f} "
              f"{ratio:>9s}")

    # ---- 精度：初始几何上的力 ----
    if reference is not None:
        print(f"\n[精度] 初始几何上的力（meV/Å），参考 = extxyz 内嵌 PBE")
        print(f"{'case':>4s}  {'跑法':<28s} {'vs PBE RMSE':>12s} {'vs PBE max':>11s}")
        for mode in forces:
            if forces[mode] is None:
                print(f"{mode:>4d}  {titles[mode]:<28s} {'—（串行不取初始力）':>12s}")
                continue
            pairs = [force_errors(f, r) for f, r in zip(forces[mode], reference)]
            print(f"{mode:>4d}  {titles[mode]:<28s} "
                  f"{np.mean([p[0] for p in pairs]):12.2f} {max(p[1] for p in pairs):11.2f}")
    else:
        print("\n[精度] 这一轮没有 PBE 参考力（超胞的 Atoms.repeat 不带 calculator），跳过 vs PBE 两列")

    # 关键一行：批量求值 vs 单系统求值，数值是否一致
    if 2 in forces and 3 in forces:
        print(f"\n[一致性] fastmd slot-union vs torch_sim 官方 MACE：力 RMSE = "
              f"{np.mean([rmse(a, b) for a, b in zip(forces[3], forces[2])]):.4f} meV/Å")
    if 2 in forces and 4 in forces:
        print(f"[一致性] 多系统 MD vs torch_sim 官方 MACE：     力 RMSE = "
              f"{np.mean([rmse(a, b) for a, b in zip(forces[4], forces[2])]):.4f} meV/Å")
    print(f"[显存] 本轮峰值 {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB", flush=True)
    return timings


# ----------------------------------------------------------------- 主流程
def main():
    if not torch.cuda.is_available():
        raise SystemExit("四种入口都要 CUDA（整步图），torch_sim 那两种也按 CUDA 比")
    if not Path(MODEL_PATH).exists():
        raise SystemExit(f"找不到模型权重：{MODEL_PATH}")

    sweep = tuple(SWEEP) or ((1, 1),)
    modes = tuple(SWEEP_MODES or (MODES if len(sweep) == 1 else (1, 2, 4)))
    print(f"[扫描] {len(sweep)} 组规模 {sweep}；每组的 caseMode = {modes}")
    print("[提示] 看数字的顺序：先看「加速比」哪一列，再看「一致性」两行。"
          "一致性在 1e-2 meV/Å 量级（≈1e-5 eV/Å）就是 float32 舍入地板，"
          "说明多系统批处理只换了吞吐、没换物理。\n")

    summary = []
    for index, (group, cell) in enumerate(sweep, start=1):
        systems, reference = build_systems(group, cell)
        label = f"体系组×{group}，超胞 {cell}×{cell}×1"
        print("=" * 78)
        print(f"[轮 {index}/{len(sweep)}] {label}")
        print("=" * 78)
        torch.cuda.reset_peak_memory_stats()
        timings = run_round(systems, modes, reference)
        summary.append((label, len(systems), sum(len(a) for a in systems), timings))
        print()

    if len(summary) > 1:
        print("=" * 78)
        print("[规模扫描汇总]  报告 §4 的两条预测：体系越多加速比↑、单体系越大加速比↓")
        print("=" * 78)
        print(f"{'规模':<24s} {'体系':>4s} {'原子':>5s} {'case1 step/s':>12s} "
              f"{'case4 step/s':>12s} {'加速比':>7s}")
        for label, count, atoms, timings in summary:
            if 1 in timings and 4 in timings:
                print(f"{label:<24s} {count:>4d} {atoms:>5d} {STEPS / timings[1]:12.1f} "
                      f"{STEPS / timings[4]:12.1f} {timings[1] / timings[4]:6.2f}×")
            else:
                print(f"{label:<24s} {count:>4d} {atoms:>5d} {'—':>12s} {'—':>12s} {'—':>7s}")
        print("\n把这张表连同机器名一起贴回报告 §4，两条预测就有实测答案了。")


if __name__ == "__main__":
    main()
