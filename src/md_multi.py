"""多系统 MD 最小示例：三个不同材料各占一个槽位，同批推进，一次模型调用算完全部体系。

学三件事：
  1. 调用有多简单——一个 ``with``、一个 ``run(steps)``，没有循环、没有手工拼图；
  2. 三个体系同批但互不干扰——各自的晶胞、原子数、热浴；批处理只改「一次算几个」，
     不改物理（引擎在构造时自检「联合批量 vs 逐个单独算」，不一致就抛 NegotiationError）；
  3. 精度怎么量——初始几何上 ML 力 vs extxyz 里内嵌的 PBE 参考力（meV/Å）；
  4. 混合精度怎么开——顶部 ``LINEAR_PRECISION`` 一行，改完直接重跑就是 A/B。

数据：``mytest-neb/data/disp_struct/<材料>/disp_000.extxyz``，每个文件自带 PBE 的
能量/力/应力，所以「精度对比」不需要另找参考。
产出：无图，只有终端输出。

直接跑（必须 CUDA）：
    python ./mytest-neb/src/md_multi.py
"""
from __future__ import annotations

import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
REPO_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO_ROOT))  # 仓库根目录，允许 `python ./mytest-neb/src/md_multi.py`
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch
from ase.io import read

from batch_eval import format_precision_plan
from fastmd import CapacityConfig, InferenceConfig, MultiSystemMolecularDynamics

# ----------------------------------------------------------------- 参数都写死在这里
MODEL = "mace"
MODEL_PATH = REPO_ROOT / "pretrained" / "mace" / "mace-small.model"
DATA = PROJECT_ROOT / "data" / "disp_struct"
SYSTEMS = [("mp-12621", "disp_000"), ("mp-16777", "disp_000"), ("mp-886", "disp_000")]
STEPS = 50              # 总步数，必须是 steps_per_launch 的整数倍
STEPS_PER_LAUNCH = 10   # 每张 CUDA 图里装几步（一个「窗口」）
TEMPERATURE = 300.0     # K
TIMESTEP = 1.0          # fs
DEVICE = "cuda"
# 混合精度：改这一行就能 A/B（"off" | "fp32" | "fp16" | "bf16" | "auto"）。
# 三个体系合计 316 原子，低于 auto 的 2000 行门槛，因此默认 off；
# 显式 fp16/bf16 会强制安装，但必须用本机 step/s 与误差实测判断是否值得。
LINEAR_PRECISION = "off"
# CapacityConfig.u_step 是邻接对数容量的增长档位（pair 数），不是混合精度行数阈值；
# linear_precision="auto" 只读取 InferenceConfig.linear_precision_min_union_rows（默认 2000 行）。
U_STEP = 512


def load_systems():
    """读三个材料各一个位移结构，返回 (Atoms 列表, 名字列表)。"""
    systems, names = [], []
    for material, frame in SYSTEMS:
        atoms = read(DATA / material / f"{frame}.extxyz")
        systems.append(atoms)
        names.append(material)
    return systems, names


def force_errors(predicted, reference):
    """一组力的误差：返回 (RMSE, max|ΔF|)，单位 meV/Å。"""
    delta = (np.asarray(predicted) - np.asarray(reference)) * 1000.0
    return float(np.sqrt((delta ** 2).mean())), float(np.abs(delta).max())


def main():
    if not torch.cuda.is_available():
        raise SystemExit("MultiSystemMolecularDynamics 是整步 CUDA 图，需要 CUDA 设备")
    if not Path(MODEL_PATH).exists():
        raise SystemExit(f"找不到模型权重：{MODEL_PATH}")

    systems, names = load_systems()
    print(f"[系统] {len(systems)} 个体系，模型 {MODEL} ({Path(MODEL_PATH).name})")
    for name, atoms in zip(names, systems):
        print(f"  {name:>10s}  {atoms.get_chemical_formula():>12s}  {len(atoms):4d} 原子  "
              f"体积 {atoms.get_volume():8.2f} Å³")

    config = InferenceConfig(linear_precision=LINEAR_PRECISION,
                             capacity=CapacityConfig(u_step=U_STEP))
    print(f"[配置] linear_precision={LINEAR_PRECISION!r}  capacity.u_step={U_STEP}")

    # 构造 = 装模型 + 自检 + 建槽位 + 建图 + 捕获 CUDA 图，所以计时单独算
    started = time.perf_counter()
    with MultiSystemMolecularDynamics(
            MODEL, systems, model_path=str(MODEL_PATH), device=DEVICE,
            ensemble="nvt_nhc", temperature=TEMPERATURE, timestep=TIMESTEP,
            steps_per_launch=STEPS_PER_LAUNCH, seed=0, config=config) as md:
        torch.cuda.synchronize()
        print(f"\n[构造] {time.perf_counter() - started:.2f} s（含自检与图捕获）")

        # ---- 1. 精度：初始几何上已经算过一次力，直接拿来和 PBE 参考比 ----
        # 注意用「跑之前」的力：MD 一开跑几何就变了，参考力只对输入几何成立。
        forces = md.get_forces()
        energies = md.potential_energies().numpy()
        print(f"\n{'材料':>10s} {'原子':>5s} {'力 RMSE':>10s} {'力 max':>10s} {'E/N':>10s}   (meV/Å, meV/atom)")
        for index, (name, atoms, f) in enumerate(zip(names, systems, forces)):
            rmse, worst = force_errors(f, atoms.get_forces())
            print(f"{name:>10s} {len(atoms):5d} {rmse:10.2f} {worst:10.2f} "
                  f"{energies[index] / len(atoms) * 1000:10.3f}")

        # ---- 2. 推进 ----
        conserved0 = md.conserved_energies().numpy()
        started = time.perf_counter()
        md.run(STEPS)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started

        # ---- 3. 状态：每个体系一个数 ----
        temperatures = md.temperatures().numpy()
        potential = md.potential_energies().numpy()
        conserved = md.conserved_energies().numpy()
        print(f"\n[MD] {STEPS} 步 / {elapsed:.2f} s = {STEPS / elapsed:.1f} step/s"
              f"（{len(systems)} 个体系合计 {sum(len(a) for a in systems)} 原子）")
        print(f"{'材料':>10s} {'T (K)':>8s} {'E_pot':>12s} {'E_cons':>14s}")
        for index, name in enumerate(names):
            print(f"{name:>10s} {temperatures[index]:8.2f} {potential[index]:12.4f} "
                  f"{conserved[index]:14.6f}")
        # 不同材料的势能零点/原子数不同，不能拿体系 0 的 E_cons 和体系 1/2 直接相减。
        # 守恒量只能在同一体系自己的时间轴上比较：E_cons(final) - E_cons(initial)。
        conserved_drift_meV = (conserved - conserved0) * 1000.0
        print("  各体系守恒量漂移 E_cons(final)-E_cons(initial) (meV): "
              + ", ".join(f"{name}={drift:.3f}"
                          for name, drift in zip(names, conserved_drift_meV)))

        # ---- 4. 引擎自己记的东西：批次怎么排、容量多大、捕获几次 ----
        stats = md.stats()
        print(f"\n[布局] 每个 union 的槽位: {stats['unions']}  slot_atoms={stats['slot_atoms']}"
              f"  atoms={stats['atoms']}")
        print(f"[容量] 对数容量 {stats['u_capacity']}  最大边数 {stats['max_edge_count']}"
              f"  填充率 {[round(x, 3) for x in stats['capacity_fill']]}")
        print(f"[捕获] recaptures={stats['recaptures']}  capture_seconds={stats['capture_seconds']}"
              f"  windows={stats['launches']}  fallback={stats['fallback_windows']}")
        plan = md.linear_precision_summary()
        print(f"[精度] {format_precision_plan(plan)}")

    print("\n完成。要点：三个体系各自独立的 cell / 原子数 / 热浴，"
          "但每步只有一次建图 + 一次模型调用 + 一次反传。")


if __name__ == "__main__":
    main()
