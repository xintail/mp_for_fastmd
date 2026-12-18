"""多系统 NEB：M 个 image 各占一个槽位，一次模型调用算完全部 image 的能量与力。

学三件事：
  1. NEB 的「批量」是天然的——M 个 image 就是 M 个结构，一次 ``system_energy_derivative``
     算完，不需要 M 次单独调用（这正是 ``mytest-neb/docs/多系统MD对比报告.md`` §4 的下一步）；
  2. NEB 的算法全在宿主侧：improved tangent → 法向投影 → 弹簧力 → CI 爬坡 → FIRE 更新，
     模型只负责「给一批结构算能量和力」；
  3. 精度怎么量——初始几何上 ML 力 vs extxyz 内嵌的 PBE 参考力（meV/Å）。

数据：``mytest-neb/data/disp_struct/<材料>/disp_000.extxyz`` 与 ``disp_001.extxyz``
作为初态与末态。``mp-1000`` 的两个结构分别是 Te(0) 与 Ba(32) 沿 +x 位移 0.01 Å，
中间点更接近平衡态，所以这是**批量求值链路验证**，不是物理上有意义的反应路径或能垒
——见 ``mytest-neb/docs/NEB与声子方案.md`` §1.2。

直接跑（必须 CUDA）：
    python ./mytest-neb/src/neb_multi.py
"""
from __future__ import annotations

import itertools
import sys
import time
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
REPO_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(REPO_ROOT))    # 仓库根目录，允许 `python ./mytest-neb/src/neb_multi.py`
sys.path.insert(0, str(HERE))         # 同目录，允许 `from batch_eval import ...`
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch
from ase.io import read

from batch_eval import (
    CANDIDATE_SKIN,
    BatchEvaluator,
    format_precision_plan,
    install_linear_precision_for_batch,
)
from fastmd.models import load_adapter

# ----------------------------------------------------------------- 参数都写死在这里
MODEL = "mace"
MODEL_PATH = REPO_ROOT / "pretrained" / "mace" / "mace-small.model"
DATA = PROJECT_ROOT / "data" / "disp_struct"
MATERIAL = "mp-1000"          # BaTe，64 原子超胞，2 个位移结构
INITIAL = "disp_000"
FINAL = "disp_001"
N_IMAGES = 5                  # 含两端固定；中间 3 个可动
SPRING_K = 5.0                # eV/Å²，标准 NEB 默认
FMAX = 0.05                   # eV/Å，与 MultiSystemRelaxation 默认一致
MAX_STEPS = 500
CLIMBING = True               # CI-NEB：能量最高的 image 爬到鞍点
DEVICE = "cuda"
# 混合精度：改这一行就能 A/B（"off" | "fp32" | "fp16" | "bf16" | "auto"）。
# 本脚本 M=5 × 64 原子 = 320 行，远低于 2000 行拐点，所以默认 off（见方案 §5）。
LINEAR_PRECISION = "off"

# FIRE 参数
DT = 0.1
DT_MAX = 1.0
ALPHA = 0.1
N_MIN = 5
MAX_STEP = 0.2                # Å，单次 FIRE 更新的最大整体位移（与 ASE 默认一致）


# ----------------------------------------------------------------- NEB 算法（宿主侧）
_MIC_SHIFTS = np.asarray(
    list(itertools.product((-1.0, 0.0, 1.0), repeat=3)),
    dtype=np.float64,
)


def _mic_state(cell):
    """预计算一次晶胞逆矩阵和正交标记，供一轮 ``neb_forces`` 反复使用。"""
    if cell is None:
        return None
    cell_arr = np.asarray(cell, dtype=np.float64)
    inv_cell = np.linalg.inv(cell_arr)
    orthogonal = bool(np.allclose(
        cell_arr, np.diag(np.diag(cell_arr)), atol=1e-12, rtol=0.0))
    return cell_arr, inv_cell, orthogonal


def _mic_prepared(delta, state):
    """按已预算的晶胞参数求最小镜像位移，支持 (3,) 或 (N,3)。"""
    if state is None:
        return np.asarray(delta, dtype=np.float64)
    cell_arr, inv_cell, orthogonal = state
    arr = np.asarray(delta, dtype=np.float64)
    shape = arr.shape
    vectors = arr.reshape(-1, 3)
    frac = vectors @ inv_cell
    base = np.round(frac)
    if orthogonal:
        out = (frac - base) @ cell_arr
    else:
        # 对严重倾斜晶胞，27 个相邻镜像中取最短者（与 ASE find_mic 同义）
        candidates = (
            frac[:, None, :] - base[:, None, :] - _MIC_SHIFTS[None, :, :]
        ) @ cell_arr
        norm2 = np.einsum("nsi,nsi->ns", candidates, candidates)
        best = np.argmin(norm2, axis=1)
        out = candidates[np.arange(vectors.shape[0]), best]
    return out.reshape(shape)


def _mic(delta, cell):
    """最小镜像位移；``cell=None`` 时退回普通差值（用于无周期合成验证）。"""
    return _mic_prepared(delta, _mic_state(cell))


def _fmax(force):
    """单个 image 的收敛量：每个原子的力向量范数最大值（eV/Å）。"""
    force = np.asarray(force)
    return float(np.linalg.norm(force, axis=1).max()) if force.size else 0.0


def neb_forces(images, energies, forces, spring_k=SPRING_K, climbing=CLIMBING, cell=None):
    """improved tangent + 法向投影 + 弹簧力 + CI 爬坡。

    images: list[np.ndarray] (N,3)；energies: (M,)；forces: list[np.ndarray] (N,3)。
    cell: 周期晶胞；给定时切线、弹簧长度都用最小镜像（MIC）。
    返回 (neb_forces list[np.ndarray], tangent list[np.ndarray])。
    """
    m = len(images)
    mic_state = _mic_state(cell)
    # 相邻 image 差只算一次：improved tangent 和弹簧长度共用它们。
    steps = [_mic_prepared(images[i + 1] - images[i], mic_state) for i in range(m - 1)]
    lengths = [float(np.linalg.norm(s)) for s in steps]
    tangents = [np.zeros_like(images[0]) for _ in range(m)]
    for i in range(1, m - 1):
        d_plus = steps[i]
        d_minus = steps[i - 1]
        # improved tangent（Henkelman & Jónsson 2000，Eqs. 8-11）
        e_plus = energies[i + 1] - energies[i]
        e_minus = energies[i] - energies[i - 1]
        if energies[i + 1] > energies[i] > energies[i - 1]:
            t = d_plus
        elif energies[i + 1] < energies[i] < energies[i - 1]:
            t = d_minus
        else:
            de_max = max(abs(e_plus), abs(e_minus))
            de_min = min(abs(e_plus), abs(e_minus))
            if energies[i + 1] > energies[i - 1]:
                t = d_plus * de_max + d_minus * de_min
            else:
                t = d_plus * de_min + d_minus * de_max
        # 能量完全相等时 improved tangent 会给出零向量；退回端点连线方向。
        if np.linalg.norm(t) < 1e-12:
            n_plus = np.linalg.norm(d_plus)
            n_minus = np.linalg.norm(d_minus)
            if n_plus < 1e-12 or n_minus < 1e-12:
                continue
            t = d_plus / n_plus + d_minus / n_minus
        nt = np.linalg.norm(t)
        if nt > 1e-12:
            tangents[i] = t / nt

    # 能量最高的 image（CI 爬坡用）
    peak = int(np.argmax(energies[1:m - 1])) + 1 if m > 2 else -1

    out = [np.zeros_like(images[0]) for _ in range(m)]
    for i in range(1, m - 1):
        t = tangents[i]
        f = forces[i]
        # 法向力：去掉沿切向的分量
        f_perp = f - np.sum(f * t) * t
        # 弹簧力：沿切向，保持 image 间距
        d_plus = lengths[i]
        d_minus = lengths[i - 1]
        f_spring = spring_k * (d_plus - d_minus) * t
        if climbing and i == peak:
            # CI：把切向分量反号（F - 2 (F·τ) τ）
            out[i] = f - 2.0 * np.sum(f * t) * t if np.linalg.norm(t) > 0 else f
        else:
            out[i] = f_perp + f_spring
    return out, tangents


def fire_step(images, forces, velocity, dt, alpha, n_pos, dt_max=DT_MAX, n_min=N_MIN,
              max_step=MAX_STEP):
    """FIRE 更新（只动中间 image，两端固定）。返回 (新 images, 新 velocity, dt, alpha, n_pos)。"""
    # 速度更新
    for i in range(1, len(images) - 1):
        velocity[i] = velocity[i] + dt * forces[i]
    # 功率 P = F·v
    power = sum(float(np.sum(forces[i] * velocity[i])) for i in range(1, len(images) - 1))
    if power > 0.0:
        n_pos += 1
        # 速度沿力方向混合
        for i in range(1, len(images) - 1):
            fn = np.linalg.norm(forces[i])
            vn = np.linalg.norm(velocity[i])
            if fn > 1e-12 and vn > 1e-12:
                velocity[i] = (1.0 - alpha) * velocity[i] + alpha * (vn / fn) * forces[i]
        if n_pos > n_min:
            dt = min(dt * 1.1, dt_max)
            alpha *= 0.99
    else:
        n_pos = 0
        for i in range(1, len(images) - 1):
            velocity[i] = np.zeros_like(velocity[i])
        dt = max(dt * 0.5, 1e-4)
        alpha = ALPHA
    # 位置更新
    for i in range(1, len(images) - 1):
        dr = dt * velocity[i]
        norm_dr = np.linalg.norm(dr)
        if max_step is not None and norm_dr > max_step:
            dr = dr * (max_step / norm_dr)
        images[i] = images[i] + dr
    return images, velocity, dt, alpha, n_pos


# ----------------------------------------------------------------- 主流程
def load_endpoints():
    initial = read(DATA / MATERIAL / f"{INITIAL}.extxyz")
    final = read(DATA / MATERIAL / f"{FINAL}.extxyz")
    if len(initial) != len(final):
        raise ValueError(f"端点原子数不一致：{len(initial)} vs {len(final)}")
    if not np.array_equal(initial.get_atomic_numbers(), final.get_atomic_numbers()):
        raise ValueError("端点原子序数/顺序不一致")
    if not np.allclose(initial.get_cell().array, final.get_cell().array, atol=1e-6):
        raise ValueError("端点晶胞不一致；当前 NEB 仅支持固定晶胞")
    return initial, final


def interpolate(initial, final, n_images):
    """沿最小镜像位移线性插值出 n_images 个 image（含两端）。"""
    if n_images < 3:
        raise ValueError("NEB 至少需要 3 个 image（两端固定，至少 1 个可动）")
    p0 = initial.get_positions()
    p1 = final.get_positions()
    delta = _mic(p1 - p0, initial.get_cell())
    images = []
    for k in range(n_images):
        if k == 0:
            images.append(initial.copy())
            continue
        if k == n_images - 1:
            images.append(final.copy())
            continue
        frac = k / (n_images - 1)
        atoms = initial.copy()
        atoms.set_positions(p0 + frac * delta)
        images.append(atoms)
    return images


def force_errors(predicted, reference):
    """一组力的误差：返回 (RMSE, max|ΔF|)，单位 meV/Å。"""
    delta = (np.asarray(predicted) - np.asarray(reference)) * 1000.0
    return float(np.sqrt((delta ** 2).mean())), float(np.abs(delta).max())


def solve_path(evaluator, images, energies, forces):
    velocity = [np.zeros_like(im.get_positions()) for im in images]
    dt, alpha, n_pos = DT, ALPHA, 0
    history = []          # (step, max|F_neb|, per-image max|F_neb|, energies)
    cell = images[0].get_cell()
    converged = False
    steps_done = 0
    for step in range(MAX_STEPS + 1):
        positions = [im.get_positions() for im in images]
        neb_f, _ = neb_forces(positions, energies, forces, cell=cell)
        per_image = [_fmax(neb_f[i]) for i in range(1, len(images) - 1)]
        fmax_now = max(per_image) if per_image else 0.0
        history.append((step, fmax_now, per_image, energies.copy()))
        if fmax_now < FMAX:
            converged = True
            steps_done = step
            print(f"[收敛] 第 {step} 次检查 max|F_neb| = {fmax_now:.4f} < {FMAX}")
            break
        if step == MAX_STEPS:
            break
        # FIRE 更新位置并重新求值
        new_positions, velocity, dt, alpha, n_pos = fire_step(
            positions, neb_f, velocity, dt, alpha, n_pos)
        for i in range(1, len(images) - 1):
            images[i].set_positions(new_positions[i])
        energies, forces = evaluator.evaluate(images)
        steps_done = step + 1
    return energies, history, steps_done, converged


def _run_neb(adapter, initial, final):
    evaluator = BatchEvaluator(adapter, DEVICE, candidate_skin=CANDIDATE_SKIN)
    images = interpolate(initial, final, N_IMAGES)
    # ---- 1. 精度：初始几何上 ML 力 vs PBE 参考力 ----
    started = time.perf_counter()
    energies, forces = evaluator.evaluate(images)
    torch.cuda.synchronize()
    print(f"\n[首次求值] {time.perf_counter() - started:.2f} s（含建图与容量分配）")

    # 批量 vs 逐个求值：验证 slot union 没有改变数值
    serial_e = np.empty(N_IMAGES)
    serial_f = []
    for index, image in enumerate(images):
        e_single, f_single = evaluator.evaluate([image])
        serial_e[index] = e_single[0]
        serial_f.append(f_single[0])
    delta_f = np.concatenate([
        (forces[i] - serial_f[i]) * 1000.0 for i in range(N_IMAGES)
    ])
    print(f"[一致性] 批量 vs 逐个：max|ΔE| = {np.abs(energies - serial_e).max():.3e} eV，"
          f"力 RMSE = {np.sqrt((delta_f ** 2).mean()):.4f} meV/Å")

    rmse, worst = force_errors(forces[0], initial.get_forces())
    print(f"[精度] 初态 ML 力 vs PBE 参考力：RMSE {rmse:.2f} meV/Å，max {worst:.2f} meV/Å")

    # ---- 2. NEB 迭代 ----
    cell = images[0].get_cell()
    started = time.perf_counter()
    energies, history, steps_done, converged = solve_path(evaluator, images, energies, forces)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    if not converged:
        print(f"[未收敛] {MAX_STEPS} 步后 max|F_neb| = {history[-1][1]:.4f}")
    if steps_done > 0:
        print(f"[NEB] {steps_done} 次更新 / {len(history)} 次求力 / {elapsed:.2f} s "
              f"= {steps_done / max(elapsed, 1e-12):.2f} step/s")
    else:
        print(f"[NEB] 初始路径即满足收敛判据（0 次更新，{len(history)} 次求力）")

    # ---- 3. 结果 ----
    final_per_image = history[-1][2]
    print(f"\n{'image':>6s} {'E (eV)':>12s} {'ΔE (meV)':>12s} {'max|F_neb|':>12s}")
    for i in range(N_IMAGES):
        if i in (0, N_IMAGES - 1):
            fmax_i = "fixed"
        else:
            fmax_i = f"{final_per_image[i - 1]:.4f}"
        print(f"{i:6d} {energies[i]:12.6f} {(energies[i] - energies[0]) * 1000:12.3f} "
              f"{fmax_i:>12s}")

    peak_global = int(np.argmax(energies))
    interior_max = float(energies[1:-1].max()) if N_IMAGES > 2 else float("nan")
    forward = float(energies.max() - energies[0])
    reverse = float(energies.max() - energies[-1])
    print(f"\n[能量] E0={energies[0]:.6f} eV  Ef={energies[-1]:.6f} eV  "
          f"路径最高点=image {peak_global} ({energies[peak_global]:.6f} eV)")
    print(f"[能量] max_interior - E0 = {(interior_max - energies[0]) * 1000:.3f} meV；"
          f"max(E)-E0 = {forward * 1000:.3f} meV；max(E)-Ef = {reverse * 1000:.3f} meV")
    if 0 < peak_global < N_IMAGES - 1:
        print(f"[鞍点] 路径内部 image {peak_global} 为最高点；该点可用于 CI-NEB 爬坡。")
    else:
        print("[说明] 路径最高点在固定端点上，内部没有高于端点的鞍点；"
              "当前数据只用于验证多 image 批量求值链路，不能给出物理能垒。")

    # ---- 4. 出图 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = PROJECT_ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 能量曲线
    plt.figure(figsize=(6, 4))
    plt.plot(range(N_IMAGES), (energies - energies[0]) * 1000, "o-")
    plt.axhline(0.0, color="gray", lw=0.8, ls=":")
    plt.xlabel("image index")
    plt.ylabel("ΔE vs image 0 (meV)")
    plt.title(f"NEB energy profile ({MATERIAL}, {N_IMAGES} images, link validation)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "neb_barrier.png", dpi=150)
    plt.close()

    # 收敛曲线
    plt.figure(figsize=(6, 4))
    plt.semilogy([h[0] for h in history],
                 [max(h[1], 1e-12) for h in history], "o-")
    plt.axhline(FMAX, color="tab:red", ls="--", lw=1, label=f"fmax = {FMAX}")
    plt.xlabel("step")
    plt.ylabel("max atom |F_neb| (eV/Å)")
    plt.title("NEB convergence")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "neb_convergence.png", dpi=150)
    plt.close()

    # 路径：各 image 的 MIC RMSD vs 初态
    p0 = initial.get_positions()
    rmsd = []
    mic_state = _mic_state(cell)
    for im in images:
        disp = _mic_prepared(im.get_positions() - p0, mic_state)
        rmsd.append(float(np.sqrt((disp ** 2).sum(1).mean())))
    plt.figure(figsize=(6, 4))
    plt.plot(range(N_IMAGES), rmsd, "o-")
    plt.xlabel("image index")
    plt.ylabel("MIC RMSD vs initial (Å)")
    plt.title("NEB path")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "neb_path.png", dpi=150)
    plt.close()

    print(f"\n[图] 已写 {fig_dir}/neb_barrier.png, neb_convergence.png, neb_path.png")


def main():
    if not torch.cuda.is_available():
        raise SystemExit("NEB 需要 CUDA 设备")
    if not Path(MODEL_PATH).exists():
        raise SystemExit(f"找不到模型权重：{MODEL_PATH}")

    initial, final = load_endpoints()
    delta = _mic(final.get_positions() - initial.get_positions(), initial.get_cell())
    print(f"[数据] {MATERIAL}  {initial.get_chemical_formula()}  {len(initial)} 原子")
    print(f"  初态 {INITIAL}  末态 {FINAL}  位移 RMSD = "
          f"{np.sqrt((delta ** 2).sum(1).mean()):.4f} Å；最大单原子位移 = "
          f"{np.linalg.norm(delta, axis=1).max():.4f} Å")
    print(f"[NEB] {N_IMAGES} 个 image（含两端固定），spring_k={SPRING_K}，"
          f"fmax={FMAX}（逐原子向量范数），climbing={CLIMBING}")

    from fastmd.config import InferenceConfig, resolve_config

    resolved = resolve_config(InferenceConfig(linear_precision=LINEAR_PRECISION))
    union_rows = N_IMAGES * len(initial)
    with resolved.scope():
        adapter = load_adapter(
            MODEL, model_path=str(MODEL_PATH), device=DEVICE,
            optimization_profile=resolved.optimization_profile)
        guard = install_linear_precision_for_batch(
            adapter, resolved, union_rows=union_rows)
        print(f"[模型] {MODEL} ({Path(MODEL_PATH).name})")
        with guard:
            plan = guard.manifest()
            print(f"[混合精度] {format_precision_plan(plan)} union_rows={union_rows}")
            _run_neb(adapter, initial, final)


if __name__ == "__main__":
    main()
