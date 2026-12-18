"""批量声子：一批位移结构各占一个槽位，一次模型调用算完全部力，再拼力常数 → 频率。

数据：``mytest-neb/data/disp_struct/<材料>/disp_*.extxyz``（自带 PBE 的 forces）。

每个 extxyz 是相对同一参考结构、只位移一个原子的有限位移结构。脚本先从整批结构恢复
参考结构（周期边界下用最小镜像），再用最小二乘把同一原子的多条位移合成为力常数：

    F_i = -Φ_{i,j} u_j          （u_j 可以是任意方向，不要求与坐标轴对齐）

``mp-1000`` 只有两条位移：Te(0) 与 Ba(32) 各沿 +x 移动 0.01 Å。直接有限差分只确定这两个
原子的 x 响应；脚本另外用 spglib 找到超胞对称操作，把已知位移响应扩展到整个超胞，得到
完整力常数与完整声子谱，再与 ``data/pbe/mp-1000.yaml`` 的 phonopy 参考对账。

数据不是 NEB 端点：每个材料的位移结构都位于同一个平衡参考附近，因此这里只做批量求值、
力常数与声子链路优化。

直接跑（必须 CUDA）：
    python ./mytest-neb/src/phonon_batch.py
"""
from __future__ import annotations

import csv
import sys
import time
import warnings
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
REPO_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(REPO_ROOT))    # 仓库根目录，允许 `python ./mytest-neb/src/phonon_batch.py`
sys.path.insert(0, str(HERE))         # 同目录，允许 `from batch_eval import ...`
warnings.filterwarnings("ignore", category=FutureWarning)

import numpy as np
import torch
from ase.io import read

try:
    import spglib
except ImportError:  # pragma: no cover - pyg311 里已安装
    spglib = None

from batch_eval import (
    BatchEvaluator,
    format_precision_plan,
    install_linear_precision_for_batch,
)
from fastmd.models import load_adapter

# ----------------------------------------------------------------- 参数都写死在这里
MODEL = "mace"
MODEL_PATH = REPO_ROOT / "pretrained" / "mace" / "mace-small.model"
DATA = PROJECT_ROOT / "data" / "disp_struct"
PBE_CSV = PROJECT_ROOT / "data" / "pbe.csv"
MATERIAL = "mp-1000"
DEVICE = "cuda"
LINEAR_PRECISION = "off"      # "off" | "fp32" | "fp16" | "bf16" | "auto"

THZ = 15.633302               # sqrt(1 eV / A^2 / amu) -> THz
K_PER_THZ = 47.9924           # pbe.csv 的 max_freq / avg_freq 单位是 K
POSITION_TOL = 1e-5           # Å：判断两个周期像是否同一位置
DISPLACEMENT_AMP = 0.01       # Å：本数据集的有限位移幅度
DISPLACEMENT_TOL = 2e-4       # Å：位移幅度校验容差
SYMPREC = 1e-4                # Å：spglib 对称性识别容差
REPEAT = 5

_AXES = np.eye(3, dtype=np.float64)
_DIRECTIONS = np.vstack([_AXES, -_AXES])
_FRAC_GRID = 1_000_000


# ----------------------------------------------------------------- 周期几何与参考结构
def _mic_delta(delta, inv_cell, cell):
    """把笛卡尔差值换成按晶胞折回的最小镜像位移（支持单个向量或 (N,3)）。"""
    frac = np.asarray(delta, dtype=np.float64) @ inv_cell
    frac -= np.round(frac)
    return frac @ cell


def _fractional_codes(frac):
    """把 (N,3) 周期分数坐标量化成 int64 键，用于快速对称操作原子映射。"""
    rounded = np.round(np.asarray(frac, dtype=np.float64) * _FRAC_GRID).astype(np.int64)
    rounded %= _FRAC_GRID
    return (rounded[:, 0] * _FRAC_GRID + rounded[:, 1]) * _FRAC_GRID + rounded[:, 2]


def _validate_structures(structures):
    if not structures:
        raise ValueError("没有位移结构")
    first = structures[0]
    cell = np.asarray(first.get_cell().array, dtype=np.float64)
    numbers = np.asarray(first.get_atomic_numbers(), dtype=np.int64)
    for index, atoms in enumerate(structures[1:], start=1):
        if len(atoms) != len(first):
            raise ValueError(f"第 {index} 个结构原子数不同：{len(atoms)} vs {len(first)}")
        if not np.array_equal(atoms.get_atomic_numbers(), numbers):
            raise ValueError(f"第 {index} 个结构原子序数/顺序不同")
        if not np.allclose(atoms.get_cell().array, cell, atol=1e-6):
            raise ValueError(f"第 {index} 个结构晶胞不同")
    return cell, numbers


def _symmetry_ops_count(cell, frac, numbers):
    """候选参考结构的对称操作数；无 spglib 时返回 0，只用方向先验消歧。"""
    if spglib is None:
        return 0
    best = 0
    # 精确结构通常在 symprec=1e-4 一次就给出完整空间群；只有 P1（1 个操作）或失败时
    # 才继续放宽/收紧，避免对每个候选重复跑 4 次 spglib。
    for prec in (1e-4, 1e-5, 1e-3, 1e-2):
        try:
            sym = spglib.get_symmetry(
                (np.asarray(cell, float), np.asarray(frac, float),
                 np.asarray(numbers, int)), symprec=prec)
        except Exception:  # spglib 对退化/非法输入抛多种异常
            sym = None
        if sym is not None and "rotations" in sym:
            count = len(sym["rotations"])
            if count > 1:
                return count
            best = max(best, count)
    return best


def _direction_score(vectors):
    """消歧用的弱先验：优先 +x/+y/+z 的有限位移，其次偏好正分量。"""
    score = 0.0
    for vector in vectors:
        norm = float(np.linalg.norm(vector))
        if norm < 1e-12:
            continue
        matched = False
        for axis in range(3):
            if np.linalg.norm(vector - DISPLACEMENT_AMP * _AXES[axis]) < 4 * DISPLACEMENT_TOL:
                score += 10.0 - axis
                matched = True
                break
        if not matched:
            score += float(np.sum(vector / norm))
    return score


def _moved_from_reference(P, ref, inv_cell, cell):
    """返回每个结构相对参考的位移原子列表：[(moved_index, u, |u|), ...]。"""
    delta = _mic_delta(P - ref[None, :, :], inv_cell, cell)
    norms = np.linalg.norm(delta, axis=2)
    out = []
    for s in range(P.shape[0]):
        moved = np.where(norms[s] > POSITION_TOL)[0]
        out.append([(int(n), delta[s, n], float(norms[s, n])) for n in moved])
    return out


def _single_moved(moved_per_structure, n_structures, amp=DISPLACEMENT_AMP):
    """校验“每个文件恰好位移一个原子、幅度一致”，返回规范化的 moved 列表。"""
    valid = True
    flat = []
    for moved in moved_per_structure:
        if len(moved) != 1:
            return None, False
        index, vector, norm = moved[0]
        if abs(norm - amp) > DISPLACEMENT_TOL:
            return None, False
        flat.append((index, vector, norm))
    return flat, valid


def _infer_reference(structures):
    """从有限位移结构恢复参考结构，并识别每个文件的位移原子与位移向量。

    规则来自数据本身：
      * S >= 3：每个原子在所有结构里取出现次数最多的周期等价位置；再反复利用
        “一个结构只位移一个原子”，把命中的结构其余原子位置填成参考。
      * S == 2：枚举满足“每个文件只动一个原子且幅度为 0.01 Å”的候选参考，优先选
        对称操作最多的候选（真实平衡结构恢复晶体对称性），对称性相同再按方向先验选。
      * S == 1：单个位移文件无法从几何唯一确定参考；用 spglib 枚举“把某个原子沿
        ±x/±y/±z 移回 0.01 Å”的候选，选对称性最高者。无 spglib 时拒绝推断。
    """
    cell, numbers = _validate_structures(structures)
    inv_cell = np.linalg.inv(cell)
    P = np.stack([np.asarray(a.get_positions(), dtype=np.float64) for a in structures])
    S, N, _ = P.shape

    if S == 1:
        candidates = []
        for atom in range(N):
            for direction in _DIRECTIONS:
                ref = P[0].copy()
                ref[atom] -= DISPLACEMENT_AMP * direction
                moved_list, valid = _single_moved(
                    _moved_from_reference(P, ref, inv_cell, cell), S)
                if not valid:
                    continue
                sym_ops = _symmetry_ops_count(cell, ref @ inv_cell, numbers)
                candidates.append((sym_ops, _direction_score([m[1] for m in moved_list]),
                                   ref, moved_list))
        if not candidates:
            raise ValueError("只有一个位移结构，且无法生成合法候选参考")
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        best = candidates[0]
        if best[0] <= 1:
            raise ValueError("只有一个位移结构且对称性无法消歧；请提供未位移参考结构")
        return best[2], best[3]

    if S == 2:
        diff = _mic_delta(P[1] - P[0], inv_cell, cell)
        varying = np.where(np.linalg.norm(diff, axis=1) > POSITION_TOL)[0]
        candidates = []
        if len(varying) == 2:
            for first_moved, second_moved in ((varying[0], varying[1]),
                                              (varying[1], varying[0])):
                ref = P[0].copy()
                ref[first_moved] = P[1, first_moved]
                ref[second_moved] = P[0, second_moved]
                moved_list, valid = _single_moved(
                    _moved_from_reference(P, ref, inv_cell, cell), S)
                if valid:
                    sym_ops = _symmetry_ops_count(cell, ref @ inv_cell, numbers)
                    candidates.append((sym_ops, _direction_score([m[1] for m in moved_list]),
                                       ref, moved_list))
        elif len(varying) == 1:
            atom = int(varying[0])
            seen = set()
            for base in (P[0, atom], P[1, atom]):
                for direction in _DIRECTIONS:
                    ref = P[0].copy()
                    ref[atom] = base - DISPLACEMENT_AMP * direction
                    key = tuple(np.round(ref[atom], 7))
                    if key in seen:
                        continue
                    seen.add(key)
                    moved_list, valid = _single_moved(
                        _moved_from_reference(P, ref, inv_cell, cell), S)
                    if valid:
                        sym_ops = _symmetry_ops_count(cell, ref @ inv_cell, numbers)
                        candidates.append((sym_ops, _direction_score([m[1] for m in moved_list]),
                                           ref, moved_list))
        if not candidates:
            raise ValueError("两个位移结构无法恢复满足“单原子 0.01 Å 位移”的参考结构")
        candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
        best = candidates[0]
        return best[2], best[3]

    # S >= 3：多数位置 + 单原子位移约束传播
    ref = np.full((N, 3), np.nan, dtype=np.float64)
    known = np.zeros(N, dtype=bool)
    for atom in range(N):
        pts = P[:, atom]
        best_count = 0
        best_pos = None
        tied = False
        for s in range(S):
            delta = _mic_delta(pts - pts[s], inv_cell, cell)
            count = int((np.linalg.norm(delta, axis=1) < POSITION_TOL).sum())
            if count > best_count:
                best_count, best_pos, tied = count, pts[s], False
            elif (count == best_count and best_pos is not None
                  and np.linalg.norm(_mic_delta(pts[s] - best_pos, inv_cell, cell))
                  > POSITION_TOL):
                tied = True
            if count > S // 2:
                break
        if best_count >= 1 and not tied:
            ref[atom] = best_pos
            known[atom] = True

    for _ in range(N):
        changed = False
        for s in range(S):
            diffs = [
                n for n in range(N)
                if known[n] and np.linalg.norm(
                    _mic_delta(P[s, n] - ref[n], inv_cell, cell)) > POSITION_TOL
            ]
            if len(diffs) > 1:
                raise ValueError(f"第 {s} 个结构相对已知参考有多个位移原子：{diffs[:5]}")
            if len(diffs) != 1:
                continue
            moved_atom = diffs[0]
            for n in range(N):
                if n == moved_atom:
                    continue
                if not known[n]:
                    ref[n] = P[s, n]
                    known[n] = True
                    changed = True
                else:
                    if np.linalg.norm(_mic_delta(
                            P[s, n] - ref[n], inv_cell, cell)) > POSITION_TOL:
                        raise ValueError(f"第 {s} 个结构的原子 {n} 与参考位置冲突")
        if not changed:
            break

    if not known.all():
        missing = np.where(~known)[0]
        raise ValueError(f"无法从位移结构恢复全部参考原子位置：缺失 {missing[:10].tolist()}")
    moved_per_structure = _moved_from_reference(P, ref, inv_cell, cell)
    moved_list, valid = _single_moved(moved_per_structure, S)
    if not valid:
        counts = [(s, len(m)) for s, m in enumerate(moved_per_structure) if len(m) != 1]
        raise ValueError(f"位移结构不满足“每文件单原子 0.01 Å 位移”：{counts[:10]}")
    return ref, moved_list


def load_displacements(material):
    """读一个材料的全部位移结构，返回 (参考结构, [(位移向量, 位移原子, 结构), ...])。"""
    folder = DATA / material
    files = sorted(folder.glob("disp_*.extxyz"))
    if not files:
        raise SystemExit(f"找不到位移结构：{folder}")
    structures = [read(path) for path in files]
    ref_pos, moved = _infer_reference(structures)
    ref = structures[0].copy()
    ref.set_positions(ref_pos)
    out = [(vector, index, atoms)
           for (index, vector, _norm), atoms in zip(moved, structures)]
    return ref, out


# ----------------------------------------------------------------- 力常数
def build_force_constants(ref, displacements, forces_list, *, return_ranks=False):
    """最小二乘拼力常数：对每个位移原子 j 解 ``-F = U @ Φ[:, j]^T``。

    返回 ``fc (N, N, 3, 3)``。当同一原子有 ±u 或多方向位移时，最小二乘自动平均/合成，
    不会像逐条相加那样把 ±u 的结果翻倍；多分量斜向位移也会按完整 3 维向量求解。
    ``return_ranks=True`` 时同时返回每个原子列的可辨识秩（0..3）。
    """
    n = len(ref)
    fc = np.zeros((n, n, 3, 3), dtype=np.float64)
    ranks = np.zeros(n, dtype=int)
    groups = defaultdict(list)
    for (vector, moved, _atoms), forces in zip(displacements, forces_list):
        groups[int(moved)].append(
            (np.asarray(vector, dtype=np.float64).reshape(3),
             np.asarray(forces, dtype=np.float64)))

    for moved, items in groups.items():
        U = np.stack([u for u, _f in items])        # (k, 3)
        F = np.stack([f for _u, f in items])        # (k, N, 3)
        ranks[moved] = int(np.linalg.matrix_rank(U, tol=1e-8))
        Y = -F.reshape(len(items), -1)              # (k, N*3)
        X, *_ = np.linalg.lstsq(U, Y, rcond=None)   # (3, N*3): X[beta, i*3+alpha]
        fc[:, moved] = X.reshape(3, n, 3).transpose(1, 2, 0)
    return (fc, ranks) if return_ranks else fc


def reconstruct_full_force_constants(ref, displacements, forces_list, symprec=SYMPREC):
    """用 spglib 对称性把有限位移响应扩展到整个超胞，返回完整 FC。

    对应关系：对空间群操作 (R, t)，笛卡尔旋转 ``M = cell^{-1} R^T cell``，位移和力
    都按 ``v' = v @ M`` 变换；把所有对称像的观测按目标原子列累正规方程后，每列解一个
    3×3 最小二乘。最后施加平移不变（声学求和）并做互易对称化，与 phonopy 的输出口径一致。
    """
    if spglib is None:
        raise RuntimeError("完整力常数重构需要 spglib；请安装或只用直接有限差分列")

    cell = np.asarray(ref.get_cell().array, dtype=np.float64)
    frac = np.asarray(ref.get_scaled_positions(wrap=True), dtype=np.float64)
    numbers = np.asarray(ref.get_atomic_numbers(), dtype=np.int64)
    permutations, matrices, used_prec = _symmetry_map(
        cell.tobytes(), frac.tobytes(), numbers.tobytes(), symprec)
    return _apply_symmetry(displacements, forces_list, permutations, matrices, used_prec)


@lru_cache(maxsize=64)
def _symmetry_map(cell_bytes, frac_bytes, number_bytes, symprec):
    cell = np.frombuffer(cell_bytes, dtype=np.float64).reshape(3, 3)
    frac = np.frombuffer(frac_bytes, dtype=np.float64).reshape(-1, 3)
    numbers = np.frombuffer(number_bytes, dtype=np.int64)
    inv_cell = np.linalg.inv(cell)
    n = len(numbers)
    sym = None
    used_prec = symprec
    best_count = 0
    for prec in (symprec, 1e-3, 1e-2, 5e-2):
        try:
            candidate = spglib.get_symmetry((cell, frac, numbers), symprec=prec)
        except Exception:
            candidate = None
        if candidate is not None:
            count = len(candidate.get("rotations", []))
            if count > best_count:
                sym, used_prec, best_count = candidate, prec, count
            if count > 1:
                break
    if sym is None:
        raise RuntimeError("spglib 找不到参考结构的对称操作")

    rotations = np.asarray(sym["rotations"], dtype=np.int64)
    translations = np.asarray(sym["translations"], dtype=np.float64)
    ops = len(rotations)
    frac_wrapped = frac % 1.0
    atom_codes = _fractional_codes(frac_wrapped)
    unique_codes = np.unique(atom_codes).size == n
    order = np.argsort(atom_codes)
    sorted_codes = atom_codes[order]
    if unique_codes:
        # 所有对称操作一起算分数坐标，再一次性 searchsorted；只对哈希边界缺失项回退距离搜索。
        fp_all = (
            np.einsum("ni,oji->onj", frac_wrapped, rotations)
            + translations[:, None, :]
        ) % 1.0
        fp_codes = _fractional_codes(fp_all.reshape(-1, 3)).reshape(ops, n)
        pos = np.clip(
            np.searchsorted(sorted_codes, fp_codes.ravel()).reshape(ops, n),
            0, n - 1)
        exact = sorted_codes[pos] == fp_codes
        perms = np.empty((ops, n), dtype=np.int32)
        perms[exact] = order[pos[exact]]
        if not exact.all():
            miss_ops, miss_atoms = np.where(~exact)
            for op in np.unique(miss_ops):
                missing = miss_atoms[miss_ops == op]
                df = fp_all[op, missing, None, :] - frac_wrapped[None, :, :]
                df -= np.round(df)
                perms[op, missing] = np.argmin(
                    np.linalg.norm(df @ cell, axis=2), axis=1)
        # O(O*N) 校验最终映射
        df_check = fp_all - frac_wrapped[perms]
        df_check -= np.round(df_check)
        if float(np.linalg.norm(df_check @ cell, axis=2).max()) > max(10 * used_prec, 1e-3):
            raise RuntimeError("spglib 对称操作无法映射到原超胞原子")
    else:
        # 同一量化格点上有重叠原子时退回全距离匹配
        perms = np.empty((ops, n), dtype=np.int32)
        for op, (rotation, translation) in enumerate(zip(rotations, translations)):
            fp = (frac_wrapped @ rotation.T + translation) % 1.0
            df = fp[:, None, :] - frac_wrapped[None, :, :]
            df -= np.round(df)
            perms[op] = np.argmin(
                np.linalg.norm(df @ cell, axis=2), axis=1)

    # M = inv(cell) @ R.T @ cell
    Ms = np.einsum("ab,obc,cd->oad", inv_cell, rotations.transpose(0, 2, 1), cell)
    if not np.all(np.sort(perms, axis=1) == np.arange(n)) or not np.all(numbers[perms] == numbers):
        raise ValueError('对称操作未保持原子的种类及一一映射')
    return perms, Ms, used_prec


def _apply_symmetry(displacements, forces_list, perms, Ms, used_prec):
    ops, n = perms.shape
    if len(displacements) != len(forces_list):
        raise ValueError('位移结构与力数量不匹配')
    A = np.zeros((n, 3, 3), dtype=np.float64)
    B = np.zeros((n, n, 3, 3), dtype=np.float64)

    for (vector, moved, _atoms), forces in zip(displacements, forces_list):
        u = np.asarray(vector, dtype=np.float64).reshape(3)
        F = np.asarray(forces, dtype=np.float64)
        u2 = np.einsum("a,oab->ob", u, Ms)          # (ops, 3)
        F2 = np.empty((ops, n, 3), dtype=np.float64)
        F2[np.arange(ops)[:, None], perms] = F @ Ms
        ks = perms[:, moved]
        Y = -F2
        for k in np.unique(ks):
            sel = ks == k
            A[k] += np.einsum("oa,ob->ab", u2[sel], u2[sel])
            # B[k][i, alpha, beta] = sum_o u_o[beta] * Y_o[i, alpha]
            B[k] += np.einsum("oib,oa->iba", Y[sel], u2[sel])

    evals = np.linalg.eigvalsh(A)
    scale = np.maximum(1.0, np.abs(evals).max(axis=1, keepdims=True))
    ranks = (evals > scale * 1e-10).sum(axis=1)
    full = ranks == 3
    rhs = B.transpose(0, 3, 1, 2).reshape(n, 3, -1)
    solution = np.empty_like(rhs)
    if full.any():
        solution[full] = np.linalg.solve(A[full], rhs[full])
    if not full.all():
        solution[~full] = np.linalg.pinv(A[~full], rcond=1e-10) @ rhs[~full]
    fc = solution.reshape(n, 3, n, 3).transpose(2, 0, 3, 1).copy()

    drift_before = float(np.abs(fc.sum(axis=1)).max())
    fc -= fc.sum(axis=1, keepdims=True) / n         # 声学求和（均匀分摊，与 phonopy 一致）
    fc = 0.5 * (fc + fc.transpose(1, 0, 3, 2))      # 互易对称
    drift_after = float(np.abs(fc.sum(axis=1)).max())
    return fc, ranks, used_prec, ops, drift_before, drift_after


# ----------------------------------------------------------------- 频率与对账
def supercell_gamma_frequencies(fc, ref):
    """超胞 Γ 点质量加权对角化：返回 (排序频率 THz, 原始特征值)。"""
    n = len(ref)
    inv_mass = 1.0 / np.sqrt(np.asarray(ref.get_masses(), dtype=np.float64))
    dyn = fc * (inv_mass[:, None, None, None] * inv_mass[None, :, None, None])
    dyn = dyn.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n)
    dyn = 0.5 * (dyn + dyn.T)
    evals = np.linalg.eigvalsh(dyn)
    freq = np.sqrt(np.clip(evals, 0.0, None)) * THZ
    return np.sort(freq), evals


def mp1000_primitive_gamma_frequencies(fc, ref):
    """用 ``mp-1000.yaml`` 的原胞映射算 6 支原胞 Γ 频率（仅用于 mp-1000）。"""
    from phonon_single import load_mp1000, map_supercell_to_primitive, primitive_dyn

    (_d, _fc_ref, _sc_lattice, _sc_frac, _sc_mass, _sc_symbol,
     p_lattice, p_frac, p_mass, p_symbol) = load_mp1000()
    sc_lattice = ref.get_cell().array
    sc_frac = ref.get_scaled_positions()
    sc_symbol = ref.get_chemical_symbols()
    sc_cart, l_index, kappa = map_supercell_to_primitive(
        sc_frac, sc_lattice, p_frac, p_lattice, p_symbol, sc_symbol)
    ref0 = np.where((l_index == 0).all(axis=1))[0]
    ref0 = ref0[np.argsort(kappa[ref0])]
    H = primitive_dyn(np.zeros(3), fc, sc_cart, l_index, kappa, ref0, p_mass)
    evals = np.linalg.eigvalsh(H)
    return np.sort(np.sqrt(np.clip(evals.real, 0.0, None)) * THZ)


def _pbe_csv_row(mp_id):
    if not PBE_CSV.exists():
        return None
    with open(PBE_CSV, newline="") as handle:
        for row in csv.DictReader(handle):
            if row["mp_id"] == mp_id:
                return row
    return None


def _force_rmse_mev(a, b):
    delta = (np.asarray(a) - np.asarray(b)) * 1000.0
    return float(np.sqrt((delta ** 2).mean())), float(np.abs(delta).max())


def _fc_errors(fc, reference):
    diff = np.asarray(fc) - np.asarray(reference)
    rmse = float(np.sqrt((diff ** 2).mean()))
    worst = float(np.abs(diff).max())
    scale = float(np.abs(reference).max())
    return rmse, worst, (rmse / scale * 100.0 if scale > 0 else float("nan"))


# ----------------------------------------------------------------- 主流程
def _run_phonon(adapter, ref, displacements):
    structures = [entry[2] for entry in displacements]
    evaluator = BatchEvaluator(adapter, DEVICE)

    # ---- 1. 批量求力 ----
    evaluator.evaluate(structures)                  # 预热：建图 + 容量分配 + kernel
    torch.cuda.synchronize()
    started = time.perf_counter()
    energies, forces = evaluator.evaluate(structures)
    torch.cuda.synchronize()
    print(f"\n[批量求值] {len(structures)} 个结构 / {time.perf_counter() - started:.4f} s（单次，已预热）")

    # 批量 vs 逐个：验证多槽位没有改变数值
    serial_forces = []
    for atoms in structures:
        _e, f_single = evaluator.evaluate([atoms])
        serial_forces.append(f_single[0])
    batch_delta = np.concatenate([
        (f_batch - f_single) * 1000.0
        for f_batch, f_single in zip(forces, serial_forces)
    ])
    print(f"[一致性] 批量 vs 逐个：力 RMSE = {np.sqrt((batch_delta ** 2).mean()):.4f} meV/Å")

    # ---- 2. 模型精度：ML 力 vs PBE 参考力 ----
    rmse_list = []
    for (_u, _moved, atoms), f_ml in zip(displacements, forces):
        rmse, _worst = _force_rmse_mev(f_ml, atoms.get_forces())
        rmse_list.append(rmse)
    print(f"[精度] ML 力 vs PBE 参考力：RMSE 均值 {np.mean(rmse_list):.2f} meV/Å，"
          f"最大 {np.max(rmse_list):.2f} meV/Å")

    # ---- 3. 直接有限差分 + 对称性完整重构 ----
    fc_direct, direct_ranks = build_force_constants(
        ref, displacements, forces, return_ranks=True)
    print(f"[直接有限差分] 位移原子 {sorted(set(int(m) for _u, m, _a in displacements))}；"
          f"列秩 {dict(sorted(Counter(direct_ranks[direct_ranks > 0].tolist()).items()))}")

    fc_full, full_ranks, used_symprec, n_ops, drift_before, drift_after = (
        reconstruct_full_force_constants(ref, displacements, forces))
    complete = bool((full_ranks == 3).all())
    print(f"[对称扩展] spglib 对称操作 {n_ops} 个（symprec={used_symprec:g} Å），"
          f"列秩 {dict(sorted(Counter(full_ranks.tolist()).items()))}，"
          f"求和漂移 {drift_before:.3e}→{drift_after:.3e} eV/Å²")

    freq_sc_ml = None
    freq_prim_ml = None
    fc_ref = None
    if complete:
        freq_sc_ml, evals_ml = supercell_gamma_frequencies(fc_full, ref)
        signed_min = (-np.sqrt(abs(float(evals_ml.min()))) * THZ
                      if float(evals_ml.min()) < -1e-8 else 0.0)
        print(f"[频率-ML] 超胞 Γ 点 {len(freq_sc_ml)} 支：max = "
              f"{freq_sc_ml.max():.4f} THz，最小有符号频率 = {signed_min:.4f} THz")
    else:
        print("[频率-ML] 对称性不足，未得到完整 FC；不把零填充的部分 FC 当作声子谱。")

    # ---- 4. 与 mp-1000.yaml / pbe.csv 对账 ----
    yaml_path = PROJECT_ROOT / "data" / "pbe" / f"{MATERIAL}.yaml" / f"{MATERIAL}.yaml"
    if yaml_path.exists():
        from phonon_single import load_mp1000
        d_yaml, fc_ref, _scl, _scf, _scm, _scs, _pl, _pf, _pm, _ps = load_mp1000()

        # 直接有限差分只和 yaml 在“实际观测到的位移方向”上比，避免把未确定列为 0 混进误差
        response_errors = []
        for (vector, moved, _atoms), f_ml in zip(displacements, forces):
            f_direct = -np.einsum("iab,b->ia", fc_direct[:, moved], vector)
            f_harm_ref = -np.einsum("iab,b->ia", fc_ref[:, moved], vector)
            response_errors.append(_force_rmse_mev(f_direct, f_harm_ref)[0])
        print(f"[对账-直接列] 观测方向力响应 vs yaml 谐振响应：RMSE 均值 "
              f"{np.mean(response_errors):.2f} meV/Å")

        rmse_fc, worst_fc, rel_fc = _fc_errors(fc_full, fc_ref) if complete else (np.nan, np.nan, np.nan)
        if complete:
            print(f"[对账-FC] 完整 ML 力常数 vs yaml：RMSE = {rmse_fc:.6f} eV/Å²，"
                  f"max = {worst_fc:.6f}，相对 RMSE = {rel_fc:.2f}%")

            freq_sc_ref, _ = supercell_gamma_frequencies(fc_ref, ref)
            freq_prim_ml = mp1000_primitive_gamma_frequencies(fc_full, ref)
            freq_prim_ref = np.sort(np.asarray(d_yaml["phonon_freq"][0], dtype=np.float64))
            print(f"[对账-频率] 原胞 Γ 6 支 ML (THz): {np.round(freq_prim_ml, 6)}")
            print(f"[对账-频率] yaml 参考 q[0]   : {np.round(freq_prim_ref, 6)}")
            rel_sc_max = (freq_sc_ml.max() - freq_sc_ref.max()) / freq_sc_ref.max() * 100.0
            rel_gamma_max = ((freq_prim_ml.max() - freq_prim_ref.max())
                             / max(freq_prim_ref.max(), 1e-30) * 100.0)
            print(f"[对账-频率] 超胞 max：ML {freq_sc_ml.max():.4f} vs PBE "
                  f"{freq_sc_ref.max():.4f} THz（{rel_sc_max:+.2f}%）；"
                  f"原胞 Γ max：ML {freq_prim_ml.max():.4f} vs PBE "
                  f"{freq_prim_ref.max():.4f} THz（{rel_gamma_max:+.2f}%）")

        row = _pbe_csv_row(MATERIAL)
        if row is not None:
            print(f"[对账-pbe.csv] {MATERIAL}: nsites={row['nsites']}, "
                  f"max_freq={float(row['max_freq']) / K_PER_THZ:.4f} THz, "
                  f"avg_freq={float(row['avg_freq']) / K_PER_THZ:.4f} THz, "
                  f"stable={row['stable']}")
            print("[说明] pbe.csv 的 max/avg 是该数据源在固定 q 点集合上的统计"
                  "（mp-1000.yaml 为 8 个 q 点 × 6 支），不能直接等同于超胞 Γ 的平均频率。")
    else:
        print(f"[对账] 没有 {yaml_path.name}，跳过 PBE 参考对账。")

    # ---- 5. 批量 vs 逐个计时（两者按各自槽位布局缓存容量） ----
    def _time(fn):
        fn()
        torch.cuda.synchronize()
        samples = []
        for _ in range(REPEAT):
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            samples.append(time.perf_counter() - t0)
        return float(np.median(samples))

    batch_seconds = _time(lambda: evaluator.evaluate(structures))
    serial_seconds = _time(lambda: [evaluator.evaluate([a]) for a in structures])
    speedup = serial_seconds / batch_seconds if batch_seconds > 0 else float("nan")
    print(f"\n[批量] {len(structures)} 个结构一次调用：{batch_seconds:.4f} s"
          f"（预热后 {REPEAT} 次中位数）")
    print(f"[逐个] {len(structures)} 次单独调用：{serial_seconds:.4f} s"
          f"（预热后 {REPEAT} 次中位数）")
    print(f"[加速] {speedup:.2f}×")
    if len(structures) < 8:
        print("[注] 当前只有少量结构（N=%d），固定启动开销占比高；批量收益需在更大 N 上测。"
              % len(structures))

    # ---- 6. 出图 ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = PROJECT_ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 6.1 Γ 点：有 yaml 时画原胞 6 支 ML vs PBE
    if freq_prim_ml is not None:
        primitive_ref = np.sort(np.asarray(d_yaml["phonon_freq"][0], dtype=np.float64))
        x = np.arange(len(freq_prim_ml))
        width = 0.38
        plt.figure(figsize=(7, 4))
        plt.bar(x - width / 2, freq_prim_ml, width, label="MACE-small", color="steelblue")
        plt.bar(x + width / 2, primitive_ref, width, label="PBE (yaml)", color="darkorange")
        plt.xticks(x, [f"{i}" for i in x])
        plt.xlabel("branch")
        plt.ylabel("Frequency (THz)")
        plt.title(f"Γ-point frequencies of primitive cell ({MATERIAL})")
        plt.legend()
        plt.grid(axis="y", alpha=0.3)
    elif freq_sc_ml is not None:
        plt.figure(figsize=(6, 4))
        plt.hist(freq_sc_ml, bins=60, color="steelblue")
        plt.xlabel("Frequency (THz)")
        plt.ylabel("Count")
        plt.title(f"Supercell Γ frequencies ({MATERIAL})")
    else:
        plt.figure(figsize=(6, 3))
        plt.text(0.5, 0.5, "FC not complete; no spectrum", ha="center", va="center")
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(fig_dir / "phonon_batch_gamma.png", dpi=150)
    plt.close()

    # 6.2 力常数对账
    if fc_ref is not None:
        a = fc_full if complete else fc_direct
        b = fc_ref
        rmse_plot = float(np.sqrt(((a - b) ** 2).mean()))
        scale_plot = float(np.abs(b).max())
        plt.figure(figsize=(5, 5))
        plt.scatter(b.ravel(), a.ravel(), s=5 if complete else 14, alpha=0.25 if complete else 0.7,
                    color="steelblue", rasterized=complete)
        lim = max(float(np.abs(b).max()), float(np.abs(a).max())) * 1.05
        plt.plot([-lim, lim], [-lim, lim], "r--", lw=1, label="y = x")
        plt.xlabel("phonopy Φ (eV/Å²)")
        plt.ylabel("MACE-small Φ (eV/Å²)")
        kind = "full FC" if complete else "direct observed columns"
        plt.title(f"{kind} vs phonopy ({MATERIAL})\n"
                  f"RMSE = {rmse_plot:.5f} eV/Å² ({rmse_plot / scale_plot * 100:.2f}%)")
        plt.legend()
        plt.grid(alpha=0.3)
    else:
        plt.figure(figsize=(6, 3))
        plt.text(0.5, 0.5, "No PBE yaml reference", ha="center", va="center")
        plt.axis("off")
    plt.tight_layout()
    plt.savefig(fig_dir / "phonon_batch_vs_pbe.png", dpi=150)
    plt.close()

    # 6.3 批量 vs 逐个墙钟
    plt.figure(figsize=(5, 4))
    bars = plt.bar(["batch\n(1 call)", "serial\n(N calls)"],
                   [batch_seconds, serial_seconds],
                   color=["steelblue", "indianred"])
    for bar, value in zip(bars, [batch_seconds, serial_seconds]):
        plt.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.4f} s",
                 ha="center", va="bottom", fontsize=9)
    plt.ylabel("wall clock (s)")
    plt.title(f"Batch vs serial evaluation ({len(structures)} structures)\n"
              f"speedup = {speedup:.2f}×")
    plt.tight_layout()
    plt.savefig(fig_dir / "batch_speedup.png", dpi=150)
    plt.close()

    print(f"\n[图] 已写 {fig_dir}/phonon_batch_gamma.png, "
          f"phonon_batch_vs_pbe.png, batch_speedup.png")


def main():
    if not torch.cuda.is_available():
        raise SystemExit("批量声子需要 CUDA 设备")
    if not Path(MODEL_PATH).exists():
        raise SystemExit(f"找不到模型权重：{MODEL_PATH}")

    ref, displacements = load_displacements(MATERIAL)
    print(f"[数据] {MATERIAL}  {ref.get_chemical_formula()}  {len(ref)} 原子  "
          f"{len(displacements)} 个位移结构")
    for index, (vector, moved, _atoms) in enumerate(displacements):
        print(f"  disp_{index:03d}: atom {moved:3d} ({ref[moved].symbol})  "
              f"u = {np.round(vector, 6).tolist()} Å")

    from fastmd.config import InferenceConfig, resolve_config

    resolved = resolve_config(InferenceConfig(linear_precision=LINEAR_PRECISION))
    union_rows = sum(len(atoms) for _u, _m, atoms in displacements)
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
            _run_phonon(adapter, ref, displacements)


if __name__ == "__main__":
    main()
