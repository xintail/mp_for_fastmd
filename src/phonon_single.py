"""单系统声子计算：mp-1000（BaTe，岩盐结构）。

从 phonopy 完整输出 mp-1000.yaml 读取力常数与结构，完成：
  1. 打印结构与力常数摘要；
  2. Γ 点超胞动力学矩阵对角化（192 支折叠频率），验证声学支与光学支；
  3. 原胞动力学矩阵 D(q) 沿高对称路径，画声子色散（6 支）与态密度 DOS。

频率单位 THz；力常数单位 eV/Å²；质量单位 amu（原子质量单位）。
1 eV/Å²/amu 的平方根对应 15.6333 THz（与 phonopy 的换算因子一致）。

数据：``mytest-neb/data/pbe/mp-1000.yaml/mp-1000.yaml``（phonopy 完整力常数）。
产出：``mytest-neb/results/figures/force_constants.png``、``gamma_freq.png``、``phonon_band.png``、
``phonon_dos.png``。

本模块同时被 ``phonon_batch.py`` 复用（``load_mp1000`` / ``map_supercell_to_primitive``
/ ``primitive_dyn``），所以 import 它不会触发绘图。

直接跑（纯 CPU，不需要 CUDA）：
    python ./mytest-neb/src/phonon_single.py
"""
from pathlib import Path
import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
DATA = PROJECT_ROOT / "data"
FIG = PROJECT_ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

THZ = 15.633302  # sqrt(1 eV / A^2 / amu) -> THz


def load_mp1000():
    d = yaml.safe_load((DATA / "pbe" / "mp-1000.yaml" / "mp-1000.yaml").read_text())
    fc = np.array(d["force_constants"]["elements"], dtype=float).reshape(64, 64, 3, 3)
    sc = d["supercell"]
    sc_lattice = np.array(sc["lattice"], dtype=float)
    sc_frac = np.array([p["coordinates"] for p in sc["points"]], dtype=float)
    sc_mass = np.array([p["mass"] for p in sc["points"]], dtype=float)
    sc_symbol = [p["symbol"] for p in sc["points"]]
    pc = d["primitive_cell"]
    p_lattice = np.array(pc["lattice"], dtype=float)
    p_frac = np.array([p["coordinates"] for p in pc["points"]], dtype=float)
    p_mass = np.array([p["mass"] for p in pc["points"]], dtype=float)
    p_symbol = [p["symbol"] for p in pc["points"]]
    return (d, fc, sc_lattice, sc_frac, sc_mass, sc_symbol,
            p_lattice, p_frac, p_mass, p_symbol)


def summarize(d, fc, sc_lattice, p_lattice, p_frac, p_symbol):
    print("=" * 56)
    print("mp-1000（BaTe）结构摘要")
    print("=" * 56)
    print(f"元素: {p_symbol}")
    print(f"原胞原子数: {len(p_frac)}, 超胞原子数: {fc.shape[0]}")
    print(f"原胞晶格（行矢）:\n{np.round(p_lattice, 4)}")
    print(f"超胞晶格（行矢）:\n{np.round(sc_lattice, 4)}")
    print(f"力常数矩阵形状: {fc.shape} (超胞原子 x 超胞原子 x 3 x 3)")
    print(f"力常数单位: eV/Å², 质量单位: amu")
    print(f"力常数最大绝对值: {np.abs(fc).max():.4f} eV/Å²")


def gamma_point_supercell(fc, sc_mass):
    """Γ 点超胞动力学矩阵对角化：192 支（折叠带）。"""
    inv_sqrt = 1.0 / np.sqrt(sc_mass)
    D = fc * (inv_sqrt[:, None, None, None] * inv_sqrt[None, :, None, None])
    D = D.transpose(0, 2, 1, 3).reshape(192, 192)
    D = (D + D.T) / 2.0
    evals = np.linalg.eigvalsh(D)
    freq = np.sqrt(np.clip(evals, 0.0, None)) * THZ
    return np.sort(freq)


def map_supercell_to_primitive(sc_frac, sc_lattice, p_frac, p_lattice, p_symbol, sc_symbol):
    """把每个超胞原子映射到 (原胞索引 l, 原胞内原子 κ)。"""
    inv_p = np.linalg.inv(p_lattice)
    sc_cart = sc_frac @ sc_lattice
    sc_pfrac = sc_cart @ inv_p
    sym_to_k = {s: k for k, s in enumerate(p_symbol)}
    kappa = np.array([sym_to_k[s] for s in sc_symbol], dtype=int)
    l_index = np.round(sc_pfrac - p_frac[kappa]).astype(int)
    return sc_cart, l_index, kappa


def primitive_dyn(q_cart, fc, sc_cart, l_index, kappa, ref0, p_mass):
    """原胞（2 原子）动力学矩阵 D(q)，返回 6x6 厄米矩阵。"""
    Dq = np.zeros((2, 3, 2, 3), dtype=complex)
    for k in range(2):
        i0 = ref0[k]
        for kp in range(2):
            for j in range(len(sc_cart)):
                if kappa[j] == kp:
                    R = sc_cart[j] - sc_cart[i0]
                    phase = np.exp(1j * np.dot(q_cart, R))
                    Dq[k, :, kp, :] += fc[i0, j] * phase
    Dq = Dq / np.sqrt(np.outer(p_mass, p_mass))[:, None, :, None]
    H = np.zeros((6, 6), dtype=complex)
    H[0:3, 0:3] = Dq[0, :, 0, :]
    H[0:3, 3:6] = Dq[0, :, 1, :]
    H[3:6, 0:3] = Dq[1, :, 0, :]
    H[3:6, 3:6] = Dq[1, :, 1, :]
    H = (H + H.conj().T) / 2.0
    return H


def main():
    (d, fc, sc_lattice, sc_frac, sc_mass, sc_symbol,
     p_lattice, p_frac, p_mass, p_symbol) = load_mp1000()
    summarize(d, fc, sc_lattice, p_lattice, p_frac, p_symbol)

    # --- 1. 力常数热图 ---
    frob = np.linalg.norm(fc, axis=(2, 3))
    plt.figure(figsize=(5, 4.5))
    im = plt.imshow(np.log10(frob + 1e-8), cmap="magma")
    plt.colorbar(im, label="log10 |Φ| (eV/Å²)")
    plt.title("Supercell force constants |Φ| (BaTe)")
    plt.xlabel("atom j")
    plt.ylabel("atom i")
    plt.tight_layout()
    plt.savefig(FIG / "force_constants.png", dpi=150)
    plt.close()
    print(f"已保存 {FIG / 'force_constants.png'}")

    # --- 2. Γ 点超胞对角化（折叠带 192 支） ---
    freq = gamma_point_supercell(fc, sc_mass)
    print("\nΓ 点超胞 192 支频率（最低 6 支，THz）:", np.round(freq[:6], 5))
    gamma_ref = np.array(d["phonon_freq"][0], dtype=float)
    gamma_optical = float(gamma_ref[gamma_ref > 1e-4].min())
    near = freq[np.isclose(freq, gamma_optical, atol=0.02)]
    print(f"192 支中接近原胞 Γ 光学支 {gamma_optical:.4f} THz 的:", np.round(near, 4))
    print("参考答案 phonon_freq q[0]（原胞 6 支，THz）:",
          np.round(gamma_ref, 5))
    plt.figure(figsize=(5, 4))
    plt.hist(freq, bins=60, color="steelblue")
    lowest_folded_acoustic = float(freq[freq > 1e-4].min())
    plt.axvline(lowest_folded_acoustic, color="tab:orange", ls=":",
                label=f"folded acoustic min = {lowest_folded_acoustic:.3f} THz")
    plt.axvline(gamma_optical, color="r", ls="--",
                label=f"Γ optical mode = {gamma_optical:.3f} THz")
    plt.xlabel("Frequency (THz)")
    plt.ylabel("Count")
    plt.title("Γ-point folded frequencies (64 atoms, 192 branches)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "gamma_freq.png", dpi=150)
    plt.close()
    print(f"已保存 {FIG / 'gamma_freq.png'}")

    # --- 3. 原胞声子带 + DOS ---
    special = {"Γ": [0, 0, 0], "X": [0.5, 0, 0.5], "W": [0.5, 0.25, 0.75],
               "K": [0.375, 0.375, 0.75], "L": [0.5, 0.5, 0.5],
               "U": [0.625, 0.25, 0.625]}
    path = ["Γ", "X", "W", "K", "Γ", "L", "U", "W", "L", "K", "U", "X"]
    rec = 2 * np.pi * np.linalg.inv(p_lattice).T
    sc_cart, l_index, kappa = map_supercell_to_primitive(
        sc_frac, sc_lattice, p_frac, p_lattice, p_symbol, sc_symbol)
    ref0 = np.where((l_index == 0).all(axis=1))[0]
    ref0 = ref0[np.argsort(kappa[ref0])]

    nseg = 24
    q_fracs, xpos, segs = [], [], []
    cum = 0.0
    for a, b in zip(path[:-1], path[1:]):
        A = np.array(special[a], float)
        B = np.array(special[b], float)
        seg = np.linalg.norm((B - A) @ rec)
        for t in np.linspace(0, 1, nseg, endpoint=False):
            q_fracs.append(A + t * (B - A))
            xpos.append(cum + t * seg)
        cum += seg
        segs.append(cum)
    q_fracs.append(np.array(special[path[-1]], float))
    xpos.append(cum)
    q_fracs = np.array(q_fracs)
    xpos = np.array(xpos)

    bands = np.zeros((len(q_fracs), 6))
    for qi, qf in enumerate(q_fracs):
        qc = qf @ rec
        H = primitive_dyn(qc, fc, sc_cart, l_index, kappa, ref0, p_mass)
        ev = np.linalg.eigvalsh(H)
        bands[qi] = np.sort(np.sqrt(np.clip(ev.real, 0, None)) * THZ)

    print("\nΓ 点原胞 6 支频率（THz）:", np.round(bands[0], 5))
    print("参考答案 phonon_freq q[0]        :",
          np.round(np.array(d["phonon_freq"][0]), 5))

    plt.figure(figsize=(7, 4.5))
    for b in range(6):
        plt.plot(xpos, bands[:, b], color="steelblue", lw=1.2)
    for sx in segs[:-1]:
        plt.axvline(sx, color="gray", lw=0.5, ls=":")
    plt.axhline(0, color="k", lw=0.5)
    mids = []
    c = 0.0
    for a, b in zip(path[:-1], path[1:]):
        seg = np.linalg.norm((np.array(special[b]) - np.array(special[a])) @ rec)
        mids.append((c + seg / 2, a))
        c += seg
    mids.append((c, path[-1]))
    plt.xticks([m[0] for m in mids], [m[1] for m in mids])
    plt.ylabel("Frequency (THz)")
    plt.title("Phonon dispersion of BaTe (primitive cell, 6 branches)")
    plt.tight_layout()
    plt.savefig(FIG / "phonon_band.png", dpi=150)
    plt.close()
    print(f"已保存 {FIG / 'phonon_band.png'}")

    # --- DOS（12x12x12 Monkhorst-Pack 网格） ---
    grid = 12
    dos_freqs = []
    for i in range(grid):
        for j in range(grid):
            for k in range(grid):
                qf = np.array([i, j, k], float) / grid
                qc = qf @ rec
                H = primitive_dyn(qc, fc, sc_cart, l_index, kappa, ref0, p_mass)
                ev = np.linalg.eigvalsh(H)
                dos_freqs.extend(np.sqrt(np.clip(ev.real, 0, None)) * THZ)
    dos_freqs = np.array(dos_freqs)
    plt.figure(figsize=(4, 4.5))
    plt.hist(dos_freqs, bins=90, orientation="horizontal", color="gray", alpha=0.7)
    plt.xlabel("DOS (arb. units)")
    plt.ylabel("Frequency (THz)")
    plt.title("Phonon DOS of BaTe (12³ q-mesh)")
    plt.tight_layout()
    plt.savefig(FIG / "phonon_dos.png", dpi=150)
    plt.close()
    print(f"已保存 {FIG / 'phonon_dos.png'}")


if __name__ == "__main__":
    main()
