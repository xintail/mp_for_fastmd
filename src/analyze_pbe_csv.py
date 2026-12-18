"""分析 pbe.csv：9958 个材料的声子结果摘要统计。

pbe.csv 里的 max_freq / avg_freq 单位是 K（温度的频率表示，h*nu/k_B）。
换算关系：1 THz = 47.9924 K。本脚本统一换算成 THz 后再统计与绘图。

生成三张图：最大频率分布、平均频率 vs 最大频率散点（按稳定性着色）、
稳定性与原子数分布。

数据：``mytest-neb/data/pbe.csv``（9958 个材料的声子摘要）。
产出：``mytest-neb/results/figures/max_freq_dist.png``、``max_vs_avg.png``、``nsites_stability.png``。

直接跑（纯 CPU，不需要 CUDA）：
    python ./mytest-neb/src/analyze_pbe_csv.py
"""
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
DATA = PROJECT_ROOT / "data"
FIG = PROJECT_ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

K_PER_THZ = 47.9924  # 1 THz = 47.9924 K


def load():
    with open(DATA / "pbe.csv") as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    nsites = np.array([int(r["nsites"]) for r in rows])
    max_freq_k = np.array([float(r["max_freq"]) for r in rows])
    avg_freq_k = np.array([float(r["avg_freq"]) for r in rows])
    entropy = np.array([float(r["entropy"]) for r in rows])
    heat_capacity = np.array([float(r["heat_capacity"]) for r in rows])
    free_energy = np.array([float(r["free_energy"]) for r in rows])
    stable = np.array([r["stable"].strip() == "True" for r in rows])
    max_freq = max_freq_k / K_PER_THZ
    avg_freq = avg_freq_k / K_PER_THZ
    return (n, nsites, max_freq, avg_freq, max_freq_k, avg_freq_k,
            entropy, heat_capacity, free_energy, stable)


def main():
    (n, nsites, max_freq, avg_freq, max_freq_k, avg_freq_k,
     entropy, heat_capacity, free_energy, stable) = load()
    print("=" * 56)
    print("pbe.csv 统计摘要（%d 个材料）" % n)
    print("=" * 56)
    print("稳定材料: %d (%.1f%%)" % (stable.sum(), stable.mean() * 100))
    print("max_freq(原始 K): 均值 %.1f K, 范围 [%.1f, %.1f] K" %
          (max_freq_k.mean(), max_freq_k.min(), max_freq_k.max()))
    print("max_freq(换算 THz): 均值 %.2f THz, 中位 %.2f, 范围 [%.2f, %.2f]" %
          (max_freq.mean(), np.median(max_freq), max_freq.min(), max_freq.max()))
    print("avg_freq(换算 THz): 均值 %.2f THz" % avg_freq.mean())
    print("nsites: 均值 %.1f, 范围 [%d, %d]" % (nsites.mean(), nsites.min(), nsites.max()))

    plt.figure(figsize=(6, 4))
    plt.hist(max_freq[stable], bins=60, alpha=0.6, color="tab:green", label="stable")
    plt.hist(max_freq[~stable], bins=60, alpha=0.6, color="tab:red", label="unstable")
    plt.xlabel("max phonon frequency (THz)")
    plt.ylabel("count")
    plt.title("Max frequency distribution (%d materials)" % n)
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "max_freq_dist.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6, 4.5))
    plt.scatter(avg_freq[stable], max_freq[stable], s=3, alpha=0.3, color="tab:green", label="stable")
    plt.scatter(avg_freq[~stable], max_freq[~stable], s=3, alpha=0.5, color="tab:red", label="unstable")
    plt.xlabel("avg frequency (THz)")
    plt.ylabel("max frequency (THz)")
    plt.title("avg vs max frequency")
    plt.legend(markerscale=5)
    plt.tight_layout()
    plt.savefig(FIG / "max_vs_avg.png", dpi=150)
    plt.close()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.5))
    ax1.hist(nsites, bins=40, color="steelblue")
    ax1.set_xlabel("nsites (atoms)")
    ax1.set_ylabel("count")
    ax1.set_title("Number of atoms per material")
    ax2.pie([stable.sum(), (~stable).sum()], labels=["stable", "unstable"],
            autopct="%.1f%%", colors=["tab:green", "tab:red"], startangle=90)
    ax2.set_title("Stability")
    plt.tight_layout()
    plt.savefig(FIG / "nsites_stability.png", dpi=150)
    plt.close()

    print(f"已保存 {FIG / 'max_freq_dist.png'}, max_vs_avg.png, nsites_stability.png")


if __name__ == "__main__":
    main()
