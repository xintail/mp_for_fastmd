# 四任务对照实验

先按[优化组说明](tasks_README.md)运行 `tasks_run.py`。在同一张卡和同一环境下读取它的输出目录，仅完成三项时换成 `downstream`。规模扫描已含对照组，无需再执行此命令。

```bash
cd ~/files
export FASTMD_REPO_ROOT="$PWD/fastmd"
python -u mp_for_fastmd/baseline_run.py mp_for_fastmd/results/runs/best128 --execute
```

去掉 `--execute` 仅检查输入。默认运行优化组已完成的所有任务和下表三种方法；用 `--tasks md neb phonon relax`、`--methods ase torchsim torchsim-fastmd` 选择子集。首次可只跑 `--tasks phonon --methods ase`。大批量串行弛豫耗时较长。使用与优化组一致的 FastMD、MACE、ASE，并安装 `torch-sim-atomistic`（本地接口版本 0.3.0）。仅使用可信的模型和缓存。

| 方法 | 计算路径（FP32） |
|---|---|
| `ase` | MACECalculator 逐结构求值，VelocityVerlet 积分，FrechetCellFilter + FIRE 弛豫。 |
| `torchsim` | 原生 MaceModel，TorchSim NVE、Frechet FIRE 和批量求力。 |
| `torchsim-fastmd` | 同一 TorchSim 驱动，换用 FastMD MACE 槽位并集适配器及其批量 Frechet 实现。 |

| 文件 | 用途 |
|---|---|
| `baseline_run.py` | 检查优化组配置、模型与缓存摘要；每个方法和任务独立进程计时。 |
| `src/backends.py` | 三种基线；复用 `src/` 的输入、NEB 更新和声子重建。 |
| `src/stillmd_torchsim.py` | FastMD 至 TorchSim 的 MACE 接口。 |
| `src/md_compare.py` | 旧版 MD 规模扫描，仅供复现历史报告。 |
| `results/runs/` | 默认输出目录。 |
