# 计算与分析脚本

复用查找表时使用[统一入口](../tasks_README.md)。独立实验从 `~/files` 执行 `PYTHONPATH="$PWD/fastmd" python -u mp_for_fastmd/src/md_multi.py`，按需替换文件名。先检查独立脚本中的模型、数据路径和规模参数。

| 文件 | 用途 |
|---|---|
| `policy_tasks.py` | 将推荐配置用于四类任务，记录计时和精度对照。 |
| `backends.py`、`stillmd_torchsim.py` | 三种基线及 FastMD 的 TorchSim 适配器。 |
| `md_compare.py` | 复现历史 MD 规模对照实验。 |
| `batch_eval.py` | 分批求能量、力，安装精度计划，恢复输入顺序。 |
| `md_multi.py` | 读取三体系并执行多系统 MD。 |
| `neb_multi.py`、`neb_scale.py` | NEB 路径优化、不同图像数的批量性能扫描。 |
| `phonon_batch.py`、`phonon_scale.py` | 位移求力与频率重建、批量规模扫描。 |
| `phonon_single.py`、`analyze_pbe_csv.py` | CPU 单结构声子计算、PBE 表格分析。 |

独立绘图和 YAML 参考分析需要 Matplotlib 和 PyYAML。规模扫描前检查 `OUT_CSV`、`OUT_FIG`，避免覆盖历史结果。
