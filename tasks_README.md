# 从弛豫搜索结果运行 MD、NEB 和声子计算

## NEB 与声子规模扫描

云端将 `scale_tasks_run.py`、`run_scale_check.sh` 与 `tasks_run.py` 放在同一目录，`src/` 同时包含优化组和对照组的模块。在 `~/files` 运行 `bash mp_for_fastmd/run_scale_check.sh` 即可完成以下启动与稳态诊断。可在命令末尾追加参数覆盖默认值，例如 `--sizes 64`。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH="$PWD/fastmd:${PYTHONPATH:-}" python -u mp_for_fastmd/scale_tasks_run.py \
  --data data/disp_scale64 --model data/pretrained/mace/mace-small.model \
  --sizes 1 16 64 --slots 32 --repeat 3 --warmup 3 --steady 10 --generic --replay \
  --neb-tol-mev 0.1 --phonon-tol-thz 0.01 \
  --out "mp_for_fastmd/results/scale/$(hostname)_$(date +%Y%m%d_%H%M%S)"
```

默认规模 `--sizes 1 2 4 8 16 32 64`。NEB 复制 mp-1000 的同一路径，每份含 5 个构型，合批初次求力后逐路径检查与更新；声子按材料名前缀队列取不同材料（mp-1000 优先），每种含两个 64 原子位移结构，合批求力后分别重构超胞 Γ 点频率。`--slots` 为单批结构数上限，独立于弛豫查表。

`--generic` 加测不做 cuEquivariance 转换的 FP32 参考配置。每个进程独立构造一次模型，按相同输入重复完整任务。`diagnostics.csv` 分三种口径：`cold` 为构造与首次任务，`steady` 为预热后单批中位数，`cumulative` 为构造、首次、预热及稳态共 14 批的累计计时。跨进程取中位数。省略 `--warmup`、`--steady` 时只测首次。

`--replay` 增测 FP32 求力图重放，配合 `--generic` 同时测试两种后端。捕获计入首次求值，计时后扰动一个原子并与新建的即时执行器核对能量和力。逐次 JSON 的 `union_stats` 记录构造器新建、复用、候选刷新、捕获和重放次数。各方法共享同一声子重构算法，各进程独立缓存几何对称映射，每批重新求力。依赖导入在计时前完成，`prepare_s` 单列 MACE 与后端预导入时间。

`diagnostics.csv` 中 `raw_fastest` 按原始耗时排名，`fastest` 要求收敛且满足指定误差限制。示例阈值分别是相对首轮 ASE 的最大路径相对能量误差 0.1 meV 和最大频率误差 0.01 THz，按研究需求预先设定，省略则不筛该项。`vs_best_baseline` 大于 1 表示超过最快合格对照；`missing` 列出缺测的可选配置。`gap_*` 为相对合格最快方法多用的秒数，`eval_s` 为初始批量求值，`remainder_s` 包含后续更新或声子重构。`torch_load_s`、`select_kernel_s` 和 `setup_s` 分别记录权重加载、内核选择和适配器加载后的准备时间。只汇总重复数齐全的配置。

离线复算：`python mp_for_fastmd/scale_tasks_run.py --report mp_for_fastmd/results/scale --out /tmp/scale_report`。输出目录须尚不存在，旧记录只生成 `cold`。

每个规模分别运行 ASE、TorchSim、TorchSim-FastMD、FP32 和 FP16。`summary.csv` 给出重复计时的中位数，`total_s` 包括模型构造和运行，不含文件读取与输入准备；`vs_*` 为对应基线总时间除以本行总时间。误差取相对首轮 ASE 的各轮最大值。`materials.json` 记录材料顺序，逐次 JSON 和日志保留原始输出。

| 路径 | 用途 |
|---|---|
| `tasks_run.py` | 从 FastMD 内置表读取推荐配置，运行下游任务。 |
| [src/](src/README.md) | 四类任务实现、独立基准和分析脚本。 |
| `data/` | `disp_struct/` 存放位移结构；`pbe/` 和 `pbe.csv` 供独立参考分析。 |
| `results/` | 本地生成的原始记录和汇总表。 |
| `scale_tasks_run.py`、`run_scale_check.sh` | 规模扫描与一键运行入口。 |

## 云端快速运行

先按[根目录说明](README.md)覆盖 FastMD。默认使用内置表，无需外部策略 JSON 或搜索结果。常规任务从 `mp_for_fastmd/data/disp_struct/` 读取以下文件，可将 `mp_for_fastmd/data` 软链接到 `~/files/data/prb_data`：

- MD：`mp-12621/disp_000.extxyz`、`mp-16777/disp_000.extxyz`、`mp-886/disp_000.extxyz`。
- NEB 和声子共用：`mp-1000/disp_000.extxyz`、`mp-1000/disp_001.extxyz`。

只执行三个下游任务（若仓库名为 `fastMD`，相应修改路径）：

```bash
cd ~/files
export FASTMD_REPO_ROOT="$PWD/fastmd"
export FASTMD_DATA_ROOT="$PWD/data"
python -u mp_for_fastmd/tasks_run.py --structures 1024 --out mp_for_fastmd/results/runs/downstream --execute
```

如需对照四个任务，用下面这条替代上一条。将本次搜索产生的可信 `.pt` 缓存复制到 `data/`；读取其中的前 N 个结构，不再采样或扰动。输出目录须尚不存在。

```bash
python -u mp_for_fastmd/tasks_run.py --tasks md neb phonon relax --structures 128 \
  --cache data/_mptrj_64_dc8117e0.pt --out mp_for_fastmd/results/runs/best128 --execute
```

| 参数 | 用法 |
|---|---|
| `--model` | 运行时提供与搜索相同的模型文件；默认 `$FASTMD_DATA_ROOT/pretrained/mace/mace-small.model`，按文件名查表。 |
| `--vram` | 离线查表时给出实际显存 GiB（例如 `--vram 47.37`），自动归到 11/24/48/64/96 GiB 档位。 |
| `--gpu` | 兼容入口，仅在型号唯一对应一个显存档位时可用；RTX 4090 等有 24/48 GiB 版本时请用 `--vram`。 |
| `--atoms 64 --structures 512` | 指定弛豫参考点。默认 64 原子，选本次导入中匹配的最大结构数；未导入时查全表。 |
| `--tasks md neb phonon` | 默认运行这三项；加 `relax` 复测弛豫。执行用 `CUDA_VISIBLE_DEVICES` 选卡。 |
| `--ensemble nve` | 默认 NVE，与对照组一致；原恒温模式用 `--ensemble nvt_nhc`。 |
| `--table` | 指定其他表。`--update` 仅兼容旧版预热 3 次的增量写表，不用于本轮。 |
| `--md-copies 1 --steps 50` | 每份含三个体系，步数取 10 的正整数倍。 |
| `--images 5` / `--material mp-1000` | NEB 图像数含端点；声子材料需提供对应的全部位移文件。 |
| `--compare` | 推荐 FP16 时额外跑一次同布局 FP32，比较时间与数值；推荐 FP32 时只跑一次。 |
| `--release` / `--out` | `--release` 显式切换到外部发布包；仅外部查表、旧表更新需要该包。`--out` 指定新输出目录。 |

弛豫最优配置仅作为迁移候选。MD 按推荐原子行数限制并集，NEB 和声子按推荐槽位数分批；实际批量以结果为准。默认小输入用于快速验证，不能据此认定下游任务最优。

离线预览：`python mp_for_fastmd/tasks_run.py --vram 11 --structures 1024`。没有精确测点时停止，避免用未测配置做对照。基线对比见[独立对照组](baseline_README.md)。
