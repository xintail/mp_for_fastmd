# 多系统混合精度搜索

## 文件说明

常规搜索只运行 **`t_mp_search.sh`**，测量和汇总会自动完成。

| 路径 | 用途 |
|---|---|
| `t_mp_search.sh` | 搜索入口：选择显存档位，按模型、结构数和槽位数安排测量。 |
| `t_mp.py` | 测量单个负载的构造时间、运行时间、峰值显存和收敛情况，写出原始 JSON。 |
| `t_mp_sweep.sh` | 支持自定义网格扫描；使用 `--report` 时只汇总已有 JSON，可选绘制规模对比图。 |
| `t_mp_bounds.py` | 单文件 GPU 统计，不依赖搜索脚本。可选测量 MACE 图重放与 FP32 Roofline。 |
| `t_mp_construct.py` | 拆分模型加载与首次构造，并复用同一适配器测量后续暖启动任务。 |
| `visualize.py` | 从历史搜索 JSON 重绘分析图，默认读取 `mp_for_fastmd/results/published/`。 |
| `figures/` | 存放 `visualize.py` 输出的加速比、构造开销、槽位和收敛率图。 |

## 单独统计 GPU（与搜索无关）

在有 CUDA 版 PyTorch 的机器上，从 `mp_for_fastmd/` 的父目录执行：

```bash
python -u mp_for_fastmd/mp_search/t_mp_bounds.py
```

默认写入当前目录下的 `results/bounds/hardware_<主机名>.json`。同一主机有多张卡时，用 `CUDA_VISIBLE_DEVICES` 选择一张卡并用 `--out` 指定不同文件名。将各机 JSON 放在一起，用 `python mp_for_fastmd/mp_search/t_mp_bounds.py --merge results/bounds/hardware_*.json` 汇总，无需 GPU。

默认测 FP32 矩阵乘法、显存复制带宽和 100 次连续加法的即时执行与图重放时延。调度参照采用最长 CUDA 流的活动耗时之和。可用 `--peak-tflops` 和 `--peak-gbs` 同时指定厂商标称 FP32 算力与带宽。合成负载的加速比仅描述该负载，不代表 MACE 或整批弛豫。

<details>
<summary>可选：在已安装 FastMD 的环境中测量真实 MACE 负载</summary>

在包含 `data/` 和 `mp_for_fastmd/` 的父目录运行：

```bash
python -u mp_for_fastmd/mp_search/t_mp_bounds.py --model-path data/pretrained/mace/mace-small.model --scan 4 8 16 32 64
```

默认从 `data/mptrj/data/` 读取 parquet，固定每结构 64 个原子。32 槽位的 FP32 求值使用 Nsight Compute (`ncu`) 采集浮点指令与显存流量，按实测算力和带宽计算 Roofline 参照。无计数器权限时保留计时并记录 `ncu_error`。`--scan` 另按相同输入前缀配对测量两种精度的图重放时间及误差。模型结果为 `results/bounds/mace_<主机名>.json`，与硬件统计分开汇总。

</details>

## 运行搜索

先[更新 FastMD 源码](../mixed_precision_release/README.md)。以下按云服务器布局，在同时包含 `fastmd/`、`mp_for_fastmd/` 和 `data/` 的父目录执行。如果本地目录叫 `mytest`，将命令中的 `mp_for_fastmd` 换成 `mytest`。每次新开终端都要重新设置下面四个环境变量。

```bash
export FASTMD_REPO_ROOT="$PWD/fastmd"
export REPO_ROOT="$PWD/fastmd"
export FASTMD_DATA_ROOT="$PWD/data"
export PYTHONPATH="$PWD/fastmd:${PYTHONPATH:-}"

MODEL_PATHS="$PWD/data/pretrained/mace/mace-small.model" \
OUT_DIR="$PWD/mp_for_fastmd/results/runs/grid/$(hostname)_retry" \
bash mp_for_fastmd/mp_search/t_mp_search.sh --grid auto --execute
```

## 指定模型和数据（可选）

默认使用 MACE-small 和下列三个 MPtrj 分片。`FASTMD_DATA_ROOT` 指向包含 `pretrained/` 和 `mptrj/` 的目录。若使用其他目录，记得同时调整显式指定的模型路径。

保留上面的四行 `export`，用下面的命令替换其后的搜索命令，可让两个模型共用同一批结构：

```bash
MODEL_PATHS="pretrained/mace/mace-small.model pretrained/mace/mace-large.model" \
DATASETS="mptrj/data/test-00000-of-00001.parquet
mptrj/data/train-00004-of-00008.parquet
mptrj/data/train-00005-of-00008.parquet" \
bash mp_for_fastmd/mp_search/t_mp_search.sh --grid auto --execute
```

- `MODEL_PATHS`：多个检查点用空格分隔；只跑一个模型就只保留一个路径。
- `DATASETS`：每行一个 Parquet 文件，多个分片合并使用。使用默认分片时可省略整个 `DATASETS` 赋值。
- 两者都支持绝对路径。相对路径先在 FastMD 仓库查找，再到数据根目录查找。
- 如果导入失败，检查 `FASTMD_REPO_ROOT`、`REPO_ROOT` 和 `PYTHONPATH` 首项是否都指向含 `pyproject.toml` 和 `fastmd/__init__.py` 的仓库根目录。

## 调整搜索（可选）

- 只预览：去掉 `--execute`，保留 `--grid auto`。无 GPU 时把 `auto` 换成 `11`、`24`、`48`、`64` 或 `96`。
- 只补测一个负载：在命令前加 `WORKLOADS='64:512:16,32,64'`（原子数:结构数:槽位列表）。
- 重跑时用 `OUT_DIR` 指定新目录，避免覆盖。多卡同时运行时，每张卡分别设置 `CUDA_VISIBLE_DEVICES`、`OUT_DIR` 和 `FASTMD_MP_CACHE_DIR`。
- 试验首次捕获前的 warmup 窗口数：在命令前加 `WARMUP=1`。默认仍为 `3`；非 3 的结果用于比较，
  不会被策略表构建器写入正式查找表。

## 查看结果

在终端显示的输出目录中，打开 `report/choices.csv` 查看推荐配置，打开 `report/pairs.csv` 对比耗时和显存。再次运行时将 `_retry` 改为新后缀，避免与已有结果冲突。

搜索和汇总按实际显存容量归档位，而不是按 GPU 型号分组：

| 档位 | 实际显存范围 |
|---|---:|
| `vram_11gb` | `< 20 GiB` |
| `vram_24gb` | `20–40 GiB` |
| `vram_48gb` | `40–56 GiB` |
| `vram_64gb` | `56–85 GiB` |
| `vram_96gb` | `≥ 85 GiB` |

`--grid auto` 用相同阈值选择搜索用的显存档位。不同型号但落入同一档位的测点会合并分析；
原始 JSON 中的 GPU 型号和实际总显存继续保留，用于追溯来源。

<details>
<summary>可选：多台机器的结果合并与绘图（无需重新搜索）</summary>

将各设备的原始 JSON 分目录放在同一个父目录下。以下示例汇总默认网格目录；去掉 `--plot` 及其路径可跳过绘图，无需 matplotlib。

```bash
bash mp_for_fastmd/mp_search/t_mp_sweep.sh --report mp_for_fastmd/results/runs/grid --out mp_for_fastmd/results/report --plot mp_for_fastmd/results/report/scale.svg
```

</details>

## 构造时间与暖启动复用

主搜索为每个 `(slots, precision)` 起新进程，所以 `construct_s` 同时包含模型加载、cuEquivariance
转换、首次精度初始化和图捕获。要看这些成本能否在常驻进程里摊薄，可单独运行：

```bash
python -u mp_for_fastmd/mp_search/t_mp_construct.py \
    --structures 1024 --slots 32 --precision off,fp16 \
    --warmups 3,1 --steps-per-launch 5 --repeats 3
```

脚本每个 worker 只加载一次模型，然后连续构造并执行同一弛豫三次，分别记录：

- `load`：模型加载、cuEquivariance 转换与首次模型预热；JSON 的 `load_timings` 同时给出
  `torch.load`、上卡、cuEquivariance 转换、权重对齐和 `_warm_up` 的分项时间；
- `C1` / `cap1` / `R1`：首次总构造、其中捕获阶段和运行；
- `Cwarm` / `capw` / `Rwarm`：同一常驻进程中后续任务的构造、捕获和运行；
- `cold`：`load + C1 + R1`，用于还原单次冷启动端到端时间；
- `warm`：`Cwarm + Rwarm`，表示模型和该精度的内核已就绪后的单任务时延。
- `meanDE` / `maxDE` / `dSteps`：重复弛豫之间逐结构的平均/最大能量差和最大步数差；
- `--fresh-control`：每个重复另起独立进程，对照“适配器复用”和“独立进程”的轨迹差异，用于
  区分复用状态泄漏与 GPU 归约导致的路径分叉。

`--warmups` 和 `--steps-per-launch` 都支持逗号分隔多值，可以一次检查这些参数对首次捕获的影响。结果中的
`energies` 按结构保存，而不是只比较总能量和。该脚本只做诊断，不更新策略表。
