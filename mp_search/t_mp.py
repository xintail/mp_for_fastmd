"""**MPtrj 上的「槽位 × 精度」弛豫扫描**：回答「混合精度在真实材料体系上到底能不能加速弛豫」。

本脚本位于 ``mytest/mp_search/t_mp.py``。在云上既可直接运行本文件，也可把
``mytest/mp_search`` 整个拷到 ``/root/files/fastMD`` 附近运行。数据根默认优先取
``/root/files/data``；若该目录不存在但仓库根包含 ``mptrj/data``，则使用仓库根::

    python -u mytest/mp_search/t_mp.py \
        --model mace --model-path /root/files/data/pretrained/mace/mace-small.model \
        --dataset /root/files/data/mptrj/data/test-00000-of-00001.parquet \
        --atoms-per-struct 64 --structures 128 --slots auto \
        --precision off,fp16 --out t_mp_result.json

同一份脚本可在**不同的 GPU 主机 / 不同的模型检查点 / 不同的数据集**上分别跑（只需改 ``--model-path`` /
``--dataset`` / ``--atoms-per-struct`` / ``--slots`` 等），每台机器产出一份 JSON，再合并成一张
「显存档位 × 模型 → 最优配置」查找表。**主选取标准 = 端到端时延 construct + run**
（``optimal.criterion == "end_to_end"``），另存 ``run_optimal`` 作为稳态 run 的分解参考。每个配置的完整
信息（构造/run/主机/µs·行步/峰值显存/收敛）仍按下面表格式全量打印。

本文件顶部的常量只是命令行参数的**默认值**；每个配置仍在一个**独立子进程**里跑（一次 OOM 不连累别的）。

================================ 为什么换成 MPtrj ================================

上一轮用的是 WBM 那 5000 个 **2–24 原子（均值 7.2）**的小结构，实测 fp16 只拿到 1.08–1.14×，且很多配置
更慢。而同一张卡、同一份 MACE-small 上，早期拐点实验给出的结论是：

    union 行数   128 结构    256 结构    512 结构   1024 结构   2048 结构
    fp16 加速比    0.77x       1.64x       2.00x      1.77x       1.73x

也就是说**瓶颈是 union 的总行数，不是数据集本身**：低于 ~1800 行 fp16 必输，之上有 1.6–2.0×。
WBM 那批结构太小，要凑到 2048 行就得 290 个槽位，而那次实测里 ``slots=None`` 直接退化成「每个结构一槽位、
5000 行 × 15 个 union、9.03 GiB」，fp16 在构造期就 OOM。

MPtrj 是真实材料（bulk 金属/氧化物，DFT 弛豫轨迹的帧），单结构 32–256 原子。**少量槽位就能把 union 推过拐点**：

    32 槽位 × 64 原子 =  2048 行（拐点）
    64 槽位 × 64 原子 =  4096 行
   128 槽位 × 64 原子 =  8192 行（历史上 1.8× 的原始测点就在这一段）

而且少而大的结构意味着一件事：**窗口数少**（每个窗口之间的主机工作 —— 取回结果、把新结构写进槽位、刷候选
—— 是 fp16 完全无法加速的固定成本）。WBM 那次 ``slots=128`` 有 276 个窗口、16.4 s 主机时间，把 1.33× 的
净算力比摊成了 1.08× 墙钟。MPtrj 上 128 个结构、32–128 槽位只有 1–4 批，这部分噪声本来就小。

============================ 这个脚本量三个东西 ============================

1. **``micro``（单次 eager 参考 + 固定输入误差）**：在**同一批初始坐标**上分别用 off/fp16 走已安装的
   精度路径，量一次含应力求值的时延，并直接比较能量、力、应力误差。它不含窗口周转，也不走整步 CUDA Graph，
   因此**不是弛豫时延的数学上界**，只用于同口径参考和数值误差审计。

2. **``净算力比``（弛豫非周转单位成本）**：弛豫 ``run`` 扣掉窗口间主机时间，再除以 ``evaluated_row_steps``，
   得到 µs/行步；同槽位下 off 与 fp16 之比。它仍含图重放与同步等固定开销，不能等同于纯 GPU kernel 时间。

3. **``墙钟比``**：实际 ``run`` 时延之比，是决定配置性能的直接指标。构造开销另列，单次调用是否划算要看
   ``构造 + run`` 的总时延。

**轨迹发散必须单独报告**：fp16 与 fp32 每步舍入不同，可能在多步弛豫中沿不同路径甚至在相近步数后落到
不同局部极小。因此终态对比只说明轨迹差异；真正的模型数值误差只看 ``micro`` 对相同坐标的 off/fp16 对比。

============================== 数据口径（重要） ==============================

* 只用**原子数完全相同**的结构（``ATOMS_PER_STRUCT``）。这样 ``plan_slots`` 只有一个尺寸档，
  union 行数 = 槽位 × 原子数，可以和上面的 crossover 表**逐点对齐**。尺寸分散的真实使用场景由
  运行时 ``plan_slots`` 处理；这里刻意固定结构尺寸，以单独观察 ``slots × precision``。
* 在当前已扫描分片范围内，每个入选 ``mp_id`` 取已见离子步最大的那一帧（最接近弛豫完成），再叠加
  **固定种子**的位置扰动：MPtrj 的帧很多本来就在极值附近，不扰动的话弛豫 0 步就收敛，量不到任何东西。
  固定种子保证 off/fp16 从**同一初态**出发。
* 取值/扫描全走命令行：``--dataset`` / ``--atoms-per-struct`` / ``--structures`` / ``--slots``。第一次运行会把选好的
  结构缓存成 ``mytest/results/cache/_mptrj_<原子>_<数据集指纹>.pt``；同一原子数的不同结构数共享这一份，
  子进程只截取前 N 个。后续（含每个子进程）直接复用；**换数据集或文件大小会重扫**，不会误用旧缓存。

====================== fp16 之前为什么一次都没测成 ======================

上一轮 6 个 fp16 配置**全部在构造期被拒**：

    NegotiationError: model 'mace' declares 'union', but two of its systems evaluated as one union differ
    ... in energy by 2.19e-05 eV/atom, beyond the tolerance 2.79e-06 eV/atom

这不是"精度没用"，是引擎的**顺序**问题：``multi_system_md._setup`` 原来先装 fp16、再做 union 的
self-check，而 self-check 的容差取自 ``model_dtype`` 的 epsilon 和**同一 batch 形状**重复求值的噪声地板
（fp32 量级）。于是「两种 batch 形状下的 fp16 结果差 2e-5」被拿去比「fp32 的 2.8e-6」——而 2e-5 eV/atom
正是 fp16 的正常形状舍入（0.02 meV/atom），远低于任何物理意义。

已修（``fastmd/interfaces/multi_system_md.py``）：self-check 用**模型声明的参考精度**跑完，再安装精度 ——
这正是 ``ReplicaMolecularDynamics._setup`` 一直的顺序（先 check、后 install）。self-check 检验的是
「一个体系是否看得见别人的原子」这一**结构性**声明，与算力精度无关；fp16 自身的误差由下面精度对比那一节量。

======================== 为什么扫描时把 self-check 关掉 ========================

上面那个顺序修好之后，**同一条错还是会随机出现**（本轮 9 个数据格 4 格中招，3 个 128 原子格的 fp16 连
一次都没测到，而 off 全跑完了 —— 日志只是把它误标成「因显存跳过的槽位」）。原因是判据本身：

    容差 = max(1e-5, 3 × 同形状 3 次重复求值的最大差)        （execution/system_batch.py:1043）

3 次采样估出来的噪声地板方差极大，而 union-vs-alone 的差是 fp32 归约顺序导致的**稳定**偏移
（MACE-small 在 MPtrj 帧上是 2.2e-5 eV/atom = 0.02 meV/atom），既不是 fp16 的错、也不会靠重跑变稳。
所以本扫描默认 ``SELF_CHECK = False``：把这条结构自检关掉，fp16 就像 off 一样每次都能跑完；fp16 自身的
固定输入数值误差由 ``micro`` 在相同坐标上直接量，多步轨迹差异另由终态对比报告。

**证据并没有丢**：扫描另起一个进程，**直接调**同一个 ``systems_self_check``（```selfcheck```），在模型声明的
fp32 下把它算一遍，数字写进 JSON 的 ``self_check`` 字段 —— 过不过都只记录、不抛错。选哪两个体系、
``candidate_skin`` 取多少都照引擎自己的做法，所以与旧记录里 ``evidence["self_check"]`` 同口径。
唯一的代价是构造期少了那 10 次小规模求值（3 次 union + 6 次单算 + 1 次带错晶胞）
—— **构造/端到端两列因此变短，与开了自检的旧记录不可直接比**（run 时延不受影响）。

另外，主循环**不再因为自检失败短路整行**：以前一条自检错就把这一行的每个 槽位 × 精度 × 排空 都短路掉、
还把它们伪造成「因显存跳过」，一行数据全没；现在只丢出错的那一格，其余照跑（``SELF_CHECK=True`` 时的兜底）。

============================== 子进程隔离 ==============================

每个配置 ``subprocess`` 起一个新解释器：一次 OOM / cuequivariance 的 ``cudaMallocAsync`` 失败会把 CUDA
上下文弄坏，一个坏上下文会连累后面所有配置（上一轮 ``slots=1024 off`` 那行就是这样消失的）。独立进程同时
让每行的显存峰值是干净的。

============================== 排空（drain） ==============================

``DRAINS`` / ``--drain`` 决定「结构收敛离开槽位后，要不要重新捕获 union 以剔掉死行」：

    ``on``（默认，= 库默认/生产配置）  收敛一个就 compact 一次，union 缩小，死行被剔掉
    ``off``                            不排空，union 一直保持**捕获时的最大形状** → 死行最多
    ``both``                           两组都跑（每个 ``(槽位, 精度)`` 多一次运行，时间翻倍）

**为什么它是 fp16 的隐形杀手**：每排空一次 union 就变小，行数可能掉回拐点以下，fp16 的收益随之衰减
（上一轮实测 ``recapture 2 / compact 2 / 排空 2``）。所以：

  * 表格的「✓」列用的是**捕获时**的行数（``plan`` 里的 union_size 决策），不是排空之后的末期布局
    —— 那才是每次 GEMM 实际看到的形状；
  * 明细行会写出 ``捕获行数 N/union → 末期 [..]（排空把它缩小了）``，两者差多少就是排空吃掉的行数；
  * 扫描时默认只跑生产配置 ``on``；想知道「排空要付多少钱」就 ``--drain both``，汇总里会多一张对照。

============================== 怎么读这张表 ==============================

每行是一个配置（``槽位 × 精度 × 排空``），紧跟两行明细。列的含义：

    槽位/规划    请求的槽位数 / 引擎实际规划的槽位数（``None`` 时两者可能不同）
    精度          off=fp32 基线、fp16=显式装混合精度、auto=库的 linear_precision="auto"
    排空          是否开排空（见上一节）
    构造s / run s / 构造%   构造（首个窗口前的一次性开销）/ 弛豫本身 / 构造占总时延的比例
    union / 行/union        捕获的 union 个数 / 每个 union 的行数 = 槽位 × 原子数
    ✓ 列          捕获行数 ≥ **拐点假设**（``assumed_min_rows()``）时打 ✓ —— 只是假设，不是结论
    窗口          结构被分成多少批喂进去（= 结构数 / 槽位）；窗口越多主机周转越贵
    峰值GiB/占卡  显存峰值与占卡比例（构造期峰值在明细行里）
    收敛% / 步数  收敛结构占比 / 平均步数（``收敛 118 步数上限 10`` 说明基本不触顶）
    每结构ms      端到端（含构造）每结构时延
    vs墙钟        run 时延相对同组 off 的比 —— **论文里要报的那个数**
    vs净算力      扣掉窗口间主机、再除以 row_steps 后的非周转单位成本比

判据（按下面这几条走，不要只看一行）：

    净算力比 ≈ micro 参考，但 vs墙钟 明显更低     → 差距来自窗口周转、轨迹步数差与死行，查 slots/drain
    净算力比 本身就很低                            → 这批负载形状吃不到，论文里如实写
    vs墙钟 > 1 且 vs净算力 > 1，但 收敛/终点变化   → 看轨迹终态差异，必要时做 FP32 精修

显存被跳过 / OOM 的槽位会在总结里列出来（「因显存跳过的槽位」），说明**为什么没测那个更大的值**，
不是失败。终态对比即使限制为「步数相同」也仍含轨迹分歧；它不能替代相同输入下的数值误差。

============================ 产物 = 一张查找表 ============================

每次运行在 ``--out`` 处写一份 JSON（schema ``t_mp_adaptive_scan/v3``）。它就是**要在多台主机 / 多个
模型检查点上分别产出、再合并成查找表**的那块拼图：

    主键（用户能给的，也是合并脚本的分组键）:
      gpu.vram_id / gpu.total_gib         显存档位（11/24/48/64/96 GiB）
      model.family + model.path           哪个模型家族 / 哪个检查点
      data.atoms_per_struct               用户数据里每结构原子数的典型值
      data.structures                     单批（一次 relax 调用）的结构数
    值:
      optimal.slots / precision / drain   按 ``selection_criterion="end_to_end"`` 选出的单次调用最优配置
      run_optimal.slots / precision       run 最快配置（不包含构造成本）
      optimal.plateau_slots_within_pct    ±5% 内同样好的槽位范围（平台比单点可信）
    支撑字段（可离线换口径重排，不用重跑）:
      runs[]            全部测点：构造/run/主机/total、每结构 ms、行步、µs/行步、行/union、
                        峰值（含构造期）、窗口/union/批次、捕获/recapture/compact/排空、
                        收敛/步数上限/失败、ok/error
      config            跨机**可比性锚点**：execution/profile/cell_filter/steps_per_launch/
                        union_rows/perturb/seed/max_steps/fmax/drains/self_check（不一致就不可比）
      upper             兼容键：单次 eager 参考（不是弛豫上界）：fp32/fp16 ms、加速比与 E/F/S 误差
      accuracy          相同输入的固定状态误差 + 两条弛豫轨迹的终点差异（分开标注）
      mixed_precision   铺网格假设、已测失败侧上界、已测获胜侧下界与阈值证据状态
      skipped_slots     因显存/预算被跳过的槽位及原因（**只**记显存原因，不再混进别的错）
      self_check_rejected
                        构造期被「批量契约自检」拒掉的**单格**（不是整行；默认关掉自检时为 []）
      data.dataset      数据集绝对路径（连同 perturb/seed 一起进缓存指纹）
      data.structures_requested
                        ``--structures`` 的**请求值**。``structures < structures_requested`` 说明该尺寸在
                        语料里的 mp_id 不够多，槽位被静默钳下来了 —— 这一行不能当成「结构数没影响」的证据
      row_error         整行一条结果都没有时才有值（通常是所有配置都在构造期被批量契约自检拒了），
                        合并脚本据此在查找表里把它列成空行。**单条自检失败不再短路整行** —— 只丢那一格
                        （记进 ``self_check_rejected``），其余 槽位 × 精度 照跑

锚点（``config`` + ``data`` 里的 max_steps/fmax + ``model`` + ``gpu``）任意一项不一致的两个 JSON，
**不能**放进同一张表 —— 合并脚本会检查并显式标 ``!! 不可比``。``max_steps`` / ``fmax`` 尤其重要：
500 步下构造占 63–79%，最优配置可能直接从「run 最快」翻转成「端到端最省」。``self_check`` 也在锚点里：
它只改构造时间（关掉后构造少 10 次小规模求值），所以本版默认关掉之后，与更早的 JSON 混表会被标不可比
—— run 时延与加速比那几列仍然可比。
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)

HERE = os.path.dirname(os.path.abspath(__file__))


def _find_repo_root(here: str) -> str:
    """Walk upward from this script until the directory containing ``fastmd`` is found."""
    env_root = os.environ.get("FASTMD_REPO_ROOT") or os.environ.get("REPO_ROOT")
    if env_root and os.path.isdir(os.path.join(env_root, "fastmd")):
        return os.path.abspath(env_root)
    candidate = here
    for _ in range(8):
        if os.path.isdir(os.path.join(candidate, "fastmd")):
            return candidate
        parent = os.path.dirname(candidate)
        if parent == candidate:
            break
        candidate = parent
    return os.path.dirname(here)


ROOT = _find_repo_root(HERE)
SEARCH_ROOT = os.path.dirname(HERE)
CACHE_DIR = os.environ.get("FASTMD_MP_CACHE_DIR") or os.path.join(SEARCH_ROOT, "results", "cache")
DATA_ROOT = os.environ.get("FASTMD_DATA_ROOT") or os.environ.get("DATA_ROOT")
if not DATA_ROOT:
    for _candidate in ("/root/files/data", ROOT):
        if os.path.isdir(os.path.join(_candidate, "mptrj", "data")):
            DATA_ROOT = _candidate
            break
    else:
        DATA_ROOT = "/root/files/data"
sys.path.insert(0, ROOT)

# ============================== 数据 ==============================
# MPtrj 的 test 分片在前（小、快），不够再从 train 分片补；凑够结构数后扫完当前分片再停。
# 默认只取 3 个分片：既保留 test，又把 7/64/128 原子的有效去重供给维持在
# 1184 / 1627 / 134 个结构，足够覆盖 t_mp_search 默认负载（512/512/128）
# 以及 t_mp_sweep 默认的 7/64 原子 1024 结构请求。
DATASET = (
    os.path.join(DATA_ROOT, "mptrj", "data", "test-00000-of-00001.parquet"),
    os.path.join(DATA_ROOT, "mptrj", "data", "train-00004-of-00008.parquet"),
    os.path.join(DATA_ROOT, "mptrj", "data", "train-00005-of-00008.parquet"),
)
ATOMS_PER_STRUCT = 64            # 每个结构的原子数；None = 自动（MPtrj 里帧数最多的那个 ≥ MIN_ATOMS 的尺寸）
MIN_ATOMS = 32                   # ATOMS_PER_STRUCT=None 时，只在 ≥ 这么多原子的尺寸里挑
STRUCTURES = 128                 # 用多少个结构（必须 ≥ 最大槽位数）
PERTURB = 0.10                   # 初态位置扰动幅度（Å），固定种子 → 所有配置同一初态
SEED = 0
SCAN_ROWS = 400_000              # 自动挑尺寸时最多扫多少帧
MAX_STEPS = 500                  # 弛豫步数上限（论文里这个值和构造占比一起报）
FMAX = 0.05                      # 收敛判据 eV/Å（含晶胞过滤器的行）

# ============================== 模型/执行 ==============================
MODEL = "mace"
MODEL_PATH = os.path.join(DATA_ROOT, "pretrained", "mace", "mace-small.model")
DEVICE = "cuda"
EXECUTION = "whole_step"
PROFILE = "topology"
CELL_FILTER = "frechet"
STEPS_PER_LAUNCH = 5             # = 库默认；一个窗口（一次图启动）里走几步
CAPACITY_WARMUP = 3              # 首次图捕获前的侧流 warmup 窗口数；正式搜索默认 3
UNION_ROWS = None                # 一个 union 最多多少行（None = 引擎按吞吐/显存自己定）
TRAJECTORY_INTERVAL = None
# 批量契约自检（``MultiSystemMolecularDynamics`` 构造时「union 求值 vs 各自单独求值」的对照）：
# ``False`` = 关掉，让 fp16 像 off 一样**每次都能跑完**。理由（本轮 nohup.out 的 4 处构造期失败）：
#   * 它跟 ``linear_precision`` **无关**：跑在装混合精度之前、用模型声明的参考精度（fp32，见
#     ``fastmd/interfaces/multi_system_md.py:358-379``），比较的也永远是同一对结构（索引 0/1）。
#   * 容差 = ``max(1e-5, 3 × 同形状 3 次重复求值的最大差)``（``execution/system_batch.py:1043``）。3 次
#     采样估出来的噪声地板方差极大，而 MACE-small 在 MPtrj 帧上 union-vs-alone 的差是**稳定**的
#     2.2e-5 eV/atom（fp32 归约顺序不同，0.02 meV/atom，物理上无害）→ 同一组参数重跑一次报数就变。
#     本轮 9 个数据格里 4 格因此整行中断，3 个 128 原子格连 fp16 一次都没测到（off 全都跑完了）。
#   * 它检验的是「一个体系会不会看见别人的原子」这一**结构性**声明，与算力精度无关。本扫描要的精度证据
#     由「逐结构精度对比」那一节直接量（off/fp16 同初态、同统计），比这条自检强得多。
# **证据不丢**：扫描另起一个进程直接调 ``systems_self_check`` 记一份（见 ``selfcheck``），写进 JSON 的
# ``self_check`` 字段 —— 过不过都只记录、不抛错。所以这里关掉的只是「构造期未过就抛 NegotiationError」
# 那条路径，不是「不做检查」。
# 代价：``plan_record()`` 里没有那条 ``self_check`` 证据；构造期少 10 次小规模求值（3 次 union + 6 次单算 +
# 1 次带错晶胞，见 ``systems_self_check``）→ **构造时间比开了自检的记录短**，新旧 JSON 的「构造/端到端」
# 两列不能直接比（run 时延不受影响）。
SELF_CHECK = False
# 独立的批量契约证据进程会加载一次模型；冷搜索阶段可跳过，最终候选再补测。
SELF_CHECK_EVIDENCE = True
# 构造期显存拟合探针：生产中默认打开；搜索扫描可通过 --no-memory-probe 跳过它的多次
# eager/capture，直接让最终 union 捕获的真实 OOM 回退给出该卡上限。
MEASURE_MEMORY = True
# 尚未进入槽位的结构元素/邻居检查：生产默认开启；固定数据集搜索可跳过。
VALIDATE_QUEUED = True
# 排空：结构收敛离开槽位后，把 union 重新捕获以剔掉死行。``True`` = 库默认。
# **这是 fp16 的隐形杀手**：每排空一次 union 就变小，行数掉回拐点以下，fp16 的收益随之衰减（上一轮
# ``recapture 2 / compact 2 / 排空 2``）。默认只跑生产配置（``True``）；想看「排空要付多少钱、不排空时
# fp16 能拿多少」就把 (True, False) 两组都放进来 —— 每个 (槽位, 精度) 多一次运行，汇总里会自动多一张
# 「排空的代价」对照表。
DRAINS = (True,)

# ============================== 要扫的配置 ==============================
# 行数 = 槽位 × ATOMS_PER_STRUCT，正好横跨上面 crossover 表的拐点。
# ``SLOTS`` 三种取值：
#   * ``"auto"``  —— 脚本按数据大小（每结构原子数）+ GPU 显存**自适应**生成候选槽位（以混合精度拐点为中心
#     几何展开），自动找到最小时延的槽位，并在汇总里给出「最佳槽位 / 范围 / 最佳加速比 / 混合精度启动条件」。
#   * ``None``    —— 引擎自己规划（按吞吐 + 显存，可能每个结构一槽位），作为「生产默认」对照。
#   * ``int`` 或元组 —— 手动扫描（全面测试大/小数据用，逐个值都跑）。
SLOTS = "auto"
# ``PRECISIONS`` 里可放 ``"off"`` / ``"fp16"`` / ``"auto"``：
#   * ``"off"``  = IEEE FP32 基线（必须放第一个，墙钟/净算力比都以它为准）。
#   * ``"fp16"`` = 显式装混合精度（无条件，用于量"这笔交易"到底值不值）。
#   * ``"auto"`` = 库的 ``linear_precision="auto"``：按**实际 union 行数是否达到配置阈值**自动决定是否装 fp16。
#     脚本自己的"数据驱动 auto"决策（实测 off/fp16 后挑更快那个）在汇总里单独给出，与库的 auto 对照。
PRECISIONS = ("off", "fp16")
ACCURACY_SLOTS = "auto"         # 轨迹终态对比用哪个槽位：整数 | None（不做）| "auto"（最接近假设的已测候选）
MICRO = True                     # 先跑同状态单次参考与 E/F/S 数值误差（不是弛豫上界）
MICRO_REPEAT = 5
# 显存预算：用已测的 (总行数, 峰值) 外推下一个更大槽位的峰值，超过这个比例就跳过（省时间）。
# 真正的安全网是子进程 OOM 兜底——每个配置独立进程，一次 OOM 不连累别的，最小槽位的 off 永远先跑、必能完成。
MEMORY_BUDGET = 0.85
# 「最佳槽位范围」的容差：与最佳时延相差 ≤ 这个比例的槽位都算"同样好"（平台/plateau 比单点更稳、更可信）。
PLATEAU_TOLERANCE = 0.05
# 混合精度拐点的**初始假设**（不是结论）：只用来自适应地铺候选槽位、给表格打「✓」。
# 库里的 ``RECOMMENDED_MIN_UNION_ROWS = 2000`` 是保守的启动阈值；不同后端、模型与执行路径要实测。
# 所以：
#   * 扫描后报告已测失败侧上界与获胜侧下界；没有同时覆盖两侧时不能声称找到了精确拐点；
#   * 想换一个假设去铺网格，用 ``--min-union-rows``（如 512），候选槽位会跟着整体下移。
MIN_UNION_ROWS = None            # None = 用库里的 RECOMMENDED_MIN_UNION_ROWS

# 显存档位：与 t_mp_search.sh --grid auto 使用相同阈值。策略按档位组织，
# 不按 GPU 型号组织；实际型号和总显存只作为来源信息保留。
VRAM_TIERS = ((85.0, 96), (56.0, 64), (40.0, 48), (20.0, 24), (0.0, 11))


def vram_tier_info(gib: float | None) -> dict:
    """Map a measured total VRAM in GiB to the shared 11/24/48/64/96 GiB tier."""
    try:
        value = float(gib)
    except (TypeError, ValueError):
        raise ValueError(f"invalid VRAM size: {gib!r}") from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"invalid VRAM size: {gib!r}")
    for index, (lower, nominal) in enumerate(VRAM_TIERS):
        if value >= lower:
            upper = VRAM_TIERS[index - 1][0] if index > 0 else None
            return {
                "vram_id": f"vram_{nominal}gb",
                "vram_tier_gib": nominal,
                "vram_range_gib": [lower, upper],
            }
    raise ValueError(f"invalid VRAM size: {gib!r}")

_COLUMNS = ("num_atoms", "mp_id", "ionic_step", "numbers", "positions", "cell", "pbc")


# ============================== 拐点假设 ==============================
def assumed_min_rows() -> int:
    """当前使用的拐点**假设**（行/union）：命令行 ``--min-union-rows`` 给了就用它，否则用库里的常量。

    它只决定「候选槽位围绕哪个行数铺开」和表格里那个 ✓ 的位置 —— **结论必须以实测上下界为准**
    （见 ``_inflection``）。之所以可覆盖：不同模型后端、GPU 与执行路径的阈值未必一致。
    """
    if MIN_UNION_ROWS is not None:
        return int(MIN_UNION_ROWS)
    from fastmd.accuracy.mixed_precision import RECOMMENDED_MIN_UNION_ROWS
    return int(RECOMMENDED_MIN_UNION_ROWS)


def assumed_source() -> str:
    """拐点假设的来源（写进 JSON，方便事后分辨「这行是按 2000 铺的网格还是按 512 铺的」）。"""
    return "--min-union-rows" if MIN_UNION_ROWS is not None else "library:RECOMMENDED_MIN_UNION_ROWS"


# ============================== 父进程：取数据 ==============================
def _mat(value, dtype=float):
    """把 parquet 的 object-array-of-arrays 展平成 2D 数值数组。"""
    import numpy as np
    if isinstance(value, np.ndarray) and value.dtype == object:
        return np.stack(list(value)).astype(dtype)
    return np.asarray(value, dtype=dtype)


def _rebuild(row: dict, index: int):
    """把一行 MPtrj 帧重建成合格的 ASE Atoms；不合格（非周期/退化晶胞/非有限值）返回 None。"""
    import numpy as np
    from ase import Atoms
    pbc = np.asarray(row["pbc"][index], dtype=bool)
    if pbc.shape != (3,) or not pbc.all():
        return None
    try:
        numbers = _mat(row["numbers"][index], int)
        positions = _mat(row["positions"][index], float).reshape(-1, 3)
        cell = _mat(row["cell"][index], float).reshape(3, 3)
    except Exception:                      # noqa: BLE001 —— 坏行直接跳过
        return None
    if numbers.size == 0 or positions.shape[0] != numbers.size:
        return None
    if not (np.isfinite(positions).all() and np.isfinite(cell).all()):
        return None
    atoms = Atoms(numbers=numbers, positions=positions, cell=cell, pbc=pbc)
    if abs(atoms.get_volume()) < 1.0:      # 退化成平面/点，弛豫没有意义
        return None
    atoms.info["mp_id"] = row["mp_id"][index]
    atoms.info["ionic_step"] = int(row["ionic_step"][index] or 0)
    return atoms


def _target_batches(path: str, target: int):
    """按 ``num_atoms == target`` 在 Arrow 侧过滤后流式返回 parquet 行。

    旧实现先读取全部列（含 positions/cell），再在 Python 中逐行判原子数；这里让
    pyarrow.dataset 下推过滤并只物化目标行，避免解码绝大多数无关帧。
    """
    import pyarrow.dataset as ds
    scanner = ds.dataset(path, format="parquet").scanner(
        columns=list(_COLUMNS),
        filter=ds.field("num_atoms") == int(target),
        batch_size=4096,
    )
    for batch in scanner.to_batches():
        yield {name: batch.column(index).to_pylist() for index, name in enumerate(_COLUMNS)}


def harvest(paths, target: int, want: int) -> list:
    """流式扫 parquet，取原子数**恰好等于** ``target`` 的结构。

    先按文件顺序选前 ``want`` 个不同 ``mp_id``；凑满后继续扫完**当前分片**，只为已入选的
    ``mp_id`` 更新更大的离子步，然后停止。这样不会在凑满数量时截断当前分片的后半段、把
    同一结构的更高离子步漏掉。为了保持跨机可复现，必须使用相同的文件顺序。
    """
    chosen = {}
    for path in paths:
        if len(chosen) >= want:
            break
        if not os.path.exists(path):
            continue
        print(f"  扫描 {path} ...", flush=True)
        for row in _target_batches(path, target):
            for index in range(len(row["num_atoms"])):
                mp_id, step = row["mp_id"][index], int(row["ionic_step"][index] or 0)
                kept = chosen.get(mp_id)
                if kept is not None and kept[0] >= step:
                    continue
                if kept is None and len(chosen) >= want:
                    continue
                atoms = _rebuild(row, index)
                if atoms is not None:
                    chosen[mp_id] = (step, atoms)
    print(f"  得到 {len(chosen)} 个 {target} 原子的结构（不同 mp_id）", flush=True)
    return [atoms for _, atoms in list(chosen.values())[:want]]


def _auto_target() -> int:
    """扫前 ``SCAN_ROWS`` 帧的 ``num_atoms``，取 ≥ ``MIN_ATOMS`` 里最多的一种尺寸。"""
    import numpy as np
    counts, seen = {}, 0
    for path in DATASET:
        if seen >= SCAN_ROWS or not os.path.exists(path):
            continue
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=65536, columns=["num_atoms"]):
            values, tally = np.unique(batch.column(0).to_numpy(), return_counts=True)
            for size, number in zip(values.tolist(), tally.tolist()):
                counts[int(size)] = counts.get(int(size), 0) + int(number)
            seen += len(batch)
            if seen >= SCAN_ROWS:
                break
    big = {size: number for size, number in counts.items() if size >= MIN_ATOMS}
    if not big:
        raise SystemExit(f"MPtrj 前 {SCAN_ROWS} 帧里没有 ≥ {MIN_ATOMS} 原子的结构")
    best = max(big, key=lambda size: big[size])
    top = sorted(big.items(), key=lambda item: -item[1])[:8]
    print(f"[数据] 自动选尺寸 {best} 原子（前 {seen} 帧的最常见大尺寸）；帧数前 8："
          + " ".join(f"{size}→{number}" for size, number in top), flush=True)
    print("       想钉死就设 ATOMS_PER_STRUCT", flush=True)
    return best


def _dataset_key() -> str:
    """数据集指纹（8 位）：换了数据路径、文件大小、采样版本、扰动幅度或种子就重扫结构。

    缓存文件名以前只有 ``_mptrj_{原子}x{结构数}.pt``，于是「同一尺寸、不同数据集」会静默复用旧结构——
    在一台机器上扫多个数据集时，这会让你以为换了数据、其实跑的还是上一份。把数据集集合（绝对路径）
    与扰动参数一起哈希进文件名，就不会串味了。
    """
    import hashlib
    blob = "|".join(os.path.abspath(path) for path in DATASET)
    sizes = "|".join(str(os.path.getsize(path)) if os.path.exists(path) else "-1" for path in DATASET)
    blob += f"|sizes={sizes}|harvest=v3|perturb={PERTURB}|seed={SEED}"
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:8]


def _warn_short(found: int, target: int) -> None:
    """供给不足（该尺寸的 mp_id 没那么多）时明确告警：``--structures`` 的请求值会**静默**被钳下来。

    ``harvest`` 是硬筛「恰好 N 原子 + 每个 mp_id 一帧」，所以 ``--structures`` 只是**上限**。钳位本身
    改大 STRUCTURES 也救不回来（数据里就那么多），但必须在日志里说出来 —— 否则同一批数据上
    ``s1024`` 与 ``s512`` 两格会产出几乎一模一样的结果，看起来像「结构数对结论没影响」。
    """
    if found >= STRUCTURES:
        return
    print(f"  !! 只找到 {found} 个 {target} 原子的结构（要求 {STRUCTURES}）：本行实际按 {found} 个跑，"
          f"最大槽位被钳到 {found}。该尺寸的供给就这么多，改 --structures 也没用；"
          f"想让这一格有意义就换一个供给充足的原子数。", flush=True)


def prepare() -> tuple[str, int, int]:
    """准备（并缓存）本轮的弛豫结构：同尺寸、每个 mp_id 一帧、固定种子的位置扰动。

    返回 ``(缓存路径, 结构数, 每结构原子数)``；子进程只读这个 ``.pt``，避免每个配置都重扫 parquet。
    缓存名只带原子数、数据集指纹与采样版本，不再带结构数；同一原子数的 128/512/1024
    配置共享一个缓存，子进程按本行请求截取前 N 个，避免重复保存与重复扫描同一批结构。
    """
    import numpy as np
    import torch
    target = ATOMS_PER_STRUCT or _auto_target()
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"_mptrj_{target}_{_dataset_key()}.pt")
    if os.path.exists(path):
        structures = torch.load(path, weights_only=False)
        if len(structures) >= STRUCTURES:
            selected = structures[:STRUCTURES]
            print(f"[数据] 复用共享缓存 {path}：取前 {len(selected)} 个"
                  f"（缓存 {len(structures)} 个 × {len(selected[0])} 原子）", flush=True)
            _warn_short(len(selected), target)
            return path, len(selected), len(selected[0])
        print(f"[数据] 共享缓存只有 {len(structures)} 个，少于本次请求 {STRUCTURES}，重新采样 ...",
              flush=True)
    print(f"[数据] 从 MPtrj 取 {STRUCTURES} 个 {target} 原子的结构 ...", flush=True)
    structures = harvest(DATASET, target, STRUCTURES)
    if len(structures) < 8:
        raise SystemExit(f"只找到 {len(structures)} 个 {target} 原子的结构；把 ATOMS_PER_STRUCT / STRUCTURES 改小")
    _warn_short(len(structures), target)
    rng = np.random.default_rng(SEED)
    for atoms in structures:
        atoms.positions += rng.uniform(-PERTURB, PERTURB, atoms.positions.shape)
        if target and len(atoms) != target:
            raise SystemExit(f"取到 {len(atoms)} 原子的结构，与目标 {target} 不符")
        atoms.calc = None
    torch.save(structures, path)
    elements = sorted({int(number) for atoms in structures for number in atoms.get_atomic_numbers()})
    print(f"[数据] 缓存到 {path}：{len(structures)} 个 × {len(structures[0])} 原子 | 元素 {elements} | "
          f"扰动 ±{PERTURB} Å（种子 {SEED}）", flush=True)
    return path, len(structures), len(structures[0])


def _load_structures(cache: str, n_structures: int | None = None):
    """读取共享结构缓存；``n_structures`` 是本行真实请求的结构数。"""
    import torch
    structures = torch.load(cache, weights_only=False)
    if n_structures is not None:
        structures = structures[:max(0, int(n_structures))]
    if not structures:
        raise ValueError(f"结构缓存为空或截取数量非法：{cache} n={n_structures}")
    return structures


# ============================== 子进程：公共 ==============================
def sync() -> None:
    """GPU 是异步的：只有在设备空闲时读墙钟才有意义。"""
    import torch
    if torch.cuda.is_available() and torch.device(DEVICE).type == "cuda":
        torch.cuda.synchronize()


def card_gib() -> float:
    """这张卡的总显存（GiB），用来把峰值换算成「占卡百分比」。"""
    import torch
    if not (torch.cuda.is_available() and torch.device(DEVICE).type == "cuda"):
        return float("nan")
    return torch.cuda.get_device_properties(torch.device(DEVICE)).total_memory / 2**30


def _peak() -> float:
    import torch
    try:
        return torch.cuda.max_memory_allocated() / 2**30
    except Exception:            # 上下文被 OOM 弄坏时读不了，别让它盖住真正的报错
        return float("nan")


# ============================== 子进程：micro 单次参考 ==============================
def _timed_cuda_call(fn, *, warmup: int = 2, repeat: int = 5) -> float:
    """Synchronized average CUDA wall time in seconds (standalone; no mytest import)."""
    for _ in range(warmup):
        fn()
    sync()
    started = time.perf_counter()
    for _ in range(repeat):
        fn()
    sync()
    return (time.perf_counter() - started) / repeat


def _make_micro_batch(adapter, structures):
    """Build the same slot-union batch used by relaxation, without mytest helpers."""
    import numpy as np
    import torch
    from fastmd.execution.replica_batch import union_capacity, union_triplet_capacity
    from fastmd.execution.system_batch import SlotLayout, slot_union_builder, slot_union_demand

    atoms = [len(system) for system in structures]
    layout = SlotLayout(tuple(atoms))
    positions = torch.cat(
        [torch.tensor(system.positions, dtype=torch.float64) for system in structures]
    ).to(DEVICE)
    numbers = torch.cat(
        [torch.tensor(system.numbers, dtype=torch.int32) for system in structures]
    ).to(DEVICE)
    cells = torch.stack(
        [torch.tensor(system.cell.array, dtype=torch.float64) for system in structures]
    ).to(DEVICE)
    pairs, triplets = slot_union_demand(
        adapter, positions, layout=layout, cells=cells, atomic_numbers=numbers,
        atoms=atoms, candidate_skin=0.0, device=DEVICE,
    )
    builder = slot_union_builder(
        adapter, layout=layout, cells=cells, atomic_numbers=numbers, atoms=atoms,
        u_capacity=union_capacity(pairs),
        t_capacity=union_triplet_capacity(triplets) if triplets else 0,
        candidate_skin=0.0, device=DEVICE,
    )
    graph, _status = builder.build(positions)
    return builder.batch, graph


def micro(cache: str, targets, n_structures: int | None = None) -> int:
    """同一批结构、同一行数上的「单次 eager 求值」参考，以及同状态数值误差。

    这里调用的是正在扫描的**同一条已安装精度路径**（``install_linear_precision``），并同时记录
    能量、力、应力误差。它不是弛豫时延的数学上界：弛豫走多层 CUDA Graph，且还包含窗口调度，
    与单次 eager 调用不是同一执行路径。旧版把未保护的裸 autocast 标成“上界”，导致同一个
    512 行配置出现“micro 0.50×、弛豫净算力 1.22×”的矛盾；本函数只作为同口径参考。
    """
    import torch
    from fastmd.adapters import load_adapter
    from fastmd.accuracy.mixed_precision import install_linear_precision
    from fastmd.execution.system_batch import system_energy_derivative
    from fastmd.precision import IMPLEMENTATION_TOLERANCES, matmul_precision_scope

    record = dict(mode="micro_single_eval", ok=False, complete=False, rows=[], error=None)
    try:
        structures = _load_structures(cache, n_structures)
        adapter = load_adapter(model=MODEL, model_path=MODEL_PATH, device=DEVICE)
        adapter.module.eval()
        for parameter in adapter.module.parameters():
            parameter.requires_grad_(False)
        for slots in targets:
            item = dict(slots=slots, rows=None, atoms=None, ok=False, error=None)
            try:
                subset = structures[:slots]
                batch, graph = _make_micro_batch(adapter, subset)
                rows = int(batch.species.shape[0])
                item.update(rows=rows, atoms=len(subset[0]))

                def call(stress: bool = True):
                    return system_energy_derivative(adapter, batch, graph, stress=stress)

                with matmul_precision_scope("highest"):
                    ref_e, ref_f, ref_s = call()
                    base_ms = _timed_cuda_call(call, warmup=2, repeat=MICRO_REPEAT) * 1e3

                guard = install_linear_precision(
                    adapter.module, "fp16", union_rows=rows, family="mace" if MODEL == "mace" else None
                )
                if not guard.active:
                    raise RuntimeError(f"fp16 计划未生效：{guard.plan.reason}")
                try:
                    with matmul_precision_scope("highest"):
                        energy, forces, stress = call()
                        half_ms = _timed_cuda_call(call, warmup=2, repeat=MICRO_REPEAT) * 1e3
                finally:
                    guard.restore()

                de = energy.detach().double() - ref_e.detach().double()
                per_atom = de / len(subset[0])
                df = forces.detach().double() - ref_f.detach().double()
                ds = stress.detach().double() - ref_s.detach().double()
                energy_abs_max = float(per_atom.abs().max()) * 1e3
                force_rms = float(df.square().mean().sqrt())
                force_max = float(df.abs().max())
                ieee = IMPLEMENTATION_TOLERANCES["ieee"]
                tf32 = IMPLEMENTATION_TOLERANCES["tf32"]
                item.update(
                    ok=True,
                    fp32_ms=base_ms,
                    fp16_ms=half_ms,
                    speedup=(base_ms / half_ms) if half_ms > 0 else float("nan"),
                    bias=float(per_atom.mean()) * 1e3,
                    rms=float(per_atom.square().mean().sqrt()) * 1e3,
                    energy_abs_max_mev_per_atom=energy_abs_max,
                    energy_max_eV=float(de.abs().max()),
                    force_rms_eVA=force_rms,
                    force_max_eVA=force_max,
                    stress_max_eV_A3=float(ds.abs().max()),
                    within_ieee_gate=bool(
                        energy_abs_max * 1e-3 <= ieee["energy_error_eV_per_atom"]
                        and force_rms <= ieee["force_RMSE_eV_A"]
                        and force_max <= ieee["force_max_error_eV_A"]),
                    within_tf32_gate=bool(
                        energy_abs_max * 1e-3 <= tf32["energy_error_eV_per_atom"]
                        and force_rms <= tf32["force_RMSE_eV_A"]
                        and force_max <= tf32["force_max_error_eV_A"]),
                    manifest=guard.manifest(),
                )
            except BaseException as error:  # noqa: BLE001 —— 一格 micro 失败不丢其它行
                item["error"] = f"{type(error).__name__}: {str(error)[:400]}"
                if _is_oom(item):
                    record["rows"].append(item)
                    break
            record["rows"].append(item)
        successful = [row for row in record["rows"] if row.get("ok")]
        record["ok"] = bool(successful)
        record["complete"] = bool(successful) and len(successful) == len(targets)
        if not record["ok"] and not record.get("error"):
            record["error"] = "所有 micro 测点都失败"
    except BaseException as error:      # noqa: BLE001 —— micro 只是对照，失败不能拖垮主扫描
        record["error"] = f"{type(error).__name__}: {str(error)[:400]}"
    print("@@MICRO@@" + json.dumps(record), flush=True)
    return 0


# ============================== 子进程：直接调 systems_self_check ==============================
def selfcheck(cache: str, n_structures: int | None = None) -> int:
    """**直接调** ``systems_self_check`` 留一份「批量契约」证据：不经过引擎的协商，也就不会中断任何一格。

    ``SELF_CHECK=False``（见文件顶部）关掉的是**引擎在构造期**那条自检：未过就抛 ``NegotiationError``，
    那一格数据全丢（本轮 4 格中招、3 个 128 原子格连 fp16 一次都没测到）。这里换个做法 —— 单独起一个进程，
    把同一个函数在**模型声明的精度**（没装 fp16）下调一次，只把数字记进 JSON：

      * 证据还在：union 求值 vs 各自单独求值 的力/能量差、噪声地板、容差、过没过，一项不少；
      * 判据过不过**只记录、不抛错** —— 它本来就压在临界线上（容差 = ``max(1e-5, 3 × 同形状 3 次重复
        求值的最大差)``，样本量只有 3，见 ``execution/system_batch.py:1043``），重跑一次报数就变；
      * 选哪两个体系、``candidate_skin`` 取多少，都照引擎自己的做法
        （``interfaces/multi_system_md.py:348``、``618-632``），所以这两个数和旧 JSON 里
        ``evidence["self_check"]`` 同口径、能直接对上。

    放在独立进程里的理由：**显存**。弛豫子进程构造完 union 之后显存已经占满，再插一次 eager 求值可能
    OOM；这个进程只有模型和 2 个小体系（+ ``vacant`` 个空位行），显存充裕，失败也只变成一行 ``error``。
    """
    import torch

    from fastmd import InferenceConfig
    from fastmd.adapters import load_adapter
    from fastmd.engine.policy import fusion_scope
    from fastmd.execution.system_batch import systems_self_check

    record = dict(mode="self_check", ok=False, error=None, result=None)
    try:
        structures = _load_structures(cache, n_structures)
        adapter = load_adapter(model=MODEL, model_path=MODEL_PATH, device=DEVICE)
        # 引擎在自检之前做的两件事，这里照做，否则 MatRIS 这类模型记下的数与旧记录不是同一条路：
        # eval + 冻结权重（interfaces/multi_system_md.py:334-339）、融合作用域（同文件 357 行）。
        adapter.module.eval()
        for parameter in adapter.module.parameters():
            parameter.requires_grad_(False)
        # candidate_skin 从 InferenceConfig 读，别写死 2.0：引擎取的就是 self._config.capacity.candidate_skin
        config = InferenceConfig(execution=EXECUTION, optimization_profile=PROFILE, linear_precision="off")
        pair, indices = _self_check_pair(structures)
        record["candidate_skin"] = float(config.capacity.candidate_skin)
        record["system_indices"] = indices
        record["precision"] = "off"     # 判据的口径：模型声明的参考精度（引擎也是在装 fp16 **之前**跑这条）
        started = time.perf_counter()
        with config.scope(), fusion_scope(config.optimization_profile != "generic"):
            result = systems_self_check(adapter, pair, candidate_skin=float(config.capacity.candidate_skin),
                                        device=DEVICE)
        record["seconds"] = time.perf_counter() - started
        record["result"] = _plain(result)
        record["ok"] = True
    except BaseException as error:      # noqa: BLE001 —— 证据可缺，但绝不能让本行跑不下去
        record["error"] = f"{type(error).__name__}: {str(error)[:400]}"
    print("@@SELFCHECK@@" + json.dumps(record), flush=True)
    return 0


def _self_check_pair(structures) -> tuple[list, list[int]]:
    """自检用哪两个体系 —— 照 ``MultiSystemMolecularDynamics._self_check`` 的选法
    （``fastmd/interfaces/multi_system_md.py:618-632``）：**最小的那个**，和**最小的、晶胞与它不同的那个**
    （全都在同一个晶胞时退化成第二小的）。照抄是为了让记下的数字与引擎那条自检**同口径**。"""
    import numpy as np
    order = sorted(range(len(structures)), key=lambda index: (len(structures[index]), index))
    first = order[0]
    reference = np.asarray(structures[first].cell.array, dtype=np.float64)
    other = next((index for index in order[1:]
                  if not np.array_equal(np.asarray(structures[index].cell.array, dtype=np.float64), reference)),
                 order[1] if len(structures) > 1 else order[0])
    indices = [first, other]
    pair = [(structures[index].get_positions(), structures[index].cell.array,
             structures[index].get_atomic_numbers()) for index in indices]
    return pair, indices


def _plain(value):
    """numpy 标量/数组 → Python 数字，非有限值 → None（``systems_self_check`` 的返回值里有 ``np.float64``，
    而这份 JSON 的惯例是不带 NaN，见 ``_jnum``；这里**不四舍五入**，因为自检的量级是 1e-5）。"""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (bool, int, str)) or value is None:
        return value
    number = float(value)
    return None if number != number or number in (float("inf"), float("-inf")) else number


# ============================== 子进程：一次弛豫配置 ==============================
def worker(slots, precision: str, drain: bool, states: str, cache: str, max_steps: int,
           n_structures: int | None = None) -> int:
    """跑一遍，把结果作为一行 JSON 打到 stdout（前缀 ``@@RESULT@@``）。失败也打，由父进程决定怎么显示。"""
    import torch

    from fastmd import CapacityConfig, InferenceConfig, MultiSystemRelaxation

    record = dict(slots=slots, drain=drain, precision=precision, ok=False, stage="load",
                  construct=float("nan"), seconds=float("nan"), peak_construct=float("nan"),
                  peak=float("nan"), card=float("nan"), error=None, atoms=0,
                  installed={}, stats={}, rows=[], n_structures=0,
                  converged=None, max_steps_hit=None, failed=None, mean_steps=float("nan"),
                  capacity_warmup=CAPACITY_WARMUP)
    relax = None
    try:
        structures = _load_structures(cache, n_structures)
        record["n_structures"] = len(structures)
        record["atoms"] = len(structures[0])
        record["card"] = card_gib()
        config = InferenceConfig(
            execution=EXECUTION,
            optimization_profile=PROFILE,
            linear_precision=precision,
            capacity=CapacityConfig(warmup=CAPACITY_WARMUP),
        )
        settings = dict(model=MODEL, model_path=MODEL_PATH, structures=structures, fmax=FMAX,
                        max_steps=max_steps, cell_filter=CELL_FILTER, device=DEVICE, config=config,
                        slots=slots, union_rows=UNION_ROWS, steps_per_launch=STEPS_PER_LAUNCH,
                        drain=bool(drain), trajectory_interval=TRAJECTORY_INTERVAL,
                        self_check=bool(SELF_CHECK), measure_memory=bool(MEASURE_MEMORY),
                        validate_queued=bool(VALIDATE_QUEUED))

        print(f"  [{slots} / {precision} / drain={drain}] 构造中 ...", flush=True)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        sync()
        started = time.perf_counter()
        record["stage"] = "construct"
        relax = MultiSystemRelaxation(**settings)
        sync()
        record["construct"] = time.perf_counter() - started
        record["peak_construct"] = _peak()
        record["installed"] = _installed(relax)
        record["plan"] = _plan_of(relax)
        record["kernel"] = getattr(relax.adapter, "kernel", None)
        record["kernel_reason"] = getattr(relax.adapter, "kernel_reason", None)
        if precision in ("fp16", "bf16") and not record["installed"].get("active"):
            raise RuntimeError(
                f"显式请求 linear_precision={precision!r}，但计划没有生效："
                f"{record['installed'].get('reason')}"
            )

        record["stage"] = "run"
        started = time.perf_counter()
        results = relax.run()
        sync()
        record["seconds"] = time.perf_counter() - started
        record["stats"] = _stats(relax.stats())
        record["converged"] = record["stats"].get("converged")
        record["max_steps_hit"] = record["stats"].get("max_steps")
        record["failed"] = record["stats"].get("failed")
        record["mean_steps"] = (sum(result.steps for result in results) / len(results)) if results else float("nan")
        if states:
            _save_states(states, results)
        converged = int(record["converged"] or 0)
        max_steps_hit = int(record["max_steps_hit"] or 0)
        failed = int(record["failed"] or 0)
        finished = converged + max_steps_hit + failed
        if failed or finished != int(record["n_structures"]):
            record["error"] = (
                f"{failed}/{record['n_structures']} structures failed; "
                f"finished {finished}/{record['n_structures']}"
            )
            record["ok"] = False
        else:
            record["ok"] = True
    except BaseException as error:      # noqa: BLE001 —— 任何异常（含 CUDA 上下文损坏）都要变成一行失败记录
        record["error"] = f"{type(error).__name__}: {str(error)[:400]}"
    finally:
        record["peak"] = _peak()
        if relax is not None:
            try:
                relax.close()
            except BaseException:      # noqa: BLE001
                pass
        del relax
    print("@@RESULT@@" + json.dumps(record), flush=True)
    return 0


def _installed(relax) -> dict:
    record = relax.linear_precision_summary() or {}
    coverage = record.get("coverage") or {}
    return dict(requested=record.get("requested"), chosen=record.get("chosen"),
                installed=record.get("installed"), active=record.get("active"),
                family=record.get("family"), backend=record.get("backend"),
                protected=record.get("protected_substrings"), covered=coverage.get("protected_modules"),
                reason=record.get("reason"))


def _stats(stats: dict) -> dict:
    """只留用得上的键，且保证 JSON 可序列化（``drains`` 里有 numpy 标量）。"""
    ceilings = stats.get("slot_atoms") or []
    finished = stats.get("finished") or {}
    return dict(
        rows=[int(sum(part)) for part in ceilings],
        slots=[int(len(part)) for part in ceilings],
        capture_seconds=[float(sum(part)) for part in (stats.get("capture_seconds") or [])],
        windows=stats.get("relaxation_windows"),
        row_steps=float(stats.get("evaluated_row_steps") or 0.0),
        turnover=float(stats.get("turnover_seconds") or 0.0),
        writes=stats.get("structure_writes"),
        recaptures=stats.get("recaptures"),
        compactions=stats.get("compactions"),
        drains=len(stats.get("drains") or []),
        converged=int(finished.get("converged") or 0),
        max_steps=int(finished.get("max_steps") or 0),
        failed=int(finished.get("failed") or 0),
    )


def _plan_of(relax) -> dict:
    """构造时**定下**的 union 布局（行/union、union 个数、每 union 槽位）——和 2000 行拐点对齐只能用这个。

    ``stats()["slot_atoms"]`` 是**当下**的 union 布局：``drain`` 每排空一次就把它缩小（上一轮 32 槽位的配置
    在 ``行/union`` 一栏显示 512 行，而捕获时其实是 32 × 64 = 2048 行，刚好压在拐点上 —— 那一列把人骗了）。

    所以取 ``plan_record()`` 的 ``union_size`` 决策（``fastmd/adapters/negotiate.py:1058``）：
    ``chosen`` = 每个 union 实际捕获的行数，``evidence['requested']`` = 规划器要的行数（= 槽位 × 原子数），
    构造完成后 ``fastmd/interfaces/multi_system_md.py:425`` 会把 ``evidence['unions']`` 填成各 union 的实际行数。
    末期的 ``slot_atoms`` 作为「排空缩了多少」的证据另存。
    """
    out = dict(rows=None, requested=None, unions=None)
    try:
        decision = relax.plan_record().decision("union_size")
    except BaseException:               # noqa: BLE001 —— 记录不到就退回末期布局，不拖垮整轮
        return out
    try:
        out["rows"] = int(decision.chosen)
    except (TypeError, ValueError):
        pass
    evidence = decision.evidence or {}
    out["requested"] = evidence.get("requested")
    plan_unions = evidence.get("unions")
    out["unions"] = len(plan_unions) if plan_unions else None
    if plan_unions:
        # The engine records the actual row count of every captured union after setup.
        # This is authoritative even when an older engine revision stored the default
        # 65536-row limit in union_size.chosen for explicit slots + drain=False.
        actual = [int(rows) for rows in plan_unions]
        out["rows"] = max(actual)
        out["requested"] = sum(actual)
    out["memory_probe"] = evidence.get("memory_probe", "measured")
    return out


def _save_states(path: str, results) -> None:
    """存最终态，够父进程算能量/位置/fmax 偏差。补齐到同一原子数后存 float32。"""
    import numpy as np
    positions = [result.atoms.get_positions() for result in results]
    cells = [result.atoms.get_cell().array for result in results]
    width = max(len(part) for part in positions)
    padded = np.zeros((len(positions), width, 3), dtype=np.float32)
    counts = np.zeros(len(positions), dtype=np.int32)
    for index, part in enumerate(positions):
        padded[index, :len(part)] = part
        counts[index] = len(part)
    np.savez(path,
             positions=padded, counts=counts,
             cells=np.asarray(cells, dtype=np.float64),
             energies=np.array([result.energy for result in results], dtype=np.float64),
             fmax=np.array([result.fmax for result in results], dtype=np.float64),
             steps=np.array([result.steps for result in results], dtype=np.int64),
             converged=np.array([result.status == "converged" for result in results]))


# ============================== 父进程：打表 ==============================
def describe(record: dict) -> dict:
    """把子进程的一行记录折算成论文表格要的那几列，并把 run 拆成「主机」与「union 求值」。"""
    stats, seconds = record.get("stats") or {}, record.get("seconds", float("nan"))
    plan = record.get("plan") or {}
    late_rows, late_slots = stats.get("rows") or [], stats.get("slots") or []
    host = stats.get("turnover") or 0.0
    # 更准确的名字是“非窗口周转时间”：它包含 CUDA Graph replay、同步与窗口循环的其余主机开销，
    # 不是纯粹由 GPU event 量出的设备内核时间。保留内部字段名 gpu 以免破坏旧 JSON，但展示口径
    # 按“非周转”解释。
    gpu = (seconds - host) if seconds == seconds else float("nan")
    row_steps = stats.get("row_steps") or 0.0
    structures = record.get("n_structures") or 0
    atoms = record.get("atoms") or 0
    construct = record.get("construct", float("nan"))
    total = construct + seconds if seconds == seconds else float("nan")
    # 拐点只能按**捕获时**的行数判（``plan``）；末期 ``stats`` 布局是排空之后的，会偏小。
    planned_slots = int(round(plan["requested"] / atoms)) if plan.get("requested") and atoms else None
    if not planned_slots and sum(late_slots):
        planned_slots = sum(late_slots)
    rows_per_union = plan.get("rows")
    if rows_per_union is None and late_rows:
        rows_per_union = sum(late_rows) / len(late_rows)
    return dict(
        record=record, slots=record.get("slots"), planned_slots=planned_slots,
        precision=record["precision"], drain=record["drain"], atoms=atoms,
        construct=construct, seconds=seconds, total=total,
        construct_share=(construct / total) if total == total and total else float("nan"),
        per_structure_ms=(total / structures * 1e3) if total == total and structures else float("nan"),
        gpu=gpu, host=host, host_share=(host / seconds) if seconds else float("nan"),
        row_steps=row_steps,
        row_steps_per_s=(row_steps / seconds) if seconds else float("nan"),
        # µs / 行步：剔除窗口周转后的单位时间，仍包含图重放/同步等固定开销
        us_per_row=(gpu / row_steps * 1e6) if gpu == gpu and row_steps else float("nan"),
        unions=plan.get("unions") or len(late_rows) or None,
        memory_probe=plan.get("memory_probe"),
        rows_per_union=(float("nan") if rows_per_union is None else rows_per_union),
        late_rows=late_rows, late_slots=late_slots, late_union_rows=sum(late_rows),
        windows=stats.get("windows"),
        batches=(math.ceil(structures / planned_slots) if structures and planned_slots else None),
        capture_s=float(sum(stats.get("capture_seconds") or [])), writes=stats.get("writes"),
        recaptures=stats.get("recaptures"), compactions=stats.get("compactions"), drains=stats.get("drains"),
        peak=record.get("peak", float("nan")), peak_construct=record.get("peak_construct", float("nan")),
        card=record.get("card", float("nan")),
        converged=stats.get("converged"), max_steps_hit=stats.get("max_steps"), failed=stats.get("failed"),
        mean_steps=record.get("mean_steps", float("nan")), installed=record.get("installed") or {},
        kernel=record.get("kernel"), kernel_reason=record.get("kernel_reason"),
        error=record.get("error"), stage=record.get("stage"), ok=record.get("ok"),
        capacity_warmup=record.get("capacity_warmup", CAPACITY_WARMUP),
    )


def _header() -> None:
    print(f"  {'槽位':>5} {'规划':>5} {'精度':>5} {'排空':>4} {'构造s':>7} {'run s':>7} {'构造%':>6} {'批次':>4} "
          f"{'union':>5} {'行/union':>8} {assumed_min_rows():>6} {'窗口':>5} {'峰值GiB':>7} "
          f"{'占卡':>5} {'收敛%':>5} {'步数':>5} {'每结构ms':>8} {'vs墙钟':>7} {'vs净算力':>8}", flush=True)


def _cell(value) -> str:
    """``None`` / 未知一律打 ``-``，别让 ``nan`` 或 ``None`` 混进表格。"""
    return "-" if value is None else str(value)


def _line(metrics: dict, wall_base, unit_base) -> None:
    peak, card = metrics["peak"], metrics["card"]
    share = peak / card * 100 if card == card and card else float("nan")
    step = metrics["record"].get("n_structures") or 0
    rate = (metrics["converged"] or 0) / step * 100 if step else float("nan")
    wall = (wall_base / metrics["seconds"]) if wall_base and metrics["seconds"] else float("nan")
    unit = (unit_base / metrics["us_per_row"]) if unit_base and metrics["us_per_row"] == metrics["us_per_row"] else float("nan")
    # 拐点判定用**捕获时**的行数（取自 plan 的 union_size 决策），不是排空之后的末期布局；
    # 门槛是「假设」（可用 --min-union-rows 改），真实阈值证据看汇总里的上下界
    mark = "✓" if metrics["rows_per_union"] >= assumed_min_rows() else "·"
    print(f"  {_cell(metrics['slots']):>5} {_cell(metrics['planned_slots']):>5} {metrics['precision']:>5} "
          f"{('是' if metrics['drain'] else '否'):>4} "
          f"{metrics['construct']:>7.2f} {metrics['seconds']:>7.2f} "
          f"{metrics['construct_share'] * 100:>5.1f}% {_cell(metrics['batches']):>4} {_cell(metrics['unions']):>5} "
          f"{metrics['rows_per_union']:>8.0f} {mark:>6} {_cell(metrics['windows']):>5} "
          f"{peak:>7.2f} {share:>4.1f}% {rate:>4.0f}% {metrics['mean_steps']:>5.0f} "
          f"{metrics['per_structure_ms']:>8.2f} {wall:>6.2f}x {unit:>7.2f}x", flush=True)


def _detail(metrics: dict) -> None:
    late = ",".join(str(int(part)) for part in metrics["late_rows"]) or "-"
    print(f"         run {metrics['seconds']:.2f}s = 非周转运行 {metrics['gpu']:.2f}s + 窗口间主机 "
          f"{metrics['host']:.2f}s（主机占 {metrics['host_share'] * 100:.0f}%）| "
          f"行步 {metrics['row_steps']:,.0f} | {metrics['row_steps_per_s'] / 1e3:.1f}k 行步/秒 | "
          f"{metrics['us_per_row']:.2f} µs/行步 | 捕获 {metrics['capture_s']:.2f}s | "
          f"显存探针 {metrics.get('memory_probe')} | "
          f"recapture {metrics['recaptures']} / compact {metrics['compactions']} / 排空 {metrics['drains']} | "
          f"写回 {metrics['writes']} | 收敛 {metrics['converged']} 步数上限 {metrics['max_steps_hit']} "
          f"失败 {metrics['failed']}", flush=True)
    print(f"         捕获行数 {metrics['rows_per_union']:.0f}/union（{_cell(metrics['unions'])} 个）→ "
          f"末期 [{late}]（排空/完成后）| 构造峰值 {metrics['peak_construct']:.2f} GiB", flush=True)
    record = metrics["installed"]
    if metrics["precision"] == "auto":
        flag = ""      # auto 选 fp32 是库的预期决策（低于拐点），不是"没生效"
    elif metrics["precision"] in ("off", "fp32") or record.get("active"):
        flag = ""
    else:
        flag = f"   !! linear_precision={metrics['precision']!r} 没生效，下面这一行的耗时是 FP32 的耗时"
    print(f"         精度 requested={record.get('requested')!r} chosen={record.get('chosen')!r} "
          f"installed={record.get('installed')} active={record.get('active')} backend={record.get('backend')!r} "
          f"protected={record.get('protected')} covered={record.get('covered')}{flag}", flush=True)
    if metrics["record"].get("kernel_reason"):
        print(f"         内核 kernel={metrics['record'].get('kernel')!r} "
              f"reason={metrics['record'].get('kernel_reason')}", flush=True)


def _failure(record: dict) -> None:
    print(f"  {str(record['slots']):>5} {record['precision']:>5} "
          f"失败于 {record['stage']} 期：{record['error']}", flush=True)


def _micro_table(micro_record) -> dict:
    """打单次求值参考表，返回 ``{行数: 加速比}`` 方便后面与弛豫实测对齐。"""
    print("\n[单次求值参考] 相同初始坐标、同一已安装精度路径、含应力的一次 eager 求值：", flush=True)
    if not micro_record or not micro_record.get("ok"):
        print(f"  没跑成：{(micro_record or {}).get('error')}", flush=True)
        return {}
    print(f"  {'槽位':>5} {'行数':>7} {'fp32 ms':>9} {'fp16 ms':>9} {'加速比':>7} "
          f"{'E_bias/atom':>12} {'E_rms/atom':>11} {'F_rms':>10} {'F_max':>10} {'S_max':>10} {'闸门':>7}",
          flush=True)
    table = {}
    for row in micro_record["rows"]:
        if not row.get("ok"):
            print(f"  {row.get('slots'):>5} {_cell(row.get('rows')):>7} 失败：{row.get('error')}", flush=True)
            continue
        table[row["rows"]] = row["speedup"]
        print(f"  {row['slots']:>5} {row['rows']:>7} {row['fp32_ms']:>9.2f} {row['fp16_ms']:>9.2f} "
              f"{row['speedup']:>6.2f}x {row['bias']:>+11.3f} {row['rms']:>11.3f} "
              f"{row['force_rms_eVA']:>10.2e} {row['force_max_eVA']:>10.2e} "
              f"{row['stress_max_eV_A3']:>10.2e} "
              f"{('ieee' if row['within_ieee_gate'] else 'tf32' if row['within_tf32_gate'] else 'fail'):>7}",
              flush=True)
    if not micro_record.get("complete"):
        print("  !! 部分测点失败；已成功行仍可作参考，失败行见上。", flush=True)
    print("  读法：这是单次 eager 求值参考，不是弛豫时延的数学上界；后者走整步 CUDA Graph，"
          "二者可以同向也可能反向。数值误差才是可直接比较的固定输入指标。", flush=True)
    return table


def _report_accuracy(path_off: str, path_half: str, precision: str, slots) -> dict:
    """对比 off 与低精度的弛豫**轨迹终点**。

    即使两边步数相同，也不可能落在完全相同的构型：FP16 的每步舍入会累积并改变路径。因此这里量的
    是轨迹/终点差异（含动力学分歧），不是固定输入下的模型数值误差。固定输入误差由 ``micro`` 在
    完全相同的坐标上直接量取。
    """
    import numpy as np
    base, other = np.load(path_off), np.load(path_half)
    d_energy = (other["energies"] - base["energies"]) / np.maximum(base["counts"], 1) * 1e3
    d_pos = np.abs(other["positions"] - base["positions"]).reshape(len(d_energy), -1).max(axis=1)
    d_fmax = other["fmax"] - base["fmax"]
    same = base["steps"] == other["steps"]
    print(f"\n  精度对比 off vs {precision!r}（{slots} 槽位）：", flush=True)
    print(f"    收敛     off {int(base['converged'].sum())} / {precision} {int(other['converged'].sum())} "
          f"（共 {len(d_energy)}）| 步数相同 {int(same.sum())} 个", flush=True)
    print("    口径：以下比较的是两条弛豫轨迹的终点；即使步数相同也包含逐步舍入造成的轨迹分歧。",
          flush=True)
    result = dict(
        precision=precision,
        slots=slots,
        structures=len(d_energy),
        converged_off=int(base["converged"].sum()),
        converged_other=int(other["converged"].sum()),
        same_steps=int(same.sum()),
        groups={},
    )
    for label, key, mask in (
            ("全部结构", "all", np.ones_like(same)),
            (f"步数相同的 {int(same.sum())} 个", "same_steps", same)):
        if not mask.any():
            continue
        energy, position, fmax = d_energy[mask], d_pos[mask], np.abs(d_fmax[mask])
        row = dict(
            count=int(mask.sum()),
            energy_abs_max_mev_per_atom=float(np.abs(energy).max()),
            energy_rms_mev_per_atom=math.sqrt(float((energy ** 2).mean())),
            position_max_A=float(position.max()),
            position_rms_A=math.sqrt(float((position ** 2).mean())),
            fmax_max_eVA=float(fmax.max()),
        )
        result["groups"][key] = row
        print(f"    {label:<18} |dE| max {np.abs(energy).max():8.2f} meV/atom "
              f"RMS {math.sqrt(float((energy ** 2).mean())):6.2f} | "
              f"Δpos max {position.max():.3e} A RMS {math.sqrt(float((position ** 2).mean())):.3e} | "
              f"Δfmax max {fmax.max():.3e} eV/A", flush=True)
    result["above_thresholds"] = {}
    for cut in (10.0, 50.0):
        count = int((np.abs(d_energy) > cut).sum())
        result["above_thresholds"][f"gt_{cut:.0f}_mev_per_atom"] = count
        print(f"    |dE| > {cut:.0f} meV/atom 的结构 {count} 个"
              f"（轨迹已显著分歧，可能是另一局部极小）", flush=True)
    return result


def _run_child(slots, precision: str, drain: bool, states: str, cache: str,
               n_structures: int | None = None) -> dict:
    """起一个子进程跑一个配置，返回它的记录（失败也返回，带 ``error``）。

    整个配置（含模型/执行参数）序列化成一份 JSON 传给子进程，这样命令行里的 ``--model-path`` 等选项
    在子进程里也生效（而不是只吃模块顶部的写死默认值）。
    """
    cfg = dict(slots=slots, precision=precision, drain=bool(drain), states=states or "",
               cache=cache, n_structures=n_structures, max_steps=MAX_STEPS,
               MODEL=MODEL, MODEL_PATH=MODEL_PATH, DEVICE=DEVICE, EXECUTION=EXECUTION,
               PROFILE=PROFILE, CELL_FILTER=CELL_FILTER, FMAX=FMAX,
               STEPS_PER_LAUNCH=STEPS_PER_LAUNCH, CAPACITY_WARMUP=CAPACITY_WARMUP,
               UNION_ROWS=UNION_ROWS,
               TRAJECTORY_INTERVAL=TRAJECTORY_INTERVAL, SELF_CHECK=SELF_CHECK,
               MEASURE_MEMORY=MEASURE_MEMORY, VALIDATE_QUEUED=VALIDATE_QUEUED)
    argv = [sys.executable, "-u", os.path.abspath(__file__), "--worker", json.dumps(cfg)]
    completed = subprocess.run(argv, capture_output=True, text=True, cwd=os.getcwd())
    for line in completed.stdout.splitlines():
        if line.startswith("@@RESULT@@"):
            return json.loads(line[len("@@RESULT@@"):])
    tail = (completed.stderr or completed.stdout or "").strip().splitlines()
    return dict(slots=slots, drain=drain, precision=precision, ok=False, stage="worker",
                construct=float("nan"), seconds=float("nan"), peak=float("nan"), peak_construct=float("nan"),
                card=float("nan"), atoms=0,
                error=f"子进程没有给结果，退出码 {completed.returncode}："
                      f"{' | '.join(tail[-3:])[:400]}", installed={}, stats={}, rows=[],
                n_structures=0, mean_steps=float("nan"))


def _run_micro(cache: str, targets, n_structures: int | None = None) -> dict:
    cfg = dict(cache=cache, targets=list(targets), n_structures=n_structures,
               MODEL=MODEL, MODEL_PATH=MODEL_PATH,
               DEVICE=DEVICE, MICRO_REPEAT=MICRO_REPEAT)
    argv = [sys.executable, "-u", os.path.abspath(__file__), "--micro-json", json.dumps(cfg)]
    completed = subprocess.run(argv, capture_output=True, text=True, cwd=os.getcwd())
    for line in completed.stdout.splitlines():
        if line.startswith("@@MICRO@@"):
            return json.loads(line[len("@@MICRO@@"):])
    tail = (completed.stderr or completed.stdout or "").strip().splitlines()
    return dict(ok=False, rows=[], error=f"退出码 {completed.returncode}：{' | '.join(tail[-3:])[:400]}")


def _run_self_check(cache: str, n_structures: int | None = None) -> dict:
    """起子进程**直接调** ``systems_self_check`` 记一份批量契约证据（见 ``selfcheck``）。

    与 micro 一样是一个独立进程：显存是空的、精度是模型声明的 fp32，所以它既碰不到任何实测配置，
    也不占用它们的时间（一次构造期的自检等价物）。失败只返回带 ``error`` 的记录。
    """
    cfg = dict(cache=cache, n_structures=n_structures, MODEL=MODEL, MODEL_PATH=MODEL_PATH, DEVICE=DEVICE,
               EXECUTION=EXECUTION, PROFILE=PROFILE)
    argv = [sys.executable, "-u", os.path.abspath(__file__), "--selfcheck-json", json.dumps(cfg)]
    completed = subprocess.run(argv, capture_output=True, text=True, cwd=os.getcwd())
    for line in completed.stdout.splitlines():
        if line.startswith("@@SELFCHECK@@"):
            return json.loads(line[len("@@SELFCHECK@@"):])
    tail = (completed.stderr or completed.stdout or "").strip().splitlines()
    return dict(mode="self_check", ok=False, result=None,
                error=f"退出码 {completed.returncode}：{' | '.join(tail[-3:])[:400]}")


def _self_check_line(record: dict) -> None:
    """把一次直接调用的自检结果打成人看得懂的一段（判过没过都只报告，不影响本行任何数据）。"""
    result = record.get("result") or {}
    if not record.get("ok") or not result:
        print(f"\n[批量契约自检·直接调用] 没量到（{record.get('error') or '空结果'}）：本行照跑，"
              f"这只影响 JSON 里 ``self_check`` 有没有数字。", flush=True)
        return
    passed = bool(result.get("passed"))

    def num(key: str, spec: str) -> str:
        value = result.get(key)
        return format(value, spec) if isinstance(value, (int, float)) else "—"

    seconds = record.get("seconds")
    stamp = f"{seconds:.2f}s" if isinstance(seconds, (int, float)) else "耗时未记"
    print(f"\n[批量契约自检·直接调用] {'通过' if passed else '未通过 → 只记录，不影响本行'} | "
          f"体系 {record.get('system_indices')}（原子数 {result.get('atoms')}）| "
          f"candidate_skin={record.get('candidate_skin')} Å | 参考精度 {record.get('precision')} | {stamp}",
          flush=True)
    print(f"    力  max |Δ| {num('max_force_difference', '.5f')} eV/Å  容差 {num('tolerance', '.5f')}"
          f"（噪声地板 单算 {num('single_floor', '.5f')} / union {num('union_floor', '.5f')}）", flush=True)
    print(f"    能/原子 max |Δ| {num('max_energy_difference_per_atom', '.3e')} eV  "
          f"容差 {num('energy_tolerance_per_atom', '.3e')}"
          f"（地板 单算 {num('energy_single_floor', '.3e')} / union {num('energy_union_floor', '.3e')}）",
          flush=True)
    if result.get("failed"):
        print(f"    未过项：{result.get('failed')}。判据压在临界线上（地板是「同形状 3 次重复求值的最大差」），"
              f"重跑一次数字就变 —— 这也是引擎里那条自检被关掉（SELF_CHECK=False）的原因。", flush=True)


def _upper(upper: dict, rows: float) -> float:
    """在单次求值参考表里找与 ``rows`` 最接近的一档（这里只是兜住取整差）。"""
    if not upper or rows != rows:
        return float("nan")
    return upper[min(upper, key=lambda key: abs(key - rows))]


def _is_valid_measurement(row: dict) -> bool:
    """Only configurations where every structure finished without failure may be ranked."""
    if not row.get("ok", False) or row.get("error"):
        return False
    if int(row.get("failed") or 0) > 0:
        return False
    if row.get("converged") is not None and row.get("max_steps_hit") is not None:
        if int(row.get("converged") or 0) + int(row.get("max_steps_hit") or 0) <= 0:
            return False
    return row.get("seconds") == row.get("seconds") and row.get("per_structure_ms") == row.get("per_structure_ms")


def _summary(measured: list, micro: dict) -> None:
    """排序 + 机械化结论，不再靠人读表。"""
    if not measured:
        print("\n没有一次运行完成，看上面的报错。", flush=True)
        return
    print("\n[汇总] 按每结构总成本 (构造+run)/N 升序：", flush=True)
    print(f"  {'槽位':>5} {'排空':>4} {'精度':>5} {'构造s':>7} {'run s':>7} {'总计s':>7} {'每结构ms':>8} "
          f"{'行/union':>8} {'µs/行步':>8} {'峰值GiB':>7}", flush=True)
    for item in sorted(measured, key=lambda row: (row["per_structure_ms"] != row["per_structure_ms"],
                                                  row["per_structure_ms"])):
        print(f"  {_cell(item['slots']):>5} {('是' if item['drain'] else '否'):>4} {item['precision']:>5} "
              f"{item['construct']:>7.2f} {item['seconds']:>7.2f} "
              f"{item['total']:>7.2f} {item['per_structure_ms']:>8.2f} {item['rows_per_union']:>8.0f} "
              f"{item['us_per_row']:>8.2f} {item['peak']:>7.2f}", flush=True)

    print("\n[结论]", flush=True)
    valid = [row for row in measured if _is_valid_measurement(row)]
    if not valid:
        print("  * 没有全部结构正常完成的配置；不作为最优配置，先看上面的失败原因。", flush=True)
        return
    cheapest = min(valid, key=lambda row: row["per_structure_ms"])
    fastest = min(valid, key=lambda row: row["seconds"])
    print(f"  * 端到端最省（含构造）：{_cell(cheapest['slots'])} 槽位 / {cheapest['precision']} / "
          f"排空{'开' if cheapest['drain'] else '关'} → 每结构 "
          f"{cheapest['per_structure_ms']:.2f} ms（构造 {cheapest['construct']:.2f}s + run "
          f"{cheapest['seconds']:.2f}s，构造占 {cheapest['construct_share'] * 100:.0f}%）", flush=True)
    print(f"  * run 最快：{_cell(fastest['slots'])} 槽位 / {fastest['precision']} / "
          f"排空{'开' if fastest['drain'] else '关'} → {fastest['seconds']:.2f}s", flush=True)

    # 排空开关的代价：同一 (槽位, 精度) 下 drain=False 相对 drain=True 的 run 时间差
    if len(DRAINS) > 1:
        drains_on = {}
        for item in measured:
            drains_on[(item["slots"], item["precision"], item["drain"])] = item
        print("\n  排空（drain）的代价：同一槽位/精度下 关 vs 开 的 run 时间：", flush=True)
        print(f"    {'槽位':>5} {'精度':>5} {'开 run s':>9} {'关 run s':>9} {'关/开':>7} "
              f"{'开 行/union':>11} {'关 行/union':>11}", flush=True)
        for slots in sorted({item["slots"] for item in measured}, key=lambda value: (value is None, value)):
            for precision in PRECISIONS:
                on = drains_on.get((slots, precision, True))
                off = drains_on.get((slots, precision, False))
                if not (on and off):
                    continue
                ratio = on["seconds"] / off["seconds"] if off["seconds"] else float("nan")
                print(f"    {_cell(slots):>5} {precision:>5} {on['seconds']:>9.2f} {off['seconds']:>9.2f} "
                      f"{ratio:>6.2f}x {on['rows_per_union']:>11.0f} {off['rows_per_union']:>11.0f}", flush=True)

    # fp16：单次 eager 参考 vs 弛豫非周转单位成本 vs 墙钟
    print("\n  fp16：单次 eager 参考 / 弛豫非周转单位成本 / 墙钟（同一槽位与排空，off 对 fp16）：", flush=True)
    print(f"    {'槽位':>5} {'排空':>4} {'行/union':>8} {'单次参考':>9} {'净算力比':>8} {'墙钟比':>7} "
          f"{'弛豫/参考':>9}", flush=True)
    gains = []
    for slots, rows, unit, wall, drain in _speedup_pairs(measured):
        reference = _upper(micro, rows)
        ratio = (unit / reference) if reference == reference and reference else float("nan")
        gains.append((unit, wall, reference, ratio, rows))
        print(f"    {_cell(slots):>5} {('是' if drain else '否'):>4} {rows:>8.0f} "
              f"{reference:>8.2f}x {unit:>7.2f}x {wall:>6.2f}x {ratio:>8.2f}x", flush=True)

    print("", flush=True)
    if gains:
        best_unit = max(gain[0] for gain in gains)
        if best_unit < 1.15:
            print("  !! 净算力比最高的配置也只有 %.2f×：这批结构上混合精度吃不到红利，"
                  "论文里就该如实这么写（把单次参考一栏一起贴出来）。" % best_unit, flush=True)
        else:
            print(f"  * 弛豫净算力比最高 {best_unit:.2f}×（按 (run-窗口周转)/行步 计）。", flush=True)
            over = [gain for gain in gains if gain[3] == gain[3] and gain[3] > 1.0]
            if over:
                print("  * 弛豫净算力比高于单次 eager 参考：两者执行路径不同（整步 CUDA Graph、"
                      "保护层与计时边界不同），因此单次参考不能被当作弛豫时延上界。", flush=True)
    print("\n  读表提醒：", flush=True)
    print("  * 构造随 union 个数涨（每 union 一次整步图捕获），run 随窗口数涨（每窗口一次主机周转）。"
          "两者方向相反，最优点在交叉处。", flush=True)
    print("  * 行步数计的是 union **满载**行数 × 步数，含已收敛结构占着的死行；"
          "「槽位越大越慢」多半是死行浪费，不是大 union 单位算力差 —— 看 µs/行步 那一列。", flush=True)
    print(f"  * 这批弛豫上限 {MAX_STEPS} 步，构造占比仍高；步数再长构造被摊薄，选型会偏向 run 快的那一列。",
          flush=True)


# ============================== 自适应：候选槽位 + 显存剪枝 + 结论 ==============================
def _speedup_pairs(measured: list, drain=None) -> list[tuple]:
    """同一 ``(槽位, 排空)`` 组里的 off↔fp16 配对 → ``[(槽位, 行/union, 净算力比, 墙钟比, 排空)]``。

    ``drain`` 非 None 时只看那一组排空设置：把「排空开/关」的差别混进来会把拐点带偏。
    """
    groups = {}
    for row in measured:
        if not _is_valid_measurement(row):
            continue
        groups.setdefault((row["slots"], row["drain"]), {})[row["precision"]] = row
    gains = []
    for (slots, drained), both in groups.items():
        if drain is not None and drained != drain:
            continue
        if "off" not in both or "fp16" not in both:
            continue
        base, half = both["off"], both["fp16"]
        installed = half.get("installed") or {}
        if not installed.get("active") or installed.get("chosen") in (None, "off", "fp32"):
            continue
        if not (base["rows_per_union"] == half["rows_per_union"]):
            continue
        if not (base["us_per_row"] == base["us_per_row"] and half["us_per_row"] == half["us_per_row"]
                and base["us_per_row"] and half["us_per_row"] and base["seconds"] and half["seconds"]):
            continue
        gains.append((slots, base["rows_per_union"], base["us_per_row"] / half["us_per_row"],
                      base["seconds"] / half["seconds"], drained))
    return gains


def _inflection(measured: list) -> dict:
    """从已测配对点报告 FP16 启用阈值的**观测上下界**，不把最小获胜点冒充精确阈值。

    若扫描中同时有失败点和获胜点且所有失败点都在获胜点之下，阈值的离散观测区间为
    ``(loses_max_rows, wins_min_rows]``；若全是获胜点，只知道阈值不超过 ``wins_min_rows``；
    若全是失败点，只知道阈值高于 ``loses_max_rows``。非单调数据显式标为 ``non_monotonic``。
    """
    # 优先只看生产口径的排空设置（DRAINS[0]）；那一组没配对才退回全部
    gains = _speedup_pairs(measured, drain=DRAINS[0]) or _speedup_pairs(measured)
    info = dict(gains=gains, wins_min_rows=None, loses_max_rows=None, threshold_status="no_pairs",
                best_net=None, best_wall=None, best_slots=None, best_rows=None)
    if not gains:
        return info
    winning = [gain for gain in gains if gain[2] > 1.0]
    losing = [gain for gain in gains if gain[2] <= 1.0]
    if winning:
        info["wins_min_rows"] = min(gain[1] for gain in winning)
    if losing:
        info["loses_max_rows"] = max(gain[1] for gain in losing)
    if winning and losing:
        info["threshold_status"] = (
            "bracketed" if info["loses_max_rows"] < info["wins_min_rows"] else "non_monotonic"
        )
    elif winning:
        info["threshold_status"] = "upper_bound_only"
    elif losing:
        info["threshold_status"] = "lower_bound_only"
    best = max(gains, key=lambda gain: gain[2])
    info.update(best_net=best[2], best_wall=best[3], best_slots=best[0], best_rows=best[1])
    return info


def auto_slot_candidates(n_structures: int, atoms: int) -> list[int]:
    """自适应候选槽位：以「达到混合精度拐点**假设**（``assumed_min_rows()`` 行/union）的最少槽位」为中心，
    按几何倍数展开，覆盖拐点以下（fp16 必输）、拐点附近、拐点以上（fp16 可能赢），再补一个「每个结构一槽位」
    的全量上限。返回升序列表；显存是否放得下由扫描循环里的 OOM 兜底 + 峰值外推剪枝决定。

    假设只是**铺网格的锚点**（几何展开覆盖锚点的 1/4–4 倍，够宽），拐点本身由实测给出。
    """
    cross = max(1, math.ceil(assumed_min_rows() / atoms))
    # 0.125 倍因子负责给“阈值在假设下方”留出一个失败侧测点；否则常见的全胜扫描只能得到
    # “真实阈值 ≤ 最小获胜行”，无法构成上下界括号。
    cand = sorted({max(1, round(cross * factor)) for factor in (0.125, 0.25, 0.5, 1.0, 2.0, 4.0)})
    cand = [slot for slot in cand if slot <= n_structures]
    if cand and cand[-1] < n_structures:
        cand.append(n_structures)   # 全量：每个结构一槽位（也常是显存/槽位上限）
    return cand


def _predict_peak(points: list[tuple[float, float]], rows: float) -> float | None:
    """用已测的 ``(总行数, 峰值 GiB)`` 点做线性外推，估计 ``rows`` 行时的峰值；不足两点返回 None。"""
    import numpy as np
    if len({float(point[0]) for point in points}) < 2:
        return None
    xs = np.asarray([p[0] for p in points], dtype=float)
    ys = np.asarray([p[1] for p in points], dtype=float)
    slope, intercept = np.polyfit(xs, ys, 1)
    return float(intercept + slope * rows)


def _is_oom(record: dict) -> bool:
    """子进程记录里的失败是不是显存不足（据此把更大的槽位一并跳过）。"""
    error = (record.get("error") or "").lower()
    return any(token in error for token in ("out of memory", "memory allocation", "ran out of", "cudaerror"))


def _is_self_check(record: dict) -> bool:
    """失败是不是「批量契约自检」未过（union 求值 vs 各自单独求值 超容差）。

    这条错**与 ``slots`` / ``precision`` / ``drain`` 都无关**：自检跑在 ``install_for_entry``（装精度）
    之前（用模型声明的参考精度）、``_start_union``（占显存）之前，一次弛豫步都没走，且永远只用同一对
    结构（索引 0 和 1）。所以：

      * 它是**掷硬币**的（判据压临界线：能量地板是「同形状 3 次重复求值的最大差」，样本量只有 3），
        同一组参数重跑一次，报出的数就会变 —— 本轮 9 个数据格里 4 格中招，其中 3 个 128 原子格连 fp16
        一次都没测到。所以扫描默认把自检关掉（见文件顶部的 ``SELF_CHECK``）。
      * 真撞上了也**只丢出事的那一格**，不短路整行（以前整行短路 + 把其余槽位伪造成「因显存跳过」，
        一行数据全没）。识别它的用处就是：把这条失败归到「契约自检」而不是「显存不够」。
    """
    if record.get("stage") != "construct":
        return False
    error = record.get("error") or ""
    return "declares 'union'" in error and "differ from the same systems alone" in error


def _adaptive_summary(measured: list, atoms: int, card: float, skipped: list) -> None:
    """自适应结论：最佳槽位/范围、最佳加速比、混合精度启动条件（并按 GPU 显存参数化）。

    「拐点」一律以**实测**为准（``_inflection``）；``assumed_min_rows()`` 只是铺网格的假设，
    打印时明确标出「假设」二字，别让它冒充结论。
    """
    ok = [r for r in measured if _is_valid_measurement(r)]
    if not ok:
        return

    print("\n" + "=" * 78, flush=True)
    print("[自适应结论]", flush=True)

    # 1) 最佳槽位 + 范围（分别按 run 和 端到端总时延）
    def best_by(key: str):
        best = min(ok, key=lambda r: r[key])
        thr = best[key] * (1 + PLATEAU_TOLERANCE)
        # 槽位里可能有 None（引擎自规划）：排序时把 None 放到最后，别让 None 和 int 直接比大小
        plateau = sorted({r["slots"] for r in ok
                          if r["precision"] == best["precision"] and r["drain"] == best["drain"]
                          and r[key] <= thr},
                         key=lambda s: (s is None, s if s is not None else -1))
        return best, plateau
    best_run, run_range = best_by("seconds")
    best_total, total_range = best_by("per_structure_ms")
    print(f"  * 最佳槽位（端到端最省，含构造）：{_cell(best_total['slots'])} 槽位 / {best_total['precision']} → "
          f"每结构 {best_total['per_structure_ms']:.2f} ms；范围 = {[None if s is None else s for s in total_range]}",
          flush=True)
    print(f"  * 最佳槽位（稳态 run 最快）：{_cell(best_run['slots'])} 槽位 / {best_run['precision']} → "
          f"{best_run['seconds']:.2f}s；±{PLATEAU_TOLERANCE * 100:.0f}% 内同样好的槽位范围 = "
          f"{[None if s is None else s for s in run_range]}", flush=True)

    # 2) fp16 加速比（off↔fp16 配对）与已测阈值上下界（不看库里的 2000 假设）
    info = _inflection(measured)
    if info["best_net"] is not None:
        print(f"  * fp16 最佳净算力加速比 {info['best_net']:.2f}×（墙钟 {info['best_wall']:.2f}×）"
              f"，出现在 {_cell(info['best_slots'])} 槽位（{info['best_rows']:.0f} 行/union）", flush=True)
        # 库的 auto 决策（若 PRECISIONS 里有 "auto"）与数据驱动的对照
        autos = [r for r in measured if r["precision"] == "auto" and r.get("installed")]
        if autos:
            a = autos[-1]
            inst = a["installed"]
            print(f"  * 库的 linear_precision='auto' 实测：chosen={inst.get('chosen')!r} "
                  f"（{inst.get('reason', '')[:60]}）；与数据驱动结论"
                  f"{'一致' if (inst.get('chosen') == 'fp16') == (info['best_net'] > 1.0) else '不一致，见下'}",
                  flush=True)
            print("      - auto 使用入口传入的真实 union 行数；本脚本里它来自 plan 的实际捕获行数。",
                  flush=True)

    # 3) 混合精度启动条件：把『假设』和『实测』分开写，结论只认实测
    threshold = assumed_min_rows()
    print("  * 混合精度启动条件：", flush=True)
    print(f"      - 假设（**只用来铺候选槽位**，来源 {assumed_source()}，可用 --min-union-rows 改）："
          f"{threshold} 行/union；本数据每结构 {atoms} 原子，该假设对应 ≥ {math.ceil(threshold / atoms)} 槽位"
          f"（{math.ceil(threshold / atoms) * atoms} 行）", flush=True)
    if info["threshold_status"] == "bracketed":
        print(f"      - 实测区间：{info['loses_max_rows']:.0f} 行仍输，"
              f"{info['wins_min_rows']:.0f} 行已赢"
              f"（{math.ceil(info['wins_min_rows'] / atoms)} 槽位）"
              f" → 真实阈值位于 ({info['loses_max_rows']:.0f}, {info['wins_min_rows']:.0f}] 内", flush=True)
    elif info["threshold_status"] == "upper_bound_only":
        print(f"      - 实测上界：FP16 在 {info['wins_min_rows']:.0f} 行"
              f"（{math.ceil(info['wins_min_rows'] / atoms)} 槽位）已经获胜，但更小测点均未覆盖；"
              f"只能判定真实阈值 ≤ {info['wins_min_rows']:.0f} 行。", flush=True)
    elif info["threshold_status"] == "lower_bound_only":
        print(f"      - 实测下界：截至 {info['loses_max_rows']:.0f} 行 FP16 都未获胜；"
              f"只能判定真实阈值 > {info['loses_max_rows']:.0f} 行。", flush=True)
    elif info["threshold_status"] == "non_monotonic":
        print(f"      - !! 非单调：已观测到输点最高到 {info['loses_max_rows']:.0f} 行，"
              f"但最小赢点只有 {info['wins_min_rows']:.0f} 行；不能用单一拐点概括。", flush=True)
    elif not info["gains"]:
        print("      - 实测：没有 off↔fp16 配对，读不出拐点（--precision 里要同时有 off 和 fp16）", flush=True)

    # 4) 显存参数化：每行成本、能放下的最大行数/槽位、fp16 是否"够得着"
    #    「够不够得着」优先用**已测最小获胜行**当目标行数，没有实测才退回假设（并把用的是哪个写清楚）
    mem_off = [(r["rows_per_union"] * (r["unions"] or 1), r["peak"])
               for r in ok if r["precision"] == "off" and r["rows_per_union"] == r["rows_per_union"]
               and r["peak"] == r["peak"] and (r["unions"] or 1) > 0]
    if card == card and card and mem_off:
        # 用「总行数最大」的那个 off 配置估算每行显存成本（峰值随行数近似单调，取同一配置的行/峰值配对才不自洽）
        max_rows, max_peak = max(mem_off, key=lambda rp: rp[0])
        per_row = max_peak / max_rows if max_rows else 0.0
        budget_rows = int(MEMORY_BUDGET * card / per_row) if per_row else 0
        target = info["wins_min_rows"] or float(assumed_min_rows())
        label = "最小获胜行（实测上界）" if info["wins_min_rows"] else "拐点假设"
        reach = budget_rows >= target
        print(f"  * 显存参数化（本卡 {card:.2f} GiB）：实测每行 ≈ {per_row * 1e3:.2f} MiB，"
              f"预算 {MEMORY_BUDGET * 100:.0f}% 能放 ≈ {budget_rows} 行 → 最多 ≈ {budget_rows // atoms} 槽位；"
              f"{label}（{target:.0f} 行）{'够得着' if reach else '够不着，需要更大的显存或更少的结构'}", flush=True)
        # 反推：要到目标行数需要多大显存 / 多大结构
        if not reach and per_row:
            need_gib = target * per_row / MEMORY_BUDGET
            cap_slots = budget_rows // atoms
            print(f"      - 反推：要到 {target:.0f} 行，需要显存 ≥ {need_gib:.2f} GiB（或每结构 ≥ "
                  f"{math.ceil(target / cap_slots) if cap_slots else target:.0f} 原子）", flush=True)
        elif reach:
            min_slots = math.ceil(target / atoms)
            print(f"      - 本数据要到 {target:.0f} 行只需 {min_slots} 槽位，远低于显存上限 {budget_rows // atoms} 槽位"
                  f"→ fp16 是否启用完全取决于实测加速比（见第 3 条）", flush=True)

    # 5) 被跳过的槽位（显存不足），让用户知道"为什么没测那个更大的值"
    if skipped:
        print(f"  * 因显存跳过的槽位：", flush=True)
        for slot, reason in skipped:
            print(f"      - {_cell(slot)}：{reason}", flush=True)
    print("=" * 78, flush=True)


def _resolve_slots(value):
    """把 ``--slots`` 的字符串解析成 ``"auto"`` / ``None`` / ``int`` / ``tuple[int, ...]``。"""
    if value is None:
        return "auto"
    text = str(value).strip()
    if text == "" or text.lower() == "auto":
        return "auto"
    if text.lower() in ("none", "null"):
        return None
    parts = [part.strip() for part in text.split(",") if part.strip()]
    if len(parts) == 1:
        return int(parts[0])
    return tuple(int(part) for part in parts)


def _resolve_atoms(value):
    """``--atoms-per-struct``：正整数或 ``auto``（→ None，自动选最常见尺寸）。"""
    text = str(value).strip().lower()
    if text in ("", "none", "null", "auto"):
        return None
    return int(text)


def _resolve_drains(value):
    """``--drain`` 的 on/off/both → ``(True,)`` / ``(False,)`` / ``(True, False)``。"""
    text = str(value).strip().lower()
    if text in ("on", "true", "1"):
        return (True,)
    if text in ("off", "false", "0"):
        return (False,)
    if text in ("both", "on,off", "true,false"):
        return (True, False)
    raise SystemExit(f"无法解析 --drain={value!r}：应为 on / off / both")


def _resolve_accuracy_slots(value, explicit, atoms: int, threshold: int):
    """``--accuracy-slots`` 的 整数 / None / ``auto`` → 实际做逐结构精度对比的槽位（或 None）。

    ``auto`` 取「槽位 × 原子数」最接近拐点**假设**（``assumed_min_rows()``）的那个**已测候选槽位**。
    写死一个数（例如 64）在自适应网格里不一定存在：候选是按 ``ceil(拐点/原子数)`` 几何展开的，``atoms=7``
    时候选是 ``72/143/286/572/1024``，不含 64 → ``want_states`` 的精确相等判断永远为假，那一行会**静默**
    丢掉整节逐结构精度对比（只有性能、没有精度证据）。候选为空（不做自适应扫描）时退回 None。
    """
    text = str(value).strip().lower()
    if text in ("", "none", "null"):
        return None
    if text != "auto":
        try:
            return int(text)
        except ValueError:
            raise SystemExit(f"无法解析 --accuracy-slots={value!r}：应为 整数 / none / auto")
    if not explicit:
        return None
    return min(explicit, key=lambda slot: (abs(slot * atoms - threshold), slot))


def _apply_args(args) -> None:
    """把命令行参数写回模块全局（所有 helper 仍按旧的模块常量取名读，改动最小）。"""
    globals()["DATASET"] = tuple(args.dataset)
    globals()["ATOMS_PER_STRUCT"] = _resolve_atoms(args.atoms_per_struct)
    globals()["MIN_ATOMS"] = args.min_atoms
    globals()["STRUCTURES"] = args.structures
    globals()["PERTURB"] = args.perturb
    globals()["SEED"] = args.seed
    globals()["SCAN_ROWS"] = args.scan_rows
    globals()["MAX_STEPS"] = args.max_steps
    globals()["FMAX"] = args.fmax
    globals()["MODEL"] = args.model
    globals()["MODEL_PATH"] = args.model_path
    globals()["DEVICE"] = args.device
    globals()["EXECUTION"] = args.execution
    globals()["PROFILE"] = args.profile
    globals()["CELL_FILTER"] = args.cell_filter
    globals()["STEPS_PER_LAUNCH"] = args.steps_per_launch
    globals()["CAPACITY_WARMUP"] = args.warmup
    globals()["UNION_ROWS"] = args.union_rows
    globals()["SLOTS"] = _resolve_slots(args.slots)
    globals()["MIN_UNION_ROWS"] = args.min_union_rows
    globals()["PRECISIONS"] = tuple(part.strip() for part in args.precision.split(",") if part.strip())
    globals()["DRAINS"] = _resolve_drains(args.drain)
    globals()["ACCURACY_SLOTS"] = args.accuracy_slots
    globals()["MICRO"] = not args.no_micro
    globals()["MICRO_REPEAT"] = args.micro_repeat
    globals()["MEMORY_BUDGET"] = args.memory_budget
    globals()["PLATEAU_TOLERANCE"] = args.plateau_tolerance
    globals()["MEASURE_MEMORY"] = not args.no_memory_probe
    globals()["SELF_CHECK_EVIDENCE"] = not args.no_selfcheck
    globals()["VALIDATE_QUEUED"] = not args.no_queued_validation


# 子进程从 JSON 里恢复的全局键（worker/micro 各自只用自己需要的那几个）
_CHILD_KEYS = ("MODEL", "MODEL_PATH", "DEVICE", "EXECUTION", "PROFILE", "CELL_FILTER",
               "FMAX", "STEPS_PER_LAUNCH", "CAPACITY_WARMUP", "UNION_ROWS",
               "TRAJECTORY_INTERVAL", "MICRO_REPEAT",
               "SELF_CHECK", "MEASURE_MEMORY", "VALIDATE_QUEUED")


def _child_globals(cfg: dict) -> None:
    for key in _CHILD_KEYS:
        if key in cfg:
            globals()[key] = cfg[key]


def parse_args(argv):
    p = argparse.ArgumentParser(
        prog=os.path.basename(__file__),
        description="自适应搜索混合精度弛豫的最优配置（槽位 × 精度 × 排空），并把最优参数写入 JSON。"
                    "同一份代码可在不同 GPU / 不同模型检查点上分别运行，各自产出一份 JSON，再合并成查找表。")
    g = p.add_argument_group("数据")
    g.add_argument("--dataset", nargs="*", default=list(DATASET), metavar="PARQUET",
                   help="MPtrj parquet 路径（可多个）。默认 test + train-00004 + train-00005。")
    g.add_argument("--atoms-per-struct", default=str(ATOMS_PER_STRUCT),
                   help="每结构原子数（正整数，或 'auto' 自动选最常见尺寸）。默认 %(default)s")
    g.add_argument("--min-atoms", type=int, default=MIN_ATOMS)
    g.add_argument("--structures", type=int, default=STRUCTURES,
                   help="用多少个结构（≥ 最大槽位）。默认 %(default)s")
    g.add_argument("--perturb", type=float, default=PERTURB)
    g.add_argument("--seed", type=int, default=SEED)
    g.add_argument("--scan-rows", type=int, default=SCAN_ROWS)
    g.add_argument("--max-steps", type=int, default=MAX_STEPS,
                   help="弛豫步数上限。默认 %(default)s")
    g.add_argument("--fmax", type=float, default=FMAX,
                   help="收敛判据 eV/Å。默认 %(default)s")

    m = p.add_argument_group("模型 / 执行")
    m.add_argument("--model", default=MODEL, help="模型家族（mace/chgnet/...）。默认 %(default)s")
    m.add_argument("--model-path", default=MODEL_PATH, help="模型检查点路径。默认 %(default)s")
    m.add_argument("--device", default=DEVICE)
    m.add_argument("--execution", default=EXECUTION)
    m.add_argument("--profile", default=PROFILE)
    m.add_argument("--cell-filter", default=CELL_FILTER)
    m.add_argument("--steps-per-launch", type=int, default=STEPS_PER_LAUNCH)
    m.add_argument("--warmup", type=int, default=CAPACITY_WARMUP,
                   help="首次图捕获前的侧流 warmup 窗口数；默认 %(default)s，可试 1 减少捕获时间")
    m.add_argument("--union-rows", type=int, default=UNION_ROWS,
                   help="一个 union 最多行数（None=引擎自定）。默认 %(default)s")

    s = p.add_argument_group("扫描 / 自适应")
    s.add_argument("--slots", default="auto",
                   help="auto | none | 整数 | 逗号分隔整数（如 8,16,32,64,128）。默认 %(default)s")
    s.add_argument("--min-union-rows", type=int, default=MIN_UNION_ROWS,
                   help="铺候选槽位用的阈值**假设**（行/union）；默认用库里的 RECOMMENDED_MIN_UNION_ROWS。"
                        "实测结果写成 wins_from / loses_up_to 观测上下界，"
                        "改这个只是把候选网格整体上下移动（如 512 → 更小的槽位）。")
    s.add_argument("--precision", default=",".join(PRECISIONS),
                   help="逗号分隔：off,fp16[,auto]。默认 %(default)s")
    s.add_argument("--drain", default="on", choices=("on", "off", "both"),
                   help="排空：on / off / both（both = 关、开各测一遍）。默认 %(default)s")
    s.add_argument("--accuracy-slots", default=str(ACCURACY_SLOTS),
                   help="逐结构精度对比用哪个槽位：整数 | none | auto（行数最接近拐点假设的已测候选）。"
                        "默认 %(default)s")
    s.add_argument("--no-micro", action="store_true", help="跳过单次参考与固定输入数值误差测量")
    s.add_argument("--no-memory-probe", action="store_true",
                   help="跳过构造期显存拟合探针；由最终捕获 OOM 回退确定可行 union 行数（搜索用）")
    s.add_argument("--no-selfcheck", action="store_true",
                   help="跳过独立的批量契约自检进程（搜索阶段用；最终候选应补测）")
    s.add_argument("--no-queued-validation", action="store_true",
                   help="跳过排队结构的元素/邻居检查（搜索阶段用；最终候选应恢复）")
    s.add_argument("--micro-repeat", type=int, default=MICRO_REPEAT)
    s.add_argument("--memory-budget", type=float, default=MEMORY_BUDGET)
    s.add_argument("--plateau-tolerance", type=float, default=PLATEAU_TOLERANCE)
    s.add_argument("--quick", action="store_true", help="只跑最小两个槽位（快速看趋势）")

    o = p.add_argument_group("输出")
    o.add_argument("--out", "--json", dest="out",
                   default=os.path.join(SEARCH_ROOT, "results", "t_mp_result.json"),
                   help="结果 JSON 路径（含最优配置）。默认 %(default)s")

    # 子进程隐藏入口：整份配置以 JSON 形式塞进来，别在 --help 里露出
    p.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    p.add_argument("--micro-json", dest="micro_json", default=None, help=argparse.SUPPRESS)
    p.add_argument("--selfcheck-json", dest="selfcheck_json", default=None, help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    if args.warmup < 1:
        p.error("--warmup 必须为正整数")
    return args


def _gpu_name() -> str:
    import torch
    try:
        if torch.cuda.is_available():
            return torch.cuda.get_device_name(torch.cuda.current_device())
    except Exception:               # noqa: BLE001
        pass
    return "unknown"


def _jnum(value, nd: int = 3):
    """float → 四舍五入后的有限数；nan/inf/None → None（保证 JSON 可序列化、不带 NaN）。"""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if value != value or value in (float("inf"), float("-inf")):
        return None
    return round(value, nd)


def _compact_run(row: dict) -> dict:
    """一个测点压成一行 JSON。**够离线换口径重排**：run 拆成 host/union、行步、窗口、union 数、收敛……"""
    installed = row.get("installed") or {}
    return dict(
        slots=row["slots"], planned_slots=row["planned_slots"],
        precision=row["precision"], drain=row["drain"],
        precision_active=installed.get("active"),
        precision_chosen=installed.get("chosen"),
        kernel=row.get("kernel"), kernel_reason=row.get("kernel_reason"),
        memory_probe=row.get("memory_probe"),
        construct_s=_jnum(row["construct"]), run_s=_jnum(row["seconds"]),
        host_s=_jnum(row.get("host")), total_s=_jnum(row["total"]),
        per_structure_ms=_jnum(row["per_structure_ms"]),
        rows_per_union=_jnum(row["rows_per_union"], 1), us_per_row=_jnum(row["us_per_row"]),
        peak_gib=_jnum(row["peak"]), peak_construct_gib=_jnum(row.get("peak_construct")),
        row_steps=_jnum(row["row_steps"], 0), windows=row.get("windows"), unions=row.get("unions"),
        batches=row.get("batches"), capture_s=_jnum(row.get("capture_s")),
        recaptures=row.get("recaptures"), compactions=row.get("compactions"), drains=row.get("drains"),
        converged=row.get("converged"), max_steps_hit=row.get("max_steps_hit"), failed=row.get("failed"),
        mean_steps=_jnum(row.get("mean_steps"), 2),
        capacity_warmup=row.get("capacity_warmup", CAPACITY_WARMUP),
        ok=row.get("ok"), error=row.get("error"),
    )


def _micro_rows(micro) -> list:
    """单次求值参考表 → JSON 可序列化的 list（nan 一律 None，别让 NaN 混进 JSON）。"""
    rows = []
    for row in (micro or {}).get("rows") or []:
        rows.append(dict(
            slots=row.get("slots"), rows=row.get("rows"), atoms=row.get("atoms"),
            ok=row.get("ok"), error=row.get("error"),
            fp32_ms=_jnum(row.get("fp32_ms")), fp16_ms=_jnum(row.get("fp16_ms")),
            speedup=_jnum(row.get("speedup")),
            bias_mev_per_atom=_jnum(row.get("bias")), rms_mev_per_atom=_jnum(row.get("rms")),
            energy_abs_max_mev_per_atom=_jnum(row.get("energy_abs_max_mev_per_atom")),
            energy_max_eV=_jnum(row.get("energy_max_eV"), 6),
            force_rms_eVA=_jnum(row.get("force_rms_eVA"), 6),
            force_max_eVA=_jnum(row.get("force_max_eVA"), 6),
            stress_max_eV_A3=_jnum(row.get("stress_max_eV_A3"), 6),
            within_ieee_gate=row.get("within_ieee_gate"),
            within_tf32_gate=row.get("within_tf32_gate"),
        ))
    return rows


def _self_check_payload(record) -> dict:
    """直接调 ``systems_self_check`` 的那条记录 → JSON 里的一小块（没量到也照样能写、能读）。"""
    record = record or {}
    return dict(
        measured=bool(record.get("ok")),
        system_indices=record.get("system_indices"),
        candidate_skin=_jnum(record.get("candidate_skin")),
        precision=record.get("precision"), seconds=_jnum(record.get("seconds"), 2),
        # 完整数字：passed / failed / max_force_difference / tolerance / 两个噪声地板 / 能量那几个量
        result=record.get("result"),
        error=record.get("error"),
        note="**直接调用** systems_self_check 记下的批量契约证据（引擎构造期那条由 SELF_CHECK 关掉，"
             "否则未过就抛 NegotiationError、丢整格数据）。判据压在临界线上（地板 = 同形状 3 次重复求值的"
             "最大差），所以 passed=False 也只记录、不抛错、不影响 runs[] 里的任何一行。",
    )


def _write_result_json(measured: list, atoms: int, structures: int, card: float,
                       skipped: list, out: str, micro=None, row_error=None,
                       self_check_rejected=None, self_check=None, accuracy=None) -> None:
    """把「端到端最优配置 + 全部测点 + 阈值观测上下界 + 精度证据」写成一份 JSON。

    这份 JSON 就是要在多台 GPU 主机 / 多个模型检查点上分别产出、最后合并成查找表的那块拼图。主键是
    ``gpu.vram_id`` + ``model.family`` + ``model.path`` + ``data.atoms_per_struct``
    + ``data.structures``，值是 ``optimal.{slots, precision, drain}``。同一个文件里还留着
    ``runs[]``（全部测点，可离线换口径重排）、``config``（跨机可比性锚点）、``upper``（兼容字段，
    实际是单次 eager 参考而非上界）、``accuracy``（固定状态误差与轨迹终点差异）和
    ``mixed_precision``（观测上下界 vs 铺网格用的假设）。
    """
    ok = [r for r in measured if _is_valid_measurement(r)]
    info = _inflection(measured)
    threshold = assumed_min_rows()
    gpu_info = dict(name=_gpu_name(), total_gib=_jnum(card, 2))
    if card == card and card > 0:
        gpu_info.update(vram_tier_info(card))
    payload = dict(
        schema="t_mp_adaptive_scan/v3",
        generated_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        gpu=gpu_info,
        model=dict(family=MODEL, path=MODEL_PATH),
        data=dict(dataset=list(DATASET), atoms_per_struct=atoms, structures=structures,
                  structures_requested=STRUCTURES, max_steps=MAX_STEPS, fmax=FMAX),
        # 跨机可比性锚点：两个 JSON 的这些值不一致就**不能**放进同一张表（合并脚本会检查）
        config=dict(execution=EXECUTION, profile=PROFILE, cell_filter=CELL_FILTER,
                    steps_per_launch=STEPS_PER_LAUNCH, union_rows=UNION_ROWS,
                    perturb=PERTURB, seed=SEED, max_steps=MAX_STEPS, fmax=FMAX,
                    drains=[bool(drain) for drain in DRAINS], self_check=bool(SELF_CHECK),
                    measure_memory=bool(MEASURE_MEMORY),
                    self_check_evidence=bool(SELF_CHECK_EVIDENCE),
                    validate_queued=bool(VALIDATE_QUEUED)),
        # 非策略锚点：warmup 只影响首次捕获/构造；只有默认 3 可进入现有策略表。
        execution_options=dict(capacity_warmup=CAPACITY_WARMUP),
        selection_criterion="end_to_end",
        runs=sorted([_compact_run(r) for r in measured],
                    key=lambda c: (c["run_s"] is None, c["run_s"])),
        optimal={},
        run_optimal={},
        mixed_precision=dict(
            # 铺网格用的**假设**（可用 --min-union-rows 改）：不是结论
            assumed_min_union_rows=threshold, assumed_source=assumed_source(),
            slots_for_assumed_threshold=(math.ceil(threshold / atoms) if atoms else None),
            # 观测到的阈值上下界。旧键 measured_inflection_rows 仅为兼容保留，含义是“最小获胜
            # 测点”，不是已经精确找到的连续阈值。
            threshold_status=info["threshold_status"],
            fp16_wins_from_rows=_jnum(info["wins_min_rows"], 0),
            fp16_loses_up_to_rows=_jnum(info["loses_max_rows"], 0),
            measured_inflection_rows=_jnum(info["wins_min_rows"], 0),
            best_net_speedup=_jnum(info["best_net"], 2),
            best_wallclock_speedup=_jnum(info["best_wall"], 2),
            best_at_slots=info["best_slots"],
            best_at_rows_per_union=_jnum(info["best_rows"], 1),
        ),
        # 单次 eager 求值参考（相同初始坐标、同一条已安装精度路径），不是弛豫时延上界。
        upper=dict(semantics="single_eval_reference_not_upper_bound",
                   rows=_micro_rows(micro), ok=bool((micro or {}).get("ok")),
                   complete=bool((micro or {}).get("complete")),
                   error=(micro or {}).get("error")),
        accuracy=accuracy or {},
        skipped_slots=[dict(slots=slot, reason=reason) for slot, reason in skipped],
        # 构造期被「批量契约自检」拒掉的**单格**（不是整行；见 SELF_CHECK 的注释）：默认关掉自检时为 []
        self_check_rejected=[dict(slots=slot, precision=precision, error=error)
                             for slot, precision, error in (self_check_rejected or [])],
        # 批量契约自检的**直接调用**记录（``systems_self_check``，独立进程、fp32）：证据留在，但只记录不抛错
        self_check=_self_check_payload(self_check),
        # 整行一条结果都没有（合并脚本据此在查找表里把它列成空行）
        row_error=row_error,
    )
    if ok:
        cheapest = min(ok, key=lambda r: r["total"])
        thr = cheapest["total"] * (1 + PLATEAU_TOLERANCE)
        plateau = sorted({r["slots"] for r in ok
                          if r["precision"] == cheapest["precision"]
                          and r["drain"] == cheapest["drain"]
                          and r["total"] <= thr},
                         key=lambda s: (s is None, s if s is not None else -1))
        payload["optimal"] = dict(
            criterion="end_to_end",
            slots=cheapest["slots"], planned_slots=cheapest["planned_slots"],
            precision=cheapest["precision"], drain=cheapest["drain"],
            effective_precision=(cheapest.get("installed") or {}).get("chosen"),
            precision_active=(cheapest.get("installed") or {}).get("active"),
            run_s=_jnum(cheapest["seconds"]), per_structure_ms=_jnum(cheapest["per_structure_ms"]),
            construct_s=_jnum(cheapest["construct"]), total_s=_jnum(cheapest["total"]),
            rows_per_union=_jnum(cheapest["rows_per_union"], 1), peak_gib=_jnum(cheapest["peak"]),
            plateau_slots_within_pct=[None if s is None else s for s in plateau],
        )
        fastest = min(ok, key=lambda r: r["seconds"])
        payload["run_optimal"] = dict(
            criterion="run",
            slots=fastest["slots"], planned_slots=fastest["planned_slots"],
            precision=fastest["precision"], drain=fastest["drain"],
            effective_precision=(fastest.get("installed") or {}).get("chosen"),
            precision_active=(fastest.get("installed") or {}).get("active"),
            run_s=_jnum(fastest["seconds"]), construct_s=_jnum(fastest["construct"]),
            total_s=_jnum(fastest["total"]), per_structure_ms=_jnum(fastest["per_structure_ms"]),
            rows_per_union=_jnum(fastest["rows_per_union"], 1), peak_gib=_jnum(fastest["peak"]),
        )
    payload['timing_scope'] = 'construct_s + run_s'
    payload['paired_speedups'] = []
    baseline = {(row['slots'], row['drain']): row for row in ok if row['precision'] == 'off'}
    for row in ok:
        reference = baseline.get((row['slots'], row['drain']))
        if not reference or row['precision'] != 'fp16' or min(row['seconds'], row['total']) <= 0:
            continue
        payload['paired_speedups'].append(dict(
            slots=row['slots'], drain=row['drain'], total_speedup=reference['total'] / row['total'],
            run_speedup=reference['seconds'] / row['seconds'],
            extra_construct_s=row['construct'] - reference['construct'],
            saved_run_s=reference['seconds'] - row['seconds'], net_s=reference['total'] - row['total']))
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        print(f"\n[结果 JSON] 已写入 {out}", flush=True)


def main() -> int:
    args = parse_args(sys.argv[1:])

    # ---- 子进程入口：worker / micro 收到的是父进程序列化的完整配置 JSON ----
    if args.worker is not None:
        cfg = json.loads(args.worker)
        _child_globals(cfg)
        return worker(cfg["slots"], cfg["precision"], cfg["drain"], cfg["states"], cfg["cache"],
                      cfg["max_steps"], cfg.get("n_structures"))
    if args.micro_json is not None:
        cfg = json.loads(args.micro_json)
        _child_globals(cfg)
        return micro(cfg["cache"], cfg["targets"], cfg.get("n_structures"))
    if args.selfcheck_json is not None:
        cfg = json.loads(args.selfcheck_json)
        _child_globals(cfg)
        return selfcheck(cfg["cache"], cfg.get("n_structures"))

    _apply_args(args)
    quick = args.quick

    cache, structures, atoms = prepare()

    # ---- 自适应槽位：SLOTS="auto" 时按数据大小生成候选，并补一个引擎自规划 None 作对照 ----
    adaptive = SLOTS == "auto"
    if adaptive:
        slots_values = tuple(auto_slot_candidates(structures, atoms)) + (None,)
    elif SLOTS is None:
        slots_values = (None,)
    elif isinstance(SLOTS, int):
        slots_values = (SLOTS,)
    else:
        slots_values = tuple(slot for slot in SLOTS if slot is not None)
    if quick:
        explicit = [slot for slot in slots_values if slot is not None]
        slots_values = tuple(explicit[:2]) + (None,) if adaptive else tuple(explicit[:2])

    card = card_gib()
    runs = len(slots_values) * len(PRECISIONS) * len(DRAINS)
    print(f"\n[{'自适应' if adaptive else 'MPtrj 槽位 × 精度'}扫描] {runs} 次运行 | "
          f"数据 {structures} 个结构 × {atoms} 原子 | model={MODEL} | model_path={MODEL_PATH} | "
          f"max_steps={MAX_STEPS} | fmax={FMAX} | steps_per_launch={STEPS_PER_LAUNCH} | "
          f"capacity_warmup={CAPACITY_WARMUP} | "
          f"cell_filter={CELL_FILTER} | execution={EXECUTION} | union_rows={UNION_ROWS} | drain={DRAINS} | "
          f"self_check={bool(SELF_CHECK)} | measure_memory={bool(MEASURE_MEMORY)} | "
          f"validate_queued={bool(VALIDATE_QUEUED)} | "
          f"卡显存 {card:.2f} GiB", flush=True)
    print(f"[隔离] 每个配置一个子进程：一次 OOM 不会弄坏后续配置的 CUDA 上下文，峰值显存按配置清零。", flush=True)
    explicit = [slot for slot in slots_values if slot is not None]
    threshold = assumed_min_rows()
    requested_accuracy = str(ACCURACY_SLOTS).strip().lower()
    globals()["ACCURACY_SLOTS"] = _resolve_accuracy_slots(ACCURACY_SLOTS, explicit, atoms, threshold)
    if ACCURACY_SLOTS is None:
        print("[精度对比] 本行不做逐结构精度对比（--accuracy-slots=none 或没有可用候选槽位）", flush=True)
    elif ACCURACY_SLOTS not in explicit:
        print(f"[精度对比] !! 槽位 {ACCURACY_SLOTS} 不在本次候选 {explicit} 里 → 本行只有性能、没有精度证据；"
              f"用 --accuracy-slots=auto 让它自己挑一个已测槽位。", flush=True)
    else:
        print(f"[精度对比] 槽位 {ACCURACY_SLOTS}（{ACCURACY_SLOTS * atoms} 行/union）"
              + ("——auto：取行数最接近拐点假设的已测候选" if requested_accuracy == "auto" else ""), flush=True)
    print(f"[行数] 槽位 × {atoms} 原子 = " + " / ".join(f"{slot}→{slot * atoms}" for slot in explicit)
          + f"（拐点**假设** {threshold} 行/union（{assumed_source()}），达到它需 ≥ "
            f"{math.ceil(threshold / atoms)} 个槽位；真实阈值由本轮配对点给出观测上下界）", flush=True)
    if explicit and structures < max(explicit):
        print(f"  !! 只有 {structures} 个结构，填不满 {max(explicit)} 个槽位，"
              f"那一档的 union 行数会小于 {max(explicit) * atoms}；把 STRUCTURES 改大或槽位改小。", flush=True)

    # 批量契约自检：引擎里那条已由 SELF_CHECK 关掉（见文件顶部），这里**直接调**同一个函数把证据记下来。
    # 独立进程、fp32、显存空着，所以它碰不到下面任何一格，也不会因为判据压在临界线上而丢数据。
    if SELF_CHECK_EVIDENCE:
        print("\n[批量契约自检] 直接调 systems_self_check 记一份证据（引擎内那条已由 SELF_CHECK 关掉）…",
              flush=True)
        self_check_record = _run_self_check(cache, structures)
        _self_check_line(self_check_record)
    else:
        self_check_record = None
        print("\n[批量契约自检] 搜索阶段跳过（--no-selfcheck）；最终候选应去掉该参数复测。", flush=True)

    micro_record, upper = (None, {})
    if MICRO:
        print("\n[单次求值参考] 起子进程量 micro（相同初始坐标、同一已安装精度路径）…", flush=True)
        micro_record = _run_micro(cache, explicit, structures)
        upper = _micro_table(micro_record)

    _header()
    measured, states = [], {}
    failures = []                        # [(槽位, 精度, error), ...]
    mem_points = []                      # [(槽位, 总行数, off 峰值 GiB), ...] 升序，用于显存外推剪枝
    skipped = []                         # [(槽位, 原因), ...] 因**显存/预算**被跳过的槽位（不再混进别的错）
    self_check_rejected = []             # [(槽位, 精度, error), ...] 构造期批量契约自检未过的单格
    oom_at = None                        # 第一个 OOM 的槽位：比它大的显式槽位直接跳过
    for drain in DRAINS:
        for slots in slots_values:
            if oom_at is not None and slots is not None and slots > oom_at:
                skipped.append((slots, f"超过 OOM 槽位 {oom_at}，预计同样显存不足"))
                continue
            if slots is not None and mem_points:
                predicted = _predict_peak([(rows, peak) for _, rows, peak in mem_points], slots * atoms)
                if predicted is not None and card == card and card and predicted > MEMORY_BUDGET * card:
                    skipped.append((slots, f"外推峰值 {predicted:.2f} GiB > 预算 {MEMORY_BUDGET * card:.2f} GiB"))
                    continue

            base = None                  # 每个 (槽位, 排空) 组内的 off 基线：墙钟比/净算力比只跟同组比
            for precision in PRECISIONS:
                # 逐结构精度对比只做一组（默认排空的那组，代表生产配置），其余只量性能
                want_states = (ACCURACY_SLOTS is not None and slots == ACCURACY_SLOTS
                               and drain == DRAINS[0])
                path = os.path.join(CACHE_DIR, f"_states_{slots}_{precision}.npz") if want_states else ""
                record = _run_child(slots, precision, drain, path, cache, structures)
                if not record.get("ok"):
                    _failure(record)
                    failures.append((slots, precision, str(record.get("error") or "run failed")))
                    if precision == "off" and slots is not None and oom_at is None and _is_oom(record):
                        oom_at = slots
                    if _is_self_check(record):
                        # 契约自检未过：**只丢这一格**，同一行剩下的 槽位 × 精度 继续跑（fp16 与 off 一视同仁）。
                        # 以前这里是「整行短路」+ 把每个槽位伪造成「因显存跳过」，结果 3 个 128 原子格丢掉
                        # 全部 fp16，还让人以为是显存不够。自检与 槽位/精度/排空 无关、判据又压在临界线上
                        # （见 SELF_CHECK 的注释）：默认关掉它，这里只是开回去时的兜底。
                        self_check_rejected.append((slots, precision, str(record.get("error") or "")))
                    continue
                metrics = describe(record)
                _line(metrics, base["seconds"] if base else None, base["us_per_row"] if base else None)
                _detail(metrics)
                if precision == "off":
                    base = metrics
                    rows_per_union = metrics["rows_per_union"]
                    if rows_per_union == rows_per_union and rows_per_union > 0 and metrics["peak"] == metrics["peak"]:
                        peak = max(metrics["peak"], metrics["peak_construct"])
                        mem_points.append((slots, rows_per_union * (metrics["unions"] or 1), peak))
                measured.append(metrics)
                if path and os.path.exists(path):
                    states[precision] = path

    # 「整行失败」= 这一行一条结果都没有（合并脚本据此在查找表里把它列成空行）。自检未过本身不再短路整行。
    row_error = (self_check_rejected[0][2] if self_check_rejected and not measured
                 else failures[0][2] if failures and not measured else None)
    if self_check_rejected:
        print(f"\n[批量契约自检] {len(self_check_rejected)} 个配置在构造期被拒"
              f"（SELF_CHECK={bool(SELF_CHECK)}；只丢这几格，同一行其余配置照跑）：", flush=True)
        for slots, precision, error in self_check_rejected:
            print(f"  {_cell(slots):>5} {precision:>5}：{error[:110]}", flush=True)
        print("  判据在临界线上（容差 = max(1e-5, 3 × 同形状 3 次重复求值的噪声地板)），与槽位/精度/排空无关，"
              "重跑一次可能就过；把顶部的 SELF_CHECK 设成 False 就根本不会跑到自检。", flush=True)

    accuracy = dict(
        fixed_state_initial=_micro_rows(micro_record),
        trajectory_final=None,
        note="fixed_state_initial 比较同一输入坐标；trajectory_final 比较两条弛豫轨迹的终点，"
             "包含逐步舍入造成的轨迹分歧。",
    )
    if "off" in states and len(states) > 1:
        other = next(name for name in states if name != "off")
        accuracy["trajectory_final"] = _report_accuracy(
            states["off"], states[other], other, ACCURACY_SLOTS
        )

    _summary(measured, upper)
    _adaptive_summary(measured, atoms, card, skipped)
    _write_result_json(measured, atoms, structures, card, skipped, args.out, micro_record,
                       row_error=row_error, self_check_rejected=self_check_rejected,
                       self_check=self_check_record, accuracy=accuracy)
    for path in states.values():          # 别在仓库里留临时文件
        try:
            os.remove(path)
        except OSError:
            pass
    print("", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
