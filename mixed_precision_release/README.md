# FastMD 混合精度使用指南

只想[查询推荐精度和槽位数](policy/README.md)时，直接查表即可，无需安装覆盖层。

## 目录说明

| 路径 | 用途 |
|---|---|
| `src/` | 要复制到 FastMD 仓库的源码和工具配置。手动安装只复制这个目录的内容。 |
| [policy/](policy/README.md) | 离线查询推荐精度和并发槽位，包含策略表和查询脚本。 |
| `tests/test_mixed_precision.py` | 在 CPU 上检查精度选择、模块安装与释放、入口调用。 |
| `tests/test_lookup_policy.py` | 检查策略查询和回退；有本地原始结果时还会验证策略表重建。 |
| `tools/sync_to_repo.py` | 比对发布包与目标仓库；加 `--apply` 后同步源码、工具配置和混合精度测试。 |
| `tools/build_lookup_table.py` | 将已有搜索 JSON 转为策略表 JSON 和 CSV，无需重新执行 GPU 搜索。 |

<details>
<summary>查看 src/ 下各文件的功能</summary>

以下路径相对于 `src/fastmd/`：

| 路径 | 功能 |
|---|---|
| `accuracy/__init__.py` | 导出精度控制接口。 |
| `accuracy/lookup_policy.py`、`accuracy/_lookup_grid.py` | 前者查询推荐精度和槽位，后者是随源码复制的实测表，由 `tools/build_lookup_table.py --grid` 生成。 |
| `accuracy/layered_precision.py` | 按模型家族分组，控制各层的计算精度。 |
| `accuracy/mixed_precision.py` | 选择、安装和释放精度计划，保护需要 FP32 的模块。 |
| `config.py`、`engine/entry_config.py` | 前者定义并校验配置项，后者生成入口的生效配置摘要。 |
| `models/mace.py` | 适配 MACE，处理预热、数值检查和计算后端回退。 |
| `execution/whole_step_cuda_graph.py` | 检查整步 CUDA 图首次求值的输出是否为有限值。 |
| `execution/system_relax.py` | 执行 FIRE 弛豫步进，支持可选编译。 |
| `interfaces/calculator.py`、`interfaces/torchsim_interface.py` | 分别为 ASE 计算器和 TorchSim 接入混合精度。 |
| `interfaces/gpu_md.py`、`interfaces/replica_md.py` | 分别为 GPU 常驻 MD 和多副本 MD 接入混合精度。 |
| `interfaces/multi_system_md.py` | 管理多系统 MD 的精度计划、槽位和显存不足回退。 |
| `interfaces/multi_system_relax.py` | 提供多系统弛豫入口，配置槽位、精度和 FIRE 编译选项。 |

另有 `src/tools/lint_layering_allowlist.txt`，供 FastMD 的代码分层检查使用。它与发布包顶层的 `tools/` 脚本用途不同。

</details>

## 1. 安装到 FastMD

将 FastMD 和本仓库克隆到同一父目录，分别命名为 `fastmd/` 和 `mp_for_fastmd/`。在该父目录执行以下命令。已验证的 FastMD 基准提交为 `5c6bc0b`。复制会覆盖同名文件，请先备份本地修改。

```bash
cp -R mp_for_fastmd/mixed_precision_release/src/. fastmd/
cd fastmd
```

复制目标是包含 `pyproject.toml` 的仓库根目录，不是内部的 `fastmd/fastmd/`。已有环境请重启 Python 进程；首次使用请按 FastMD 的安装说明配置环境。

如果只下载了 `mixed_precision_release/`，可改在发布包内执行 `python tools/sync_to_repo.py --repo /path/to/fastmd --apply`。此方式还会安装测试文件，无需再执行 `cp`。

## 2. 运行多系统弛豫

复制 `src/` 后可直接查内置表，不需要 `policy/`、`results/` 或搜索脚本：

```python
from fastmd.accuracy import recommend_config

choice = recommend_config('mace-small', atoms=64, structures=1024, device='cuda:0')
print(choice.precision, choice.slots, choice.status)
```

离线查询把 `device='cuda:0'` 换成 `vram_gib=96`。`exact` 表示显存档位、检查点文件名、单结构原子数和结构总数均匹配；`fallback` 返回 `off`、`None`，由原规划器选择槽位。表按弛豫总时间筛选，实测条件为 MPtrj、1000 步上限、预热 1 次、`fmax=0.05`、`drain=False`。查表不会修改这些运行参数，其他负载请复测。

在配置好 CUDA 和 MACE 的环境中运行。将模型和多帧结构文件路径替换为实际路径。

```python
from ase.io import read
from fastmd import CapacityConfig, InferenceConfig, MultiSystemRelaxation

structures = read("structures.extxyz", index=":")
runner = MultiSystemRelaxation(
    model="mace",
    model_path="/path/to/mace-small.model",
    structures=structures,
    cell_filter="frechet", drain=False,
    device="cuda",
    config=InferenceConfig(linear_precision="auto", capacity=CapacityConfig(warmup=1)),
)
try:
    print(runner.lookup_recommendation)
    print(runner.linear_precision_summary())
    results = runner.run()
finally:
    runner.close()
```

- `slots`：同时容纳的结构数。显存不足时减小此值。
- `linear_precision`：`off` 使用 FP32；`fp16` 或 `bf16` 手动请求混合精度。弛豫显式传 `auto` 且省略 `slots`、`union_rows` 和 `linear_precision_min_union_rows` 时自动查表。当前支持 `model="mace"`、`model_path` 指定检查点、结构等长的输入；其余输入回退 FP32。显式指定布局或阈值时保留原来的按行数判断逻辑，`runner.lookup_recommendation` 为 `None`。
- 检查输出的 `active` 和 `reason`，确认混合精度是否生效。CPU 上保持 FP32。
- 如需编译 FIRE 步进，在 `MultiSystemRelaxation` 中加 `enable_compile=True`，默认关闭。

## 3. 在常驻进程中复用模型

每次用模型路径新建 `MultiSystemRelaxation` 都会重新加载 MACE、执行 cuEquivariance 转换和首次
模型预热。若一个进程要连续处理多个独立的弛豫任务，可以先加载一次适配器，再把同一个适配器传给
每个引擎：

```python
from fastmd import InferenceConfig, MultiSystemRelaxation
from fastmd.models import load_adapter

adapter = load_adapter("mace", model_path="/path/to/mace-small.model",
                       device="cuda", optimization_profile="topology")
config = InferenceConfig(linear_precision="fp16", optimization_profile="topology")

for structures in jobs:
    runner = MultiSystemRelaxation(
        adapter, structures, model_path="/path/to/mace-small.model",
        device="cuda", config=config, slots=32,
    )
    try:
        results = runner.run()
    finally:
        runner.close()
```

调用方传入的适配器归调用方所有：每次 `runner.close()` 会恢复临时安装的精度计划，并在任务对象
释放后销毁其 CUDA Graph，但不会关闭适配器。下一次任务仍会捕获自己的图，模型加载、cuEquivariance
转换和进程内已经初始化的 FP16 内核则由多个任务共同摊销。单个冷启动任务仍应报告完整的模型加载和
首次捕获成本；常驻服务可另行报告初始化后的单任务时延。
