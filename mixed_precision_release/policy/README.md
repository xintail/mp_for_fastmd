# 查询混合精度与并发槽位

## 文件说明

| 文件 | 用途 |
|---|---|
| `query_policy.py` | 按显存档位、模型和输入规模查询推荐配置。 |
| `mace_mptrj_1000_w1.json`、同名 CSV | 新网格表，1000 步、预热 1 次；查询脚本加 `--grid`。`mytest-neb/tasks_run.py` 默认使用同轮生成的 FastMD 内置表。 |
| `mace_mptrj_policy.json` | 查询脚本不加 `--grid` 时读取的历史策略表，500 步、预热 3 次。 |
| `mace_mptrj_policy.csv` | 供表格软件查看和筛选的汇总表，查询脚本不读取此文件。 |

## 本轮建表和查询

在 `mytest/` 或 `mp_for_fastmd/` 运行。建表递归读取 `results/` 下的搜索 JSON，按文件内容去重，同档同配置取中位数。需保留全部同条件的原始文件，每次重建会替换新网格表。只查询时跳过第一条。

```bash
python mixed_precision_release/tools/build_lookup_table.py --grid
python mixed_precision_release/policy/query_policy.py --grid --vram 32 --model mace-small --atoms 64 --structures 1024
```

默认按总耗时选择。FP16 相对最快 FP32 的收敛率下降不超过 1 个百分点且总耗时至少缩短 5% 才推荐。此规则不检查固定输入误差。默认 `--grid` 同时生成 `src/fastmd/accuracy/_lookup_grid.py`，用 `--grid --check` 校验三份输出，再复制 `src/` 到 FastMD 并重启 Python。指定自定义 `--out` 时只生成独立 JSON 和 CSV。

## 查询历史配置

在本目录运行，只需 Python 和随包提供的 `mace_mptrj_policy.json`，无需 GPU 或原始实验数据。

```bash
python query_policy.py --vram 48 --model mace-large --atoms 64 --structures 512
```

策略按实际显存档位组织，不按 GPU 型号组织：

| 档位 | 实际显存范围 |
|---|---:|
| `vram_11gb` | `< 20 GiB` |
| `vram_24gb` | `20–40 GiB` |
| `vram_48gb` | `40–56 GiB` |
| `vram_64gb` | `56–85 GiB` |
| `vram_96gb` | `≥ 85 GiB` |

`--vram` 填实际显存 GiB，例如 47.37 会归到 `vram_48gb`。GPU 型号只作为来源信息保留；
`--gpu "RTX 2080 Ti"` 这类只对应一个档位的型号仍可用于兼容查询，像 `RTX 4090`
同时存在 24 GiB 和 48 GiB 版本时会要求改用 `--vram`。`--atoms` 是单个结构的原子数，
`--structures` 是输入结构总数，不是并发槽位数。

将输出的 `precision` 和 `slots` 分别填入[弛豫示例](../README.md)的 `linear_precision` 和 `slots`。如状态不是 `exact`，请在目标设备上复测。

| 需要 | 用法 |
|---|---|
| 列出支持的显存档位、模型或组合 | 单独运行 `python query_policy.py --list vrams`，也可将 `vrams` 换为 `models` 或 `cells` |
| 只比较运行时间 | 追加 `--objective run`，默认比较构造与运行总时间 |
| 输出 JSON | 追加 `--json` |
| 使用自己的策略表 | 追加 `--table /path/to/policy.json` |

## 增量更新历史表（仅预热 3 次）

在 `~/files` 运行，将最后的路径替换成一份原始搜索 JSON 或本轮独立目录（每个测点只保留一份，非汇总 CSV）：

```bash
python mp_for_fastmd/mixed_precision_release/tools/build_lookup_table.py --update --results mp_for_fastmd/results/published/new_gpu
```

同显存档位、检查点、单结构原子数和结构总数的记录归到一个单元格；不同型号但处于同一档位的测点按配置
聚合中位数，其他记录保留。要求实验条件与原表一致、FP32 和 FP16 均有有效结果。新增记录以最快 FP32
为参考，FP16 收敛率最多下降 1 个百分点且总时间至少缩短 5% 才推荐。原始最快项和筛选后的推荐可能不同。
历史记录保留原规则。

追加 `--check` 可核对上次导入。发布时带上更新后的 `policy/`，无需分发 `results/`。只复制 `src/` 不会安装查表脚本；FastMD 使用调用方传入的精度和槽位。

## 可选：从搜索结果生成新表

从本目录另存新表，保留随包提供的默认表。省略 `--update` 为旧版全量重建，仅按节时门槛推荐。

```bash
python ../tools/build_lookup_table.py --results /path/to/search-results --out local.json --csv-out local.csv
```
