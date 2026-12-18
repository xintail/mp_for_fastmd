# FastMD 多系统推理实验

将 `fastmd/`（FastMD 仓库）、`mp_for_fastmd/` 和 `data/` 放在 `~/files/` 下。使用已安装 FastMD、MACE、ASE、spglib 和 TorchSim 的环境。更新前先备份 FastMD 同名文件的本地改动。

## 云端更新与复测

```bash
cd ~/files && git -C mp_for_fastmd pull --ff-only && \
cp -R mp_for_fastmd/mixed_precision_release/src/. fastmd/ && \
bash mp_for_fastmd/run_scale_check.sh
```

首次使用时将 `git -C mp_for_fastmd pull --ff-only` 换成 `git clone https://github.com/xintail/mp_for_fastmd.git`。更新后的脚本直接从仓库运行，无需再解压补丁包。

规模扫描读取 `data/pretrained/mace/mace-small.model` 和 `data/disp_scale64/mp-*/disp_*.extxyz`。默认测试 1、16、64 组，32 槽位，独立重复 3 次。快速复测在命令末尾加 `--repeat 1`。结果见 `mp_for_fastmd/results/scale/<主机名>_<时间戳>/diagnostics.csv`。

## 入口

| 文件或目录 | 用途 |
|---|---|
| [mixed_precision_release/](mixed_precision_release/README.md) | FastMD 源码覆盖层、内置查找表、测试与建表工具。 |
| [mp_search/](mp_search/README.md) | 弛豫精度和槽位搜索、性能边界与构造成本测量。 |
| [tasks_run.py](tasks_README.md) | 按查表配置运行 MD、弛豫、NEB 和声子任务。 |
| [baseline_run.py](baseline_README.md) | 读取常规任务输出，运行三种对照。 |
| [run_scale_check.sh、scale_tasks_run.py](tasks_README.md) | 一键扫描或自定义 NEB 和声子规模，自带对照组。 |
| [src/](src/README.md) | 任务计算、基线和分析模块。 |
