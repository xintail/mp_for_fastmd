"""带类型、带作用域的推理配置，且不导入 torch 或 CUDA。

``legacy`` 保留历史默认值和环境变量覆盖。
``topology`` 与 ``generic`` 是可复现的 profile：注册过的环境变量被忽略，改用注册表默认值加上所选 profile。
若要有意地逐算子修改，请使用 ``expert_overrides``。profile 名称描述的是所请求的优化，
并不保证内核一定可用。

作用域在临时绑定现有模块常量(以及在要求时，torch 的 float32 矩阵乘精度)的同时，序列化受管理的调用。
它们不会改写 ``os.environ``。来自其他线程的非受管原始模型调用不得与已配置的推理作用域并发运行; 
一个训练步(MatRIS.forward(is_training=True) 及其反向传播)算作这样一次调用。
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field, replace
from functools import cached_property
import hashlib
import json
import math
import os
import re
import sys
import threading
from types import MappingProxyType
from typing import Any
import warnings


class ConfigurationWarning(UserWarning):
    """某个遗留或无效的配置需要调用者关注。"""


class ConfigurationDeprecationWarning(ConfigurationWarning, FutureWarning):
    """一个已弃用、但仍在一个版本内有效的写法(默认会显示)。"""


# 不属于内核选择的运行时与诊断选项(内存策略、调试检查)：环境变量在每种 profile 下都会设置它们。
RUNTIME_ENVIRONMENT = frozenset({
    "MATRIS_SAVED_TENSOR_RECOMPUTE", "MATRIS_TOPOLOGY_REUSE_CHECK",
    "MATRIS_DECOMPOSED_INDEXED_DEBUG_CHECKS", "MATRIS_TOPOLOGY_VERIFY",
})


def parse_bool(value: Any, *, name: str = "boolean") -> bool:
    """接受常见的显式布尔写法; 绝不使用字符串的真值判断。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, (str, int)):
        normalized = str(value).strip().lower()
        if normalized in {"1", "true", "on", "yes"}:
            return True
        if normalized in {"0", "false", "off", "no"}:
            return False
    raise ValueError(f"{name}: expected true/false, 1/0, on/off or yes/no; got {value!r}")


@dataclass(frozen=True)
class OptionSpec:
    name: str
    kind: str
    default: Any
    category: str
    description: str
    bindings: tuple[tuple[str, str], ...] = ()
    choices: tuple[Any, ...] = ()
    minimum: float | None = None
    # 直接用作 tl.arange 范围的整数瓦片必须是 2 的幂。
    power_of_two: bool = False

    def parse(self, value: Any) -> Any:
        if value is None:
            if self.default is None:
                return None
            raise ValueError(f"{self.name}: None is not supported")
        if self.kind == "bool":
            result = parse_bool(value, name=self.name)
        elif self.kind == "int":
            if isinstance(value, bool) or not re.fullmatch(r"[+-]?\d+", str(value).strip()):
                raise ValueError(f"{self.name}: expected an integer, got {value!r}")
            result = int(value)
        elif self.kind == "float":
            if isinstance(value, bool):
                raise ValueError(f"{self.name}: expected a finite number, got {value!r}")
            try:
                result = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{self.name}: expected a finite number, got {value!r}") from exc
            if not math.isfinite(result):
                raise ValueError(f"{self.name}: expected a finite number, got {value!r}")
        else:
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{self.name}: expected a nonempty string")
            result = value.strip().lower()
        if self.minimum is not None and result < self.minimum:
            raise ValueError(f"{self.name}: must be >= {self.minimum:g}, got {result!r}")
        if self.power_of_two and (result < 1 or result & (result - 1)):
            raise ValueError(f"{self.name}: must be a power of two, got {result!r}")
        if result in _REMOVED_CHOICES.get(self.name, ()):
            raise ValueError(f"{self.name}={result!r}: the CuTeDSL backends were removed on 2026-09-28; "
                             f"use {' or '.join(map(repr, self.choices))}")
        if self.choices and result not in self.choices:
            raise ValueError(f"{self.name}: expected one of {self.choices!r}, got {result!r}")
        return result

    def format(self, value: Any) -> str | None:
        if value is None:
            return None
        if self.kind == "bool":
            return "1" if value else "0"
        return str(value)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _option(
    suffix: str, kind: str, default: Any, category: str, description: str,
    module: str = "", attribute: str = "", *, choices: tuple[Any, ...] = (),
    minimum: float | None = None, power_of_two: bool = False,
) -> OptionSpec:
    binding = (("fastmd." + module, attribute),) if module else ()
    return OptionSpec("MATRIS_" + suffix, kind, default, category, description, binding, choices, minimum,
                      power_of_two)


# 本注册表是默认值、校验、文档和已加载模块绑定的唯一事实来源。
# 可选的调优值用 None 表示自动。
_OPTIONS = [
    _option("GATED_LN_FUSE_MIN_ROWS", "int", 10000, "model", "Minimum rows for fused gated LayerNorm.", "models.matris.functions", "_LN_FUSE_THRESH", minimum=0),
    _option("FUSED_GATED_LN_RESIDUAL", "bool", True, "model", "Fuse gated LayerNorm with residual when eligible.", "models.matris.functions", "_FUSED_GATED_LN_RESIDUAL"),
    _option("FUSED_SEGMENT_SOFTMAX", "bool", True, "model", "Use fused segmented softmax.", "engine.kernels.segment", "_FUSED_SEGMENT_SOFTMAX"),
    _option("FUSED_INDEXED_CAT_LINEAR", "bool", False, "model", "Enable indexed first-linear projection; required by merged projections.", "models.matris.functions", "_INDEXED_CAT_LINEAR_FUSE"),
    _option("FUSED_INDEXED_CAT_LINEAR_BACKEND", "str", "decomposed_indexed_silu", "model", "Indexed projection implementation.", "models.matris.functions", "_INDEXED_CAT_LINEAR_BACKEND", choices=("decomposed_indexed_silu",)),
    _option("INDEXED_CAT_LINEAR_MIN_ROWS", "int", 20000, "model", "Minimum rows for indexed projections.", "models.matris.functions", "_INDEXED_CAT_LINEAR_MIN_ROWS", minimum=0),
    # 第 2.5b 步(D8)：也由 OpDispatcher 的策略读取(cat4 门控和 P>1 投影配置)。
    _option("MIXED_WIDTH_CAT", "bool", True, "model", "Indexed projections over parts of different widths (e.g. [32|128|32|32]); changes the summation order.", "models.matris.functions", "_MIXED_WIDTH_CAT"),
    # 第 2.5b 步(D13a)。
    _option("GATED_LN_BIAS_FOLD", "bool", True, "model", "The fused gated LayerNorm adds the GatedMLP second linears' bias (no GEMM bias epilogue).", "models.matris.functions", "_GATED_LN_BIAS_FOLD"),
    # C2(第 2.5b 步 D13b)。
    _option("FUSED_GATED_TAIL", "bool", True, "model", "A GatedMLP's narrow tail (both second linears, K <= 32, and the gated-LN finish) in one kernel per direction; changes the GEMM rounding.", "models.matris.functions", "_FUSED_GATED_TAIL"),
    # C4(残差第 2 轮)：topology profile 的开关(见 _PROFILE_SWITCHES)。
    _option("TRITON_ROW_GEMM", "bool", False, "model", "Triton row GEMMs for the K = 32 frozen projections (dots at MATRIS_TRITON_DOT_PRECISION; auto: 3xTF32 under IEEE FP32 GEMMs, cuBLAS in TF32 mode) and the projection-with-alias gradient (FP32 FMA); changes the GEMM rounding.", "engine.kernels.merged_frozen_projections", "_TRITON_ROW_GEMM"),
    _option("TRITON_WIDE_GEMM", "bool", False, "model", "3xTF32 Triton GEMMs for the wide frozen-weight projections (K, N >= 64; forward and input gradient) at MATRIS_TRITON_DOT_PRECISION (auto: 3xTF32 under IEEE FP32 GEMMs, cuBLAS TF32 in TF32 mode; ieee: cuBLAS FP32); changes the GEMM rounding.", "engine.kernels.triton_wide_gemm", "_TRITON_WIDE_GEMM"),
    # GB200：3xTF32 GEMM 约 30 us 的启动路径在约 60k 行以下不如 cuBLAS FP32; 从 120k 行起快 2.1-4.4 倍。
    _option("TRITON_WIDE_GEMM_MIN_ROWS", "int", 65536, "model", "Minimum rows for the 3xTF32 wide GEMMs inside a CUDA graph capture (below: cuBLAS FP32); eager 4x this; at P>1 the topology epoch moves both above the ranks' atom-row range when inside it, other P>1 layouts 0 (rank-uniform kernel choice).", "engine.kernels.triton_wide_gemm", "_MIN_ROWS", minimum=0),
    _option("FUSED_EDGE_FFN", "bool", False, "model", "The line-graph refinement's edge FFN (Linear-SiLU-Linear, no bias) in one kernel per direction (dots at MATRIS_TRITON_DOT_PRECISION); changes the GEMM rounding.", "models.matris.interaction_block", "_FUSED_EDGE_FFN"),
    _option("FUSED_WEIGHTED_SEGMENT_EAGER", "bool", False, "model", "Allow fused weighted reduction outside graph capture.", "models.matris.interaction_block", "_FUSED_WEIGHTED_SEGMENT_EAGER"),
    # 第 2.5a 步(D6)：仅由 OpDispatcher 的策略读取，不是模块全局变量。
    _option("CSR_SEGMENT_SUM", "bool", True, "model", "Deterministic CSR segment sums (no atomics; changes the summation order). Default on in the topology and legacy profiles (C10), off in generic; 0 restores the atomic sums (kept for one version)."),
    _option("FUSED_GATHER_CAT_EAGER", "bool", False, "model", "Allow fused gather/concatenate outside graph capture.", "models.matris.interaction_block", "_FUSED_GATHER_CAT_EAGER"),
    _option("FUSED_DIRECTED_PAIR_AGGREGATE", "bool", True, "model", "Fuse directed-pair aggregation.", "models.matris.interaction_block", "_FUSED_DIRECTED_PAIR_AGGREGATE"),
    _option("FUSED_DIRECTED_PAIR_EXPAND", "bool", True, "model", "Fuse directed-pair expansion.", "models.matris.interaction_block", "_FUSED_DIRECTED_PAIR_EXPAND"),
    _option("FUSED_SEGMENT_ATTENTION", "bool", True, "model", "Enable segmented attention fusion.", "models.matris.interaction_block", "_FUSED_SEGMENT_ATTENTION_ENABLED"),
    _option("FUSED_SEGMENT_ATTENTION_EAGER", "bool", False, "model", "Allow segmented attention fusion outside graph capture.", "models.matris.interaction_block", "_FUSED_SEGMENT_ATTENTION_EAGER"),
    _option("FUSED_SEGMENT_ATTENTION_MIN_ROWS", "int", 0, "model", "Minimum rows for fused segmented attention.", "models.matris.interaction_block", "_FUSED_SEGMENT_ATTENTION_MIN_ROWS", minimum=0),
    _option("FUSED_PAIRED_SEGMENT_ATTENTION", "bool", True, "model", "Share paired attention work when eligible.", "models.matris.interaction_block", "_FUSED_PAIRED_SEGMENT_ATTENTION"),
    _option("FUSED_SEGMENT_ATTENTION_REUSE_CSR", "bool", True, "model", "Reuse verified CSR for segmented attention.", "models.matris.interaction_block", "_FUSED_SEGMENT_ATTENTION_REUSE_CSR"),
    _option("FUSED_SEGMENT_ATTENTION_SORTED_TARGET_CSR", "bool", True, "model", "Use sorted-target CSR attention.", "models.matris.interaction_block", "_FUSED_SEGMENT_ATTENTION_SORTED_TARGET_CSR"),
    _option("FUSED_LINE_ENVELOPE", "bool", True, "model", "Enable fused line-graph envelope.", "models.matris.interaction_block", "_FUSED_LINE_ENVELOPE_ENABLED"),
    _option("FUSED_LINE_ENVELOPE_EAGER", "bool", False, "model", "Allow fused line envelope outside graph capture.", "models.matris.interaction_block", "_FUSED_LINE_ENVELOPE_EAGER"),
    _option("FUSED_RESIDUAL_ADD", "bool", True, "model", "Fuse frozen-weight residual addition.", "models.matris.interaction_block", "_FUSED_RESIDUAL_ADD_ENABLED"),
    _option("FUSED_RESIDUAL_ADD_MIN_ROWS", "int", 0, "model", "Minimum rows for residual-add fusion.", "models.matris.interaction_block", "_FUSED_RESIDUAL_ADD_MIN_ROWS", minimum=0),
    _option("MERGED_ATTENTION_PROJECTIONS", "bool", True, "model", "Merge compatible attention projections; requires indexed-linear fusion and equal input widths.", "models.matris.interaction_block", "_MERGED_ATTN_PROJECTIONS"),
    _option("MERGED_REFINEMENT_PROJECTION", "bool", True, "model", "Merge compatible refinement projections; requires indexed-linear fusion.", "models.matris.interaction_block", "_MERGED_REFINEMENT_PROJECTION"),
    # C3：合并投影的反向传播，作为一个在共享梯度缓冲区上的 GEMM。
    _option("MERGED_PROJECTION_SINGLE_BWD", "str", "auto", "model", "Consumers of a merged projection write their gradients into one shared buffer and its backward is one GEMM (changes the summation order): on, off (one GEMM per output, kept for one version) or auto (on while the memory admission predicts that it fits, before saved_tensor_recompute=auto climbs).", "engine.kernels.merged_frozen_projections", "_SINGLE_BWD", choices=("off", "on", "auto")),
    _option("SKIP_DEAD_THREEBODY_TAIL", "bool", True, "model", "Skip edge updates proven unused by the output: the last interaction block's three-body update; at P=1 also its bond update under a conservative force/stress head, and the atom attention's bond update of a graph without triplets (P>1 always prunes these).", "models.matris.interaction_block", "_SKIP_DEAD_THREEBODY_TAIL"),
    _option("FUSED_THREEBODY_LINEAR", "bool", True, "model", "Enable fused three-body basis projection.", "models.matris.feature_embed", "_FUSED_THREEBODY_LINEAR_ENABLED"),
    _option("FUSED_THREEBODY_LINEAR_EAGER", "bool", False, "model", "Allow three-body projection fusion outside graph capture.", "models.matris.feature_embed", "_FUSED_THREEBODY_LINEAR_EAGER"),
    _option("FUSED_THREEBODY_LINEAR_MIN_ROWS", "int", 60000, "model", "Minimum rows for three-body projection fusion.", "models.matris.feature_embed", "_FUSED_THREEBODY_LINEAR_MIN_ROWS", minimum=0),
    _option("FUSED_THREEBODY_BASIS", "bool", True, "model", "Enable fused three-body Fourier basis.", "models.matris.feature_embed", "_FUSED_THREEBODY_BASIS_ENABLED"),
    _option("FUSED_THREEBODY_BASIS_EAGER", "bool", False, "model", "Allow three-body basis fusion outside graph capture.", "models.matris.feature_embed", "_FUSED_THREEBODY_BASIS_EAGER"),
    _option("FUSED_THREEBODY_BASIS_MIN_ROWS", "int", 60000, "model", "Minimum rows for three-body basis fusion.", "models.matris.feature_embed", "_FUSED_THREEBODY_BASIS_MIN_ROWS", minimum=0),
    _option("UNDIRECTED_EDGE_INIT", "bool", True, "model", "Initialize equivalent edge pairs only once.", "models.matris.feature_embed", "_UNDIRECTED_EDGE_INIT"),
    # InferenceConfig.saved_tensor_recompute 的默认值(autograd 保留什么，不是内核选择)。
    # InferenceConfig.triton_dot_precision 的默认值(fastmd.precision.triton_dot_input_precision); 在每种 profile 下读取。
    _option("TRITON_DOT_PRECISION", "str", "auto", "model", "Default of InferenceConfig.triton_dot_precision, the input precision of the Triton FP32 dots (the wide 3xTF32 GEMMs, C4 row GEMMs and edge FFN, C2 gated tail, the recompute's act_linear): auto (3xTF32 where cuBLAS runs IEEE FP32, TF32 where it runs TF32), ieee (cuBLAS for the wide GEMMs, FP32 FMA dots elsewhere), tf32x3 or tf32. Read in every optimization profile.", choices=("auto", "ieee", "tf32x3", "tf32")),
    # InferenceConfig.linear_precision 的默认值(fastmd.accuracy.mixed_precision); 在每种 profile 下读取。
    _option("LINEAR_PRECISION", "str", "off", "model", "Default of InferenceConfig.linear_precision: reduced compute precision for the frozen interaction stack, keeping summing/readout/reference modules in FP32 (reversible; MatRIS/CHGNet/ORB use per-layer patches, MACE uses guarded autocast; see fastmd.accuracy.mixed_precision). off/fp32 change nothing; bf16/fp16 request the trade explicitly; auto is limited to families with a measured crossover (currently MACE) and enables only when the caller supplies an actual captured union atom-row count at or above linear_precision_min_union_rows. Read in every optimization profile.", choices=("off", "fp32", "bf16", "fp16", "auto")),
    _option("LINEAR_PRECISION_MIN_UNION_ROWS", "int", 2000, "model", "The captured union atom-row count at or above which linear_precision='auto' enables reduced precision on the measured launch-bound path. Callers that do not supply the real union row count leave auto at FP32; CapacityConfig.u_step is a pair-capacity tier and is not used for this comparison.", minimum=0),
    _option("SAVED_TENSOR_RECOMPUTE", "str", "auto", "memory", "Default of InferenceConfig.saved_tensor_recompute: off, on, deep or auto (the cheapest level the admission model predicts to fit the device budget).", choices=("off", "on", "deep", "auto")),
    _option("COMPILED_LOWERINGS", "bool", False, "kernel", "Opt into torch.compile operator lowerings.", "models.matris.op.compiled_lowerings", "COMPILED_LOWERINGS_ENABLED"),
    _option("COMPILED_LOWERINGS_MODE", "str", "max-autotune-no-cudagraphs", "kernel", "torch.compile mode for operator lowerings.", "models.matris.op.compiled_lowerings", "_COMPILE_MODE", choices=("default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs")),
    # 受内存约束的行内核(C1)的行瓦片：不设置时按特征宽度(engine.kernels.row_tiles); 
    # 给出值时对每种宽度都固定该瓦片。
    _option("WIDTH_ROW_TILES", "bool", True, "kernel", "Row tiles of the residual-add, line-envelope, directed-pair and indexed-SiLU forward kernels by feature width; 0 restores the former fixed tiles (kept for one version).", "engine.kernels.row_tiles", "_WIDTH_ROW_TILES"),
    _option("DECOMPOSED_INDEXED_SILU_BM", "int", None, "kernel", "Indexed SiLU forward row tile; unset: by width.", "engine.kernels.decomposed_indexed_cat_silu_linear", "_EPILOGUE_BM", minimum=1, power_of_two=True),
    _option("DECOMPOSED_INDEXED_SILU_BWD_BM", "int", 8, "kernel", "Indexed SiLU backward row tile.", "engine.kernels.decomposed_indexed_cat_silu_linear", "_EPILOGUE_BWD_BM", minimum=1, power_of_two=True),
    _option("DECOMPOSED_INDEXED_SORTED_A_PAIR_BWD", "bool", True, "kernel", "Use sorted paired-index backward.", "engine.kernels.decomposed_indexed_cat_silu_linear", "_SORTED_A_PAIR_BWD"),
    _option("DECOMPOSED_INDEXED_GEMM_BACKEND", "str", "torch", "kernel", "Dense GEMM backend for decomposed projections.", "engine.kernels.decomposed_indexed_cat_silu_linear", "_GEMM_BACKEND", choices=("torch",)),
    _option("DECOMPOSED_INDEXED_DEBUG_CHECKS", "bool", False, "kernel", "Expensive index checks and debug messages."),
    _option("GATED_LN_2D", "bool", True, "kernel", "Gated LayerNorm with 2-D row tiles; 0 restores the 1-row kernels (kept for one version).", "models.matris.op.triton_gated_ln", "_TILE_2D"),
    _option("FUSED_RESIDUAL_ADD_BM", "int", None, "kernel", "Residual-add row tile; unset: by width.", "models.matris.op.triton_residual_add", "_BM", minimum=1, power_of_two=True),
    _option("FUSED_RESIDUAL_ADD_BD", "int", 128, "kernel", "Residual-add feature tile.", "models.matris.op.triton_residual_add", "_BD", minimum=1),
    _option("THREEBODY_FOURIER_BM", "int", 128, "kernel", "Three-body Fourier row tile.", "models.matris.op.triton_threebody_fourier", "_BM", minimum=1, power_of_two=True),
    _option("LINE_ENVELOPE_BM", "int", None, "kernel", "Line-envelope row tile; unset: by width.", "models.matris.op.triton_line_envelope", "_BM", minimum=1, power_of_two=True),
    _option("LINE_ENVELOPE_BD", "int", 128, "kernel", "Line-envelope feature tile.", "models.matris.op.triton_line_envelope", "_BD", minimum=1),
    _option("DIRECTED_PAIR_AGG_BM", "int", None, "kernel", "Directed-pair aggregation row tile; unset: by width.", "models.matris.op.triton_directed_pair_aggregate", "_PAIR_AGG_BM", minimum=1, power_of_two=True),
    _option("DIRECTED_PAIR_AGG_BD", "int", 128, "kernel", "Directed-pair aggregation feature tile.", "models.matris.op.triton_directed_pair_aggregate", "_PAIR_AGG_BD", minimum=1),
    _option("FUSED_SEGMENT_ATTENTION_NUM_WARPS", "int", None, "kernel", "Warps per segmented-attention program; unset: by width, one warp per 32 columns of the padded row, at most 4 (C10: a 32-wide row takes one warp; 4 for every width, the default before, kept for one version).", "models.matris.op.triton_segment_attention", "_NUM_WARPS", choices=(1, 2, 4, 8, 16, 32)),
    _option("FUSED_PAIRED_SEGMENT_ATTENTION_BWD_BM", "int", 8, "kernel", "Paired attention backward row tile.", "models.matris.op.triton_segment_attention", "_PAIRED_BWD_BM", minimum=1, power_of_two=True),
    _option("FUSED_PAIRED_SEGMENT_ATTENTION_BWD_BD", "int", 128, "kernel", "Paired attention backward feature tile.", "models.matris.op.triton_segment_attention", "_PAIRED_BWD_BD", minimum=1),
    _option("WHOLE_STEP_TIER_CACHE", "bool", False, "capacity", "Keep multiple whole-step capacity tiers.", "interfaces.gpu_md", "_WHOLE_STEP_TIER_CACHE"),
    _option("WHOLE_STEP_MAX_TIERS", "int", 3, "capacity", "Maximum cached whole-step capacity tiers.", "interfaces.gpu_md", "_WHOLE_STEP_MAX_TIERS", minimum=1),
    _option("TIER_HYSTERESIS_WINDOW", "int", 2000, "capacity", "Demand history length for tier hysteresis (GPU MD and the P>1 TieredCapacity).", "interfaces.gpu_md", "_TIER_HYSTERESIS_WINDOW", minimum=1),
    _option("TIER_HYSTERESIS_SIGMA", "float", 3.0, "capacity", "Demand standard-deviation margin for tier sizing (GPU MD and the P>1 TieredCapacity).", "interfaces.gpu_md", "_TIER_HYSTERESIS_SIGMA", minimum=0),
    _option("TIER_CHECK_INTERVAL", "int", 256, "capacity", "Replays between tier shrink checks (GPU MD and the P>1 TieredCapacity).", "interfaces.gpu_md", "_TIER_CHECK_INTERVAL", minimum=1),
    _option("TIER_DOWN_COOLDOWN", "int", 4000, "capacity", "Shrink cooldown; legacy unset default is twice hysteresis window (GPU MD and the P>1 TieredCapacity).", "interfaces.gpu_md", "_TIER_DOWN_COOLDOWN", minimum=0),
    _option("TIER_GROWTH_HEADROOM", "float", 0.03125, "capacity", "P>1 TieredCapacity: an overflow grows each bucket to the tier of its window high-water mark plus max(sigma x std, this fraction of it); the eager topology epoch uses 1/128.", minimum=0),
    _option("TIER_MIN_FREE_GIB", "float", 6.0, "capacity", "Free-memory floor for capacity-tier captures in GiB.", "interfaces.gpu_md", "_TIER_MIN_FREE_GIB", minimum=0),
    _option("CAPACITY_THERMAL_FACTOR", "float", 1.0, "capacity", "Initial capacity multiplier for thermal expansion.", "interfaces.gpu_md", "_CAPACITY_THERMAL_FACTOR", minimum=1),
    _option("LINE_GRAPH_TRITON", "bool", True, "graph", "Use Triton line-graph construction.", "graph.gpu_graph_builder", "_LINE_GRAPH_TRITON"),
    _option("LINE_GRAPH_TRITON_BLOCK", "int", 256, "graph", "Line-graph builder block size.", "graph.gpu_graph_builder", "_LINE_GRAPH_TRITON_BLOCK", minimum=1),
    _option("PRESORTED_BUILD", "bool", True, "graph", "Use presorted graph construction.", "graph.gpu_graph_builder", "_PRESORTED_BUILD"),
    _option("NARROW_SORT_KEYS", "bool", True, "graph", "Use narrow sort keys when bounds permit."),
    _option("TOPOLOGY_VERIFY", "str", "builder", "graph", "Topology verification strength.", choices=("builder", "sampled", "exhaustive")),
    # 第 C7 步调试：InferenceConfig.topology_reuse="skin" 检查器(0 = 关)。
    _option("TOPOLOGY_REUSE_CHECK", "int", 0, "graph", "Every N-th skin-reuse evaluation also rebuilds its topology and raises on a difference (0: off).", minimum=0),
    _option("M3GNET_INDEXED_AFFINE", "bool", True, "integration", "Enable M3GNet indexed-affine optimization."),
    _option("M3GNET_INDEXED_EDGE", "bool", True, "integration", "Enable M3GNet edge indexed-affine path."),
    _option("M3GNET_INDEXED_NODE", "bool", True, "integration", "Enable M3GNet node indexed-affine path."),
]
OPTION_REGISTRY: Mapping[str, OptionSpec] = MappingProxyType({spec.name: spec for spec in _OPTIONS})
# CuTeDSL GEMM 后端已于 2026-09-28 移除。选择其中一个会报错(在每种 profile 下); 
# 它们先前的调优旋钮会发出警告并被忽略。
_REMOVED_CHOICES = MappingProxyType({
    "MATRIS_FUSED_INDEXED_CAT_LINEAR_BACKEND": ("cutedsl_dense_silu",),
    "MATRIS_DECOMPOSED_INDEXED_GEMM_BACKEND": ("cutedsl",),
})
REMOVED_ENVIRONMENT = frozenset({
    "MATRIS_DECOMPOSED_INDEXED_CUTEDSL_FALLBACK",
    "MATRIS_CUTEDSL_SILU_SPLIT_BM", "MATRIS_CUTEDSL_SILU_TUNE_WARMUP", "MATRIS_CUTEDSL_SILU_TUNE_REPEAT",
    "MATRIS_CUTEDSL_SILU_EPILOGUE", "MATRIS_CUTEDSL_USE_TVM_FFI", "MATRIS_CUTEDSL_MMA_TILER_MN",
    "MATRIS_CUTEDSL_CLUSTER_SHAPE_MN", "MATRIS_CUTEDSL_USE_2CTA", "MATRIS_CUTEDSL_SWIZZLE_SIZE",
    "MATRIS_CUTEDSL_RASTER_ALONG", "MATRIS_CUTEDSL_AUTOTUNE_SCHEDULER", "MATRIS_CUTEDSL_AUTOTUNE",
    "MATRIS_CUTEDSL_AUTOTUNE_EXHAUSTIVE", "MATRIS_CUTEDSL_TUNE_WARMUP", "MATRIS_CUTEDSL_TUNE_REPEAT",
    "MATRIS_CUTEDSL_TUNE_TIMER", "MATRIS_CUTEDSL_TUNE_CUPTI_STRICT", "MATRIS_CUTEDSL_TUNE_CUPTI_TIMEOUT_S",
})
OBSOLETE_ENVIRONMENT = MappingProxyType({
    "MATRIS_CUDA_GRAPH_U_STEP": "CapacityConfig(u_step=...)",
    "MATRIS_CUDA_GRAPH_T_STEP": "CapacityConfig(t_step=...)",
    "MATRIS_WHOLE_STEP_CUDA_GRAPH": "InferenceConfig(execution='whole_step')",
})
# 外部基准的元数据/控制，不是模型配置。
_EXTERNAL_ENVIRONMENT = frozenset({
    "MATRIS_COMPILE_CPP_GUARDS", "MATRIS_COMPILE_GUARD_NN_MODULES",
    "MATRIS_COMPILE_SKIP_PROCESS_GRAPHS", "MATRIS_COMPILE_PLAIN_ACTIVATIONS",
    "MATRIS_COMPILE_SCOPE",
    "MATRIS_COMPILE_FULLGRAPH_PROBE", "MATRIS_BENCHMARK_PHYSICAL_GPU", "MATRIS_BENCHMARK_NUMA_NODE",
    "MATRIS_REPOSITORY", "MATRIS_MODEL_PATH", "MATRIS_BASELINE_REPOSITORY",
    # 可选的测试资产(tests/matris_test_assets.py)与参考树
    # (tests/test_gpu_nhc.py)
    "MATRIS_TEST_CHECKPOINT", "MATRIS_TEST_S01_FRAMES", "MATRIS_TEST_REFERENCE_TREE",
    "MATRIS_TEST_ASSETS",
    # ORB 适配器测试和 CI 通道所用的 ORB 检查点(tests/adapters/test_orb_adapter.py)
    "MATRIS_ORB_CHECKPOINT",
    # 分布式启动器的 CPU 放置(fastmd/distributed/affinity.py)
    "MATRIS_DISTRIBUTED_CPU_AFFINITY", "MATRIS_DISTRIBUTED_CPU_AFFINITY_REEXEC",
    # 仅测试用的故障注入(fastmd/distributed/watchdog.py)
    "MATRIS_DIST_FAULT_INJECT",
    # 分布式设备内存准入(matris/engine/memory_admission.py)以及
    # InferenceConfig.recompute_policy 的默认值(不是内核选项：配置指纹保持不变)
    "MATRIS_MEMORY_ADMISSION", "MATRIS_RECOMPUTE_POLICY",
    # 内核选项之外的捕获策略旋钮(matris/engine/capacity_policy.py)：
    # runner 后续捕获的预热次数(P>1 的增长带宽是已注册的
    # MATRIS_TIER_GROWTH_HEADROOM)
    "MATRIS_RECAPTURE_WARMUP",
    # 已移除的算子分发引擎开关(fastmd/engine/dispatch.py，第 2.6 步)：
    # "unified" 是空操作，其他任何值在导入时被拒绝
    "MATRIS_DISPATCH_ENGINE",
    # 已移除的前向运行时开关(fastmd/engine/runtime.py，第 4.2 步)：
    # "unified" 是空操作，其他任何值在导入时被拒绝
    "MATRIS_RUNTIME_ENGINE",
    # bond_partial 边界副本检查器(matris/models/matris/distributed/bond_partial.py); 诊断用
    "MATRIS_A2_CHECK_REPLICAS",
    # 可选的测试层级(tests/matris_test_tiers.py); MATRIS_RUN_PERF_TESTS 是
    # MATRIS_RUN_PERF_TIER 的第 3.1a 步写法
    "MATRIS_RUN_MULTI_GPU_TESTS", "MATRIS_RUN_LARGE_ROW_TESTS", "MATRIS_RUN_PERF_TIER",
    "MATRIS_RUN_PERF_TESTS", "MATRIS_RUN_OP_SELECTION_SNAPSHOTS",
})

_PROFILE_SWITCHES = (
    "FUSED_WEIGHTED_SEGMENT_EAGER", "FUSED_GATHER_CAT_EAGER", "FUSED_SEGMENT_SOFTMAX",
    "FUSED_INDEXED_CAT_LINEAR", "FUSED_DIRECTED_PAIR_AGGREGATE", "FUSED_DIRECTED_PAIR_EXPAND",
    "FUSED_SEGMENT_ATTENTION", "FUSED_SEGMENT_ATTENTION_EAGER", "FUSED_PAIRED_SEGMENT_ATTENTION",
    "FUSED_LINE_ENVELOPE", "FUSED_LINE_ENVELOPE_EAGER", "FUSED_THREEBODY_LINEAR",
    "FUSED_THREEBODY_LINEAR_EAGER", "FUSED_THREEBODY_BASIS", "FUSED_THREEBODY_BASIS_EAGER",
    "UNDIRECTED_EDGE_INIT", "FUSED_RESIDUAL_ADD", "FUSED_GATED_LN_RESIDUAL", "CSR_SEGMENT_SUM",
    "TRITON_ROW_GEMM", "FUSED_EDGE_FFN", "TRITON_WIDE_GEMM",
)
# 每个选择融合或自定义内核的选项，加上各 profile 的其他
# 优化开关(无向边初始化)，都处于参考值，即
# generic profile。训练(MatRIS.forward(is_training=True))在此
# 状态下运行：融合内核仅用于推理; 其中若干具有不可微的反向。
PLAIN_TORCH_OPTIONS = MappingProxyType({
    **{"MATRIS_" + suffix: False for suffix in _PROFILE_SWITCHES},
    "MATRIS_GATED_LN_FUSE_MIN_ROWS": 1_000_000_000,
    "MATRIS_FUSED_INDEXED_CAT_LINEAR": False,
    "MATRIS_MIXED_WIDTH_CAT": False,
    "MATRIS_GATED_LN_BIAS_FOLD": False,
    "MATRIS_FUSED_GATED_TAIL": False,
    "MATRIS_MERGED_ATTENTION_PROJECTIONS": False,
    "MATRIS_MERGED_REFINEMENT_PROJECTION": False,
    "MATRIS_COMPILED_LOWERINGS": False,
})
# torch.set_float32_matmul_precision 的取值; 见 fastmd.precision。
MATMUL_PRECISIONS = ("highest", "high", "medium")
# InferenceConfig.saved_tensor_recompute(fastmd.engine.saved_recompute)。
SAVED_TENSOR_RECOMPUTE = ("off", "on", "deep", "auto")
# InferenceConfig.recompute_policy(fastmd.engine.saved_recompute.policy_threshold)。
RECOMPUTE_POLICY = ("safe", "fast")
TOPOLOGY_REUSE = ("off", "skin", "auto")
# InferenceConfig.triton_dot_precision(fastmd.precision.triton_dot_input_precision)。
TRITON_DOT_PRECISIONS = ("auto", "ieee", "tf32x3", "tf32")
# InferenceConfig.linear_precision(fastmd.accuracy.mixed_precision.LINEAR_PRECISIONS)。
LINEAR_PRECISIONS = ("off", "fp32", "bf16", "fp16", "auto")
# 任何 profile 下都读取环境的选项：它们的值不是内核开关，而是配置字段的默认值
# （fastmd.precision.triton_dot_precision、fastmd.accuracy.mixed_precision）。
_READ_IN_EVERY_PROFILE = ("MATRIS_TRITON_DOT_PRECISION", "MATRIS_LINEAR_PRECISION",
                          "MATRIS_LINEAR_PRECISION_MIN_UNION_ROWS")
# InferenceConfig.optimization_profile=None(2026-09-30; 此前为 "legacy")。
DEFAULT_PROFILE = "topology"
_ACTIVE: ContextVar[ResolvedConfig | None] = ContextVar("matris_inference_config", default=None)
_SCOPE_LOCK = threading.RLock()


def current_config() -> ResolvedConfig | None:
    """Return the active configuration without importing an inference backend."""
    return _ACTIVE.get()


def current_options_environment() -> dict[str, str]:
    """为子进程导出当前生效的选项，或导出遗留环境默认值。

    调用者应首先从继承的子进程环境中移除所有 OPTION_REGISTRY 键：
    可选的、取值为 None 的自动选择会被省略。
    """
    active = _ACTIVE.get()
    options = active.kernel_options if active is not None else _kernel_options("legacy", {})
    return {
        name: formatted for name, value in options.items()
        if (formatted := OPTION_REGISTRY[name].format(value)) is not None
    }


def env_value(name: str, default: Any = None) -> str | None:
    """读取一个经过校验和规范化的选项，且遵循当前生效的推理作用域。

    已注册的选项始终使用其注册表默认值，而非调用者重复给出的默认值。
    未知名称保留 ``os.getenv`` 的回退语义。
    cooldown 的默认值跟踪所选滞后窗口的两倍。
    """
    spec = OPTION_REGISTRY.get(name)
    active = _ACTIVE.get()
    if active is not None and name in active.kernel_options:
        value = active.kernel_options[name]
    elif spec is not None and name not in os.environ:
        if name == "MATRIS_TIER_DOWN_COOLDOWN":
            value = 2 * int(env_value("MATRIS_TIER_HYSTERESIS_WINDOW"))
        else:
            value = spec.default
    else:
        value = os.environ.get(name, default)
    if value is None:
        return None
    if spec is None:
        return str(value)
    return spec.format(spec.parse(value))


def _warn_environment(profile: str) -> None:
    for name in sorted(os.environ):
        if name in OBSOLETE_ENVIRONMENT:
            warnings.warn(f"{name} is obsolete and has no effect; use {OBSOLETE_ENVIRONMENT[name]}.", ConfigurationWarning, stacklevel=3)
        elif name in REMOVED_ENVIRONMENT:
            warnings.warn(f"{name} was removed with the CuTeDSL backends and is ignored.", ConfigurationWarning, stacklevel=3)
        elif name.startswith("MATRIS_") and name not in OPTION_REGISTRY and name not in _EXTERNAL_ENVIRONMENT:
            warnings.warn(f"Unknown MatRIS environment option {name}; it has no registered effect.", ConfigurationWarning, stacklevel=3)
    if profile != "legacy":
        ignored = sorted(name for name in OPTION_REGISTRY if name in os.environ
                         and name not in RUNTIME_ENVIRONMENT
                         and name not in _READ_IN_EVERY_PROFILE)
        if ignored:
            warnings.warn(
                f"optimization_profile={profile!r} ignores registered environment options: "
                + ", ".join(ignored) + "; use expert_overrides for intentional changes.",
                ConfigurationWarning, stacklevel=3,
            )


def _kernel_options(profile: str, overrides: Mapping[str, Any]) -> dict[str, Any]:
    if profile not in {"legacy", "topology", "generic"}:
        raise ValueError("optimization_profile must be 'legacy', 'topology' or 'generic'")
    for name, removed in _REMOVED_CHOICES.items():
        # 在每种 profile 下都会抛出(对 profile_env 亦然)，尽管 topology/generic 会忽略该变量。
        if os.environ.get(name, "").strip().lower() in removed:
            OPTION_REGISTRY[name].parse(os.environ[name])
    options = {name: spec.default for name, spec in OPTION_REGISTRY.items()}
    if profile == "legacy":
        for name, spec in OPTION_REGISTRY.items():
            if name in os.environ:
                options[name] = spec.parse(os.environ[name])
    else:
        options.update({"MATRIS_" + suffix: profile == "topology" for suffix in _PROFILE_SWITCHES})
        options["MATRIS_GATED_LN_FUSE_MIN_ROWS"] = 10000 if profile == "topology" else 1_000_000_000
        for name in RUNTIME_ENVIRONMENT:
            if name in os.environ:
                options[name] = OPTION_REGISTRY[name].parse(os.environ[name])
    for name, value in overrides.items():
        if name not in OPTION_REGISTRY:
            replacement = OBSOLETE_ENVIRONMENT.get(name)
            hint = f"; use {replacement}" if replacement else ""
            raise ValueError(f"Unknown expert override {name!r}{hint}")
        options[name] = OPTION_REGISTRY[name].parse(value)
    cooldown = "MATRIS_TIER_DOWN_COOLDOWN"
    if cooldown not in overrides and not (profile == "legacy" and cooldown in os.environ):
        options[cooldown] = 2 * options["MATRIS_TIER_HYSTERESIS_WINDOW"]
    return options


def profile_env(profile: str) -> dict[str, str]:
    """供子进程和遗留基准脚本使用的规范化 profile 取值。

    取值为 auto 的可选设置会被省略; 配置全新子进程的调用者应先移除继承来的已注册 MATRIS 变量。
    ``legacy`` 有意反映当前进程的环境。
    """
    return {
        name: formatted for name, value in _kernel_options(profile, {}).items()
        if (formatted := OPTION_REGISTRY[name].format(value)) is not None
    }


@dataclass(frozen=True)
class CapacityConfig:
    """图容量与捕获设置(计数，除 skin 以埃为单位)。

    ``warmup``：图 runner 首次捕获之前的边流预热; 其后续捕获运行 ``MATRIS_RECAPTURE_WARMUP``(1; 
    ``fastmd.engine.capacity_policy.CapturePolicy``)。
    """
    u_step: int = 512
    t_step: int = 8192
    n_dummy: int = 64
    min_pad_u: int = 256
    min_pad_t: int = 4096
    warmup: int = 3
    candidate_skin: float = 2.0

    def __post_init__(self) -> None:
        for name in ("u_step", "t_step", "n_dummy", "min_pad_u", "min_pad_t", "warmup"):
            minimum = 1 if name in {"u_step", "t_step", "n_dummy"} else 0
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"capacity.{name} must be an integer >= {minimum}")
        skin = self.candidate_skin
        if isinstance(skin, bool) or not isinstance(skin, (int, float)) or not math.isfinite(skin) or skin < 0:
            raise ValueError("capacity.candidate_skin must be finite and >= 0 angstrom")


# 在推理中，层检查点已由 saved_tensor_recompute 取代
# (更少内存、更少时间，由内存准入模型确定大小)。模型的
# MatRIS(enable_checkpoint=...) 仍是训练 / 微调的杠杆。
CHECKPOINT_DEPRECATION = (
    "InferenceConfig(checkpoint={!r}) is deprecated and will be removed in the next version: use "
    "saved_tensor_recompute ('on', 'deep' or 'auto', the default) to reduce inference memory. Layer "
    "checkpointing stays available for training and fine-tuning through MatRIS(enable_checkpoint=...)."
)
_checkpoint_deprecation_warned = False


def _warn_checkpoint_deprecated(checkpoint: str) -> None:
    """每进程警告一次 ``checkpoint`` 'on'/'auto' 已弃用。"""
    global _checkpoint_deprecation_warned
    if checkpoint == "off" or _checkpoint_deprecation_warned:
        return
    _checkpoint_deprecation_warned = True
    warnings.warn(CHECKPOINT_DEPRECATION.format(checkpoint), ConfigurationWarning, stacklevel=4)


@dataclass(frozen=True)
class InferenceConfig:
    """公开的推理控制项; 仅在研究内核时使用 expert overrides。

    ``optimization_profile`` 在所有场景(单 GPU 与 P>1)选择内核："topology"(默认; None)= 融合内核
    (P>1 的 "native" 局部算子)，"generic" = 纯 torch 参考算子(P>1 的
    "torch_reference")，"legacy" = 注册表默认值加 MATRIS_* 环境选项(仅单 GPU; 2026-09-30 之前的默认值)。
    ``execution`` 的 "auto"(单 GPU 入口的默认值，也是 ``None``)采用可用的最快模式：
    MLIPCalculator(以及 ASE MD / 优化器驱动)用 model_graph，GPU MD 用 whole_step，在 CPU 上、开启检查点时、
    以及图捕获中出现 CUDA 显存不足后回退到 eager; TorchSim 用 eager。显式给出的值原样保留。
    ``checkpoint`` 的 'on'/'auto' 在推理中已弃用(会发出一次 ConfigurationWarning，每进程一次)，
    并将在下个版本移除：请使用 ``saved_tensor_recompute``。``checkpoint='auto'`` 使用模型现有的
    行数阈值策略; 它不是基于内存预算的自动选择。
    ``saved_tensor_recompute``(仅推理)在反向传播中重建交互块那些廉价的已保存激活，而不是保留它们：
    "on" 约减半峰值内存、约 +10% 时间; "deep" 还重建第一层输出(约为 "off" 的三分之一，约 +20% 时间)。
    能量与 "off" 逐位相同，力在 FP32 噪声底之内。
    "auto"(默认; None 时读取 ``MATRIS_SAVED_TENSOR_RECOMPUTE``)选择其内存准入预测仍处于设备预算某个份额
    之内的最廉价层级(off、on、deep)，在首次评估以及捕获/增长边界处决定; "on"/"deep" 排除检查点。
    ``recompute_policy`` 为这些内存决策(重算阶梯、C3 与 C2 auto)设定该份额："safe" 85%; 
    "fast"(默认; None 时读取 ``MATRIS_RECOMPUTE_POLICY``，否则为 "fast")在 P=1 eager 下为 98%、
    在 P=1 model_graph 下为 95%、在 P>1 拓扑纪元上为 95%。在 "fast" 于 P=1 保留比 "safe" 更廉价的层级之处，
    它会把进程的 CUDA 缓存分配器切换为可扩展段(除非 ``PYTORCH_CUDA_ALLOC_CONF`` 已配置该分配器; 
    未配置时，那里 "fast" 按 "safe" 决策)，从而消除长时间 MD 运行中保留内存的碎片增长; 
    若某次评估剩余内存低于该余量，则回退到 "safe"。在其他地方分配器保持不变：
    ``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`` 可在任何层级消除长时间 eager MD 运行的碎片增长，
    代价约 +1% eager 步时间。"fast" 仅适用于其所有预测都来自内存准入模型实测表的决策
    (``memory_admission.memory_model`` 和 ``entry_calibrated``); "derived" 或 "uncalibrated" 模型，
    或未用其架构测量过的入口，按 "safe" 决策。
    ``topology_reuse``(单 GPU 计算器)："skin" 在一个皮肤纪元内跨调用保留图拓扑
    (候选为 cutoff + ``capacity.candidate_skin`` 之内，每次调用在设备上精确过滤，
    在某次调用中某个原子移动了皮肤的 0.45 之前刷新)，因此一次调用在其单次结果回读之前不做主机同步; 
    "off" 每次调用重建图; "auto"(默认)在适用处(CUDA、三个方向均周期、晶胞不变)对
    execution="model_graph" 为 "skin"，其他地方为 "off"(eager 收益 1-2%)。
    ``matmul_precision`` 只在入口的调用内部应用 ``torch.set_float32_matmul_precision``，之后恢复调用者的标志; 
    None 则保持 torch 的进程状态(例如 NGC 的 TF32 默认值)不变。
    ``triton_dot_precision`` 是 Triton FP32 点积的输入精度
    (K、N >= 64 的冻结投影中的宽 3xTF32 GEMM，C4 行 GEMM 与边 FFN，C2 门控尾部，重算的门输入重建)，
    仅在入口的调用内部生效："auto" 在 cuBLAS 运行 IEEE FP32 处用 3xTF32(FP32 级精度)、
    在其运行 TF32 处用 TF32(此时宽 GEMM 保持 cuBLAS TF32); "ieee" 对宽 GEMM 用 cuBLAS，
    其他地方用 FP32 FMA 点积; "tf32x3" 或 "tf32" 则无论 cuBLAS 运行什么(参见
    ``fastmd.precision.triton_dot_input_precision``：在 cuBLAS 自行计算所请求精度且更快之处，
    或在 TF32 cuBLAS 下的重建中，该站点保留其 cuBLAS 路径)。None：使用 ``MATRIS_TRITON_DOT_PRECISION``
    专家覆盖，否则使用外层已配置作用域的值，否则使用该名称的环境变量(每种 profile)，否则为 "auto"。
    投影梯度的行 addmm 始终以 FP32 FMA 累加。
    ``linear_precision`` 为模型的冻结交互栈选择 BF16/FP16 计算，求和、读头、嵌入与参考能量
    保持 FP32；MatRIS/CHGNet/ORB 用可逆的逐层 patch，MACE 用带 FP32 保护的 autocast。
    检查点张量与 ``state_dict`` 不变，详见 ``fastmd.accuracy.mixed_precision``。
    "off"(默认) 与 "fp32" 不改变任何前向; "fp16"/"bf16" 无条件请求；
    显式选择 "auto" 的 MultiSystemRelaxation 在未指定 slots、union_rows 和自定义阈值时按内置表
    联合选择精度和槽位，未命中保持 FP32。其他 "auto" 路径只对已有实测拐点的家族启用，要求传入**实际捕获的
    union 原子行数**，达到 ``linear_precision_min_union_rows`` 才启用；没有真实行数时保持 FP32。
    ``CapacityConfig.u_step`` 是无向配对容量台阶，不是原子行数，不能代替该值。
    ``linear_precision_min_union_rows``(默认 2000) 只被 "auto" 读取。
    任何显式配置都不会改变进程级环境变量。
    """
    execution: str | None = None
    optimization_profile: str | None = None
    checkpoint: str = "off"
    isolated_atoms: str = "reference"
    capacity: CapacityConfig = field(default_factory=CapacityConfig)
    expert_overrides: Mapping[str, Any] = field(default_factory=dict)
    report: bool = True
    matmul_precision: str | None = None
    saved_tensor_recompute: str | None = None
    topology_reuse: str = "auto"
    triton_dot_precision: str | None = None
    recompute_policy: str | None = None
    linear_precision: str | None = None
    linear_precision_min_union_rows: int | None = None

    def __post_init__(self) -> None:
        if self.triton_dot_precision is not None and self.triton_dot_precision not in TRITON_DOT_PRECISIONS:
            raise ValueError(f"triton_dot_precision must be None or one of {TRITON_DOT_PRECISIONS}")
        if self.linear_precision is not None and self.linear_precision not in LINEAR_PRECISIONS:
            raise ValueError(f"linear_precision must be None or one of {LINEAR_PRECISIONS}")
        if self.linear_precision_min_union_rows is not None and (
                not isinstance(self.linear_precision_min_union_rows, int)
                or isinstance(self.linear_precision_min_union_rows, bool)
                or self.linear_precision_min_union_rows < 0):
            raise ValueError("linear_precision_min_union_rows must be None or a nonnegative int")
        if self.topology_reuse not in TOPOLOGY_REUSE:
            raise ValueError(f"topology_reuse must be one of {TOPOLOGY_REUSE}")
        if self.execution not in {None, "auto", "eager", "model_graph", "whole_step"}:
            raise ValueError("execution must be None, 'auto', 'eager', 'model_graph' or 'whole_step'")
        if self.optimization_profile not in {None, "legacy", "topology", "generic"}:
            raise ValueError("optimization_profile must be None (topology), 'legacy', 'topology' or 'generic'")
        if self.checkpoint not in {"off", "on", "auto"}:
            raise ValueError("checkpoint must be 'off', 'on' or 'auto'")
        _warn_checkpoint_deprecated(self.checkpoint)
        if self.saved_tensor_recompute is not None and self.saved_tensor_recompute not in SAVED_TENSOR_RECOMPUTE:
            raise ValueError(f"saved_tensor_recompute must be None or one of {SAVED_TENSOR_RECOMPUTE}")
        if self.recompute_policy is not None and self.recompute_policy not in RECOMPUTE_POLICY:
            raise ValueError(f"recompute_policy must be None or one of {RECOMPUTE_POLICY}")
        if self.saved_tensor_recompute in ("on", "deep") and self.checkpoint != "off":
            raise ValueError(f"saved_tensor_recompute={self.saved_tensor_recompute!r} excludes checkpoint: "
                             "use checkpoint='off'")
        if self.isolated_atoms not in {"reference", "error"}:
            raise ValueError("isolated_atoms must be 'reference' or 'error'")
        if not isinstance(self.capacity, CapacityConfig):
            raise TypeError("capacity must be a CapacityConfig")
        if not isinstance(self.report, bool):
            raise TypeError("report must be a bool")
        if self.matmul_precision is not None and self.matmul_precision not in MATMUL_PRECISIONS:
            raise ValueError("matmul_precision must be None, 'highest', 'high' or 'medium'")
        parsed = {}
        for name, value in self.expert_overrides.items():
            if name in REMOVED_ENVIRONMENT:
                warnings.warn(f"{name} was removed with the CuTeDSL backends and is ignored.", ConfigurationWarning, stacklevel=3)
                continue
            if name not in OPTION_REGISTRY:
                replacement = OBSOLETE_ENVIRONMENT.get(name)
                hint = f"; use {replacement}" if replacement else ""
                raise ValueError(f"Unknown expert override {name!r}{hint}")
            parsed[name] = OPTION_REGISTRY[name].parse(value)
        object.__setattr__(self, "expert_overrides", MappingProxyType(parsed))


@dataclass(frozen=True)
class ResolvedConfig:
    execution: str
    optimization_profile: str
    checkpoint_enabled: bool | None
    handle_isolated_atoms: bool
    capacity: CapacityConfig
    kernel_options: Mapping[str, Any]
    report: bool = True
    matmul_precision: str | None = None
    saved_tensor_recompute: str = "off"
    topology_reuse: str = "auto"
    triton_dot_precision: str | None = None
    recompute_policy: str = "fast"
    linear_precision: str = "off"
    linear_precision_min_union_rows: int = 2000

    def __post_init__(self) -> None:
        object.__setattr__(self, "kernel_options", MappingProxyType(dict(self.kernel_options)))

    def as_dict(self) -> dict[str, Any]:
        return {
            "execution": self.execution,
            "optimization_profile": self.optimization_profile,
            "checkpoint": "auto" if self.checkpoint_enabled is None else ("on" if self.checkpoint_enabled else "off"),
            "isolated_atoms": "reference" if self.handle_isolated_atoms else "error",
            "capacity": asdict(self.capacity),
            "kernel_options": dict(self.kernel_options),
            "report": self.report,
            "matmul_precision": self.matmul_precision,
            "saved_tensor_recompute": self.saved_tensor_recompute,
            "topology_reuse": self.topology_reuse,
            "triton_dot_precision": self.triton_dot_precision,
            # 仅在非默认值时：默认值的配置指纹(及记录)保持不变。
            **({} if self.recompute_policy == "fast" else {"recompute_policy": self.recompute_policy}),
            **({} if self.linear_precision == "off" else {
                "linear_precision": self.linear_precision,
                "linear_precision_min_union_rows": self.linear_precision_min_union_rows}),
        }

    @cached_property
    def fingerprint(self) -> str:
        payload = self.as_dict()
        payload.pop("report")
        return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:16]

    @contextmanager
    def scope(self) -> Iterator[ResolvedConfig]:
        """临时绑定选项，同时恢复旧模块和惰性导入的模块。

        该锁有意覆盖整个推理操作：即便动态读取者使用 ContextVar，模块全局变量仍是共享的。
        对相同已解析配置的嵌套复用开销很低。
        所请求的 matmul 精度和 Triton 点积精度也以相同方式应用和恢复。
        """
        with _SCOPE_LOCK:
            outer = _ACTIVE.get()
            if outer is self:
                yield self
                return
            # 本作用域内惰性导入模块的基线值。
            # 在显式可复现 profile 中被忽略的格式错误 ENV，不得使清理失败，
            # 也不得妨碍已加载全局变量的恢复。
            fallback = dict(outer.kernel_options) if outer is not None else {
                name: spec.default for name, spec in OPTION_REGISTRY.items()
            }
            if outer is None:
                for name, spec in OPTION_REGISTRY.items():
                    if name in os.environ:
                        try:
                            fallback[name] = spec.parse(os.environ[name])
                        except ValueError:
                            pass
                if "MATRIS_TIER_DOWN_COOLDOWN" not in os.environ:
                    fallback["MATRIS_TIER_DOWN_COOLDOWN"] = 2 * fallback["MATRIS_TIER_HYSTERESIS_WINDOW"]
            saved: dict[tuple[str, str], Any] = {}
            for name, spec in OPTION_REGISTRY.items():
                for module_name, attribute in spec.bindings:
                    module = sys.modules.get(module_name)
                    if module is not None and hasattr(module, attribute):
                        saved[module_name, attribute] = getattr(module, attribute)
                        setattr(module, attribute, self.kernel_options[name])
            token = _ACTIVE.set(self)
            try:
                if self.matmul_precision is None and self.triton_dot_precision is None:
                    yield self
                else:
                    # 只有配置了精度时才需要 torch; 保持导入惰性。
                    from fastmd.precision import matmul_precision_scope
                    from fastmd.precision import triton_dot_precision_scope
                    with matmul_precision_scope(self.matmul_precision), \
                            triton_dot_precision_scope(self.triton_dot_precision):
                        yield self
            finally:
                _ACTIVE.reset(token)
                for name, spec in OPTION_REGISTRY.items():
                    for module_name, attribute in spec.bindings:
                        module = sys.modules.get(module_name)
                        if module is not None and hasattr(module, attribute):
                            setattr(module, attribute, saved.get((module_name, attribute), fallback[name]))


def resolve_config(
    config: InferenceConfig | None,
    *,
    default_execution: str = "eager",
    default_isolated_atoms: str = "reference",
) -> ResolvedConfig:
    """在入口构造时解析一次; 此后取值不可变。

    入口在这里声明 execution 和孤立原子的默认值。省略配置会禁用检查点并使用这些默认值。
    对于一个未配置的入口，外层作用域只提供其内核 profile/选项和 matmul 精度; 
    显式的 InferenceConfig 是改变公开控制项的唯一接口。
    """
    if default_execution not in {"auto", "eager", "model_graph", "whole_step"}:
        raise ValueError("invalid default_execution")
    if default_isolated_atoms not in {"reference", "error"}:
        raise ValueError("default_isolated_atoms must be 'reference' or 'error'")
    if config is not None and not isinstance(config, InferenceConfig):
        raise TypeError("config must be an InferenceConfig or None")
    inherited = _ACTIVE.get() if config is None else None
    profile = ((inherited.optimization_profile if inherited else DEFAULT_PROFILE) if config is None
               else config.optimization_profile or DEFAULT_PROFILE)
    if inherited is None:
        _warn_environment(profile)
    recompute = (config.saved_tensor_recompute if config is not None and config.saved_tensor_recompute
                 is not None else env_value("MATRIS_SAVED_TENSOR_RECOMPUTE"))
    warmup = CapacityConfig().warmup if config is None else config.capacity.warmup
    if recompute in ("on", "deep") and config is not None and config.checkpoint != "off":
        # (显式值会被 InferenceConfig 自身拒绝)
        raise ValueError(f"MATRIS_SAVED_TENSOR_RECOMPUTE={recompute!r} excludes checkpoint: use checkpoint='off'")
    if recompute in ("on", "deep") and warmup == 0:
        # 捕获不得成为仅重算内核的首次运行。
        raise ValueError(f"saved_tensor_recompute={recompute!r} requires capacity.warmup >= 1")
    if recompute == "auto" and (warmup == 0 or (config is not None and config.checkpoint != "off")):
        recompute = "off"  # 没有预热或处于检查点下时，auto 绝不开启
    return ResolvedConfig(
        execution=default_execution if config is None else (config.execution or default_execution),
        optimization_profile=profile,
        checkpoint_enabled=False if config is None else {"off": False, "on": True, "auto": None}[config.checkpoint],
        handle_isolated_atoms=(default_isolated_atoms if config is None else config.isolated_atoms) == "reference",
        capacity=CapacityConfig() if config is None else config.capacity,
        kernel_options=inherited.kernel_options if inherited is not None else _kernel_options(profile, {} if config is None else config.expert_overrides),
        report=False if config is None else config.report,
        # 像 kernel_options 一样保留，供外层作用域退出后的调用使用; 
        # 在该作用域内再次应用它是幂等的。
        matmul_precision=getattr(inherited, "matmul_precision", None) if config is None else config.matmul_precision,
        saved_tensor_recompute=recompute,
        topology_reuse="auto" if config is None else config.topology_reuse,
        # 与 matmul_precision 类似; None 则保留外层(或进程)的值。
        triton_dot_precision=getattr(inherited, "triton_dot_precision", None) if config is None else (
            config.triton_dot_precision if config.triton_dot_precision is not None
            else config.expert_overrides.get("MATRIS_TRITON_DOT_PRECISION")),
        recompute_policy=(config.recompute_policy if config is not None and config.recompute_policy is not None
                          else getattr(inherited, "recompute_policy", None) or recompute_policy_default()),
        # 与 triton_dot_precision 同理: 显式字段优先, 否则读该名称的环境变量(每种 profile);
        # 未配置的入口继承外层作用域(没有外层时为注册表默认值 "off")。
        linear_precision=(getattr(inherited, "linear_precision", "off") if config is None else (
            config.linear_precision if config.linear_precision is not None
            else env_value("MATRIS_LINEAR_PRECISION"))),
        linear_precision_min_union_rows=(getattr(inherited, "linear_precision_min_union_rows", 2000)
                                         if config is None else (
            config.linear_precision_min_union_rows
            if config.linear_precision_min_union_rows is not None
            else int(env_value("MATRIS_LINEAR_PRECISION_MIN_UNION_ROWS")))),
    )


def recompute_policy_default() -> str:
    """``MATRIS_RECOMPUTE_POLICY``(safe 或 fast)，否则为 "fast"：InferenceConfig.recompute_policy 的默认值。"""
    value = os.environ.get("MATRIS_RECOMPUTE_POLICY", "fast").strip().lower()
    if value not in RECOMPUTE_POLICY:
        raise ValueError(f"MATRIS_RECOMPUTE_POLICY must be one of {RECOMPUTE_POLICY}, got {value!r}")
    return value


def plain_torch_config() -> ResolvedConfig:
    """当前生效(或遗留)配置，且禁用所有融合内核。

    只改变内核选项; 外层作用域的精度保持不变。
    """
    active = _ACTIVE.get()
    if active is None:
        # 遗留值，像 scope() 那样容忍格式错误的环境条目。
        options = {name: spec.default for name, spec in OPTION_REGISTRY.items()}
        for name, spec in OPTION_REGISTRY.items():
            if name in os.environ:
                try:
                    options[name] = spec.parse(os.environ[name])
                except ValueError:
                    pass
        if "MATRIS_TIER_DOWN_COOLDOWN" not in os.environ:
            options["MATRIS_TIER_DOWN_COOLDOWN"] = 2 * options["MATRIS_TIER_HYSTERESIS_WINDOW"]
        active = ResolvedConfig(execution="eager", optimization_profile="legacy",
                                checkpoint_enabled=False, handle_isolated_atoms=True,
                                capacity=CapacityConfig(), kernel_options=options)
    return replace(active, kernel_options={**active.kernel_options, **PLAIN_TORCH_OPTIONS}, report=False)


@contextmanager
def bind_options(options: Mapping[str, Any]) -> Iterator[None]:
    """Bind option values in loaded modules without taking the scope lock.

    Only for callers already serialized with every scope, e.g. activation
    checkpoint recomputation on an autograd thread while the scope owner waits.
    """
    saved = []
    for name, value in options.items():
        for module_name, attribute in OPTION_REGISTRY[name].bindings:
            module = sys.modules.get(module_name)
            if module is not None and hasattr(module, attribute):
                saved.append((module, attribute, getattr(module, attribute)))
                setattr(module, attribute, value)
    try:
        yield
    finally:
        for module, attribute, value in reversed(saved):
            setattr(module, attribute, value)


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--list", action="store_true", help="Print the typed expert-option registry as JSON")
    group.add_argument("--profile", choices=("legacy", "topology", "generic"), help="Print a normalized environment profile as JSON")
    args = parser.parse_args()
    data = [spec.as_dict() for spec in OPTION_REGISTRY.values()] if args.list else profile_env(args.profile)
    print(json.dumps(data, indent=2, sort_keys=True))


if __name__ == "__main__":
    _main()
