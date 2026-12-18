#!/usr/bin/env bash
# =============================================================================
# 在 MPtrj 上扫描「每结构原子数 × 结构数」的 2D 网格，按构造加运行时间排序。
#
# 目的：同一份脚本在**不同 GPU 主机 × 不同模型检查点 × 不同数据集**上分别跑，每个组合产出一份 JSON
#       （由 t_mp.py 的 --out 写出，主选择标准是 optimal.criterion == "end_to_end"，即 construct + run），
#       最后在本脚本里合并成一张「显存档位 × 模型 → 最优配置」查找表。
#
# ---------------------------------------------------------------------------
# 你只需要改本文件最上面的几行（都用 [ ... ] 列表写法，逗号分隔，改起来最直观）：
#
#   SCRIPT_DIR   本脚本所在目录（默认自动取脚本所在目录）
#   REPO_ROOT    仓库根（云上默认 /root/files/fastMD，自动识别）
#   MODEL_PATHS  模型检查点列表，可写多个；支持 "家族:路径"
#   DATASETS     数据 parquet 列表，多个分片当成一个语料
#   ATOMS_LIST / STRUCTURES_LIST   网格的横轴 / 纵轴
#
# 例：
#   MODEL_PATHS="[ /root/files/data/pretrained/mace/mace-small.model,
#                  /root/files/data/pretrained/mace/mace-big.model ]"
#   DATASETS="[ /root/files/data/mptrj/data/test-00000-of-00001.parquet ]"
#   ATOMS_LIST="[ 7, 64, 128 ]"
#   STRUCTURES_LIST="[ 128, 512, 1024 ]"
#
# 写法说明：
#   * [ ] 有没有都行（"64 128" 和 "[ 64, 128 ]" 等价），逗号/空格/换行都是分隔符。
#   * 路径不要带空格（列表按空格切分）。
#   * 相对路径以 **仓库根** 为基准（不是当前目录）；另外会自动再试 `仓库根/data/...`、
#     `仓库根上级/...` 两种云服务器常见布局；`~/...` 展开到 $HOME。
#   * 路径写错会**立即退出**，不浪费 GPU 时间；启动时会先打印"已解析的绝对路径"清单。
#
# 也可以用环境变量临时覆盖，脚本本身不用改（启动方式就是它的绝对路径）：
#   MODEL_PATHS="[ /data/mace-big.model ]" ATOMS_LIST="[ 64, 128 ]" \
#     bash /root/files/fastMD/t_mp_sweep.sh
#   MERGE_ONLY=1 bash mytest/mp_search/t_mp_sweep.sh   # 只合并已有 JSON，不重跑
#     ↑ 合并模式只读 $OUT_DIR（默认 <脚本目录>/../results/published）里的 *.json，**不启动 t_mp.py、
#       也不检查模型/数据集是否存在**，所以没数据、没 GPU 的机器上照样能跑；结果目录不在默认位置时给它：
#       MERGE_ONLY=1 OUT_DIR=/path/to/published bash mytest/mp_search/t_mp_sweep.sh
#
# 每个组合的完整打印（构造/run/主机/µs·行步/峰值显存/收敛/fp16 精度对比）都原样 tee 到
# $OUT_DIR/<主机>__<模型>__<数据>__a{atoms}_s{structures}.log，终端照常全量显示。
# =============================================================================

# ---------------------------------------------------------------------------
# 兼容 sh / dash 启动（Ubuntu 上 `sh` 指向 dash）：
#   本脚本用到数组、`<(...)` process substitution、mapfile、PIPESTATUS 等 bash 专有语法，
#   用 `sh t_mp_sweep.sh` 启动时会在第一个 `<(...)` 处报
#       t_mp_sweep.sh: 121: Syntax error: redirection unexpected
#   dash 是按命令逐条解析执行的，所以在**这条守卫处就会先 exec 成 bash**，
#   不会走到后面那些它看不懂的行。放在这里而不是让用户记住必须敲 bash。
if [ -z "${BASH_VERSION:-}" ]; then
  _self="$0"
  case "$_self" in
    */*) ;;                                            # 已带路径，直接用
    *)                                                 # 只有名字：按 PATH 找绝对路径
      if command -v "$_self" >/dev/null 2>&1; then _self="$(command -v "$_self")"; fi
      ;;
  esac
  if command -v bash >/dev/null 2>&1; then
    exec bash "$_self" "$@"
  fi
  echo "[错误] 本脚本需要 bash（数组 / process substitution / mapfile），本机找不到 bash。" >&2
  echo "       请安装 bash 后运行： bash $_self" >&2
  exit 1
fi
unset _self 2>/dev/null || true

set -u          # 未定义变量即报错；不用 set -e：单个组合失败（如某尺寸结构不足）不中断整轮扫描

# =============================== 1) 绝对路径 =================================
# 云上默认：脚本在 /root/files/fastMD，数据在 /root/files/data。
# 可用 SCRIPT_DIR / REPO_ROOT / DATA_ROOT 环境变量覆盖。
SCRIPT_DIR="${SCRIPT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
if [[ "${1:-}" == --report || "${1:-}" == --e2e ]]; then
  shift
  exec "${PYTHON:-python}" - "$@" <<'PYREPORT'
"""Aggregate matched measurements without requiring CUDA or rerunning the grid."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


VRAM_TIERS = ((85.0, 96), (56.0, 64), (40.0, 48), (20.0, 24), (0.0, 11))


def vram_id(gib):
    try:
        value = float(gib)
    except (TypeError, ValueError):
        return 'vram_unknown'
    for lower, nominal in VRAM_TIERS:
        if value >= lower:
            return f'vram_{nominal}gb'
    return 'vram_unknown'


def threshold(points):
    ordered = sorted(points)
    changes = [(left, right) for (left, before), (right, after) in zip(ordered, ordered[1:])
               if (before > 0) != (after > 0)]
    wins = [size for size, gain in ordered if gain > 0]
    if not wins:
        status = 'no_observed_gain'
    elif len(wins) == len(points):
        status = 'upper_bound_only'
    elif len(changes) == 1 and ordered[0][1] <= 0:
        status = 'bracketed'
    else:
        status = 'non_monotonic'
    return dict(first_positive=min(wins, default=None), status=status, changes=changes,
                nondecreasing=all(after >= before for (_, before), (_, after) in zip(ordered, ordered[1:]))
                if len(points) > 1 else None, samples=len(points))


def read(source):
    records = defaultdict(list)
    micro = defaultdict(list)
    for path in sorted(source.rglob('*.json')):
        doc = json.loads(path.read_text())
        if not isinstance(doc, dict):
            continue
        if not doc.get('schema', '').startswith('t_mp_adaptive_scan/'):
            continue
        data = doc['data']
        count = data['structures']
        if count != data.get('structures_requested', count):
            continue
        gpu = doc.get('gpu') or {}
        vram = gpu.get('vram_id') or vram_id(gpu.get('total_gib'))
        execution_options = dict(doc.get('execution_options') or {})
        execution_options.setdefault('capacity_warmup', 3)
        signature = json.dumps([
            doc['config'], execution_options,
            data['dataset'], doc['model'], vram,
        ], sort_keys=True)
        anchor = hashlib.sha256(signature.encode()).hexdigest()[:12]
        for row in (doc.get('upper') or {}).get('rows', []):
            if row['ok'] and row['speedup'] and row['slots'] <= count:
                key = (vram, Path(doc['model']['path']).stem, data['atoms_per_struct'],
                       anchor, row['slots'], row['rows'])
                micro[key].append(row)
        for row in doc['runs']:
            mode = row['precision']
            if (not row['ok'] or row.get('error') or row['failed'] or not row['slots']
                    or row['slots'] > count or mode not in ('off', 'fp16')
                    or row.get('precision_active') != (mode == 'fp16')
                    or row['converged'] + row['max_steps_hit'] != count
                    or not row['run_s'] or not row['total_s']):
                continue
            key = (vram, Path(doc['model']['path']).stem, data['atoms_per_struct'],
                   anchor, row['kernel'], row['drain'], count, row['slots'], mode)
            records[key].append(row)
    return records, micro


def summarize(records):
    groups = defaultdict(lambda: defaultdict(dict))
    for key, rows in records.items():
        stats = {field: median(row[field] for row in rows) for field in
                 ('construct_s', 'run_s', 'total_s', 'converged')}
        stats['peak_gib'] = max(max(row.get('peak_construct_gib') or 0, row.get('peak_gib') or 0) for row in rows)
        stats['repeats'] = len(rows)
        groups[key[:-2]][key[-2]][key[-1]] = stats
    pairs, choices = [], []
    for key, grid in groups.items():
        meta = dict(zip(('vram', 'model', 'atoms', 'anchor', 'kernel', 'drain', 'count'), key))
        for slots, modes in sorted(grid.items()):
            if not {'off', 'fp16'} <= modes.keys():
                continue
            base, half = modes['off'], modes['fp16']
            pairs.append(dict(**meta, slots=slots, total_x=base['total_s']/half['total_s'],
                              run_x=base['run_s']/half['run_s'], net_s=base['total_s']-half['total_s'],
                              extra_construct_s=half['construct_s']-base['construct_s'],
                              saved_run_s=base['run_s']-half['run_s'],
                              **{f'{mode}_{field}': value for mode, stats in modes.items()
                                 for field, value in stats.items()}))
        def best(mode, minimum=0):
            return min((slot for slot, modes in grid.items() if mode in modes and modes[mode]['converged'] >= minimum),
                       key=lambda slot: (grid[slot][mode]['total_s'], slot), default=None)

        reference = best('off')
        if reference is None:
            continue
        base = grid[reference]['off']
        candidate = best('fp16', base['converged'] - .01 * meta['count'])
        half = grid[candidate]['fp16'] if candidate else None
        use_half = half is not None and half['total_s'] <= .95 * base['total_s']
        selected = half if use_half else base
        common = [stats['total_s'] for slot, modes in grid.items() if slot in (16, 32, 64, 128)
                  for stats in modes.values()]
        fastest = min(stats['total_s'] for modes in grid.values() for stats in modes.values())
        extended = any(slot > 128 for slot in grid)
        choices.append(dict(**meta, fp32_slots=reference, eligible_fp16_slots=candidate,
                            max_measured_slots=max(grid), common_best_s=min(common) if common else None,
                            all_best_s=fastest, expanded_x=min(common)/fastest if common and extended and
                            set(grid) >= {16, 32, 64, 128} and min(grid) >= 16 else None,
                            selected_slots=candidate if use_half else reference, precision='fp16' if use_half else 'off',
                            fp32_total_s=base['total_s'], selected_total_s=selected['total_s'],
                            total_x=base['total_s']/selected['total_s'], run_x=base['run_s']/selected['run_s'],
                            drop_pp=100*(base['converged']-selected['converged'])/meta['count']))
    return pairs, choices


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as output:
        if rows:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def crossings(rows, keys, size, gain):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[field] for field in keys)].append((row[size], row[gain]))
    return [dict(zip(keys, key)) | threshold(points) for key, points in groups.items()]


def plot(pairs, path, atoms, slots):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    groups = defaultdict(list)
    for row in pairs:
        if row['atoms'] == atoms and row['slots'] == slots:
            groups[(row['vram'], row['model'], row['anchor'], row['kernel'], row['drain'])].append(row)
    if not groups:
        raise SystemExit('No pairs for requested plot; specify --atoms and --slots')
    columns = min(4, len(groups))
    height = (len(groups)+columns-1)//columns
    figure, axes = plt.subplots(height, columns, figsize=(4.1*columns, 2.9*height+.8), squeeze=False, sharey=True)
    for axis in axes.flat:
        axis.set_visible(False)
    for axis, (key, rows) in zip(axes.flat, sorted(groups.items())):
        axis.set_visible(True)
        rows.sort(key=lambda row: row['count'])
        for shift, metric, color, label in [(-.19, 'total_x', '#006d77', 'Construct + run'), (.19, 'run_x', '#db8935', 'Run only')]:
            axis.bar([index+shift for index in range(len(rows))], [row[metric] for row in rows],
                     width=.38, color=color, label=label)
        axis.axhline(1, linestyle='--', color='#374151', linewidth=1)
        axis.set_xticks(range(len(rows)), [str(row['count']) for row in rows])
        axis.set_title(str(key[0]).replace('vram_', '').replace('gb', ' GiB')+'\n'+key[1], fontsize=10)
        axis.spines[['top','right']].set_visible(False)
    figure.legend(*axes[0,0].get_legend_handles_labels(), loc='upper center', ncol=2)
    figure.supylabel('Speedup vs FP32 (×)')
    figure.supxlabel(f'Structures per job · {atoms} atoms/structure · {slots} slots')
    figure.tight_layout(rect=(0, .03, 1, 1-.5/(2.9*height+.8)))
    figure.savefig(path)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(prog='t_mp_sweep.sh --report', description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--plot', type=Path)
    parser.add_argument('--atoms', type=int, default=64)
    parser.add_argument('--slots', type=int, default=32)
    args = parser.parse_args()
    records, micro = read(args.source)
    if not records and not micro:
        parser.error('No valid measurements')
    pairs, choices = summarize(records)
    fixed = []
    for (vram, model, atoms, anchor, slots, rows), values in micro.items():
        metrics = {field: median(value[field] for value in values) for field in
                   ('fp32_ms', 'fp16_ms', 'speedup', 'force_rms_eVA', 'stress_max_eV_A3', 'rms_mev_per_atom')}
        fixed.append(dict(vram=vram, model=model, atoms=atoms, anchor=anchor, slots=slots, rows=rows,
                          gain=metrics['speedup']-1, repeats=len(values), **metrics))
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out/'pairs.csv', pairs)
    write_csv(args.out/'choices.csv', choices)
    write_csv(args.out/'micro.csv', fixed)
    write_csv(args.out/'queue_thresholds.csv', crossings(pairs, ['vram','model','atoms','anchor','kernel','drain','slots'], 'count', 'net_s'))
    write_csv(args.out/'micro_thresholds.csv', crossings(fixed, ['vram','model','atoms','anchor'], 'rows', 'gain'))
    print(f'{len(pairs)} pairs, {len(choices)} choices, {len(fixed)} micro points')
    if args.plot:
        plot(pairs, args.plot, args.atoms, args.slots)


if __name__ == '__main__':
    main()
PYREPORT
fi
if [ -z "${REPO_ROOT:-}" ]; then
  find_repo_root() {
    local candidate="$1" parent
    for _ in 1 2 3 4 5 6 7 8; do
      if [ -d "$candidate/fastmd" ]; then
        printf '%s\n' "$candidate"
        return 0
      fi
      parent="$(dirname "$candidate")"
      [ "$parent" = "$candidate" ] && break
      candidate="$parent"
    done
    return 1
  }
  REPO_ROOT="$(find_repo_root "$SCRIPT_DIR" || dirname "$SCRIPT_DIR")"
fi
if [ -n "${FASTMD_DATA_ROOT:-${DATA_ROOT:-}}" ]; then
  DATA_ROOT="${FASTMD_DATA_ROOT:-${DATA_ROOT}}"
elif [ -d "/root/files/data/mptrj/data" ]; then
  DATA_ROOT="/root/files/data"
elif [ -d "$REPO_ROOT/mptrj/data" ]; then
  DATA_ROOT="$REPO_ROOT"
else
  DATA_ROOT="/root/files/data"
fi
# 万一给的是相对写法，这里再兜底成绝对路径
case "$SCRIPT_DIR" in /*) ;; *) SCRIPT_DIR="$(cd "$SCRIPT_DIR" && pwd)" ;; esac
case "$REPO_ROOT" in /*) ;; *) REPO_ROOT="$(cd "$REPO_ROOT" && pwd)" ;; esac
# 合并模式只读 $OUT_DIR 里的 JSON，用不到仓库根，所以不强行 cd（没这个目录的机器上也能合并）
if [ -z "${MERGE_ONLY:-}" ]; then
  cd "$REPO_ROOT" || { echo "无法进入仓库根 $REPO_ROOT" >&2; exit 1; }
fi

# ============================ 2) 要扫的网格 ================================
# 每结构原子数。小数据（7）与大数据（64/128）各跑一遍，覆盖混合精度拐点两侧。
ATOMS_LIST="${ATOMS_LIST:-[ 7, 64, 128 ]}"
# 结构数。决定「全量槽位」上限，也决定窗口数 / 构造占比的权衡。
STRUCTURES_LIST="${STRUCTURES_LIST:-[ 128, 512, 1024 ]}"

# =============== 3) 模型检查点（跨设备 / 跨模型只改这里） ====================
# MODEL 是默认家族；列表里每一项可写成 "路径" 或 "家族:路径"。
MODEL="${MODEL:-mace}"
MODEL_PATH="${MODEL_PATH:-$DATA_ROOT/pretrained/mace/mace-small.model}"
MODEL_PATHS="${MODEL_PATHS:-[ $MODEL_PATH ]}"

# ======================= 4) 数据集（可换、可多分片） ========================
# 多个分片会用同一次 --dataset 交给 t_mp.py（合并成一个语料）。
# 换了数据集，t_mp.py 会按数据集指纹重新扫描结构（不会误用旧缓存）。
# 默认取 3 个分片：有效去重供给（7/64/128 原子）为 1184/1627/134，
# 覆盖默认 128/512/1024 网格中可达到的数据规模；仍可用 DATASETS=... 覆盖。
DATASETS="${DATASETS:-${DATASET:-[ $DATA_ROOT/mptrj/data/test-00000-of-00001.parquet,
  $DATA_ROOT/mptrj/data/train-00004-of-00008.parquet,
  $DATA_ROOT/mptrj/data/train-00005-of-00008.parquet ]}}"

# ====================== 5) 传给 t_mp.py 的固定参数 =========================
SLOTS="${SLOTS:-auto}"                  # auto = 自适应候选槽位（推荐）；也可写 8,16,32,64,128
PRECISION="${PRECISION:-off,fp16}"       # off 必须放第一个（墙钟/净算力比的基线）
# 为什么默认只有 off,fp16：
#   * fp32 —— 与 off 走同一条分支（chosen="fp32"、installed=false），逐位相同，纯白跑一遍；
#   * auto —— 现在会按引擎确定的真实 union 行数做阈值判决，但在 2000 行以下必然落 FP32，不能
#     直接形成 off↔fp16 配对；需要验证库的自动策略时再显式加 PRECISION="off,fp16,auto"。
# 想多要一份 8 位指数、同后端同速的对照：PRECISION="off,fp16,bf16"（+50% 时间）。
DRAIN="${DRAIN:-on}"                     # on | off | both
MAX_STEPS="${MAX_STEPS:-500}"
FMAX="${FMAX:-0.05}"
STEPS_PER_LAUNCH="${STEPS_PER_LAUNCH:-}"  # 留空 = 用 t_mp.py 默认
UNION_ROWS="${UNION_ROWS:-}"              # 留空 = 引擎自定
MEMORY_PROBE="${MEMORY_PROBE:-on}"        # on=构造期显存拟合；off=搜索时跳过（真实 OOM 回退确定上限）
EXTRA="${EXTRA:-}"                       # 想再透传别的参数（如 --no-micro / --quick）填这里

PYTHON="${PYTHON:-python}"
SCRIPT="$SCRIPT_DIR/t_mp.py"
# 可选：给本次扫描加个前缀（例如主机名），避免多台机器的 JSON 混在一个目录时同名覆盖
RUN_TAG="${RUN_TAG:-$(hostname 2>/dev/null || echo host)}"
if [ -n "${MERGE_ONLY:-}" ]; then
  OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/../results/published}"
else
  OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/../results/grid_runs/$RUN_TAG}"
fi

# ============================ 6) 小工具函数 ================================
# 列表解析：把 "[ a, b ]" / "a b" / 多行 统一拆成「一行一项」交给 mapfile。
list_of() {
  local raw="$1"
  raw="${raw#"${raw%%[![:space:]]*}"}"    # 去掉首部空白
  case "$raw" in "["*) raw="${raw#\[}" ;; esac
  case "$raw" in *"]") raw="${raw%\]}" ;; esac
  raw="${raw//,/ }"                        # 逗号 → 分隔符
  raw="${raw//$'\n'/ }"                    # 换行 → 分隔符
  local item
  for item in $raw; do printf '%s\n' "$item"; done
}

abspath_of() {                          # $1 → 绝对路径（相对路径按几种常见布局依次尝试）
  local p="$1" cand
  case "$p" in "~/"*) p="$HOME/${p#\~/}" ;; esac
  case "$p" in /*) printf '%s\n' "$p"; return 0 ;; esac
  p="${p#./}"
  for cand in "$REPO_ROOT/$p" "$REPO_ROOT/data/$p" "$(dirname "$REPO_ROOT")/$p"; do
    if [ -e "$cand" ]; then printf '%s\n' "$cand"; return 0; fi
  done
  printf '%s\n' "$REPO_ROOT/$p"          # 都不存在：返回主候选，让后面的报错信息指对地方
}

stem_of() {                             # $1 → 适合进文件名的短标签
  local base
  base="$(basename "$1")"
  base="${base%.*}"
  printf '%s' "$base" | tr -c 'A-Za-z0-9._-' '_'
}

mkdir -p "$OUT_DIR" || { echo "无法创建结果目录 $OUT_DIR" >&2; exit 1; }
OUT_DIR="$(cd "$OUT_DIR" && pwd)"
SUMMARY_OUT="${SUMMARY_OUT:-$OUT_DIR/sweep_summary.json}"

# ========================= 7) 解析列表 + 预检路径 ===========================
mapfile -t ATOMS    < <(list_of "$ATOMS_LIST")
# 从大到小跑：共享结构缓存先取最大集合，后续较小的 structures 直接截取前 N，避免反复扫描 parquet。
mapfile -t STRUCTS  < <(list_of "$STRUCTURES_LIST" | sort -nr)
mapfile -t RAW_MODELS < <(list_of "$MODEL_PATHS")
mapfile -t RAW_DATA   < <(list_of "$DATASETS")

if [ "${#ATOMS[@]}" -eq 0 ]; then
  echo "ATOMS_LIST 为空：请给至少一个每结构原子数，如 ATOMS_LIST=\"[ 7, 64 ]\"" >&2; exit 1
fi
if [ "${#STRUCTS[@]}" -eq 0 ]; then
  echo "STRUCTURES_LIST 为空：请给至少一个结构数，如 STRUCTURES_LIST=\"[ 128, 512 ]\"" >&2; exit 1
fi
if [ "${#RAW_MODELS[@]}" -eq 0 ]; then
  echo "MODEL_PATHS 为空：请给至少一个模型检查点路径，如 MODEL_PATHS=\"[ /abs/mace-small.model ]\"" >&2; exit 1
fi
if [ "${#RAW_DATA[@]}" -eq 0 ]; then
  echo "DATASETS 为空：请给至少一个 parquet 路径，如 DATASETS=\"[ /abs/xxx.parquet ]\"" >&2; exit 1
fi

MODEL_FAMILIES=(); MODEL_FILES=(); MODEL_TAGS=()
for spec in "${RAW_MODELS[@]}"; do
  family="$MODEL"; path="$spec"
  case "$spec" in
    *:*)                              # "家族:路径"
      prefix="${spec%%:*}"; rest="${spec#*:}"
      case "$prefix" in
        */*|*.*) ;;                   # 形如 a/b 或 a.b → 其实是路径，不是家族
        *) family="$prefix"; path="$rest" ;;
      esac
      ;;
  esac
  abs="$(abspath_of "$path")"
  # MERGE_ONLY：本机只做合并、不会启动 t_mp.py，所以不要求模型检查点在本机存在
  if [ -z "${MERGE_ONLY:-}" ] && [ ! -f "$abs" ]; then
    echo "模型检查点不存在：$abs" >&2
    echo "  （原始写法：$spec；相对路径以仓库根 $REPO_ROOT 为基准）" >&2
    exit 1
  fi
  MODEL_FAMILIES+=("$family"); MODEL_FILES+=("$abs"); MODEL_TAGS+=("$(stem_of "$abs")")
done

DATA_FILES=()
for spec in "${RAW_DATA[@]}"; do
  abs="$(abspath_of "$spec")"
  # 同上：MERGE_ONLY 时数据集也不必在本机
  if [ -z "${MERGE_ONLY:-}" ] && [ ! -f "$abs" ]; then
    echo "数据集分片不存在：$abs" >&2
    echo "  （原始写法：$spec；相对路径以仓库根 $REPO_ROOT 为基准）" >&2
    exit 1
  fi
  DATA_FILES+=("$abs")
done
DATA_TAG="$(stem_of "${DATA_FILES[0]}")"
if [ "${#DATA_FILES[@]}" -gt 1 ]; then DATA_TAG="${DATA_TAG}+$(( ${#DATA_FILES[@]} - 1 ))"; fi

if [ -n "${MERGE_ONLY:-}" ]; then
  GPU_HINT="（仅合并已有 JSON，不查询 GPU）"
else
  # timeout：某些主机（驱动刚崩 / 卡被别人占死）nvidia-smi 会一直挂住，别让一句提示卡住整轮扫描
  GPU_HINT="$(timeout 5 nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -n 1 || true)"
  if [ -z "$GPU_HINT" ]; then GPU_HINT="（nvidia-smi 不可用，GPU 信息由 t_mp.py 自己写进 JSON）"; fi
fi

echo "======================================================================"
MODE_TAG=""; if [ -n "${MERGE_ONLY:-}" ]; then MODE_TAG=" [仅合并：不跑 t_mp.py]"; fi
echo "[网格扫描]${MODE_TAG} atoms-per-struct = ${ATOMS[*]}"
echo "           structures        = ${STRUCTS[*]}"
if [ -n "${MERGE_ONLY:-}" ]; then
  # 合并模式：模型/数据集与结果无关（也不保证在本机存在），别把它们打进横幅造成误会
  echo "           模型与数据集：合并模式不检查（只读结果目录里的 JSON）"
else
  echo "           模型检查点（${#MODEL_FILES[@]} 个）："
  for i in "${!MODEL_FILES[@]}"; do
    echo "             [$((i + 1))] ${MODEL_FAMILIES[$i]}  ${MODEL_FILES[$i]}"
  done
  echo "           数据集（${#DATA_FILES[@]} 个分片）："
  for f in "${DATA_FILES[@]}"; do echo "             $f"; done
fi
if [ -n "${MERGE_ONLY:-}" ]; then
  echo "           扫描参数：仅合并不适用（真实参数以各 JSON 的 config/anchors 为准）"
else
  echo "           slots=$SLOTS precision=$PRECISION drain=$DRAIN memory-probe=$MEMORY_PROBE max-steps=$MAX_STEPS fmax=$FMAX"
fi
echo "           脚本目录 = $SCRIPT_DIR"
echo "           仓库根   = $REPO_ROOT"
echo "           结果目录 = $OUT_DIR   （标签 $RUN_TAG / 数据 $DATA_TAG）"
echo "           GPU = $GPU_HINT"
echo "======================================================================"

TOTAL=0; OK=0; FAIL=0

# 只合并、不重跑：把几台机器产出的 JSON 拷进同一个 OUT_DIR 后，
#   MERGE_ONLY=1 bash /root/files/fastMD/t_mp_sweep.sh
if [ -z "${MERGE_ONLY:-}" ]; then

for mi in "${!MODEL_FILES[@]}"; do
  model_family="${MODEL_FAMILIES[$mi]}"
  model_file="${MODEL_FILES[$mi]}"
  model_tag="${RUN_TAG}__${MODEL_TAGS[$mi]}__${DATA_TAG}"

  for atoms in "${ATOMS[@]}"; do
    for structures in "${STRUCTS[@]}"; do
      TOTAL=$((TOTAL + 1))
      out="$OUT_DIR/${model_tag}__a${atoms}_s${structures}.json"
      log="$OUT_DIR/${model_tag}__a${atoms}_s${structures}.log"
      echo ""
      echo "----------------------------------------------------------------------"
      echo "[组合 $TOTAL] model=$model_family  $(basename "$model_file")"
      echo "             atoms-per-struct=$atoms  structures=$structures"
      echo "  JSON → $out"
      echo "  日志 → $log"
      echo "----------------------------------------------------------------------"

      # 可选项只在给了值时才追加，保持命令可读（用 if 而不是 `[ ] &&`：后者在 set -e 下会误退出）
      OPTIONAL=()
      if [ -n "$STEPS_PER_LAUNCH" ]; then OPTIONAL+=(--steps-per-launch "$STEPS_PER_LAUNCH"); fi
      if [ -n "$UNION_ROWS" ]; then OPTIONAL+=(--union-rows "$UNION_ROWS"); fi
      case "$MEMORY_PROBE" in
        off|false|0) OPTIONAL+=(--no-memory-probe) ;;
        on|true|1) ;;
        *) echo "[错误] MEMORY_PROBE=$MEMORY_PROBE，应为 on/off" >&2; exit 1 ;;
      esac

      # 注意：--dataset 是 nargs="*"，后面必须紧跟别的 --option（这里是 --atoms-per-struct），
      # 否则会把它后面的值也吞进去。PIPESTATUS 取 python 自己的退出码，不受 tee 影响。
      "$PYTHON" -u "$SCRIPT" \
          --model "$model_family" --model-path "$model_file" \
          --dataset "${DATA_FILES[@]}" \
          --atoms-per-struct "$atoms" --structures "$structures" \
          --slots "$SLOTS" --precision "$PRECISION" --drain "$DRAIN" \
          --max-steps "$MAX_STEPS" --fmax "$FMAX" \
          ${OPTIONAL[@]+"${OPTIONAL[@]}"} \
          --out "$out" $EXTRA 2>&1 | tee "$log"
      code=${PIPESTATUS[0]}

      if [ "$code" -eq 0 ]; then
        OK=$((OK + 1))
        echo "[组合 $TOTAL] 完成 (退出码 0)"
      else
        FAIL=$((FAIL + 1))
        echo "[组合 $TOTAL] 失败 (退出码 $code)，继续下一个组合"
      fi
    done
  done
done

echo ""
echo "======================================================================"
echo "[扫描结束] 共 $TOTAL 个组合 | 成功 $OK | 失败 $FAIL"
echo "======================================================================"

else
  echo ""
  echo "[仅合并] MERGE_ONLY=1：跳过扫描，只把 $OUT_DIR 里已有的 JSON 合成表"
fi

# ------------------------------- 合并成一张表 ---------------------------------
"$PYTHON" - "$OUT_DIR" "$SUMMARY_OUT" <<'PYEOF'
import glob, json, os, sys

VRAM_TIERS = ((85.0, 96), (56.0, 64), (40.0, 48), (20.0, 24), (0.0, 11))


def vram_info(gib):
    try:
        value = float(gib)
    except (TypeError, ValueError):
        return None, None
    for lower, nominal in VRAM_TIERS:
        if value >= lower:
            return f"vram_{nominal}gb", nominal
    return None, None


out_dir = sys.argv[1]
summary_path = sys.argv[2]
os.makedirs(os.path.dirname(os.path.abspath(summary_path)), exist_ok=True)
rows = []
for path in sorted(glob.glob(os.path.join(out_dir, "**", "*.json"), recursive=True)):
    try:
        with open(path, encoding="utf-8") as fh:
            d = json.load(fh)
    except Exception as exc:
        print(f"  !! 读不了 {path}：{exc}")
        continue
    # 合并目录下可能同时放着 sweep_summary、查找表或其他 JSON；只读 t_mp.py 的原始结果。
    if not str(d.get("schema", "")).startswith("t_mp_adaptive_scan/"):
        continue
    data = d.get("data") or {}
    model = d.get("model") or {}
    opt = d.get("optimal") or {}
    mp = d.get("mixed_precision") or {}
    cfg = d.get("config") or {}
    runs = d.get("runs") or []

    # 主口径是端到端时延 construct + run。旧 JSON 的 optimal 是按 run 选的，因此这里不
    # 盲信 optimal，而是从完整 runs[] 重新选取；同时保留 run 最优配置作为稳态分解。
    def valid_run(run):
        # A 0%-converged run can still have a finite wall time (e.g. an unstable kernel
        # marked every structure failed).  Such rows are diagnostics, never candidates.
        if run.get("ok") is False or run.get("error"):
            return False
        if int(run.get("failed") or 0) > 0:
            return False
        if run.get("converged") is not None and run.get("max_steps_hit") is not None:
            if int(run.get("converged") or 0) + int(run.get("max_steps_hit") or 0) <= 0:
                return False
        return run.get("total_s") is not None and run.get("per_structure_ms") is not None

    valid_runs = [run for run in runs if valid_run(run)]
    e2e_best = min(valid_runs, key=lambda run: run["per_structure_ms"]) if valid_runs else None
    run_best = min(valid_runs, key=lambda run: run["run_s"]) if valid_runs else None
    if e2e_best is not None:
        threshold_total = e2e_best["total_s"] * 1.05
        plateau = sorted({
            run.get("slots") for run in valid_runs
            if run.get("precision") == e2e_best.get("precision")
            and run.get("drain") == e2e_best.get("drain")
            and run.get("total_s") is not None
            and run["total_s"] <= threshold_total
        }, key=lambda slot: (slot is None, slot if slot is not None else -1))
    else:
        plateau = opt.get("plateau_slots_within_pct") or []

    # 从原始配对点重新推导“FP16 何时开始获胜”的观测上下界。旧版 JSON 把最小获胜点直接
    # 命名为 measured_inflection_rows，容易让人误以为精确找到了连续阈值；这里保留旧字段
    # 兼容，但用明确的 wins_from / loses_up_to / threshold_status 表达证据强度。
    pairs = {}
    for run in valid_runs:
        pairs.setdefault((run.get("slots"), run.get("drain")), {})[run.get("precision")] = run
    observed = []
    for group in pairs.values():
        off, half = group.get("off"), group.get("fp16")
        if not off or not half:
            continue
        active = half.get("precision_active")
        if active is False:       # 新 JSON：显式 fp16 没装上，不能当成低精度测点
            continue
        if active is None and "precision_active" in half:
            continue
        pair_rows = off.get("rows_per_union")
        if pair_rows is None or pair_rows != half.get("rows_per_union"):
            continue
        try:
            unit = float(off["us_per_row"]) / float(half["us_per_row"])
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            continue
        observed.append((float(pair_rows), unit))
    winning_rows = [rows for rows, unit in observed if unit > 1.0]
    losing_rows = [rows for rows, unit in observed if unit <= 1.0]
    wins_from = min(winning_rows) if winning_rows else None
    loses_up_to = max(losing_rows) if losing_rows else None
    if winning_rows and losing_rows:
        status = "bracketed" if loses_up_to < wins_from else "non_monotonic"
    elif winning_rows:
        status = "upper_bound_only"
    elif losing_rows:
        status = "lower_bound_only"
    else:
        status = "no_pairs"

    gpu_info = d.get("gpu") or {}
    vram, vram_gib = vram_info(gpu_info.get("vram_tier_gib") or gpu_info.get("total_gib"))
    vram = gpu_info.get("vram_id") or vram
    rows.append({
        # ---- 查找表主键（用户能给的四个维度）----
        "vram": vram,
        "vram_gib": vram_gib,
        "gpu_names": [gpu_info.get("name")],
        "gpu_gib_measured": gpu_info.get("total_gib"),
        "model_family": model.get("family"),
        "model_path": model.get("path"),
        "atoms_per_struct": data.get("atoms_per_struct"),
        "structures": data.get("structures"),
        # --structures 的**请求值**：> structures 说明该尺寸的 mp_id 不够，槽位被静默钳下来了
        "structures_requested": data.get("structures_requested"),
        "dataset_files": data.get("dataset"),
        # ---- 值：端到端最优配置（construct + run）----
        "best_slots": e2e_best.get("slots") if e2e_best else opt.get("slots"),
        "best_precision": e2e_best.get("precision") if e2e_best else opt.get("precision"),
        "best_effective_precision": (
            e2e_best.get("precision_chosen") if e2e_best else opt.get("effective_precision")
        ),
        "best_precision_active": (
            e2e_best.get("precision_active") if e2e_best else opt.get("precision_active")
        ),
        "best_drain": e2e_best.get("drain") if e2e_best else opt.get("drain"),
        "construct_s": e2e_best.get("construct_s") if e2e_best else None,
        "capture_s": e2e_best.get("capture_s") if e2e_best else None,
        "run_s": e2e_best.get("run_s") if e2e_best else opt.get("run_s"),
        "total_s": e2e_best.get("total_s") if e2e_best else opt.get("total_s"),
        "per_structure_ms": (
            e2e_best.get("per_structure_ms") if e2e_best else opt.get("per_structure_ms")
        ),
        "rows_per_union": e2e_best.get("rows_per_union") if e2e_best else opt.get("rows_per_union"),
        "peak_gib": e2e_best.get("peak_gib") if e2e_best else opt.get("peak_gib"),
        "plateau_slots_within_pct": plateau,
        # 稳态 run 最优，不包含构造时间；只用于分解“收益来自哪里”，不作为本表主配置。
        "fastest_run_slots": run_best.get("slots") if run_best else None,
        "fastest_run_precision": run_best.get("precision") if run_best else None,
        "fastest_run_s": run_best.get("run_s") if run_best else None,
        "fastest_run_total_s": run_best.get("total_s") if run_best else None,
        # ---- 本行自己的观测阈值上下界（不是 2000 那个假设）与 fp16 加速比 ----
        "threshold_status": status,
        "fp16_wins_from_rows": wins_from,
        "fp16_loses_up_to_rows": loses_up_to,
        # 兼容旧字段：它就是最小获胜测点，不代表已经精确定位连续阈值
        "measured_inflection_rows": wins_from,
        "best_net_speedup": mp.get("best_net_speedup"),
        "best_wallclock_speedup": mp.get("best_wallclock_speedup"),
        "assumed_min_union_rows": mp.get("assumed_min_union_rows"),
        # ---- 跨机可比性锚点：这些值不一致的 JSON 不能放进同一张表 ----
        "max_steps": cfg.get("max_steps", data.get("max_steps")),
        "fmax": cfg.get("fmax", data.get("fmax")),
        "perturb": cfg.get("perturb"),
        "seed": cfg.get("seed"),
        "steps_per_launch": cfg.get("steps_per_launch"),
        "union_rows": cfg.get("union_rows"),
        "cell_filter": cfg.get("cell_filter"),
        "execution": cfg.get("execution"),
        "profile": cfg.get("profile"),
        "drains": cfg.get("drains"),
        # 构造期「批量契约自检」是否打开：只影响「构造/端到端」两列，不影响 run 时延。
        # 老 JSON 无此键 → 记录为未知（None），不能猜测成 True 或 False。
        "self_check": cfg.get("self_check"),
        "measure_memory": cfg.get("measure_memory"),
        "self_check_evidence": cfg.get("self_check_evidence"),
        "validate_queued": cfg.get("validate_queued"),
        "capacity_warmup": (d.get("execution_options") or {}).get("capacity_warmup", 3),
        # 整行一条结果都没有（通常是构造期的批量契约自检把所有配置都拒了）：这一行在表里是空的
        "row_error": (d.get("row_error") or (
            f"{len(runs) - len(valid_runs)}/{len(runs)} runs invalid (failed/error)"
            if runs and not valid_runs else None
        )),
        "runs_total": len(runs),
        "runs_valid": len(valid_runs),
        # 直接调 systems_self_check 记下的批量契约证据（只记录、不抛错）：None = 这份 JSON 没量到
        "self_check_passed": (((d.get("self_check") or {}).get("result") or {}).get("passed")),
        "self_check_failed": (((d.get("self_check") or {}).get("result") or {}).get("failed")),
        "source": os.path.basename(path),
    })

# 同一格（vram + model + atoms + structures）被多份 JSON 覆盖：重跑换了主机名（RUN_TAG 参与文件名）就会这样，
# 表里于是出现重复行。这里只统计 + 告警，不自动删 —— 猜错删错比多一行糟。
by_cell = {}
for r in rows:
    by_cell.setdefault((r["vram"], r["model_path"], r["atoms_per_struct"], r["structures"]), []).append(r)
duplicated = {key: items for key, items in by_cell.items() if len(items) > 1}

keys = ("vram", "vram_gib", "model_family", "model_path", "atoms_per_struct", "structures")
rows.sort(key=lambda r: (str(r["vram"]), str(r["model_path"]),
                         r["atoms_per_struct"] is None, r["atoms_per_struct"] or 0,
                         r["structures"] or 0))


def cell(value):
    return "-" if value is None else str(value)


print(f"\n[读入] {out_dir} 下（递归）{len(rows)} 份 JSON（每份 = 一次 t_mp.py 的产出；"
      f"同一格有多份时各占一行，见下面的重复告警）")
print("[查找表] 每个 (显存档位 × 模型 × 每结构原子数 × 单批结构数) 的端到端最优配置（construct + run）：")
print(f"  {'vram':>12} {'gib':>5} {'family':>7} {'model':>22} {'atoms':>5} {'structs':>7} "
      f"{'slots':>6} {'prec':>5} {'drain':>5} {'constr':>7} {'total_s':>8} {'run_s':>7} {'ms/str':>8} "
      f"{'rows/u':>7} {'peakG':>6} {'输至/赢自':>13} {'净/墙':>11}")
for r in rows:
    model = os.path.basename(str(r["model_path"] or "?"))
    speed = (f"{cell(r['best_net_speedup'])}/{cell(r['best_wallclock_speedup'])}")
    bounds = f"{cell(r['fp16_loses_up_to_rows'])}/{cell(r['fp16_wins_from_rows'])}"
    print(f"  {str(r['vram'] or '?'):>12} {cell(r['vram_gib']):>5} {cell(r['model_family']):>7} "
          f"{model:>22} {cell(r['atoms_per_struct']):>5} {cell(r['structures']):>7} "
          f"{cell(r['best_slots']):>6} {cell(r['best_precision']):>5} {cell(r['best_drain']):>5} "
          f"{cell(r['construct_s']):>7} {cell(r['total_s']):>8} {cell(r['run_s']):>7} {cell(r['per_structure_ms']):>8} "
          f"{cell(r['rows_per_union']):>7} {cell(r['peak_gib']):>6} "
          f"{bounds:>13} {speed:>11}")

if duplicated:
    print(f"\n  !! 重复单元格：{len(duplicated)} 组按实际 (vram, model, atoms, structures) "
          "完全相同但保留了多份 JSON；重跑值会混在表里，请先按 source 判断是否复现：")
    for key, items in duplicated.items():
        print(f"     {key} ← {', '.join(item['source'] for item in items)}")

status_counts = {}
for r in rows:
    status_counts[r["threshold_status"]] = status_counts.get(r["threshold_status"], 0) + 1
if status_counts:
    print("\n  [阈值证据] " + " | ".join(f"{k}={v}" for k, v in sorted(status_counts.items())))
    if status_counts.get("upper_bound_only"):
        print("  !! 仅 upper_bound_only 的行没有测到失败侧：最小获胜行只能作为阈值上界，不能称作精确拐点。")

# 钳位 / 整行失败提示：这两种行不能当成「结论」用
clamped = [r for r in rows
           if r.get("structures_requested") and r["structures"] is not None
           and r["structures"] < r["structures_requested"]]
if clamped:
    print("\n  !! 供给不足：这些格子的槽位被钳到数据里实际存在的 mp_id 数（改 --structures 也救不回来）：")
    for r in clamped:
        print(f"     {os.path.basename(str(r['model_path'] or '?'))} atoms={cell(r['atoms_per_struct'])} "
              f"要 {r['structures_requested']} 个 → 只找到 {r['structures']} 个"
              f"（该尺寸的供给上限，别拿这一行和更大的 structures 比较）")
failed_rows = [r for r in rows if r.get("row_error")]
if failed_rows:
    print("\n  !! 整行没有有效结果（该行配置全部失败或未完成；原始错误如下）：")
    for r in failed_rows:
        print(f"     {r['source']}  ←  {str(r['row_error'])[:100]}")
# 直接调 systems_self_check 记的那条证据：未过**不影响本行任何数据**，只是把这个事实列出来
rejected = [r for r in rows if r["self_check_passed"] is False]
if rejected:
    print("\n  !! 批量契约自检（t_mp.py 里直接调 systems_self_check，只记录、不抛错）未过 —— "
          "这些行的数据照常可用：")
    for r in rejected:
        print(f"     {r['source']}  ←  未过项 {r['self_check_failed'] or '?'}"
              f"（该份 JSON 的 self_check.result 里有差值与容差）")
elif any(r["self_check_passed"] is True for r in rows):
    print("\n  [批量契约自检] 直接调用那条：本批 JSON 里有记录的行全部通过 "
          "(union 求值 == 各自单独求值)。")

# 可比性检查：同一个 (atoms, structures) 上若锚点不一，说明这些行**不是同一台/同一套参数**测的，不能横比
ANCHORS = ("max_steps", "fmax", "cell_filter", "execution", "profile", "perturb", "seed",
           "steps_per_launch", "union_rows", "drains", "self_check", "measure_memory",
           "self_check_evidence", "validate_queued", "capacity_warmup")
groups_anchor = {}
for r in rows:
    signature = tuple(tuple(r[a]) if isinstance(r[a], list) else r[a] for a in ANCHORS)
    groups_anchor.setdefault(signature, []).append(r["source"])
print("")
if len(groups_anchor) > 1:
    print("  !! 不可比：这批 JSON 的锚点不一致（同一张表只应含相同锚点的结果，请分开存目录）")
    for sig, sources in groups_anchor.items():
        print("     " + " ".join(f"{a}={cell(v)}" for a, v in zip(ANCHORS, sig))
              + f"  ← {len(sources)} 份（如 {sources[0]}）")
else:
    only = next(iter(groups_anchor), None)
    if only is not None:
        print("[可比性] 所有 JSON 锚点一致："
              + " ".join(f"{a}={cell(v)}" for a, v in zip(ANCHORS, only)))

with open(summary_path, "w", encoding="utf-8") as fh:
    json.dump({"schema": "t_mp_sweep_summary/v3",
               "selection_criterion": "end_to_end",
               # 查找表本体：主键 = vram + vram_gib + model_family + model_path + atoms + structures
               "lookup_keys": list(keys),
               "rows": rows,
               "comparable": len(groups_anchor) <= 1,
               "anchors": sorted(groups_anchor, key=lambda sig: tuple(repr(value) for value in sig)),
               "duplicate_cells": [
                   {"lookup": list(key), "sources": [item["source"] for item in items]}
                   for key, items in sorted(duplicated.items(), key=lambda item: str(item[0]))
               ]},
              fh, ensure_ascii=False, indent=2)
print(f"\n[合并 JSON] 已写入 {summary_path}")
PYEOF
