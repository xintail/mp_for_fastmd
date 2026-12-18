#!/usr/bin/env bash
# =============================================================================
# 云上精简搜索：按端到端时延（construct + run）搜索 slots × mixed precision。
#
# 默认 FAST=1（探索阶段）使用：
#   * 每结构原子数完全相同、固定结构的受控负载；
#   * 显式 slots（不触发吞吐规划器）；
#   * drain=off（跳过只用于排空定价的吞吐探针）；
#   * --no-memory-probe（跳过构造期多次 eager/capture 显存拟合，真实 OOM 仍会回退）；
#   * --no-micro、--no-selfcheck、--accuracy-slots none（先只做性能搜索）。
#
# 最终候选设 FAST=0 复测：恢复默认构造、drain=on、micro 与独立 self-check。
#
# 用法（文件名位于 mytest/mp_search/ 下；也可整目录拷到云上 fastMD 旁运行）：
#   PYTHON=/path/to/python bash mytest/mp_search/t_mp_search.sh
#
# 常用覆盖：
#   MODEL_PATH=/root/files/data/pretrained/mace/mace-small.model \
#   WORKLOADS='7:128:37,73,128
#              64:128:4,8,32,128
#              64:512:8,16,32,64,128
#              128:128:2,4,16,64' \
#   bash mytest/mp_search/t_mp_search.sh
#
#   FAST=0 REPEAT=3 WORKLOADS='64:512:32' bash mytest/mp_search/t_mp_search.sh
#
# 多个 MACE 检查点（路径列表用空格/逗号分隔）：
#   MODEL=mace MODEL_PATHS="[
#     /root/files/data/pretrained/mace/mace-small.model,
#     /root/files/data/pretrained/mace/mace-medium.model,
#     /root/files/data/pretrained/mace/mace-large.model
#   ]" bash mytest/mp_search/t_mp_search.sh
#
# 多 GPU 主机分别运行后，把各自的 OUT_DIR 合并，或设 MERGE_ONLY=1 只汇总。
# =============================================================================

if [ -z "${BASH_VERSION:-}" ]; then
  exec bash "$0" "$@"
fi
set -u

SCRIPT_DIR="${SCRIPT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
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
T_MP="${T_MP:-$SCRIPT_DIR/t_mp.py}"
SWEEP="${SWEEP:-$SCRIPT_DIR/t_mp_sweep.sh}"
PYTHON="${PYTHON:-python}"
RUN_TAG="${RUN_TAG:-$(hostname 2>/dev/null || echo host)}"

MODEL="${MODEL:-mace}"
MODEL_PATH="${MODEL_PATH:-$DATA_ROOT/pretrained/mace/mace-small.model}"
MODEL_PATHS="${MODEL_PATHS:-[ $MODEL_PATH ]}"
PRECISION="${PRECISION:-off,fp16}"
MAX_STEPS="${MAX_STEPS:-500}"
FMAX="${FMAX:-0.05}"
STEPS_PER_LAUNCH="${STEPS_PER_LAUNCH:-5}"
WARMUP="${WARMUP:-3}"
REPEAT="${REPEAT:-1}"
FAST="${FAST:-1}"

GRID=""
if [ "$#" -gt 0 ]; then
  if [[ "$1" != --grid || $# -lt 2 || $# -gt 3 || ( $# -eq 3 && "$3" != --execute ) ]]; then
    echo '用法：t_mp_search.sh --grid auto|11|24|48|64|96 [--execute]' >&2
    exit 2
  fi
  GRID="$2"
  if [ "$GRID" = auto ]; then
    GRID="$("$PYTHON" -c 'import torch; size=torch.cuda.get_device_properties(0).total_memory/2**30; print(next(tier for minimum,tier in [(85,96),(56,64),(40,48),(20,24),(0,11)] if size>=minimum))')" || exit 1
  fi
  case "$GRID" in
    11) extra='' ;;
    24) extra=',256' ;;
    48) extra=',256,512' ;;
    64) extra=',256,512,768' ;;
    96) extra=',256,512,768,1024' ;;
    *) echo '显存档位应为 auto/11/24/48/64/96' >&2; exit 2 ;;
  esac
  if [ "${3:-}" != --execute ]; then DRY_RUN=1; fi
  large="16,32,64,128$extra"
  WORKLOADS="${WORKLOADS:-64:128:4,8,12,16,24,32,40,48,64
64:256:32
64:384:32
64:512:${large%%,768*}
64:768:32
64:1024:$large}"
  OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/../results/runs/grid/${RUN_TAG}_${GRID}_${FAST}}"
  echo "[二维网格] 显存档位 $GRID GiB；正式执行需 --execute"
fi

if [ "$FAST" = "1" ]; then
  DRAIN="${DRAIN:-off}"
  ACCURACY_SLOTS="${ACCURACY_SLOTS:-none}"
  MODE_ARGS=(--no-memory-probe --no-queued-validation --no-selfcheck)
  if [ -z "$GRID" ]; then MODE_ARGS+=(--no-micro); fi
  MODE_LABEL="FAST（搜索捷径）"
  MODE_TAG="fast"
else
  DRAIN="${DRAIN:-on}"
  ACCURACY_SLOTS="${ACCURACY_SLOTS:-auto}"
  MODE_ARGS=()
  MODE_LABEL="FULL（最终复测）"
  MODE_TAG="full"
fi
OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/../results/runs/${MODE_TAG}/${RUN_TAG}}"

# 默认负载刻意删掉“128 原子 × 512/1024”（语料只有 157 个 mp_id，重复跑没有新增信息），
# 也删掉初始搜索里价值不高的 1024 结构长网格。冒号后是显式 slots 候选，只保留
# 低/中/高三个代表性容量（每原子数的关键最优槽位约 16 档），而不是跑完整几何网格。
WORKLOADS="${WORKLOADS:-7:128:37,73,128
7:512:73,143,286
64:128:8,32,128
64:512:16,32,128
128:128:8,16,32,64}"
# 同原子数下先跑更大的 structures，先建立最大的共享结构缓存；较小 workload 直接截取前 N。
WORKLOAD_LIST="$(printf '%s\n' "$WORKLOADS" | sed '/^[[:space:]]*$/d' | sort -t: -k1,1n -k2,2nr)"

if [ ! -f "$T_MP" ]; then
  echo "[错误] 找不到 $T_MP" >&2
  exit 1
fi
if [ ! -f "$SWEEP" ]; then
  echo "[错误] 找不到合并脚本 $SWEEP" >&2
  exit 1
fi
mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"

# 默认取 3 个 MPtrj 分片：有效去重供给（7/64/128 原子）为 1184/1627/134，
# 足够覆盖下面默认负载的 512/512/128；仍可用 DATASETS=... 覆盖。
if [ -z "${DATASETS:-}" ]; then
  DATASETS="$DATA_ROOT/mptrj/data/test-00000-of-00001.parquet
$DATA_ROOT/mptrj/data/train-00004-of-00008.parquet
$DATA_ROOT/mptrj/data/train-00005-of-00008.parquet"
fi

cd "$REPO_ROOT" || { echo "[错误] 无法进入仓库根 $REPO_ROOT" >&2; exit 1; }

list_of() {
  local raw="$1" item
  raw="${raw#"${raw%%[![:space:]]*}"}"
  case "$raw" in "["*) raw="${raw#\[}" ;; esac
  case "$raw" in *"]") raw="${raw%\]}" ;; esac
  raw="${raw//,/ }"
  raw="${raw//$'\n'/ }"
  for item in $raw; do printf '%s\n' "$item"; done
}

mapfile -t RAW_MODELS < <(list_of "$MODEL_PATHS")
if [ "${#RAW_MODELS[@]}" -eq 0 ]; then
  echo "[错误] MODEL_PATHS 为空" >&2
  exit 1
fi
MODEL_FAMILIES=()
MODEL_FILES=()
MODEL_TAGS=()
for spec in "${RAW_MODELS[@]}"; do
  family="$MODEL"
  path="$spec"
  case "$spec" in
    *:*)
      prefix="${spec%%:*}"
      rest="${spec#*:}"
      case "$prefix" in
        */*|*.*) ;;
        *) family="$prefix"; path="$rest" ;;
      esac
      ;;
  esac
  case "$path" in
    /*) model_file="$path" ;;
    *)
      if [ -f "$REPO_ROOT/${path#./}" ]; then
        model_file="$REPO_ROOT/${path#./}"
      else
        model_file="$DATA_ROOT/${path#./}"
      fi
      ;;
  esac
  if [ -z "${MERGE_ONLY:-}" ] && [ ! -f "$model_file" ]; then
    echo "[错误] 模型检查点不存在：$model_file" >&2
    exit 1
  fi
  tag="$(basename "$model_file")"
  tag="${tag%.*}"
  tag="$(printf '%s' "$tag" | tr -c 'A-Za-z0-9._-' '_')"
  MODEL_FAMILIES+=("$family")
  MODEL_FILES+=("$model_file")
  MODEL_TAGS+=("$tag")
done

mapfile -t RAW_DATA_FILES < <(printf '%s\n' "$DATASETS" | sed '/^[[:space:]]*$/d')
if [ "${#RAW_DATA_FILES[@]}" -eq 0 ]; then
  echo "[错误] DATASETS 为空" >&2
  exit 1
fi
DATA_FILES=()
if [ -z "${MERGE_ONLY:-}" ]; then
  for data in "${RAW_DATA_FILES[@]}"; do
    case "$data" in
      /*) path="$data" ;;
      *)
        if [ -f "$REPO_ROOT/${data#./}" ]; then
          path="$REPO_ROOT/${data#./}"
        else
          path="$DATA_ROOT/${data#./}"
        fi
        ;;
    esac
    if [ ! -f "$path" ]; then
      echo "[错误] 数据分片不存在：$path" >&2
      exit 1
    fi
    DATA_FILES+=("$path")
  done
fi

GPU_HINT="${GPU_HINT:-}"
if [ -z "$GPU_HINT" ] && [ -z "${MERGE_ONLY:-}" ]; then
  gpu_raw="$(timeout 5 nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -n 1 || true)"
  case "$gpu_raw" in
    *NVIDIA*failed*|"") GPU_HINT="（nvidia-smi 不可用，由 t_mp.py 写入 GPU 信息）" ;;
    *) GPU_HINT="$gpu_raw" ;;
  esac
fi

echo "======================================================================"
echo "[云上精简搜索] models=${#MODEL_FILES[@]}"
for i in "${!MODEL_FILES[@]}"; do
  echo "                 [$((i + 1))] ${MODEL_FAMILIES[$i]}  ${MODEL_FILES[$i]}"
done
echo "                 mode=$MODE_LABEL  precision=$PRECISION  drain=$DRAIN  repeat=$REPEAT"
echo "                 max_steps=$MAX_STEPS  fmax=$FMAX  steps_per_launch=$STEPS_PER_LAUNCH  warmup=$WARMUP"
echo "                 模式参数: ${MODE_ARGS[*]:-默认生产路径 + micro + self-check}"
echo "                 GPU=$GPU_HINT"
echo "                 输出=$OUT_DIR"
echo "======================================================================"

if [ -z "${MERGE_ONLY:-}" ]; then
  TOTAL=0
  OK=0
  FAIL=0
  for mi in "${!MODEL_FILES[@]}"; do
    model_family="${MODEL_FAMILIES[$mi]}"
    model_file="${MODEL_FILES[$mi]}"
    model_tag="${MODEL_TAGS[$mi]}"
    model_file_prefix="${RUN_TAG}__${model_family}"
    if [ "${#MODEL_FILES[@]}" -gt 1 ] || [ -n "$GRID" ]; then
      model_file_prefix="${model_file_prefix}__${model_tag}"
    fi
    while IFS= read -r workload; do
    [ -n "$workload" ] || continue
    IFS=: read -r atoms structures slots <<< "$workload"
    if ! [[ "$atoms" =~ ^[0-9]+$ && "$structures" =~ ^[0-9]+$ && -n "$slots" ]]; then
      echo "[错误] WORKLOAD=$workload 格式应为 atoms:structures:slot1,slot2,..." >&2
      exit 1
    fi
    for rep in $(seq 1 "$REPEAT"); do
      TOTAL=$((TOTAL + 1))
      out="$OUT_DIR/${model_file_prefix}__a${atoms}_s${structures}__${MODE_TAG}__r${rep}.json"
      log="${out%.json}.log"
      if [ -n "$GRID" ] && [ "${DRY_RUN:-0}" != 1 ] && [ -e "$out" ]; then
        echo "已存在 $out，请更换 OUT_DIR，避免覆盖旧实验。" >&2
        exit 1
      fi
      echo ""
      echo "----------------------------------------------------------------------"
      echo "[任务 $TOTAL] model=$model_tag atoms=$atoms structures=$structures slots=$slots repeat=$rep"
      echo "  JSON → $out"
      echo "  日志 → $log"
      echo "----------------------------------------------------------------------"
      if [ "${DRY_RUN:-0}" = "1" ]; then
        {
          printf '  DRY_RUN:'
          printf ' %q' "$PYTHON" "$T_MP" \
            --model "$model_family" --model-path "$model_file" --dataset "${DATA_FILES[@]}" \
            --atoms-per-struct "$atoms" --structures "$structures" \
            --slots "$slots" --precision "$PRECISION" --drain "$DRAIN" \
            --max-steps "$MAX_STEPS" --fmax "$FMAX" \
            --steps-per-launch "$STEPS_PER_LAUNCH" --warmup "$WARMUP" \
            ${MODE_ARGS[@]+"${MODE_ARGS[@]}"} \
            --accuracy-slots "$ACCURACY_SLOTS" --out "$out"
          printf '\n'
        }
        continue
      fi

      "$PYTHON" -u "$T_MP" \
        --model "$model_family" --model-path "$model_file" \
        --dataset "${DATA_FILES[@]}" \
        --atoms-per-struct "$atoms" --structures "$structures" \
        --slots "$slots" --precision "$PRECISION" --drain "$DRAIN" \
        --max-steps "$MAX_STEPS" --fmax "$FMAX" \
        --steps-per-launch "$STEPS_PER_LAUNCH" --warmup "$WARMUP" \
        ${MODE_ARGS[@]+"${MODE_ARGS[@]}"} --accuracy-slots "$ACCURACY_SLOTS" \
        --out "$out" 2>&1 | tee "$log"
      code=${PIPESTATUS[0]}
      if [ "$code" -eq 0 ]; then
        OK=$((OK + 1))
        echo "[任务 $TOTAL] 完成"
      else
        FAIL=$((FAIL + 1))
        echo "[任务 $TOTAL] 失败（退出码 $code），继续下一项"
      fi
      done
    done <<< "$WORKLOAD_LIST"
  done
  echo ""
  echo "======================================================================"
  echo "[搜索结束] total=$TOTAL ok=$OK fail=$FAIL"
  echo "======================================================================"
fi

if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "[DRY_RUN] 未执行任务，跳过结果合并。"
  exit 0
fi

# 统一按端到端时延重排并输出 summary；只读 OUT_DIR 下 JSON，不启动 GPU 任务。
if [ -n "$GRID" ]; then
  PYTHON="$PYTHON" bash "$SWEEP" --report "$OUT_DIR" --out "$OUT_DIR/report" || exit 1
  [ "${FAIL:-0}" -eq 0 ] || exit 1
  exit 0
fi
MERGE_ONLY=1 \
OUT_DIR="$OUT_DIR" \
PYTHON="$PYTHON" \
SCRIPT_DIR="$SCRIPT_DIR" \
REPO_ROOT="$REPO_ROOT" \
bash "$SWEEP"
