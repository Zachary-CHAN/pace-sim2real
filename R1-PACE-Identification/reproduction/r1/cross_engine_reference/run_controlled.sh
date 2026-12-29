#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
if [[ "${1:-}" == -h || "${1:-}" == --help ]]; then
    echo "用法  bash scripts/r1.sh diagnostic controlled-coupling [实验名] [--generations 120] [--population 10]"
    echo "可通过 BULLET_PYTHON 指定安装 PyBullet 的 Python 解释器。"
    exit 0
fi
name="controlled_coupling_new"
if (( $# )) && [[ "$1" != -* ]]; then name="$1"; shift; fi
if [[ ! "$name" =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo '实验名称只使用字母、数字、下划线或短横线。' >&2
    exit 2
fi
budget=()
while (( $# )); do
    if [[ "$1" != --generations && "$1" != --population ]] || [[ ! "${2:-}" =~ ^[1-9][0-9]*$ ]] || [[ "$1" == --population && "$2" == 1 ]]; then
        echo "请指定正整数 --generations 和至少为 2 的 --population" >&2
        exit 2
    fi
    budget+=("$1" "$2")
    shift 2
done
python_bin="${R1_PYTHON:-python3}"
bullet_bin="${BULLET_PYTHON:-$python_bin}"
reference="output/${name}_reference"
output="output/${name}_ablation"
if [[ -e "$output" || -e "$reference" ]]; then
    echo "实验目录已存在，请更换实验名" >&2
    exit 2
fi
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
"$bullet_bin" -c 'import pybullet, numpy, scipy'
"$python_bin" -c 'import mujoco, matplotlib, numpy'
"$bullet_bin" -m reproduction.r1.cross_engine_reference.controlled_reference --output "$reference"
"$bullet_bin" -m reproduction.r1.cross_engine_reference.controlled_audit --reference "$reference"
"$python_bin" -m reproduction.r1.cross_engine_reference.controlled_ablation --prepare --reference "$reference" --output "$output" "${budget[@]}"
pids=()
for obj in parallel_linkage separate_axes_control; do
    for side in left right; do
        for mode in cross_terms_off cross_terms_on; do
            "$python_bin" -m reproduction.r1.cross_engine_reference.controlled_ablation --output "$output" --object "$obj" --side "$side" --mode "$mode" > "${output}/${obj}_${side}_${mode}.log" 2>&1 &
            pids+=("$!")
        done
    done
done
failed=0
for pid in "${pids[@]}"; do
    if ! wait "$pid"; then failed=1; fi
done
if (( failed )); then
    echo "部分拟合失败，停止评估。请查看 ${output} 下日志。" >&2
    exit 1
fi
"$python_bin" -m reproduction.r1.cross_engine_reference.controlled_ablation --output "$output" --evaluate
"$python_bin" -m reproduction.r1.cross_engine_reference.controlled_audit --output "$output"
