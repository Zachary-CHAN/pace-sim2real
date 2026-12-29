#!/usr/bin/env bash
# Resolve all relative paths from the project root.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ -x .venv/bin/python ]]; then
  : "${PACE_PYTHON:=$PWD/.venv/bin/python}"
fi
export R1_PYTHON="${PACE_PYTHON:-python3}"
if [[ -x .venv-bullet/bin/python ]]; then
  export BULLET_PYTHON="${BULLET_PYTHON:-$PWD/.venv-bullet/bin/python}"
fi
# OVPhysX and the lightweight MuJoCo tools can live in separate environments.
if [[ -x ../IsaacLab/.venv/bin/python ]]; then
  : "${ISAAC_PYTHON:=$PWD/../IsaacLab/.venv/bin/python}"
fi
export ISAAC_PYTHON="${ISAAC_PYTHON:-$R1_PYTHON}"
export PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/pace-r1-matplotlib}"
mode="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
run_module() { exec "$R1_PYTHON" -m "reproduction.r1.$1" "${@:2}"; }
case "$mode" in
  sync-model) exec "$R1_PYTHON" tools/sync_xcbot.py "$@" ;;
  pace-export) exec "$ISAAC_PYTHON" -m reproduction.r1.pace_export "$@" ;;
  test-isaac)
    "$ISAAC_PYTHON" -c 'from importlib.util import find_spec
missing = [p for p in ("torch", "isaaclab", "isaaclab_ov", "ovphysx") if not find_spec(p)]
if missing:
    raise SystemExit("Check ISAAC_PYTHON, missing packages: " + ", ".join(missing))'
    exec "$ISAAC_PYTHON" -m unittest discover -s reproduction/r1 -t . "$@" ;;
  plan|collect|check|dual) run_module r1_sysid "$mode" "$@" ;;
  recording|compare) run_module "$mode" "$@" ;;
  fit)
    backend=isaac
    args=("$@")
    for i in "${!args[@]}"; do
      case "${args[$i]}" in
        --backend) backend="${args[i+1]:-}" ;;
        --backend=*) backend="${args[$i]#*=}" ;;
      esac
    done
    if [[ "$backend" == isaac ]]; then R1_PYTHON="$ISAAC_PYTHON"; fi
    run_module r1_sysid fit "$@" ;;
  sysid) run_module r1_sysid run "$@" ;;
  export) run_module r1_sysid export "$@" ;;
  view) run_module r1_view "$@" ;;
  diagnostic)
    check="${1:-help}"
    if [[ $# -gt 0 ]]; then shift; fi
    case "$check" in
      ankle-urdf) run_module parallel_ankle.urdf "$@" ;;
      ankle-check) run_module parallel_ankle.validation "$@" ;;
      ankle-log) run_module parallel_ankle.walk_check "$@" ;;
      ankle-roundtrip) run_module parallel_ankle.roundtrip "$@" ;;
      ankle-series) run_module parallel_ankle.series "$@" ;;
      ankle-workspace) run_module parallel_ankle.workspace "$@" ;;
      ankle-preview) run_module parallel_ankle.preview "$@" ;;
      parallel-demo) run_module parallel_ankle.demo "$@" ;;
      parallel-fit) run_module parallel_ankle.fit_delay "$@" ;;
      closed-chain) run_module parallel_ankle_physics.experiment "$@" ;;
      closed-chain-view) run_module parallel_ankle_physics.view "$@" ;;
      cpp-check) run_module parallel_ankle_physics.check_cpp "$@" ;;
      controlled-coupling) exec bash reproduction/r1/cross_engine_reference/run_controlled.sh "$@" ;;
      verify-reference) exec "${BULLET_PYTHON:-$R1_PYTHON}" -m reproduction.r1.cross_engine_reference.controlled_audit --reference "$@" ;;
      verify-controlled) run_module cross_engine_reference.controlled_audit "$@" ;;
      timing-demo) run_module timing.run "$@" ;;
      timing-analyze) run_module timing.analyze_logs "$@" ;;
      *)
        echo '用法  bash scripts/r1.sh diagnostic {ankle-urdf|ankle-check|ankle-log|ankle-roundtrip|ankle-series|ankle-workspace|ankle-preview|parallel-demo|parallel-fit|closed-chain|closed-chain-view|cpp-check|controlled-coupling|verify-reference|verify-controlled|timing-demo|timing-analyze} [参数]'
        [[ "$check" == help || "$check" == --help || "$check" == -h ]] || exit 2 ;;
    esac ;;
  test) exec "$R1_PYTHON" -m unittest discover -s reproduction/r1 -t . "$@" ;;
  *)
    cat <<'HELP'
XCBOT V14 离线 PACE  |  不连接硬件
  bash scripts/r1.sh sysid --list-joints
  bash scripts/r1.sh plan --task single --joint left_knee_joint --output output/plan
  bash scripts/r1.sh recording template --task legs --ankle-coordinates motor --output output/log
  bash scripts/r1.sh recording convert --help
  bash scripts/r1.sh check --train train.npz --validation validation.npz
  bash scripts/r1.sh pace-export --input train.npz --output output/eth
  bash scripts/r1.sh fit --backend isaac --train train.npz --validation validation.npz --output output/isaac
  bash scripts/r1.sh dual --train train.npz --validation validation.npz --output output/paired

仿真与工具
  bash scripts/r1.sh collect --task legs --output output/synthetic
  bash scripts/r1.sh sysid --task single --joint left_knee_joint --output output/demo
  bash scripts/r1.sh {compare|view|export|sync-model|test|test-isaac|diagnostic} --help
HELP
    [[ "$mode" == help || "$mode" == --help || "$mode" == -h ]] || exit 2 ;;
esac
