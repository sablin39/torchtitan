#!/usr/bin/env bash
# Launch or benchmark KDA MoE on all eight local L20D GPUs.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${repo_root}"

if [[ "$(git branch --show-current)" != "kda_moe_dmuon" ]]; then
    echo "Switch to the kda_moe_dmuon branch before launching." >&2
    exit 1
fi

config="${KDA_CONFIG:-kda_moe_s}"
run_id="$(date -u +%Y%m%dT%H%M%SZ)"

if [[ -n "${KDA_OUTPUT_DIR:-}" ]]; then
    output_dir="${KDA_OUTPUT_DIR}"
else
    output_dir="outputs/kda_moe_fineweb_edu_8xl20d/${config}/${run_id}"
fi

# Use the virtual environment's torchrun and Ninja. An unactivated shell can
# otherwise select a different Python or fail to find the native build tool.
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export NGPU=8
export PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF-expandable_segments:True}"
export MODULE="torchtitan_recipes.models.kda_moe_fineweb_edu_8xl20d"
export CONFIG="${config}"
if [[ -z "${SWANLAB_PROJECT_NAME:-}" && -z "${SWANLAB_PROJ_NAME:-}" ]]; then
    export SWANLAB_PROJECT_NAME="kda-moe-fineweb-edu"
fi
export SWANLAB_EXP_NAME="${SWANLAB_EXP_NAME:-${config}_${run_id}}"
extra_args=()
if [[ "${KDA_SWANLAB:-0}" == "1" ]]; then
    extra_args+=(--override torchtitan_recipes.overrides.swanlab_logging.swanlab_logging)
fi

mkdir -p "${output_dir}"
exec ./run_train.sh --output-dir "${output_dir}" "${extra_args[@]}" "$@"
