#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
project=$(dirname "$PWD")
name=${1:?Give listener or a tool name}
shift
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4} OPENBLAS_NUM_THREADS=1
# No implicit cuda:0. Only the explicitly chosen physical GPU is visible to each worker.
gpu=${GPU:-${CUDA_VISIBLE_DEVICES:-}}
source scripts/activate_env.sh
if [[ " $* " == *" --device cpu "* || " $* " == *" --device=cpu "* ]]; then
    gpu=
else
    audiogenie_validate_gpu "$gpu"
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu"
env=$(audiogenie_worker_env "$name")
audiogenie_activate_env "$env" "${AG_WORKER_ENV:-}"
printf '%s  CONDA_PREFIX=%s  CUDA_VISIBLE_DEVICES=%s\n' "$name" "${CONDA_PREFIX:-PATH}" "$CUDA_VISIBLE_DEVICES" >&2
export PYTHONPATH="$PWD"
instance="$name"
if [[ $name == listener ]]; then instance="listener-$gpu"; fi
export TMPDIR="$project/.tmp/$instance" XDG_CACHE_HOME="$project/.cache/$instance"
export HF_HOME="$XDG_CACHE_HOME/huggingface" MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$HF_HOME" "$MPLCONFIGDIR"
case "$name" in
  listener)
    LISTENER_MODEL_DIR=$(python -m scripts.listener_models)
    export LISTENER_MODEL_DIR
    printf 'LISTENER_MODEL_DIR=%s\n' "$LISTENER_MODEL_DIR" >&2
    ;;
  MMAudio)
    export HF_HUB_CACHE="$project/models/MMAudio/hub"
    export PYTHONPATH="$project/deps/mmaudio:$PYTHONPATH"
    ;;
  CosyVoice2|FireRedTTS)
    export PYTHONPATH="$project/deps/cosy_f5_packages:$PYTHONPATH"
    if [[ $name == FireRedTTS ]]; then export PYTHONPATH="$project/deps/fireredtts:$PYTHONPATH"; fi
    ;;
  AudioSR|AudioSep|Auffusion)
    export PYTHONPATH="$project/deps/extras:$PYTHONPATH"
    ;;
esac
exec python -m audiogenie.serve "$name" "$@"
