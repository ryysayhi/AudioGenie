#!/usr/bin/env bash
# Start and supervise only the requested model workers. Run this script in the foreground.
set -euo pipefail
cd "$(dirname "$0")/.."
if (( !$# )); then
    echo 'Usage: bash scripts/start.sh listener=4 MMAudio=6 CosyVoice2=5' >&2
    exit 2
fi
source scripts/activate_env.sh
logdir="../logs/$(hostname)-$(date +%Y%m%d-%H%M%S)-$$"
pids=()
declare -A started
stop() {
    trap - INT TERM EXIT
    if (( ${#pids[@]} )); then
        kill "${pids[@]}" 2>/dev/null || true
        wait || true
    fi
}
trap stop EXIT
trap 'exit 130' INT TERM
for item in "$@"; do
    [[ "$item" =~ ^([[:alnum:]]+)=([0-9]+)$ ]] || { echo "Expected name=GPU, got $item" >&2; exit 2; }
    name=${BASH_REMATCH[1]}
    gpu=${BASH_REMATCH[2]}
    audiogenie_validate_gpu "$gpu"
    audiogenie_worker_env "$name" >/dev/null
    if [[ -n ${started[$name]:-} ]]; then echo "Duplicate $name" >&2; exit 2; fi
    started[$name]=1
done
mkdir -p "$logdir"
for item in "$@"; do
    name=${item%=*}
    gpu=${item#*=}
    echo "Starting $name on GPU $gpu, log $logdir/$name.log"
    GPU=$gpu bash scripts/serve.sh "$name" >"$logdir/$name.log" 2>&1 &
    pids+=("$!")
done
wait -n || status=$?
echo "A worker exited. See $logdir" >&2
exit "${status:-1}"
