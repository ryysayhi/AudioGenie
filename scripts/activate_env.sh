#!/usr/bin/env bash
# Source from the repository root. A new non-interactive Bash process, including
# each worker launched under tmux, does not inherit the parent's conda function.
audiogenie_validate_gpu() {
    local gpu=$1 allowed file=../.audiogenie-gpus
    local -a limits=()
    if [[ ! $gpu =~ ^(0|[1-9][0-9]*)$ ]]; then
        echo "Set GPU to one explicit physical GPU index." >&2
        return 2
    fi
    if [[ -e $file || -L $file ]]; then
        [[ -f $file && -r $file ]] || { echo "Cannot read $file" >&2; return 2; }
        allowed=$(cat "$file") || return 2
        limits+=("$allowed")
    fi
    if [[ -v AG_ALLOWED_GPUS ]]; then limits+=("$AG_ALLOWED_GPUS"); fi
    for allowed in "${limits[@]}"; do
        if [[ ! $allowed =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*$ || ,$allowed, != *,"$gpu",* ]]; then
            echo "GPU $gpu is outside the configured GPU list ($allowed)." >&2
            return 2
        fi
    done
}

audiogenie_worker_env() {
    case "$1" in
        listener|MMAudio) echo swift_qwen35 ;;
        CosyVoice2|FireRedTTS) echo omnivoice ;;
        MusicGen|InspireMusic|DiffRhythm) echo bloom-tts ;;
        AudioSR|AudioSep|Auffusion) echo moescore ;;
        *) echo "Unknown model $1" >&2; return 2 ;;
    esac
}

audiogenie_activate_env() {
    local name=${1:?Missing environment name} prefix=${2:-} executable profile
    local mask=${CUDA_VISIBLE_DEVICES-}
    if [[ -z $prefix ]]; then
        if [[ -z ${AG_ENVS:-} && -f ../.audiogenie-envs ]]; then
            AG_ENVS=$(cat ../.audiogenie-envs)
        fi
        if [[ -n ${AG_ENVS:-} ]]; then
            AG_ENVS=$(cd "$AG_ENVS" && pwd) || return 1
            export AG_ENVS
            prefix="$AG_ENVS/$name"
            # Preserve existing installations when both layouts are present.
            if [[ ! -x "$prefix/bin/python" ]]; then
                case "$name" in
                    swift_qwen35) prefix="$AG_ENVS/omni" ;;
                    omnivoice)    prefix="$AG_ENVS/speech" ;;
                    bloom-tts)    prefix="$AG_ENVS/music" ;;
                    moescore)     prefix="$AG_ENVS/effects" ;;
                esac
            fi
        else
            # No environment mapping configured. Use the caller's Python.
            type -P python >/dev/null || { echo "Python is missing from PATH" >&2; return 1; }
            return 0
        fi
    fi
    if [[ $prefix != /* ]]; then
        echo "Use an absolute Conda prefix, got $prefix" >&2
        return 1
    fi
    prefix=${prefix%/}
    if [[ ! -x "$prefix/bin/python" ]]; then
        echo "Missing Conda Python at $prefix/bin/python" >&2
        return 1
    fi
    # Conda activation hooks may read unset shell variables.
    local flags=$-
    set +u
    if ! declare -F conda >/dev/null; then
        executable=${CONDA_EXE:-}
        if [[ ! -x $executable ]]; then
            executable=$(type -P conda || true)
        fi
        if [[ -z $executable ]]; then
            echo "Conda not found. Initialize Conda in this shell before launching AudioGenie." >&2
            return 1
        fi
        profile="$(dirname "$(dirname "$executable")")/etc/profile.d/conda.sh"
        if [[ ! -r $profile ]]; then
            profile="$("$executable" info --base)/etc/profile.d/conda.sh"
        fi
        source "$profile"
    fi
    conda activate "$prefix"
    [[ $flags != *u* ]] || set -u
    # Keep the supervisor CPU-only and the worker on its assigned physical GPU.
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$mask"
    if [[ ${CONDA_PREFIX:-} != "$prefix" || $(type -P python) != "$prefix/bin/python" ]]; then
        echo "Conda activation did not select Python from $prefix" >&2
        return 1
    fi
}
