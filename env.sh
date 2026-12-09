#!/usr/bin/env bash
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
CONDA_ENV="${SOLFEGE_CONDA_ENV:-rwkv-abc}"

if [ "${CONDA_DEFAULT_ENV:-}" != "$CONDA_ENV" ]; then
  if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    conda activate "$CONDA_ENV"
  else
    for _act in "$HOME/miniconda3/bin/activate" "$HOME/anaconda3/bin/activate" "/opt/conda/bin/activate"; do
      if [ -f "$_act" ]; then
        # shellcheck disable=SC1090
        source "$_act" "$CONDA_ENV"
        break
      fi
    done
    unset _act
  fi
fi

export PYTHONPATH="$REPO_ROOT/source${PYTHONPATH:+:$PYTHONPATH}"
if [ -z "${CUDA_HOME:-}" ]; then
  if [ -d /usr/local/cuda-13.0 ]; then
    export CUDA_HOME=/usr/local/cuda-13.0
  elif [ -d /usr/local/cuda ]; then
    export CUDA_HOME=/usr/local/cuda
  fi
fi
if [ -n "${CUDA_HOME:-}" ]; then
  export PATH="$CUDA_HOME/bin:$PATH"
fi
export MAX_JOBS="${MAX_JOBS:-2}"
