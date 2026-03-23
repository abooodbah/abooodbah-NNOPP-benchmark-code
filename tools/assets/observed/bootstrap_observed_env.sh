#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
RUNTIME_ROOT="${NNOPP_OBSERVED_RUNTIME_ROOT:-$ROOT_DIR/results/observed/batch_v1}"
INSTALL_DEPS="${NNOPP_OBSERVED_INSTALL_DEPS:-0}"
BASE_PYTHON_BIN="${NNOPP_OBSERVED_BASE_PYTHON_BIN:-}"
NNOPP_OBSERVED_VENV_DIR="${NNOPP_OBSERVED_VENV_DIR:-$ROOT_DIR/.observed_venv}"
NNOPP_OBSERVED_USE_VENV="${NNOPP_OBSERVED_USE_VENV:-1}"
NNOPP_OBSERVED_BOOTSTRAP_DIR="${NNOPP_OBSERVED_BOOTSTRAP_DIR:-$ROOT_DIR/.observed_bootstrap}"
NNOPP_OBSERVED_BOOTSTRAP_LOG_DIR="${NNOPP_OBSERVED_BOOTSTRAP_LOG_DIR:-$RUNTIME_ROOT/bootstrap}"
NNOPP_OBSERVED_BOOTSTRAP_REPORT_PATH="${NNOPP_OBSERVED_BOOTSTRAP_REPORT_PATH:-$NNOPP_OBSERVED_BOOTSTRAP_LOG_DIR/bootstrap_state.json}"
NNOPP_OBSERVED_GET_PIP_URL="${NNOPP_OBSERVED_GET_PIP_URL:-https://bootstrap.pypa.io/get-pip.py}"
NNOPP_OBSERVED_TORCH_INDEX_URL="${NNOPP_OBSERVED_TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
NNOPP_OBSERVED_TORCH_EXTRA_INDEX_URL="${NNOPP_OBSERVED_TORCH_EXTRA_INDEX_URL:-https://pypi.org/simple}"
NNOPP_OBSERVED_TORCH_SPEC="${NNOPP_OBSERVED_TORCH_SPEC:-torch==2.10.0}"
NNOPP_OBSERVED_DEEPSPEED_SPEC="${NNOPP_OBSERVED_DEEPSPEED_SPEC:-deepspeed}"
NNOPP_OBSERVED_DS_BUILD_OPS="${NNOPP_OBSERVED_DS_BUILD_OPS:-0}"
NNOPP_OBSERVED_TRITON_CACHE_DIR="${NNOPP_OBSERVED_TRITON_CACHE_DIR:-${HOME}/.triton}"

if [[ -z "$BASE_PYTHON_BIN" ]]; then
  if command -v python >/dev/null 2>&1; then
    BASE_PYTHON_BIN="$(command -v python)"
  elif command -v python3 >/dev/null 2>&1; then
    BASE_PYTHON_BIN="$(command -v python3)"
  else
    echo "No python or python3 interpreter is available on this node." >&2
    exit 1
  fi
fi

mkdir -p "$RUNTIME_ROOT"
mkdir -p "$RUNTIME_ROOT/raw_runs" "$RUNTIME_ROOT/aggregate_runs"
mkdir -p "$NNOPP_OBSERVED_BOOTSTRAP_DIR"
mkdir -p "$NNOPP_OBSERVED_BOOTSTRAP_LOG_DIR"
mkdir -p "$NNOPP_OBSERVED_TRITON_CACHE_DIR/autotune"

export NNOPP_OBSERVED_RUNTIME_ROOT="$RUNTIME_ROOT"
export NNOPP_OBSERVED_BASE_PYTHON_BIN="$BASE_PYTHON_BIN"
export NNOPP_OBSERVED_VENV_DIR
export NNOPP_OBSERVED_BOOTSTRAP_DIR
export TRITON_CACHE_DIR="$NNOPP_OBSERVED_TRITON_CACHE_DIR"

export PYTHONUNBUFFERED=1
export NCCL_DEBUG="${NCCL_DEBUG:-INFO}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING="${TORCH_NCCL_ASYNC_ERROR_HANDLING:-1}"
export CUDA_DEVICE_MAX_CONNECTIONS="${CUDA_DEVICE_MAX_CONNECTIONS:-1}"
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PIP_NO_INPUT=1

have_python_pip() {
  "$1" -m pip --version >/dev/null 2>&1
}

bootstrap_user_pip() {
  if have_python_pip "$BASE_PYTHON_BIN"; then
    return 0
  fi

  if "$BASE_PYTHON_BIN" -m ensurepip --upgrade >/dev/null 2>&1; then
    return 0
  fi

  local get_pip_path="$NNOPP_OBSERVED_BOOTSTRAP_DIR/get-pip.py"
  if [[ ! -f "$get_pip_path" ]]; then
    if command -v curl >/dev/null 2>&1; then
      curl -fsSL "$NNOPP_OBSERVED_GET_PIP_URL" -o "$get_pip_path"
    elif command -v wget >/dev/null 2>&1; then
      wget -qO "$get_pip_path" "$NNOPP_OBSERVED_GET_PIP_URL"
    else
      echo "Neither curl nor wget is available for pip bootstrap." >&2
      exit 1
    fi
  fi

  "$BASE_PYTHON_BIN" "$get_pip_path" --user
}

ensure_base_pip() {
  bootstrap_user_pip
  local user_base
  user_base="$("$BASE_PYTHON_BIN" -m site --user-base)"
  export PATH="$user_base/bin:$PATH"
  if ! have_python_pip "$BASE_PYTHON_BIN"; then
    echo "Python pip bootstrap failed for base interpreter $BASE_PYTHON_BIN" >&2
    exit 1
  fi
}

create_virtualenv() {
  if [[ -x "$NNOPP_OBSERVED_VENV_DIR/bin/python" ]]; then
    return 0
  fi

  if "$BASE_PYTHON_BIN" -m venv "$NNOPP_OBSERVED_VENV_DIR" >/dev/null 2>&1; then
    return 0
  fi

  ensure_base_pip
  "$BASE_PYTHON_BIN" -m pip install --user virtualenv
  "$BASE_PYTHON_BIN" -m virtualenv "$NNOPP_OBSERVED_VENV_DIR"
}

if [[ "$NNOPP_OBSERVED_USE_VENV" == "1" ]]; then
  create_virtualenv
  # shellcheck disable=SC1090
  source "$NNOPP_OBSERVED_VENV_DIR/bin/activate"
else
  ensure_base_pip
fi

python -V
python -m pip --version

if [[ "$INSTALL_DEPS" == "1" ]]; then
  python -m pip install --upgrade pip wheel setuptools
  python -m pip install ninja packaging
  python -m pip install \
    --index-url "$NNOPP_OBSERVED_TORCH_INDEX_URL" \
    --extra-index-url "$NNOPP_OBSERVED_TORCH_EXTRA_INDEX_URL" \
    "$NNOPP_OBSERVED_TORCH_SPEC"
  DS_BUILD_OPS="$NNOPP_OBSERVED_DS_BUILD_OPS" python -m pip install "$NNOPP_OBSERVED_DEEPSPEED_SPEC"
fi

python - <<'PY'
import json
import importlib.util
import os
import platform
import sys

payload = {
    "python": sys.version,
    "platform": platform.platform(),
    "runtime_root": os.environ.get("NNOPP_OBSERVED_RUNTIME_ROOT"),
    "nccl_debug": os.environ.get("NCCL_DEBUG"),
    "venv_dir": os.environ.get("NNOPP_OBSERVED_VENV_DIR"),
    "bootstrap_dir": os.environ.get("NNOPP_OBSERVED_BOOTSTRAP_DIR"),
    "torch_present": importlib.util.find_spec("torch") is not None,
    "deepspeed_present": importlib.util.find_spec("deepspeed") is not None,
}
try:
    import torch  # type: ignore
    payload["torch_version"] = getattr(torch, "__version__", None)
except Exception as exc:  # pragma: no cover - bootstrap probe
    payload["torch_import_error"] = str(exc)
try:
    import deepspeed  # type: ignore
    payload["deepspeed_version"] = getattr(deepspeed, "__version__", None)
except Exception as exc:  # pragma: no cover - bootstrap probe
    payload["deepspeed_import_error"] = str(exc)
output = json.dumps(payload, indent=2, sort_keys=True)
print(output)
report_path = os.environ.get("NNOPP_OBSERVED_BOOTSTRAP_REPORT_PATH")
if report_path:
    with open(report_path, "w", encoding="utf-8") as handle:
        handle.write(output + "\n")
PY

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi -L
fi

if command -v deepspeed >/dev/null 2>&1; then
  python - <<'PY'
import deepspeed  # type: ignore
print(f"deepspeed_module_version={getattr(deepspeed, '__version__', 'unknown')}")
PY
fi

if command -v ds_report >/dev/null 2>&1; then
  ds_report || true
fi
