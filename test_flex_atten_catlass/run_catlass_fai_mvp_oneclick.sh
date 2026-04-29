#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"
CANN_ENV="${CANN_ENV:-/home/miniconda3/Ascend/cann-8.5.0/set_env.sh}"
PYDEPS_DIR="${PYDEPS_DIR:-/tmp/flexatten_pydeps}"
CATLASS_DIR="${TORCHINDUCTOR_NPU_CATLASS_DIR:-/home/whzhang/catlass-flexatten}"
CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/flexatten_inductor_cache_catlass_fai_mvp}"
LOG_DIR="${LOG_DIR:-/tmp/flexatten_catlass_results}"
LOG_FILE="${LOG_FILE:-${LOG_DIR}/catlass_fai_mvp_$(date +%Y%m%d_%H%M%S).log}"
ASCEND_DEVICE="${ASCEND_RT_VISIBLE_DEVICES:-0}"

mkdir -p "${LOG_DIR}" "${CACHE_DIR}"

if [[ -f "${CANN_ENV}" ]]; then
  # CANN's set_env.sh reads optional variables that may be unset.
  set +u
  # shellcheck disable=SC1090
  source "${CANN_ENV}"
  set -u
else
  echo "[ERROR] CANN env file not found: ${CANN_ENV}" >&2
  exit 2
fi

export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_DEVICE}"
export TORCHINDUCTOR_NPU_CATLASS_DIR="${CATLASS_DIR}"
export TORCHINDUCTOR_CACHE_DIR="${CACHE_DIR}"
export PYTHONPATH="${PYDEPS_DIR}:${REPO_ROOT}/build/packages:${PYTHONPATH:-}"

if ! PYTHONPATH="${PYTHONPATH}" "${PYTHON_BIN}" - <<'PY_CHECK' >/dev/null 2>&1
import numpy  # noqa: F401
PY_CHECK
then
  if [[ "${INSTALL_MISSING_DEPS:-1}" == "1" ]]; then
    echo "[INFO] numpy not found in current PYTHONPATH; installing into ${PYDEPS_DIR}"
    "${PYTHON_BIN}" -m pip install --target "${PYDEPS_DIR}" numpy
  else
    echo "[ERROR] numpy not found. Set INSTALL_MISSING_DEPS=1 or install it into ${PYDEPS_DIR}." >&2
    exit 3
  fi
fi

echo "[INFO] repo root: ${REPO_ROOT}"
echo "[INFO] python: $(${PYTHON_BIN} -V 2>&1)"
echo "[INFO] ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES}"
echo "[INFO] TORCHINDUCTOR_NPU_CATLASS_DIR=${TORCHINDUCTOR_NPU_CATLASS_DIR}"
echo "[INFO] TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR}"
echo "[INFO] log file: ${LOG_FILE}"

cd /tmp
PYTHONUNBUFFERED=1 "${PYTHON_BIN}" "${REPO_ROOT}/test_flex_atten_catlass/run_catlass_fai_mvp.py" 2>&1 | tee "${LOG_FILE}"

echo "[INFO] CATLASS FAI MVP smoke test finished. Log saved to ${LOG_FILE}"
