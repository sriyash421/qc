#!/usr/bin/env bash
set -euo pipefail

TASK_NAME=${1:-put_object_cabinet}
TASK_CONFIG=${2:-idql_lowrand}
GPU_ID=${3:-0}
ROBOTWIN_DIR=${ROBOTWIN_DIR:-/home/sriyash/Projects/qc/RoboTwin}

if [[ ! -d "${ROBOTWIN_DIR}" ]]; then
  echo "RoboTwin checkout not found at ${ROBOTWIN_DIR}. Set ROBOTWIN_DIR or clone RoboTwin there." >&2
  exit 1
fi

cd "${ROBOTWIN_DIR}"
bash collect_data.sh "${TASK_NAME}" "${TASK_CONFIG}" "${GPU_ID}"
