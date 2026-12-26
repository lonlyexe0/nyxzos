#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
exec "${NYXZOS_PYTHON:-python3}" -m nyxzos.colab.sft_round2 "$@"
