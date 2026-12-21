#!/usr/bin/env bash
set -euo pipefail

REPO_URL="${NYXZOS_REPO_URL:-https://github.com/lonlyexe0/nyxzos.git}"
REPO_DIR="${NYXZOS_REPO_DIR:-/content/nyxzos}"

if [[ ! -d "$REPO_DIR/.git" ]]; then
  git clone "$REPO_URL" "$REPO_DIR"
fi
cd "$REPO_DIR"
python -m pip install -e .
python -m nyxzos colab hepsi "$@"
