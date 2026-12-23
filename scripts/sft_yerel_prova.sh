#!/usr/bin/env bash
# Local, small-model SFT pipeline rehearsal. No downloads or remote services.
set -euo pipefail
cd "$(dirname "$0")/.."

P="${NYXZOS_PYTHON:-.venv/bin/python}"
OUT="${NYXZOS_LOCAL_SFT_OUT:-}"
BASE_STEPS="${NYXZOS_LOCAL_BASE_STEPS:-200}"
SFT_STEPS="${NYXZOS_LOCAL_SFT_STEPS:-20}"
DEVICE="${NYXZOS_LOCAL_DEVICE:-auto}"
DRY_RUN=0
while (($#)); do
  case "$1" in
    --out) OUT="${2:?--out requires a directory}"; shift 2 ;;
    --steps) BASE_STEPS="${2:?--steps requires a count}"; shift 2 ;;
    --sft-steps) SFT_STEPS="${2:?--sft-steps requires a count}"; shift 2 ;;
    --device) DEVICE="${2:?--device requires auto|cpu|mps}"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help)
      echo "Usage: scripts/sft_yerel_prova.sh [--out DIR] [--steps N] [--sft-steps N] [--device auto|cpu|mps] [--dry-run]"
      exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
if [[ -z "$OUT" ]]; then OUT="runs/sft_yerel_prova_$(date +%Y%m%d_%H%M%S)"; fi
if [[ "$P" != /* ]]; then P="$PWD/$P"; fi
[[ -x "$P" ]] || { echo "Python not executable: $P" >&2; exit 2; }

if (( DRY_RUN )); then
  "$P" -m nyxzos.train.recipes dil_taban_smoke --dry-plan --steps "$BASE_STEPS" --device "$DEVICE"
  echo "SFT pipeline plan: base -> ready sft-package -> 20% local replay -> sft_sonrasi.sh"
  echo "No model training or network access performed."
  exit 0
fi

if [[ -e "$OUT" && -n "$(find "$OUT" -mindepth 1 -maxdepth 1 -print -quit 2>/dev/null)" ]]; then
  echo "Output directory is not empty: $OUT" >&2
  exit 2
fi
mkdir -p "$OUT"
BASE="$OUT/dil_taban"
PACKAGE="$OUT/sft_package"
SHARDS="$OUT/sft_shards"
SFT="$OUT/dil_sft"
REPLAY="$OUT/replay"
PILOT="${NYXZOS_SFT_PILOT_DIR:-data/sft_pilot}"
EVAL="${NYXZOS_SFT_EVAL_DIR:-tests/fixtures/eval_v5}"
BATCH_ROOT="${NYXZOS_SFT_BATCH_DIR:-data/sft_gen}"

BATCHES=()
while IFS= read -r batch; do
  [[ -n "$batch" ]] && BATCHES+=("$batch")
done < <("$P" - "$BATCH_ROOT" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
required = ("sft_diversity", "sft_audit", "sft_lint")
for manifest_path in sorted(root.glob("*/batch.json")):
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        gates = data.get("quality_gates") or {}
        if (data.get("review_status") == "approved" and data.get("ready") is True
                and gates.get("ready") is True and all(gates.get(key) == "passed" for key in required)):
            print(manifest_path.parent)
    except (OSError, ValueError, TypeError):
        continue
PY
)
if ((${#BATCHES[@]} == 0)); then
  echo "No owner-approved, quality-ready SFT batches found in $BATCH_ROOT" >&2
  echo "Approve a batch and pass sft_diversity/sft_audit/sft_lint before retrying." >&2
  exit 2
fi

"$P" -m nyxzos.train.recipes dil_taban_smoke --out "$BASE" --steps "$BASE_STEPS" --device "$DEVICE"
"$P" -m nyxzos data sft-package --batches "${BATCHES[@]}" --pilot "$PILOT" --out "$PACKAGE"
"$P" - "$PACKAGE/sft_training.jsonl.gz" "$OUT/approved_sft.jsonl" <<'PY'
import gzip, shutil, sys
with gzip.open(sys.argv[1], "rb") as source, open(sys.argv[2], "wb") as target:
    shutil.copyfileobj(source, target)
PY
"$P" -m nyxzos.data.prepare_sft --input "$OUT/approved_sft.jsonl" --tok "$BASE/tokenizer" \
  --out "$SHARDS" --benchmark tests/fixtures/eval_v5 --seed 1234
"$P" - "$REPLAY" <<'PY'
import sys
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
source = Path("tests/fixtures/tiny_corpus.txt")
rows = [line.strip() for line in source.read_text(encoding="utf-8").splitlines() if line.strip()]
out = Path(sys.argv[1]) / "train" / "local_replay.parquet"
out.parent.mkdir(parents=True, exist_ok=True)
pq.write_table(pa.table({"text": rows, "document_id": [f"local-{i}" for i in range(len(rows))],
                         "source": ["repo_fixture"] * len(rows)}), out)
PY
"$P" -m nyxzos train --init-from "$BASE" --data "$SHARDS" --tok "$BASE/tokenizer" --out "$SFT" \
  --steps "$SFT_STEPS" --device "$DEVICE" --sft --no-resume --sft-replay-data "$REPLAY" \
  --sft-replay-ratio 0.20 --eval-suite-data "$EVAL" --eval-suite-per-category 2 --eval-suite-seed 1234
NYXZOS_SFT_COMPARE_ROOT="$OUT/compare" NYXZOS_SFT_EVAL_DIR="$EVAL" \
NYXZOS_SFT_MATH_N="${NYXZOS_SFT_MATH_N:-20}" NYXZOS_SFT_MATH_KINDS="${NYXZOS_SFT_MATH_KINDS:-add}" \
NYXZOS_SFT_MATH_DIGITS="${NYXZOS_SFT_MATH_DIGITS:-1,2}" \
NYXZOS_SFT_PER_CATEGORY="${NYXZOS_SFT_PER_CATEGORY:-30}" \
NYXZOS_SFT_MAX_NEW="${NYXZOS_SFT_MAX_NEW:-32}" \
  "$P" scripts/sft_sonrasi.sh "$SFT" "$BASE"
echo "Local SFT pipeline rehearsal complete: $OUT"
