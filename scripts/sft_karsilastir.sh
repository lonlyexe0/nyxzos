#!/usr/bin/env bash
# İnsan onaylı SFT run'ını taban run ile aynı unutma paketi ve dialog setinde karşılaştır.
# Kullanım: scripts/sft_karsilastir.sh <taban-run> <sft-run> [çıktı-dizini]
set -euo pipefail
cd "$(dirname "$0")/.."
P="${NYXZOS_PYTHON:-.venv/bin/python}"
BASE="${1:?taban run yolu gerekli}"
SFT="${2:?SFT run yolu gerekli}"
OUT="${3:-runs/sft_karsilastirma/$(basename "$BASE")__$(basename "$SFT")}" 
mkdir -p "$OUT"

# Unutma aracı 1 ile reddetme/inceleme kararı verir; yine de iki dialog raporu üretilsin.
set +e
"$P" -m nyxzos.eval.forgetting --before "$BASE" --after "$SFT" --out "$OUT/forgetting.json"
FORGETTING_RC=$?
set -e
if (( FORGETTING_RC > 1 )); then
  echo "eval.forgetting başarısız oldu (rc=$FORGETTING_RC)" >&2
  exit "$FORGETTING_RC"
fi

"$P" -m nyxzos.eval.dialog --run "$BASE" --out "$OUT/dialog_base" --data "${NYXZOS_SFT_EVAL_DIR:-tests/fixtures/eval_v5}"
"$P" -m nyxzos.eval.dialog --run "$SFT" --out "$OUT/dialog_sft" --data "${NYXZOS_SFT_EVAL_DIR:-tests/fixtures/eval_v5}"
"$P" - "$BASE" "$SFT" "$OUT" "$FORGETTING_RC" <<'PY'
import json
import sys
from pathlib import Path

base, sft, out, forgetting_rc = sys.argv[1], sys.argv[2], Path(sys.argv[3]), int(sys.argv[4])
reports = {}
for name in ("base", "sft"):
    payload = json.loads((out / f"dialog_{name}" / "dialog.json").read_text(encoding="utf-8"))
    reports[name] = {"run": base if name == "base" else sft, "overall": payload["overall"]}
summary = {"base": reports["base"], "sft": reports["sft"],
           "forgetting_exit_code": forgetting_rc,
           "forgetting_report": str(out / "forgetting.json")}
(out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(json.dumps({name: row["overall"] for name, row in reports.items()}, ensure_ascii=False, indent=2))
PY
echo "SFT karşılaştırma çıktısı: $OUT"
