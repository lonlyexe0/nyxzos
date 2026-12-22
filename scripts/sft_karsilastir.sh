#!/usr/bin/env bash
# İnsan onaylı SFT run'ını taban run ile aynı unutma paketi ve dialog setinde karşılaştır.
# Kullanım: scripts/sft_karsilastir.sh <taban-run> <sft-run> [çıktı-dizini]
set -euo pipefail
cd "$(dirname "$0")/.."
P="${NYXZOS_PYTHON:-.venv/bin/python}"
BASE="${1:?taban run yolu gerekli}"
SFT="${2:?SFT run yolu gerekli}"
OUT="${3:-runs/sft_karsilastirma/$(basename "$BASE")__$(basename "$SFT")}"
VAL_TEXT="${NYXZOS_PRETRAIN_VAL_TEXT:?NYXZOS_PRETRAIN_VAL_TEXT ön eğitimde kullanılan aynı validation metnini göstermeli}"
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
"$P" -m nyxzos.eval.lm --run "$BASE" --text "$VAL_TEXT" --out "$OUT/pretrain_val_base" >/dev/null
"$P" -m nyxzos.eval.lm --run "$SFT" --text "$VAL_TEXT" --out "$OUT/pretrain_val_sft" >/dev/null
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
def val_nll(name):
    report = json.loads((out / f"pretrain_val_{name}" / "report.json").read_text(encoding="utf-8"))
    return report["language_model"]["mean_nll_nats_per_token"]

summary["pretraining_validation_nll"] = {name: val_nll(name) for name in ("base", "sft")}
summary["pretraining_validation_nll"]["delta_sft_minus_base"] = (
    summary["pretraining_validation_nll"]["sft"] - summary["pretraining_validation_nll"]["base"])
(out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
table = ["| run | ön eğitim val NLL (nat/token) | dialog EM | dialog F1 |",
         "|---|---:|---:|---:|"]
for name in ("base", "sft"):
    metrics = reports[name]["overall"]
    em = metrics.get("em")
    f1 = metrics.get("f1")
    table.append(f"| {reports[name]['run']} | {summary['pretraining_validation_nll'][name]:.4f} | "
                 f"{em:.4f} | {f1:.4f} |" if em is not None and f1 is not None else
                 f"| {reports[name]['run']} | {summary['pretraining_validation_nll'][name]:.4f} | - | - |")
table.append(f"| SFT − taban NLL farkı | {summary['pretraining_validation_nll']['delta_sft_minus_base']:+.4f} | | |")
(out / "summary.md").write_text("\n".join(table) + "\n", encoding="utf-8")
print(json.dumps({name: row["overall"] for name, row in reports.items()}, ensure_ascii=False, indent=2))
print("Ön eğitim val NLL (taban → SFT): "
      f"{summary['pretraining_validation_nll']['base']:.4f} → "
      f"{summary['pretraining_validation_nll']['sft']:.4f} nat/token; "
      f"Δ {summary['pretraining_validation_nll']['delta_sft_minus_base']:+.4f}")
PY
echo "SFT karşılaştırma çıktısı: $OUT"
