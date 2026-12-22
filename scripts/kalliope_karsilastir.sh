#!/usr/bin/env bash
# Kalliope V4 tabanı ile yeni kaydı (ör. Colab 25k) yerelde karşılaştırır — yalnız yükleme + çıkarım, eğitim yok.
# Kullanım: scripts/kalliope_karsilastir.sh <yeni: ckpt-*.tar | run dizini> [taban run=runs/kalliope_v4] [tokenizer dizini]
#   MAX_PER_CAT=10 (eval.dialog kategori başına; 10 kategori), DEVICE=auto
set -euo pipefail
cd "$(dirname "$0")/.."
P="${NYXZOS_PYTHON:-.venv/bin/python}"
NEW="${1:?yeni kayıt: ckpt-*.tar veya run dizini}"
BASE="${2:-runs/kalliope_v4}"
TOK="${3:-$BASE/tokenizer}"
MAX_PER_CAT="${MAX_PER_CAT:-10}"
DEVICE="${DEVICE:-auto}"

if [[ "$NEW" == *.tar ]]; then
  STEP=$(basename "$NEW" | sed -E 's/^ckpt-0*([0-9]+)-.*/\1/')
  RUN="runs/kalliope_v5_${STEP}"
  [ -d "$RUN" ] || "$P" -m nyxzos import-run --archive "$NEW" --tokenizer "$TOK" --out "$RUN" >/dev/null
else
  RUN="$NEW"
fi
OUT="runs/karsilastirma/$(basename "$BASE")__$(basename "$RUN")"
mkdir -p "$OUT"
echo "taban: $BASE | yeni: $RUN | çıktı: $OUT"

# 1) Dil modeli ölçütleri (NLL, bits/byte, perplexity) + aynı istemlerde yan yana üretim
"$P" -m nyxzos.eval.lm --compare "$BASE" "$RUN" --device "$DEVICE" --out "$OUT/lm" >/dev/null

# 2) Diyalog değerlendirmesi (aynı sabit set, iki model)
for R in "$BASE" "$RUN"; do
  "$P" -m nyxzos.eval.dialog --run "$R" --out "$OUT/dialog_$(basename "$R")" --max-per-cat "$MAX_PER_CAT" >/dev/null
done

# 3) Özet: eğitimdeki val kaybı (aynı val shard'ları), adım, token + diyalog ölçütleri + tekrar kontrollü örnek cevaplar
"$P" - "$BASE" "$RUN" "$OUT" "$DEVICE" <<'PY'
import json, sys
from pathlib import Path
from nyxzos.cli.chat import make_expert_callable
from nyxzos.cli.common import load_run

base, run, out, device = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]

def state(r):
    gen = r / (r / "LATEST").read_text().strip()
    s = json.loads((gen / "state.json").read_text())
    return {"adim": s.get("step"), "token": s.get("tokens_seen") or s["step"] * 16384,
            "val_loss_son": s.get("val_loss_last"), "train_loss": s.get("train_loss")}

def dialog(r):
    d = json.loads((out / f"dialog_{r.name}" / "dialog.json").read_text())["overall"]
    keep = ("em", "f1", "loop_heuristic_ratio", "repeated_answer_ratio", "role_confusion_ratio",
            "question_repeat_ratio", "nonsense_heuristic_ratio")
    return {k: d.get(k) for k in keep}

prompts = ["Türkiye'nin başkenti neresidir?", "Bugün hava çok güzel, ben de", "Merhaba, nasılsın?",
           "Fotosentez nedir? Kısaca açıkla.", "Bir haftada kaç gün vardır?"]
gen_kw = dict(max_new_tokens=60, temperature=0.7, top_p=0.9, repetition_penalty=1.15, no_repeat_ngram_size=4, seed=0)
ornek = {}
for r in (base, run):
    fn = make_expert_callable(load_run(r, device=device), **gen_kw)
    ornek[r.name] = {p: fn(p)[:300] for p in prompts}
rapor = {"taban": {"run": str(base), **state(base), "diyalog": dialog(base)},
         "yeni": {"run": str(run), **state(run), "diyalog": dialog(run)},
         "uretim_ayarlari": gen_kw, "ornek_cevaplar": ornek,
         "not": "val_loss_son eğitim sırasındaki aynı val shard'larından; eval.lm metni ve diyalog seti sabit. "
                "Otomatik ölçütler insan değerlendirmesinin yerini tutmaz (human_review.csv)."}
(out / "ozet.json").write_text(json.dumps(rapor, ensure_ascii=False, indent=1), encoding="utf-8")
for k in ("taban", "yeni"):
    r = rapor[k]
    print(f"{k:5} adım {r['adim']} | val {r['val_loss_son']} | F1 {r['diyalog']['f1']:.3f} | döngü {r['diyalog']['loop_heuristic_ratio']:.2f} | tekrar {r['diyalog']['repeated_answer_ratio']:.2f}")
print("ayrıntı:", out / "ozet.json", "|", out / "lm")
PY
