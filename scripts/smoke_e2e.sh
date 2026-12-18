#!/usr/bin/env bash
# Uçtan uca duman testi (M5/CPU): eğit → SIGKILL ile kes → aynı komutla devam → üret.
set -euo pipefail
cd "$(dirname "$0")/.."
P=.venv/bin/python
OUT=${1:-runs/smoke_e2e}
DEV=${DEV:-cpu}
rm -rf "$OUT"
CMD=("$P" -m nyxzos.train --model configs/model/smoke.yaml --train configs/train/smoke.yaml
     --data tests/fixtures/tiny_corpus.txt --out "$OUT" --device "$DEV")
"${CMD[@]}" > "$OUT.log1" 2>&1 &
PID=$!
for _ in $(seq 1 600); do
  if [ -f "$OUT/LATEST" ] && [ "$(cat "$OUT/LATEST")" != "gen-00000050" ]; then break; fi
  sleep 0.5
done
kill -9 "$PID" 2>/dev/null || true; wait "$PID" 2>/dev/null || true
echo "KESİLDİ: LATEST=$(cat "$OUT/LATEST")  son log: $(tail -1 "$OUT/log.jsonl")"
"${CMD[@]}" 2>&1 | tail -1
echo "DEVAM SONRASI LATEST=$(cat "$OUT/LATEST")"
"$P" -m nyxzos.cli.generate --run "$OUT" --prompt "Soru: 7 + 5 kaç eder?" --max-new 40 --temperature 0 
