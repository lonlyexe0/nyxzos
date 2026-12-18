#!/usr/bin/env bash
# NYXZOS'u yerelde çalıştır (M5/CPU, küçük duman modeli).
#   ./calistir.sh            → gerekirse duman eğitimi (runs/demo), sonra ana beyin (yönlendirici + doğrulayıcı) ile sohbet
#   ./calistir.sh egit       → runs/demo'yu sıfırdan eğit
#   ./calistir.sh test       → pytest + uçtan uca kesinti/devam testi
#   ./calistir.sh dur        → arka planda kalan eğitim süreçlerini durdur
set -euo pipefail
cd "$(dirname "$0")"
P=.venv/bin/python
RUN=runs/demo
egit() {
  rm -rf "$RUN"
  "$P" -m nyxzos.train --model configs/model/smoke.yaml --train configs/train/smoke.yaml \
       --data tests/fixtures/tiny_corpus.txt --out "$RUN"
}
case "${1:-}" in
  dur)  pkill -f "nyxzos.train" && echo "durduruldu" || echo "çalışan eğitim yok" ;;
  egit) egit ;;
  test) "$P" -m pytest && scripts/smoke_e2e.sh ;;
  *)    [ -f "$RUN/LATEST" ] || egit
        "$P" -m nyxzos.cli.chat --brain --dil-run "$RUN" --mat-run "$RUN" ;;
esac
