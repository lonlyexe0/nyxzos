#!/usr/bin/env bash
# NYXZOS'u yerelde çalıştır (M5/CPU, küçük duman modeli).
#   ./calistir.sh            → gerekirse duman eğitimi (runs/demo), sonra yerel web arayüzü (tarayıcı açar, Ctrl+C ile durur)
#   ./calistir.sh --plain    → eski terminal sohbeti (ana beyin + yönlendirici/doğrulayıcı)
#   ./calistir.sh egit       → runs/demo'yu sıfırdan eğit
#   ./calistir.sh test       → pytest + uçtan uca kesinti/devam testi
#   ./calistir.sh dur        → arka planda kalan eğitim ve arayüz sunucusu süreçlerini durdur
set -euo pipefail
cd "$(dirname "$0")"

if [ -x ".venv/bin/python" ]; then
  P=".venv/bin/python"
elif [ -n "${NYXZOS_PYTHON:-}" ] && [ -x "$NYXZOS_PYTHON" ]; then
  P="$NYXZOS_PYTHON"
else
  echo "Hata: .venv/bin/python bulunamadı. Kurulum için README.md'ye bakın." >&2
  exit 1
fi

RUN=runs/demo
BRAIN_CFG=configs/brain_demo.yaml
UI_DB=runs/ui.db
UI_PORT="${NYXZOS_UI_PORT:-8765}"

egit() {
  rm -rf "$RUN"
  "$P" -m nyxzos.train --model configs/model/smoke.yaml --train configs/train/smoke.yaml \
       --data tests/fixtures/tiny_corpus.txt --out "$RUN"
}

check_port_free() {
  if ! [[ "$UI_PORT" =~ ^[0-9]+$ ]] || [ "$UI_PORT" -lt 1 ] || [ "$UI_PORT" -gt 65535 ]; then
    echo "Hata: Geçersiz port numarası: ${UI_PORT} (1–65535 arasında olmalı)." >&2
    exit 2
  fi
  "$P" - "$UI_PORT" <<'PY'
import socket, sys
port = int(sys.argv[1])
probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
try:
    if probe.connect_ex(("127.0.0.1", port)) == 0:
        sys.exit(1)
finally:
    probe.close()
srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
try:
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port))
except OSError:
    sys.exit(1)
finally:
    srv.close()
PY
}

dur() {
  local stopped=0
  if pkill -f "[Pp]ython.*-m nyxzos\.train" 2>/dev/null; then
    echo "durduruldu: nyxzos.train"
    stopped=1
  fi
  if pkill -f "[Pp]ython.*-m nyxzos\.ui" 2>/dev/null; then
    echo "durduruldu: nyxzos.ui"
    stopped=1
  fi
  if [ "$stopped" -eq 0 ]; then
    echo "çalışan eğitim veya arayüz sunucusu yok"
  fi
}

ui() {
  [ -f "$RUN/LATEST" ] || egit
  if ! check_port_free; then
    echo "Hata: 127.0.0.1:${UI_PORT} portu dolu (başka bir NYXZOS arayüzü veya uygulama çalışıyor olabilir)." >&2
    echo "  Durdurmak için:    ./calistir.sh dur" >&2
    echo "  Farklı port için:  NYXZOS_UI_PORT=8766 ./calistir.sh" >&2
    echo "  Terminal sohbeti:  ./calistir.sh --plain" >&2
    exit 1
  fi
  mkdir -p runs
  echo "NYXZOS arayüzü açılıyor: http://127.0.0.1:${UI_PORT}/ (durdurmak için Ctrl+C)"
  if [ "$UI_PORT" = "8765" ]; then
    "$P" -m nyxzos.ui --config "$BRAIN_CFG" --db "$UI_DB" --open
  else
    "$P" -m nyxzos.ui --config "$BRAIN_CFG" --db "$UI_DB" --port "$UI_PORT" --open
  fi
}

case "${1:-}" in
  dur)
    dur
    ;;
  egit)
    egit
    ;;
  test)
    "$P" -m pytest && scripts/smoke_e2e.sh
    ;;
  --plain)
    [ -f "$RUN/LATEST" ] || egit
    "$P" -m nyxzos.cli.chat --brain --dil-run "$RUN" --mat-run "$RUN"
    ;;
  -h|--help|help)
    sed -n '2,7p' "$0"
    ;;
  "")
    ui
    ;;
  *)
    echo "Bilinmeyen komut: $1" >&2
    sed -n '2,7p' "$0" >&2
    exit 2
    ;;
esac
