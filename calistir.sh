#!/usr/bin/env bash
# NYXZOS'u yerelde çalıştır (M5/CPU, küçük duman modeli).
#   ./calistir.sh            → gerekirse duman eğitimi (runs/demo), sonra yerel web arayüzü (tarayıcı açar, Ctrl+C ile durur)
#   ./calistir.sh --plain    → eski terminal sohbeti (ana beyin + yönlendirici/doğrulayıcı)
#   ./calistir.sh egit       → runs/demo'yu sıfırdan eğit
#   ./calistir.sh --model RUN [--mat MAT] [--plain] → Colab dil run'ını yükle ve aç
#   ./calistir.sh test       → pytest + uçtan uca kesinti/devam testi
#   ./calistir.sh dur        → arka planda kalan eğitim ve arayüz sunucusu süreçlerini durdur
set -euo pipefail
cd "$(dirname "$0")"

if [ -n "${NYXZOS_PYTHON:-}" ] && [ -x "$NYXZOS_PYTHON" ]; then
  P="$NYXZOS_PYTHON"
elif [ -x ".venv/bin/python" ]; then
  P=".venv/bin/python"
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
  if pkill -f "[Pp]ython.*-m nyxzos\.train( |$)" 2>/dev/null; then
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
  # Gerçek Kalliope (V5 27,5k) yerelde varsa V5 beyni varsayılan; yoksa demo (eğitilir)
  if [ -f runs/kalliope_v5_27500/LATEST ] && [ -f configs/brain_v5.yaml ] && [ -z "${NYXZOS_DEMO:-}" ]; then
    BRAIN_CFG=configs/brain_v5.yaml
    echo "Model: Kalliope V5 27,5k (configs/brain_v5.yaml) — demo için NYXZOS_DEMO=1"
  else
    [ -f "$RUN/LATEST" ] || egit
  fi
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

validate_run() {
  local label="$1" path="$2" latest generation
  if [ ! -d "$path" ]; then
    echo "Hata: $label run dizini bulunamadı: $path" >&2
    return 1
  fi
  path="$(cd "$path" && pwd -P)"
  if [ ! -f "$path/tokenizer/tokenizer.json" ]; then
    echo "Hata: $label run tokenizer/tokenizer.json içermiyor: $path" >&2
    return 1
  fi
  if [ ! -f "$path/LATEST" ]; then
    echo "Hata: $label run içinde LATEST checkpoint işaretçisi yok: $path" >&2
    return 1
  fi
  latest="$(tr -d '\r\n' < "$path/LATEST")"
  if [[ ! "$latest" =~ ^gen-[A-Za-z0-9_-]+$ ]]; then
    echo "Hata: $label run LATEST bozuk: $path/LATEST" >&2
    return 1
  fi
  generation="$path/$latest"
  if [ ! -f "$generation/COMPLETE" ] || [ ! -f "$generation/manifest.sha256" ] || \
     [ ! -f "$generation/state.json" ] || [ ! -f "$generation/model.safetensors" ]; then
    echo "Hata: $label run checkpoint eksik veya tamamlanmamış: $generation" >&2
    return 1
  fi
  printf '%s\n' "$path"
}

model_mode() {
  local model_run="" mat_run="runs/demo" plain=0
  while [ "$#" -gt 0 ]; do
    case "$1" in
      --model)
        [ "$#" -ge 2 ] || { echo "Hata: --model için run yolu gerekli." >&2; return 2; }
        model_run="$2"; shift 2 ;;
      --mat)
        [ "$#" -ge 2 ] || { echo "Hata: --mat için run yolu gerekli." >&2; return 2; }
        mat_run="$2"; shift 2 ;;
      --plain) plain=1; shift ;;
      -h|--help|help) sed -n '2,10p' "$0"; return 0 ;;
      *) echo "Hata: --model kullanımı bilinmiyor: $1" >&2; return 2 ;;
    esac
  done
  [ -n "$model_run" ] || { echo "Hata: --model <run_yolu> gerekli." >&2; return 2; }
  model_run="$(validate_run 'Dil' "$model_run")" || return $?
  mat_run="$(validate_run 'Mat' "$mat_run")" || return $?
  mkdir -p runs
  if [ "$plain" -eq 1 ]; then
    exec "$P" -m nyxzos.cli.chat --brain --dil-run "$model_run" --mat-run "$mat_run" \
      --memory runs/demo_mem.db --device auto
  fi

  TEMP_BRAIN_CFG="$(mktemp "${TMPDIR:-/tmp}/nyxzos-brain.XXXXXX")"
  trap 'rm -f "$TEMP_BRAIN_CFG"' EXIT
  "$P" - "$TEMP_BRAIN_CFG" "$model_run" "$mat_run" "$PWD/runs/demo_mem.db" <<'PY'
import json, pathlib, sys
config, dil, mat, memory = map(pathlib.Path, sys.argv[1:])
config.write_text(
    "dil_run: " + json.dumps(str(dil)) + "\n" +
    "mat_run: " + json.dumps(str(mat)) + "\n" +
    "tool_mode: arac\n" + "memory_db: " + json.dumps(str(memory)) + "\n" +
    "curiosity: true\n",
    encoding="utf-8",
)
PY
  if ! check_port_free; then
    echo "Hata: 127.0.0.1:${UI_PORT} portu dolu (başka bir NYXZOS arayüzü veya uygulama çalışıyor olabilir)." >&2
    echo "  Durdurmak için:    ./calistir.sh dur" >&2
    echo "  Farklı port için:  NYXZOS_UI_PORT=8766 ./calistir.sh --model '$model_run'" >&2
    echo "  Terminal sohbeti:  ./calistir.sh --model '$model_run' --plain" >&2
    return 1
  fi
  echo "NYXZOS Colab run arayüzü açılıyor: http://127.0.0.1:${UI_PORT}/ (durdurmak için Ctrl+C)"
  "$P" -m nyxzos.ui --config "$TEMP_BRAIN_CFG" --db "$UI_DB" --port "$UI_PORT" --open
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
    # arayüzle AYNI seçim: yerelde V5 27,5k varsa brain_v5 (kapı/sohbet kalıbı/hafıza/Pandora), yoksa demo
    if [ -f runs/kalliope_v5_27500/LATEST ] && [ -f configs/brain_v5.yaml ] && [ -z "${NYXZOS_DEMO:-}" ]; then
      "$P" -m nyxzos.cli.chat --brain --config configs/brain_v5.yaml
    else
      [ -f "$RUN/LATEST" ] || egit
      "$P" -m nyxzos.cli.chat --brain --dil-run "$RUN" --mat-run "$RUN"
    fi
    ;;
  --model)
    model_mode "$@"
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
