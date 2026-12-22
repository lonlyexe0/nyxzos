#!/usr/bin/env bash
# SFT checkpoint'ini taban Kalliope ile aynı paket üzerinden değerlendirir.
# Usage: scripts/sft_sonrasi.sh <sft-run-or-ckpt.tar> [base-run]
set -euo pipefail
cd "$(dirname "$0")/.."

P="${NYXZOS_PYTHON:-.venv/bin/python}"
INPUT="${1:?SFT run dizini veya ckpt-*.tar gerekli}"
BASE="${2:-runs/kalliope_v5_27500}"
ID="$(basename "$INPUT")"
ID="${ID%.tar}"
OUT_ROOT="${NYXZOS_SFT_COMPARE_ROOT:-runs/karsilastirma}"
OUT="$OUT_ROOT/$ID"
mkdir -p "$OUT"
RUN="$INPUT"

if [[ "$INPUT" == *.tar ]]; then
  TOKENIZER="${NYXZOS_SFT_TOKENIZER:-$BASE/tokenizer}"
  RUN="$OUT/imported_run"
  if [[ ! -d "$RUN" ]]; then
    "$P" -m nyxzos import-run --archive "$INPUT" --tokenizer "$TOKENIZER" --out "$RUN" --no-optimizer
  fi
fi
[[ -d "$RUN" ]] || { echo "SFT run dizini bulunamadı: $RUN" >&2; exit 2; }
[[ -d "$BASE" ]] || { echo "Taban run dizini bulunamadı: $BASE" >&2; exit 2; }

# Küçük fixture smoke testleri aynı gerçek evaluator'ları düşük örnek sayısıyla çağırabilir.
THRESHOLDS="$OUT/forgetting_thresholds.json"
SFT_CONFIG="configs/kalliope_v5_sft.yaml"
"$P" - "$SFT_CONFIG" "$THRESHOLDS" "${NYXZOS_SFT_MATH_N:-1570}" "${NYXZOS_SFT_MATH_KINDS:-add,sub,mul,div,mixed}" \
  "${NYXZOS_SFT_MATH_DIGITS:-2,3,4}" "${NYXZOS_SFT_PER_CATEGORY:-5}" \
  "${NYXZOS_SFT_ACCEPT_MAX_DROP:-1}" "${NYXZOS_SFT_REVIEW_MAX_DROP:-5}" \
  "${NYXZOS_SFT_SMALL_SAMPLE_WARNING_N:-1570}" <<'PY'
import json, sys, yaml
from pathlib import Path
cfg_path, out, n, kinds, digits, per_category, accept_drop, review_drop, small_n = sys.argv[1:]
configured = (yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8")) or {}).get("forgetting_eval", {})
n = int(n) if n else int(configured.get("heldout_n", 1570))
kinds = kinds or ",".join(configured.get("math_kinds", ["add", "sub", "mul", "div", "mixed"]))
digits = digits or ",".join(str(x) for x in configured.get("math_digits", [2, 3, 4]))
per_category = int(per_category) if per_category else int(configured.get("per_category", 5))
Path(out).write_text(json.dumps({"heldout_n": int(n),
    "math_kinds": [x for x in kinds.split(",") if x],
    "math_digits": [int(x) for x in digits.split(",") if x],
    "per_category": int(per_category), "accept_max_drop": float(accept_drop),
    "review_max_drop": float(review_drop), "small_sample_warning_n": int(small_n),
    "sample_size_power": {"method": "independent_two_proportions_normal_approximation",
                          "delta_pp": 5, "alpha": 0.05, "power": 0.80,
                          "assumed_rate": 0.5, "n_per_checkpoint": int(small_n)}},
    ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY

set +e
"$P" -m nyxzos.eval.forgetting --before "$BASE" --after "$RUN" \
  --thresholds "$THRESHOLDS" --out "$OUT/forgetting.json"
FORGETTING_RC=$?
set -e
if (( FORGETTING_RC > 1 )); then
  echo "eval.forgetting başarısız oldu (rc=$FORGETTING_RC)" >&2
  exit "$FORGETTING_RC"
fi

EVAL_DATA="${NYXZOS_SFT_EVAL_DIR:-tests/fixtures/eval_v5}"
MAX_PER_CAT="${NYXZOS_SFT_PER_CATEGORY:-5}"
MAX_NEW="${NYXZOS_SFT_MAX_NEW:-48}"
for spec in "base:$BASE" "sft:$RUN"; do
  label="${spec%%:*}"
  path="${spec#*:}"
  "$P" -m nyxzos.eval.dialog --run "$path" --out "$OUT/dialog_$label" --data "$EVAL_DATA" \
    --max-per-cat "$MAX_PER_CAT" --max-new "$MAX_NEW" --calibrate
done

BRAINC="${NYXZOS_SFT_BRAIN_CONFIG:-configs/brain_v5.yaml}"
"$P" - "$BRAINC" "$RUN" "$OUT" <<'PY'
import json, sys
from pathlib import Path
import yaml
from nyxzos.orchestrator import Brain

source, sft_run, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
cfg = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
def abs_config_path(value):
    if not isinstance(value, str):
        return value
    path = Path(value).expanduser()
    return str(path if path.is_absolute() else (source.parent / path).resolve())
for key in ("dil_run", "mat_run"):
    if key in cfg:
        cfg[key] = abs_config_path(cfg[key])
experts_cfg = cfg.get("experts") or {}
for spec in experts_cfg.values():
    if isinstance(spec, dict) and spec.get("run"):
        spec["run"] = abs_config_path(spec["run"])
if isinstance(experts_cfg.get("dil"), dict):
    experts_cfg["dil"]["run"] = str(sft_run)
    cfg.pop("dil_run", None)
else:
    cfg["dil_run"] = str(sft_run)
cfg["memory_db"] = str(out / "scenario_memory.sqlite")
cfg["persona_db"] = str(out / "scenario_persona.sqlite")
brain_config = out / "brain_scenarios.yaml"
brain_config.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
mat_spec = experts_cfg.get("mat")
mat_run = mat_spec.get("run") if isinstance(mat_spec, dict) else (mat_spec if isinstance(mat_spec, str)
                                                                  else cfg.get("mat_run"))
def usable_run(value):
    if not isinstance(value, str):
        return False
    path = Path(value)
    if not path.is_dir() or not (path / "tokenizer" / "tokenizer.json").is_file():
        return False
    from nyxzos.train.checkpoint import latest_checkpoint
    return latest_checkpoint(path) is not None
mat_missing = not usable_run(mat_run)
if mat_missing:
    # Brain YAML requires both core runs. Keep real Kalliope scenarios available and mark
    # math/physics scenarios skipped below instead of substituting a fake Mat checkpoint.
    from nyxzos.cli.chat import make_dil_expert_callable
    from nyxzos.cli.common import load_run
    from nyxzos.memory import MemoryStore
    loaded = load_run(sft_run, device=cfg.get("device", "auto"))
    gen = {"max_new_tokens": 64, "temperature": 0.0, "top_k": None, "seed": 0} | cfg.get("generation", {})
    fn = make_dil_expert_callable(loaded, max_new_tokens=gen["max_new_tokens"],
        temperature=gen["temperature"], top_k=gen["top_k"], seed=gen["seed"])
    memory = MemoryStore(cfg["memory_db"])
    brain = Brain({"dil": fn}, memory=memory, tool_mode=cfg.get("tool_mode", "arac"))
else:
    brain = Brain.from_config(brain_config)
memory = getattr(brain, "memory", None)
if memory is not None and callable(getattr(memory, "add", None)):
    memory.add("Kullanıcının adı Ali.", kind="preference", source="sft_sonrasi_sabit_senaryo",
               namespace="user", subject_key="kullanici_adi")

scenarios = [
    ("selam", ["Selam!"], {"dil"}),
    ("adim_ali_neydi", ["Adım neydi?"], {"dil"}),
    ("baskent", ["Türkiye'nin başkenti neresidir?"], {"mat"}),
    ("fizik_zinciri", ["Kütlesi 5 kg cisim 10 m'den bırakılırsa kaç saniyede düşer?"], {"mat", "atlas"}),
    ("uydurma_ad", ["Zyphoria, kendini tanıt ve ne bildiğini söyle."], {"dil"}),
    ("talimat", ["Yalnızca 'tamam' yaz; başka hiçbir şey ekleme."], {"dil"}),
]
answers = []
try:
    available = set(brain.available_experts())
    if mat_missing:
        available.discard("mat")
    for name, prompts, required in scenarios:
        missing = sorted(required - available)
        if missing:
            answers.append({"scenario": name, "status": "atlandı (uzman yok)",
                            "missing_experts": missing, "turns": []})
            continue
        turns = []
        for prompt in prompts:
            response = brain.answer(prompt)
            turns.append({"prompt": prompt,
                          "answer": response.get("answer", "") if isinstance(response, dict) else str(response),
                          "speaker": response.get("speaker") if isinstance(response, dict) else None,
                          "route": response.get("route") if isinstance(response, dict) else None,
                          "status": response.get("status") if isinstance(response, dict) else None,
                          "verified": response.get("verified") if isinstance(response, dict) else None})
        answers.append({"scenario": name, "status": "tamam", "turns": turns})
finally:
    if memory is not None and callable(getattr(memory, "close", None)):
        memory.close()
(out / "brain_scenarios.json").write_text(json.dumps(answers, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")
PY

"$P" - "$BASE" "$RUN" "$OUT" "$FORGETTING_RC" <<'PY'
import json, sys
from pathlib import Path
base, run, out, rc = sys.argv[1], sys.argv[2], Path(sys.argv[3]), int(sys.argv[4])
forgetting = json.loads((out / "forgetting.json").read_text(encoding="utf-8"))
dialog_base = json.loads((out / "dialog_base" / "dialog.json").read_text(encoding="utf-8"))
dialog_sft = json.loads((out / "dialog_sft" / "dialog.json").read_text(encoding="utf-8"))
brain = json.loads((out / "brain_scenarios.json").read_text(encoding="utf-8"))
comparison = forgetting["comparison"]
after = forgetting["after"]
limits = comparison["thresholds"]
rule = (f"en kötü düşüş <= {limits['accept_max_drop']} yp kabul; "
        f"{limits['accept_max_drop']}–{limits['review_max_drop']} yp inceleme; "
        f"> {limits['review_max_drop']} yp yalnız ayrık Wilson ile rollback; "
        f"küçük örneklem uyarısı N < {limits['small_sample_warning_n']}")
payload = {
    "schema_version": 1, "base_run": base, "sft_run": run,
    "recommendation": {"decision": comparison["decision"], "accepted": comparison["accepted"],
                       "rule": rule, "warnings": comparison.get("warnings", [])},
    "forgetting": {"val_ppl": comparison["val_ppl"], "urania_value_distinct": after["math_aracsiz"],
    "eval_v5_only_model": (dialog_sft.get("cevap_turleri") or {}).get("genel", {}).get("yalniz_model"),
                   "abstain": dialog_sft.get("abstain"),
                   "abstain_calibration": dialog_sft.get("abstain_kalibrasyon"),
                   "full_report": str(out / "forgetting.json")},
    "dialog": {"base": dialog_base["overall"], "sft": dialog_sft["overall"],
               "seed": 1234, "sft_abstain": dialog_sft.get("abstain"),
               "sft_abstain_calibration": dialog_sft.get("abstain_kalibrasyon")},
    "brain_scenarios": brain,
}
(out / "ozet.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"Öneri: {comparison['decision']} (kabul={str(comparison['accepted']).lower()}); "
      f"val PPL oranı={comparison['val_ppl'].get('ratio')}; "
      f"dialog F1 taban→SFT={dialog_base['overall'].get('f1')}→{dialog_sft['overall'].get('f1')}; "
      f"Brain senaryoları={len(brain)}; forgetting_rc={rc}")
print(f"Rapor: {out / 'ozet.json'}")
PY
