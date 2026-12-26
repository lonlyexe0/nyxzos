#!/usr/bin/env bash
# SFT checkpoint'ini taban Kalliope ile aynı paket üzerinden değerlendirir.
# Usage: scripts/sft_sonrasi.sh <sft-run-or-ckpt.tar> [base-run]
set -euo pipefail
cd "$(dirname "$0")/.."

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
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
MAX_PER_CAT="${NYXZOS_SFT_PER_CATEGORY:-30}"
if (( MAX_PER_CAT < 30 )); then MAX_PER_CAT=30; fi
EVAL_SEED="${NYXZOS_SFT_EVAL_SEED:-1234}"
MAX_NEW="${NYXZOS_SFT_MAX_NEW:-48}"
for spec in "base:$BASE" "sft:$RUN"; do
  label="${spec%%:*}"
  path="${spec#*:}"
  "$P" -m nyxzos.eval.dialog --run "$path" --out "$OUT/dialog_$label" --data "$EVAL_DATA" \
    --max-per-cat "$MAX_PER_CAT" --min-per-cat 30 --max-new "$MAX_NEW" --seed "$EVAL_SEED" --calibrate
done

# Blind paired review: A/B position is deterministic but randomized per prompt; the mapping is kept in a separate key.
"$P" - "$OUT/dialog_base/dialog.json" "$OUT/dialog_sft/dialog.json" "$OUT/human_review_ab.csv" "$EVAL_SEED" <<'PY'
import json, os, sys
from pathlib import Path
from nyxzos.eval.dialog import write_blind_ab_csv
base, sft, out = (Path(value) for value in sys.argv[1:4])
seed = int(sys.argv[4])
write_blind_ab_csv(json.loads(base.read_text(encoding="utf-8")),
                   json.loads(sft.read_text(encoding="utf-8")), out, seed=seed)
PY

BRAINC="${NYXZOS_SFT_BRAIN_CONFIG:-configs/brain_v5.yaml}"
"$P" - "$BRAINC" "$RUN" "$OUT" <<'PY'
import json, os, sys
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
for key, spec in experts_cfg.items():
    if isinstance(spec, str):
        spec = experts_cfg[key] = {"run": spec}
    if isinstance(spec, dict) and spec.get("run"):
        spec["run"] = abs_config_path(spec["run"])
if isinstance(experts_cfg.get("dil"), dict):
    experts_cfg["dil"]["run"] = str(sft_run)
    experts_cfg["dil"].pop("ckpt", None)
    cfg.pop("dil_run", None)
else:
    cfg["dil_run"] = str(sft_run)
cfg.pop("dil_ckpt", None)
cfg["memory_db"] = str(out / "scenario_memory.sqlite")
cfg["persona_db"] = str(out / "scenario_persona.sqlite")
brain_config = out / "brain_scenarios.yaml"
brain_config.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
mat_spec = experts_cfg.get("mat")
mat_run = mat_spec.get("run") if isinstance(mat_spec, dict) else cfg.get("mat_run")
mat_ckpt = mat_spec.get("ckpt") if isinstance(mat_spec, dict) else cfg.get("mat_ckpt")

def usable_run(value):
    if not isinstance(value, str):
        return False
    path = Path(value)
    if not path.is_dir() or not (path / "tokenizer" / "tokenizer.json").is_file():
        return False
    from nyxzos.train.checkpoint import latest_checkpoint, verify_generation
    if mat_ckpt:
        return verify_generation(path / mat_ckpt)
    return latest_checkpoint(path) is not None
mat_missing = not usable_run(mat_run)
if mat_missing:
    print(f"mat atlandı (uzman yok): {mat_run}, checkpoint={mat_ckpt}", file=sys.stderr)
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
    from nyxzos.orchestrator.user_memory import extract_user_facts, remember
    remember(memory, extract_user_facts("Adım Ali."), turn="sft_sonrasi_sabit_senaryo")

scenarios = [
    ("selam", ["Selam!"], {"dil"}),
    ("adim_ali_neydi", ["Adım neydi?"], {"dil"}),
    ("baskent", ["Türkiye'nin başkenti neresidir?"], {"dil"}),
    ("fizik_zinciri", ["Kütlesi 5 kg cisim 10 m'den bırakılırsa kaç saniyede düşer?"], {"mat", "fizik"}),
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
import json, os, sys
from pathlib import Path
base, run, out, rc = sys.argv[1], sys.argv[2], Path(sys.argv[3]), int(sys.argv[4])
forgetting = json.loads((out / "forgetting.json").read_text(encoding="utf-8"))
dialog_base = json.loads((out / "dialog_base" / "dialog.json").read_text(encoding="utf-8"))
dialog_sft = json.loads((out / "dialog_sft" / "dialog.json").read_text(encoding="utf-8"))
brain = json.loads((out / "brain_scenarios.json").read_text(encoding="utf-8"))
from nyxzos.train.learn import decide, knowledge_items, knowledge_score, load_policy, load_pool

policy = load_policy("configs/learn_policy.yaml")
before = dict(forgetting["before"])
after = dict(forgetting["after"])
before["dialog_v5"] = {"abstain": dialog_base.get("abstain", {})}
after["dialog_v5"] = {"abstain": dialog_sft.get("abstain", {})}
pool_path = os.environ.get("NYXZOS_LEARN_POOL")
learn_decision = None
if pool_path:
    pool_for_eval = Path(pool_path)
    package_path = os.environ.get("NYXZOS_SFT_PACKAGE")
    if package_path:
        from nyxzos.colab.__main__ import _combine_sft2_learn_pool
        combined = out / "learn_eval_pool.jsonl"
        _combine_sft2_learn_pool(pool_for_eval, Path(package_path), combined)
        pool_for_eval = combined
    pool_records = load_pool(pool_for_eval)["records"]
    learn_items = knowledge_items(pool_records)
    if not learn_items:
        raise SystemExit("onayli havuzda puanlanabilir bilgi sorusu yok; kabul karari verilemez")
    before["yeni_bilgi"] = knowledge_score(Path(base), learn_items, device="auto",
        max_new=int(policy["eval"]["max_new"]), f1_correct=float(policy["accept"]["new_knowledge"]["f1_correct"]))
    after["yeni_bilgi"] = knowledge_score(Path(run), learn_items, device="auto",
        max_new=int(policy["eval"]["max_new"]), f1_correct=float(policy["accept"]["new_knowledge"]["f1_correct"]))
    learn_decision = decide(before, after, policy)
    decision = "accept" if learn_decision["accepted"] else (
        "rollback" if learn_decision["eski_gorevler"]["decision"] == "rollback" else "review")
    accepted = bool(learn_decision["accepted"])
    decision_rule = "NYXZOS learn kabul kurali: yeni bilgi Wilson ayrik + eski gorev/esik + gereksiz reddetme"
else:
    old_tasks = forgetting["comparison"]
    decision = "rollback" if old_tasks["decision"] == "rollback" else "review"
    accepted = False
    decision_rule = "NYXZOS_LEARN_POOL yok; yeni bilgi Wilson kapisi olculemedi, otomatik kabul yok"
    learn_decision = {"accepted": False, "eski_gorevler": old_tasks, "nedenler": ["NYXZOS_LEARN_POOL verilmedi; yeni bilgi ölçümü yapılamadı"]}
from nyxzos.train.checkpoint import latest_checkpoint
from nyxzos.train.versions import record_version
run_dir = Path(run).resolve()
base_dir = Path(base).resolve()
candidate = latest_checkpoint(run_dir)
parent_generation = latest_checkpoint(base_dir)
if candidate is not None:
    record_version(run_dir, candidate.resolve(), evaluation={"decision": decision, "learn_decision": learn_decision,
                   "source": "sft_sonrasi.learn_policy"}, accepted=accepted,
                   parent=parent_generation.name if parent_generation else None)
limits = policy["accept"]["old_tasks"]
rule = (f"learn: yeni bilgi Wilson ayrik; dusus <= {limits['accept_max_drop']} puan; "
        f"{limits['accept_max_drop']}–{limits['review_max_drop']} inceleme; "
        f"> {limits['review_max_drop']} ayni sinav, esit N >= 1570 ve Wilson ayriksa rollback")
payload = {
    "schema_version": 1, "base_run": base, "sft_run": run,
    "recommendation": {"decision": decision, "accepted": accepted, "rule": rule,
                       "decision_rule": decision_rule,
                       "warnings": (learn_decision.get("eski_gorevler", {}).get("warnings", []) +
                                    learn_decision.get("nedenler", []))},
    "learn_decision": learn_decision,
    "forgetting": {"val_ppl": (learn_decision.get("eski_gorevler", {}).get("val_ppl") or
                                forgetting["comparison"]["val_ppl"]), "urania_value_distinct": after["math_aracsiz"],
    "eval_v5_only_model": (dialog_sft.get("cevap_turleri") or {}).get("genel", {}).get("yalniz_model"),
                   "abstain": dialog_sft.get("abstain"),
                   "abstain_calibration": dialog_sft.get("abstain_kalibrasyon"),
                   "full_report": str(out / "forgetting.json")},
    "dialog": {"base": dialog_base["overall"], "sft": dialog_sft["overall"],
               "seed": dialog_sft.get("seed", int(os.environ.get("NYXZOS_SFT_EVAL_SEED", "1234"))),
               "per_category_minimum": 30,
               "answer_kinds": dialog_sft.get("cevap_turleri"),
               "sft_abstain": dialog_sft.get("abstain"),
               "sft_abstain_calibration": dialog_sft.get("abstain_kalibrasyon")},
    "human_review_ab": str(out / "human_review_ab.csv"),
    "brain_scenarios": brain,
}
(out / "ozet.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print(f"Öneri: {decision} (kabul={str(accepted).lower()}); "
      f"val PPL oranı={(learn_decision.get('eski_gorevler', {}).get('val_ppl') or {}).get('ratio')}; "
      f"dialog F1 taban→SFT={dialog_base['overall'].get('f1')}→{dialog_sft['overall'].get('f1')}; "
      f"Brain senaryoları={len(brain)}; forgetting_rc={rc}")
print(f"Rapor: {out / 'ozet.json'}")
PY
