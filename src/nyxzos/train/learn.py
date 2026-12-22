"""Kontrollü sürekli öğrenme hattı (V5.3): onaylı havuz → SFT dalı → önce/sonra eval → kabul kuralı → sürüm kaydı.

    python -m nyxzos learn --parent runs/kalliope_v5_27500 --pool runs/review_pool.sqlite --out runs/kalliope_learn1 \\
        --replay-data <türkçe_parquet_dizini> [--policy configs/learn_policy.yaml] [--steps N] [--device auto] [--dry-run]

Adımlar:
  1. Havuz: YALNIZ insan onaylı kayıtlar (ReviewPool.approved_records — consent=true; ya da pilot şemalı JSONL'de
     insan_onayi=true ve meta.review.consent=true). İnternetten ham bilgi canlı ağırlığa DOĞRUDAN GİRMEZ: kaynağı
     http(s) URL olan ve insan incelemesinden geçmemiş kayıt ya da onaysız satır varsa hat DURUR (sessizce atlanmaz).
  2. Karışım: data.sft_mix.build_sft_mix (programatik + el yazımı fixture + onaylı havuz "bağış" kaynağı); eğitimde
     %20 ön eğitim replay'i (E31 kararı; train --sft-replay-ratio, Parquet dizini zorunlu — politika açıkça 0 demedikçe).
  3. SFT AYRI dalda: train --sft --init-from <parent> --out <yeni run>; ebeveyn run'a yazılmaz (LATEST ve nesil
     özetleri önce/sonra doğrulanır).
  4. Eval paketi önce/sonra (aynı sabit paket): eval.forgetting (Urania değer-ayrık matematik, val ppl, eval_v5 dialog),
     eval.dialog yalnız-model ölçütleri + belirsizlik kapısı (doğru / gereksiz reddetme), havuzdaki yeni bilgi
     (onaylı kaydın son kullanıcı turu → beklenen cevap; F1 ≥ 0,5 doğru; Wilson %95).
  5. Kabul (politika, configs/learn_policy.yaml): yeni bilgi ↑ (en az min_gain_pp; require_wilson_separated →
     sonranın Wilson alt sınırı > öncenin üst sınırı) VE eski görevler compare_package_metrics ile kabul (en kötü
     düşüş ≤ accept_max_drop, Wilson muhafazakâr düşüş, ppl oranı, tekrar) VE gereksiz reddetme artışı ≤ eşik.
     Kabul → <out>/versions.json kaydı (accepted=true) + <out>/brain_onerisi.yaml (dil_run = yeni dal; mevcut
     configs/ dosyalarına DOKUNULMAZ). Ret → dal saklanır, versions.json'a accepted=false + <out>/RET.json neden;
     ebeveynin LATEST'i ve Brain yapılandırması değişmez.
--dry-run: 1–2 (+ SFT shard hazırlığı) ve plan; eğitim/eval yok. Rapor: <out>/learn_report.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

DEFAULT_POLICY: dict[str, Any] = {
    "replay_ratio": 0.20,                       # E31: SFT batch'lerinde ön eğitim replay payı
    "mix": {"total": None, "pool_ratio": 0.5, "synth_ratio": 0.35, "fixture_ratio": 0.15},
    "training": {"seq_len": 256, "micro_batch": 4, "grad_accum": 4, "peak_lr": 1e-4, "warmup_frac": 0.05,
                 "decay_frac": 0.2, "eval_every": 50, "ckpt_every": 50, "keep_last": 2, "seed": 1234,
                 "dtype": "float32", "log_every": 10, "total_steps": 200},
    "eval": {"per_category": 5, "heldout_n": 20, "math_kinds": ["add", "sub"], "math_digits": [2, 3],
             "dialog_per_category": 5, "max_new": 48, "abstain_threshold": 0.65},
    "accept": {"new_knowledge": {"required": True, "min_gain_pp": 10.0, "require_wilson_separated": True,
                                 "f1_correct": 0.5},
               "old_tasks": {"accept_max_drop": 1.0, "review_max_drop": 5.0, "max_ppl_ratio": 1.10,
                             "max_repeat_increase_pp": 2.0},
               "max_false_refusal_increase_pp": 5.0},
}


class LearnError(RuntimeError):
    pass


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def load_policy(path: str | Path | dict | None) -> dict[str, Any]:
    if path is None:
        return json.loads(json.dumps(DEFAULT_POLICY))
    if isinstance(path, dict):
        raw = path
    else:
        from nyxzos.common.config import load_yaml

        raw = load_yaml(Path(path)) or {}
    unknown = set(raw) - set(DEFAULT_POLICY)
    if unknown:
        raise LearnError(f"politika: bilinmeyen alanlar {sorted(unknown)}")
    pol = _merge(json.loads(json.dumps(DEFAULT_POLICY)), raw)
    r = pol["replay_ratio"]
    if not isinstance(r, (int, float)) or not 0 <= r < 1:
        raise LearnError("politika.replay_ratio [0, 1) aralığında olmalı")
    return pol


# ---------------------------------------------------------------------------------------------- 1. havuz
def _is_raw_web(rec: dict) -> bool:
    src = " ".join(str(rec.get(k) or "") for k in ("kaynak", "source", "origin")).lower()
    reviewed = bool(((rec.get("meta") or {}).get("review") or {}).get("consent"))
    return ("http://" in src or "https://" in src or "web" in str(rec.get("origin") or "").lower()) and not reviewed


def load_pool(pool: str | Path) -> dict[str, Any]:
    """{"records": onaylı kayıtlar, "kaynak", "reddedilen": [...]} — onaysız/ham web satır varsa LearnError."""
    from nyxzos.data.sft_schema import validate_pilot_record

    p = Path(pool)
    if not p.exists():
        raise LearnError(f"havuz bulunamadı: {p}")
    if p.suffix in (".sqlite", ".db", ".sqlite3"):
        from nyxzos.data.review_pool import ReviewPool

        with ReviewPool(p) as rp:
            recs = rp.approved_records()  # yalnız status=onayli ve consent
        kind = "review_pool"
    else:
        recs = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        kind = "jsonl"
    bad = []
    for i, r in enumerate(recs):
        why = None
        try:
            validate_pilot_record(r)
        except Exception as e:  # noqa: BLE001
            why = f"şema: {e}"
        if why is None and not (r.get("insan_onayi") is True and r.get("human_onayi", True) is True):
            why = "insan onayı yok"
        if why is None and kind == "jsonl" and not ((r.get("meta") or {}).get("review") or {}).get("consent"):
            why = "inceleme onayı (meta.review.consent) yok"
        if why is None and _is_raw_web(r):
            why = "ham internet kaynağı (incelenmemiş) — canlı ağırlığa doğrudan giremez"
        if why:
            bad.append({"index": i, "id": r.get("id"), "neden": why})
    if bad:
        raise LearnError(f"havuzda onaysız/uygunsuz {len(bad)} kayıt var (ilk: {bad[0]}); hat durduruldu")
    if not recs:
        raise LearnError("havuzda onaylı kayıt yok — öğrenilecek bir şey yok")
    return {"records": recs, "kaynak": kind, "path": str(p.resolve())}


def knowledge_items(records: list[dict]) -> list[dict]:
    """Onaylı kayıttan yeni bilgi sorusu: son kullanıcı turu → ardından gelen asistan cevabı."""
    items = []
    for r in records:
        msgs = r["messages"]
        for i in range(len(msgs) - 1, 0, -1):
            if msgs[i]["role"] == "assistant" and msgs[i - 1]["role"] == "user":
                items.append({"id": r["id"], "messages": msgs[: i], "question": msgs[i - 1]["content"],
                              "answer": msgs[i]["content"]})
                break
    return items


# ---------------------------------------------------------------------------------------------- yardımcılar
def _tree_digest(run: Path) -> str:
    """Ebeveynin dokunulmadığını kanıtlamak için LATEST + nesil manifestlerinin özeti."""
    h = hashlib.sha256()
    for f in sorted([run / "LATEST", *run.glob("gen-*/manifest.sha256"), *run.glob("gen-*/COMPLETE")]):
        if f.is_file():
            h.update(str(f.relative_to(run)).encode())
            h.update(f.read_bytes())
    return h.hexdigest()


def _write_yaml(path: Path, values: dict) -> None:
    import yaml

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(values, allow_unicode=True, sort_keys=False), encoding="utf-8")


def _wilson(k: int, n: int) -> list[float]:
    from nyxzos.eval.suite import rate_with_wilson

    return rate_with_wilson(k, n)["wilson_95_pct"]


# ---------------------------------------------------------------------------------------------- 4. eval
def knowledge_score(run: Path, items: list[dict], *, device: str, max_new: int, f1_correct: float) -> dict:
    from nyxzos.cli.chat import make_dil_expert_callable
    from nyxzos.cli.common import load_run
    from nyxzos.eval.dialog import _f1

    loaded = load_run(run, device=device)
    fn = make_dil_expert_callable(loaded, max_new_tokens=max_new, temperature=0.0, top_k=None, seed=0)
    rows, ok = [], 0
    for it in items:
        out = fn(it["question"], messages=it["messages"])
        f1 = _f1(out, it["answer"])
        good = f1 >= f1_correct
        ok += good
        rows.append({"id": it["id"], "f1": round(f1, 4), "dogru": good, "cevap": out[:300]})
    n = len(items)
    return {"n": n, "dogru": ok, "oran_pct": 100.0 * ok / n if n else 0.0, "wilson_95_pct": _wilson(ok, n),
            "satirlar": rows}


def dialog_package(run: Path, *, data_dir: Path, per_category: int, device: str, max_new: int,
                   threshold: float) -> dict:
    """eval.dialog: belirsizlik kapısı açık, sohbet kalıbı + alaka süzgeci açık; yalnız-model ölçütleri ve reddetme."""
    from nyxzos.eval.dialog import _make_brain, evaluate, load_dialog_items

    brain = _make_brain(run, {"mode": "abstain", "threshold": threshold}, device)
    brain.social = brain.reply_filter = True
    _answer = brain.answer
    brain.answer = lambda text, **kw: _answer(text, **({"max_new": max_new} | kw))
    rep = evaluate(brain, load_dialog_items(data_dir, per_category))
    g = rep["cevap_turleri"]["genel"]
    return {"abstain": {k: rep["abstain"][k] for k in ("dogru_reddetme", "gereksiz_reddetme", "n_bilinmeyen",
                                                        "n_diger")},
            "cevap_turleri": {k: g[k] for k in g if k.endswith("_n") or k.endswith("_oran")},
            "yalniz_model": g.get("yalniz_model"), "n": rep["count"]}


def evaluate_branch(run: Path, items: list[dict], pol: dict, *, device: str, data_dir: Path, text_path: Path) -> dict:
    from nyxzos.eval.forgetting import _evaluate_run_package

    ev = pol["eval"]
    pkg = _evaluate_run_package(run, data_dir=data_dir, text_path=text_path, per_category=int(ev["per_category"]),
                                heldout_n=int(ev["heldout_n"]), heldout_kinds=tuple(ev["math_kinds"]),
                                heldout_digits=tuple(int(d) for d in ev["math_digits"]), device=device)
    pkg["yeni_bilgi"] = knowledge_score(run, items, device=device, max_new=int(ev["max_new"]),
                                        f1_correct=float(pol["accept"]["new_knowledge"]["f1_correct"]))
    pkg["dialog_v5"] = dialog_package(run, data_dir=data_dir, per_category=int(ev["dialog_per_category"]),
                                      device=device, max_new=int(ev["max_new"]),
                                      threshold=float(ev["abstain_threshold"]))
    return pkg


def decide(before: dict, after: dict, pol: dict) -> dict:
    """Kabul kuralı: yeni bilgi ↑ (Wilson ayrık) VE eski görev düşüşü ≤ eşik VE gereksiz reddetme artışı ≤ eşik."""
    from nyxzos.eval.forgetting import compare_package_metrics

    acc = pol["accept"]
    old = compare_package_metrics(before, after, thresholds=dict(acc["old_tasks"]))
    nb, na = before["yeni_bilgi"], after["yeni_bilgi"]
    gain = na["oran_pct"] - nb["oran_pct"]
    nk = acc["new_knowledge"]
    separated = na["wilson_95_pct"][0] > nb["wilson_95_pct"][1]
    new_ok = (not nk["required"]) or (gain >= float(nk["min_gain_pp"]) and
                                      (separated or not nk["require_wilson_separated"]))
    fr_b = before["dialog_v5"]["abstain"]["gereksiz_reddetme"] or 0.0
    fr_a = after["dialog_v5"]["abstain"]["gereksiz_reddetme"] or 0.0
    fr_inc = 100.0 * (fr_a - fr_b)
    refusal_ok = fr_inc <= float(acc["max_false_refusal_increase_pp"])
    reasons = []
    if not new_ok:
        reasons.append(f"yeni bilgi artışı yetersiz: {gain:+.1f} yp (gerekli ≥ {nk['min_gain_pp']}"
                       + (", Wilson ayrık" if nk["require_wilson_separated"] else "") + f"; ayrık={separated})")
    if not old["accepted"]:
        reasons.append(f"eski görevler: {old['decision']} (en kötü düşüş {old['score_decision']['worst_drop']:.1f} yp "
                       f"'{old['score_decision']['worst_task']}', ppl oranı {old['val_ppl']['ratio']})")
    if not refusal_ok:
        reasons.append(f"gereksiz reddetme +{fr_inc:.1f} yp > {acc['max_false_refusal_increase_pp']}")
    accepted = new_ok and old["accepted"] and refusal_ok
    return {"accepted": accepted, "nedenler": reasons,
            "yeni_bilgi": {"once_pct": nb["oran_pct"], "sonra_pct": na["oran_pct"], "artis_pp": gain,
                           "once_wilson": nb["wilson_95_pct"], "sonra_wilson": na["wilson_95_pct"],
                           "wilson_ayrik": separated, "gecti": new_ok},
            "eski_gorevler": old, "gereksiz_reddetme": {"once": fr_b, "sonra": fr_a, "artis_pp": fr_inc,
                                                         "gecti": refusal_ok}}


# ---------------------------------------------------------------------------------------------- ana akış
def learn(parent: str | Path, pool: str | Path, out: str | Path, *, replay_data: str | Path | None = None,
          policy: str | Path | dict | None = None, steps: int | None = None, device: str = "auto",
          dry_run: bool = False, data_dir: str | Path = "tests/fixtures/eval_v5", text_path: str | Path | None = None,
          base_brain_config: str | Path | None = "configs/brain_v5.yaml",
          fixture: str | Path | None = None) -> dict[str, Any]:
    from nyxzos.train.checkpoint import latest_checkpoint

    parent, out = Path(parent).resolve(), Path(out).resolve()
    pol = load_policy(policy)
    if latest_checkpoint(parent) is None:
        raise LearnError(f"ebeveyn run'da doğrulanmış checkpoint yok: {parent}")
    if out == parent or parent in out.parents:
        raise LearnError("--out ebeveynden ayrı bir dal dizini olmalı (taban korunur)")
    if out.exists() and any(out.iterdir()):
        raise LearnError(f"çıktı dalı dolu: {out} (yeni bir dal adı verin; mevcut dal ezilmez)")
    ratio = float(pol["replay_ratio"])
    if ratio > 0 and replay_data is None:
        raise LearnError(f"ön eğitim replay'i ({ratio:.0%}) için --replay-data (Türkçe Parquet dizini) gerekli; "
                         "politika replay_ratio: 0 ile bilerek kapatılabilir")
    if replay_data is not None and not Path(replay_data).exists():
        raise LearnError(f"replay verisi bulunamadı: {replay_data}")
    parent_digest = _tree_digest(parent)
    work = out / "learn"
    work.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"schema_version": 1, "parent": str(parent), "parent_gen": latest_checkpoint(parent).name,
                              "out": str(out), "pool": str(pool), "policy": pol, "dry_run": bool(dry_run)}

    # 1–2. havuz + karışım
    pool_info = load_pool(pool)
    recs = pool_info["records"]
    approved = work / "onayli.jsonl"
    approved.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    from nyxzos.data.sft_mix import build_sft_mix

    mx = pol["mix"]
    total = int(mx["total"] or max(16, math.ceil(len(recs) / float(mx["pool_ratio"]))))
    fx = Path(fixture) if fixture else Path(__file__).resolve().parents[3] / "tests" / "data" / "fixtures" / \
        "chat_tiny.jsonl"
    mix = build_sft_mix(work / "mix.jsonl", total=total, synth_ratio=float(mx["synth_ratio"]),
                        fixture_ratio=float(mx["fixture_ratio"]), donations_ratio=float(mx["pool_ratio"]),
                        fixture_path=fx, donations_paths=[approved], require_approved_donations=True,
                        val_ratio=0.1, train_out=work / "train.jsonl", val_out=work / "val.jsonl",
                        report_path=work / "mix_report.json")
    report["havuz"] = {"kaynak": pool_info["kaynak"], "onayli": len(recs), "yeni_bilgi_sorusu": 0}
    report["karisim"] = {k: mix.get(k) for k in ("counts", "sources", "total", "split_counts") if k in mix} or \
        {"rapor": str(work / "mix_report.json")}
    from nyxzos.data.prepare_sft import prepare_sft_dataset

    shards = work / "sft_shards"
    prepare_sft_dataset([work / "train.jsonl"], parent / "tokenizer", shards, val_ratio=0.05, seed=1234)
    items = knowledge_items(recs)
    report["havuz"]["yeni_bilgi_sorusu"] = len(items)
    tcfg = dict(pol["training"])
    if steps is not None:
        tcfg["total_steps"] = int(steps)
    dev = device
    if dev == "auto":
        from nyxzos.train.loop import pick_device

        dev = pick_device("auto")
    tcfg["device"] = dev
    _write_yaml(work / "train.yaml", tcfg)
    argv = ["--train", str(work / "train.yaml"), "--data", str(shards), "--sft", "--init-from", str(parent),
            "--out", str(out), "--tok", str(parent / "tokenizer"), "--device", dev]
    if ratio > 0:
        argv += ["--sft-replay-data", str(Path(replay_data).resolve()), "--sft-replay-ratio", str(ratio)]
    report["egitim"] = {"argv": ["python", "-m", "nyxzos.train", *argv], "replay_ratio": ratio,
                        "total_steps": tcfg["total_steps"]}
    text = Path(text_path) if text_path else None
    if text is None:
        from nyxzos.eval.lm import _default_eval_paths

        text = _default_eval_paths()[0]
    if dry_run:
        report["durum"] = "kuru_calistirma"
        report["plan"] = ["1 havuz doğrulandı", "2 karışım + SFT shard hazır", "3 eğitim (atlandı)",
                          "4 eval önce/sonra (atlandı)", "5 kabul kuralı (atlandı)"]
        (out / "learn_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report

    # 4a. önce (ebeveyn)
    data_dir = Path(data_dir)
    before = evaluate_branch(parent, items, pol, device=dev, data_dir=data_dir, text_path=text)
    # 3. SFT dalı
    from nyxzos.train.__main__ import main as train_main

    rc = train_main(argv)
    if rc not in (0, None):
        raise LearnError(f"SFT eğitimi başarısız (çıkış {rc})")
    cand = latest_checkpoint(out)
    if cand is None:
        raise LearnError("eğitim doğrulanmış nesil üretmedi")
    # 4b. sonra (dal)
    after = evaluate_branch(out, items, pol, device=dev, data_dir=data_dir, text_path=text)
    dec = decide(before, after, pol)
    if _tree_digest(parent) != parent_digest:
        raise LearnError("EBEVEYN RUN DEĞİŞTİ — beklenmeyen yazma; sonuç kaydedilmedi")
    report.update(once=before, sonra=after, karar=dec, aday=cand.name, ebeveyn_degismedi=True)
    from nyxzos.train.versions import record_version

    record_version(out, cand, evaluation={"karar": dec, "rapor": "learn_report.json"}, accepted=dec["accepted"],
                   parent=f"{parent.name}/{report['parent_gen']}")
    if dec["accepted"]:
        report["durum"] = "kabul"
        report["brain_onerisi"] = str(_brain_suggestion(out, base_brain_config))
    else:
        report["durum"] = "ret"
        (out / "RET.json").write_text(json.dumps({"nedenler": dec["nedenler"], "aday": cand.name,
                                                  "not": "dal saklandı; ebeveyn LATEST ve Brain yapılandırması "
                                                         "değişmedi"}, ensure_ascii=False, indent=2),
                                      encoding="utf-8")
    (out / "learn_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str),
                                           encoding="utf-8")
    return report


def _brain_suggestion(out: Path, base: str | Path | None) -> Path:
    """Kabul: mevcut Brain yapılandırmasının kopyasında yalnız dil_run yeni dala çevrilir (configs/ değişmez)."""
    import yaml

    cfg: dict = {}
    if base is not None and Path(base).is_file():
        cfg = yaml.safe_load(Path(base).read_text(encoding="utf-8")) or {}
        basedir = Path(base).resolve().parent
        for key in ("mat_run", "memory_db", "persona_db"):
            if isinstance(cfg.get(key), str) and not Path(cfg[key]).is_absolute():
                cfg[key] = str((basedir / cfg[key]).resolve())
        for spec in (cfg.get("experts") or {}).values():
            if isinstance(spec, dict) and isinstance(spec.get("run"), str) and not Path(spec["run"]).is_absolute():
                spec["run"] = str((basedir / spec["run"]).resolve())
    cfg["dil_run"] = str(out)
    path = out / "brain_onerisi.yaml"
    path.write_text("# python -m nyxzos learn kabul önerisi — lider/sahip onaylayıp configs/'a taşır\n"
                    + yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


TINY_POLICY: dict[str, Any] = {
    "training": {"seq_len": 64, "micro_batch": 2, "grad_accum": 1, "total_steps": 6, "eval_every": 3,
                 "ckpt_every": 3, "log_every": 3, "peak_lr": 1e-3},
    "eval": {"per_category": 1, "heldout_n": 2, "math_kinds": ["add"], "math_digits": [2],
             "dialog_per_category": 1, "max_new": 8},
}


def make_tiny_fixture(root: str | Path) -> dict[str, Path]:
    """Mac/CPU uçtan uca kuru çalıştırma için: minik bayt-düzeyi ebeveyn run, doğrulanmış araştırma kayıtlarından
    ReviewPool'a alınıp insan onaylı (consent) adaylar, minik Türkçe replay Parquet'i. Ağ/indirme yok."""
    import random

    import pyarrow as pa
    import pyarrow.parquet as pq
    import torch

    from nyxzos.common.config import ModelConfig, to_dict
    from nyxzos.common.interfaces import ByteTokenizer
    from nyxzos.data.review_pool import ReviewPool
    from nyxzos.memory import MemoryStore
    from nyxzos.model import Transformer
    from nyxzos.train import save_checkpoint

    root = Path(root)
    cfg = ModelConfig(vocab_size=265, d_model=32, n_layers=2, n_heads=2, d_ff=64, max_seq_len=128)
    torch.manual_seed(0)
    ByteTokenizer().save(root / "parent" / "tokenizer")
    save_checkpoint(root / "parent", Transformer(cfg), None, {"step": 5, "model_config": to_dict(cfg),
                                                               "tokenizer_hash": "byte-v1"})
    facts = [("Kalvora-0042 kentinin nüfusu kaç?", "1200 kişidir."), ("Velmora gölü ne kadar derin?", "40 metredir.")]
    with MemoryStore(root / "hafiza.db") as mem:
        for i, (q, a) in enumerate(facts, 1):
            mem.add(f"{q} {a}", kind="arastirma_sonucu", source=f"local:experiment/fixture/{i}", namespace="research",
                    verification_status="dogrulandi", confidence=0.9, meta={"research_id": f"NYX-{i:06d}"})
        with ReviewPool(root / "review_pool.sqlite") as rp:
            rp.ingest_research(mem)
            for c in rp.list_candidates(status="bekliyor"):
                rp.review(c["id"], "onayli", consent=True, note="kuru çalıştırma fixture'ı")
    rng = random.Random(0)
    words = "ev okul kitap deniz güneş yol çay masa kalem bahçe sabah akşam".split()
    (root / "replay").mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"text": [" ".join(rng.choice(words) for _ in range(60)) for _ in range(40)]}),
                   root / "replay" / "000_00000.parquet")
    return {"parent": root / "parent", "pool": root / "review_pool.sqlite", "replay": root / "replay"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nyxzos learn")
    ap.add_argument("--parent", type=Path, required=True, help="taban run (değişmez)")
    ap.add_argument("--pool", type=Path, required=True, help="onaylı havuz: review_pool.sqlite veya onaylı JSONL")
    ap.add_argument("--out", type=Path, required=True, help="yeni dal run dizini (boş olmalı)")
    ap.add_argument("--replay-data", type=Path, default=None, help="ön eğitim replay Parquet dizini (%%20)")
    ap.add_argument("--policy", type=Path, default=None, help="kabul kuralı / eğitim / eval politikası YAML")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--data", type=Path, default=Path("tests/fixtures/eval_v5"), help="eval_v5 dizini")
    ap.add_argument("--text", type=Path, default=None, help="val ppl metni")
    ap.add_argument("--base-brain-config", type=Path, default=Path("configs/brain_v5.yaml"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    try:
        rep = learn(a.parent, a.pool, a.out, replay_data=a.replay_data, policy=a.policy, steps=a.steps,
                    device=a.device, dry_run=a.dry_run, data_dir=a.data, text_path=a.text,
                    base_brain_config=a.base_brain_config)
    except LearnError as e:
        print(f"hata: {e}", flush=True)
        return 2
    summary = {"durum": rep["durum"], "out": rep["out"], "onayli": rep["havuz"]["onayli"]}
    if "karar" in rep:
        summary |= {"kabul": rep["karar"]["accepted"], "nedenler": rep["karar"]["nedenler"],
                    "yeni_bilgi": rep["karar"]["yeni_bilgi"]}
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0 if rep["durum"] in ("kabul", "kuru_calistirma") else 1
