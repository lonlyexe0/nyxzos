"""Codex v1.0 denetim bulguları regresyon testleri (eval/).

Kapsam:
- [P1] math_verify: bileşik aritmetik ('7-2', '2/3/4', bozuk ifade) ilk sayıya düşmemeli
- [P1] math_verify: SymPy ayrıştırması dahil tüm doğrulama tek zaman aşımı bütçesinde olmalı
- [P1] eval/run.py: --compare-old eksik eski görevleri filtrelememeli, başarısız saymalı
- [P1] eval/suite.py + forgetting.py: 7/100->2/100 (review) ve 7/100->6/100 (accept) kayan nokta hassasiyeti
- [P2] math_verify: 'Cevap: 1,234' ikinci kez binlik sayı (1234) sanılmamalı
- [P2] eval/run.py: tek-model (--run) araçsız dışında sahte araçlı sonuç üretmemeli
- [P2] eval/v1_smoke.py: SIGKILL olmadan biten Adım 3 veya boş/başarısız Adım 8 'ok' sayılmamalı
- [P3] math_verify: 256 bit sonuç sınırı çarpma/toplama/çıkarma/bölmede de uygulanmalı
- [P3] eval/routing_eval.py: eksik niyet tahminleri (None) paydadan çıkarılmamalı
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

import nyxzos.eval.math_verify as mv
import nyxzos.model as nyx_model
import nyxzos.train as nyx_train
from nyxzos.common.config import ModelConfig, to_dict
from nyxzos.common.interfaces import ByteTokenizer
from nyxzos.eval import evaluate_router, forgetting_decision, verify
from nyxzos.eval.math_verify import SafeParseError, parse_safe_sympy
from nyxzos.eval.run import main as eval_run_main
from nyxzos.eval.suite import rate_with_wilson
from nyxzos.eval.v1_smoke import SubprocessOutcome, V1SmokeConfig, run_v1_smoke


# ------------------------------------------------------------ [P1] compound arithmetic
def test_p1_math_verify_compound_sub_and_chained_div_not_first_number():
    assert verify("Cevap: 7-2", "7")["ok"] is False
    assert verify("Cevap: 7-2", "5")["ok"] is True
    assert verify("Cevap: 7 - 2", "7")["ok"] is False
    assert verify("Cevap: 2/3/4", "2/3")["ok"] is False
    assert verify("Cevap: 2/3/4", "1/6")["ok"] is True
    # Ayrıştırılamayan aritmetik ifade ilk sayıya düşüp True dönmemeli
    res_bad = verify("Cevap: 7 - * 2", "7")
    assert res_bad["ok"] is not True
    # Araçlı yedek metni hâlâ doğru ayrışmalı
    assert verify("Cevap: 12 (araçla hesaplandı; uzman cevabı doğrulanamadı)", "12")["ok"] is True


# ------------------------------------------------------------ [P1] parse inside timeout
def test_p1_math_verify_parse_is_inside_timeout_guard(monkeypatch: pytest.MonkeyPatch):
    orig_parse = mv.parse_safe_sympy
    parse_calls = 0

    def _slow_parse(expr: str, **kw):
        nonlocal parse_calls
        parse_calls += 1
        time.sleep(0.06)
        return orig_parse(expr, **kw)

    monkeypatch.setattr(mv, "parse_safe_sympy", _slow_parse)

    # 1. Ana iş parçacığı (SIGALRM): ayrıştırma da 5 ms zaman aşımına takılmalı (~<45 ms)
    t0 = time.monotonic()
    res = verify("Cevap: x + 1", "1 + x", timeout=0.005)
    elapsed = time.monotonic() - t0
    assert res["ok"] is None
    assert res["reason"] == "timeout"
    assert elapsed < 0.045
    assert parse_calls == 1

    # 2. İşçi iş parçacığı (multiprocessing): ana iş parçacığında parse_safe_sympy HİÇ çağrılmamalı
    parse_calls_before = parse_calls
    holder: dict = {}

    def _worker():
        holder["res"] = verify("Cevap: x + 1", "1 + x", timeout=0.001)

    th = threading.Thread(target=_worker)
    th.start()
    th.join(timeout=5.0)
    assert not th.is_alive()
    assert parse_calls == parse_calls_before
    assert holder["res"]["ok"] is None


# ------------------------------------------------------------ [P1] --compare-old missing tasks
def test_p1_eval_run_compare_old_fails_on_missing_old_tasks(tmp_path: Path):
    routing_file = tmp_path / "r.jsonl"
    routing_file.write_text(
        json.dumps({"text": "merhaba", "intent": "chat", "experts": ["dil"]}) + "\n",
        encoding="utf-8",
    )
    old_report = tmp_path / "old.json"
    old_report.write_text(
        json.dumps({"math": {"aracsiz": {"accuracy_pct": 63.3}}}),
        encoding="utf-8",
    )
    out_json = tmp_path / "new.json"
    with pytest.raises((ValueError, SystemExit)):
        eval_run_main(
            [
                "--routing",
                str(routing_file),
                "--compare-old",
                str(old_report),
                "--out",
                str(out_json),
            ]
        )


# ------------------------------------------------------------ [P1] 7/100 -> 2/100 and 6/100 float precision
def test_p1_suite_and_forgetting_percentage_precision():
    p7 = rate_with_wilson(7, 100)["pct"]
    p6 = rate_with_wilson(6, 100)["pct"]
    p2 = rate_with_wilson(2, 100)["pct"]
    assert p7 == 7.0
    assert forgetting_decision({"mat": p7}, {"mat": p2})["decision"] == "review"
    assert forgetting_decision({"mat": p7}, {"mat": p6})["decision"] == "accept"
    # Eski kayan noktalı rapor değerleri (7.000000000000001) gelse bile yanlış rollback olmamalı
    noisy_7 = (7 / 100) * 100.0
    assert forgetting_decision({"mat": noisy_7}, {"mat": 2.0})["decision"] == "review"
    assert forgetting_decision({"mat": noisy_7}, {"mat": 6.0})["decision"] == "accept"


# ------------------------------------------------------------ [P2] 1,234 double-parse
def test_p2_math_verify_decimal_comma_not_reinterpreted_as_thousands():
    assert verify("Cevap: 1,234", "1234/1000")["ok"] is True
    assert verify("Cevap: 1,234", "1234")["ok"] is False
    # Gerçek binlik ayraç (nokta) hâlâ 1234 olarak çalışmalı
    assert verify("Cevap: 1.234", "1234")["ok"] is True
    assert verify("Cevap: 1.234", "1234/1000")["ok"] is False


# ------------------------------------------------------------ [P2] single-model rejects fake arac mode
def test_p2_eval_run_single_model_rejects_tool_mode_arac_and_ikisi(tmp_path: Path):
    cfg = ModelConfig(vocab_size=ByteTokenizer.vocab_size, d_model=32, n_layers=1, n_heads=2, d_ff=64, max_seq_len=64)
    run_dir = tmp_path / "single"
    run_dir.mkdir()
    ByteTokenizer().save(run_dir / "tokenizer")
    m = nyx_model.Transformer(cfg)
    opt = __import__("torch").optim.AdamW(m.parameters(), lr=1e-3)
    nyx_train.save_checkpoint(
        run_dir,
        m,
        opt,
        {"step": 1, "model_config": to_dict(cfg), "tokenizer_hash": ByteTokenizer().hash, "growth_history": []},
    )
    math_file = tmp_path / "m.jsonl"
    math_file.write_text(json.dumps({"question": "2 + 2", "answer": "4", "unit": None}) + "\n", encoding="utf-8")

    for bad_mode in ("arac", "ikisi"):
        with pytest.raises(SystemExit):
            eval_run_main(
                [
                    "--run",
                    str(run_dir),
                    "--math",
                    str(math_file),
                    "--tool-mode",
                    bad_mode,
                    "--out",
                    str(tmp_path / f"out_{bad_mode}.json"),
                ]
            )


# ------------------------------------------------------------ [P2] v1_smoke strict step 3 & step 8 verification
def test_p2_v1_smoke_rejects_unverified_sigkill_and_empty_step8(tmp_path: Path):
    out_dir = tmp_path / "v1_strict"
    cfg = V1SmokeConfig.for_quick(out_dir)

    def _runner(cmd: list[str], timeout_sec: float, env) -> SubprocessOutcome:
        mod = cmd[cmd.index("-m") + 1]
        if mod == "nyxzos.tokenizer.train":
            p = Path(cmd[cmd.index("--out") + 1])
            p.mkdir(parents=True, exist_ok=True)
            (p / "tokenizer.json").write_text("{}", encoding="utf-8")
            return SubprocessOutcome(cmd, 0, 0.01, "{}")
        if mod == "nyxzos.tokenizer.measure":
            return SubprocessOutcome(cmd, 0, 0.01, '{"vocab_size": 320}')
        if mod == "nyxzos.data.prepare":
            p = Path(cmd[cmd.index("--out") + 1])
            p.mkdir(parents=True, exist_ok=True)
            (p / "index.json").write_text("{}", encoding="utf-8")
            return SubprocessOutcome(cmd, 0, 0.01, "{}")
        if mod == "nyxzos.train":
            p = Path(cmd[cmd.index("--out") + 1])
            p.mkdir(parents=True, exist_ok=True)
            (p / "LATEST").write_text("gen-00000040\n", encoding="utf-8")
            return SubprocessOutcome(cmd, 0, 0.01, '{"step": 40}')
        if mod == "nyxzos.eval.v1_smoke":
            # Bellek isabeti 0 ve merak tetiklenmemiş → Adım 8 BAŞARISIZ sayılmalı!
            return SubprocessOutcome(
                cmd,
                0,
                0.01,
                json.dumps(
                    {
                        "memory_hits_count": 0,
                        "memory_top_score": 0.0,
                        "curiosity_triggered": False,
                        "curiosity_log_valid": False,
                    }
                ),
            )
        return SubprocessOutcome(cmd, 0, 0.01, "{}")

    def _no_sigkill(cmd, run_dir, final_gen, timeout_sec, env):
        # SIGKILL gönderilmeden normal bitti → Adım 3 BAŞARISIZ sayılmalı!
        return {
            "cmd": cmd,
            "killed": False,
            "killed_at_gen": None,
            "returncode": 0,
            "timed_out": False,
            "elapsed_sec": 0.01,
            "stdout_tail": "",
            "stderr_tail": "",
        }

    summary = run_v1_smoke(cfg, runner=_runner, sigkill_runner=_no_sigkill)
    by_name = {s["name"]: s for s in summary["steps"]}
    assert by_name["train_sigkill_resume"]["status"] == "failed"
    assert by_name["brain_memory_curiosity"]["status"] == "failed"
    assert summary["all_ok"] is False


# ------------------------------------------------------------ [P3] 256-bit limit on Mul/Add
def test_p3_math_verify_numeric_bit_limit_on_mul_and_add():
    huge_mul = "(99999999999999999999^3) * (99999999999999999999^3)"
    with pytest.raises(SafeParseError, match="sınırı"):
        parse_safe_sympy(huge_mul)
    assert verify(f"Cevap: {huge_mul}", "1")["ok"] is None


# ------------------------------------------------------------ [P3] routing_eval missing intents in denominator
def test_p3_routing_eval_counts_missing_intent_in_denominator(tmp_path: Path):
    fp = tmp_path / "route_missing.jsonl"
    rows = [
        {"text": "merhaba", "intent": "chat", "experts": ["dil"]},
        {"text": "nasılsın", "intent": "chat", "experts": ["dil"]},
        {"text": "2+2", "intent": "math_expr", "experts": ["mat"]},
        {"text": "3+5", "intent": "math_expr", "experts": ["mat"]},
    ]
    fp.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    def _partial_intent_router(text: str):
        if text == "merhaba":
            return {"experts": ["dil"], "intent": "chat"}
        if "+" in text:
            return {"experts": ["mat"], "intent": None}
        return {"experts": ["dil"], "intent": None}

    res = evaluate_router(_partial_intent_router, fp)
    assert res["intent_accuracy"] is not None
    assert res["intent_accuracy"]["total"] == 4
    assert res["intent_accuracy"]["count"] == 1
    assert res["intent_accuracy"]["pct"] == 25.0
    assert res["intent_missing_count"] == 3
