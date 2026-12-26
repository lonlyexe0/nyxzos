"""Kalan `xfail(strict=True)` güvenlik bulgularının tek merkezî durum testi.

Diğer görevler (`mimari`, `veri`, `egitim`, `bilis`) bir bulguyu düzelttiğinde:
  1) İlgili `xfail(strict=True)` testin kendisi pytest'te `XPASS(strict)` verir.
  2) Bu tek durum testi (`test_security_xfail_findings_status`) hem AST eşitlemesini
     hem de her bulgunun canlı durumunu kontrol ederek `xfail→pass` geçişini
     `dosya:satır` ve `sahip görev` bilgisiyle otomatik raporlar.
"""
from __future__ import annotations

import ast
import importlib.util
import inspect
import re
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
SECURITY_TESTS_DIR = Path(__file__).resolve().parent

_TARGET_LINE_RE = re.compile(r"^(?P<path>[^:]+):(?P<start>\d+)(?:-(?P<end>\d+))?$")

# Kalan tüm `xfail(strict=True)` bulgularının tek kanonik envanteri (dosya:satır + sahip görev)
# Not: SEC-01..26 düzeltilerek kalıcı regresyon testine terfi etti; Tur 6 (SEC-27..35) ve Tur 8 (SEC-36..41) açık.
XFAIL_FINDINGS: tuple[dict[str, Any], ...] = (
    {
        "id": "SEC-27",
        "severity": "P1",
        "owner": "mimari",
        "targets": (
            "src/nyxzos/train/regularize.py:55-66",
            "src/nyxzos/train/loop.py:303-339",
        ),
        "test_file": "tests/security/test_tur6_code_review_findings.py",
        "test_name": "test_finding_kl_to_base_grad_accum_diverges_from_single_batch",
        "summary": "accumulate_step KL terimini hedef asistan token sayısıyla ağırlıklandırdığı için grad_accum>1 tek batch'le sapıyor",
    },
    {
        "id": "SEC-28",
        "severity": "P1",
        "owner": "mimari",
        "targets": (
            "src/nyxzos/train/regularize.py:48-50",
            "src/nyxzos/train/loop.py:514-518",
            "src/nyxzos/train/loop.py:713-715",
        ),
        "test_file": "tests/security/test_tur6_code_review_findings.py",
        "test_name": "test_finding_kl_to_base_accepts_inf_coef_and_allows_silent_enable_on_resume",
        "summary": "attach_kl_to_base coef=inf kabul edip NaN üretiyor; loop.py devamda kl_to_base 0.0->0.2 açılmasını sessizce kabul ediyor",
    },
    {
        "id": "SEC-29",
        "severity": "P1",
        "owner": "mimari",
        "targets": ("src/nyxzos/train/sft_ablation.py:113-128",),
        "test_file": "tests/security/test_tur6_code_review_findings.py",
        "test_name": "test_finding_sft_ablation_prepare_data_returns_stale_shard_cache",
        "summary": "sft_ablation.prepare_data farklı veride eski out/shard önbelleğini parmak izi kontrolsüz döndürüyor",
    },
    {
        "id": "SEC-30",
        "severity": "P2",
        "owner": "mimari",
        "targets": ("src/nyxzos/train/sft_ablation.py:72-101",),
        "test_file": "tests/security/test_tur6_code_review_findings.py",
        "test_name": "test_finding_sft_ablation_self_replay_n1_writes_empty_train_split",
        "summary": "sft_ablation.self_replay n=1 iken 0 satırlı train Parquet yazıyor ve while döngüsünde üst-deneme sınırı yok",
    },
    {
        "id": "SEC-31",
        "severity": "P2",
        "owner": "mimari",
        "targets": (
            "src/nyxzos/train/sft_diagnose.py:24",
            "src/nyxzos/train/sft_diagnose.py:41-52",
            "src/nyxzos/train/sft_diagnose.py:110-115",
        ),
        "test_file": "tests/security/test_tur6_code_review_findings.py",
        "test_name": "test_finding_sft_diagnose_turkish_i_recall_and_typographic_apostrophe",
        "summary": "sft_diagnose.words Türkçe 'İ' harfini i+U+0307 bozup prompt_word_recall'ı düşürüyor ve '’' kesmesini tanımıyor",
    },
    {
        "id": "SEC-32",
        "severity": "P1",
        "owner": "mimari",
        "targets": ("src/nyxzos/data/sft_gen/__init__.py:415-429",),
        "test_file": "tests/security/test_tur6_code_review_findings.py",
        "test_name": "test_finding_sft_gen_v8_unknown_return_home_question_answered_with_weather",
        "summary": "sft_gen v8 _unknown prompts[5] eve dönüş saati sorusuna kinds[5]='hava' ile meteoroloji cevabı veriyor (batch_008: 31 kayıt)",
    },
    {
        "id": "SEC-33",
        "severity": "P1",
        "owner": "mimari",
        "targets": ("src/nyxzos/data/sft_gen/v8_pools.py:54-64",),
        "test_file": "tests/security/test_tur6_code_review_findings.py",
        "test_name": "test_finding_sft_gen_v8_units_metre_to_cm_prints_reversed_direction",
        "summary": "v8_pools._UNIT_OPEN[3] metre->santimetre sorusunda ters yön ('Santimetre birimini metre birimine çevirirken') yazıyor",
    },
    {
        "id": "SEC-34",
        "severity": "P2",
        "owner": "mimari",
        "targets": ("src/nyxzos/data/sft_gen/__init__.py:797-801",),
        "test_file": "tests/security/test_tur6_code_review_findings.py",
        "test_name": "test_finding_sft_gen_v8_question_variant_devrik_creates_period_comma",
        "summary": "sft_gen._question_variant devrik biçimi sondaki '.' işaretini silmediği için '., sence?' üretiyor (batch_008: 476 kayıt)",
    },
    {
        "id": "SEC-35",
        "severity": "P2",
        "owner": "bilis",
        "targets": (
            "src/nyxzos/data/sft_gen/v7_pools.py:216",
            "src/nyxzos/data/sft_gen/v7_pools.py:238",
            "src/nyxzos/data/sft_gen/v7_pools.py:523-529",
            "src/nyxzos/data/sft_gen/v7_pools.py:605-615",
        ),
        "test_file": "tests/security/test_tur6_code_review_findings.py",
        "test_name": "test_finding_v7_pools_terminal_duplication_time_contradiction_and_proper_noun_lowering",
        "summary": "v7_pools 'ana gar girişi girişinden' tekrarı, gece treni/sabah yürüyüşü saat çelişkisi (27 kayıt) ve özel ad küçükleştirme",
    },
    {
        "id": "SEC-36",
        "severity": "P2",
        "owner": "bilis",
        "targets": (
            "src/nyxzos/eval/dialog.py:82-98",
            "src/nyxzos/eval/dialog.py:144-169",
        ),
        "test_file": "tests/security/test_tur8_turkish_case_audit.py",
        "test_name": "test_finding_eval_dialog_turkish_casefold_corrupts_em_f1_abstain_and_refusal",
        "summary": "eval/dialog._words() .casefold() Türkçe İ->i+U+0307 ve I->i bozup EM/F1, is_abstain ve is_refusal'ı düşürüyor",
    },
    {
        "id": "SEC-37",
        "severity": "P2",
        "owner": "mimari",
        "targets": (
            "src/nyxzos/orchestrator/user_memory.py:72-84",
            "src/nyxzos/orchestrator/user_memory.py:141-146",
            "src/nyxzos/orchestrator/user_memory.py:191-210",
        ),
        "test_file": "tests/security/test_tur8_turkish_case_audit.py",
        "test_name": "test_finding_user_memory_turkish_case_corrupts_names_prefs_norm_and_echo",
        "summary": "user_memory .upper()/.lower() ismail->Ismail, izmir->Izmir, İncir->i+U+0307ncir bozar ve soru yankısını kesmez",
    },
    {
        "id": "SEC-38",
        "severity": "P2",
        "owner": "mimari",
        "targets": (
            "src/nyxzos/orchestrator/social.py:58-85",
            "src/nyxzos/orchestrator/social.py:121-132",
        ),
        "test_file": "tests/security/test_tur8_turkish_case_audit.py",
        "test_name": "test_finding_social_turkish_case_breaks_greeting_name_and_reply_quality",
        "summary": "social.py 'iyi günler/akşamlar'->Merhaba!, 'ismail'->Ismail ve reply_quality('İstanbul', 'istanbul ...') alakasiz hatası",
    },
    {
        "id": "SEC-39",
        "severity": "P2",
        "owner": "mimari",
        "targets": (
            "src/nyxzos/orchestrator/uncertainty.py:59-83",
            "src/nyxzos/orchestrator/uncertainty.py:121-134",
        ),
        "test_file": "tests/security/test_tur8_turkish_case_audit.py",
        "test_name": "test_finding_uncertainty_turkish_i_misses_context_proper_and_initial_names",
        "summary": "uncertainty.question_flags Türkçe İ->i+U+0307 yüzünden bağlamdaki 'istanbul'u tanımayıp ozel_adlar/bas_ad alarmı veriyor",
    },
    {
        "id": "SEC-40",
        "severity": "P2",
        "owner": "mimari",
        "targets": (
            "src/nyxzos/orchestrator/knowledge.py:92-93",
            "src/nyxzos/orchestrator/pandora.py:69-76",
        ),
        "test_file": "tests/security/test_tur8_turkish_case_audit.py",
        "test_name": "test_finding_knowledge_and_pandora_turkish_i_drops_matching_evidence",
        "summary": "knowledge._supports ve pandora.best_sentence Türkçe İ->i+U+0307 yüzünden eşleşen kanıt cümlesini reddediyor",
    },
    {
        "id": "SEC-41",
        "severity": "P2",
        "owner": "veri",
        "targets": (
            "src/nyxzos/data/sft_synth.py:24-34",
            "src/nyxzos/data/sft_synth.py:64-87",
            "src/nyxzos/data/sft_synth.py:376",
        ),
        "test_file": "tests/security/test_tur8_turkish_case_audit.py",
        "test_name": "test_finding_sft_synth_turkish_case_corrupts_vocative_and_vowel_harmony",
        "summary": "sft_synth._vocative İşlerimi->i+U+0307şlerimi ve locative/dative/with_li('IŞIK') I->i yüzünden yanlış ince ünlü eki üretiyor",
    },
)


def _is_xfail_decorator(node: ast.AST) -> tuple[bool, bool, str]:
    """Dekoratörün `@pytest.mark.xfail(...)` olup olmadığını, strict değerini ve gerekçesini döner."""
    call = node if isinstance(node, ast.Call) else None
    func = call.func if call is not None else node
    parts: list[str] = []
    cur: ast.AST | None = func
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
    dotted = ".".join(reversed(parts))
    if not (dotted == "pytest.mark.xfail" or dotted.endswith(".xfail") or dotted == "xfail"):
        return False, False, ""
    strict = False
    reason = ""
    if call is not None:
        for kw in call.keywords:
            if kw.arg == "strict" and isinstance(kw.value, ast.Constant):
                strict = bool(kw.value.value)
            elif kw.arg == "reason" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                reason = kw.value.value
    return True, strict, reason


def discover_security_xfails() -> dict[tuple[str, str], dict[str, Any]]:
    """`tests/security/test_*.py` altındaki tüm `@pytest.mark.xfail` testlerini AST ile bulur."""
    found: dict[tuple[str, str], dict[str, Any]] = {}
    for path in sorted(SECURITY_TESTS_DIR.glob("test_*.py")):
        rel = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for dec in node.decorator_list:
                is_xf, strict, reason = _is_xfail_decorator(dec)
                if is_xf:
                    found[(rel, node.name)] = {
                        "line": node.lineno,
                        "strict": strict,
                        "reason": reason,
                    }
    return found


def validate_finding_targets() -> list[str]:
    """Envanterdeki her `dosya:satır` referansının geçerli dosya ve satır aralığına işaret ettiğini doğrular."""
    errors: list[str] = []
    line_counts: dict[Path, int] = {}
    for item in XFAIL_FINDINGS:
        if not item.get("owner") or not item.get("targets"):
            errors.append(f"{item.get('id')}: owner veya targets boş")
            continue
        for spec in item["targets"]:
            m = _TARGET_LINE_RE.match(spec)
            if not m:
                errors.append(f"{item['id']}: geçersiz dosya:satır biçimi: {spec!r}")
                continue
            fpath = ROOT / m.group("path")
            if not fpath.is_file():
                errors.append(f"{item['id']}: hedef dosya bulunamadı: {spec}")
                continue
            if fpath not in line_counts:
                line_counts[fpath] = len(fpath.read_text(encoding="utf-8").splitlines())
            start = int(m.group("start"))
            end = int(m.group("end") or start)
            if not (1 <= start <= end <= line_counts[fpath]):
                errors.append(f"{item['id']}: satır aralığı dosya dışında ({line_counts[fpath]} satır): {spec}")
    return errors


def _load_test_module(rel_path: str):
    mod_path = ROOT / rel_path
    mod_name = "_nyx_xfail_status_" + mod_path.stem
    spec = importlib.util.spec_from_file_location(mod_name, mod_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def evaluate_xfail_findings(tmp_path: Path) -> list[dict[str, Any]]:
    """Envanterdeki her bulgunun ilgili testini canlı çalıştırır; düzeltilenler `xfail->pass` döner."""
    loaded_modules: dict[str, Any] = {}
    statuses: list[dict[str, Any]] = []
    for item in XFAIL_FINDINGS:
        rel = item["test_file"]
        if rel not in loaded_modules:
            loaded_modules[rel] = _load_test_module(rel)
        fn = getattr(loaded_modules[rel], item["test_name"])
        sig = inspect.signature(fn)
        kwargs: dict[str, Any] = {}
        if "tmp_path" in sig.parameters:
            case_dir = tmp_path / item["id"].lower()
            case_dir.mkdir(parents=True, exist_ok=True)
            kwargs["tmp_path"] = case_dir
        try:
            fn(**kwargs)
        except (Exception, pytest.fail.Exception) as exc:
            statuses.append({
                **item,
                "status": "xfail",
                "detail": f"{type(exc).__name__}: {str(exc)[:120]}",
            })
        else:
            statuses.append({
                **item,
                "status": "xfail->pass",
                "detail": "BULGU DÜZELTİLDİ — @pytest.mark.xfail kaldırılıp kalıcı teste terfi ettirilmeli",
            })
    return statuses


def format_xfail_status_table(rows: list[dict[str, Any]]) -> str:
    lines = [
        f"{'ID':<7} {'Sev':<4} {'Sahip':<12} {'Durum':<12} {'Dosya:Satır':<44} Test",
        f"{'-' * 7} {'-' * 4} {'-' * 12} {'-' * 12} {'-' * 44} {'-' * 36}",
    ]
    for row in rows:
        target_str = ", ".join(row["targets"])
        lines.append(
            f"{row['id']:<7} {row['severity']:<4} {row['owner']:<12} {row['status']:<12} "
            f"{target_str:<44} {Path(row['test_file']).name}::{row['test_name']}"
        )
    return "\n".join(lines)


def test_security_xfail_findings_status(tmp_path: Path):
    """Tek merkezî durum testi: tüm xfail(strict) bulgularını senkronize ve canlı izler."""
    # 1) Dosya:satır ve sahip görev doğrulaması
    target_errors = validate_finding_targets()
    assert target_errors == [], "Geçersiz bulgu referansı:\n" + "\n".join(target_errors)

    # 2) tests/security altındaki tüm @pytest.mark.xfail işaretleri strict=True ve envanterle 1-1 eşleşmeli
    discovered = discover_security_xfails()
    non_strict = [
        f"{f}::{name} (L{meta['line']})"
        for (f, name), meta in discovered.items()
        if not meta["strict"]
    ]
    assert non_strict == [], "strict=True olmayan xfail bulundu:\n" + "\n".join(non_strict)

    registered_keys = {(item["test_file"], item["test_name"]): item for item in XFAIL_FINDINGS}
    assert len(registered_keys) == len(XFAIL_FINDINGS), "XFAIL_FINDINGS içinde yinelenen test var"

    unregistered = sorted(set(discovered) - set(registered_keys))
    assert unregistered == [], (
        "XFAIL_FINDINGS envanterine eklenmemiş xfail(strict=True) testi var:\n"
        + "\n".join(f"  {f}::{n}" for f, n in unregistered)
    )

    removed_xfails = sorted(set(registered_keys) - set(discovered))
    assert removed_xfails == [], (
        "xfail→pass geçişi (xfail işareti kaldırılmış — XFAIL_FINDINGS'ten çıkarın):\n"
        + "\n".join(
            f"  [{registered_keys[k]['id']}] sahip={registered_keys[k]['owner']} "
            f"hedef={','.join(registered_keys[k]['targets'])} ({k[0]}::{k[1]})"
            for k in removed_xfails
        )
    )

    # 3) Canlı durum kontrolü: diğer görevler bir bulguyu düzelttiği anda xfail→pass otomatik raporlanır
    statuses = evaluate_xfail_findings(tmp_path)
    promoted = [row for row in statuses if row["status"] == "xfail->pass"]
    assert promoted == [], (
        "xfail→pass tespit edildi! Aşağıdaki bulgular düzeltildi — ilgili testten @pytest.mark.xfail kaldırıp "
        "XFAIL_FINDINGS listesini güncelleyin:\n"
        + format_xfail_status_table(promoted)
    )


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory(prefix="nyxzos-xfail-status-") as tmp:
        rows = evaluate_xfail_findings(Path(tmp))
    print(format_xfail_status_table(rows))
