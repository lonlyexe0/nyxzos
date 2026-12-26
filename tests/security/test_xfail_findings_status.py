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
# Not: SEC-01..08 ve SEC-10..15 düzeltilerek kalıcı regresyon testine terfi etti; SEC-09 + Tur 4 inceleme (SEC-16..26) açık.
XFAIL_FINDINGS: tuple[dict[str, Any], ...] = (
    {
        "id": "SEC-09",
        "severity": "P2",
        "owner": "mimari",
        "targets": ("src/nyxzos/world/protocol.py:212-218",),
        "test_file": "tests/security/test_repo_network_and_unsafe_loading_audit.py",
        "test_name": "test_finding_tcp_transport_requires_explicit_opt_in_for_non_loopback_hosts",
        "summary": "TcpTransport 127.0.0.1 dışı uzak host bağlantısı için açık allow_remote=False koruması yok",
    },
    {
        "id": "SEC-16",
        "severity": "P1",
        "owner": "mimari",
        "targets": ("src/nyxzos/orchestrator/safe_expr.py:175-189",),
        "test_file": "tests/security/test_tur1_code_review_findings.py",
        "test_name": "test_finding_safe_expr_numeric_power_tower_bypasses_exponent_and_float_bounds",
        "summary": "safe_expr.power sayısal üs kulesinde MAX_ABS_EXP ve float 10^30 tavanını atlıyor (tool_evaluate DoS)",
    },
    {
        "id": "SEC-17",
        "severity": "P1",
        "owner": "mimari",
        "targets": ("src/nyxzos/orchestrator/safe_expr.py:196-202",),
        "test_file": "tests/security/test_tur1_code_review_findings.py",
        "test_name": "test_finding_safe_expr_decimal_literal_bypasses_length_and_bit_limits",
        "summary": "safe_expr.atom ondalık sabitlerde len>80 ve check() (MAX_BITS=256) denetimini atlıyor",
    },
    {
        "id": "SEC-18",
        "severity": "P2",
        "owner": "mimari",
        "targets": ("src/nyxzos/orchestrator/user_memory.py:93-112",),
        "test_file": "tests/security/test_tur1_code_review_findings.py",
        "test_name": "test_finding_user_memory_remember_poisons_new_fact_after_deleting_active_record",
        "summary": "user_memory.remember etkin kayıt silindikten sonra yeni beyanı eski celiskili kayıt yüzünden celiskili bırakıyor",
    },
    {
        "id": "SEC-19",
        "severity": "P1",
        "owner": "egitim",
        "targets": ("src/nyxzos/eval/forgetting.py:66-72",),
        "test_file": "tests/security/test_tur1_code_review_findings.py",
        "test_name": "test_finding_forgetting_missing_or_null_exam_id_triggers_rollback_or_crashes",
        "summary": "forgetting.compare_package_metrics eksik sınav kimliğinde None==None ile rollback veriyor, evaluation=None ile çöküyor",
    },
    {
        "id": "SEC-20",
        "severity": "P1",
        "owner": "egitim",
        "targets": ("src/nyxzos/train/sft_sweep.py:290-291",),
        "test_file": "tests/security/test_tur1_code_review_findings.py",
        "test_name": "test_finding_sft_sweep_recommends_nan_val_loss_branch",
        "summary": "sft_sweep.run_sft_sweep sonlu olmayan (NaN) sft_val_loss kolunu recommendation olarak seçiyor",
    },
    {
        "id": "SEC-21",
        "severity": "P2",
        "owner": "egitim",
        "targets": ("scripts/sft_sonrasi.sh:152-160",),
        "test_file": "tests/security/test_tur1_code_review_findings.py",
        "test_name": "test_finding_sft_sonrasi_baskent_requires_mat_and_memory_seed_schema_mismatch",
        "summary": "sft_sonrasi.sh baskent sorusunda mat istiyor ve Ali hafıza tohumu user_memory şemasıyla uyuşmuyor",
    },
    {
        "id": "SEC-22",
        "severity": "P1",
        "owner": "veri",
        "targets": ("src/nyxzos/data/sft_package.py:383-387",),
        "test_file": "tests/security/test_tur1_code_review_findings.py",
        "test_name": "test_finding_sft_package_tr_eval_short_lines_bypass_benchmark_leakage_gate",
        "summary": "sft_package._validate_final tr_eval.txt içindeki <13 kelimelik 134 satırı benchmark sızıntısında kaçırıyor",
    },
    {
        "id": "SEC-23",
        "severity": "P1",
        "owner": "veri",
        "targets": (
            "src/nyxzos/data/sft_sources.py:48-50",
            "src/nyxzos/data/sft_sources.py:82",
            "src/nyxzos/data/sft_sources.py:98-100",
            "src/nyxzos/data/sft_sources.py:141-146",
        ),
        "test_file": "tests/security/test_tur1_code_review_findings.py",
        "test_name": "test_finding_sft_sources_accepts_unreviewed_and_mixed_model_taslak_oasst_paths",
        "summary": "sft_sources incelenmemiş (review_result=None) ve 2. turda model-taslak içeren OASST yolunu kabul ediyor",
    },
    {
        "id": "SEC-24",
        "severity": "P2",
        "owner": "veri",
        "targets": (
            "src/nyxzos/data/sft_package.py:356",
            "src/nyxzos/data/sft_package.py:546-550",
        ),
        "test_file": "tests/security/test_tur1_code_review_findings.py",
        "test_name": "test_finding_sft_package_preview_follows_symlink_manifest_and_check_sources_keyerror",
        "summary": "preview_sft_package symlink batch.json takip ediyor; _check_batch_sources eksik meta'da KeyError veriyor",
    },
    {
        "id": "SEC-25",
        "severity": "P2",
        "owner": "veri",
        "targets": ("src/nyxzos/data/synth_math.py:561-572",),
        "test_file": "tests/security/test_tur1_code_review_findings.py",
        "test_name": "test_finding_synth_math_step_value_rejects_valid_unary_plus",
        "summary": "synth_math._step_value regex '+' kabul ederken AST ziyaretçisi ast.UAdd'ı reddediyor",
    },
    {
        "id": "SEC-26",
        "severity": "P2",
        "owner": "mimari",
        "targets": ("src/nyxzos/train/recipes.py:2093-2106",),
        "test_file": "tests/security/test_tur1_code_review_findings.py",
        "test_name": "test_finding_code_task_stream_dedups_by_object_identity_instead_of_task_id",
        "summary": "CodeTaskStream.trained_tasks/dropped_report görev id'si yerine Python id(t) ile tekilleştiriyor",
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
