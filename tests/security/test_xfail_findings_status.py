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
XFAIL_FINDINGS: tuple[dict[str, Any], ...] = (
    {
        "id": "SEC-01",
        "severity": "P1",
        "owner": "mimari",
        "targets": ("src/nyxzos/orchestrator/chain.py:144-181",),
        "test_file": "tests/security/test_brain_tools_ui_xss_and_memory_authz.py",
        "test_name": "test_finding_chain_parse_expr_blocks_arbitrary_code_execution",
        "summary": "chain._parse / extract_formula sympy.parse_expr ve sympify ile keyfi kod yürütebiliyor",
    },
    {
        "id": "SEC-02",
        "severity": "P1",
        "owner": "mimari",
        "targets": ("src/nyxzos/orchestrator/word_solver.py:60",),
        "test_file": "tests/security/test_brain_tools_ui_xss_and_memory_authz.py",
        "test_name": "test_finding_word_solver_avoids_sympify_code_execution",
        "summary": "word_solver._Steps.__call__ sympy.sympify ile eval tabanlı kod yürütebiliyor",
    },
    {
        "id": "SEC-03",
        "severity": "P2",
        "owner": "mimari",
        "targets": ("src/nyxzos/orchestrator/arith.py:97-116",),
        "test_file": "tests/security/test_brain_tools_ui_xss_and_memory_authz.py",
        "test_name": "test_finding_arith_blocks_recursion_crash_bare_huge_atom_and_tiny_denominator_dos",
        "summary": "arith.evaluate derin parantezde RecursionError, atom() _MAX_ABS eksik ve dev payda DoS",
    },
    {
        "id": "SEC-04",
        "severity": "P2",
        "owner": "bilis",
        "targets": ("src/nyxzos/eval/units.py:154-208",),
        "test_file": "tests/security/test_brain_tools_ui_xss_and_memory_authz.py",
        "test_name": "test_finding_units_parser_resists_quadratic_whitespace_redos",
        "summary": "units.parse_physical_unit uzunluk sınırını normalizasyon sonrası kontrol ederek O(N²) ReDoS üretiyor",
    },
    {
        "id": "SEC-05",
        "severity": "P2",
        "owner": "egitim",
        "targets": (
            "src/nyxzos/ui/static/app.js:76",
            "src/nyxzos/ui/static/app.js:1057",
            "src/nyxzos/ui/static/app.js:2250",
            "src/nyxzos/ui/static/app.js:2330",
        ),
        "test_file": "tests/security/test_brain_tools_ui_xss_and_memory_authz.py",
        "test_name": "test_finding_ui_app_js_eliminates_remaining_innerhtml_sinks_and_style_attr",
        "summary": "ui/static/app.js kalan .innerHTML atamaları ve appendSafeMarkup 'style' niteliği",
    },
    {
        "id": "SEC-06",
        "severity": "P1",
        "owner": "egitim",
        "targets": (
            "src/nyxzos/ui/server.py:1243-1254",
            "src/nyxzos/ui/server.py:1567-1576",
        ),
        "test_file": "tests/security/test_brain_tools_ui_xss_and_memory_authz.py",
        "test_name": "test_finding_memory_delete_api_and_slash_unut_protect_research_namespace",
        "summary": "DELETE /api/memory/<id> ve /unut komutu doğrulanmış research kayıtlarını onaysız silebiliyor",
    },
    {
        "id": "SEC-07",
        "severity": "P1",
        "owner": "egitim/veri",
        "targets": (
            "src/nyxzos/ui/server.py:1326-1346",
            "src/nyxzos/memory/store.py:1092-1120",
        ),
        "test_file": "tests/security/test_brain_tools_ui_xss_and_memory_authz.py",
        "test_name": "test_finding_memory_patch_cannot_promote_user_record_to_verified_research",
        "summary": "PATCH /api/memory/<id> user kaydını verified research namespace'ine yükseltebiliyor",
    },
    {
        "id": "SEC-08",
        "severity": "P1",
        "owner": "egitim",
        "targets": (
            "src/nyxzos/ui/server.py:801-820",
            "src/nyxzos/ui/server.py:1160-1172",
            "src/nyxzos/ui/server.py:1285-1312",
        ),
        "test_file": "tests/security/test_brain_tools_ui_xss_and_memory_authz.py",
        "test_name": "test_finding_persona_api_blocks_cross_origin_csrf_rollback_and_implicit_patch",
        "summary": "POST /api/persona/rollback basit CSRF kabul ediyor ve PATCH /api/persona explicit=False izin veriyor",
    },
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
        "id": "SEC-10",
        "severity": "P1",
        "owner": "veri",
        "targets": ("src/nyxzos/data/synth_math.py:566",),
        "test_file": "tests/security/test_repo_network_and_unsafe_loading_audit.py",
        "test_name": "test_finding_synth_math_verify_avoids_sympify_code_execution",
        "summary": "synth_math.verify_word_multi_sympy sympy.sympify ile güvenilmeyen ifadede kod yürütebiliyor",
    },
    {
        "id": "SEC-11",
        "severity": "P1",
        "owner": "veri/mimari",
        "targets": (
            "src/nyxzos/data/synth_math.py:566",
            "src/nyxzos/orchestrator/word_solver.py:60",
            "src/nyxzos/orchestrator/chain.py:149",
            "src/nyxzos/orchestrator/chain.py:181",
        ),
        "test_file": "tests/security/test_repo_network_and_unsafe_loading_audit.py",
        "test_name": "test_finding_src_has_zero_sympify_or_parse_expr_calls",
        "summary": "src/nyxzos altında toplam 4 eval-tabanlı SymPy (sympify/parse_expr) çağrısı var",
    },
    {
        "id": "SEC-12",
        "severity": "P2",
        "owner": "veri",
        "targets": ("src/nyxzos/collect/code_tasks.py:1137",),
        "test_file": "tests/security/test_repo_network_and_unsafe_loading_audit.py",
        "test_name": "test_finding_src_has_no_in_process_exec_outside_pyrun_sandbox",
        "summary": "collect/code_tasks.py ebeveyn süreçte pyrun kum havuzu dışında exec() çağırıyor",
    },
    {
        "id": "SEC-13",
        "severity": "P2",
        "owner": "egitim",
        "targets": (
            "tests/train/test_bf16_numerics.py:80",
            "tests/train/test_fsdp_cpu.py:101",
            "tests/train/test_fsdp_cpu.py:122",
            "tests/train/test_fsdp_cpu.py:151",
            "tests/train/test_ddp_cpu.py:123",
            "tests/train/test_ddp_cpu.py:126",
        ),
        "test_file": "tests/security/test_repo_network_and_unsafe_loading_audit.py",
        "test_name": "test_finding_tests_torch_load_calls_enforce_weights_only_true",
        "summary": "tests/train altında 8 torch.load() çağrısında weights_only=True eksik",
    },
    {
        "id": "SEC-14",
        "severity": "P1",
        "owner": "veri",
        "targets": ("src/nyxzos/data/sft_package.py:124-158",),
        "test_file": "tests/security/test_sft_audit.py",
        "test_name": "test_finding_sft_package_blocks_model_taslak_author_type",
        "summary": "build_sft_package onaylı parti/pilot içindeki yazar_turu='model-taslak' kayıtlarını paketliyor",
    },
    {
        "id": "SEC-15",
        "severity": "P1",
        "owner": "veri",
        "targets": ("src/nyxzos/data/sft_package.py:135-199",),
        "test_file": "tests/security/test_sft_audit.py",
        "test_name": "test_finding_sft_package_blocks_leaked_batch",
        "summary": "build_sft_package gate_sft_package son kapısını çağırmadığı için eval_v5/chain sızıntılı partiyi paketliyor",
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
