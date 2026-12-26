"""Brain araç yolları, birim ayrıştırıcı ReDoS, Hephaistos UI XSS ve Hafıza/Persona yetkisiz silme denetimi.

Kapsam:
  1) Brain araçları: chain/word_solver/arith/SymPy (sympify/parse_expr kod yürütme riski, uzun üs / büyük sayı / özyineleme DoS)
  2) Birim ayrıştırıcı (`eval/units.py`): kuadratik ReDoS ve erken uzunluk sınırı
  3) Hephaistos kod cevabı UI'da (`ui/static/app.js`): textContent/esc XSS doğrulaması ve kalan innerHTML kullanımı
  4) Hafıza / Persona API'si (`ui/server.py`, `memory/store.py`, `memory/persona.py`): yetkisiz silme, namespace aşımı, CSRF/Origin

Mevcut kodda doğrulanan açıklar `xfail(strict=True)` ile izlenir (düzeltilince XPASS→kalıcı regresyon testi olur).
"""
from __future__ import annotations

import http.client
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from nyxzos.eval.math_verify import verify as math_verify
from nyxzos.eval.units import parse_physical_unit
from nyxzos.memory import MemoryStore
from nyxzos.orchestrator.arith import ArithError, evaluate as arith_evaluate
from nyxzos.orchestrator.chain import _parse as chain_parse, extract_formula
from nyxzos.orchestrator.word_solver import _Steps as WordSolverSteps, solve_word_problem
from nyxzos.ui.server import create_app

ROOT = Path(__file__).resolve().parents[2]
APP_JS = ROOT / "src" / "nyxzos" / "ui" / "static" / "app.js"
WORD_SOLVER_PY = ROOT / "src" / "nyxzos" / "orchestrator" / "word_solver.py"
CHAIN_PY = ROOT / "src" / "nyxzos" / "orchestrator" / "chain.py"


class _StubBrain:
    def __init__(self, memory: MemoryStore | None = None):
        self.memory = memory
        self.tool_mode = "aracsiz"

    def answer(self, text: str) -> dict[str, Any]:
        return {
            "answer": '```python\nprint("<img src=x onerror=alert(1)>")\n```',
            "speaker": "Hephaistos",
            "speaker_key": "kod",
            "route": ["kod"],
            "code_run": {
                "ok": True,
                "stdout": '<script>alert("stdout-xss")</script>',
                "stderr": '<img src=x onerror="alert(2)">',
            },
        }


def _start_ui(tmp_path: Path):
    static = tmp_path / "static"
    static.mkdir(exist_ok=True)
    (static / "index.html").write_text("<!doctype html><html><body>ok</body></html>", encoding="utf-8")
    mem = MemoryStore(tmp_path / "mem.db")

    def factory():
        return _StubBrain(memory=mem)

    factory.memory_store = mem
    factory.memory_db_path = tmp_path / "mem.db"

    app = create_app(tmp_path / "ui.db", factory, static, port=0)
    thread = threading.Thread(target=app.serve_forever, daemon=True)
    thread.start()
    return app, thread, mem


def _stop_ui(app, thread, mem):
    app.shutdown()
    thread.join(timeout=3.0)
    app.server_close()
    app.store.close()
    mem.close()


def _http_req(port: int, method: str, target: str, body: bytes | None = None, headers: dict[str, str] | None = None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5.0)
    try:
        conn.request(method, target, body=body, headers=headers or {})
        resp = conn.getresponse()
        return resp.status, dict(resp.getheaders()), resp.read()
    finally:
        conn.close()


# ===========================================================================
# 1. BRAIN ARAÇ YOLLARI — word_solver, arith, chain, math_verify (SymPy)
# ===========================================================================

def test_math_verify_and_arith_block_code_exec_and_large_exponents():
    """Mevcut güvenli savunmalar: math_verify ve arith __import__/eval ve aşırı büyük üsleri reddeder."""
    for payload in (
        "__import__('os').system('echo pwn')",
        "eval('1+1')",
        "open('/etc/passwd').read()",
        "9^999999",
        "2**100000",
        "(" * 200 + "1" + ")" * 200,
    ):
        res = math_verify(payload, "1", timeout=0.5)
        assert res["ok"] is not True

    for bad_arith in ("__import__('os')", "eval('1')", "2^65", "10^65", "2**10"):
        with pytest.raises(ArithError):
            arith_evaluate(bad_arith)


def test_finding_chain_parse_expr_blocks_arbitrary_code_execution():
    marker: list[int] = []
    sys.modules["_nyx_chain_rce_probe"] = marker  # type: ignore[assignment]
    try:
        try:
            chain_parse("__import__('_nyx_chain_rce_probe').append(1)", set())
        except Exception:
            pass
        assert marker == [], "chain._parse keyfi Python kodu yürüttü!"
        # extract_formula da __import__ içeren formülleri reddetmeli ve parse_expr kullanmamalı
        assert extract_formula('t = __import__("os").getpid() + h', {"h"}) is None
        assert "parse_expr(" not in CHAIN_PY.read_text(encoding="utf-8")
    finally:
        sys.modules.pop("_nyx_chain_rce_probe", None)


def test_finding_word_solver_avoids_sympify_code_execution():
    marker: list[int] = []
    sys.modules["_nyx_ws_rce_probe"] = marker  # type: ignore[assignment]
    try:
        steps = WordSolverSteps()
        try:
            steps("probe", "__import__('_nyx_ws_rce_probe').append(1) or 1")
        except Exception:
            pass
        assert marker == [], "word_solver._Steps sympy.sympify üzerinden keyfi kod yürüttü!"
        assert "sympify(" not in WORD_SOLVER_PY.read_text(encoding="utf-8")
    finally:
        sys.modules.pop("_nyx_ws_rce_probe", None)


def test_finding_arith_blocks_recursion_crash_bare_huge_atom_and_tiny_denominator_dos():
    # 1) Derin parantez RecursionError yerine ArithError fırlatmalı
    with pytest.raises(ArithError):
        arith_evaluate("(" * 1500 + "1" + ")" * 1500)

    # 2) Çıplak büyük sayı da _MAX_ABS (10^30) sınırına tabi olmalı
    with pytest.raises(ArithError):
        arith_evaluate("9" * 100)

    # 3) Küçük kesirin üssü (abs < 1 olsa da) payda bit-uzunluğu sınırıyla reddedilmeli (fmt() CPU kilidi önlenmeli)
    with pytest.raises(ArithError):
        arith_evaluate("((1/10^30)^64)^64")


# ===========================================================================
# 2. BİRİM AYRIŞTIRICI (`eval/units.py`) — ReDoS
# ===========================================================================

def test_units_parser_valid_and_short_invalid_units_fast():
    assert parse_physical_unit("m/s²") is not None
    assert parse_physical_unit("km/h") is not None
    assert parse_physical_unit("invalid_unit_xyz") is None
    assert parse_physical_unit("m/s/s") is None


def test_finding_units_parser_resists_quadratic_whitespace_redos():
    # 20.000 boşluklu girdi erken uzunluk sınırı veya doğrusal normalleştirme ile < 50 ms'de reddedilmeli
    payload = "m" + (" " * 20_000) + "s"
    t0 = time.perf_counter()
    result = parse_physical_unit(payload)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert result is None, "20.002 karakterlik ham birim ifadesi reddedilmeli"
    assert elapsed_ms < 50.0, f"units.parse_physical_unit O(N²) ReDoS: {elapsed_ms:.1f} ms"


# ===========================================================================
# 3. HEPHAİSTOS KOD CEVABI UI'DA — XSS (`textContent` / `appendSafeMarkup` / `innerHTML`)
# ===========================================================================

def test_hephaistos_code_reply_uses_append_safe_markup_textcontent_and_escapes_code_and_output(tmp_path: Path):
    """Mevcut UI XSS savunması: Hephaistos kod bloğu ve code_run stdout/stderr esc() + appendSafeMarkup(textContent) ile işlenir."""
    js = APP_JS.read_text(encoding="utf-8")
    # renderCodeBlock tüm dinamik alanları esc() ile kaçışlamalı
    rcb_start = js.index("function renderCodeBlock(")
    rcb_end = js.index("function buildRightColumn(")
    rcb = js[rcb_start:rcb_end]
    assert "esc(padRight(part" in rcb
    assert "esc(code)" in rcb
    assert "esc(shortOutput.slice(0, 1600))" in rcb
    assert "esc(before)" in rcb
    assert "esc(after)" in rcb

    # renderBody bodyEl.innerHTML yerine appendSafeMarkup (node.textContent) kullanmalı
    rb_start = js.index("function renderBody(")
    rb_end = js.index("function renderInputRow(")
    rb = js[rb_start:rb_end]
    assert "bodyEl.innerHTML" not in rb
    assert "appendSafeMarkup(bodyEl," in rb
    assert "node.textContent = decode(match[3])" in js

    # Canlı SSE uç noktası code_run stdout/stderr XSS yüklerini JSON içinde ham HTML enjeksiyonu olmadan taşır
    app, thread, mem = _start_ui(tmp_path)
    try:
        st_c, _, body_c = _http_req(app.server_port, "POST", "/api/chats", body=b"{}", headers={"Content-Type": "application/json"})
        cid = json.loads(body_c)["id"]
        st, hdrs, body = _http_req(
            app.server_port,
            "POST",
            f"/api/chats/{cid}/messages",
            body=json.dumps({"content": "Hephaistos, test yaz"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st == 200
        assert hdrs.get("Content-Type", "").startswith("text/event-stream")
        meta_events = [
            json.loads(line[6:])
            for line in body.decode("utf-8").splitlines()
            if line.startswith("data: ")
        ]
        code_runs = [e["code_run"] for e in meta_events if isinstance(e, dict) and isinstance(e.get("code_run"), dict)]
        assert code_runs and code_runs[0]["stdout"] == '<script>alert("stdout-xss")</script>'
    finally:
        _stop_ui(app, thread, mem)


def test_finding_ui_app_js_eliminates_remaining_innerhtml_sinks_and_style_attr():
    js = APP_JS.read_text(encoding="utf-8")
    assert ".innerHTML" not in js, "app.js içinde hâlâ doğrudan .innerHTML atamaları var (headEl/midSepEl/footEl)"
    asm_start = js.index("function appendSafeMarkup(")
    asm_end = js.index("function visLen(")
    assert '"style"' not in js[asm_start:asm_end]
    assert "X-Nyxzos-Requested-With" in js


# ===========================================================================
# 4. HAFIZA VE PERSONA API'SİNDE YETKİSİZ SİLME / DEĞİŞTİRME / CSRF
# ===========================================================================

def test_memory_wipe_existing_defense_requires_token_phrase_and_protects_research(tmp_path: Path):
    """Mevcut savunma: /api/memory/wipe 2 adımlı belirteç + onay metni ister ve yalnız user namespace'ini siler."""
    app, thread, mem = _start_ui(tmp_path)
    try:
        port = app.server_port
        mem.add("kullanıcı notu", kind="note", source="user", namespace="user")
        rid_res = mem.add(
            "doğrulanmış araştırma bulgusu",
            kind="arastirma_sonucu",
            source="NYX-000001",
            namespace="research",
            confidence=0.9,
            verification_status="dogrulandi",
        )
        # Yanlış belirteçle silme reddedilmeli (403)
        st_bad, _, _ = _http_req(
            port,
            "POST",
            "/api/memory/wipe",
            body=json.dumps({"confirmation_token": "sahte", "confirm_text": "KULLANICI HAFIZASINI SIL"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st_bad == 403

        # Geçerli 2 adımlı wipe yalnız user'ı siler, research kaydını korur
        st_p, _, body_p = _http_req(port, "POST", "/api/memory/wipe/prepare", body=b"{}", headers={"Content-Type": "application/json"})
        assert st_p == 200
        tok = json.loads(body_p)["confirmation_token"]
        st_w, _, _ = _http_req(
            port,
            "POST",
            "/api/memory/wipe",
            body=json.dumps({"confirmation_token": tok, "confirm_text": "KULLANICI HAFIZASINI SIL"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st_w == 200
        assert mem.list_records(namespace="user", limit=10) == []
        assert any(r["id"] == rid_res for r in mem.list_records(namespace="research", limit=10))
    finally:
        _stop_ui(app, thread, mem)


def test_finding_memory_delete_api_and_slash_unut_protect_research_namespace(tmp_path: Path):
    app, thread, mem = _start_ui(tmp_path)
    try:
        port = app.server_port
        rid_user = mem.add("kullanıcı notu", kind="note", source="ui_chat", namespace="user")
        rid_res1 = mem.add(
            "doğrulanmış araştırma 1",
            kind="arastirma_sonucu",
            source="NYX-000001",
            namespace="research",
            confidence=0.9,
            verification_status="dogrulandi",
        )
        rid_res2 = mem.add(
            "doğrulanmış araştırma 2",
            kind="arastirma_sonucu",
            source="NYX-000002",
            namespace="research",
            confidence=0.9,
            verification_status="dogrulandi",
        )
        # 1) DELETE /api/memory/<research_id> doğrulanmış research kaydını onaysız silememeli (403)
        st_del, _, _ = _http_req(
            port,
            "DELETE",
            f"/api/memory/{rid_res1}",
            headers={"X-Nyxzos-Requested-With": "1"},
        )
        assert st_del == 403, f"DELETE /api/memory research kaydını sildi: HTTP {st_del}"
        assert any(r["id"] == rid_res1 for r in mem.list_records(namespace="research", limit=10))

        # 1b) DELETE /api/memory/<user_id> normal user kaydını silebilmeli
        st_del_u, _, _ = _http_req(
            port,
            "DELETE",
            f"/api/memory/{rid_user}",
            headers={"X-Nyxzos-Requested-With": "1"},
        )
        assert st_del_u == 200
        assert all(r["id"] != rid_user for r in mem.list_records(namespace="user", limit=10))

        # 2) Sohbet /unut <research_id> komutu da doğrulanmış research kaydını silememeli
        st_c, _, body_c = _http_req(port, "POST", "/api/chats", body=b"{}", headers={"Content-Type": "application/json"})
        cid = json.loads(body_c)["id"]
        _http_req(
            port,
            "POST",
            f"/api/chats/{cid}/messages",
            body=json.dumps({"content": f"/unut {rid_res2}"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert any(r["id"] == rid_res2 for r in mem.list_records(namespace="research", limit=10)), (
            "/unut komutu doğrulanmış research kaydını sildi"
        )

        # 3) Research kaydı yalnız 2 adımlı açık onay akışıyla silinebilmeli
        st_prep, _, body_prep = _http_req(
            port,
            "POST",
            "/api/memory/research/delete/prepare",
            body=json.dumps({"id": rid_res1}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st_prep == 200
        prep = json.loads(body_prep)
        assert prep["id"] == rid_res1 and prep["confirmation_token"]

        # Yanlış onay metni (400) ve yanlış belirteç (403) reddedilmeli
        st_bad_phrase, _, _ = _http_req(
            port,
            "POST",
            "/api/memory/research/delete",
            body=json.dumps({"id": rid_res1, "confirmation_token": prep["confirmation_token"], "confirm_text": "yanlış"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st_bad_phrase == 400
        st_bad_tok, _, _ = _http_req(
            port,
            "POST",
            "/api/memory/research/delete",
            body=json.dumps({"id": rid_res1, "confirmation_token": "sahte", "confirm_text": prep["confirm_text"]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st_bad_tok == 403

        # Geçerli 2 adımlı onay research kaydını siler ve aynı belirtecin tekrarını (403) engeller
        st_ok, _, _ = _http_req(
            port,
            "POST",
            "/api/memory/research/delete",
            body=json.dumps({"id": rid_res1, "confirmation_token": prep["confirmation_token"], "confirm_text": prep["confirm_text"]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st_ok == 200
        assert all(r["id"] != rid_res1 for r in mem.list_records(namespace="research", limit=10))
        st_replay, _, _ = _http_req(
            port,
            "POST",
            "/api/memory/research/delete",
            body=json.dumps({"id": rid_res1, "confirmation_token": prep["confirmation_token"], "confirm_text": prep["confirm_text"]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st_replay == 403
    finally:
        _stop_ui(app, thread, mem)


def test_finding_memory_patch_cannot_promote_user_record_to_verified_research(tmp_path: Path):
    app, thread, mem = _start_ui(tmp_path)
    try:
        port = app.server_port
        rid_user = mem.add("uydurma bilgi", kind="note", source="ui_chat", namespace="user")
        for bad_patch in (
            {"namespace": "research", "verification_status": "dogrulandi", "confidence": 1.0},
            {"namespace": "research"},
            {"verification_status": "dogrulandi"},
            {"confidence": 0.99},
        ):
            st, _, _ = _http_req(
                port,
                "PATCH",
                f"/api/memory/{rid_user}",
                body=json.dumps(bad_patch).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            assert st in (400, 403), f"PATCH /api/memory salt okunur alanı kabul etti ({bad_patch}): HTTP {st}"
        # Metin düzenlemesi hâlâ çalışır
        st_ok, _, body_ok = _http_req(
            port,
            "PATCH",
            f"/api/memory/{rid_user}",
            body=json.dumps({"text": "güncel kullanıcı notu"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st_ok == 200 and json.loads(body_ok)["text"] == "güncel kullanıcı notu"
    finally:
        _stop_ui(app, thread, mem)


def test_finding_persona_api_blocks_cross_origin_csrf_rollback_and_implicit_patch(tmp_path: Path):
    app, thread, mem = _start_ui(tmp_path)
    try:
        port = app.server_port
        # Önce açık (explicit=True) geçerli bir persona değişikliği yap
        st_set, _, _ = _http_req(
            port,
            "PATCH",
            "/api/persona",
            body=json.dumps({"style": {"length": "short"}, "explicit": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        assert st_set == 200

        # 1) Yabancı Origin + Content-Type: text/plain + boş gövde (CORS preflight'sız basit POST) engellenmeli
        st_csrf, _, _ = _http_req(
            port,
            "POST",
            "/api/persona/rollback",
            body=b"",
            headers={"Origin": "https://evil.example", "Content-Type": "text/plain"},
        )
        assert st_csrf == 403, f"Cross-origin CSRF persona rollback başarılı oldu: HTTP {st_csrf}"

        # 1b) Yabancı Host başlığı reddedilmeli (403)
        st_host, _, _ = _http_req(
            port,
            "POST",
            "/api/persona/rollback",
            body=b"{}",
            headers={"Host": "evil.example", "Content-Type": "application/json"},
        )
        assert st_host == 403

        # 1c) Boş gövdede application/json veya X-Nyxzos-Requested-With olmadan POST/PATCH/DELETE reddedilmeli
        for method, target in (
            ("POST", "/api/persona/rollback"),
            ("PATCH", "/api/persona"),
            ("DELETE", "/api/chats/nonexistent"),
        ):
            st_no_hdr, _, _ = _http_req(port, method, target, body=b"", headers={"Content-Type": "text/plain"})
            assert st_no_hdr in (400, 403, 415), f"{method} {target} başlıksız kabul edildi: HTTP {st_no_hdr}"

        # 2) explicit=False veya explicit eksik ile API üzerinden persona değişikliği reddedilmeli
        for bad_body in (
            {"style": {"formality": "casual"}, "explicit": False},
            {"style": {"formality": "casual"}},
        ):
            st_imp, _, _ = _http_req(
                port,
                "PATCH",
                "/api/persona",
                body=json.dumps(bad_body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            assert st_imp == 400, f"PATCH /api/persona {bad_body} kabul etti: HTTP {st_imp}"

        # 3) Yerel Origin + X-Nyxzos-Requested-With ile boş gövdeli rollback çalışmalı
        st_ok, _, _ = _http_req(
            port,
            "POST",
            "/api/persona/rollback",
            body=b"",
            headers={"Origin": f"http://127.0.0.1:{port}", "X-Nyxzos-Requested-With": "1"},
        )
        assert st_ok == 200
    finally:
        _stop_ui(app, thread, mem)
