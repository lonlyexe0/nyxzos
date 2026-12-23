"""Repo geneli bağımlılık/ağ ve güvensiz yükleme denetimi testleri.

Kapsam:
  1) tests/conftest.py ağ koruması: socket.connect / connect_ex / create_connection / sendto
     127.0.0.1 dışına çıkarsa test kırmızı + ihlali yapan testin nodeid'si raporlanır.
  2) Çalışma anı ağ yolları envanteri (urllib, requests, http.client, socket) + her birinin
     açık bayrak arkasında (varsayılan kapalı) veya yalnız 127.0.0.1 yerel olduğunun denetimi.
  3) pickle / torch.load(weights_only=False veya eksik) / eval / exec / yaml.load / sympify
     güvensiz yükleme ve kod yürütme taraması.

Sıfır gerçek ağ: tüm bağlantı testleri yalnız 127.0.0.1 veya conftest ağ engelleyici üzerinde çalışır.
"""
from __future__ import annotations

import socket
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

from nyxzos.curiosity.web import ReadOnlyResearchClient, ResearchFetchError
from nyxzos.data.synth_math import verify_word_multi_sympy
from nyxzos.orchestrator.pandora import web_client_from_settings
from nyxzos.security import (
    audit_repo,
    format_repo_audit_table,
    scan_network_paths,
    scan_unsafe_loading,
)
from nyxzos.ui.__main__ import build_parser as build_ui_parser
from nyxzos.world.protocol import TcpTransport

ROOT = Path(__file__).resolve().parents[2]


def _get_conftest_module():
    for name, mod in list(sys.modules.items()):
        if mod is not None and getattr(mod, "__file__", None):
            try:
                if Path(mod.__file__).resolve() == (ROOT / "tests" / "conftest.py").resolve():
                    return mod
            except OSError:
                continue
    raise AssertionError("tests/conftest.py yüklü değil")


# ===========================================================================
# 1. CONFTEST AĞ KORUMASI (YALNIZ 127.0.0.1 İZİNLİ)
# ===========================================================================

def test_conftest_network_guard_blocks_external_connect_with_test_nodeid_and_allows_loopback():
    conftest = _get_conftest_module()
    expected_node = "test_conftest_network_guard_blocks_external_connect_with_test_nodeid_and_allows_loopback"

    # 1) 127.0.0.1 dışına socket.connect / connect_ex / create_connection / urllib engellenmeli + test adı görünmeli
    with conftest.expect_network_block():
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            with pytest.raises(conftest.NetworkBlockedError) as exc1:
                s.connect(("93.184.216.34", 80))
            assert expected_node in str(exc1.value)
            assert "93.184.216.34:80" in str(exc1.value)

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            with pytest.raises(conftest.NetworkBlockedError) as exc2:
                s.connect_ex(("1.1.1.1", 443))
            assert expected_node in str(exc2.value)

        with pytest.raises(conftest.NetworkBlockedError) as exc3:
            socket.create_connection(("example.com", 80), timeout=0.5)
        assert expected_node in str(exc3.value)

        with pytest.raises(conftest.NetworkBlockedError) as exc4:
            urllib.request.urlopen("http://93.184.216.34/", timeout=0.5)
        assert expected_node in str(exc4.value)

    # 2) 127.0.0.1 yerel sahte sunucuya bağlantı sorunsuz çalışmalı
    class _OkHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(b"yerel-ok")

        def log_message(self, *_args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _OkHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{srv.server_port}/", timeout=3.0) as resp:
            assert resp.status == 200
            assert resp.read() == b"yerel-ok"
    finally:
        srv.shutdown()
        th.join(timeout=3.0)
        srv.server_close()


def test_conftest_network_guard_records_violation_even_if_exception_is_swallowed():
    """Kod içindeki `except Exception:` NetworkBlockedError'ı yutsa bile ihlal nodeid ile kaydedilir."""
    conftest = _get_conftest_module()
    nodeid = conftest._CURRENT_TEST_NODEID
    assert "test_conftest_network_guard_records_violation_even_if_exception_is_swallowed" in nodeid

    try:
        socket.create_connection(("93.184.216.34", 443), timeout=0.1)
    except Exception:
        pass

    recorded = conftest._NETWORK_VIOLATIONS.pop(nodeid, [])
    assert len(recorded) == 1
    assert nodeid in recorded[0]
    assert "93.184.216.34:443" in recorded[0]


# ===========================================================================
# 2. ÇALIŞMA ANI AĞ YOLLARI ENVANTERİ + VARSAYILAN KAPALI BAYRAK DENETİMİ
# ===========================================================================

def test_runtime_network_inventory_is_bounded_and_pandora_ui_default_safe():
    net = scan_network_paths(ROOT, subdirs=("src/nyxzos", "scripts"))
    found_files = {row["file"] for row in net["inventory"]}
    # Sadece bilinen 3 çalışma anı ağ modülü olmalı (beklenmedik requests/httpx/urllib/socket girişi yok)
    assert net["unclassified"] == [], f"Sınıflandırılmamış ağ modülü tespit edildi: {net['unclassified']}"
    assert found_files == {
        "src/nyxzos/curiosity/web.py",
        "src/nyxzos/ui/server.py",
        "src/nyxzos/world/protocol.py",
    }

    # Pandora web istemcisi varsayılan KAPALI (enabled=False) ve config'te pandora.web: false
    client = ReadOnlyResearchClient()
    assert client.enabled is False
    with pytest.raises(ResearchFetchError):
        client.fetch("https://example.com/")
    assert web_client_from_settings(None) is None
    assert web_client_from_settings({}) is None
    assert web_client_from_settings({"web": False}) is None

    brain_v5 = yaml.safe_load((ROOT / "configs" / "brain_v5.yaml").read_text(encoding="utf-8"))
    assert brain_v5.get("pandora", {}).get("web") is False

    # UI CLI --open varsayılan False, sunucu sabit 127.0.0.1, statik dosyalarda dış http(s) CDN yok
    ui_args = build_ui_parser().parse_args(["--config", "configs/brain_v5.yaml"])
    assert ui_args.open is False
    server_src = (ROOT / "src" / "nyxzos" / "ui" / "server.py").read_text(encoding="utf-8")
    assert 'LocalServer(("127.0.0.1",port),Handler)' in server_src
    for static_file in (ROOT / "src" / "nyxzos" / "ui" / "static").glob("*"):
        if static_file.is_file():
            content = static_file.read_text(encoding="utf-8")
            assert "http://" not in content and "https://" not in content, f"Dış URL bulundu: {static_file.name}"

    # pyproject.toml runtime bağımlılıklarında requests/httpx/aiohttp/huggingface_hub yok
    pyproject_text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for pkg in ("requests", "httpx", "aiohttp", "huggingface_hub", "urllib3"):
        assert pkg not in pyproject_text


@pytest.mark.xfail(
    strict=True,
    reason="BULGU [P2 Açık Uzak Ağ Bayrağı Eksik]: world/protocol.py TcpTransport(host=...) allow_remote=False varsayılan koruması olmadan 127.0.0.1 dışı hosta bağlanmayı deniyor",
)
def test_finding_tcp_transport_requires_explicit_opt_in_for_non_loopback_hosts():
    conftest = _get_conftest_module()
    # TcpTransport uzak bir adrese açık `allow_remote=True` olmadan ValueError/PermissionError ile engel koymalı;
    # şu an doğrudan socket.create_connection çağırıp ağ korumasına (NetworkBlockedError) çarpıyor.
    with conftest.expect_network_block():
        with pytest.raises((ValueError, PermissionError)):
            TcpTransport(host="93.184.216.34", port=7777, timeout=0.5)


# ===========================================================================
# 3. GÜVENSİZ YÜKLEME / DESERİALİZASYON / EVAL-EXEC TARAMASI
# ===========================================================================

def test_src_and_scripts_have_zero_pickle_torch_load_yaml_load_numpy_pickle_or_builtin_eval():
    findings = scan_unsafe_loading(ROOT, subdirs=("src/nyxzos", "scripts"), include_tests=False)
    forbidden_categories = {
        "pickle_import",
        "unsafe_torch_load",
        "unsafe_yaml_load",
        "unsafe_numpy_load",
        "builtin_eval",
    }
    hits = [f for f in findings if f["category"] in forbidden_categories]
    assert hits == [], f"Kaynak kodda yasak yükleme/eval bulundu: {hits}"


def test_repo_audit_scanner_detects_synthetic_unsafe_patterns_without_false_positives(tmp_path: Path):
    src_dir = tmp_path / "src" / "nyxzos"
    src_dir.mkdir(parents=True)
    # Kötü örnekler
    (src_dir / "bad.py").write_text(
        "\n".join(
            [
                "import pickle",
                "import requests",
                "import torch",
                "import yaml",
                "import numpy as np",
                "import sympy as sp",
                "def f(x, p):",
                "    _ = torch.load(p)",
                "    _ = torch.load(p, weights_only=False)",
                "    _ = yaml.load(x)",
                "    _ = np.load(p, allow_pickle=True)",
                "    _ = eval(x)",
                "    exec(x)",
                "    return sp.sympify(x)",
            ]
        ),
        encoding="utf-8",
    )
    # Temiz örnekler (model.eval(), yaml.safe_load, weights_only=True, allow_pickle=False)
    (src_dir / "good.py").write_text(
        "\n".join(
            [
                "import torch",
                "import yaml",
                "import numpy as np",
                "def g(model, p, text):",
                "    model.eval()",
                "    _ = torch.load(p, map_location='cpu', weights_only=True)",
                "    _ = yaml.safe_load(text)",
                "    return np.load(p, allow_pickle=False)",
            ]
        ),
        encoding="utf-8",
    )

    report = audit_repo(tmp_path)
    assert "src/nyxzos/bad.py" in report["network"]["unclassified"]
    bad_cats = {f["category"] for f in report["unsafe_src"] if f["file"] == "src/nyxzos/bad.py"}
    assert {
        "pickle_import",
        "unsafe_torch_load",
        "unsafe_yaml_load",
        "unsafe_numpy_load",
        "builtin_eval",
        "in_process_exec",
        "sympy_eval_parser",
    } <= bad_cats
    good_hits = [f for f in report["unsafe_src"] if f["file"] == "src/nyxzos/good.py"]
    assert good_hits == [], f"Temiz kodda yanlış pozitif: {good_hits}"
    table = format_repo_audit_table(report)
    assert "src/nyxzos/bad.py" in table


@pytest.mark.xfail(
    strict=True,
    reason="BULGU [P1 RCE]: data/synth_math.py verify_word_multi_sympy (L566) sympy.sympify ile güvenilmeyen problem sözlüğünde keyfi kod yürütebiliyor",
)
def test_finding_synth_math_verify_avoids_sympify_code_execution():
    marker: list[int] = []
    sys.modules["_nyx_synth_math_rce_probe"] = marker  # type: ignore[assignment]
    try:
        problem = {
            "intermediate_steps": [
                {"expression": "__import__('_nyx_synth_math_rce_probe').append(1) or 1", "result": "1"},
                {"expression": "1 + 1", "result": "2"},
            ],
            "answer": "2",
        }
        verify_word_multi_sympy(problem)
        assert marker == [], "synth_math.verify_word_multi_sympy sympy.sympify ile keyfi kod yürüttü!"
    finally:
        sys.modules.pop("_nyx_synth_math_rce_probe", None)


@pytest.mark.xfail(
    strict=True,
    reason="BULGU [P1 Yasak eval-tabanlı SymPy]: src/nyxzos/ içinde 4 sympify/parse_expr çağrısı var (data/synth_math.py:566, orchestrator/word_solver.py:60, orchestrator/chain.py:149,181)",
)
def test_finding_src_has_zero_sympify_or_parse_expr_calls():
    findings = scan_unsafe_loading(ROOT, subdirs=("src/nyxzos", "scripts"), include_tests=False)
    sympy_hits = [f for f in findings if f["category"] == "sympy_eval_parser"]
    assert sympy_hits == [], f"Eval-tabanlı SymPy ayrıştırıcı çağrıları: {sympy_hits}"


@pytest.mark.xfail(
    strict=True,
    reason="BULGU [P2 Süreç İçi exec]: collect/code_tasks.py _expected_generated_solution (L1039) pyrun kum havuzu yerine ebeveyn süreçte zaman aşımısız exec() çağırıyor",
)
def test_finding_src_has_no_in_process_exec_outside_pyrun_sandbox():
    findings = scan_unsafe_loading(ROOT, subdirs=("src/nyxzos", "scripts"), include_tests=False)
    in_proc = [f for f in findings if f["category"] == "in_process_exec"]
    assert in_proc == [], f"Kum havuzu dışı süreç-içi exec() çağrısı: {in_proc}"


@pytest.mark.xfail(
    strict=True,
    reason="BULGU [P2 Güvensiz torch.load]: tests/train/ içinde 8 torch.load() çağrısında weights_only=True eksik (test_bf16_numerics.py:80, test_fsdp_cpu.py:101/122/151, test_ddp_cpu.py:123x2/126x2)",
)
def test_finding_tests_torch_load_calls_enforce_weights_only_true():
    report = audit_repo(ROOT)
    assert report["test_unsafe_loaders"] == [], f"weights_only=True eksik torch.load çağrıları: {report['test_unsafe_loaders']}"
