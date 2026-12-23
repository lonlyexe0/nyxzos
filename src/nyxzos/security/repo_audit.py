"""Repo geneli bağımlılık, çalışma anı ağ yolları ve güvensiz yükleme (AST) denetimi.

Sıfır ağ, yalnız standart kütüphane (`ast`, `pathlib`, `json`).
Kullanım:
  python -m nyxzos.security.repo_audit [--root .] [--json]
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path
from typing import Any

# Çalışma anında ağ I/O yapabilecek modüller (urllib.parse hariç — yalnız URL ayrıştırma)
NETWORK_TOP_MODULES: frozenset[str] = frozenset(
    {
        "requests",
        "httpx",
        "aiohttp",
        "urllib3",
        "socket",
        "ssl",
        "ftplib",
        "smtplib",
        "websockets",
        "huggingface_hub",
        "xmlrpc",
    }
)
NETWORK_SUBMODULES: frozenset[str] = frozenset(
    {
        "urllib.request",
        "urllib.error",
        "http.client",
        "http.server",
        "socketserver",
    }
)
UNSAFE_SERIALIZATION_MODULES: frozenset[str] = frozenset(
    {
        "pickle",
        "_pickle",
        "cPickle",
        "cloudpickle",
        "dill",
        "marshal",
        "shelve",
        "joblib",
    }
)
UNSAFE_YAML_FUNCS: frozenset[str] = frozenset(
    {
        "load",
        "unsafe_load",
        "full_load",
        "load_all",
        "unsafe_load_all",
    }
)
EVAL_BACKED_SYMPY_FUNCS: frozenset[str] = frozenset({"sympify", "parse_expr"})

# Bilinen ve denetlenen çalışma anı ağ modülleri (src/nyxzos/ görece yolu)
KNOWN_RUNTIME_NETWORK_MODULES: dict[str, dict[str, Any]] = {
    "src/nyxzos/curiosity/web.py": {
        "component": "ReadOnlyResearchClient (Pandora web)",
        "default_off": True,
        "gate": "enabled=False varsayılan; brain.yaml pandora.web: false + web_allowlist zorunlu",
        "local_only": False,
    },
    "src/nyxzos/ui/server.py": {
        "component": "Yerel UI sunucusu (ThreadingHTTPServer)",
        "default_off": True,
        "gate": "Yalnız python -m nyxzos.ui ile açık başlatma; sabit 127.0.0.1 dinleme",
        "local_only": True,
    },
    "src/nyxzos/world/protocol.py": {
        "component": "TcpTransport (Unity/world istemcisi)",
        "default_off": False,
        "gate": "Varsayılan host=127.0.0.1 ama uzak host için açık allow_remote bayrağı yok",
        "local_only": False,
    },
}

# Bilinen/kasıtlı kum havuzu içi exec (ayrı süreç + PEP 578 audit + Seatbelt)
KNOWN_SANDBOX_EXEC_FILES: frozenset[str] = frozenset({"src/nyxzos/tools/pyrun.py"})


def _dotted_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else ""
    return ""


def _rel_posix(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _is_network_import(module: str) -> bool:
    if not module:
        return False
    if module in NETWORK_SUBMODULES:
        return True
    top = module.split(".", 1)[0]
    if top in NETWORK_TOP_MODULES:
        return True
    if top == "urllib" and module != "urllib.parse":
        return True
    return False


def _keyword_const_bool(call: ast.Call, name: str) -> tuple[bool, Any]:
    for kw in call.keywords:
        if kw.arg == name:
            if isinstance(kw.value, ast.Constant):
                return True, kw.value.value
            return True, ast.unparse(kw.value)
    return False, None


def _iter_py_files(root: Path, subdirs: tuple[str, ...]) -> list[Path]:
    out: list[Path] = []
    for sub in subdirs:
        base = root / sub
        if base.is_dir():
            out.extend(sorted(base.rglob("*.py")))
    return out


def scan_network_paths(root: str | Path, *, subdirs: tuple[str, ...] = ("src/nyxzos", "scripts")) -> dict[str, Any]:
    """Kod tabanında çalışma anı ağ modüllerini (urllib.request, requests, http.client, socket vb.) tarar."""
    root_path = Path(root).resolve()
    by_file: dict[str, list[dict[str, Any]]] = {}

    for path in _iter_py_files(root_path, subdirs):
        rel = _rel_posix(path, root_path)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        entries: list[dict[str, Any]] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _is_network_import(alias.name):
                        entries.append({"line": node.lineno, "kind": "import", "module": alias.name})
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if _is_network_import(mod):
                    names = [a.name for a in node.names]
                    entries.append({"line": node.lineno, "kind": "from_import", "module": mod, "names": names})
                elif mod == "urllib":
                    for alias in node.names:
                        if alias.name != "parse":
                            entries.append(
                                {"line": node.lineno, "kind": "from_import", "module": f"urllib.{alias.name}"}
                            )
        if entries:
            entries.sort(key=lambda item: item["line"])
            by_file[rel] = entries

    inventory: list[dict[str, Any]] = []
    unclassified: list[str] = []
    missing_default_off: list[str] = []

    for rel, imports in sorted(by_file.items()):
        meta = KNOWN_RUNTIME_NETWORK_MODULES.get(rel)
        row = {
            "file": rel,
            "imports": imports,
            "classified": meta is not None,
            "component": meta["component"] if meta else "SINIFLANDIRILMAMIŞ",
            "default_off": bool(meta["default_off"]) if meta else False,
            "local_only": bool(meta["local_only"]) if meta else False,
            "gate": meta["gate"] if meta else "açık bayrak denetlenmedi",
        }
        inventory.append(row)
        if meta is None:
            unclassified.append(rel)
        elif not meta["default_off"]:
            missing_default_off.append(rel)

    return {
        "inventory": inventory,
        "unclassified": unclassified,
        "missing_default_off": missing_default_off,
    }


def scan_unsafe_loading(
    root: str | Path,
    *,
    subdirs: tuple[str, ...] = ("src/nyxzos", "scripts"),
    include_tests: bool = False,
) -> list[dict[str, Any]]:
    """AST ile pickle, güvensiz torch.load/yaml.load/np.load, bare eval/exec ve sympify/parse_expr tarar."""
    root_path = Path(root).resolve()
    targets = subdirs + (("tests",) if include_tests else ())
    findings: list[dict[str, Any]] = []

    for path in _iter_py_files(root_path, targets):
        rel = _rel_posix(path, root_path)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)

        # Modül içi takma ad haritası (ör. import sympy as sp, from sympy import sympify)
        aliases: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    bound = alias.asname or alias.name.split(".", 1)[0]
                    aliases[bound] = alias.name
                    top = alias.name.split(".", 1)[0]
                    if top in UNSAFE_SERIALIZATION_MODULES:
                        findings.append(
                            {
                                "file": rel,
                                "line": node.lineno,
                                "category": "pickle_import",
                                "severity": "P1",
                                "detail": f"import {alias.name}",
                            }
                        )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                top = mod.split(".", 1)[0]
                if top in UNSAFE_SERIALIZATION_MODULES:
                    findings.append(
                        {
                            "file": rel,
                            "line": node.lineno,
                            "category": "pickle_import",
                            "severity": "P1",
                            "detail": f"from {mod} import {', '.join(a.name for a in node.names)}",
                        }
                    )
                for alias in node.names:
                    bound = alias.asname or alias.name
                    aliases[bound] = f"{mod}.{alias.name}" if mod else alias.name

        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = _dotted_name(node.func)
            if not fn:
                continue

            # 1) Bare builtin eval(...) / exec(...) — model.eval() (ast.Attribute) DIŞARIDA tutulur
            if isinstance(node.func, ast.Name):
                resolved = aliases.get(node.func.id, node.func.id)
                if node.func.id == "eval":
                    findings.append(
                        {
                            "file": rel,
                            "line": node.lineno,
                            "category": "builtin_eval",
                            "severity": "P1",
                            "detail": "eval(...)",
                        }
                    )
                    continue
                if node.func.id == "exec":
                    findings.append(
                        {
                            "file": rel,
                            "line": node.lineno,
                            "category": "sandbox_exec" if rel in KNOWN_SANDBOX_EXEC_FILES else "in_process_exec",
                            "severity": "INFO" if rel in KNOWN_SANDBOX_EXEC_FILES else "P2",
                            "detail": "exec(...)",
                        }
                    )
                    continue
                if resolved.split(".")[-1] in EVAL_BACKED_SYMPY_FUNCS and (
                    "sympy" in resolved or node.func.id in EVAL_BACKED_SYMPY_FUNCS
                ):
                    findings.append(
                        {
                            "file": rel,
                            "line": node.lineno,
                            "category": "sympy_eval_parser",
                            "severity": "P1",
                            "detail": f"{fn}(...) [{resolved}]",
                        }
                    )
                    continue

            parts = fn.split(".")
            head = aliases.get(parts[0], parts[0])
            tail = parts[-1]
            resolved_dotted = ".".join([head, *parts[1:]]) if len(parts) > 1 else head

            # 2) torch.load(...) without weights_only=True
            if resolved_dotted == "torch.load" or fn == "torch.load":
                present, val = _keyword_const_bool(node, "weights_only")
                if not present or val is not True:
                    findings.append(
                        {
                            "file": rel,
                            "line": node.lineno,
                            "category": "unsafe_torch_load",
                            "severity": "P1" if val is False else "P2",
                            "detail": f"torch.load(..., weights_only={val!r})" if present else "torch.load(...) [weights_only eksik]",
                        }
                    )
                continue

            # 3) yaml.load / yaml.unsafe_load / yaml.full_load
            if (head == "yaml" or resolved_dotted.startswith("yaml.")) and tail in UNSAFE_YAML_FUNCS:
                findings.append(
                    {
                        "file": rel,
                        "line": node.lineno,
                        "category": "unsafe_yaml_load",
                        "severity": "P1",
                        "detail": f"{fn}(...)",
                    }
                )
                continue

            # 4) numpy.load / np.load without allow_pickle=False
            if resolved_dotted in {"numpy.load", "np.load"}:
                present, val = _keyword_const_bool(node, "allow_pickle")
                if not present or val is not False:
                    findings.append(
                        {
                            "file": rel,
                            "line": node.lineno,
                            "category": "unsafe_numpy_load",
                            "severity": "P1" if val is True else "P2",
                            "detail": f"{fn}(..., allow_pickle={val!r})" if present else f"{fn}(...) [allow_pickle=False eksik]",
                        }
                    )
                continue

            # 5) sympy.sympify / parse_expr attribute call
            if tail in EVAL_BACKED_SYMPY_FUNCS and ("sympy" in resolved_dotted or parts[0] in {"sp", "sympy"}):
                findings.append(
                    {
                        "file": rel,
                        "line": node.lineno,
                        "category": "sympy_eval_parser",
                        "severity": "P1",
                        "detail": f"{fn}(...)",
                    }
                )
                continue

    findings.sort(key=lambda item: (item["file"], item["line"], item["category"]))
    return findings


def audit_repo(root: str | Path) -> dict[str, Any]:
    """Repo için ağ yolları ve güvensiz yükleme denetimini tek raporda birleştirir."""
    root_path = Path(root).resolve()
    network = scan_network_paths(root_path, subdirs=("src/nyxzos", "scripts"))
    unsafe_src = scan_unsafe_loading(root_path, subdirs=("src/nyxzos", "scripts"), include_tests=False)
    unsafe_tests = scan_unsafe_loading(root_path, subdirs=(), include_tests=True)
    # Testlerde yalnız güvensiz torch.load / yaml.load / pickle (gerçek test dosyalarında) vurgulanır
    test_torch_loads = [f for f in unsafe_tests if f["category"] in {"unsafe_torch_load", "unsafe_yaml_load"}]
    actionable_src = [f for f in unsafe_src if f["severity"] != "INFO"]
    return {
        "root": str(root_path),
        "network": network,
        "unsafe_src": unsafe_src,
        "actionable_src": actionable_src,
        "test_unsafe_loaders": test_torch_loads,
        "summary": {
            "runtime_network_files": len(network["inventory"]),
            "unclassified_network_files": len(network["unclassified"]),
            "missing_default_off_network_files": len(network["missing_default_off"]),
            "actionable_src_findings": len(actionable_src),
            "test_unsafe_loader_findings": len(test_torch_loads),
        },
    }


def format_repo_audit_table(report: dict[str, Any]) -> str:
    lines = ["=== NYXZOS Repo Ağ & Güvensiz Yükleme Denetimi ==="]
    lines.append("-- Çalışma anı ağ yolları --")
    for row in report["network"]["inventory"]:
        status = "KAPALI/YEREL" if (row["default_off"] or row["local_only"]) else "BAYRAK EKSİK"
        mods = ", ".join(sorted({imp["module"] for imp in row["imports"]}))
        lines.append(f"  [{status}] {row['file']} ({mods}) — {row['gate']}")
    lines.append("-- Kaynak kodda güvensiz yükleme / eval-exec bulguları --")
    if not report["actionable_src"]:
        lines.append("  (temiz)")
    for item in report["actionable_src"]:
        lines.append(f"  [{item['severity']}] {item['file']}:{item['line']} ({item['category']}): {item['detail']}")
    lines.append("-- Testlerde güvensiz torch.load / yaml.load bulguları --")
    if not report["test_unsafe_loaders"]:
        lines.append("  (temiz)")
    for item in report["test_unsafe_loaders"]:
        lines.append(f"  [{item['severity']}] {item['file']}:{item['line']} ({item['category']}): {item['detail']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NYXZOS repo ağ ve güvensiz yükleme denetimi")
    parser.add_argument("--root", default=".", help="Repo kök dizini")
    parser.add_argument("--json", action="store_true", help="JSON çıktı")
    args = parser.parse_args(argv)
    report = audit_repo(args.root)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(format_repo_audit_table(report))
    s = report["summary"]
    has_issues = (
        s["unclassified_network_files"] > 0
        or s["missing_default_off_network_files"] > 0
        or s["actionable_src_findings"] > 0
        or s["test_unsafe_loader_findings"] > 0
    )
    return 1 if has_issues else 0


if __name__ == "__main__":
    sys.exit(main())
