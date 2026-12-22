"""Run the local NYXZOS UI."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
import webbrowser
from pathlib import Path

from nyxzos.ui.server import create_app
from nyxzos.common.names import DISPLAY_NAMES


_SUMMARY_CACHE: dict[tuple, str] = {}
_SUMMARY_LOCK = threading.RLock()


def _summary_run_fingerprint(run: Path, ckpt: str | None = None) -> tuple:
    """Checkpoint artefact kimliği; her stats isteğinde model ağırlığı okunmaz."""
    try:
        latest = (run / "LATEST").read_text(encoding="utf-8").strip()
    except OSError:
        latest = ""
    if ckpt is None:
        generation = run / latest if latest else run / "__missing_latest__"
    else:
        candidate = Path(ckpt).expanduser()
        if not candidate.is_absolute() and (run / candidate).is_dir():
            generation = run / candidate
        elif candidate.is_absolute() or candidate.is_dir():
            generation = candidate
        else:
            generation = run / candidate
    paths = [run / "LATEST", run / "import.json", run / "tokenizer" / "tokenizer.json",
             run / "tokenizer" / "hf_tokenizer.json"]
    paths.extend(generation / name for name in (
        "manifest.sha256", "state.json", "model.safetensors", "optimizer.safetensors", "COMPLETE"
    ))
    result = [str(run), latest, str(generation), str(ckpt)]
    try:
        meta = json.loads((run / "tokenizer" / "tokenizer.json").read_text(encoding="utf-8"))
        hf_name = meta.get("hf_file") if isinstance(meta, dict) else None
        if isinstance(hf_name, str) and hf_name:
            paths.append(run / "tokenizer" / hf_name)
    except (OSError, ValueError):
        pass
    for path in paths:
        try:
            stat = path.stat()
            result.append((path.name, stat.st_size, stat.st_mtime_ns))
        except OSError:
            result.append((path.name, None, None))
    return tuple(result)


def _model_provenance(run: Path, state: dict) -> str:
    """Stable human label from checkpoint metadata, not the UI or directory name."""
    model_meta = state.get("meta") if isinstance(state.get("meta"), dict) else {}
    if model_meta.get("cooldown"):
        return "V5 soğuma"
    source_type = str(model_meta.get("source_type") or model_meta.get("source_kind") or "").casefold()
    if "cooldown" in source_type or "soğuma" in source_type:
        return "V5 soğuma"
    imported_path = run / "import.json"
    if imported_path.is_file():
        try:
            imported = json.loads(imported_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            imported = {}
        explicit = str(imported.get("source_type") or imported.get("source_kind") or "").casefold()
        source_name = str(imported.get("source_name") or "").casefold()
        if "cooldown" in explicit or "soğuma" in explicit:
            return "V5 soğuma"
        if "v5" in explicit or "depo" in explicit or source_name.startswith("ckpt-"):
            return "V5 deposu"
        if imported.get("archive_sha256"):
            return "V4 arşivi"
    if run.name.casefold() == "demo":
        return "demo"
    return "yerel model"


def _model_detail_label(label: str, run: Path, state: dict, params: int) -> str:
    source = _model_provenance(run, state)
    step = int(state.get("step", 0))
    tokens_seen = state.get("tokens_seen", state.get("training_tokens"))
    details = f"{label}: {source} · {params:,} param · adım {step}"
    if isinstance(tokens_seen, int) and not isinstance(tokens_seen, bool) and tokens_seen >= 0:
        details += f" · eğitim tokenı {tokens_seen:,}"
    return details.replace(",", " ")


def _model_summary(config_path):
    """UI için gerçek checkpoint, yüklenen ağırlık sayısı ve kaynak durumunu özetle."""
    import yaml

    from nyxzos.cli.common import load_run

    config_path = Path(config_path).expanduser().resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    specs: dict[str, dict[str, str | None]] = {}
    for key in ("dil", "mat"):
        if cfg.get(f"{key}_run"):
            specs[key] = {"run": cfg[f"{key}_run"], "ckpt": cfg.get(f"{key}_ckpt")}
    for key, spec in (cfg.get("experts") or {}).items():
        specs[key] = ({"run": spec.get("run"), "ckpt": spec.get("ckpt")}
                      if isinstance(spec, dict) else {"run": spec, "ckpt": None})

    resolved_specs = {
        key: {"run": (config_path.parent / str(spec["run"])).resolve(), "ckpt": spec.get("ckpt")}
        for key, spec in sorted(specs.items()) if spec.get("run")
    }
    config_hash = hashlib.sha256(config_path.read_bytes()).hexdigest()
    cache_key = (
        str(config_path), config_hash, str(cfg.get("device") or "auto"),
        tuple((key, _summary_run_fingerprint(spec["run"], spec.get("ckpt")))
              for key, spec in resolved_specs.items()),
    )

    with _SUMMARY_LOCK:
        cached = _SUMMARY_CACHE.get(cache_key)
        if cached is not None:
            return cached
        parts = []
        for key, label_key in (("dil", "dil"), ("mat", "mat"), ("fizik", "fizik"),
                               ("kod", "kod"), ("dunya", "dunya"), ("bellek", "bellek"), ("merak", "merak")):
            if key not in resolved_specs:
                continue
            label = DISPLAY_NAMES.get(label_key, label_key)
            spec = resolved_specs[key]
            run, ckpt = spec["run"], spec.get("ckpt")
            try:
                loaded = load_run(run, ckpt=ckpt, device=cfg.get("device") or "auto")
            except (OSError, ValueError, RuntimeError, KeyError, TypeError):
                source = "demo (eğitilmemiş)" if run.name.casefold() == "demo" else "eğitilmemiş"
                parts.append(f"{label}: {source}")
                continue

            params = sum(int(param.numel()) for param in loaded.model.parameters())
            parts.append(_model_detail_label(label, run, loaded.state, params))

        summary = " · ".join(parts) if parts else "Kalliope: eğitilmemiş · Urania: eğitilmemiş"
        if len(_SUMMARY_CACHE) >= 64:
            _SUMMARY_CACHE.clear()
        _SUMMARY_CACHE[cache_key] = summary
        return summary


def build_parser():
    p=argparse.ArgumentParser()
    p.add_argument("--config",required=True)
    p.add_argument("--db",default="runs/ui.db")
    p.add_argument("--port",type=int,default=8765)
    p.add_argument("--open",action="store_true")
    p.add_argument("--runs-dir",action="append",default=[], metavar="DIR",
                   help="Ek salt okunur run kökü; birden çok kez verilebilir")
    return p


def make_brain_factory(config_path):
    config_text=Path(config_path).read_text(encoding="utf-8")
    settings={}
    for key in ("tool_mode","memory_db","curiosity"):
        match=re.search(rf"^\s*{key}:\s*(.*?)\s*(?:#.*)?$",config_text,re.M)
        if not match: continue
        value=match.group(1).strip().strip("\"'")
        if key=="curiosity": settings["curiosity"]=value.lower() in {"true","yes","1"}
        elif key=="memory_db":
            settings["memory"]=bool(value and value.lower() not in {"null","none","false"})
            settings["memory_db_path"]=(Path(config_path).resolve().parent/value).resolve() if settings["memory"] else None
        else: settings["tool_mode"]=value
    # Denetim bulgusu: Brain her istekte (her sohbet mesajı, hatta GET /api/research) yeniden kuruluyordu → 103M
    # Kalliope dahil tüm uzmanlar diskten yeniden yükleniyor (~3,5 sn/istek, ~1,3 GB) ve her seferinde yeni
    # PersonaStore/ResearchJournal SQLite bağlantısı açılıyordu. Brain bir kez kurulur; reset() ile yeniden kurulur.
    cache={"brain":None}
    cache_lock=threading.Lock()
    def brain_factory():
        from nyxzos.orchestrator import Brain
        with cache_lock:
            if cache["brain"] is None:
                cache["brain"]=Brain.from_config(config_path)
            return cache["brain"]
    def reset():
        with cache_lock:
            cache["brain"]=None
    brain_factory.reset=reset
    brain_factory.model_summary=lambda: _model_summary(config_path)
    brain_factory.ui_settings={key:value for key,value in settings.items() if key!="memory_db_path"}
    brain_factory.memory_db_path=settings.get("memory_db_path")
    # V5.3 Pandora: arka plan işçisi UI sürecinde (server.pandora_resource); ayarlar brain.yaml `pandora:` anahtarından
    try:
        import yaml
        raw=yaml.safe_load(config_text) or {}
    except Exception:
        raw={}
    pan=raw.get("pandora") if isinstance(raw,dict) else None
    if pan is not None and pan is not False:
        pan={} if pan is True else dict(pan)
        base=Path(config_path).resolve().parent
        rdb=pan.get("research_db")
        if rdb:
            pan["research_db"]=str((base/rdb).resolve()) if not Path(rdb).is_absolute() else rdb
        elif settings.get("memory_db_path") is not None:
            pan["research_db"]=str(Path(settings["memory_db_path"]).with_name("research.sqlite"))
        brain_factory.pandora_settings=pan
        if pan.get("research_db"):
            brain_factory.research_db_path=Path(pan["research_db"])
    return brain_factory


def main(argv=None):
    args=build_parser().parse_args(argv)
    brain_factory=make_brain_factory(args.config)
    static=Path(__file__).with_name("static")
    server=create_app(args.db,brain_factory,static,port=args.port,runs_dirs=args.runs_dir)
    url=f"http://127.0.0.1:{args.port}/"
    if args.open: webbrowser.open(url)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close(); server.store.close()


if __name__=="__main__": main()
