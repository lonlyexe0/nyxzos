"""Run the local NYXZOS UI."""
from __future__ import annotations

import argparse
import json
import re
import webbrowser
from pathlib import Path

from nyxzos.ui.server import create_app
from nyxzos.common.names import DISPLAY_NAMES


def _model_summary(config_path):
    """UI için gerçek checkpoint, yüklenen ağırlık sayısı ve kaynak durumunu özetle."""
    import yaml

    from nyxzos.cli.common import load_run

    config_path = Path(config_path).expanduser().resolve()
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    specs = {}
    for key in ("dil", "mat"):
        if cfg.get(f"{key}_run"):
            specs[key] = cfg[f"{key}_run"]
    for key, spec in (cfg.get("experts") or {}).items():
        specs[key] = spec.get("run") if isinstance(spec, dict) else spec

    parts = []
    for key, label_key in (("dil", "dil"), ("mat", "mat"), ("fizik", "fizik"),
                           ("kod", "kod"), ("dunya", "dunya"), ("bellek", "bellek"), ("merak", "merak")):
        if key not in specs:
            continue
        label = DISPLAY_NAMES.get(label_key, label_key)
        raw = specs[key]
        run = (config_path.parent / str(raw)).resolve()
        try:
            loaded = load_run(run, ckpt=None, device=cfg.get("device") or "auto")
        except (OSError, ValueError, RuntimeError, KeyError, TypeError):
            source = "demo (eğitilmemiş)" if run.name.casefold() == "demo" else "eğitilmemiş"
            parts.append(f"{label}: {source}")
            continue

        params = sum(int(param.numel()) for param in loaded.model.parameters())
        step = int(loaded.state.get("step", 0))
        imported = run / "import.json"
        if imported.is_file():
            try:
                meta = json.loads(imported.read_text(encoding="utf-8"))
                source = "içe aktarılmış V4" if meta.get("archive_sha256") else "içe aktarılmış"
            except (OSError, ValueError):
                source = "yerel checkpoint"
        elif run.name.casefold() == "demo":
            source = "demo"
        else:
            source = "yerel model"
        parts.append(f"{label}: {source} · {params:,} param · adım {step}".replace(",", " "))

    return " · ".join(parts) if parts else "Kalliope: eğitilmemiş · Urania: eğitilmemiş"


def build_parser():
    p=argparse.ArgumentParser()
    p.add_argument("--config",required=True)
    p.add_argument("--db",default="runs/ui.db")
    p.add_argument("--port",type=int,default=8765)
    p.add_argument("--open",action="store_true")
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
    def brain_factory():
        from nyxzos.orchestrator import Brain
        return Brain.from_config(config_path)
    brain_factory.model_summary=lambda: _model_summary(config_path)
    brain_factory.ui_settings={key:value for key,value in settings.items() if key!="memory_db_path"}
    brain_factory.memory_db_path=settings.get("memory_db_path")
    return brain_factory


def main(argv=None):
    args=build_parser().parse_args(argv)
    brain_factory=make_brain_factory(args.config)
    static=Path(__file__).with_name("static")
    server=create_app(args.db,brain_factory,static,port=args.port)
    url=f"http://127.0.0.1:{args.port}/"
    if args.open: webbrowser.open(url)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close(); server.store.close()


if __name__=="__main__": main()
