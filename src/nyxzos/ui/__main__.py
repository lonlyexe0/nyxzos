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
    """Summarize configured runs from JSON checkpoint metadata without torch."""
    config_path=Path(config_path).resolve()
    text=config_path.read_text(encoding="utf-8")
    runs={key:value.strip().strip("\"'") for key,value in re.findall(r"^\s*(dil_run|mat_run):\s*(.+?)\s*$",text,re.M)}
    items=[]
    for key,raw in runs.items():
        run=(config_path.parent/raw).resolve()
        latest=run/"LATEST"
        if not latest.is_file(): continue
        generation=latest.read_text(encoding="utf-8").strip()
        if not re.fullmatch(r"gen-[A-Za-z0-9_-]+",generation): continue
        try:
            cfg=json.loads((run/generation/"state.json").read_text(encoding="utf-8"))["model_config"]
            d=cfg["d_model"]
            n=cfg["vocab_size"]*d+cfg["n_layers"]*(4*d*d+3*d*cfg["d_ff"]+2*d)+d
        except (OSError,ValueError,KeyError,TypeError): continue
        label=DISPLAY_NAMES["dil" if key=="dil_run" else "mat"]
        items.append(f"{label} {n/1_000_000:.1f}M".replace(".",","))
    return " · ".join(items) if items else "yerel (henüz checkpoint yok)"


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
