"""Run the local NYXZOS UI."""
from __future__ import annotations

import argparse
import json
import webbrowser
from pathlib import Path

from nyxzos.ui.server import create_app


def build_parser():
    p=argparse.ArgumentParser()
    p.add_argument("--config",required=True)
    p.add_argument("--db",default="runs/ui.db")
    p.add_argument("--port",type=int,default=8765)
    p.add_argument("--open",action="store_true")
    return p


def main(argv=None):
    args=build_parser().parse_args(argv)
    def brain_factory():
        from nyxzos.orchestrator import Brain
        brain=Brain.from_config(args.config)
        brain.tool_mode=app.store.settings()["tool_mode"]
        return brain
    static=Path(__file__).with_name("static")
    server=create_app(args.db,brain_factory,static,port=args.port)
    url=f"http://127.0.0.1:{args.port}/"
    if args.open: webbrowser.open(url)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close(); server.store.close()


if __name__=="__main__": main()
