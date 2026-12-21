"""`python -m nyxzos resume --run RUN` compatibility entry point."""
from __future__ import annotations

import argparse


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nyxzos resume")
    parser.add_argument("--run", required=True)
    parser.add_argument("--data", default=None, help="V4 checkpoint'te dataset_path yoksa gerekli")
    parser.add_argument("--config", default=None, help="V4 checkpoint ayarları eksikse YAML")
    parser.add_argument("--tok", default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)
    from nyxzos.train.__main__ import main as train_main

    forwarded = ["--resume-run", args.run]
    for flag, value in (("--data", args.data), ("--config", args.config), ("--tok", args.tok),
                        ("--device", args.device)):
        if value is not None:
            forwarded += [flag, value]
    return train_main(forwarded)


if __name__ == "__main__":
    raise SystemExit(main())
