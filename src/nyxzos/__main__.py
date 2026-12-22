"""NYXZOS top-level command router; imports a feature only when selected."""
from __future__ import annotations

import argparse
import importlib
import sys

from nyxzos import __version__

COMMAND_MODULES = {
    "ui": "nyxzos.ui.__main__",
    "chat": "nyxzos.cli.chat",
    "train": "nyxzos.train.__main__",
    "resume": "nyxzos.train.resume",
    "rollback": "nyxzos.train.versions",
    "evaluate": "nyxzos.eval.lm",
    "eval": "nyxzos.eval.run",
    "profile": "nyxzos.train.profile",
    "stage-plan": "nyxzos.stage_plan",
    "collect": "nyxzos.collect.__main__",
    "world": "nyxzos.world.gen",
    "tokenizer": "nyxzos.tokenizer.train",
    "data": "nyxzos.data.cli",
    "audit-leakage": "nyxzos.data.audit_leakage",
    "data-report": "nyxzos.data.report",
    "data-quality": "nyxzos.data.quality_report",
    "import-run": "nyxzos.importer",
    "colab": "nyxzos.colab.__main__",
    "v4-continue": "nyxzos.train.v4_continue",
    "growth-check": "nyxzos.growth.check",
    "val-leak": "nyxzos.train.val_leak",
    "learn": "nyxzos.train.learn",
    "sft-ready": "nyxzos.sft_ready",
    "status": "nyxzos.status",
}


def _print_help() -> None:
    from nyxzos.common.names import AVAILABLE, DISPLAY_NAMES, NOT_YET

    print("NYXZOS — yerel, uzman yönlendirmeli çalışma alanı")
    print("\nKullanım: python -m nyxzos <alt-komut> [seçenekler]")
    print("\nAlt komutlar:")
    for command in COMMAND_MODULES:
        print(f"  {command:<10} ilgili aracın seçeneklerine bakmak için `python -m nyxzos {command} --help`")
    print("\nUzmanlar:")
    print(f"  {'Görünen ad':<14} {'Anahtar':<10} Durum")
    for key, name in DISPLAY_NAMES.items():
        # denetim bulgusu: NOT_YET yalnız uzmanın run'ı YÜKLENMEDİĞİNDEki varsayılandır; sabit "henüz eğitilmedi"
        # yazmak brain_v5'te bağlı Atlas/Hephaistos için yanlıştı → gerçek durum: python -m nyxzos status
        status = "ana beyin" if key == "brain" else (
            "hazır" if key in AVAILABLE else "yapılandırmada run varsa hazır (bkz. status)" if key in NOT_YET
            else "tanımlı")
        print(f"  {name:<14} {key:<10} {status}")
    print("\nNasıl denenir:")
    print("  python -m nyxzos ui --config configs/brain_demo.yaml")
    print("  python -m nyxzos chat --help")
    print("  python -m nyxzos collect --help")
    print("  python -m nyxzos --version")


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help"}:
        _print_help()
        return 0
    if args[0] == "--version":
        print(f"NYXZOS {__version__}")
        return 0
    command = args[0]
    module_name = COMMAND_MODULES.get(command)
    if module_name is None:
        parser = argparse.ArgumentParser(prog="python -m nyxzos")
        parser.error(f"bilinmeyen alt-komut: {command}")
    module = importlib.import_module(module_name)
    handler = getattr(module, "main", None)
    if not callable(handler):
        raise SystemExit(f"{command} alt-komutunun {module_name}.main işlevi bulunamadı")
    result = handler(args[1:])
    return int(result) if result is not None else 0


if __name__ == "__main__":
    raise SystemExit(main())
