from __future__ import annotations

import sys
from types import ModuleType

import pytest

from nyxzos.__main__ import COMMAND_MODULES, main


def test_bare_help_lists_commands_experts_and_hints(capsys):
    assert main([]) == 0
    output = capsys.readouterr().out
    for command in ("ui", "chat", "train", "eval", "collect", "world", "tokenizer", "data", "rollback"):
        assert command in output
    for expert in ("Nyx", "Kalliope", "Urania", "Atlas", "Hephaistos", "Mnemosyne", "Pandora", "Gaia"):
        assert expert in output
    assert "Nasıl denenir" in output
    assert "python -m nyxzos ui --config" in output


def test_version_flag(capsys):
    assert main(["--version"]) == 0
    assert "NYXZOS " in capsys.readouterr().out


def test_data_report_command_is_registered_and_forwards_config(monkeypatch):
    module_name = COMMAND_MODULES["data-report"]
    fake = ModuleType(module_name)
    seen = []
    fake.main = lambda argv: seen.append(argv) or 0
    monkeypatch.setitem(sys.modules, module_name, fake)
    assert main(["data-report", "--config", "config.yaml"]) == 0
    assert seen == [["--config", "config.yaml"]]


def test_rollback_command_is_registered_and_forwards_generation(monkeypatch):
    module_name = COMMAND_MODULES["rollback"]
    fake = ModuleType(module_name)
    seen = []
    fake.main = lambda argv: seen.append(argv) or 0
    monkeypatch.setitem(sys.modules, module_name, fake)
    assert main(["rollback", "--run", "runs/a", "--to", "gen-00000010"]) == 0
    assert seen == [["--run", "runs/a", "--to", "gen-00000010"]]


def test_unknown_subcommand_is_an_argparse_error(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["not-a-command", "--some-arg"])
    assert exc.value.code == 2
    assert "bilinmeyen alt-komut" in capsys.readouterr().err


def test_selected_command_imports_and_forwards_argv_unchanged(monkeypatch):
    module_name = COMMAND_MODULES["chat"]
    fake = ModuleType(module_name)
    seen = []
    fake.main = lambda argv: seen.append(argv) or 7
    monkeypatch.setitem(sys.modules, module_name, fake)
    forwarded = ["--run", "runs/dil", "--device", "cpu", "positional"]
    assert main(["chat", *forwarded]) == 7
    assert seen == [forwarded]
