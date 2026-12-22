"""Lazy dispatcher for `python -m nyxzos data ...`."""
from __future__ import annotations

from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    import sys

    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "replay-pool":
        from nyxzos.data.replay_pool import main as replay_main

        return replay_main(args[1:])
    if args and args[0] == "audit-leakage":
        from nyxzos.data.audit_leakage import main as audit_main

        return audit_main(args[1:])
    if args and args[0] == "sft-lint":
        from nyxzos.data.sft_lint import main as lint_main

        return lint_main(args[1:])
    if args and args[0] == "sft-gen":
        from nyxzos.data.sft_gen import main as gen_main

        return gen_main(args[1:])
    if args and args[0] == "sft-package":
        from nyxzos.data.sft_package import main as package_main

        return package_main(args[1:])
    # Preserve the existing prepare CLI for all prior invocations.
    from nyxzos.data.prepare import main as prepare_main

    return prepare_main(args)
