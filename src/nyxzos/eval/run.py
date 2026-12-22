"""Değerlendirme çalıştırıcı CLI: `python -m nyxzos.eval.run`.

Örnekler:
    python -m nyxzos.eval.run --brain --dil-run R --mat-run R --math val.jsonl --tool-mode ikisi --out rapor.json
    python -m nyxzos.eval.run --routing tests/orchestrator/fixtures/routing.jsonl --out routing_rapor.json
    python -m nyxzos.eval.run --memory-eval tests/eval/fixtures/facts.jsonl --out memory_rapor.json
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

from nyxzos.cli.chat import make_expert_callable
from nyxzos.cli.common import load_run
from nyxzos.eval.forgetting import forgetting_decision
from nyxzos.eval.math_verify import verify
from nyxzos.eval.memory_eval import DEFAULT_MEMORY_EVAL_FIXTURE, evaluate_memory_retrieval
from nyxzos.eval.routing_eval import evaluate_router
from nyxzos.eval.suite import load_jsonl, run_math_eval


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _build_brain_answer_fn(
    dil_run: str | Path,
    mat_run: str | Path,
    tool_mode: str,
    *,
    dil_ckpt: str | Path | None = None,
    mat_ckpt: str | Path | None = None,
    device: str = "auto",
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_k: int | None = None,
    seed: int | None = 0,
    loaded_cache: dict[tuple[Path, str | None], Any] | None = None,
) -> Callable[[str], str]:
    import nyxzos.orchestrator as nyx_orch

    brain_cls = getattr(nyx_orch, "Brain", None)
    if brain_cls is None:
        raise RuntimeError("nyxzos.orchestrator.Brain bulunamadı.")

    cache = loaded_cache if loaded_cache is not None else {}

    def _get(run_p: Path, ckpt: str | Path | None):
        key = (run_p.resolve(), str(ckpt) if ckpt is not None else None)
        if key not in cache:
            cache[key] = load_run(run_p, ckpt=ckpt, device=device)
        return cache[key]

    dil_loaded = _get(Path(dil_run), dil_ckpt)
    mat_loaded = _get(Path(mat_run), mat_ckpt)

    from nyxzos.orchestrator.representation import read_representation, wrap_expert

    experts = {
        "dil": make_expert_callable(
            dil_loaded,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            seed=seed,
        ),
        "mat": make_expert_callable(
            mat_loaded,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            seed=None if seed is None else seed + 1,
        ),
    }
    # BE1: Brain.from_config ile aynı — run'daki gosterim.json/results.json (ters cevap, dolgu) uygulanır.
    experts = {k: wrap_expert(fn, read_representation(Path(run)))
               for (k, fn), run in zip(experts.items(), (dil_run, mat_run))}

    init_params = inspect.signature(brain_cls.__init__).parameters
    kwargs: dict[str, Any] = {"experts": experts}
    if "tool_mode" in init_params:
        kwargs["tool_mode"] = tool_mode
        kwargs["verifier"] = verify if tool_mode == "arac" else None
    else:
        # v0.3 Brain uyumluluğu: araçsız modda doğrulayıcı kapalı, araçlı modda açık.
        kwargs["verifier"] = verify if tool_mode == "arac" else None

    brain = brain_cls(**kwargs)
    ans_params = inspect.signature(brain.answer).parameters

    def _answer(question: str) -> dict[str, Any]:
        if "tool_mode" in ans_params:
            res = brain.answer(question, tool_mode=tool_mode)
        else:
            res = brain.answer(question)
        if isinstance(res, dict):
            return {"answer": str(res.get("answer", "")), "answer_source": res.get("answer_source"),
                    "tool_used": bool(res.get("tool") is not None or res.get("answer_source") == "tool"),
                    "tool": res.get("tool")}
        return {"answer": str(res), "answer_source": None}

    return _answer


def format_math_prompt(question: str) -> str:
    """Tek-model matematik değerlendirmesinde eğitimle aynı istem biçimi."""
    return f"Soru: {question}\nCevap:"


def _build_single_answer_fn(
    run_dir: str | Path,
    *,
    ckpt: str | Path | None = None,
    device: str = "auto",
    max_new_tokens: int = 64,
    temperature: float = 0.0,
    top_k: int | None = None,
    seed: int | None = 0,
) -> Callable[[str], str]:
    loaded = load_run(run_dir, ckpt=ckpt, device=device)
    raw_fn = make_expert_callable(
        loaded,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        seed=seed,
    )

    def _answer(question: str) -> str:
        prompt = format_math_prompt(question)
        completion = raw_fn(prompt)
        if not completion or not completion.strip():
            return ""
        # Model `Soru: ...\nCevap:` sonrasını tamamlar; sonraki olası satırlara taşmadan ilk satırı al.
        lines = [ln.strip() for ln in completion.splitlines() if ln.strip()]
        first = lines[0] if lines else completion.strip()
        if first.lower().startswith("cevap:"):
            return first
        return f"Cevap: {first}"

    return _answer


def _scores_from_report(report: dict[str, Any]) -> dict[str, float]:
    """Önceki/yeni rapor JSON'undan görev → yüzde puanı haritası çıkarır."""
    scores: dict[str, float] = {}
    math_sec = report.get("math")
    if isinstance(math_sec, dict):
        for mode, mdata in math_sec.items():
            if isinstance(mdata, dict) and "accuracy_pct" in mdata:
                scores[f"math_{mode}"] = float(mdata["accuracy_pct"])
    routing_sec = report.get("routing")
    if isinstance(routing_sec, dict) and "accuracy_pct" in routing_sec:
        scores["routing"] = float(routing_sec["accuracy_pct"])
    mem_sec = report.get("memory_eval")
    if isinstance(mem_sec, dict):
        wm = mem_sec.get("with_memory")
        if isinstance(wm, dict) and "hit_at_k_pct" in wm:
            k_val = mem_sec.get("k", 3)
            scores[f"memory_hit@{k_val}"] = float(wm["hit_at_k_pct"])
    return scores


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m nyxzos.eval.run",
        description="NYXZOS matematik (araçsız/araçlı) ve yönlendirme değerlendirme çalıştırıcısı.",
    )
    p.add_argument("--brain", action="store_true", help="Ana beyin (dil + mat uzmanları) ile değerlendir")
    p.add_argument("--run", default=None, help="Tek-model run dizini (veya --brain için ortak varsayılan)")
    p.add_argument("--ckpt", default=None, help="İsteğe bağlı checkpoint adı/yolu")
    p.add_argument("--dil-run", default=None, help="--brain için dil uzmanı run dizini")
    p.add_argument("--mat-run", default=None, help="--brain için matematik uzmanı run dizini")
    p.add_argument("--dil-ckpt", default=None, help="--brain dil uzmanı checkpoint")
    p.add_argument("--mat-ckpt", default=None, help="--brain mat uzmanı checkpoint")
    p.add_argument("--math", default=None, help="Matematik soruları JSONL dosyası")
    p.add_argument(
        "--tool-mode",
        choices=("arac", "aracsiz", "ikisi"),
        default=None,
        help="Matematik değerlendirme modu (--brain için varsayılan: ikisi; --run için yalnız aracsiz)",
    )
    p.add_argument("--routing", default=None, help="Etiketli yönlendirme JSONL dosyası")
    p.add_argument(
        "--memory-eval",
        nargs="?",
        const=str(DEFAULT_MEMORY_EVAL_FIXTURE),
        default=None,
        help="Bellekli/belleksiz Brain retrieval hit@3 karşılaştırması için olgu-soru JSONL dosyası",
    )
    p.add_argument("--compare-old", default=None, help="Unutma kararı için önceki rapor JSON yolu")
    p.add_argument("--out", required=True, help="Çıktı JSON rapor yolu")
    p.add_argument("--max-new", type=int, default=64, help="Soru başına en fazla yeni token")
    p.add_argument("--temperature", type=float, default=0.0, help="Örnekleme sıcaklığı (0 = greedy)")
    p.add_argument("--top-k", type=int, default=0, help="Top-k süzgeci (≤0 ise kapalı)")
    p.add_argument("--seed", type=int, default=0, help="Deterministik tohum")
    p.add_argument("--device", default="auto", help="Cihaz: auto | cpu | mps | cuda")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.math and not args.routing and not args.memory_eval:
        parser.error("En az biri gereklidir: --math <jsonl>, --routing <jsonl> veya --memory-eval [jsonl].")

    if args.brain:
        mode = "brain"
    elif args.run:
        mode = "single"
    elif args.memory_eval and not args.routing:
        mode = "memory_only"
    else:
        mode = "router_only"

    effective_tool_mode = args.tool_mode if args.tool_mode is not None else ("ikisi" if args.brain else "aracsiz")
    if args.math and not args.brain and effective_tool_mode != "aracsiz":
        parser.error(
            "--run (tek model) yalnızca --tool-mode aracsiz destekler; araçlı değerlendirme için --brain kullanın."
        )

    report: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "mode": mode,
        "tool_mode_requested": effective_tool_mode,
        "arac_kullanildi": False,
    }

    if args.math:
        items = load_jsonl(args.math)
        modes = ["aracsiz", "arac"] if effective_tool_mode == "ikisi" else [effective_tool_mode]
        math_results: dict[str, Any] = {}
        loaded_cache: dict[tuple[Path, str | None], Any] = {}

        if args.brain:
            dil_run = args.dil_run or args.run
            mat_run = args.mat_run or args.run
            if not dil_run or not mat_run:
                parser.error("--brain --math için --dil-run ve --mat-run (veya --run) gereklidir.")
            for m in modes:
                fn = _build_brain_answer_fn(
                    dil_run,
                    mat_run,
                    m,
                    dil_ckpt=args.dil_ckpt or args.ckpt,
                    mat_ckpt=args.mat_ckpt or args.ckpt,
                    device=args.device,
                    max_new_tokens=args.max_new,
                    temperature=args.temperature,
                    top_k=args.top_k,
                    seed=args.seed,
                    loaded_cache=loaded_cache,
                )
                math_results[m] = run_math_eval(fn, items, tool_mode=m)
        else:
            if not args.run:
                parser.error("--math için --brain (--dil-run/--mat-run) veya --run gereklidir.")
            fn = _build_single_answer_fn(
                args.run,
                ckpt=args.ckpt,
                device=args.device,
                max_new_tokens=args.max_new,
                temperature=args.temperature,
                top_k=args.top_k,
                seed=args.seed,
            )
            for m in modes:
                math_results[m] = run_math_eval(fn, items, tool_mode=m)

        report["math"] = math_results
        report["arac_kullanildi"] = any(bool(result.get("arac_kullanildi")) for result in math_results.values())

    if args.routing:
        from nyxzos.orchestrator import route

        report["routing"] = evaluate_router(route, args.routing)

    if args.memory_eval:
        report["memory_eval"] = evaluate_memory_retrieval(args.memory_eval, k=3)

    if args.compare_old:
        old_report = json.loads(Path(args.compare_old).read_text(encoding="utf-8"))
        old_scores = _scores_from_report(old_report)
        new_scores = _scores_from_report(report)
        report["forgetting"] = forgetting_decision(old_scores, new_scores)

    out_path = Path(args.out)
    _atomic_write_json(out_path, report)

    summary_parts: list[str] = [f"rapor={out_path}"]
    if "math" in report:
        for m, r in report["math"].items():
            lo, hi = r["wilson_95_pct"]
            line = f"math[{m}]={r['correct']}/{r['total']} ({r['accuracy_pct']:.1f}% [{lo:.1f},{hi:.1f}]) sistem"
            if "model_accuracy_pct" in r:
                mlo, mhi = r["model_wilson_95_pct"]
                line += f" model={r['model_correct']}/{r['model_total']} ({r['model_accuracy_pct']:.1f}% [{mlo:.1f},{mhi:.1f}])"
            summary_parts.append(line)
    if "routing" in report:
        rr = report["routing"]
        lo, hi = rr["wilson_95_pct"]
        summary_parts.append(
            f"routing={rr['correct']}/{rr['total']} ({rr['accuracy_pct']:.1f}% [{lo:.1f},{hi:.1f}])"
        )
    if "memory_eval" in report:
        me = report["memory_eval"]
        wm = me["with_memory"]
        wo = me["without_memory"]
        lo, hi = wm["wilson_95_pct"]
        summary_parts.append(
            f"memory_hit@{me['k']}: bellekli={wm['hits']}/{wm['total']} "
            f"({wm['hit_at_k_pct']:.1f}% [{lo:.1f},{hi:.1f}]) vs "
            f"belleksiz={wo['hits']}/{wo['total']} ({wo['hit_at_k_pct']:.1f}%)"
        )
    if "forgetting" in report:
        fg = report["forgetting"]
        summary_parts.append(f"forgetting={fg['decision']} (worst_drop={fg['worst_drop']:.2f}p)")
    print(" | ".join(summary_parts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
