"""Kural tabanlı ve öğrenilmiş yönlendiriciyi aile ayrımlı testte karşılaştır."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import yaml

from nyxzos.eval.routing_set import generate_routing_set
from nyxzos.eval.suite import rate_with_wilson

_ROUTE_COST = {("mat", "dil"): 5.0, ("dil", "mat"): 2.0}


def _experts(raw: Any) -> tuple[list[str], str | None]:
    if hasattr(raw, "experts"):
        intent = getattr(raw, "intent", None)
        if getattr(raw, "addressed", None):
            intent = f"addressed:{raw.addressed}"
        elif intent == "not_yet" and getattr(raw, "target", None):
            intent = f"not_yet:{raw.target}"
        experts = list(raw.experts)
        if intent and intent.startswith("not_yet:") and getattr(raw, "target", None):
            experts = [raw.target]
        return experts, intent
    if isinstance(raw, dict):
        intent = raw.get("intent")
        if raw.get("addressed"):
            intent = f"addressed:{raw['addressed']}"
        elif intent == "not_yet" and raw.get("target"):
            intent = f"not_yet:{raw['target']}"
        experts = list(raw.get("experts", []))
        if intent and intent.startswith("not_yet:") and raw.get("target"):
            experts = [raw["target"]]
        return experts, intent
    if isinstance(raw, (list, tuple)):
        return [str(x) for x in raw], None
    raise TypeError(f"yönlendirici çıktısı geçersiz: {type(raw).__name__}")


def _cost(expected: list[str], predicted: list[str], expected_unknown: bool, predicted_unknown: bool) -> float:
    total = 4.0 if expected_unknown != predicted_unknown else 0.0
    for expert in expected:
        if expert not in predicted:
            total += _ROUTE_COST.get((expert, "dil" if expert == "mat" else "mat"), 3.0)
    for expert in predicted:
        if expert not in expected:
            total += _ROUTE_COST.get(("dil" if expert == "mat" else "mat", expert), 1.0)
    return total


def score_router(predict: Callable[[dict[str, Any]], Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    exact = 0
    tp = fp = fn = 0
    unknown_tp = unknown_fp = unknown_fn = 0
    not_yet_correct = not_yet_total = 0
    costs = 0.0
    language: dict[str, list[int]] = {}
    errors = []
    for row in rows:
        expected = list(row["experts"])
        pred, pred_intent = _experts(predict(row))
        expected_unknown = row["intent"] == "out_of_scope"
        predicted_unknown = pred_intent == "out_of_scope"
        if str(row["intent"]).startswith("not_yet:"):
            not_yet_total += 1
            not_yet_correct += int(pred_intent == row["intent"] and pred == expected)
        exact += int(pred == expected and pred_intent == row["intent"])
        eset, pset = set(expected), set(pred)
        tp += len(eset & pset)
        fp += len(pset - eset)
        fn += len(eset - pset)
        if expected_unknown and predicted_unknown:
            unknown_tp += 1
        elif predicted_unknown:
            unknown_fp += 1
        elif expected_unknown:
            unknown_fn += 1
        costs += _cost(expected, pred, expected_unknown, predicted_unknown)
        lang = language.setdefault(row["language"], [0, 0])
        lang[0] += int(pred == expected and pred_intent == row["intent"])
        lang[1] += 1
        if (pred != expected or pred_intent != row["intent"]) and len(errors) < 20:
            errors.append({"id": row["id"], "text": row["text"], "expected": row["intent"],
                           "predicted": pred_intent, "expected_experts": expected, "predicted_experts": pred})
    exact_stats = rate_with_wilson(exact, len(rows))
    f1 = (2 * tp / (2 * tp + fp + fn)) if 2 * tp + fp + fn else 1.0
    unknown_precision = unknown_tp / (unknown_tp + unknown_fp) if unknown_tp + unknown_fp else 0.0
    unknown_recall = unknown_tp / (unknown_tp + unknown_fn) if unknown_tp + unknown_fn else 0.0
    return {"n": len(rows), "exact_correct": exact, "accuracy_pct": exact_stats["pct"],
            "wilson_95_pct": exact_stats["wilson_95_pct"], "multilabel_micro_f1": 100 * f1,
            "unknown": {"tp": unknown_tp, "fp": unknown_fp, "fn": unknown_fn,
                        "precision_pct": 100 * unknown_precision, "recall_pct": 100 * unknown_recall},
            "not_yet": {"correct": not_yet_correct, "total": not_yet_total,
                        "accuracy_pct": 100 * not_yet_correct / not_yet_total if not_yet_total else None},
            "language": {key: {"correct": vals[0], "total": vals[1],
                                "accuracy_pct": 100 * vals[0] / vals[1] if vals[1] else 0.0}
                         for key, vals in sorted(language.items())},
            "cost": {"mean": costs / len(rows) if rows else 0.0,
                     "matrix": {"mat_to_dil": 5.0, "dil_to_mat": 2.0, "unknown_mismatch": 4.0}},
            "sample_errors": errors}


def evaluate_routing(rows: list[dict[str, Any]], *, epochs: int = 150,
                     k: int = 3,
                     rules_predictor: Callable[[dict[str, Any]], Any] | None = None,
                     learned_predictor: Callable[[dict[str, Any]], Any] | None = None,
                     model_meta: dict[str, Any] | None = None) -> dict[str, Any]:
    train_dev = [row for row in rows if row["split"] in ("train", "dev")]
    test = [row for row in rows if row["split"] == "test"]
    if not train_dev or not test:
        raise ValueError("train/dev ve kilitli test bölümleri boş olamaz")
    if {r["family_id"] for r in train_dev} & {r["family_id"] for r in test}:
        raise ValueError("şablon ailesi train/dev ile test arasında örtüşüyor")
    # Mevcut LearnedRouter üç uzman kümesini öğrenir; doğrudan hitap ve bilinmeyen uzman
    # davranışlarını learned_route mevcut güvenli kural katmanında tutar.
    if rules_predictor is None:
        from nyxzos.orchestrator.router import route

        rules_predictor = lambda row: route(row["text"], available=row["available_experts"])
    if learned_predictor is None:
        from nyxzos.orchestrator.learned_router import fit, learned_route

        model = fit(train_dev, features="ngram", k=k, epochs=epochs)
        learned_predictor = lambda row: learned_route(
            model, row["text"], available=row["available_experts"])
        model_meta = model.meta

    rule_scores = score_router(rules_predictor, test)
    learned_scores = score_router(learned_predictor, test)
    rlo, rhi = rule_scores["wilson_95_pct"]
    llo, lhi = learned_scores["wilson_95_pct"]
    recommend_learned = llo > rhi
    return {"schema_version": 1, "test_n": len(test), "test_families": sorted({r["family_id"] for r in test}),
            "kurallar": rule_scores, "ogrenilmis": learned_scores,
            "oneri": "ogrenilmis" if recommend_learned else "kurallar",
            "karar_gerekcesi": ("bağımsız test Wilson %95 aralıkları ayrık ve öğrenilmiş daha yüksek"
                                if recommend_learned else
                                "öğrenilmiş yönlendirici bağımsız testte Wilson %95 ile anlamlı üstün değil"),
            "model_meta": model_meta or {}}


def _run_is_loadable(base: Path, spec: Any) -> bool:
    """Brain config'teki uzman checkpoint'inin temel dosya varlığını torch'suz doğrula."""
    if isinstance(spec, str):
        spec = {"run": spec}
    if not isinstance(spec, dict) or not spec.get("run"):
        return False
    run = Path(spec["run"]).expanduser()
    if not run.is_absolute():
        run = base / run
    if not run.is_dir() or not (run / "tokenizer" / "tokenizer.json").is_file():
        return False
    checkpoint = spec.get("ckpt")
    if checkpoint:
        generation = Path(checkpoint)
        if not generation.is_absolute():
            generation = run / generation
    else:
        try:
            generation = run / (run / "LATEST").read_text(encoding="utf-8").strip()
        except OSError:
            return False
    return (generation / "COMPLETE").is_file() and (generation / "manifest.sha256").is_file()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Aile ayrımlı yönlendirme karşılaştırması")
    parser.add_argument("--config", required=True, type=Path, help="Brain YAML (model ağırlıkları yüklenmez)")
    parser.add_argument("--data", type=Path, help="atlandığında programatik aile ayrımlı set üretilir")
    parser.add_argument("--n", type=int, help="üretilen set boyutu (en az 1000)")
    parser.add_argument("--seed", type=int, help="routing set tohumu")
    parser.add_argument("--learned-model", type=Path, help="varsa önceden eğitilmiş LearnedRouter dizini")
    parser.add_argument("--out", type=Path, default=Path("runs/routing_comparison.json"))
    args = parser.parse_args(argv)
    if not args.config.is_file():
        raise SystemExit(f"config bulunamadı: {args.config}")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    options = cfg.get("routing_eval", {}) if isinstance(cfg, dict) else {}
    if not isinstance(options, dict):
        raise SystemExit("routing_eval Brain YAML içinde sözlük olmalı")
    count = args.n if args.n is not None else int(options.get("n", 1200))
    seed = args.seed if args.seed is not None else int(options.get("seed", 0))
    if args.data:
        rows = [json.loads(line) for line in args.data.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        rows = generate_routing_set(count, seed)

    # Brain config'te bulunan uzmanları raporla; yönlendirme doğruluğu bunların
    # eğitilmiş olmasına bağlı değildir (not_yet ayrıca veri kümesinde ölçülür).
    configured = {"dil", "mat"}
    raw_experts = cfg.get("experts", {}) if isinstance(cfg, dict) else {}
    if isinstance(raw_experts, dict):
        configured.update(str(key) for key, spec in raw_experts.items()
                          if _run_is_loadable(args.config.resolve().parent, spec))

    model_path = args.learned_model or options.get("learned_model")
    if model_path is None and isinstance(cfg, dict):
        model_path = cfg.get("learned_router")
    if model_path is not None:
        model_path = Path(model_path).expanduser()
        if not model_path.is_absolute():
            model_path = (args.config.resolve().parent / model_path).resolve()

    model = None
    source = "train_dev"
    if model_path is not None and (model_path / "meta.json").is_file() and (model_path / "model.npz").is_file():
        from nyxzos.orchestrator.learned_router import LearnedRouter

        model = LearnedRouter.load(model_path)
        source = "config_model"
    learned_predictor = None
    if model is not None:
        from nyxzos.orchestrator.learned_router import learned_route

        learned_predictor = lambda row: learned_route(
            model, row["text"], available=row.get("available_experts"))
    report = evaluate_routing(
        rows,
        epochs=int(options.get("epochs", 12)),
        k=int(options.get("k", 3)),
        learned_predictor=learned_predictor,
        model_meta=model.meta if model else None,
    )
    report["config"] = str(args.config)
    report["n_requested"] = count if not args.data else len(rows)
    report["seed"] = seed if not args.data else None
    report["config_experts"] = sorted(configured)
    report["ogrenilmis_kaynak"] = source
    report["learned_model_path"] = str(model_path) if source == "config_model" else None
    report["dataset_sha256"] = __import__("hashlib").sha256(
        "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows).encode()).hexdigest()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"oneri": report["oneri"], "test_n": report["test_n"],
                      "rules_pct": report["kurallar"]["accuracy_pct"],
                      "learned_pct": report["ogrenilmis"]["accuracy_pct"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
