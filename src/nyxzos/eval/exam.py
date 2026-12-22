"""Sahibin sağladığı özel sınav dosyalarını yalıtılmış biçimde değerlendirme.

Sınav metinleri yalnız bellekte okunur; rapora soru yerine kimlik ve cevap alanları yazılır.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import yaml

from nyxzos.eval.external import _last_boxed, _math_normalize, _number, _tr_normalize

SETS = ("gsm8k_tr", "gsm8k_en", "math500", "aime2025")
DEFAULT_SETS = ",".join(SETS)
ALIASES = {
    "gsm8k_tr": {"gsm8k_tr", "gsm8k-tr", "gsm8ktr"},
    "gsm8k_en": {"gsm8k_en", "gsm8k-en", "gsm8ken"},
    "math500": {"math500", "math-500", "math_500"},
    "aime2025": {"aime2025", "aime-2025", "aime_2025"},
}
NUMERIC_RE = re.compile(r"(?<![\w])[-+]?\d[\d,]*(?:\.\d+)?(?![\w])")


def _normal_number(value: str) -> str:
    value = value.strip().replace("−", "-")
    # Türkçe ondalık virgül; üç basamaklı virgül grubu binlik ayırıcıdır.
    if re.fullmatch(r"[-+]?\d+,\d{1,2}", value):
        value = value.replace(",", ".")
    else:
        value = _number(value)
    try:
        number = float(value)
    except ValueError:
        return value
    if number.is_integer():
        return str(int(number))
    return format(number, ".12g")


def parse_answer(text: str, dataset: str) -> str | None:
    """Sınav yanıtı ayrıştırıcı: GSM8K son/#### sayı, MATH kutulu, AIME 0–999, TR virgül."""
    raw = str(text or "").strip()
    if not raw:
        return None
    if dataset in {"gsm8k_tr", "gsm8k_en"}:
        markers = re.findall(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", raw)
        if markers:
            return _normal_number(markers[-1])
        matches = NUMERIC_RE.findall(raw)
        return _normal_number(matches[-1]) if matches else None
    if dataset == "math500":
        boxed = _last_boxed(raw)
        return _math_normalize(boxed) if boxed is not None else None
    if dataset == "aime2025":
        matches = re.findall(r"(?<!\d)(\d{1,3})(?!\d)", raw)
        if not matches:
            return None
        value = int(matches[-1])
        return str(value) if 0 <= value <= 999 else None
    if dataset == "tr":
        match = re.search(r"(?:cevap|yanıt|answer)\s*[:=]\s*([-+]?\d[\d.,]*|[A-E])", raw, re.I)
        candidate = match.group(1) if match else raw
        if re.fullmatch(r"[A-Ea-e]", candidate.strip()):
            return candidate.strip().upper()
        return _normal_number(candidate)
    raise ValueError(f"Bilinmeyen sınav türü: {dataset}")


def _expected(value: Any, dataset: str) -> str | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        normalized = _normal_number(str(value))
        if dataset == "aime2025":
            numeric = float(normalized)
            if not numeric.is_integer() or not (0 <= int(numeric) <= 999):
                return None
        return normalized
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip()
    if dataset in {"gsm8k_tr", "gsm8k_en"}:
        return parse_answer(raw, dataset)
    if dataset == "math500":
        boxed = _last_boxed(raw)
        return _math_normalize(boxed) if boxed is not None else _math_normalize(raw) or None
    if dataset == "aime2025":
        matches = re.findall(r"(?<!\d)(\d{1,3})(?!\d)", raw)
        return str(int(matches[-1])) if matches else None
    return parse_answer(raw, "tr")


def _load_records(path: Path, dataset: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    if path.suffix.lower() == ".jsonl":
        for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}:{line_no}: JSONL bozuk: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path.name}:{line_no}: kayıt nesne olmalı")
            question = next((obj.get(key) for key in ("question", "problem", "prompt", "text")
                             if isinstance(obj.get(key), str) and obj[key].strip()), None)
            answer = next((obj.get(key) for key in ("answer", "solution", "target", "final_answer")
                           if isinstance(obj.get(key), (str, int, float)) and str(obj[key]).strip()), None)
            expected = _expected(answer, dataset)
            if not isinstance(question, str) or expected is None:
                raise ValueError(f"{path.name}:{line_no}: soru veya doğru cevap çıkarılamadı")
            rows.append({"id": str(obj.get("id", len(rows))), "question": question, "expected": expected})
    else:
        from nyxzos.eval.external import load_external

        source_kind = "gsm8k" if dataset.startswith("gsm8k_") else "math500" if dataset == "math500" else "tr"
        for item in load_external(path, source_kind):
            raw = item.get("raw_answer")
            if dataset == "aime2025" and isinstance(raw, str):
                marked = re.search(r"(?:####|(?:answer|cevap|yanıt)\s*[:=])\s*(\d{1,3})(?!\d)", raw, re.I)
                raw = marked.group(1) if marked else (raw.strip() if re.fullmatch(r"\d{1,3}", raw.strip()) else None)
            expected = _expected(raw, dataset)
            if expected is None:
                raise ValueError(f"{path.name}: id={item['id']} için cevap çıkarılamadı")
            rows.append({"id": str(item["id"]), "question": str(item["question"]), "expected": expected})
    if not rows:
        raise ValueError(f"Sınav dosyası boş: {path.name}")
    return rows


def resolve_exam_file(exam_dir: str | Path, dataset: str) -> Path:
    if dataset not in SETS:
        raise ValueError(f"set şunlardan biri olmalı: {', '.join(SETS)}")
    root = Path(exam_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Sınav dizini yok: {root}")
    allowed = ALIASES[dataset]
    matches = [path for path in root.rglob("*") if path.is_file() and path.suffix.lower() in {".jsonl", ".txt"}
               and path.stem.casefold() in allowed]
    if len(matches) != 1:
        raise FileNotFoundError(f"{dataset} için tek .jsonl/.txt dosyası bekleniyordu; bulunan={len(matches)}")
    return matches[0]


def evaluate_records(records: Sequence[Mapping[str, str]], answer_fn: Callable[..., Any], dataset: str,
                     *, tool_mode: str, max_new: int) -> dict[str, Any]:
    if tool_mode not in {"aracsiz", "arac"}:
        raise ValueError("tool_mode 'aracsiz' veya 'arac' olmalı")
    results = []
    correct = 0
    for item in records:
        # Bağlam her soruda açıkça boş başlar; answer_fn'ye kalıcı geçmiş verilmez.
        value = answer_fn(item["question"], history=[], temperature=0.0, max_new=max_new)
        if isinstance(value, Mapping):
            raw = str(value.get("answer", "") or "")
        else:
            raw = str(value or "")
        predicted = parse_answer(raw, dataset)
        ok = predicted is not None and predicted == item["expected"]
        correct += int(ok)
        results.append({"id": str(item["id"]), "raw_answer": raw, "parsed_answer": predicted,
                        "expected_answer": item["expected"], "correct": bool(ok)})
    asked = len(records)
    return {"set": dataset, "language": "tr" if dataset == "gsm8k_tr" else "en" if dataset == "gsm8k_en" else None,
            "tool_mode": tool_mode, "model_success_metric": tool_mode == "aracsiz", "asked": asked,
            "correct": correct, "incorrect": asked - correct, "percent": 100.0 * correct / asked if asked else 0.0,
            "results": results}


def _build_brain(config_path: Path, tool_mode: str):
    """Load real configured experts with memory, curiosity, Pandora and persona disabled."""
    source = config_path.expanduser().resolve()
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Brain config YAML nesne olmalı")
    for key in ("dil_run", "mat_run"):
        value = config.get(key)
        if isinstance(value, str) and not Path(value).is_absolute():
            config[key] = str((source.parent / value).resolve())
    specs = config.get("experts")
    if isinstance(specs, dict):
        for expert, spec in list(specs.items()):
            if isinstance(spec, str):
                run = Path(spec).expanduser()
                specs[expert] = {"run": str(run if run.is_absolute() else (source.parent / run).resolve())}
            elif isinstance(spec, dict) and isinstance(spec.get("run"), str) and not Path(spec["run"]).is_absolute():
                spec["run"] = str((source.parent / spec["run"]).resolve())
    config.update(tool_mode=tool_mode, memory_db=None, curiosity=False, pandora=False, persona_db=None,
                  uncertainty=False, social=False, reply_filter=False)
    with tempfile.TemporaryDirectory(prefix="nyxzos-exam-config-") as temp:
        safe = Path(temp) / "brain.yaml"
        safe.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
        from nyxzos.orchestrator.brain import Brain

        return Brain.from_config(safe)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _model_versions(config_path: Path) -> list[dict[str, Any]]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    specs = dict(config.get("experts") or {})
    for name in ("dil", "mat"):
        if name not in specs and config.get(f"{name}_run"):
            specs[name] = {"run": config[f"{name}_run"], "ckpt": config.get(f"{name}_ckpt")}
    versions = []
    for expert, spec in specs.items():
        if isinstance(spec, str):
            spec = {"run": spec}
        run = Path(spec["run"]).expanduser()
        if not run.is_absolute():
            run = (config_path.resolve().parent / run).resolve()
        ckpt = spec.get("ckpt")
        if ckpt:
            generation = run / ckpt if not Path(ckpt).is_absolute() else Path(ckpt)
        else:
            latest = (run / "LATEST").read_text(encoding="utf-8").strip()
            generation = run / latest
        state = json.loads((generation / "state.json").read_text(encoding="utf-8"))
        weights = generation / "model.safetensors"
        if not weights.is_file():
            raise FileNotFoundError(f"Model SHA için ağırlık dosyası yok: {weights.name}")
        versions.append({"expert": expert, "run": run.name, "step": int(state.get("step", 0)),
                         "sha256": _hash_file(weights)})
    return versions


def run_exam(exam_dir: str | Path, config_path: str | Path, out_dir: str | Path,
             sets: Sequence[str] = SETS, *, max_new: int = 64,
             brain_factory: Callable[[Path, str], Any] = _build_brain) -> dict[str, Any]:
    config = Path(config_path).expanduser().resolve()
    exam_root = Path(exam_dir).expanduser().resolve()
    output = Path(out_dir).expanduser().resolve()
    if output == exam_root or exam_root in output.parents:
        raise ValueError("Rapor dizini sınav dizininin içinde olamaz")
    if max_new < 1:
        raise ValueError("max_new pozitif olmalı")
    selected = list(sets)
    if not selected or set(selected) - set(SETS) or len(set(selected)) != len(selected):
        raise ValueError(f"--set yalnızca benzersiz {', '.join(SETS)} adlarını kabul eder")
    loaded = {name: _load_records(resolve_exam_file(exam_root, name), name) for name in selected}
    config_sha = _hash_file(config)
    versions = _model_versions(config)
    scores: list[dict[str, Any]] = []
    for mode in ("aracsiz", "arac"):
        brain = brain_factory(config, mode)
        answer_fn = brain.answer if hasattr(brain, "answer") else brain
        for name in selected:
            score = evaluate_records(loaded[name], answer_fn, name, tool_mode=mode, max_new=max_new)
            scores.append(score)
        isolated_components = ("memory", "curiosity", "pandora", "research_journal")
        active = [name for name in isolated_components if getattr(brain, name, None) is not None]
        if active:
            memory = getattr(brain, "memory", None)
            close = getattr(memory, "close", None)
            if callable(close):
                close()
            raise RuntimeError("Sınav izolasyonu bozuldu; kapalı olması gereken bileşenler: " + ", ".join(active))
    report = {
        "schema_version": "nyxzos-exam/1", "created_at": datetime.now(timezone.utc).isoformat(),
        "model_versions": versions, "brain_config_sha256": config_sha,
        "prompt_template": "brain.answer(question, history=[], temperature=0.0, max_new=MAX_NEW)",
        "generation": {"max_new": max_new, "temperature": 0.0, "attempts": 1},
        "memory_enabled": False, "internet_enabled": False, "scores": scores,
    }
    output.mkdir(parents=True, exist_ok=True)
    target = output / "exam_results.json"
    temp = target.with_name(f".{target.name}.tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    temp.replace(target)
    return report


def main(argv: Sequence[str] | None = None, *, brain_factory: Callable[[Path, str], Any] = _build_brain) -> int:
    parser = argparse.ArgumentParser(prog="python -m nyxzos.eval.exam")
    parser.add_argument("--exam-dir", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--set", default=DEFAULT_SETS, help=f"Virgülle ayrılmış setler: {DEFAULT_SETS}")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-new", type=int, default=64)
    args = parser.parse_args(argv)
    try:
        report = run_exam(args.exam_dir, args.config, args.out,
                          [value.strip() for value in args.set.split(",") if value.strip()],
                          max_new=args.max_new, brain_factory=brain_factory)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    for score in report["scores"]:
        label = f"{score['set']} / {score['tool_mode']}"
        print(f"{label}: {score['correct']}/{score['asked']} ({score['percent']:.2f}%)" +
              (" · model metriği" if score["model_success_metric"] else " · araçlı, model metriği değil"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
