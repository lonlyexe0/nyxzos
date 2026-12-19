"""Evaluate a language-model run on local validation text and fixed prompts."""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

_DEFAULT_PROMPTS = (
    "Merhaba, nasılsın?",
    "Bugün hava",
    "Türkiye'nin başkenti",
    "Ankara hangi bölgede yer alır?",
    "Bir yılda kaç mevsim vardır?",
    "Su deniz seviyesinde kaç derecede kaynar?",
    "Kısa bir çalışma planı öner.",
    "Türkçe bir selamlaşma cümlesi yaz.",
    "Matematik öğrenirken",
    "Bir kitabı okuduktan sonra",
)
_ROLE_TEXT = re.compile(r"(?i)<\s*(?:system|user|assistant|tool_call|tool_result)\s*>")


def load_eval_run(run: str | Path, *, device: str = "auto"):
    """Load an inference run and normalize BF16 weights to FP32 for CPU/MPS evaluation."""
    from nyxzos.cli.common import load_run

    loaded = load_run(run, device=device)
    loaded.model = loaded.model.float().to(loaded.device)
    loaded.model.eval()
    return loaded


def _read_prompts(path: Path | None) -> list[str]:
    if path is None:
        return list(_DEFAULT_PROMPTS)
    if path.suffix.lower() == ".jsonl":
        rows = []
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: geçersiz JSONL: {exc}") from exc
            text = row.get("prompt") if isinstance(row, dict) else None
            if isinstance(text, str) and text.strip():
                rows.append(text.strip())
            else:
                raise ValueError(f"{path}:{line_number}: prompt metin alanı gerekli")
        return rows
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _language_metrics(loaded, text: str) -> dict[str, Any]:
    from nyxzos.common.interfaces import BOS_ID

    tokenizer = loaded.tokenizer
    encoded = tokenizer.encode(text)
    if not encoded:
        raise ValueError("değerlendirme metni tokenizer'dan boş çıktı")
    token_ids = torch.tensor([BOS_ID, *encoded], dtype=torch.long, device=loaded.device)
    total_nll = 0.0
    total_targets = 0
    seq_len = loaded.model_config.max_seq_len
    was_training = loaded.model.training
    loaded.model.eval()
    try:
        with torch.inference_mode():
            for start in range(0, token_ids.numel() - 1, seq_len):
                end = min(start + seq_len, token_ids.numel() - 1)
                x = token_ids[start:end].unsqueeze(0)
                y = token_ids[start + 1 : end + 1].unsqueeze(0)
                if x.numel() == 0 or y.numel() == 0:
                    continue
                logits, _ = loaded.model(x)
                loss_sum = F.cross_entropy(
                    logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum"
                )
                total_nll += float(loss_sum.item())
                total_targets += y.numel()
    finally:
        loaded.model.train(was_training)
    if total_targets == 0:
        raise ValueError("değerlendirilecek hedef token yok")
    mean_nll = total_nll / total_targets
    byte_count = len(text.encode("utf-8"))
    return {
        "mean_nll_nats_per_token": mean_nll,
        "perplexity": math.exp(min(mean_nll, 80.0)),
        "bits_per_byte": total_nll / (math.log(2) * byte_count),
        "target_tokens": total_targets,
        "utf8_bytes": byte_count,
    }


def _generate(loaded, prompt: str, *, max_new: int, temperature: float, seed: int) -> tuple[str, bool]:
    from nyxzos.cli.common import make_generator
    from nyxzos.common.interfaces import ASSISTANT_ID, SYSTEM_ID, TOOL_CALL_ID, TOOL_RESULT_ID, USER_ID, BOS_ID, EOS_ID
    from nyxzos.model import generate

    prompt_ids = [BOS_ID, *loaded.tokenizer.encode(prompt)]
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=loaded.device)
    out = generate(
        loaded.model, idx, max_new_tokens=max_new, temperature=temperature,
        top_k=50 if temperature > 0 else None, eos_id=EOS_ID,
        generator=make_generator(seed, loaded.device),
    )
    new_ids = out[0, len(prompt_ids):].tolist()
    role_ids = {ASSISTANT_ID, SYSTEM_ID, TOOL_CALL_ID, TOOL_RESULT_ID, USER_ID}
    role_imitation = bool(role_ids.intersection(new_ids))
    answer = loaded.tokenizer.decode(new_ids)
    role_imitation = role_imitation or bool(_ROLE_TEXT.search(answer))
    return answer, role_imitation


def _distinct_2(texts: list[str]) -> float:
    words = [re.findall(r"[^\W_]+", text.lower(), flags=re.UNICODE) for text in texts]
    bigrams = [tuple(pair) for row in words for pair in zip(row, row[1:])]
    return len(set(bigrams)) / len(bigrams) if bigrams else 0.0


def _default_eval_paths() -> tuple[Path, Path | None]:
    root = Path(__file__).resolve().parents[3]
    fixture_dir = root / "tests" / "fixtures" / "tr_eval"
    if fixture_dir.is_dir():
        text_candidates = [fixture_dir / name for name in ("val.txt", "text.txt", "validation.txt")]
        text_candidates.extend(sorted(p for p in fixture_dir.glob("*.txt") if "prompt" not in p.name.lower()))
        prompt_candidates = [fixture_dir / name for name in ("prompts.txt", "prompts.jsonl")]
        prompt_candidates.extend(sorted(p for p in fixture_dir.glob("*prompt*") if p.suffix.lower() in {".txt", ".jsonl"}))
        text_path = next((p for p in text_candidates if p.is_file()), None)
        prompts_path = next((p for p in prompt_candidates if p.is_file()), None)
        if text_path is not None:
            return text_path, prompts_path
    return root / "tests" / "fixtures" / "tiny_corpus.txt", None


def evaluate_run(
    run: str | Path,
    *,
    text_path: Path | None = None,
    prompts_path: Path | None = None,
    max_new: int = 80,
    device: str = "auto",
) -> dict[str, Any]:
    loaded = load_eval_run(run, device=device)
    default_text, default_prompts = _default_eval_paths()
    if text_path is None:
        text_path = default_text
    if prompts_path is None:
        prompts_path = default_prompts
    text = text_path.read_text(encoding="utf-8")
    prompts = _read_prompts(prompts_path)
    if not prompts:
        raise ValueError("en az bir istem gerekli")
    lm = _language_metrics(loaded, text)
    generations = {"0.0": [], "0.8": []}
    imitate = {"0.0": 0, "0.8": 0}
    for i, prompt in enumerate(prompts):
        for temperature, key in ((0.0, "0.0"), (0.8, "0.8")):
            answer, copied_role = _generate(loaded, prompt, max_new=max_new, temperature=temperature, seed=1729 + i)
            generations[key].append({"prompt": prompt, "answer": answer, "role_imitation": copied_role})
            imitate[key] += int(copied_role)
    count = len(prompts)
    return {
        "run": str(Path(run).resolve()),
        "checkpoint": str(loaded.ckpt_path),
        "device": str(loaded.device),
        "evaluation_dtype": str(next(loaded.model.parameters()).dtype),
        "tokenizer_kind": getattr(loaded.tokenizer, "kind", type(loaded.tokenizer).__name__),
        "tokenizer_hash": getattr(loaded.tokenizer, "hash", None),
        "text_source": str(text_path),
        "prompts_source": str(prompts_path) if prompts_path else "built_in_10_tr_prompts",
        "language_model": lm,
        "generation": {
            "max_new": max_new,
            "distinct_2_temperature_0_8": _distinct_2([row["answer"] for row in generations["0.8"]]),
            "role_imitation": {
                key: {"count": imitate[key], "total": count, "rate": imitate[key] / count}
                for key in generations
            },
            "samples": generations,
        },
        "limitations": ["Token sayısı ceil(chars/4) değildir; NLL gerçek tokenizer tokenları üzerindedir.",
                        "Varsayılan tests/fixtures/tr_eval/ kullanılır; yoksa tiny_corpus fixture'ına dönülür."],
    }


def compare_runs(
    runs: list[str | Path],
    *,
    text_path: Path | None = None,
    prompts_path: Path | None = None,
    max_new: int = 80,
    device: str = "auto",
) -> dict[str, Any]:
    if len(runs) < 2:
        raise ValueError("karşılaştırma için en az iki --compare run yolu gerekli")
    default_text, default_prompts = _default_eval_paths()
    if text_path is None:
        text_path = default_text
    if prompts_path is None:
        prompts_path = default_prompts
    reports = [evaluate_run(run, text_path=text_path, prompts_path=prompts_path,
                            max_new=max_new, device=device) for run in runs]
    tokenizers = {(report["tokenizer_kind"], report.get("tokenizer_hash")) for report in reports}
    tokenizer_warning = None
    if len(tokenizers) > 1:
        tokenizer_warning = (
            "Tokenizerlar farklı: listelenen ölçümler içinde farklı tokenizer'lar arasında doğrudan "
            "karşılaştırılabilir tek metrik bits-per-byte'tır; NLL ve perplexity token bölünmesine bağlıdır."
        )
    return {
        "comparison": True,
        "shared_text": str(text_path),
        "shared_prompts": str(prompts_path) if prompts_path else "built_in_10_tr_prompts",
        "tokenizer_warning": tokenizer_warning,
        "runs": reports,
    }


def _comparison_markdown(report: dict[str, Any]) -> str:
    runs = report["runs"]
    lines = ["# Dil modeli run karşılaştırması", ""]
    if report["tokenizer_warning"]:
        lines.extend([f"> Uyarı: {report['tokenizer_warning']}", ""])
    lines.extend([
        f"- Ortak metin: `{report['shared_text']}`",
        f"- Ortak istemler: `{report['shared_prompts']}`", "",
        "## Ölçümler", "",
        "| Run | Tokenizer | Bits/byte | NLL (nat/token) | Perplexity | distinct-2 | Rol taklidi (temp 0 / 0.8) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for item in runs:
        lm, gen = item["language_model"], item["generation"]
        role0, role8 = gen["role_imitation"]["0.0"], gen["role_imitation"]["0.8"]
        role_text = f"{role0['count']}/{role0['total']} ({role0['rate']:.1%}) / {role8['count']}/{role8['total']} ({role8['rate']:.1%})"
        label = str(item["run"]).replace("|", "\\|")
        lines.append(
            f"| `{label}` | {item['tokenizer_kind']} | {lm['bits_per_byte']:.4f} | "
            f"{lm['mean_nll_nats_per_token']:.4f} | {lm['perplexity']:.4f} | "
            f"{gen['distinct_2_temperature_0_8']:.4f} | {role_text} |"
        )
    lines.extend(["", "## İstem başına üretimler", ""])
    headers = ["İstem"] + [str(Path(item["run"]).name) for item in runs]
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("|" + "|".join(["---"] * len(headers)) + "|")
    for prompt_index, first in enumerate(runs[0]["generation"]["samples"]["0.0"]):
        cells = [first["prompt"]]
        for item in runs:
            deterministic = item["generation"]["samples"]["0.0"][prompt_index]["answer"]
            sampled = item["generation"]["samples"]["0.8"][prompt_index]["answer"]
            cells.append(f"temp 0: {deterministic} <br> temp 0.8: {sampled}")
        cells = [str(cell).replace("|", "\\|").replace("\n", " ") for cell in cells]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _markdown(report: dict[str, Any]) -> str:
    lm = report["language_model"]
    gen = report["generation"]
    lines = [
        "# Dil modeli değerlendirmesi", "",
        f"- Run: `{report['run']}`", f"- Checkpoint: `{report['checkpoint']}`",
        f"- Cihaz / dtype: {report['device']} / {report['evaluation_dtype']}",
        f"- Metin: `{report['text_source']}`", "",
        "## Dil modeli ölçümleri", "",
        f"- Ortalama NLL: {lm['mean_nll_nats_per_token']:.4f} nat/token",
        f"- Perplexity: {lm['perplexity']:.4f}", f"- Bits per byte: {lm['bits_per_byte']:.4f}",
        f"- Hedef token / UTF-8 byte: {lm['target_tokens']} / {lm['utf8_bytes']}", "",
        "## Üretim", "",
        f"- distinct-2 (temperature 0.8): {gen['distinct_2_temperature_0_8']:.4f}",
        f"- Rol taklidi: temp 0 = {gen['role_imitation']['0.0']['count']}/{gen['role_imitation']['0.0']['total']}; "
        f"temp 0.8 = {gen['role_imitation']['0.8']['count']}/{gen['role_imitation']['0.8']['total']}", "",
        "| İstem | temp 0 | temp 0.8 |", "|---|---|---|",
    ]
    for deterministic, sampled in zip(gen["samples"]["0.0"], gen["samples"]["0.8"]):
        safe = lambda value: str(value).replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {safe(deterministic['prompt'])} | {safe(deterministic['answer'])} | {safe(sampled['answer'])} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Colab run'ını yerelde ölç ve Türkçe istemlerle örnekle")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run", type=Path)
    mode.add_argument("--compare", type=Path, nargs="+")
    parser.add_argument("--text", type=Path)
    parser.add_argument("--prompts", type=Path)
    parser.add_argument("--max-new", type=int, default=80)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, default=Path("runs/lm_eval"), help="JSON ve Markdown rapor dizini")
    args = parser.parse_args(argv)
    try:
        if args.max_new < 1:
            raise ValueError("--max-new pozitif olmalı")
        report = (compare_runs(args.compare, text_path=args.text, prompts_path=args.prompts,
                               max_new=args.max_new, device=args.device)
                  if args.compare else evaluate_run(args.run, text_path=args.text, prompts_path=args.prompts,
                                                    max_new=args.max_new, device=args.device))
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        markdown = _comparison_markdown(report) if report.get("comparison") else _markdown(report)
        (args.out / "report.md").write_text(markdown, encoding="utf-8")
        summary = ({"runs": [{"run": r["run"], "language_model": r["language_model"]} for r in report["runs"]],
                    "tokenizer_warning": report["tokenizer_warning"]}
                   if report.get("comparison") else {"language_model": report["language_model"]})
        print(json.dumps({"report_json": str(args.out / "report.json"),
                          "report_markdown": str(args.out / "report.md"), **summary}, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"hata: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
