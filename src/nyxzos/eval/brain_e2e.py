"""Uçtan uca Brain değerlendirmesi: yönlendirme, cevap doğruluğu, durumlar ve Wilson aralıkları.

Kullanım: ``python -m nyxzos.eval.brain_e2e --config configs/brain_exp.yaml
--data tests/fixtures/brain_e2e.jsonl --tool-mode ikisi --out runs/brain_e2e``.
Bu modül eğitim başlatmaz; yalnız yapılandırılmış Brain'i çağırıp JSON/Markdown raporu yazar.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

TOOL_MODES = {"arac": ("arac",), "aracsiz": ("aracsiz",), "ikisi": ("arac", "aracsiz")}
EXPECTED_EXPERTS = {"Urania", "Atlas", "Hephaistos", "Kalliope", "Mnemosyne", "Nyx"}
ATLAS_E8_SEEN_FAMILIES = {"kinematics_accel", "free_fall", "projectile", "newton", "work_energy", "momentum", "ohm", "unit_conv"}
ATLAS_BE2_NEW_FAMILIES = {"pressure", "density", "power_work", "energy_conversion", "average_speed_multi", "circular_motion", "resistance_network"}
HEPHAISTOS_BE2_TRAIN_FAMILIES = {"list_sum", "list_unique", "list_max", "number_even", "number_factorial", "string_word_count"}
HEPHAISTOS_BE2_HELDOUT_FAMILIES = {"string_vowel_count", "string_initials", "list_filter_range", "dict_frequency", "string_replace", "list_running_total"}


def load_items(path: str | Path) -> list[dict[str, Any]]:
    """JSONL fixture'ını doğrula; satırlar model yanıtı değil etiketli soru kayıtlarıdır."""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSONL satır {line_no}: {exc}") from exc
            required = {"id", "language", "category", "question", "expected_expert", "expected_answer"}
            missing = required - row.keys()
            if missing:
                raise ValueError(f"JSONL satır {line_no}: alan eksik {sorted(missing)}")
            item_id = str(row["id"])
            if not item_id or item_id in seen:
                raise ValueError(f"JSONL satır {line_no}: boş/tekrarlı id {item_id!r}")
            if row["language"] not in {"tr", "en"}:
                raise ValueError(f"JSONL satır {line_no}: language tr/en olmalı")
            if row["expected_expert"] not in EXPECTED_EXPERTS:
                raise ValueError(f"JSONL satır {line_no}: bilinmeyen görünen uzman")
            if row["expected_expert"] in {"Atlas", "Hephaistos", "Urania"}:
                subset = row.get("evaluation_subset")
                family = row.get("family_id")
                if not isinstance(subset, str) or not isinstance(family, str) or not family:
                    raise ValueError(f"JSONL satır {line_no}: {row['expected_expert']} için evaluation_subset/family_id gerekli")
                if row["expected_expert"] == "Atlas":
                    family_kind = family.split(":", 1)[0]
                    expected_subset = "egitim_ailesi" if family_kind in ATLAS_E8_SEEN_FAMILIES else "aile_disi"
                    allowed = ATLAS_E8_SEEN_FAMILIES | ATLAS_BE2_NEW_FAMILIES
                    if family_kind not in allowed or subset != expected_subset:
                        raise ValueError(f"JSONL satır {line_no}: Atlas aile etiketi BE2/E8 aile kapsamıyla uyumsuz")
                elif row["expected_expert"] == "Hephaistos":
                    family_split = row.get("family_split")
                    expected_subset = "egitim_ailesi" if family_split == "train" else "aile_disi"
                    source_family = family in HEPHAISTOS_BE2_TRAIN_FAMILIES | HEPHAISTOS_BE2_HELDOUT_FAMILIES
                    family_matches_split = (family_split == "train" and family in HEPHAISTOS_BE2_TRAIN_FAMILIES) or (family_split in {"dev", "test"} and family in HEPHAISTOS_BE2_HELDOUT_FAMILIES)
                    if not source_family or not family_matches_split or subset != expected_subset:
                        raise ValueError(f"JSONL satır {line_no}: Hephaistos source family/split etiketi uyumsuz (code_tasks seed=21)")
                else:
                    expected_subset = "toplama" if family.split(":", 1)[0] == "add" else "diger_islemler"
                    if family.split(":", 1)[0] not in {"add", "sub", "mul", "div", "mixed"} or subset != expected_subset:
                        raise ValueError(f"JSONL satır {line_no}: Urania işlem ailesi/split uyuşmuyor")
            if not isinstance(row["question"], str) or not row["question"].strip():
                raise ValueError(f"JSONL satır {line_no}: question boş")
            if row.get("category") == "bellek":
                steps = row.get("memory_setup")
                if not isinstance(steps, list) or not steps:
                    raise ValueError(f"JSONL satır {line_no}: bellek sorusu için memory_setup adımı gerekli")
                for step in steps:
                    if not isinstance(step, dict) or not isinstance(step.get("command"), str) or not step["command"].startswith(("/hatirla ", "/hatırla ")):
                        raise ValueError(f"JSONL satır {line_no}: memory_setup /hatirla <metin> biçiminde olmalı")
                    if not step["command"].split(maxsplit=1)[-1].strip():
                        raise ValueError(f"JSONL satır {line_no}: /hatirla metni boş")
                if not isinstance(row.get("memory_query"), str) or not row["memory_query"].strip():
                    raise ValueError(f"JSONL satır {line_no}: memory_query eksik")
            if row.get("category") == "uzman_yok":
                if not isinstance(row.get("requested_expert"), str) or not row["requested_expert"].strip():
                    raise ValueError(f"JSONL satır {line_no}: uzman_yok kaydında requested_expert gerekli")
            expected = row["expected_answer"]
            if expected is not None:
                if not isinstance(expected, dict) or expected.get("type") not in {"number", "code_test"}:
                    raise ValueError(f"JSONL satır {line_no}: expected_answer number/code_test/null olmalı")
                if expected["type"] == "number" and not {"value", "unit"} <= expected.keys():
                    raise ValueError(f"JSONL satır {line_no}: number cevabı value ve unit içermeli")
                if expected["type"] == "code_test" and expected.get("value") != "tests_pass":
                    raise ValueError(f"JSONL satır {line_no}: code_test.value tests_pass olmalı")
            seen.add(item_id)
            rows.append(row)
    if not rows:
        raise ValueError("değerlendirme seti boş")
    return rows


def _rate(k: int, n: int) -> dict[str, Any]:
    """Oran ve Wilson %95 güven aralığı; n=0 için sonuç None."""
    if n == 0:
        return {"correct": 0, "total": 0, "accuracy": None, "accuracy_pct": None, "wilson_95_pct": None}
    p = k / n
    z = 1.959963984540054
    z2 = z * z
    den = 1 + z2 / n
    center = (p + z2 / (2 * n)) / den
    half = z / den * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n))
    lo = 0.0 if k == 0 else max(0.0, center - half)
    hi = 1.0 if k == n else min(1.0, center + half)
    return {"correct": k, "total": n, "accuracy": p, "accuracy_pct": 100 * p,
            "wilson_95_pct": [100 * lo, 100 * hi]}


def _score_answer(result: dict[str, Any], item: dict[str, Any], tool_mode: str, *, include_tool: bool = False
                  ) -> tuple[bool | None, dict | None]:
    expected = item["expected_answer"]
    if expected is None:
        return None, None
    if expected["type"] == "code_test":
        # Aracsız mod pyrun çalıştırmaz; bu modda kod testi puanı uygulanabilir değildir.
        if tool_mode == "aracsiz":
            return None, {"applicable": False, "reason": "pyrun aracsız modda kapalı"}
        code_run = result.get("code_run") or {}
        passed = result.get("verified") is True and code_run.get("tests_passed") is True
        return passed, {"tests_passed": code_run.get("tests_passed"), "code_run": code_run}
    if result.get("answer_source") == "tool" and not include_tool:
        return None, {"applicable": False, "reason": "araç cevabı model başarısına sayılmaz"}
    from nyxzos.eval.math_verify import verify

    report = verify(str(result.get("answer", "")), str(expected["value"]), expected.get("unit"))
    return report.get("ok") is True, report


def _available_display_names(brain: Any) -> set[str]:
    """Brain.available_experts iç anahtarlarını görünen uzman adlarına çevirir."""
    from nyxzos.common.names import DISPLAY_NAMES

    available = getattr(brain, "available_experts", None)
    if callable(available):
        keys = available()
    else:
        config = getattr(brain, "config", {}) or {}
        keys = (config.get("experts") or {}).keys()
    return {DISPLAY_NAMES.get(str(key), str(key)) for key in keys}


def _apply_memory_setup(brain: Any, row: dict[str, Any]) -> None:
    """Fixture'taki /hatırla adımlarını gerçek bellek deposuna uygula (UI komut semantiği)."""
    steps = row.get("memory_setup") or []
    if not steps:
        return
    memory = getattr(brain, "memory", None)
    if memory is None:
        raise RuntimeError("bellek fixture adımları var ancak Brain.memory yapılandırılmadı")
    applied = getattr(brain, "_brain_e2e_applied_memory_steps", None)
    if applied is None:
        applied = set()
        setattr(brain, "_brain_e2e_applied_memory_steps", applied)
    for step in steps:
        step_id = str(step.get("id") or f"{row['id']}:{step['command']}")
        if step_id in applied:
            continue
        command = step["command"].strip()
        _cmd, content = command.split(maxsplit=1)
        memory.add(content, kind="note", source="brain_e2e")
        applied.add(step_id)


def configure_evaluation_memory(brain: Any, items: Iterable[dict[str, Any]], temp_dir: str | Path):
    """Config'te bellek yoksa geçici SQLite bellek kur; dönen store bu çağırana aittir."""
    if not any(row.get("memory_setup") for row in items):
        return None
    if getattr(brain, "memory", None) is not None:
        return None
    from nyxzos.memory import MemoryStore

    config = getattr(brain, "config", {}) or {}
    configured_path = config.get("memory_db")
    path = configured_path or (Path(temp_dir) / "brain_e2e_memory.db")
    store = MemoryStore(path)
    brain.memory = store
    return store


def evaluate_items(brain: Any, items: Iterable[dict[str, Any]], tool_mode: str) -> dict[str, Any]:
    """Sahte veya gerçek Brain ile tek modda uçtan uca kayıtları değerlendir."""
    if tool_mode not in {"arac", "aracsiz"}:
        raise ValueError("evaluate_items tool_mode arac veya aracsiz olmalı")
    rows = list(items)
    original_mode = getattr(brain, "tool_mode", None)
    if original_mode is not None:
        brain.tool_mode = tool_mode
    routing_by_expert: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    answer_by_expert: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    route_correct = answer_correct = answer_total = 0
    system_answer_correct = system_answer_total = 0
    tool_answer_count = 0
    statuses: Counter[str] = Counter()
    unavailable_declined = [0, 0]
    unavailable_by_expert: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    subset_counts: dict[tuple[str, str], dict[str, Any]] = {}
    available_names = _available_display_names(brain)
    errors: list[dict[str, Any]] = []
    try:
        for row in rows:
            try:
                _apply_memory_setup(brain, row)
                result = brain.answer(row["question"])
                if not isinstance(result, dict):
                    raise TypeError("Brain.answer dict döndürmeli")
            except Exception as exc:  # hata kaydı rapora girsin, kalan sorular da çalışsın
                result = {"answer": "", "speaker": "", "status": None,
                          "evaluation_error": f"{type(exc).__name__}: {exc}"}
            tool_answer_count += int(result.get("answer_source") == "tool" or result.get("code_run") is not None)
            expected_expert = str(row["expected_expert"])
            requested_expert = row.get("requested_expert")
            target_expert = requested_expert or (expected_expert if expected_expert != "Nyx" else None)
            if target_expert:
                unavailable = target_expert not in available_names
                if unavailable:
                    unavailable_declined[1] += 1
                    unavailable_pair = unavailable_by_expert[str(target_expert)]
                    unavailable_pair[1] += 1
                    correctly_declined = result.get("speaker") == "Nyx" and result.get("status") == "henuz_egitilmedi"
                    unavailable_declined[0] += int(correctly_declined)
                    unavailable_pair[0] += int(correctly_declined)
                    routed = correctly_declined
                else:
                    routed = result.get("speaker") == target_expert
            else:
                unavailable = False
                routed = result.get("speaker") == expected_expert
            route_label = str(target_expert or expected_expert)
            pair = routing_by_expert[route_label]
            evaluation_subset = row.get("evaluation_subset")
            subset_key = (expected_expert, str(evaluation_subset)) if evaluation_subset else None
            if subset_key is not None:
                bucket = subset_counts.setdefault(subset_key, {"routing": [0, 0], "answer": [0, 0], "families": set()})
                bucket["routing"][1] += 1
                bucket["routing"][0] += int(routed)
                bucket["families"].add(str(row["family_id"]))
            pair[1] += 1
            pair[0] += int(routed)
            route_correct += int(routed)
            statuses[str(result.get("status") or "none")] += 1

            if unavailable and result.get("speaker") == "Nyx" and result.get("status") == "henuz_egitilmedi":
                answer_ok, detail = None, {"applicable": False, "reason": "eğitilmemiş uzman doğru biçimde reddedildi"}
            else:
                answer_ok, detail = _score_answer(result, row, tool_mode)
                system_ok, _system_detail = _score_answer(result, row, tool_mode, include_tool=True)
                if system_ok is not None:
                    system_answer_total += 1
                    system_answer_correct += int(system_ok)
            if answer_ok is not None:
                answer_total += 1
                answer_correct += int(answer_ok)
                apair = answer_by_expert[expected_expert]
                apair[1] += 1
                apair[0] += int(answer_ok)
                if subset_key is not None:
                    subset_counts[subset_key]["answer"][1] += 1
                    subset_counts[subset_key]["answer"][0] += int(answer_ok)
            if (not routed or answer_ok is False or "evaluation_error" in result) and len(errors) < 50:
                errors.append({"id": row["id"], "question": row["question"],
                               "expected_expert": expected_expert, "requested_expert": requested_expert, "speaker": result.get("speaker"),
                               "expected_answer": row["expected_answer"], "answer": result.get("answer"),
                               "answer_correct": answer_ok, "status": result.get("status"),
                               "answer_detail": detail, "error": result.get("evaluation_error")})
    finally:
        if original_mode is not None:
            brain.tool_mode = original_mode

    return {
        "tool_mode": tool_mode,
        "arac_kullanildi": tool_answer_count > 0,
        "tool_answer_count": tool_answer_count,
        "total": len(rows),
        "routing": _rate(route_correct, len(rows)),
        "answer_accuracy": _rate(answer_correct, answer_total),
        "answer_applicable": answer_total,
        "system_answer_accuracy": _rate(system_answer_correct, system_answer_total),
        "system_answer_applicable": system_answer_total,
        "status_distribution": dict(sorted(statuses.items())),
        "untrained_expert_correctly_declined": _rate(*unavailable_declined),
        "untrained_experts": {name: _rate(*counts) for name, counts in sorted(unavailable_by_expert.items())},
        "by_evaluation_subset": {
            expert: {
                subset: {"routing": _rate(*bucket["routing"]), "answer": _rate(*bucket["answer"]),
                         "family_ids": sorted(bucket["families"])}
                for (owner, subset), bucket in sorted(subset_counts.items()) if owner == expert
            }
            for expert in sorted({owner for owner, _subset in subset_counts})
        },
        "by_expert": {
            expert: {"routing": _rate(*routing_by_expert.get(expert, [0, 0])),
                     "answer": _rate(*answer_by_expert.get(expert, [0, 0]))}
            for expert in sorted(set(routing_by_expert) | set(answer_by_expert))
        },
        "sample_errors": errors,
    }


def evaluate_brain(brain: Any, items: list[dict[str, Any]], requested_mode: str) -> dict[str, Any]:
    if requested_mode not in TOOL_MODES:
        raise ValueError(f"tool_mode {requested_mode!r} geçersiz")
    return {mode: evaluate_items(brain, items, mode) for mode in TOOL_MODES[requested_mode]}


def write_report(report: dict[str, Any], out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path, md_path = out / "brain_e2e.json", out / "brain_e2e.md"
    payload = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    tmp = json_path.with_name(f".{json_path.name}.tmp.{os.getpid()}")
    tmp.write_text(payload, encoding="utf-8")
    os.replace(tmp, json_path)

    lines = ["# Brain uçtan uca değerlendirmesi", "", f"Veri: `{report['data']}` · kayıt: {report['dataset_size']}", ""]
    for mode, metrics in report["modes"].items():
        route = metrics["routing"]
        lines += [f"## {mode}", "", "| Ölçüm | Sonuç |", "|---|---:|",
                  f"| Yönlendirme | {route['correct']}/{route['total']} ({route['accuracy_pct']:.2f}%) |",
                  f"| Wilson %95 | {route['wilson_95_pct'][0]:.2f}–{route['wilson_95_pct'][1]:.2f}% |",
                  f"| Cevap doğruluğu | {metrics['answer_accuracy']['correct']}/{metrics['answer_accuracy']['total']} "
                  f"({(metrics['answer_accuracy']['accuracy_pct'] or 0):.2f}%) |",
                  f"| Durumlar | `{json.dumps(metrics['status_distribution'], ensure_ascii=False, sort_keys=True)}` |",
                  f"| Eğitilmemiş uzman doğru reddedildi | {metrics['untrained_expert_correctly_declined']['correct']}/{metrics['untrained_expert_correctly_declined']['total']} |", "",
                  "| Beklenen uzman | Yönlendirme | Cevap | Eğitilmemiş uzman doğru reddedildi |", "|---|---:|---:|---:|"]
        for expert, data in metrics["by_expert"].items():
            rr, ar = data["routing"], data["answer"]
            answer_txt = "—" if ar["total"] == 0 else f"{ar['correct']}/{ar['total']} ({ar['accuracy_pct']:.2f}%)"
            declined = metrics["untrained_experts"].get(expert)
            declined_txt = "—" if declined is None else f"{declined['correct']}/{declined['total']}"
            lines.append(f"| {expert} | {rr['correct']}/{rr['total']} ({rr['accuracy_pct']:.2f}%) | {answer_txt} | {declined_txt} |")
        if metrics.get("by_evaluation_subset"):
            lines += ["", "### Aile/işlem alt kümeleri", "",
                      "| Uzman | Alt küme | Kaynak aile kimlikleri | Yönlendirme | Cevap |",
                      "|---|---|---|---:|---:|"]
            for expert, subsets in metrics["by_evaluation_subset"].items():
                for subset, data in subsets.items():
                    rr, ar = data["routing"], data["answer"]
                    answer_txt = "—" if ar["total"] == 0 else f"{ar['correct']}/{ar['total']} ({ar['accuracy_pct']:.2f}%)"
                    lines.append(f"| {expert} | {subset} | `{', '.join(data['family_ids'])}` | "
                                 f"{rr['correct']}/{rr['total']} ({rr['accuracy_pct']:.2f}%) | {answer_txt} |")
        lines.append("")
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return json_path, md_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Brain uçtan uca değerlendirme setini çalıştır")
    parser.add_argument("--config", required=True, help="Brain YAML yapılandırma yolu")
    parser.add_argument("--data", required=True, help="Etiketli JSONL değerlendirme seti")
    parser.add_argument("--tool-mode", choices=tuple(TOOL_MODES), required=True,
                        help="arac, aracsiz veya ikisi")
    parser.add_argument("--out", required=True, help="JSON ve Markdown rapor dizini")
    args = parser.parse_args(argv)
    items = load_items(args.data)
    from nyxzos.orchestrator import Brain

    brain = Brain.from_config(args.config)
    temp_memory_dir = tempfile.TemporaryDirectory(prefix="nyxzos-brain-e2e-memory-")
    owned_memory = None
    try:
        owned_memory = configure_evaluation_memory(brain, items, temp_memory_dir.name)
        modes = evaluate_brain(brain, items, args.tool_mode)
        config = getattr(brain, "config", {})
        report = {"schema_version": 1, "config": str(args.config), "data": str(args.data),
                  "dataset_size": len(items), "languages": dict(sorted(Counter(x["language"] for x in items).items())),
                  "categories": dict(sorted(Counter(x["category"] for x in items).items())),
                  "configured_experts": sorted((config.get("experts") or {}).keys()), "modes": modes,
                  "arac_kullanildi": any(bool(metrics.get("arac_kullanildi")) for metrics in modes.values())}
        json_path, md_path = write_report(report, args.out)
    finally:
        memory = owned_memory or getattr(brain, "memory", None)
        if memory is not None and callable(getattr(memory, "close", None)):
            memory.close()
        temp_memory_dir.cleanup()
    print(json.dumps({"json": str(json_path), "markdown": str(md_path), "dataset_size": len(items)},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
