"""Deney raporlama yardımcısı (`docs/EXPERIMENTS.md` tek-satır tablo üretici).

Tarif (`mat_smoke`, `dil_sft_smoke`), büyüme (`growth.experiment`) ve değerlendirme
(`eval.run`, `eval.lm`, `eval.world`, `eval.v1_smoke`) JSON çıktılarını okuyup
`docs/EXPERIMENTS.md` tablosu biçiminde tek satır üretir ve YALNIZ stdout'a yazar
(dosyaya yazmaz — lider ekler):

    | # | Tarih | Deney | Komut | Süre | Sonuç [ÖLÇÜLDÜ, M5] | Yorum |

Kullanım:
    python -m nyxzos.eval.exp_report \\
      --id E5 --name "Urania mat_smoke" \\
      --cmd "python -m nyxzos.train.recipes mat_smoke --out runs/e5" \\
      --result runs/e5/results.json [--extra runs/e5_eval.json ...]
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from nyxzos.eval.suite import wilson_ci


# ---------------------------------------------------------------------- Türkçe Biçimlendirme Yardımcıları
def _tr_num(val: float, decimals: int = 1, *, trim_zero: bool = True) -> str:
    s = f"{float(val):.{decimals}f}"
    if trim_zero and "." in s:
        s = s.rstrip("0").rstrip(".")
    return s.replace(".", ",")


def _tr_int(val: int) -> str:
    return f"{int(val):,}".replace(",", ".")


def format_duration(seconds: float | None) -> str:
    if seconds is None or not math.isfinite(float(seconds)) or float(seconds) < 0.0:
        return "—"
    sec = float(seconds)
    if sec < 10.0 and sec != int(sec):
        return f"{_tr_num(sec, 2)} sn"
    return f"{_tr_int(int(round(sec)))} sn"


def format_params(n_params: int | float | None) -> str | None:
    if n_params is None:
        return None
    n = float(n_params)
    if not math.isfinite(n) or n <= 0:
        return None
    if n >= 1e9:
        return f"{_tr_num(n / 1e9, 2)}B"
    if n >= 1e5:
        return f"{_tr_num(n / 1e6, 2)}M"
    if n >= 1e3:
        return f"{_tr_num(n / 1e3, 1)}K"
    return _tr_int(int(round(n)))


def _fmt_rate_wilson(
    correct: int,
    total: int,
    *,
    accuracy_pct: float | None = None,
    wilson_95_pct: Sequence[float] | None = None,
    show_fraction: bool = True,
) -> str:
    pct = (100.0 * correct / total) if (accuracy_pct is None and total > 0) else float(accuracy_pct or 0.0)
    if wilson_95_pct is not None and len(wilson_95_pct) == 2:
        lo, hi = float(wilson_95_pct[0]), float(wilson_95_pct[1])
    else:
        lo_r, hi_r = wilson_ci(int(correct), int(total))
        lo, hi = lo_r * 100.0, hi_r * 100.0
    ci_str = f"[{_tr_num(lo, 1)}–{_tr_num(hi, 1)}]"
    pct_str = f"**%{_tr_num(pct, 1)}**"
    if show_fraction:
        return f"**{int(correct)}/{int(total)} = %{_tr_num(pct, 1)}** {ci_str}"
    return f"{pct_str} {ci_str}"


def _escape_md_cell(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip().replace("|", "\\|")


# ---------------------------------------------------------------------- JSON Tür Algılama ve Özet Çıkarma
def _extract_duration(data: Mapping[str, Any]) -> float | None:
    for key in ("toplam_saniye", "wall_seconds", "total_sec", "elapsed_s", "duration_s"):
        v = data.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
            return float(v)
    runs = data.get("runs")
    if isinstance(runs, Mapping):
        total = 0.0
        found = False
        for r in runs.values():
            if not isinstance(r, Mapping):
                continue
            for k in ("train_saniye", "eval_saniye", "pre_saniye", "sft_saniye"):
                v = r.get(k)
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    total += float(v)
                    found = True
        if found:
            return total
    steps = data.get("steps")
    if isinstance(steps, list):
        vals = [float(s["elapsed_s"]) for s in steps if isinstance(s, Mapping) and isinstance(s.get("elapsed_s"), (int, float))]
        if vals:
            return sum(vals)
    return None


def _extract_param_summary(data: Mapping[str, Any]) -> str | None:
    # 1) growth.experiment (small / big)
    cfgs = data.get("configs")
    if isinstance(cfgs, Mapping):
        sm = cfgs.get("small") if isinstance(cfgs.get("small"), Mapping) else None
        bg = cfgs.get("big") if isinstance(cfgs.get("big"), Mapping) else None
        if sm and bg and sm.get("params") and bg.get("params"):
            ps = format_params(sm["params"])
            pb = format_params(bg["params"])
            if ps and pb:
                return f"{ps}→{pb} param"

    # 2) mat_smoke / dil_sft_smoke runs
    runs = data.get("runs")
    if isinstance(runs, Mapping):
        p_vals: list[str] = []
        for r in runs.values():
            if isinstance(r, Mapping) and r.get("params"):
                fp = format_params(r["params"])
                if fp and fp not in p_vals:
                    p_vals.append(fp)
        if p_vals:
            return f"{'/'.join(p_vals)} param"

    # 3) Üst düzey params / n_params
    for key in ("params", "n_params", "param_count"):
        fp = format_params(data.get(key))
        if fp:
            return f"{fp} param"

    return None


def _summarize_mat_smoke(data: Mapping[str, Any]) -> list[str]:
    parts: list[str] = []
    runs = data.get("runs") or {}
    multi = len(runs) > 1
    for kind, r in runs.items():
        if not isinstance(r, Mapping):
            continue
        prefix = f"{kind}: " if multi else ""
        ar = r.get("aracsiz")
        if isinstance(ar, Mapping) and ar.get("total"):
            parts.append(
                f"{prefix}Val: "
                + _fmt_rate_wilson(
                    int(ar["correct"]),
                    int(ar["total"]),
                    accuracy_pct=ar.get("accuracy_pct"),
                    wilson_95_pct=ar.get("wilson_95_pct"),
                )
            )
        ayrik = r.get("ayrik")
        if isinstance(ayrik, Mapping) and ayrik:
            def _sort_key(k: str) -> tuple[int, str]:
                m = re.match(r"^d(\d+)$", str(k))
                return (int(m.group(1)), str(k)) if m else (999, str(k))

            sub_parts: list[str] = []
            for dk in sorted(ayrik.keys(), key=_sort_key):
                dv = ayrik[dk]
                if not isinstance(dv, Mapping) or not dv.get("total"):
                    continue
                lbl = f"{dk[1:]} basamak" if re.match(r"^d\d+$", str(dk)) else str(dk)
                sub_parts.append(
                    f"{lbl} "
                    + _fmt_rate_wilson(
                        int(dv["correct"]),
                        int(dv["total"]),
                        accuracy_pct=dv.get("accuracy_pct"),
                        wilson_95_pct=dv.get("wilson_95_pct"),
                        show_fraction=False,
                    )
                )
            if sub_parts:
                parts.append(f"{prefix}Ayrık: " + " · ".join(sub_parts))
    return parts


def _summarize_dil_sft_smoke(data: Mapping[str, Any]) -> list[str]:
    parts: list[str] = []
    runs = data.get("runs") or {}
    multi = len(runs) > 1
    for kind, r in runs.items():
        if not isinstance(r, Mapping):
            continue
        prefix = f"{kind}: " if multi else ""
        bits: list[str] = []
        if isinstance(r.get("sft_val_loss"), (int, float)):
            bits.append(f"sft val={_tr_num(r['sft_val_loss'], 3)}")
        elif isinstance(r.get("pre_val_loss"), (int, float)):
            bits.append(f"pre val={_tr_num(r['pre_val_loss'], 3)}")
        rt = r.get("rol_taklidi")
        if isinstance(rt, Mapping) and rt.get("n"):
            bits.append(
                "rol taklidi "
                + _fmt_rate_wilson(
                    int(rt.get("rol_taklidi", 0)),
                    int(rt["n"]),
                    accuracy_pct=rt.get("oran_pct"),
                    wilson_95_pct=rt.get("wilson_95_pct"),
                )
            )
        if bits:
            parts.append(prefix + ", ".join(bits))
    return parts


def _summarize_growth(data: Mapping[str, Any]) -> list[str]:
    summ = data.get("summary")
    if not isinstance(summ, Mapping):
        return []
    arm_labels = (("K-kucuk", "K-küçük"), ("K-buyuk", "K-büyük"), ("buyuyen", "büyüyen"))
    arm_bits: list[str] = []
    for key, label in arm_labels:
        row = summ.get(key)
        if isinstance(row, Mapping) and isinstance(row.get("mean"), (int, float)):
            mean_s = _tr_num(row["mean"], 4, trim_zero=False)
            std_v = row.get("std")
            if isinstance(std_v, (int, float)) and len(row.get("per_seed") or ()) > 1:
                std_s = _tr_num(std_v, 4, trim_zero=False)
                arm_bits.append(f"{label} **{mean_s} ± {std_s}**")
            else:
                arm_bits.append(f"{label} **{mean_s}**")

    out: list[str] = []
    if arm_bits:
        out.append("Son val kaybı (nat): " + " · ".join(arm_bits))

    # Büyüme anı maks |Δlogit| kontrolü (seeds içinde kayıtlıysa)
    seeds = data.get("seeds")
    if isinstance(seeds, Mapping) and seeds:
        diffs: list[float] = []
        for s_obj in seeds.values():
            if not isinstance(s_obj, Mapping):
                continue
            buy = s_obj.get("buyuyen")
            if isinstance(buy, Mapping):
                for dk in ("max_abs_diff", "growth_max_diff", "delta_logit_max"):
                    if isinstance(buy.get(dk), (int, float)):
                        diffs.append(float(buy[dk]))
                        break
        if diffs:
            mx = max(diffs)
            mx_s = "0" if mx == 0.0 else f"{mx:.2e}"
            out.append(f"büyüme maks|Δlogit| = {mx_s} ({len(seeds)} tohum)")
    return out


def _summarize_eval_run(data: Mapping[str, Any], label_hint: str | None = None) -> list[str]:
    parts: list[str] = []
    math_blk = data.get("math")
    if isinstance(math_blk, Mapping):
        for mode, m in math_blk.items():
            if not isinstance(m, Mapping) or not m.get("total"):
                continue
            tag = f"{label_hint} ({mode})" if label_hint else f"mat[{mode}]"
            parts.append(
                f"{tag}: "
                + _fmt_rate_wilson(
                    int(m["correct"]),
                    int(m["total"]),
                    accuracy_pct=m.get("accuracy_pct"),
                    wilson_95_pct=m.get("wilson_95_pct"),
                )
            )
    routing = data.get("routing")
    if isinstance(routing, Mapping) and routing.get("total"):
        parts.append(
            "routing: "
            + _fmt_rate_wilson(
                int(routing["correct"]),
                int(routing["total"]),
                accuracy_pct=routing.get("accuracy_pct"),
                wilson_95_pct=routing.get("wilson_95_pct"),
            )
        )
    mem_ev = data.get("memory_eval")
    if isinstance(mem_ev, Mapping):
        wm = mem_ev.get("with_memory")
        wo = mem_ev.get("without_memory")
        k = mem_ev.get("k", 3)
        if isinstance(wm, Mapping) and wm.get("total"):
            s_mem = f"bellek hit@{k}: " + _fmt_rate_wilson(
                int(wm["hits"]),
                int(wm["total"]),
                accuracy_pct=wm.get("hit_at_k_pct"),
                wilson_95_pct=wm.get("wilson_95_pct"),
            )
            if isinstance(wo, Mapping) and wo.get("total"):
                s_mem += f" (belleksiz %{_tr_num(wo.get('hit_at_k_pct', 0.0), 1)})"
            parts.append(s_mem)
    forg = data.get("forgetting")
    if isinstance(forg, Mapping) and forg.get("decision"):
        wd = forg.get("worst_drop")
        wd_s = f", maks düşüş {_tr_num(wd, 2)} puan" if isinstance(wd, (int, float)) else ""
        parts.append(f"unutma={forg['decision']}{wd_s}")
    return parts


def _summarize_eval_lm(data: Mapping[str, Any]) -> list[str]:
    lm = data.get("language_model")
    if not isinstance(lm, Mapping):
        return []
    bits: list[str] = []
    if isinstance(lm.get("mean_nll_nats_per_token"), (int, float)):
        bits.append(f"NLL **{_tr_num(lm['mean_nll_nats_per_token'], 4, trim_zero=False)}** nat/tok")
    if isinstance(lm.get("perplexity"), (int, float)):
        bits.append(f"ppl **{_tr_num(lm['perplexity'], 2)}**")
    if isinstance(lm.get("bits_per_byte"), (int, float)):
        bits.append(f"bpb {_tr_num(lm['bits_per_byte'], 3)}")
    gen = data.get("generation")
    if isinstance(gen, Mapping):
        if isinstance(gen.get("distinct_2_temperature_0_8"), (int, float)):
            bits.append(f"distinct-2={_tr_num(gen['distinct_2_temperature_0_8'], 3)}")
        ri = gen.get("role_imitation")
        if isinstance(ri, Mapping) and isinstance(ri.get("0.0"), Mapping) and ri["0.0"].get("total"):
            r0 = ri["0.0"]
            bits.append(
                "rol taklidi(t=0) " + _fmt_rate_wilson(int(r0["count"]), int(r0["total"]), show_fraction=True)
            )
    return [" · ".join(bits)] if bits else []


def _summarize_world_eval(data: Mapping[str, Any]) -> list[str]:
    ro = data.get("rollout")
    if not isinstance(ro, Mapping):
        return []
    ov = ro.get("overall")
    parts: list[str] = []
    if isinstance(ov, Mapping):
        h_bits: list[str] = []
        for h in ("1", "5", "20"):
            row = ov.get(h)
            if isinstance(row, Mapping) and row.get("pos_rmse_m") is not None:
                h_bits.append(
                    f"{h}-adım pos={_tr_num(row['pos_rmse_m'], 4)}m / vel={_tr_num(row['vel_rmse_m_s'], 4)}m/s"
                )
        if h_bits:
            parts.append("Açık-çevrim: " + " · ".join(h_bits))
    ev = (data.get("energy_violation") or {}).get("overall")
    if isinstance(ev, Mapping) and ev.get("checked_steps"):
        parts.append(
            "enerji ihlali "
            + _fmt_rate_wilson(int(ev["violations"]), int(ev["checked_steps"]))
        )
    surp = data.get("surprise")
    if isinstance(surp, Mapping) and surp.get("f1") is not None:
        parts.append(
            f"şaşırma P={_tr_num(surp['precision'], 3)} / R={_tr_num(surp['recall'], 3)} / F1={_tr_num(surp['f1'], 3)}"
        )
    return parts


def _summarize_v1_smoke(data: Mapping[str, Any]) -> list[str]:
    steps = data.get("steps")
    if not isinstance(steps, list):
        return []
    total = len(steps)
    ok_cnt = sum(1 for s in steps if isinstance(s, Mapping) and s.get("ok") is True)
    return [f"v1_smoke: " + _fmt_rate_wilson(ok_cnt, total)]


def summarize_result_dict(data: Mapping[str, Any], *, label_hint: str | None = None) -> list[str]:
    """Tek bir deney/değerlendirme JSON sözlüğünden kısa Türkçe sonuç parçaları çıkarır."""
    recipe = str(data.get("recipe") or "")
    if recipe == "mat_smoke":
        return _summarize_mat_smoke(data)
    if recipe == "dil_sft_smoke":
        return _summarize_dil_sft_smoke(data)
    if isinstance(data.get("summary"), Mapping) and any(
        k in data["summary"] for k in ("K-kucuk", "K-buyuk", "buyuyen")
    ):
        return _summarize_growth(data)
    if isinstance(data.get("runs"), Mapping):
        # recipe anahtarı eksik olsa da mat_smoke / dil_sft_smoke tanı
        sample = next((v for v in data["runs"].values() if isinstance(v, Mapping)), {})
        if "aracsiz" in sample:
            return _summarize_mat_smoke(data)
        if "rol_taklidi" in sample:
            return _summarize_dil_sft_smoke(data)
    if any(k in data for k in ("math", "routing", "memory_eval", "forgetting")):
        return _summarize_eval_run(data, label_hint=label_hint)
    if "language_model" in data:
        return _summarize_eval_lm(data)
    if data.get("protocol") == "open_loop_fixed_actions" and "rollout" in data:
        return _summarize_world_eval(data)
    if isinstance(data.get("steps"), list) and "all_ok" in data:
        return _summarize_v1_smoke(data)

    # Doğrudan run_math_eval sözlüğü veya genel correct/total
    if isinstance(data.get("correct"), int) and isinstance(data.get("total"), int) and data["total"] > 0:
        tag = f"{label_hint}: " if label_hint else ""
        return [
            tag
            + _fmt_rate_wilson(
                int(data["correct"]),
                int(data["total"]),
                accuracy_pct=data.get("accuracy_pct"),
                wilson_95_pct=data.get("wilson_95_pct"),
            )
        ]
    return []


def _load_json_dict(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Sonuç dosyası bulunamadı: {p}")
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Geçersiz JSON ({p}): {exc}") from exc
    if not isinstance(obj, dict):
        raise ValueError(f"JSON kökü nesne (dict) olmalı: {p}")
    return obj


def build_experiment_row(
    *,
    exp_id: str,
    name: str,
    cmd: str,
    result_path: str | Path,
    extra_paths: Sequence[str | Path] = (),
    date_str: str | None = None,
) -> str:
    """`docs/EXPERIMENTS.md` tablosu biçiminde tek Markdown satırı üretir (dosyaya YAZMAZ)."""
    primary = _load_json_dict(result_path)
    extras = [(Path(ep), _load_json_dict(ep)) for ep in extra_paths]

    date_val = date_str or datetime.date.today().isoformat()

    # Süre: önce ana sonuçtan, yoksa ek dosyalardan ilk bulunan
    duration_s = _extract_duration(primary)
    if duration_s is None:
        for _, ex in extras:
            duration_s = _extract_duration(ex)
            if duration_s is not None:
                break
    duration_str = format_duration(duration_s)

    # Parametre sayısı: --name içinde zaten belirtilmediyse Deney sütununa ekle
    param_str = _extract_param_summary(primary)
    if param_str is None:
        for _, ex in extras:
            param_str = _extract_param_summary(ex)
            if param_str is not None:
                break

    deney_text = name.strip()
    if param_str and not re.search(r"\bparam\b|\d[.,]\d+[MBK]\b", deney_text, re.IGNORECASE):
        deney_text = f"{deney_text}, {param_str}"

    # Sonuç sütunu: ana sonuç + ek dosyalar
    result_parts = summarize_result_dict(primary)
    for ep, ex in extras:
        ex_parts = summarize_result_dict(ex, label_hint=ep.stem)
        result_parts.extend(ex_parts)
    result_text = "; ".join(result_parts) if result_parts else "—"

    cmd_clean = _escape_md_cell(cmd).replace("`", "'")
    cells = [
        _escape_md_cell(exp_id),
        _escape_md_cell(date_val),
        _escape_md_cell(deney_text),
        f"`{cmd_clean}`",
        _escape_md_cell(duration_str),
        _escape_md_cell(result_text),
        "—",
    ]
    return "| " + " | ".join(cells) + " |"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="NYXZOS deney raporlama yardımcısı (docs/EXPERIMENTS.md tek satır üretir; dosyaya YAZMAZ)"
    )
    parser.add_argument("--id", dest="exp_id", required=True, help="Deney kimliği (ör. E5)")
    parser.add_argument("--name", required=True, help="Deney kısa açıklaması")
    parser.add_argument("--cmd", required=True, help="Çalıştırılan tam komut")
    parser.add_argument(
        "--result",
        required=True,
        help="Ana JSON çıktı dosyası (results.json, ozet.json, eval_report.json, ...)",
    )
    parser.add_argument(
        "--extra",
        nargs="+",
        default=[],
        help="İsteğe bağlı ek JSON değerlendirme dosyaları",
    )
    parser.add_argument("--date", default=None, help="İsteğe bağlı tarih YYYY-MM-DD (varsayılan: bugün)")
    args = parser.parse_args(argv)

    try:
        row = build_experiment_row(
            exp_id=args.exp_id,
            name=args.name,
            cmd=args.cmd,
            result_path=args.result,
            extra_paths=args.extra,
            date_str=args.date,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Hata: {exc}", file=sys.stderr)
        return 2

    print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
