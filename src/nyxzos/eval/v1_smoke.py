"""v1.0 tek-komut uçtan uca duman orkestratörü: `python -m nyxzos.eval.v1_smoke --out runs/v1 [--quick]`.

Sırayla 8 alt-süreç adımını çalıştırır, her adımın süresini, çıkış kodunu ve ana metriklerini
`<out>/ozet.json` ve `<out>/ozet.md` (Türkçe) dosyalarına atomik olarak yazar:
  1) BPE tokenizer eğitimi + ölçümü (`tiny_corpus.txt`)
  2) `nyxzos.data.prepare` → shard
  3) Duman eğitimi + `SIGKILL` kesinti + `resume`
  4) `cli.generate` + `cli.chat --once`
  5) `train.recipes mat_smoke` (adım sayısı parametreli)
  6) `eval.run --brain` (araçsız + araçlı + yönlendirme + bellek getirme)
  7) `growth.experiment` (mini eşit-FLOP) + `growth.diagnose`
  8) Bellek + merak ile `Brain --once`

Toplam süre tavanı parametrelidir (varsayılan 15 dk). Bir adım çökerse veya zaman aşımına
uğrarsa hata kaydedilir ve kalan adımlarla devam edilir.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import yaml

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CORPUS = ROOT / "tests" / "fixtures" / "tiny_corpus.txt"
DEFAULT_ROUTING_FIXTURE = ROOT / "tests" / "orchestrator" / "fixtures" / "routing.jsonl"
DEFAULT_FACTS_FIXTURE = ROOT / "tests" / "eval" / "fixtures" / "facts.jsonl"


@dataclass
class SubprocessOutcome:
    cmd: list[str]
    returncode: int | None
    elapsed_sec: float
    stdout: str = ""
    stderr: str = ""
    timed_out: bool = False


@dataclass
class V1SmokeConfig:
    out_dir: Path
    quick: bool = False
    max_minutes: float = 15.0
    device: str = "auto"
    corpus: Path = DEFAULT_CORPUS
    routing_fixture: Path = DEFAULT_ROUTING_FIXTURE
    facts_fixture: Path = DEFAULT_FACTS_FIXTURE
    python_exe: str = sys.executable
    bpe_vocab: int = 512
    smoke_steps: int = 120
    smoke_seq_len: int = 128
    smoke_batch: int = 16
    smoke_d_model: int = 192
    smoke_n_layers: int = 6
    smoke_n_heads: int = 6
    smoke_d_ff: int = 512
    mat_steps: int = 300
    mat_tok: str = "bpe"
    mat_batch: int = 64
    mat_seq_len: int = 64
    mat_n_per_stage: int = 20000
    mat_val_limit: int | None = None
    eval_math_count: int = 20
    growth_seeds: int = 1
    growth_big_steps: int = 120
    growth_batch: int = 16
    growth_seq_len: int = 128
    growth_eval_points: int = 6
    max_new_tokens: int = 24
    extra_env: dict[str, str] = field(default_factory=dict)

    @classmethod
    def for_quick(cls, out_dir: Path, **overrides: Any) -> V1SmokeConfig:
        base: dict[str, Any] = {
            "out_dir": Path(out_dir),
            "quick": True,
            "max_minutes": 3.0,
            "device": "cpu",
            "bpe_vocab": 320,
            "smoke_steps": 40,
            "smoke_seq_len": 32,
            "smoke_batch": 4,
            "smoke_d_model": 32,
            "smoke_n_layers": 2,
            "smoke_n_heads": 2,
            "smoke_d_ff": 64,
            "mat_steps": 4,
            "mat_tok": "byte",
            "mat_batch": 4,
            "mat_seq_len": 64,
            "mat_n_per_stage": 120,
            "mat_val_limit": 4,
            "eval_math_count": 4,
            "growth_seeds": 1,
            "growth_big_steps": 4,
            "growth_batch": 4,
            "growth_seq_len": 32,
            "growth_eval_points": 2,
            "max_new_tokens": 8,
        }
        base.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**base)


CommandRunner = Callable[[list[str], float, dict[str, str] | None], SubprocessOutcome]
SigkillRunner = Callable[[list[str], Path, str, float, dict[str, str] | None], dict[str, Any]]


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _tail(text: str, limit: int = 400) -> str:
    s = text.strip()
    return s[-limit:] if len(s) > limit else s


def _safe_preview(text: str, limit: int = 60) -> str:
    """Markdown tablosu için güvenli, tek satırlı, bozuk bayt içermeyen önizleme."""
    cleaned = "".join(ch if (ch.isprintable() and ch != "\ufffd") else " " for ch in text)
    compact = " ".join(cleaned.split())
    if not compact:
        return "(ham bayt/boş)"
    return compact[:limit]


def _parse_last_json(stdout: str) -> dict[str, Any] | None:
    s = stdout.strip()
    if not s:
        return None
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except ValueError:
        pass
    # Son satır veya son JSON bloğunu dene
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.startswith("{") and ln.endswith("}"):
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict):
                    return obj
            except ValueError:
                continue
    brace = s.rfind("\n{")
    if brace != -1:
        try:
            obj = json.loads(s[brace + 1 :])
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    return None


def _build_subprocess_env(env: dict[str, str] | None = None) -> dict[str, str]:
    merged_env = os.environ.copy()
    src_dir = str(ROOT / "src")
    cur_pp = merged_env.get("PYTHONPATH", "")
    parts = [p for p in cur_pp.split(os.pathsep) if p]
    if src_dir not in parts:
        merged_env["PYTHONPATH"] = os.pathsep.join([src_dir, *parts])
    if env:
        merged_env.update(env)
    return merged_env


def _default_run_cmd(
    cmd: list[str],
    timeout_sec: float,
    env: dict[str, str] | None = None,
) -> SubprocessOutcome:
    t0 = time.perf_counter()
    merged_env = _build_subprocess_env(env)
    try:
        cp = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=max(0.1, timeout_sec),
            cwd=str(ROOT),
            env=merged_env,
        )
        return SubprocessOutcome(
            cmd=cmd,
            returncode=int(cp.returncode),
            elapsed_sec=round(time.perf_counter() - t0, 3),
            stdout=cp.stdout,
            stderr=cp.stderr,
            timed_out=False,
        )
    except subprocess.TimeoutExpired as exc:
        out_s = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err_s = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        return SubprocessOutcome(
            cmd=cmd,
            returncode=None,
            elapsed_sec=round(time.perf_counter() - t0, 3),
            stdout=out_s,
            stderr=err_s,
            timed_out=True,
        )


def _default_sigkill_interrupt(
    cmd: list[str],
    run_dir: Path,
    final_gen: str,
    timeout_sec: float,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Eğitim alt sürecini başlatır, ilk checkpoint oluştuğunda SIGKILL ile keser."""
    t0 = time.perf_counter()
    merged_env = _build_subprocess_env(env)
    latest_file = run_dir / "LATEST"
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=str(ROOT),
        env=merged_env,
    )
    killed = False
    killed_at_gen: str | None = None
    timed_out = False
    deadline = time.monotonic() + max(0.5, timeout_sec)
    try:
        while proc.poll() is None:
            if latest_file.is_file():
                cur = latest_file.read_text(encoding="utf-8").strip()
                if cur and cur != final_gen and (run_dir / cur / "COMPLETE").is_file():
                    killed_at_gen = cur
                    if hasattr(signal, "SIGKILL"):
                        proc.send_signal(signal.SIGKILL)
                    else:
                        proc.kill()
                    killed = True
                    break
            if time.monotonic() >= deadline:
                timed_out = True
                proc.kill()
                break
            time.sleep(0.01)
        stdout, stderr = proc.communicate(timeout=10.0)
    except Exception:
        proc.kill()
        stdout, stderr = proc.communicate()
    if not killed_at_gen and latest_file.is_file():
        killed_at_gen = latest_file.read_text(encoding="utf-8").strip() or None
    return {
        "cmd": cmd,
        "killed": killed,
        "killed_at_gen": killed_at_gen,
        "returncode": proc.returncode,
        "timed_out": timed_out,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "stdout_tail": _tail(stdout),
        "stderr_tail": _tail(stderr),
    }


def _write_smoke_configs(cfg: V1SmokeConfig, cfg_dir: Path) -> tuple[Path, Path, str]:
    cfg_dir.mkdir(parents=True, exist_ok=True)
    model_yaml = cfg_dir / "smoke_model.yaml"
    train_yaml = cfg_dir / "smoke_train.yaml"

    model_dict = {
        "vocab_size": 0,  # shard/tokenizer'dan otomatik alınır
        "d_model": cfg.smoke_d_model,
        "n_layers": cfg.smoke_n_layers,
        "n_heads": cfg.smoke_n_heads,
        "d_ff": cfg.smoke_d_ff,
        "max_seq_len": max(cfg.smoke_seq_len, 64),
    }
    ckpt_every = max(2, cfg.smoke_steps // 4)
    if ckpt_every >= cfg.smoke_steps and cfg.smoke_steps > 1:
        ckpt_every = max(1, cfg.smoke_steps // 2)
    train_dict = {
        "seq_len": cfg.smoke_seq_len,
        "micro_batch": cfg.smoke_batch,
        "grad_accum": 1,
        "total_steps": cfg.smoke_steps,
        "peak_lr": 1.0e-3,
        "warmup_frac": 0.1,
        "decay_frac": 0.2,
        "eval_every": ckpt_every,
        "eval_batches": 2,
        "ckpt_every": ckpt_every,
        "keep_last": 3,
        "log_every": max(1, ckpt_every // 2),
        "seed": 42,
    }
    model_yaml.write_text(yaml.safe_dump(model_dict, sort_keys=False), encoding="utf-8")
    train_yaml.write_text(yaml.safe_dump(train_dict, sort_keys=False), encoding="utf-8")
    final_gen = f"gen-{cfg.smoke_steps:08d}"
    return model_yaml, train_yaml, final_gen


def _write_eval_math_jsonl(path: Path, count: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[str] = []
    for i in range(max(1, count)):
        a = 3 + (i * 7) % 41
        b = 2 + (i * 5) % 37
        rows.append(
            json.dumps(
                {
                    "question": f"{a} + {b} kaç eder?",
                    "answer": str(a + b),
                    "unit": None,
                    "family_id": "v1_smoke:add",
                },
                ensure_ascii=False,
            )
        )
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return path


def _run_brain_curiosity_probe(
    dil_run: Path,
    mat_run: Path,
    memory_db: Path,
    *,
    device: str = "cpu",
    max_new_tokens: int = 8,
) -> dict[str, Any]:
    """Adım 8 alt süreç sondası: gerçek eğitilmiş model + MemoryStore + CuriosityQueue ile Brain."""
    from nyxzos.cli.chat import make_expert_callable
    from nyxzos.cli.common import load_run
    from nyxzos.curiosity import CuriosityQueue, validate_log_entry
    from nyxzos.eval.math_verify import verify
    from nyxzos.memory import MemoryStore
    from nyxzos.orchestrator import Brain

    dil_loaded = load_run(dil_run, device=device)
    same = dil_run.resolve() == mat_run.resolve()
    mat_loaded = dil_loaded if same else load_run(mat_run, device=device)

    experts = {
        "dil": make_expert_callable(dil_loaded, max_new_tokens=max_new_tokens, temperature=0.0, top_k=None, seed=0),
        "mat": make_expert_callable(mat_loaded, max_new_tokens=max_new_tokens, temperature=0.0, top_k=None, seed=1),
    }

    with MemoryStore(memory_db) as mem:
        curiosity = CuriosityQueue(budget_steps=5, max_attempts=3)
        brain = Brain(experts=experts, verifier=verify, tool_mode="aracsiz", memory=mem, curiosity=curiosity)

        res_mem = brain.answer("Türkiye'nin başkenti neresidir?")
        mem_hits = res_mem.get("memory") or []

        res_cur = brain.answer("Python kodu yaz")
        cur_info = res_cur.get("curiosity")
        log_valid = False
        log_id: str | None = None
        if isinstance(cur_info, dict) and cur_info.get("id"):
            entry = curiosity.log_entry(cur_info["id"])
            validate_log_entry(entry)
            log_valid = True
            log_id = str(entry["research_id"])

    return {
        "memory_hits_count": len(mem_hits),
        "memory_top_score": mem_hits[0]["score"] if mem_hits else 0.0,
        "memory_answer_preview": str(res_mem.get("answer", ""))[:80],
        "curiosity_triggered": bool(cur_info),
        "curiosity_reason": cur_info.get("reason") if isinstance(cur_info, dict) else None,
        "curiosity_log_id": log_id,
        "curiosity_log_valid": log_valid,
        "curiosity_answer": str(res_cur.get("answer", ""))[:80],
    }


def _budget_left(deadline: float) -> float:
    return deadline - time.monotonic()


def _record_step(
    steps: list[dict[str, Any]],
    *,
    index: int,
    name: str,
    title: str,
    status: str,
    returncode: int | None,
    elapsed_sec: float,
    commands: list[list[str]],
    metrics: dict[str, Any] | None = None,
    error: str | None = None,
    stdout_tail: str = "",
    stderr_tail: str = "",
) -> dict[str, Any]:
    rec = {
        "index": index,
        "name": name,
        "title": title,
        "status": status,
        "returncode": returncode,
        "elapsed_sec": round(elapsed_sec, 3),
        "commands": commands,
        "metrics": metrics or {},
        "error": error,
        "stdout_tail": stdout_tail,
        "stderr_tail": stderr_tail,
    }
    steps.append(rec)
    return rec


def _format_metrics_short(metrics: dict[str, Any]) -> str:
    if not metrics:
        return "—"
    parts: list[str] = []
    for k, v in metrics.items():
        if isinstance(v, float):
            parts.append(f"{k}={v:.3f}")
        elif isinstance(v, (dict, list)):
            s = json.dumps(v, ensure_ascii=False)
            parts.append(f"{k}={s[:60]}")
        else:
            parts.append(f"{k}={v}")
        if len(parts) >= 4:
            break
    return ", ".join(parts)


def render_markdown(summary: dict[str, Any]) -> str:
    """Özet sözlüğünü Türkçe Markdown raporuna (`ozet.md`) çevirir."""
    label = summary["label"]
    tot = summary["totals"]
    lines = [
        "# NYXZOS v1.0 Uçtan Uca Duman Raporu",
        "",
        f"- Etiket: **{label}**",
        f"- Tarih (UTC): `{summary['created_at']}`",
        f"- Mod: `{'quick' if summary['config']['quick'] else 'tam'}` · Cihaz isteği: `{summary['config']['device']}` · "
        f"Makine: `{summary['machine']}`",
        f"- Toplam süre: **{summary['total_elapsed_sec']:.2f} sn** / tavan {summary['budget_sec']:.0f} sn",
        f"- Adım özeti: **{tot['ok']}/{tot['total']}** başarılı · {tot['failed']} başarısız · "
        f"{tot['timeout']} zaman aşımı · {tot['skipped_budget']} süre-tavanı atlandı",
        "",
        "## Adımlar",
        "",
        "| # | Adım | Durum | Çıkış | Süre (sn) | Ana Metrikler |",
        "|---:|---|---|---:|---:|---|",
    ]
    for st in summary["steps"]:
        rc_s = "—" if st["returncode"] is None else str(st["returncode"])
        m_s = _format_metrics_short(st["metrics"]).replace("|", "\\|")
        lines.append(
            f"| {st['index']} | {st['title']} (`{st['name']}`) | {st['status']} | {rc_s} | "
            f"{st['elapsed_sec']:.2f} | {m_s} |"
        )

    lines.extend(["", "## Adım Ayrıntıları", ""])
    for st in summary["steps"]:
        lines.append(f"### {st['index']}. {st['title']} (`{st['name']}`)")
        lines.append(f"- Durum: `{st['status']}` · Çıkış kodu: `{st['returncode']}` · Süre: `{st['elapsed_sec']:.2f} sn`")
        if st["metrics"]:
            lines.append(f"- Metrikler: `{json.dumps(st['metrics'], ensure_ascii=False)}`")
        if st["error"]:
            lines.append(f"- Hata: `{st['error']}`")
        if st["stderr_tail"] and st["status"] != "ok":
            lines.append(f"- stderr (son): `{st['stderr_tail'][-240:]}`")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _write_reports(out_dir: Path, summary: dict[str, Any]) -> None:
    _atomic_write_text(out_dir / "ozet.json", json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    _atomic_write_text(out_dir / "ozet.md", render_markdown(summary))


def run_v1_smoke(
    cfg: V1SmokeConfig,
    *,
    runner: CommandRunner = _default_run_cmd,
    sigkill_runner: SigkillRunner = _default_sigkill_interrupt,
) -> dict[str, Any]:
    """8 adımlı v1.0 uçtan uca duman akışını çalıştırır; `<out>/ozet.json` ve `ozet.md` yazar."""
    out_dir = Path(cfg.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    corpus_path = Path(cfg.corpus).resolve()
    routing_path = Path(cfg.routing_fixture).resolve()
    facts_path = Path(cfg.facts_fixture).resolve()

    budget_sec = max(0.0, float(cfg.max_minutes) * 60.0)
    t_start = time.monotonic()
    deadline = t_start + budget_sec
    py = cfg.python_exe
    env = cfg.extra_env or None

    tok_dir = out_dir / "tok_bpe"
    tok_measure_json = out_dir / "tok_measure.json"
    shard_dir = out_dir / "shards"
    smoke_run_dir = out_dir / "smoke_run"
    mat_recipe_dir = out_dir / "mat_recipe"
    eval_math_jsonl = out_dir / "eval_math.jsonl"
    eval_report_json = out_dir / "eval_report.json"
    growth_dir = out_dir / "growth_mini"
    mem_db = out_dir / "memory.db"

    steps: list[dict[str, Any]] = []
    machine = platform.machine()
    host_tag = "M5" if (sys.platform == "darwin" and machine == "arm64") else machine
    is_real_run = runner is _default_run_cmd and sigkill_runner is _default_sigkill_interrupt
    label = f"[ÖLÇÜLDÜ, {host_tag}]" if is_real_run else "[TEST/SAHTE KOŞU]"

    def _build_summary() -> dict[str, Any]:
        counts = {
            "total": len(steps),
            "ok": sum(1 for s in steps if s["status"] == "ok"),
            "failed": sum(1 for s in steps if s["status"] == "failed"),
            "timeout": sum(1 for s in steps if s["status"] == "timeout"),
            "skipped_budget": sum(1 for s in steps if s["status"] == "skipped_budget"),
        }
        return {
            "label": label,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "machine": f"{sys.platform}/{machine}",
            "budget_sec": round(budget_sec, 2),
            "total_elapsed_sec": round(time.monotonic() - t_start, 3),
            "all_ok": counts["ok"] == 8 and counts["total"] == 8,
            "totals": counts,
            "config": {
                "out_dir": str(out_dir),
                "quick": cfg.quick,
                "max_minutes": cfg.max_minutes,
                "device": cfg.device,
                "bpe_vocab": cfg.bpe_vocab,
                "smoke_steps": cfg.smoke_steps,
                "mat_steps": cfg.mat_steps,
                "mat_tok": cfg.mat_tok,
                "growth_seeds": cfg.growth_seeds,
                "growth_big_steps": cfg.growth_big_steps,
            },
            "steps": steps,
        }

    def _skip_if_over_budget(idx: int, name: str, title: str) -> bool:
        if _budget_left(deadline) <= 0.0:
            _record_step(
                steps,
                index=idx,
                name=name,
                title=title,
                status="skipped_budget",
                returncode=None,
                elapsed_sec=0.0,
                commands=[],
                error="toplam süre tavanı aşıldı",
            )
            _write_reports(out_dir, _build_summary())
            return True
        return False

    def _run_step(
        idx: int,
        name: str,
        title: str,
        fn: Callable[[], tuple[str, int | None, list[list[str]], dict[str, Any], str | None, str, str]],
    ) -> dict[str, Any]:
        if _skip_if_over_budget(idx, name, title):
            return steps[-1]
        st0 = time.monotonic()
        try:
            status, rc, cmds, metrics, err, out_tail, err_tail = fn()
        except Exception as exc:  # noqa: BLE001 - bir adım çökerse kaydet ve devam
            status, rc, cmds, metrics, err, out_tail, err_tail = (
                "failed",
                1,
                [],
                {},
                f"{type(exc).__name__}: {exc}",
                "",
                "",
            )
        rec = _record_step(
            steps,
            index=idx,
            name=name,
            title=title,
            status=status,
            returncode=rc,
            elapsed_sec=time.monotonic() - st0,
            commands=cmds,
            metrics=metrics,
            error=err,
            stdout_tail=out_tail,
            stderr_tail=err_tail,
        )
        _write_reports(out_dir, _build_summary())
        return rec

    # ------------------------------------------------------------ 1. BPE tokenizer + measure
    def _step1():
        cmd_train = [
            py, "-m", "nyxzos.tokenizer.train",
            "--input", str(corpus_path),
            "--vocab", str(cfg.bpe_vocab),
            "--out", str(tok_dir),
        ]
        r1 = runner(cmd_train, _budget_left(deadline), env)
        if r1.timed_out:
            return "timeout", None, [cmd_train], {}, "tokenizer.train zaman aşımı", _tail(r1.stdout), _tail(r1.stderr)
        if r1.returncode != 0:
            return "failed", r1.returncode, [cmd_train], {}, "tokenizer.train başarısız", _tail(r1.stdout), _tail(r1.stderr)

        rem = _budget_left(deadline)
        if rem <= 0:
            return "timeout", None, [cmd_train], {}, "tokenizer.measure öncesi süre doldu", _tail(r1.stdout), _tail(r1.stderr)

        cmd_meas = [
            py, "-m", "nyxzos.tokenizer.measure",
            "--tok", str(tok_dir),
            "--input", str(corpus_path),
            "--out", str(tok_measure_json),
        ]
        r2 = runner(cmd_meas, rem, env)
        cmds = [cmd_train, cmd_meas]
        if r2.timed_out:
            return "timeout", None, cmds, {}, "tokenizer.measure zaman aşımı", _tail(r2.stdout), _tail(r2.stderr)
        if r2.returncode != 0:
            return "failed", r2.returncode, cmds, {}, "tokenizer.measure başarısız", _tail(r2.stdout), _tail(r2.stderr)

        data = (
            json.loads(tok_measure_json.read_text(encoding="utf-8"))
            if tok_measure_json.is_file()
            else (_parse_last_json(r2.stdout) or {})
        )
        metrics = {
            k: data[k]
            for k in ("vocab_size", "bytes_per_token", "tokens_per_word", "digit_rule_violations", "roundtrip_rate")
            if k in data
        }
        return "ok", 0, cmds, metrics, None, _tail(r2.stdout), _tail(r2.stderr)

    _run_step(1, "tokenizer_bpe_measure", "BPE tokenizer eğitimi ve ölçümü", _step1)

    # ------------------------------------------------------------ 2. data.prepare -> shard
    def _step2():
        tok_arg = str(tok_dir) if (tok_dir / "tokenizer.json").is_file() else "byte"
        cmd = [
            py, "-m", "nyxzos.data.prepare",
            "--input", str(corpus_path),
            "--tok", tok_arg,
            "--out", str(shard_dir),
            "--val-ratio", "0.2",
            "--seed", "42",
        ]
        r = runner(cmd, _budget_left(deadline), env)
        if r.timed_out:
            return "timeout", None, [cmd], {}, "data.prepare zaman aşımı", _tail(r.stdout), _tail(r.stderr)
        if r.returncode != 0:
            return "failed", r.returncode, [cmd], {}, "data.prepare başarısız", _tail(r.stdout), _tail(r.stderr)

        rep_file = shard_dir / "prepare_report.json"
        data = (
            json.loads(rep_file.read_text(encoding="utf-8"))
            if rep_file.is_file()
            else (_parse_last_json(r.stdout) or {})
        )
        metrics = {
            k: data[k]
            for k in ("input_docs", "cleaned_docs", "split_token_counts", "split_shard_counts")
            if k in data
        }
        return "ok", 0, [cmd], metrics, None, _tail(r.stdout), _tail(r.stderr)

    _run_step(2, "data_prepare_shard", "Veri hazırlama ve shard üretimi", _step2)

    # ------------------------------------------------------------ 3. train + SIGKILL + resume
    def _step3():
        model_yaml, train_yaml, final_gen = _write_smoke_configs(cfg, out_dir / "configs")
        data_arg = str(shard_dir) if (shard_dir / "index.json").is_file() else str(corpus_path)
        cmd = [
            py, "-m", "nyxzos.train",
            "--model", str(model_yaml),
            "--train", str(train_yaml),
            "--data", data_arg,
            "--out", str(smoke_run_dir),
            "--device", cfg.device,
        ]
        kill_info = sigkill_runner(cmd, smoke_run_dir, final_gen, _budget_left(deadline), env)
        if kill_info.get("timed_out"):
            return (
                "timeout",
                None,
                [cmd],
                {"killed": False, "killed_at_gen": kill_info.get("killed_at_gen")},
                "SIGKILL öncesi eğitim zaman aşımı",
                str(kill_info.get("stdout_tail", "")),
                str(kill_info.get("stderr_tail", "")),
            )
        if not kill_info.get("killed") and kill_info.get("returncode") not in (0, -9):
            return (
                "failed",
                kill_info.get("returncode"),
                [cmd],
                {"killed": False, "killed_at_gen": kill_info.get("killed_at_gen")},
                "SIGKILL öncesi eğitim beklenmeyen hata ile bitti",
                str(kill_info.get("stdout_tail", "")),
                str(kill_info.get("stderr_tail", "")),
            )

        rem = _budget_left(deadline)
        if rem <= 0:
            return "timeout", None, [cmd], {"killed": kill_info.get("killed")}, "resume öncesi süre doldu", "", ""

        r_res = runner(cmd, rem, env)
        cmds = [cmd, cmd]
        if r_res.timed_out:
            return "timeout", None, cmds, {"killed": kill_info.get("killed")}, "resume zaman aşımı", _tail(r_res.stdout), _tail(r_res.stderr)
        if r_res.returncode != 0:
            return "failed", r_res.returncode, cmds, {"killed": kill_info.get("killed")}, "resume başarısız", _tail(r_res.stdout), _tail(r_res.stderr)

        summ = _parse_last_json(r_res.stdout) or {}
        latest_after = (
            (smoke_run_dir / "LATEST").read_text(encoding="utf-8").strip()
            if (smoke_run_dir / "LATEST").is_file()
            else None
        )
        metrics: dict[str, Any] = {
            "sigkill_sent": bool(kill_info.get("killed")),
            "killed_at_gen": kill_info.get("killed_at_gen"),
            "kill_returncode": kill_info.get("returncode"),
            "resumed_to_gen": latest_after,
            "expected_final_gen": final_gen,
        }
        for k in ("step", "train_loss", "val_loss_first", "val_loss_last", "data_kind"):
            if k in summ:
                metrics[k] = summ[k]
        if not metrics["sigkill_sent"] or not metrics["killed_at_gen"] or metrics["killed_at_gen"] == final_gen:
            return (
                "failed",
                1,
                cmds,
                metrics,
                "SIGKILL kesintisi doğrulanan bir ara checkpoint üzerinde gerçekleşmedi",
                _tail(r_res.stdout),
                _tail(r_res.stderr),
            )
        if latest_after != final_gen:
            return (
                "failed",
                1,
                cmds,
                metrics,
                f"resume beklenen son nesle ({final_gen}) ulaşmadı (bulunan: {latest_after!r})",
                _tail(r_res.stdout),
                _tail(r_res.stderr),
            )
        return "ok", 0, cmds, metrics, None, _tail(r_res.stdout), _tail(r_res.stderr)

    _run_step(3, "train_sigkill_resume", "Duman eğitimi, SIGKILL kesinti ve resume", _step3)

    # ------------------------------------------------------------ 4. generate + chat --once
    def _step4():
        cmd_gen = [
            py, "-m", "nyxzos.cli.generate",
            "--run", str(smoke_run_dir),
            "--prompt", "Merhaba",
            "--max-new", str(cfg.max_new_tokens),
            "--temperature", "0",
            "--seed", "0",
            "--device", cfg.device,
        ]
        r1 = runner(cmd_gen, _budget_left(deadline), env)
        if r1.timed_out:
            return "timeout", None, [cmd_gen], {}, "cli.generate zaman aşımı", _tail(r1.stdout), _tail(r1.stderr)
        if r1.returncode != 0:
            return "failed", r1.returncode, [cmd_gen], {}, "cli.generate başarısız", _tail(r1.stdout), _tail(r1.stderr)

        rem = _budget_left(deadline)
        if rem <= 0:
            return "timeout", None, [cmd_gen], {}, "cli.chat öncesi süre doldu", _tail(r1.stdout), _tail(r1.stderr)

        cmd_chat = [
            py, "-m", "nyxzos.cli.chat",
            "--run", str(smoke_run_dir),
            "--once", "Merhaba",
            "--max-new", str(cfg.max_new_tokens),
            "--temperature", "0",
            "--seed", "0",
            "--device", cfg.device,
        ]
        r2 = runner(cmd_chat, rem, env)
        cmds = [cmd_gen, cmd_chat]
        if r2.timed_out:
            return "timeout", None, cmds, {}, "cli.chat zaman aşımı", _tail(r2.stdout), _tail(r2.stderr)
        if r2.returncode != 0:
            return "failed", r2.returncode, cmds, {}, "cli.chat başarısız", _tail(r2.stdout), _tail(r2.stderr)

        gen_txt = r1.stdout.strip()
        chat_txt = r2.stdout.strip()
        metrics = {
            "generate_chars": len(gen_txt),
            "generate_preview": _safe_preview(gen_txt),
            "chat_once_chars": len(chat_txt),
            "chat_once_preview": _safe_preview(chat_txt),
        }
        return "ok", 0, cmds, metrics, None, _tail(r2.stdout), _tail(r2.stderr)

    _run_step(4, "cli_generate_chat", "Metin üretimi (generate) ve sohbet (chat --once)", _step4)

    # ------------------------------------------------------------ 5. train.recipes mat_smoke
    mat_run_for_eval = smoke_run_dir

    def _step5():
        nonlocal mat_run_for_eval
        cmd = [
            py, "-m", "nyxzos.train.recipes", "mat_smoke",
            "--out", str(mat_recipe_dir),
            "--tok", cfg.mat_tok,
            "--steps", str(cfg.mat_steps),
            "--batch", str(cfg.mat_batch),
            "--seq-len", str(cfg.mat_seq_len),
            "--n-per-stage", str(cfg.mat_n_per_stage),
            "--device", cfg.device,
        ]
        if cfg.mat_val_limit is not None:
            cmd.extend(["--val-limit", str(cfg.mat_val_limit)])

        r = runner(cmd, _budget_left(deadline), env)
        if r.timed_out:
            return "timeout", None, [cmd], {}, "recipes mat_smoke zaman aşımı", _tail(r.stdout), _tail(r.stderr)
        if r.returncode != 0:
            return "failed", r.returncode, [cmd], {}, "recipes mat_smoke başarısız", _tail(r.stdout), _tail(r.stderr)

        res_file = mat_recipe_dir / "results.json"
        data = (
            json.loads(res_file.read_text(encoding="utf-8"))
            if res_file.is_file()
            else (_parse_last_json(r.stdout) or {})
        )
        metrics: dict[str, Any] = {}
        if isinstance(data.get("runs"), dict):
            for kind, rdata in data["runs"].items():
                ar = rdata.get("aracsiz", {})
                metrics[f"{kind}_aracsiz_pct"] = ar.get("accuracy_pct")
                metrics[f"{kind}_params"] = rdata.get("params")
                cand = mat_recipe_dir / kind
                if (cand / "LATEST").is_file():
                    mat_run_for_eval = cand
        else:
            metrics.update(data)
        if isinstance(data.get("baseline_majority"), dict):
            metrics["baseline_majority_pct"] = data["baseline_majority"].get("accuracy_pct")
        return "ok", 0, [cmd], metrics, None, _tail(r.stdout), _tail(r.stderr)

    _run_step(5, "recipes_mat_smoke", "Matematik duman tarifi (mat_smoke)", _step5)

    # ------------------------------------------------------------ 6. eval.run --brain + routing + memory-eval
    def _step6():
        _write_eval_math_jsonl(eval_math_jsonl, cfg.eval_math_count)
        cmd = [
            py, "-m", "nyxzos.eval.run",
            "--brain",
            "--dil-run", str(smoke_run_dir),
            "--mat-run", str(mat_run_for_eval),
            "--math", str(eval_math_jsonl),
            "--tool-mode", "ikisi",
            "--routing", str(routing_path),
            "--memory-eval", str(facts_path),
            "--max-new", str(cfg.max_new_tokens),
            "--device", cfg.device,
            "--out", str(eval_report_json),
        ]
        r = runner(cmd, _budget_left(deadline), env)
        if r.timed_out:
            return "timeout", None, [cmd], {}, "eval.run zaman aşımı", _tail(r.stdout), _tail(r.stderr)
        if r.returncode != 0:
            return "failed", r.returncode, [cmd], {}, "eval.run başarısız", _tail(r.stdout), _tail(r.stderr)

        data = json.loads(eval_report_json.read_text(encoding="utf-8")) if eval_report_json.is_file() else {}
        metrics: dict[str, Any] = {}
        if isinstance(data.get("math"), dict):
            aracsiz = data["math"].get("aracsiz", {})
            if isinstance(aracsiz, dict):
                metrics["math_model_pct"] = aracsiz.get("accuracy_pct")
            for mode in ("aracsiz", "arac"):
                if mode in data["math"]:
                    m = data["math"][mode]
                    if mode == "arac":
                        # Araçlı doğruluk sistem başarısıdır; model puanına eklenmez.
                        pct = m.get("system_accuracy_pct", m.get("accuracy_pct"))
                        correct = m.get("system_correct", m.get("correct"))
                        total = m.get("system_total", m.get("total"))
                        metrics["sistem_aracli_pct"] = pct
                    else:
                        pct = m.get("accuracy_pct")
                        correct, total = m.get("correct"), m.get("total")
                    metrics[f"math_{mode}_pct"] = pct
                    metrics[f"math_{mode}_correct"] = f"{correct}/{total}"
        if isinstance(data.get("routing"), dict):
            rr = data["routing"]
            metrics["routing_pct"] = rr.get("accuracy_pct")
            metrics["unnecessary_mat_calls"] = rr.get("unnecessary_mat_calls")
        if isinstance(data.get("memory_eval"), dict):
            me = data["memory_eval"]
            metrics["memory_hit3_with_pct"] = me.get("with_memory", {}).get("hit_at_k_pct")
            metrics["memory_hit3_without_pct"] = me.get("without_memory", {}).get("hit_at_k_pct")
        return "ok", 0, [cmd], metrics, None, _tail(r.stdout), _tail(r.stderr)

    _run_step(6, "eval_brain_routing", "Değerlendirme (Brain araçlı/araçsız, yönlendirme, bellek)", _step6)

    # ------------------------------------------------------------ 7. growth.experiment + growth.diagnose
    def _step7():
        cmd_exp = [
            py, "-m", "nyxzos.growth.experiment",
            "--out", str(growth_dir),
            "--seeds", str(cfg.growth_seeds),
            "--big-steps", str(cfg.growth_big_steps),
            "--batch", str(cfg.growth_batch),
            "--seq-len", str(cfg.growth_seq_len),
            "--eval-points", str(cfg.growth_eval_points),
            "--device", cfg.device,
        ]
        if cfg.quick:
            cmd_exp.extend(["--data", str(corpus_path)])

        r1 = runner(cmd_exp, _budget_left(deadline), env)
        if r1.timed_out:
            return "timeout", None, [cmd_exp], {}, "growth.experiment zaman aşımı", _tail(r1.stdout), _tail(r1.stderr)
        if r1.returncode != 0:
            return "failed", r1.returncode, [cmd_exp], {}, "growth.experiment başarısız", _tail(r1.stdout), _tail(r1.stderr)

        rem = _budget_left(deadline)
        if rem <= 0:
            return "timeout", None, [cmd_exp], {}, "growth.diagnose öncesi süre doldu", _tail(r1.stdout), _tail(r1.stderr)

        diag_run = growth_dir / "seed0" / "K-kucuk"
        if not (diag_run / "log.jsonl").is_file():
            diag_run = smoke_run_dir
        cmd_diag = [
            py, "-m", "nyxzos.growth.diagnose",
            "--run", str(diag_run),
        ]
        r2 = runner(cmd_diag, rem, env)
        cmds = [cmd_exp, cmd_diag]
        if r2.timed_out:
            return "timeout", None, cmds, {}, "growth.diagnose zaman aşımı", _tail(r2.stdout), _tail(r2.stderr)
        if r2.returncode != 0:
            return "failed", r2.returncode, cmds, {}, "growth.diagnose başarısız", _tail(r2.stdout), _tail(r2.stderr)

        exp_file = growth_dir / "results.json"
        exp_data = (
            json.loads(exp_file.read_text(encoding="utf-8"))
            if exp_file.is_file()
            else (_parse_last_json(r1.stdout) or {})
        )
        diag_data = _parse_last_json(r2.stdout) or {}
        metrics: dict[str, Any] = {}
        if isinstance(exp_data.get("summary"), dict):
            for arm, s in exp_data["summary"].items():
                if isinstance(s, dict) and "mean" in s:
                    metrics[f"{arm}_val"] = round(float(s["mean"]), 4)
        if "branch" in diag_data:
            metrics["diagnose_branch"] = diag_data["branch"]
            metrics["diagnose_label"] = diag_data.get("label")
        return "ok", 0, cmds, metrics, None, _tail(r2.stdout), _tail(r2.stderr)

    _run_step(7, "growth_mini_diagnose", "Mini büyüme deneyi ve kapasite teşhisi", _step7)

    # ------------------------------------------------------------ 8. Bellek + Merak ile Brain --once
    def _step8():
        cmd_remember = [
            py, "-m", "nyxzos.cli.chat",
            "--brain",
            "--dil-run", str(smoke_run_dir),
            "--mat-run", str(mat_run_for_eval),
            "--memory", str(mem_db),
            "--once", "/hatirla Ankara Türkiye'nin başkentidir.",
            "--max-new", str(cfg.max_new_tokens),
            "--temperature", "0",
            "--device", cfg.device,
        ]
        r1 = runner(cmd_remember, _budget_left(deadline), env)
        if r1.timed_out:
            return "timeout", None, [cmd_remember], {}, "cli.chat --memory /hatirla zaman aşımı", _tail(r1.stdout), _tail(r1.stderr)
        if r1.returncode != 0:
            return "failed", r1.returncode, [cmd_remember], {}, "cli.chat --memory /hatirla başarısız", _tail(r1.stdout), _tail(r1.stderr)

        rem = _budget_left(deadline)
        if rem <= 0:
            return "timeout", None, [cmd_remember], {}, "Brain+merak sondası öncesi süre doldu", _tail(r1.stdout), _tail(r1.stderr)

        cmd_probe = [
            py, "-m", "nyxzos.eval.v1_smoke",
            "--_probe-brain-curiosity",
            "--dil-run", str(smoke_run_dir),
            "--mat-run", str(mat_run_for_eval),
            "--memory", str(mem_db),
            "--device", cfg.device,
            "--max-new", str(cfg.max_new_tokens),
        ]
        r2 = runner(cmd_probe, rem, env)
        cmds = [cmd_remember, cmd_probe]
        if r2.timed_out:
            return "timeout", None, cmds, {}, "Brain bellek+merak sondası zaman aşımı", _tail(r2.stdout), _tail(r2.stderr)
        if r2.returncode != 0:
            return "failed", r2.returncode, cmds, {}, "Brain bellek+merak sondası başarısız", _tail(r2.stdout), _tail(r2.stderr)

        probe_data = _parse_last_json(r2.stdout) or {}
        metrics = {
            "remember_reply": _safe_preview(r1.stdout),
            **{
                k: probe_data[k]
                for k in (
                    "memory_hits_count",
                    "memory_top_score",
                    "curiosity_triggered",
                    "curiosity_reason",
                    "curiosity_log_id",
                    "curiosity_log_valid",
                )
                if k in probe_data
            },
        }
        mem_ok = int(probe_data.get("memory_hits_count") or 0) >= 1 and float(probe_data.get("memory_top_score") or 0.0) > 0.0
        cur_ok = bool(probe_data.get("curiosity_triggered")) and bool(probe_data.get("curiosity_log_valid"))
        if not (mem_ok and cur_ok):
            return (
                "failed",
                1,
                cmds,
                metrics,
                "Brain bellek isabeti veya geçerli merak günlüğü doğrulanamadı",
                _tail(r2.stdout),
                _tail(r2.stderr),
            )
        return "ok", 0, cmds, metrics, None, _tail(r2.stdout), _tail(r2.stderr)

    _run_step(8, "brain_memory_curiosity", "Bellek ve merak ile Brain (--once)", _step8)

    final_summary = _build_summary()
    _write_reports(out_dir, final_summary)
    return final_summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m nyxzos.eval.v1_smoke",
        description="NYXZOS v1.0 tek-komut 8 adımlı uçtan uca duman orkestratörü.",
    )
    p.add_argument("--out", type=Path, default=Path("runs/v1"), help="Çıktı dizini (ozet.json + ozet.md)")
    p.add_argument("--quick", action="store_true", help="Test/hızlı kontrol için çok küçük adım sayıları (<60 sn)")
    p.add_argument("--max-minutes", type=float, default=None, help="Toplam süre tavanı (dakika, varsayılan: 15)")
    p.add_argument("--device", default=None, help="Cihaz: auto | cpu | mps | cuda")
    p.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS, help="Tokenizer/prepare/smoke için metin dosyası")
    p.add_argument("--bpe-vocab", type=int, default=None, help="Adım 1 BPE sözlük boyutu")
    p.add_argument("--smoke-steps", type=int, default=None, help="Adım 3 duman eğitimi adım sayısı")
    p.add_argument("--mat-steps", type=int, default=None, help="Adım 5 mat_smoke adım sayısı")
    p.add_argument("--mat-tok", choices=("byte", "bpe", "both"), default=None, help="Adım 5 mat_smoke tokenizer seçimi")
    p.add_argument("--mat-val-limit", type=int, default=None, help="Adım 5 mat_smoke val soru sınırı")
    p.add_argument("--growth-seeds", type=int, default=None, help="Adım 7 büyüme deneyi tohum sayısı")
    p.add_argument("--growth-big-steps", type=int, default=None, help="Adım 7 büyüme deneyi K-büyük adım sayısı")
    p.add_argument("--max-new", type=int, default=None, help="Üretim/sohbet adımlarında en fazla yeni token")

    # İç alt-süreç sondası (Adım 8)
    p.add_argument("--_probe-brain-curiosity", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--dil-run", type=Path, default=None, help=argparse.SUPPRESS)
    p.add_argument("--mat-run", type=Path, default=None, help=argparse.SUPPRESS)
    p.add_argument("--memory", type=Path, default=None, help=argparse.SUPPRESS)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args._probe_brain_curiosity:
        if not args.dil_run or not args.mat_run or not args.memory:
            parser.error("--_probe-brain-curiosity için --dil-run, --mat-run ve --memory gereklidir.")
        res = _run_brain_curiosity_probe(
            args.dil_run,
            args.mat_run,
            args.memory,
            device=args.device or "cpu",
            max_new_tokens=args.max_new or 8,
        )
        print(json.dumps(res, ensure_ascii=False))
        return 0

    overrides: dict[str, Any] = {
        "max_minutes": args.max_minutes,
        "device": args.device,
        "corpus": args.corpus,
        "bpe_vocab": args.bpe_vocab,
        "smoke_steps": args.smoke_steps,
        "mat_steps": args.mat_steps,
        "mat_tok": args.mat_tok,
        "mat_val_limit": args.mat_val_limit,
        "growth_seeds": args.growth_seeds,
        "growth_big_steps": args.growth_big_steps,
        "max_new_tokens": args.max_new,
    }
    if args.quick:
        cfg = V1SmokeConfig.for_quick(args.out, **overrides)
    else:
        filtered = {k: v for k, v in overrides.items() if v is not None}
        cfg = V1SmokeConfig(out_dir=args.out, **filtered)

    summary = run_v1_smoke(cfg)
    tot = summary["totals"]
    print(
        f"v1_smoke={summary['out_dir'] if 'out_dir' in summary else cfg.out_dir} | "
        f"ok={tot['ok']}/{tot['total']} | failed={tot['failed']} | timeout={tot['timeout']} | "
        f"skipped={tot['skipped_budget']} | sure={summary['total_elapsed_sec']:.1f}s"
    )
    return 0 if summary["all_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
