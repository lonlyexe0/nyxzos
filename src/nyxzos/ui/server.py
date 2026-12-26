"""Local-only HTTP and SSE server for the ASCII chat UI."""
from __future__ import annotations

import json
import inspect
import csv
import io
import mimetypes
import os
import random
import re
import secrets
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from nyxzos.common.names import AVAILABLE, DISPLAY_NAMES, NOT_YET
from nyxzos.ui.store import Store
from nyxzos.ui.sft_pilot import SftPilotStore


def _human_eval_import(payload):
    source_name = str(payload.get("source_name") or "evaluation file").strip()[:200]
    content = payload.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Yüklenecek CSV veya JSON içeriği gerekli")
    if len(content) > 900_000:
        raise ValueError("Değerlendirme dosyası 900 KB sınırını aşıyor")
    format_name = str(payload.get("format") or Path(source_name).suffix.lstrip(".")).lower()
    rows = []
    mode = "single"
    if format_name == "csv":
        reader = csv.DictReader(io.StringIO(content.lstrip("\ufeff")))
        fields = {str(name).strip().lower() for name in (reader.fieldnames or [])}
        if not fields:
            raise ValueError("CSV başlık satırı gerekli")
        prompt_key = next((key for key in ("istem", "prompt", "question") if key in fields), None)
        answer_key = next((key for key in ("cevap", "answer", "response") if key in fields), None)
        if not prompt_key or not answer_key:
            raise ValueError("CSV sütunları istem/prompt ve cevap/answer içermeli")
        # Normalize BOM/outer whitespace once while retaining original header spellings.
        reader = csv.DictReader(io.StringIO(content.lstrip("\ufeff")))
        header_map = {str(name).strip().lower(): name for name in (reader.fieldnames or [])}
        for index, record in enumerate(reader, 1):
            prompt = record.get(header_map[prompt_key], "")
            answer = record.get(header_map[answer_key], "")
            rows.append({"id": record.get(header_map.get("id", ""), "") or f"{index:06d}",
                         "prompt": prompt, "answer_a": answer})
        model = str(payload.get("model_a") or Path(source_name).stem or "Model").strip()[:120]
        for row in rows:
            row["model_a"] = model
    else:
        try:
            report = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValueError(f"JSON karşılaştırma dosyası okunamadı: {exc}") from exc
        if isinstance(report, dict) and report.get("comparison") is True:
            runs = report.get("runs")
            if not isinstance(runs, list) or len(runs) < 2:
                raise ValueError("comparison JSON en az iki run içermeli")
            selected = []
            for run in runs[:2]:
                generation = run.get("generation") or {}
                samples = generation.get("samples") or {}
                samples = samples.get("0.0") or next(iter(samples.values()), []) if isinstance(samples, dict) else []
                name = Path(str(run.get("run") or f"model_{len(selected) + 1}")).name or f"model_{len(selected) + 1}"
                if not isinstance(samples, list):
                    raise ValueError("comparison JSON generation.samples liste olmalı")
                selected.append((name, samples))
            model_a, first = selected[0]
            model_b, second = selected[1]
            if len(first) != len(second) or not first:
                raise ValueError("iki run aynı sayıda boş olmayan örnek içermeli")
            for index, (a, b) in enumerate(zip(first, second), 1):
                if a.get("prompt") != b.get("prompt"):
                    raise ValueError(f"karşılaştırma istemleri {index}. örnekte eşleşmiyor")
                rows.append({"id": f"{index:06d}", "prompt": a.get("prompt"),
                             "answer_a": a.get("answer"), "answer_b": b.get("answer"),
                             "model_a": model_a, "model_b": model_b})
            mode = "pair"
        else:
            source_rows = report if isinstance(report, list) else (
                report.get("items", report.get("results", report.get("samples", [])))
                if isinstance(report, dict) else [])
            if not isinstance(source_rows, list):
                raise ValueError("JSON dosyası items/results listesi veya comparison çıktısı olmalı")
            for index, row in enumerate(source_rows, 1):
                if not isinstance(row, dict):
                    continue
                prompt = row.get("prompt", row.get("istem"))
                answer_a = row.get("answer_a", row.get("cevap_a"))
                answer_b = row.get("answer_b", row.get("cevap_b"))
                if answer_a is not None and answer_b is not None:
                    mode = "pair"
                    rows.append({"id": str(row.get("id") or f"{index:06d}"), "prompt": prompt,
                                 "answer_a": answer_a, "answer_b": answer_b,
                                 "model_a": str(row.get("model_a") or payload.get("model_a") or "Model A"),
                                 "model_b": str(row.get("model_b") or payload.get("model_b") or "Model B")})
                else:
                    answer = row.get("answer", row.get("cevap"))
                    rows.append({"id": str(row.get("id") or f"{index:06d}"), "prompt": prompt,
                                 "answer_a": answer,
                                 "model_a": str(row.get("model_a") or payload.get("model_a") or
                                                Path(source_name).stem or "Model")})
    if not rows:
        raise ValueError("Dosyada değerlendirilecek örnek yok")
    if len(rows) > 5000:
        raise ValueError("Bir oturum en fazla 5.000 örnek içerebilir")
    seen = set()
    for row in rows:
        row["id"] = str(row.get("id") or "").strip()
        row["prompt"] = str(row.get("prompt") or "").strip()
        row["answer_a"] = str(row.get("answer_a") or "").strip()
        row["answer_b"] = str(row.get("answer_b") or "").strip()
        if not row["id"] or row["id"] in seen or not row["prompt"] or not row["answer_a"]:
            raise ValueError("Her örnekte benzersiz id, istem ve cevap gerekli")
        seen.add(row["id"])
        if mode == "pair":
            row["model_a"] = str(row.get("model_a") or "").strip()
            row["model_b"] = str(row.get("model_b") or "").strip()
            if not row["answer_b"] or not row["model_a"] or not row["model_b"] or row["model_a"] == row["model_b"]:
                raise ValueError("Karşılaştırmada iki farklı model adı ve iki cevap gerekli")
            if random.SystemRandom().getrandbits(1):
                row["answer_a"], row["answer_b"] = row["answer_b"], row["answer_a"]
                row["model_a"], row["model_b"] = row["model_b"], row["model_a"]
    return source_name or "evaluation file", rows, mode


class PayloadTooLarge(ValueError):
    """Request body exceeded the UI server's bounded JSON payload size."""


def create_app(db_path, brain_factory, static_dir, *, port=8765, donation_path=None, runs_root=None, runs_dirs=None,
               sft_pilot_dir=None, sft_batch_dir=None):
    initial_settings = {"router": "rules"} | (getattr(brain_factory, "ui_settings", None) or {})
    store = Store(db_path, initial_settings=initial_settings)
    from nyxzos.memory.persona import PersonaStore
    persona = PersonaStore(db_path)
    memory_path=getattr(brain_factory,"memory_db_path",None)
    donation_path = Path(donation_path or getattr(
        brain_factory, "donation_path", Path(db_path).parent / "bagis.jsonl"
    )).expanduser()
    model_donation_path = donation_path.with_name(donation_path.stem + ".model" + donation_path.suffix)
    donation_lock = threading.Lock()
    resource_lock = threading.RLock()
    memory_wipe_tokens: dict[str, float] = {}
    memory_wipe_lock = threading.Lock()
    research_delete_tokens: dict[str, tuple[str, float]] = {}
    research_delete_lock = threading.Lock()
    _local_hosts = frozenset({"127.0.0.1", "localhost", "::1"})
    _readonly_memory_fields = frozenset({"namespace", "verification_status", "confidence"})

    def _memory_record_namespace(memory, rid: str) -> str | None:
        if hasattr(memory, "list_records"):
            for ns in ("research", "user"):
                for item in memory.list_records(namespace=ns, limit=100_000):
                    if item.get("id") == rid:
                        return str(item.get("namespace") or ns)
            return None
        return "user"
    expert_status_lock = threading.Lock()
    expert_status_cache = None
    expert_details_cache = None
    default_runs_root = Path(runs_root or getattr(brain_factory, "runs_root", None) or
                             os.environ.get("NYXZOS_RUNS_DIR") or
                             (Path(db_path).parent if Path(db_path).parent.name == "runs" else Path(db_path).parent / "runs"))
    runs_roots = list(dict.fromkeys(Path(root).expanduser().resolve()
                                    for root in [default_runs_root, *(runs_dirs or ())]))
    runs_root = runs_roots[0]
    pilot_dir = Path(sft_pilot_dir or os.environ.get("NYXZOS_SFT_PILOT_DIR") or
                     Path(__file__).resolve().parents[3] / "data" / "sft_pilot")
    sft_pilot = SftPilotStore(pilot_dir)
    from nyxzos.ui.sft_batches import SftBatchStore
    sft_batches = SftBatchStore(sft_batch_dir or os.environ.get("NYXZOS_SFT_BATCH_DIR") or
                                (Path(__file__).resolve().parents[3] / "data" / "sft_gen"))
    shared_memory = getattr(brain_factory, "memory_store", None)
    owns_memory = False
    shared_curiosity = getattr(brain_factory, "curiosity_queue", None)
    shared_research = getattr(brain_factory, "research_journal", None)

    def memory_resource(brain=None):
        nonlocal shared_memory, owns_memory
        with resource_lock:
            candidate = getattr(brain, "memory", None) if brain is not None else None
            if shared_memory is None and candidate is not None:
                shared_memory = candidate
            if shared_memory is None and memory_path is not None:
                from nyxzos.memory import MemoryStore
                shared_memory = MemoryStore(memory_path)
                owns_memory = True
            return shared_memory

    retention_stop = threading.Event()
    retention_thread = None

    def run_memory_retention():
        memory = memory_resource()
        maintain = getattr(memory, "apply_retention_policy", None) if memory is not None else None
        if callable(maintain):
            try:
                return maintain()
            except Exception:
                return None
        return None

    def curiosity_resource(brain=None):
        nonlocal shared_curiosity
        with resource_lock:
            candidate = getattr(brain, "curiosity", None) if brain is not None else None
            if shared_curiosity is None and candidate is not None:
                shared_curiosity = candidate
            return shared_curiosity

    def research_resource(brain=None):
        nonlocal shared_research
        with resource_lock:
            candidate = getattr(brain, "research_journal", None) if brain is not None else None
            if shared_research is None and candidate is not None:
                shared_research = candidate
            if shared_research is None:
                from nyxzos.curiosity.research_store import ResearchJournal
                research_path = getattr(brain_factory, "research_db_path", None)
                if research_path is None:
                    research_path = Path(db_path).with_name("research.sqlite")
                shared_research = ResearchJournal(research_path)
            return shared_research

    pandora_settings = getattr(brain_factory, "pandora_settings", None)
    shared_pandora = {"loop": getattr(brain_factory, "pandora_loop", None), "worker": None}

    def pandora_resource(start_worker=True):
        """V5.3 Pandora: paylaşılan PandoraLoop (UI hafızası + araştırma günlüğü) + tek arka plan işçisi.
        brain.yaml'da `pandora:` yoksa None. Web yalnız pandora.web: true + izin listesiyle (salt okunur)."""
        with resource_lock:
            if shared_pandora["loop"] is None and pandora_settings is not None:
                memory = memory_resource()
                if memory is None:
                    return None
                from nyxzos.orchestrator.pandora import loop_from_settings
                shared_pandora["loop"] = loop_from_settings(memory, research_resource(), pandora_settings)
            loop = shared_pandora["loop"]
            if loop is not None and start_worker and shared_pandora["worker"] is None and \
                    (pandora_settings or {}).get("worker", True):
                from nyxzos.orchestrator.pandora import PandoraWorker
                shared_pandora["worker"] = PandoraWorker(loop, interval=float((pandora_settings or {}).get(
                    "interval_s", 2.0)))
                shared_pandora["worker"].start()
            return loop

    def human_eval_payload(session_id=None):
        sessions = store.list_human_eval_sessions()
        public_sessions = [{key: row[key] for key in ("id", "mode", "created_at", "total", "reviewed", "complete")}
                           for row in sessions]
        selected = next((row for row in sessions if row["id"] == session_id), None) if session_id else (
            sessions[0] if sessions else None)
        if selected is None:
            if session_id:
                return None
            return {"sessions": [], "session": None, "next": None,
                    "summary": {"status": "değerlendirme yok"}}
        summary = store.human_eval_summary(selected["id"])
        if not selected["complete"]:
            summary = {"status": "in_progress", "total": selected["total"], "reviewed": selected["reviewed"]}
        return {"sessions": public_sessions,
                "session": {key: selected[key] for key in ("id", "mode", "total", "reviewed", "complete")},
                "next": store.human_eval_next(selected["id"]), "summary": summary}

    def configured_brain():
        nonlocal shared_memory, shared_curiosity
        brain = brain_factory()
        with resource_lock:
            candidate_memory = getattr(brain, "memory", None)
            if shared_memory is None and candidate_memory is not None:
                shared_memory = candidate_memory
            elif candidate_memory is not None and candidate_memory is not shared_memory:
                close = getattr(candidate_memory, "close", None)
                if callable(close): close()
            if shared_memory is not None and hasattr(brain, "memory"):
                brain.memory = shared_memory
            candidate_curiosity = getattr(brain, "curiosity", None)
            if shared_curiosity is None and candidate_curiosity is not None:
                shared_curiosity = candidate_curiosity
            if shared_curiosity is not None and hasattr(brain, "curiosity"):
                brain.curiosity = shared_curiosity
            own_persona = getattr(brain, "persona", None)
            if own_persona is not None and own_persona is not persona:
                # denetim bulgusu: /api/persona UI deposunu değiştiriyor, Brain ise brain.yaml persona_db'sini
                # okuyordu → arayüzdeki persona değişikliği Brain'e hiç ulaşmıyordu. Brain UI deposunu kullanır.
                close = getattr(own_persona, "close", None)
                if callable(close):
                    close()
                brain.persona = persona
        if hasattr(brain, "pandora") and pandora_settings is not None:
            loop = pandora_resource()
            if loop is not None:
                own = getattr(brain, "pandora", None)
                if own is not None and own is not loop:  # from_config'in kendi döngüsü/günlüğü kapatılır
                    for res in (own, getattr(own, "journal", None)):
                        close = getattr(res, "close", None)
                        if callable(close) and res is not research_resource():
                            close()
                    if getattr(brain, "research_journal", None) is getattr(own, "journal", None):
                        brain.research_journal = research_resource()
                brain.pandora = loop  # Brain kuyruğa alır; UI işçisi araştırır (tek paylaşılan döngü)
        return brain

    def _params_from_run(run_dir, ckpt=None):
        """Read checkpoint model_config as JSON; never imports torch/model code."""
        if not run_dir:
            return None
        run = Path(run_dir).expanduser()
        try:
            run = run.resolve()
            if ckpt:
                generation = (run / str(ckpt)).resolve()
            else:
                latest = run / "LATEST"
                if not latest.is_file():
                    return None
                name = latest.read_text(encoding="utf-8").strip()
                if not re.fullmatch(r"gen-[A-Za-z0-9_-]+", name):
                    return None
                generation = (run / name).resolve()
            if not generation.is_relative_to(run):
                return None
            state_path = generation / "state.json"
            if state_path.is_symlink() or not state_path.resolve().is_relative_to(run):
                return None
            config = json.loads(state_path.read_text(encoding="utf-8"))["model_config"]
            vocab, width = int(config["vocab_size"]), int(config["d_model"])
            layers, ffn = int(config["n_layers"]), int(config["d_ff"])
            if min(vocab, width, layers, ffn) <= 0:
                return None
            embedding = vocab * width * (1 if config.get("tie_embeddings", True) else 2)
            return embedding + layers * (4 * width * width + 3 * width * ffn + 2 * width) + width
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _root_for_run(run_dir):
        return next((root for root in runs_roots if run_dir.is_relative_to(root)), None)

    def _safe_run(name):
        raw = str(name or "")
        root = runs_root
        match = re.match(r"^@([0-9]+)/(.+)$", raw)
        if match:
            index = int(match.group(1))
            if index >= len(runs_roots): return None
            root, raw = runs_roots[index], match.group(2)
        parts = raw.replace("\\", "/").split("/")
        if not raw or raw.startswith("/") or any(part in {"", ".", ".."} for part in parts):
            return None
        candidate = (root / Path(*parts)).resolve()
        return candidate if candidate.is_relative_to(root) and candidate.is_dir() else None

    def _run_info(run_dir):
        root = _root_for_run(run_dir) or runs_root
        rel = run_dir.relative_to(root).as_posix()
        latest = None
        state = {}
        generation = None
        latest_file = run_dir / "LATEST"
        try:
            latest = latest_file.read_text(encoding="utf-8").strip()
            if re.fullmatch(r"gen-[A-Za-z0-9_-]+", latest):
                generation = run_dir / latest
                state = json.loads((generation / "state.json").read_text(encoding="utf-8"))
                if not isinstance(state, dict): state = {}
        except (OSError, ValueError):
            state = {}
        meta = state.get("meta") if isinstance(state.get("meta"), dict) else {}
        meta_path = run_dir / "meta.json"
        if meta_path.is_file():
            try:
                external_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(external_meta, dict): meta = meta | external_meta
            except (OSError, ValueError):
                pass
        model_cfg = state.get("model_config") or meta.get("model_config") or {}
        params = _params_from_run(run_dir)
        step = state.get("step")
        tokens = state.get("tokens_seen")
        depot_state = {}
        depot_records = []
        try:
            depot_state = json.loads((run_dir / "STATE.json").read_text(encoding="utf-8"))
            if isinstance(depot_state, dict) and isinstance(depot_state.get("records"), list):
                depot_records = [r for r in depot_state["records"] if isinstance(r, dict)]
        except (OSError, ValueError):
            depot_state = {}
        if not depot_records:
            for meta_file in run_dir.glob("ckpt-*.tar.meta.json"):
                try:
                    payload = json.loads(meta_file.read_text(encoding="utf-8"))
                    if not isinstance(payload, dict): continue
                    item = payload.get("meta") if isinstance(payload.get("meta"), dict) else payload
                    depot_records.append(item | {"created": payload.get("created", item.get("created")),
                                                  "name": meta_file.name[:-10]})
                except (OSError, ValueError):
                    continue
        latest_depot = max(depot_records, key=lambda r: (int(r.get("step", -1) or -1),
                                                         str(r.get("created") or ""))) if depot_records else {}
        if step is None and latest_depot: step = latest_depot.get("step")
        if step is None or tokens is None:
            try:
                logs = [json.loads(line) for line in (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()
                        if line.strip()]
                if logs:
                    step = step if step is not None else logs[-1].get("step")
                    tokens = tokens if tokens is not None else logs[-1].get("tokens_seen")
            except (OSError, ValueError):
                pass
        checkpoint_time = None
        if depot_records:
            checkpoint_time = max((str(r.get("created")) for r in depot_records if r.get("created")), default=None)
        try:
            checkpoint_time = datetime.fromtimestamp((generation or run_dir).stat().st_mtime,
                                                     timezone.utc).isoformat()
        except OSError:
            pass
        imported = run_dir / "import.json"
        source = "içe aktarılmış" if imported.is_file() else (
            "demo" if run_dir.name.casefold() == "demo" else
            ("eğitilmiş" if state or depot_records else "veri yok"))
        upload = {"records": depot_records} if depot_records else {}
        if depot_state:
            upload["state"] = depot_state
            upload["step"] = latest_depot.get("step")
            upload["slot"] = latest_depot.get("slot")
            upload["last_upload"] = latest_depot.get("created")
            upload["verified"] = latest_depot.get("verified_at") or latest_depot.get("verified")
            upload["milestones"] = [r for r in depot_records if r.get("kind") == "milestone"]
        for status_name in ("upload_status.json", "status.json"):
            status_path = run_dir / status_name
            if status_path.is_file():
                try:
                    candidate = json.loads(status_path.read_text(encoding="utf-8"))
                    if isinstance(candidate, dict): upload = upload | candidate
                except (OSError, ValueError):
                    upload = {"status": "okunamadı"}
                break
        data_state = state.get("data_state") if isinstance(state.get("data_state"), dict) else {}
        return {"name": rel, "model_name": meta.get("model_name") or meta.get("name") or run_dir.name,
                "params": params, "step": step, "total_tokens": tokens,
                "last_checkpoint": checkpoint_time, "schema_version": state.get("schema_version", meta.get("schema_version")),
                "meta": meta, "source": source, "latest": latest, "upload": upload,
                "model_config": model_cfg, "training_config": state.get("train_config") or meta.get("training_config") or {},
                "parent": state.get("parent") or meta.get("parent"),
                "growth_history": state.get("growth_history") or meta.get("growth_history") or [],
                "data_state": data_state}

    def _list_runs():
        found = {}
        for root_index, root in enumerate(runs_roots):
            if not root.is_dir(): continue
            try:
                candidates = {p.parent.resolve() for pattern in ("LATEST", "STATE.json") for p in root.rglob(pattern)}
                for run_dir in candidates:
                    # Checkpoint generations carry their own state.json, but are not runs.
                    if run_dir.parent != root and (run_dir.parent / "LATEST").is_file(): continue
                    if not run_dir.is_relative_to(root) or not run_dir.is_dir(): continue
                    rel = run_dir.relative_to(root).as_posix()
                    name = rel if root_index == 0 else f"@{root_index}/{rel}"
                    item = _run_info(run_dir)
                    item["name"] = name
                    item["source_root"] = root.name
                    found[name] = item
            except OSError:
                continue
        return [found[key] for key in sorted(found)]

    def _run_series(run_dir, keys, limit):
        phase_keys = {"data_wait_s": "data_wait", "compute_s": "compute", "optimizer_s": "optimizer",
                      "validation_s": "validation", "checkpoint_prepare_s": "checkpoint_prepare",
                      "checkpoint_write_s": "checkpoint_write", "upload_enqueue_s": "upload_enqueue",
                      "resume_s": "resume", "model_load_s": "model_load"}
        allowed = {"step", "elapsed_s", "loss", "val_loss", "lr", "grad_norm", "tok_s", "peak_mem_mb", "profil",
                   "cpu_util_pct", "upload_s", *phase_keys}
        requested = [key for key in keys if key in allowed]
        records = []
        try:
            for line in (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    if isinstance(row, dict): records.append(row)
        except (OSError, ValueError):
            records = []
        if not records:
            for log_path in sorted(run_dir.glob("v5-*.log")):
                try:
                    lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                except OSError:
                    continue
                for line in lines:
                    row = {}
                    try:
                        candidate = json.loads(line)
                        if isinstance(candidate, dict): row = candidate
                    except ValueError:
                        stamp = re.search(r"\b(20\d{2}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)\b", line)
                        if stamp:
                            try: row["timestamp"] = datetime.fromisoformat(stamp.group(1).replace("Z", "+00:00")).timestamp()
                            except ValueError: pass
                        for key in ("step", "loss", "val_loss"):
                            match = re.search(rf"(?:^|[{{,\s])['\"]?{key}['\"]?\s*[:=]\s*([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)", line)
                            if match: row[key] = int(float(match.group(1))) if key == "step" else float(match.group(1))
                    if isinstance(row.get("step"), (int, float)) and any(k in row for k in ("loss", "val_loss")):
                        row["event"] = "colab_log"
                        records.append(row)
        if not records:
            info = _run_info(run_dir)
            for item in info.get("upload", {}).get("records", []):
                if not isinstance(item.get("step"), (int, float)): continue
                try: timestamp = datetime.fromisoformat(str(item.get("created")).replace("Z", "+00:00")).timestamp()
                except (TypeError, ValueError): timestamp = None
                records.append({"step": item["step"], "timestamp": timestamp, "event": "upload_record"})
        series = {}
        profile_rows = []
        for key in requested:
            points = []
            for row in records:
                nested = row.get("profil") if isinstance(row.get("profil"), dict) else row
                value = row.get(key)
                if key == "tok_s" and value is None:
                    value = nested.get("end_to_end_tok_s")
                elif key == "peak_mem_mb" and value is None:
                    value = nested.get("gpu_run_peak_allocated_mb", nested.get("gpu_max_allocated_mb"))
                elif key in phase_keys:
                    phases = nested.get("phase_seconds") if isinstance(nested.get("phase_seconds"), dict) else {}
                    value = phases.get(phase_keys[key])
                elif key == "cpu_util_pct" and value is None:
                    value = nested.get("cpu_util_pct")
                elif key == "upload_s":
                    value = None
                elif key == "profil" and row.get("event") == "profil":
                    profile_rows.append({"step": row.get("step"), "values": nested})
                    continue
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    point = {"step": row.get("step"), "value": value}
                    if isinstance(row.get("timestamp"), (int, float)): point["timestamp"] = row["timestamp"]
                    points.append(point)
            series[key] = points if len(points) <= limit else [
                points[round(i * (len(points) - 1) / (limit - 1))] for i in range(limit)
            ] if limit > 1 else [points[-1]]
        if "profil" in requested:
            series["profil"] = profile_rows if len(profile_rows) <= limit else [
                profile_rows[round(i * (len(profile_rows) - 1) / (limit - 1))] for i in range(limit)
            ] if limit > 1 else [profile_rows[-1]]

        info = _run_info(run_dir)
        upload = info.get("upload") or {}
        upload_seconds = next((upload.get(field) for field in
            ("son_yukleme_suresi_s", "checkpoint_upload_seconds", "upload_seconds", "upload_duration_s")
            if isinstance(upload.get(field), (int, float)) and not isinstance(upload.get(field), bool)), None)
        if "upload_s" in requested and upload_seconds is not None:
            step = upload.get("son_adim", upload.get("step"))
            series["upload_s"] = [{"step": step, "value": upload_seconds}]
        data_state = info.get("data_state") or {}
        train_data = data_state.get("train") if isinstance(data_state.get("train"), dict) else data_state
        source_consumption = train_data.get("source_consumption") if isinstance(train_data, dict) else None
        if not isinstance(source_consumption, dict) and isinstance(train_data, dict):
            names, streams = train_data.get("names"), train_data.get("streams")
            if isinstance(names, list) and isinstance(streams, list):
                combined = {}
                for name, stream in zip(names, streams):
                    consumed = stream.get("source_consumption") if isinstance(stream, dict) else None
                    if isinstance(consumed, dict):
                        for source, count in consumed.items():
                            if isinstance(count, (int, float)) and not isinstance(count, bool):
                                combined[source] = combined.get(source, 0) + count
                    elif isinstance(consumed, (int, float)) and not isinstance(consumed, bool):
                        combined[str(name)] = combined.get(str(name), 0) + consumed
                source_consumption = combined or None
        train_cfg = info.get("training_config") or {}
        target_steps = train_cfg.get("total_steps")
        speed_steps_s = None
        eta_seconds = None
        if isinstance(target_steps, (int, float)) and records:
            prof = [r for r in records if r.get("event") == "profil" and
                    isinstance(r.get("end_to_end_wall_s"), (int, float)) and isinstance(r.get("step"), (int, float))]
            if len(prof) >= 2:
                elapsed = prof[-1]["end_to_end_wall_s"] - prof[0]["end_to_end_wall_s"]
                step_delta = prof[-1]["step"] - prof[0]["step"]
                if elapsed > 0 and step_delta > 0:
                    speed_steps_s = step_delta / elapsed
                    eta_seconds = max(0, int((target_steps - prof[-1]["step"]) * elapsed / step_delta))
        if speed_steps_s is None:
            dated = [r for r in records if isinstance(r.get("step"), (int, float)) and
                     isinstance(r.get("timestamp"), (int, float))]
            if len(dated) >= 2:
                elapsed = dated[-1]["timestamp"] - dated[0]["timestamp"]
                delta = dated[-1]["step"] - dated[0]["step"]
                if elapsed > 0 and delta > 0:
                    speed_steps_s = delta / elapsed
                    if isinstance(target_steps, (int, float)):
                        eta_seconds = max(0, int((target_steps - dated[-1]["step"]) / speed_steps_s))
        eta_at = datetime.now(timezone.utc).timestamp() + eta_seconds if eta_seconds is not None else None
        eta_text = datetime.fromtimestamp(eta_at, timezone.utc).isoformat() if eta_at is not None else "bilinmiyor"
        profile_name = info.get("meta", {}).get("hardware_profile") or info.get("meta", {}).get("hw_profile")
        hourly = os.environ.get("NYXZOS_HOURLY_CREDIT")
        cost = "bilinmiyor"
        try:
            if profile_name and hourly and eta_seconds is not None:
                cost = {"hardware_profile": str(profile_name), "hourly_credit": float(hourly),
                        "remaining_credit": float(hourly) * eta_seconds / 3600.0}
        except ValueError:
            pass
        return {"run": info["name"], "series": series, "eta": eta_text, "eta_seconds": eta_seconds,
                "steps_per_second": speed_steps_s,
                "cost_estimate": cost, "growth_events": info.get("growth_history") or [],
                "data_sources": source_consumption if isinstance(source_consumption, dict) and source_consumption else None,
                "upload": {"last_upload": upload.get("son_yukleme_zamani", upload.get("last_upload")),
                           "last_verified": upload.get("son_dogrulama_zamani", upload.get("verified")),
                           "duration_s": upload_seconds}}

    def _expert_snapshot():
        """Cache live availability and optional per-run metadata from Brain config."""
        nonlocal expert_status_cache, expert_details_cache
        with expert_status_lock:
            if expert_status_cache is not None and expert_details_cache is not None:
                return expert_status_cache, expert_details_cache
            try:
                brain = configured_brain()
                provider = getattr(brain, "available_experts", None)
                raw = provider() if callable(provider) else AVAILABLE
                if isinstance(raw, dict):
                    keys = {str(key) for key, value in raw.items()
                            if value is True or value == "hazir" or
                            (isinstance(value, dict) and value.get("status") == "hazir")}
                else:
                    keys = set()
                    for item in raw or ():
                        if isinstance(item, dict):
                            key = item.get("key") or item.get("expert")
                            status = item.get("status")
                            if key and (status is None or status == "hazir"):
                                keys.add(str(key))
                        else:
                            keys.add(str(item))
                expert_status_cache = keys
                raw_config = getattr(brain, "config", None) or {}
                run_specs = raw_config.get("experts", {}) if isinstance(raw_config, dict) else {}
                details = {}
                for key, spec in run_specs.items() if isinstance(run_specs, dict) else ():
                    spec = {"run": spec} if isinstance(spec, str) else (spec or {})
                    run_dir = spec.get("run") if isinstance(spec, dict) else None
                    if run_dir:
                        run_path = Path(run_dir).expanduser().resolve()
                        details[key] = {"run_dir": str(run_path),
                                        "params": _params_from_run(run_path, spec.get("ckpt")),
                                        "notes": spec.get("notes") or spec.get("note") or spec.get("known_gaps") or
                                                spec.get("eksikler")}
                expert_details_cache = details
            except Exception:
                expert_status_cache = set(AVAILABLE)
                expert_details_cache = {}
            return expert_status_cache, expert_details_cache

    def _expert_evaluations(expert_key, run_dir):
        if run_dir is None or not any(run_dir.is_relative_to(root) for root in runs_roots): return []
        found = []
        kinds = {"math_suite": ("math_suite", "math-suite"),
                 "dialog": ("dialog",), "chain": ("chain",),
                 "world_predict": ("world_predict", "world-predict", "world_predict_eval")}
        for root in runs_roots:
          for path in root.rglob("*.json"):
            # Never consume report files whose symlink target leaves the configured run root.
            try:
                resolved_path = path.resolve()
            except OSError:
                continue
            if path.is_symlink() or not resolved_path.is_relative_to(root):
                continue
            stem = path.stem.casefold()
            kind = next((name for name, markers in kinds.items() if any(marker in stem for marker in markers)), None)
            if kind is None and path.name in {"eval_report.json", "brain_e2e.json", "results.json"}:
                kind = "other"
            if kind is None: continue
            try:
                if path.stat().st_size > 2_000_000: continue
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(payload, dict): continue
            selected = None
            run_keys = {expert_key}
            try:
                run_keys.update({run_dir.name, run_dir.relative_to(_root_for_run(run_dir)).as_posix()})
            except (ValueError, TypeError):
                pass
            for group_name in ("experts", "by_expert", "runs"):
                group = payload.get(group_name)
                match_key = next((candidate for candidate in run_keys if isinstance(group, dict) and candidate in group), None)
                if match_key is not None:
                    selected = group[match_key]
                    break
            if selected is None and (payload.get("expert") == expert_key or expert_key in str(path.parts)):
                selected = payload.get("metrics", payload)
            if selected is not None:
                root = _root_for_run(path.parent)
                if root is None: continue
                stamp = payload.get("timestamp") or payload.get("created_at") or payload.get("date")
                if not stamp:
                    try: stamp = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat()
                    except OSError: stamp = None
                command = payload.get("command") or payload.get("cmd")
                found.append({"kind": kind, "file": f"@{runs_roots.index(root)}/{path.relative_to(root).as_posix()}" if root != runs_root else path.relative_to(root).as_posix(),
                              "date": stamp, "command": command or "veri yok", "result": selected,
                              "_mtime": path.stat().st_mtime})
        latest = {}
        for row in found:
            key = row["kind"]
            if key not in latest or row["_mtime"] > latest[key]["_mtime"]: latest[key] = row
        return [{k: v for k, v in row.items() if k != "_mtime"} for row in latest.values()]

    def _expert_history(run_dir, info):
        if run_dir is None or not any(run_dir.is_relative_to(root) for root in runs_roots): return {}
        parent_chain, seen, current = [], {run_dir.resolve()}, info.get("parent")
        while isinstance(current, (str, dict)) and len(parent_chain) < 20:
            parent = current.get("run") or current.get("path") if isinstance(current, dict) else current
            if not parent: break
            candidate = Path(parent).expanduser()
            if not candidate.is_absolute(): candidate = run_dir.parent / candidate
            candidate = candidate.resolve()
            root = _root_for_run(candidate)
            if root is None or candidate in seen: break
            seen.add(candidate)
            parent_info = _run_info(candidate) if candidate.is_dir() else {}
            parent_chain.append({"run": candidate.relative_to(root).as_posix(), "step": parent_info.get("step"),
                                 "tokens": parent_info.get("total_tokens")})
            current = parent_info.get("parent")
        trials = []
        for path in (run_dir / "growth_trials.jsonl", run_dir.parent / "growth_trials.jsonl"):
            try:
                for line in path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        item = json.loads(line)
                        if isinstance(item, dict) and (item.get("accepted") is False or
                                item.get("status") in {"failed", "rejected", "basarisiz", "reddedildi"} or
                                item.get("event") in {"growth_rejected", "growth_preservation_failed", "trial_cancelled"}):
                            trials.append(item)
            except (OSError, ValueError): pass
        return {"parent_chain": parent_chain, "step": info.get("step"), "tokens": info.get("total_tokens"),
                "growth_events": info.get("growth_history", []), "failed_growth_trials": trials,
                "data_sources": {key: info.get("meta", {}).get(key) for key in ("dataset_id", "dataset_version", "data_resume")
                                 if info.get("meta", {}).get(key) is not None}}

    def _last_code_pass_at_1(run_dir):
        """Read the newest Hephaistos pass@1 metric from a run summary, if present."""
        if run_dir is None or not any(run_dir.is_relative_to(root) for root in runs_roots):
            return None
        candidates = [run_dir / "ozet.json", run_dir.parent / "ozet.json"]
        found = []
        for path in dict.fromkeys(p.resolve() for p in candidates):
            if not path.is_file() or not any(path.is_relative_to(root) for root in runs_roots):
                continue
            try:
                if path.stat().st_size > 2_000_000:
                    continue
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(payload, dict):
                continue
            stack = [payload]
            while stack:
                current = stack.pop()
                if not isinstance(current, dict):
                    continue
                value = current.get("pass_at_1_pct")
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    found.append((path.stat().st_mtime, {"pct": value,
                        "set": current.get("set") or current.get("split") or "veri yok",
                        "file": path.relative_to(_root_for_run(path)).as_posix(),
                        "date": payload.get("timestamp") or payload.get("created_at") or payload.get("date")}))
                    break
                stack.extend(value for value in current.values() if isinstance(value, dict))
        return max(found, key=lambda item: item[0])[1] if found else None

    def _experts_data():
        ready, details = _expert_snapshot()
        experts = []
        for key, name in DISPLAY_NAMES.items():
            detail = details.get(key, {})
            run_path = Path(detail["run_dir"]).resolve() if detail.get("run_dir") else None
            safe_path = run_path if run_path is not None and run_path.is_relative_to(runs_root) else None
            info = _run_info(safe_path) if safe_path is not None and safe_path.is_dir() else {}
            experts.append({"key": key, "name": name, "status": "hazir" if key in ready else "henuz_egitilmedi",
                            "architecture": info.get("model_config") or {},
                            "params": info.get("params", detail.get("params")),
                            "last_training": {"step": info.get("step"), "checkpoint": info.get("last_checkpoint")},
                            "training_history": _expert_history(safe_path, info),
                            "source": info.get("source", "veri yok"),
                            "eval_results": _expert_evaluations(key, safe_path) if safe_path is not None else [],
                            "last_pass_at_1": _last_code_pass_at_1(safe_path) if key == "kod" else None,
                            "known_gaps": detail.get("notes") or "veri yok"})
        return experts

    def available_expert_keys():
        """Use Brain's live capability report when available; otherwise retain names.AVAILABLE."""
        return _expert_snapshot()[0]
    static_root = Path(static_dir).resolve()
    class Handler(BaseHTTPRequestHandler):
        timeout = 10
        def _json(self, status, value):
            body = json.dumps(value, ensure_ascii=False).encode()
            self.send_response(status); self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        def _check_local_csrf(self):
            host_hdr = (self.headers.get("Host") or "").strip()
            if host_hdr:
                parsed_host = urlsplit(f"http://{host_hdr}").hostname
                if parsed_host not in _local_hosts:
                    self._json(403, {"error": "Yalnız yerel Host kabul edilir"})
                    return False
            origin = (self.headers.get("Origin") or "").strip()
            if origin:
                parsed_origin = urlsplit(origin)
                if (parsed_origin.scheme != "http"
                        or parsed_origin.hostname not in _local_hosts
                        or (parsed_origin.port is not None and parsed_origin.port != server.server_port)):
                    self._json(403, {"error": "Yalnız yerel Origin kabul edilir"})
                    return False
            content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
            requested_with = (self.headers.get("X-Nyxzos-Requested-With") or "").strip()
            if content_type != "application/json" and not requested_with:
                self._json(400, {"error": "POST/PATCH/DELETE/PUT isteklerinde Content-Type: application/json veya X-Nyxzos-Requested-With başlığı zorunludur"})
                return False
            return True
        def _body(self):
            try:
                if self.headers.get_all("Transfer-Encoding"):
                    raise ValueError("Transfer-Encoding desteklenmiyor")
                if len(self.headers.get_all("Content-Length") or []) > 1:
                    raise ValueError("Birden fazla Content-Length kabul edilmez")
                raw_length = self.headers.get("Content-Length", "0")
                n = int(raw_length)
                if n < 0:
                    raise ValueError("Content-Length negatif olamaz")
                if n > 1_000_000:
                    raise PayloadTooLarge("İstek gövdesi 1 MB sınırını aşıyor")
                content_type = self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower()
                if n and content_type != "application/json":
                    raise ValueError("İstek gövdesi application/json olmalı")
                data = json.loads(self.rfile.read(n) or b"{}")
                if not isinstance(data, dict): raise ValueError("JSON nesnesi gerekli")
                return data
            except PayloadTooLarge:
                raise
            except (ValueError, json.JSONDecodeError, UnicodeDecodeError) as e:
                if str(e) in ("Content-Length negatif olamaz", "İstek gövdesi application/json olmalı",
                              "Transfer-Encoding desteklenmiyor", "Birden fazla Content-Length kabul edilmez"):
                    raise
                raise ValueError("Geçersiz JSON isteği") from e
        def _donate_chat(self, chat_id, data):
            if data.get("consent") is not True:
                return self._json(400, {"error": "Açık bağış izni için consent: true gerekli"})
            author = data.get("author")
            topic = data.get("topic")
            if not isinstance(author, str) or not author.strip():
                return self._json(400, {"error": "Takma ad gerekli"})
            if not isinstance(topic, str) or not topic.strip():
                return self._json(400, {"error": "Konu gerekli"})
            if len(author) > 200 or len(topic) > 200:
                return self._json(400, {"error": "Takma ad ve konu en fazla 200 karakter olabilir"})
            if not store.get_chat(chat_id):
                return self._json(404, {"error": "Sohbet bulunamadı"})

            try:
                from nyxzos.collect.donations import _get_cleaner
                cleaner = getattr(brain_factory, "donation_cleaner", None) or _get_cleaner()
                clean_author, author_pii = cleaner(author.strip(), mask_pii_enabled=True)
                clean_topic, topic_pii = cleaner(topic.strip(), mask_pii_enabled=True)
                if not clean_author.strip() or not clean_topic.strip():
                    return self._json(400, {"error": "PII temizliği sonrası takma ad veya konu boş kaldı"})

                human_turns, model_turns = [], []
                pii_masked = sum(int(value) for value in author_pii.values()) + sum(int(value) for value in topic_pii.values())
                for message in store.messages(chat_id):
                    role = message.get("role")
                    content = message.get("content")
                    if role not in ("user", "assistant") or not isinstance(content, str) or not content.strip():
                        continue
                    clean_content, counts = cleaner(content, mask_pii_enabled=True)
                    pii_masked += sum(int(value) for value in counts.values())
                    if not clean_content.strip():
                        continue
                    item = {"role": role, "content": clean_content}
                    (human_turns if role == "user" else model_turns).append(item)
                if not human_turns:
                    return self._json(400, {"error": "Bağışlanacak kullanıcı mesajı bulunamadı"})

                from datetime import date
                human_record = {
                    "messages": human_turns,
                    "meta": {"author_alias": clean_author.strip(), "license": "CC BY 4.0", "consent": True,
                             "topic": clean_topic.strip(), "date": date.today().isoformat(), "origin": "human",
                             "source": "ui_chat", "source_chat_id": chat_id, "human_only": True},
                }
                records = [(donation_path, human_record)]
                if model_turns:
                    records.append((model_donation_path, {
                        "messages": model_turns,
                        "meta": {"topic": clean_topic.strip(), "date": date.today().isoformat(),
                                 "origin": "model", "source": "ui_chat", "source_chat_id": chat_id},
                    }))
                with donation_lock:
                    for path, record in records:
                        path.parent.mkdir(parents=True, exist_ok=True)
                        with path.open("a", encoding="utf-8") as output:
                            output.write(json.dumps(record, ensure_ascii=False) + "\n")
                return self._json(200, {"status": "ok", "human_turns": len(human_turns),
                                        "model_turns": len(model_turns), "pii_masked": pii_masked})
            except Exception as exc:
                return self._json(500, {"error": f"Sohbet bağışı kaydedilemedi: {exc}"})
        def _export_chat(self, chat_id, query):
            export_format = query.get("format", [""])[0].lower()
            if export_format not in {"md", "json"}:
                return self._json(400, {"error": "format 'md' veya 'json' olmalı"})
            chat = store.get_chat(chat_id)
            if not chat:
                return self._json(404, {"error": "Sohbet bulunamadı"})
            messages = store.messages(chat_id)
            safe_id = re.sub(r"[^A-Za-z0-9_-]", "_", str(chat_id))[:80] or "sohbet"
            if export_format == "json":
                payload = json.dumps({"chat": {"id": chat["id"], "title": chat["title"]},
                                      "messages": messages}, ensure_ascii=False, indent=2) + "\n"
                content_type = "application/json; charset=utf-8"
            else:
                lines = ["# " + str(chat["title"]), ""]
                for message in messages:
                    role = message.get("role")
                    speaker = message.get("speaker") if role == "assistant" else "Kullanici"
                    speaker = speaker or "Nyx"
                    status = message.get("status")
                    heading = f"## [{speaker}]" + (f" [{status}]" if status else "")
                    lines.extend([heading, "", str(message.get("content") or ""), ""])
                payload = "\n".join(lines)
                content_type = "text/markdown; charset=utf-8"
            body = payload.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Disposition", f'attachment; filename="nyxzos-{safe_id}.{export_format}"')
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)
        def do_GET(self):
            parsed = urlsplit(self.path)
            path = parsed.path
            if path == "/":
                return self._static("index.html")
            if path.startswith("/static/"):
                return self._static(path[len("/static/"):])
            if path == "/api/human-eval":
                query = parse_qs(parsed.query, keep_blank_values=True)
                payload = human_eval_payload(query.get("session_id", [""])[0] or None)
                return self._json(200, payload) if payload is not None else self._json(404, {"error": "Değerlendirme oturumu bulunamadı"})
            if path == "/api/sft-pilot":
                try:
                    return self._json(200, sft_pilot.payload())
                except (OSError, ValueError) as exc:
                    return self._json(500, {"error": f"SFT pilot okunamadı: {exc}"})
            if path == "/api/sft-batches":
                try:
                    return self._json(200, sft_batches.payload())
                except (OSError, ValueError) as exc:
                    return self._json(500, {"error": f"SFT partileri okunamadı: {exc}"})
            if path == "/api/memory":
                query = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
                q = query.get("q", [""])[0]
                kind = query.get("tur", [""])[0] or None
                namespace = query.get("ns", ["user"])[0] or "user"
                try:
                    limit = int(query.get("limit", ["20"])[0] or "20")
                except ValueError:
                    return self._json(400, {"error": "limit tam sayı olmalı"})
                if not 1 <= limit <= 100:
                    return self._json(400, {"error": "limit 1–100 aralığında olmalı"})
                if namespace not in {"user", "research"}:
                    return self._json(400, {"error": "ns user veya research olmalı"})
                try:
                    memory = memory_resource()
                    if memory is None:
                        return self._json(200, {"query": q, "limit": limit, "tur": kind, "ns": namespace, "records": []})
                    if q.strip():
                        try:
                            records = memory.search(q, k=limit, kind=kind, namespace=namespace)
                        except TypeError:
                            # Eski üçüncü taraf/sahte store arayüzü q,k ile uyumlu kalır.
                            records = memory.search(q, k=limit)
                            records = [record for record in records
                                       if (namespace is None or "namespace" not in record or record.get("namespace") == namespace)
                                       and (kind is None or record.get("kind") == kind)]
                    else:
                        records = memory.list_records(namespace=namespace, kind=kind, limit=limit)
                    return self._json(200, {"query": q, "limit": limit, "tur": kind, "ns": namespace, "records": records})
                except ValueError as exc:
                    return self._json(400, {"error": str(exc)})
                except Exception as exc:
                    return self._json(500, {"error": f"Bellek okunamadı: {exc}"})
            if path == "/api/memory/export":
                try:
                    memory = memory_resource()
                    records = memory.export_namespace("user") if memory is not None else []
                    payload = json.dumps({"namespace": "user", "records": records}, ensure_ascii=False, indent=2) + "\n"
                    body = payload.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Disposition", 'attachment; filename="nyxzos-user-memory.json"')
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("X-Content-Type-Options", "nosniff")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                except Exception as exc:
                    return self._json(500, {"error": f"Kullanıcı belleği dışa aktarılamadı: {exc}"})
            if path == "/api/persona":
                try:
                    payload = persona.get()
                    payload["history"] = persona.history()
                    payload["summary"] = persona.summary()
                    return self._json(200, payload)
                except Exception as exc:
                    return self._json(500, {"error": f"Persona okunamadı: {exc}"})
            if path == "/api/curiosity":
                try:
                    brain = configured_brain()
                    queue = curiosity_resource(brain)
                    if queue is None:
                        return self._json(200, {"enabled": False, "stats": None, "items": [],
                                                "parked": [], "logs": []})
                    raw_items = getattr(queue, "_items", None)
                    items = list(raw_items.values()) if isinstance(raw_items, dict) else list(getattr(queue, "items", []) or [])
                    items.sort(key=lambda item: str(getattr(item, "updated_at", "")), reverse=True)
                    public = [item.to_public_dict() if callable(getattr(item, "to_public_dict", None))
                              else dict(item) for item in items]
                    parked = [item for item in public if item.get("status") == "parked_unlearnable"]
                    logs = []
                    log_entry = getattr(queue, "log_entry", None)
                    if callable(log_entry):
                        for item in items[:20]:
                            item_id = getattr(item, "item_id", None) or getattr(item, "id", None)
                            if item_id is not None:
                                try: logs.append(log_entry(item_id))
                                except (KeyError, ValueError): pass
                    else:
                        logs = list(getattr(queue, "logs", []) or [])[-20:]
                    stats = queue.stats() if callable(getattr(queue, "stats", None)) else {}
                    return self._json(200, {"enabled": True, "stats": stats, "items": public,
                                            "parked": parked, "logs": logs})
                except Exception as exc:
                    return self._json(500, {"error": f"Merak kuyruğu okunamadı: {exc}"})
            if path == "/api/research/notifications":
                query = parse_qs(parsed.query, keep_blank_values=True)
                loop = pandora_resource()
                if loop is None:
                    return self._json(200, {"enabled": False, "events": [], "now": time.time()})
                try:
                    since = float(query.get("since", ["0"])[0] or 0)
                except ValueError:
                    return self._json(400, {"error": "since sayı olmalı"})
                events = [{k: e.get(k) for k in ("id", "question", "status", "method", "time", "uyusan_kaynak")}
                          for e in loop.notifications(since)]
                return self._json(200, {"enabled": True, "events": events, "now": time.time(),
                                        "pending": len(loop.pending()), "used": loop.used, "budget": loop.budget,
                                        "web": loop.web_enabled})
            if path == "/api/research":
                query = parse_qs(parsed.query, keep_blank_values=True)
                try:
                    limit = int(query.get("limit", ["50"])[0] or "50")
                    journal = research_resource(configured_brain())
                    entries = journal.list(limit=limit, status=query.get("status", [""])[0] or None,
                                           query=query.get("q", [""])[0])
                    return self._json(200, {"entries": entries, "limit": limit})
                except ValueError as exc:
                    return self._json(400, {"error": str(exc)})
                except Exception as exc:
                    return self._json(500, {"error": f"Araştırma günlüğü okunamadı: {exc}"})
            if len(path.strip("/").split("/")) == 3 and path.startswith("/api/research/"):
                research_id = unquote(path.strip("/").split("/", 2)[2])
                try:
                    entry = research_resource(configured_brain()).get(research_id)
                    return self._json(200, {"entry": entry}) if entry else self._json(404, {"error": "Araştırma kaydı bulunamadı"})
                except Exception as exc:
                    return self._json(500, {"error": f"Araştırma kaydı okunamadı: {exc}"})
            if path == "/api/chats": return self._json(200, store.chats())
            if path == "/api/runs":
                return self._json(200, {"runs": _list_runs()})
            if path == "/api/experts":
                return self._json(200, {"experts": _experts_data()})
            parts = path.strip("/").split("/")
            if len(parts) >= 4 and parts[0] == "api" and parts[1] == "runs" and parts[-1] == "series":
                run_name = "/".join(unquote(part) for part in parts[2:-1])
                run_dir = _safe_run(run_name)
                if run_dir is None:
                    return self._json(404, {"error": "Run bulunamadı"})
                query = parse_qs(parsed.query, keep_blank_values=True)
                keys = query.get("keys", ["loss,val_loss,tok_s,peak_mem_mb,profil"])[0].split(",")
                try:
                    limit = int(query.get("limit", ["120"])[0] or "120")
                except ValueError:
                    return self._json(400, {"error": "limit tam sayı olmalı"})
                if not 1 <= limit <= 1000:
                    return self._json(400, {"error": "limit 1–1000 aralığında olmalı"})
                return self._json(200, _run_series(run_dir, keys, limit))
            if len(parts) == 4 and parts[0] == "api" and parts[1] == "chats" and parts[3] == "export":
                return self._export_chat(parts[2], parse_qs(parsed.query, keep_blank_values=True))
            if path == "/api/settings":
                settings = store.settings(); settings.setdefault("router", "rules")
                return self._json(200, settings)
            if path == "/api/stats":
                stats = store.stats()
                stats.setdefault("mnemosyne_records", self._memory_stats())
                stats.setdefault("model", brain_factory.model_summary() if hasattr(brain_factory, "model_summary") else "yerel")
                stats.setdefault("tok_s_last", 0)
                ready, details = _expert_snapshot()
                experts = stats.get("experts")
                if not isinstance(experts, list):
                    experts = [{"key": k, "name": v} for k, v in DISPLAY_NAMES.items()]
                enriched = []
                for item in experts:
                    if not isinstance(item, dict):
                        continue
                    expert = dict(item)
                    key = expert.get("key")
                    expert.setdefault("status", "hazir" if key in ready else "henuz_egitilmedi")
                    detail = details.get(key, {})
                    expert["params"] = detail.get("params")
                    raw_run = detail.get("run_dir")
                    if raw_run:
                        try:
                            resolved_run = Path(raw_run).expanduser().resolve()
                            root = _root_for_run(resolved_run)
                            expert["run_dir"] = resolved_run.relative_to(root).as_posix() if root else resolved_run.name
                        except (OSError, ValueError, TypeError):
                            expert["run_dir"] = None
                    else:
                        expert["run_dir"] = None
                    enriched.append(expert)
                stats["experts"] = enriched
                return self._json(200, stats)
            parts = path.strip("/").split("/")
            if len(parts) == 4 and parts[0] == "api" and parts[1] == "chats" and parts[3] == "messages":
                if not store.get_chat(parts[2]): return self._json(404, {"error":"Sohbet bulunamadı"})
                return self._json(200, store.messages(parts[2]))
            return self._json(404, {"error":"Bulunamadı"})
        def _static(self, relative):
            target = (static_root / relative).resolve()
            if not target.is_relative_to(static_root): return self._json(404, {"error":"Bulunamadı"})
            if not target.is_file(): return self._json(404, {"error":"Dosya bulunamadı"})
            body = target.read_bytes(); self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(target.name)[0] or "application/octet-stream")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        def do_POST(self):
            if not self._check_local_csrf():
                return
            path=urlsplit(self.path).path
            try: data=self._body()
            except PayloadTooLarge as e: return self._json(413,{"error":str(e)})
            except ValueError as e: return self._json(400,{"error":str(e)})
            if path == "/api/memory/research/delete/prepare":
                if not isinstance(data, dict) or set(data) != {"id"} or not isinstance(data.get("id"), str) or not data["id"].strip():
                    return self._json(400, {"error": "Hazırlık isteği yalnız geçerli bir id içermelidir"})
                rid = data["id"].strip()
                memory = memory_resource()
                if memory is None:
                    return self._json(404, {"error": "Bellek kaydı bulunamadı"})
                ns = _memory_record_namespace(memory, rid)
                if ns is None:
                    return self._json(404, {"error": "Bellek kaydı bulunamadı"})
                if ns != "research":
                    return self._json(400, {"error": "Bu uç yalnız research namespace kayıtları içindir"})
                token = secrets.token_urlsafe(32)
                with research_delete_lock:
                    now = time.monotonic()
                    for old_tok in [k for k, (_, exp) in research_delete_tokens.items() if exp < now]:
                        research_delete_tokens.pop(old_tok, None)
                    research_delete_tokens[token] = (rid, now + 300.0)
                return self._json(200, {
                    "confirmation_token": token,
                    "id": rid,
                    "confirm_text": f"ARASTIRMA KAYDINI SIL {rid}",
                    "expires_in_s": 300,
                    "warning": "Geri alınamaz: doğrulanmış research kaydı kalıcı silinecek.",
                })
            if path == "/api/memory/research/delete":
                rid = data.get("id")
                token = data.get("confirmation_token")
                phrase = data.get("confirm_text")
                if not isinstance(rid, str) or not rid.strip() or not isinstance(token, str) or not isinstance(phrase, str):
                    return self._json(400, {"error": "id, confirmation_token ve confirm_text gerekli"})
                rid = rid.strip()
                if phrase != f"ARASTIRMA KAYDINI SIL {rid}":
                    return self._json(400, {"error": "Onay metni eşleşmiyor"})
                with research_delete_lock:
                    entry = research_delete_tokens.pop(token, None)
                if entry is None or entry[0] != rid or entry[1] < time.monotonic():
                    return self._json(403, {"error": "Onay belirteci geçersiz veya süresi dolmuş; yeniden hazırlayın"})
                memory = memory_resource()
                if memory is None or _memory_record_namespace(memory, rid) != "research":
                    return self._json(404, {"error": "Araştırma kaydı bulunamadı"})
                try:
                    ok = memory.delete(rid)
                    return self._json(200, {"ok": True, "id": rid, "namespace": "research"}) if ok else self._json(404, {"error": "Araştırma kaydı bulunamadı"})
                except Exception as exc:
                    return self._json(500, {"error": f"Araştırma kaydı silinemedi: {exc}"})
            if path == "/api/memory/wipe/prepare":
                if data:
                    return self._json(400, {"error": "Hazırlık isteği boş JSON nesnesi olmalı"})
                token = secrets.token_urlsafe(32)
                with memory_wipe_lock:
                    now = time.monotonic()
                    memory_wipe_tokens.clear()
                    memory_wipe_tokens[token] = now + 300.0
                return self._json(200, {"confirmation_token": token, "expires_in_s": 300,
                                        "warning": "Geri alınamaz: yalnız user namespace kayıtları kalıcı silinecek."})
            if path == "/api/memory/wipe":
                token = data.get("confirmation_token")
                phrase = data.get("confirm_text")
                if not isinstance(token, str) or not isinstance(phrase, str):
                    return self._json(400, {"error": "Onay belirteci ve confirm_text gerekli"})
                if phrase != "KULLANICI HAFIZASINI SIL":
                    return self._json(400, {"error": "Onay metni eşleşmiyor"})
                with memory_wipe_lock:
                    expires = memory_wipe_tokens.pop(token, None)
                if expires is None or expires < time.monotonic():
                    return self._json(403, {"error": "Onay belirteci geçersiz veya süresi dolmuş; yeniden hazırlayın"})
                try:
                    memory = memory_resource()
                    result = memory.wipe_namespace("user") if memory is not None else {"deleted": 0, "archived_deleted": 0}
                    return self._json(200, {"ok": True, "namespace": "user", **result})
                except Exception as exc:
                    return self._json(500, {"error": f"Kullanıcı belleği silinemedi: {exc}"})
            if path == "/api/persona/rollback":
                if not isinstance(data, dict) or set(data) - {"version"}:
                    return self._json(400, {"error": "yalnız isteğe bağlı version alanı kabul edilir"})
                try:
                    result = persona.rollback(data.get("version"))
                    result["history"] = persona.history()
                    result["summary"] = persona.summary()
                    return self._json(200, result)
                except ValueError as exc:
                    return self._json(400, {"error": str(exc)})
                except Exception as exc:
                    return self._json(500, {"error": f"Persona geri alınamadı: {exc}"})
            if path == "/api/research/enqueue":
                if not isinstance(data, dict) or set(data) - {"question"} or not isinstance(data.get("question"), str) \
                        or not data["question"].strip():
                    return self._json(400, {"error": "yalnız boş olmayan question alanı kabul edilir"})
                if len(data["question"]) > 10_000:
                    return self._json(400, {"error": "question en fazla 10000 karakter olabilir"})
                loop = pandora_resource()
                if loop is None:
                    return self._json(409, {"error": "Pandora kapalı: brain.yaml'da pandora: ve memory_db gerekli"})
                try:
                    info = loop.enqueue(data["question"][:500], score=0.6, origin="ui")
                except ValueError as exc:
                    return self._json(400, {"error": str(exc)})
                if shared_pandora["worker"] is not None:
                    shared_pandora["worker"].wake()
                return self._json(200, info)
            if path == "/api/human-eval/import":
                try:
                    source_name, items, mode = _human_eval_import(data)
                    session_id = store.create_human_eval(source_name, items, mode=mode)
                    return self._json(201, {"session_id": session_id, "mode": mode, "total": len(items)})
                except (ValueError, csv.Error) as exc:
                    return self._json(400, {"error": str(exc)})
                except Exception as exc:
                    return self._json(500, {"error": f"Değerlendirme dosyası yüklenemedi: {exc}"})
            parts=path.strip("/").split("/")
            if len(parts) == 5 and parts[:2] == ["api", "human-eval"] and parts[3] == "items":
                session_id, item_id = unquote(parts[2]), unquote(parts[4])
                mode = store.human_eval_mode(session_id)
                if mode is None:
                    return self._json(404, {"error": "Değerlendirme oturumu bulunamadı"})
                fluency_a, accuracy_a = data.get("fluency_a"), data.get("accuracy_a")
                fluency_b, accuracy_b = data.get("fluency_b"), data.get("accuracy_b")
                preference, note = data.get("preference"), data.get("note", "")
                required = [fluency_a, accuracy_a] + ([fluency_b, accuracy_b] if mode == "pair" else [])
                if any(not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 5 for value in required):
                    return self._json(400, {"error": "Akıcılık ve doğruluk puanları 1–5 tamsayı olmalı"})
                if mode == "pair" and preference not in {"a", "b", "tie"}:
                    return self._json(400, {"error": "Tercih A, B veya eşit olmalı"})
                if not isinstance(note, str) or len(note) > 2000:
                    return self._json(400, {"error": "Not metin ve en fazla 2.000 karakter olmalı"})
                if not store.save_human_eval_review(session_id, item_id, fluency_a=fluency_a, accuracy_a=accuracy_a,
                                                    fluency_b=fluency_b, accuracy_b=accuracy_b,
                                                    preference=preference, note=note.strip()):
                    return self._json(404, {"error": "Değerlendirme örneği bulunamadı"})
                return self._json(200, human_eval_payload(session_id))
            if path=="/api/chats":
                if "title" in data and not isinstance(data["title"],str): return self._json(400,{"error":"title metin olmalı"})
                if len(data.get("title", "Yeni sohbet")) > 200: return self._json(400,{"error":"title en fazla 200 karakter olabilir"})
                return self._json(201,store.create_chat(data.get("title","Yeni sohbet")))
            if len(parts)==4 and parts[0]=="api" and parts[1]=="chats" and parts[3]=="messages":
                cid=parts[2]
                if not store.get_chat(cid): return self._json(404,{"error":"Sohbet bulunamadı"})
                content=data.get("content")
                if not isinstance(content,str) or not content.strip(): return self._json(400,{"error":"content metin olmalı"})
                if len(content) > 20_000: return self._json(400,{"error":"content en fazla 20.000 karakter olabilir"})
                return self._stream(cid,content)
            if len(parts)==6 and parts[0]=="api" and parts[1]=="chats" and parts[3]=="messages" and parts[5]=="feedback":
                cid, mid = parts[2], parts[4]
                if not store.get_chat(cid): return self._json(404,{"error":"Sohbet bulunamadı"})
                rating, note = data.get("rating"), data.get("note", "")
                if not isinstance(rating, str) or rating not in {"up", "down"}:
                    return self._json(400,{"error":"rating 'up' veya 'down' olmalı"})
                if not isinstance(note, str): return self._json(400,{"error":"note metin olmalı"})
                if len(note) > 500: return self._json(400,{"error":"note en fazla 500 karakter olabilir"})
                if not store.save_feedback(cid, mid, rating, note.strip()):
                    return self._json(404,{"error":"Asistan mesajı bulunamadı"})
                return self._json(200,{"ok":True,"rating":rating,"note":note.strip(),"approved_for_training":False})
            if len(parts)==4 and parts[0]=="api" and parts[1]=="chats" and parts[3]=="donate":
                return self._donate_chat(parts[2], data)
            return self._json(404,{"error":"Bulunamadı"})
        def do_DELETE(self):
            if not self._check_local_csrf():
                return
            parts=urlsplit(self.path).path.strip("/").split("/")
            if len(parts)==3 and parts[:2]==["api","memory"]:
                try:
                    memory=memory_resource()
                    if memory is None: return self._json(404,{"error":"Bellek kaydı bulunamadı"})
                    rid=unquote(parts[2])
                    ns = _memory_record_namespace(memory, rid)
                    if ns is None:
                        return self._json(404,{"error":"Bellek kaydı bulunamadı"})
                    if ns != "user":
                        return self._json(403,{"error":"Doğrulanmış araştırma (research) kayıtları doğrudan silinemez; 2 adımlı onay (/api/memory/research/delete/prepare) gerekir"})
                    return self._json(200,{"ok":True}) if memory.delete(rid) else self._json(404,{"error":"Bellek kaydı bulunamadı"})
                except Exception as exc:
                    return self._json(500,{"error":f"Bellek kaydı silinemedi: {exc}"})
            if len(parts)!=3 or parts[:2]!=["api","chats"]: return self._json(404,{"error":"Bulunamadı"})
            return self._json(200,{"ok":True}) if store.delete_chat(parts[2]) else self._json(404,{"error":"Sohbet bulunamadı"})
        def do_PATCH(self):
            if not self._check_local_csrf():
                return
            parts = urlsplit(self.path).path.strip("/").split("/")
            if len(parts) == 3 and parts[:2] == ["api", "sft-batches"]:
                try:
                    data = self._body()
                except PayloadTooLarge as exc:
                    return self._json(413, {"error": str(exc)})
                except ValueError as exc:
                    return self._json(400, {"error": str(exc)})
                try:
                    return self._json(200, sft_batches.update(unquote(parts[2]), data))
                except KeyError:
                    return self._json(404, {"error": "SFT partisi bulunamadı"})
                except ValueError as exc:
                    return self._json(400, {"error": str(exc)})
                except (OSError, RuntimeError) as exc:
                    return self._json(500, {"error": f"SFT parti kararı kaydedilemedi: {exc}"})
            if len(parts) == 3 and parts[:2] == ["api", "sft-pilot"]:
                try:
                    data = self._body()
                except PayloadTooLarge as exc:
                    return self._json(413, {"error": str(exc)})
                except ValueError as exc:
                    return self._json(400, {"error": str(exc)})
                try:
                    return self._json(200, sft_pilot.update(unquote(parts[2]), data))
                except KeyError:
                    return self._json(404, {"error": "SFT pilot kaydı bulunamadı"})
                except ValueError as exc:
                    return self._json(400, {"error": str(exc)})
                except (OSError, RuntimeError) as exc:
                    return self._json(500, {"error": f"SFT pilot kaydedilemedi: {exc}"})
            if parts == ["api", "persona"]:
                try:
                    data = self._body()
                except PayloadTooLarge as exc:
                    return self._json(413, {"error": str(exc)})
                except ValueError as exc:
                    return self._json(400, {"error": str(exc)})
                if not isinstance(data, dict):
                    return self._json(400, {"error": "JSON nesnesi gerekli"})
                explicit = data.pop("explicit", False)
                if not isinstance(explicit, bool):
                    return self._json(400, {"error": "explicit boolean olmalı"})
                if explicit is not True:
                    return self._json(400, {"error": "API üzerinden persona güncellemesi için explicit=true zorunludur"})
                source = data.pop("source", None)
                if source is not None and not isinstance(source, str):
                    return self._json(400, {"error": "source metin olmalı"})
                try:
                    result = persona.update(data, explicit=explicit, source=source)
                    result["history"] = persona.history()
                    result["summary"] = persona.summary()
                    return self._json(200, result)
                except (TypeError, ValueError) as exc:
                    return self._json(400, {"error": str(exc)})
                except Exception as exc:
                    return self._json(500, {"error": f"Persona güncellenemedi: {exc}"})
            if parts == ["api", "persona", "rollback"]:
                return self._json(405, {"error": "geri alma POST ile yapılır"})
            if len(parts) == 3 and parts[:2] == ["api", "chats"]:
                try:
                    data = self._body()
                except PayloadTooLarge as exc:
                    return self._json(413, {"error": str(exc)})
                except ValueError as exc:
                    return self._json(400, {"error": str(exc)})
                if not isinstance(data.get("title"), str) or not data["title"].strip():
                    return self._json(400, {"error": "title metin olmalı"})
                if len(data["title"]) > 200:
                    return self._json(400, {"error": "title en fazla 200 karakter olabilir"})
                chat = store.rename_chat(parts[2], data["title"])
                return self._json(200, chat) if chat else self._json(404, {"error": "Sohbet bulunamadı"})
            if len(parts) != 3 or parts[:2] != ["api", "memory"]:
                return self._json(404, {"error": "Bulunamadı"})
            try:
                data = self._body()
            except PayloadTooLarge as exc:
                return self._json(413, {"error": str(exc)})
            except ValueError as exc:
                return self._json(400, {"error": str(exc)})
            if not isinstance(data, dict):
                return self._json(400, {"error": "JSON nesnesi gerekli"})
            readonly_hits = sorted(set(data) & _readonly_memory_fields)
            if readonly_hits:
                return self._json(400, {"error": f"Salt okunur bellek alanları API üzerinden değiştirilemez: {', '.join(readonly_hits)}"})
            if any(isinstance(value, str) and len(value) > 10_000 for value in data.values()):
                return self._json(400, {"error": "Bellek alanları en fazla 10000 karakter olabilir"})
            memory = memory_resource()
            if memory is None:
                return self._json(404, {"error": "Bellek kaydı bulunamadı"})
            try:
                record = memory.update_record(unquote(parts[2]), **data)
                return self._json(200, record) if record else self._json(404, {"error": "Bellek kaydı bulunamadı"})
            except (TypeError, ValueError) as exc:
                return self._json(400, {"error": str(exc)})
            except Exception as exc:
                return self._json(500, {"error": f"Bellek kaydı güncellenemedi: {exc}"})
        def do_PUT(self):
            if not self._check_local_csrf():
                return
            if urlsplit(self.path).path!="/api/settings": return self._json(404,{"error":"Bulunamadı"})
            try: data=self._body()
            except PayloadTooLarge as e: return self._json(413,{"error":str(e)})
            except ValueError as e: return self._json(400,{"error":str(e)})
            valid={"tool_mode":{"arac","aracsiz"},"temperature":None,"max_new":None,
                   "memory":None,"curiosity":None,"router":{"rules","learned"},
                   "repetition_penalty":None,"no_repeat_ngram_size":None,"top_p":None,"min_new_tokens":None}
            for k,v in data.items():
                if k not in valid: return self._json(400,{"error":f"Bilinmeyen ayar: {k}"})
                if k=="tool_mode" and v not in valid[k]: return self._json(400,{"error":"tool_mode geçersiz"})
                if k=="router" and v not in valid[k]: return self._json(400,{"error":"router 'rules' veya 'learned' olmalı"})
                if k=="router" and v=="learned" and not getattr(brain_factory,"learned_router_available",False):
                    return self._json(400,{"error":"learned router yapılandırılmamış; kullanılabilir bir learned_router yükleyin"})
                if k=="memory" and v is True and memory_path is None:
                    return self._json(400,{"error":"Bellek açılamadı: brain config içinde memory_db yolu gerekli"})
                if k=="temperature" and (not isinstance(v,(int,float)) or not 0<=v<=2): return self._json(400,{"error":"temperature 0–2 olmalı"})
                if k=="max_new" and (not isinstance(v,int) or isinstance(v,bool) or not 1<=v<=8192): return self._json(400,{"error":"max_new 1–8192 olmalı"})
                if k=="repetition_penalty" and (not isinstance(v,(int,float)) or isinstance(v,bool) or v<=0): return self._json(400,{"error":"repetition_penalty pozitif olmalı"})
                if k=="top_p" and (not isinstance(v,(int,float)) or isinstance(v,bool) or not 0<v<=1): return self._json(400,{"error":"top_p (0, 1] aralığında olmalı"})
                if k in ("no_repeat_ngram_size","min_new_tokens") and (not isinstance(v,int) or isinstance(v,bool) or v<0): return self._json(400,{"error":f"{k} negatif olmayan tamsayı olmalı"})
                if k in ("memory","curiosity") and not isinstance(v,bool): return self._json(400,{"error":f"{k} boolean olmalı"})
            return self._json(200,store.update_settings(data))
        def _stream(self,cid,content):
            try:
                self.send_response(200); self.send_header("Content-Type","text/event-stream; charset=utf-8"); self.send_header("Cache-Control","no-cache"); self.send_header("Connection","close"); self.close_connection=True; self.end_headers()
                start=time.monotonic()
                def emit(name,data):
                    self.wfile.write(f"event: {name}\ndata: {json.dumps(data,ensure_ascii=False)}\n\n".encode()); self.wfile.flush()
                prior=[{"role":m["role"],"content":m["content"]} for m in store.messages(cid)
                       if m.get("role") in ("user","assistant") and isinstance(m.get("content"),str)]
                store.add_message(cid,"user",content)
                settings_history=prior  # bu sohbetin önceki turları → Brain (en yeni K tur; şablonla dil uzmanına)
                if content.startswith("/"):
                    answer,key=self._memory_command(content)
                    speaker=DISPLAY_NAMES[key]
                    meta={"speaker":speaker,"speaker_key":key,"route":[],"verified":None,"tool_mode":store.settings()["tool_mode"],"status":None}
                    emit("meta",meta)
                    for i in range(0,len(answer),24): emit("token",{"text":answer[i:i+24]})
                    elapsed=time.monotonic()-start
                    tok_s=len(answer.split())/elapsed if elapsed else 0
                    mid=store.add_message(cid,"assistant",answer,speaker=speaker,speaker_key=key,status=None,tok_s=tok_s)
                    emit("done",{"message_id":mid,"tok_s":tok_s,"elapsed_s":elapsed})
                    return
                brain=configured_brain()
                settings=store.settings(); settings.setdefault("router", "rules")
                self._apply_settings(brain, settings)
                if callable(getattr(brain, "answer_stream", None)):
                    self._stream_brain(cid, content, brain, emit, start, settings, settings_history)
                    return
                result=self._invoke(brain.answer, content, settings, settings_history)
                answer=str(result.get("answer",""))
                route=result.get("route",[])
                key=result.get("speaker_key") or (route[-1] if route else "brain")
                speaker=result.get("speaker") or DISPLAY_NAMES.get(key,key)
                status=self._status(result)
                emit("meta",{"speaker":speaker,"speaker_key":key,"route":route,"verified":result.get("verified"),"tool_mode":store.settings()["tool_mode"],"status":status,
                             "code_run": result.get("code_run") if isinstance(result.get("code_run"), dict) else None})
                for i in range(0,len(answer),24): emit("token",{"text":answer[i:i+24]})
                elapsed=time.monotonic()-start
                tok_s=len(answer.split())/elapsed if elapsed else 0
                mid=store.add_message(cid,"assistant",answer,speaker=speaker,speaker_key=key,verified=result.get("verified"),route=route,status=status,tok_s=tok_s,tools=self._tool_names(result),code_run=result.get("code_run"))
                emit("done",{"message_id":mid,"tok_s":tok_s,"elapsed_s":elapsed})
            except (BrokenPipeError,ConnectionResetError,ConnectionAbortedError):
                return
            except Exception as e:
                try: emit("error",{"message":str(e)})
                except Exception: pass
        def _invoke(self, function, content, settings, history=None):
            """Ayarları yalnız API imzasının kabul ettiği Brain parametrelerine ilet."""
            kwargs={key:settings[key] for key in ("temperature","max_new","tool_mode","memory","curiosity","router",
                                                  "repetition_penalty","no_repeat_ngram_size","top_p","min_new_tokens") if key in settings}
            if history:
                kwargs["history"]=history
            try:
                params=inspect.signature(function).parameters.values()
                accepts_kwargs=any(p.kind==p.VAR_KEYWORD for p in params)
                accepted={p.name for p in params}
            except (TypeError,ValueError):
                accepts_kwargs=False; accepted=set()
            if not accepts_kwargs:
                kwargs={k:v for k,v in kwargs.items() if k in accepted}
            return function(content, **kwargs)

        def _apply_settings(self, brain, settings):
            nonlocal shared_curiosity
            """Brain'in mevcut yapılandırılabilir yüzeyine istek kapsamındaki seçimleri uygula."""
            for key in ("tool_mode","router"):
                if hasattr(brain,key): setattr(brain,key,settings[key])
            if settings["router"]=="learned" and getattr(brain,"learned_router",None) is None:
                raise ValueError("learned router yapılandırılmamış; rules seçin veya learned_router yükleyin")
            if hasattr(brain,"memory"):
                if settings["memory"]:
                    brain.memory=memory_resource(brain)
                else:
                    # Kaynak, uygulama ömrü boyunca açık kalır; API uçları aynı örneği kullanır.
                    brain.memory=None
            if hasattr(brain,"curiosity"):
                if settings["curiosity"]:
                    shared=curiosity_resource(brain)
                    if shared is None:
                        from nyxzos.curiosity import CuriosityQueue
                        shared=CuriosityQueue(budget_steps=100)
                        with resource_lock:
                            shared_curiosity=shared
                    brain.curiosity=shared
                else:
                    brain.curiosity=None
            # Brain'in toplam üretim bütçesini UI'daki max_new ile sınırla.
            if hasattr(brain,"budget_factory"):
                previous=brain.budget_factory; limit=settings["max_new"]
                def budget_factory():
                    budget=previous()
                    budget.max_tokens=min(budget.max_tokens,limit)
                    return budget
                brain.budget_factory=budget_factory
            # Generation controls are forwarded through Brain.answer / answer_stream.

        def _stream_brain(self, cid, content, brain, emit, start, settings, history=None):
            events = self._invoke(brain.answer_stream, content, settings, history)
            visible = ""
            initial_meta = False
            final_meta = {}
            final_answer = {}
            try:
                for event in events:
                    kind = event.get("type")
                    if kind == "meta":
                        if event.get("final"):
                            final_meta = event
                        else:
                            initial_meta = True
                            emit("meta", self._stream_meta(event))
                    elif kind == "token":
                        piece = str(event.get("text", ""))
                        visible += piece
                        emit("token", {"text": piece})
                    elif kind == "replace":
                        visible = str(event.get("text", ""))
                        emit("replace", {"text": visible})
                    elif kind == "final":
                        final_meta = event
                    elif kind == "done":
                        final_answer = event.get("answer") or {}
                        if isinstance(final_answer, dict):
                            visible = str(final_answer.get("answer", visible))
                        break
                result = final_answer
                final_event = dict(final_meta)
                if isinstance(result, dict):
                    final_event.update(result)
                final_event["tools"] = self._tool_names(result) if isinstance(result, dict) else []
                emit("final", self._stream_meta(final_event))
                status = self._status(result) if result else self._status(final_meta)
                route = result.get("route", final_meta.get("route", []))
                key = result.get("speaker_key") or final_meta.get("speaker_key") or (route[-1] if route else "brain")
                speaker = result.get("speaker") or final_meta.get("speaker") or DISPLAY_NAMES.get(key, key)
                verified = result.get("verified", final_meta.get("verified"))
                elapsed = time.monotonic() - start
                token_count = int((result.get("budget") or {}).get("tokens", 0))
                if not token_count:
                    token_count = len([e for e in []])
                tok_s = token_count / elapsed if elapsed else 0.0
                mid = store.add_message(cid, "assistant", visible, speaker=speaker, speaker_key=key,
                                        verified=verified, route=route, status=status, tok_s=tok_s,
                                        tools=self._tool_names(result),
                                        code_run=result.get("code_run") if isinstance(result, dict) else None)
                emit("done", {"message_id": mid, "tok_s": tok_s, "elapsed_s": elapsed})
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                close = getattr(events, "close", None)
                if close:
                    close()
                raise

        def _stream_meta(self, event):
            key = event.get("speaker_key") or "brain"
            return {"speaker": event.get("speaker") or DISPLAY_NAMES.get(key, key),
                    "speaker_key": key, "route": event.get("route", []),
                    "verified": event.get("verified"), "tool_mode": store.settings()["tool_mode"],
                    "status": self._status(event), "tools": event.get("tools", self._tool_names(event)),
                    "code_run": event.get("code_run") if isinstance(event.get("code_run"), dict) else None}

        def _status(self,result):
            if "status" in result:
                return {"verified":"dogrulandi", "tool":"aracla_hesaplandi",
                        "unverified":"dogrulanamadi", "unsure":"dogrulanamadi",
                        "ok":None}.get(result["status"], result["status"])
            if result.get("answer_source")=="tool": return "aracla_hesaplandi"
            if result.get("verified") is True: return "dogrulandi"
            if result.get("verified") is False or result.get("fallback") or result.get("intent")=="not_yet": return "dogrulanamadi" if result.get("intent")!="not_yet" else "henuz_egitilmedi"
            return None
        def _tool_names(self, result):
            names = []
            tools = result.get("tools_used", [])
            if isinstance(tools, str): tools = [tools]
            if isinstance(tools, (list, tuple)):
                for item in tools:
                    name = item.get("name") if isinstance(item, dict) else item
                    if isinstance(name, str) and name.strip(): names.append(name.strip())
            tool = result.get("tool")
            if isinstance(tool, dict) and isinstance(tool.get("name"), str): names.append(tool["name"])
            verification = result.get("verification")
            if isinstance(verification, dict) and isinstance(verification.get("arac"), dict):
                name = verification["arac"].get("name")
                if isinstance(name, str): names.append(name)
            if isinstance(result.get("code_run"), dict): names.append("pyrun")
            return list(dict.fromkeys(names))
        def _memory_command(self,text):
            if memory_path is None:
                return "Bellek kapalı; brain config memory_db içermiyor.", "bellek"
            parts=text.strip().split(maxsplit=1)
            cmd=parts[0].lower(); arg=parts[1].strip() if len(parts)>1 else ""
            memory=memory_resource()
            if memory is None:
                return "Bellek kapalı.", "bellek"
            if cmd in ("/hatirla","/hatırla"):
                if not arg: return "Kullanım: /hatirla <metin>", "bellek"
                rid=memory.add(arg,kind="note",source="ui_chat")
                return f"Kaydedildi: {rid}","bellek"
            if cmd=="/unut":
                if not arg: return "Kullanım: /unut <id>","bellek"
                ns = _memory_record_namespace(memory, arg)
                if ns is None:
                    return f"Kayıt bulunamadı: {arg}","bellek"
                if ns != "user":
                    return "Doğrulanmış araştırma (research) kaydı /unut ile silinemez; yalnız user kayıtları silinebilir.","bellek"
                return (f"Silindi: {arg}" if memory.delete(arg) else f"Kayıt bulunamadı: {arg}"),"bellek"
            if cmd=="/bellek":
                if not arg:
                    stats=memory.stats()
                    return f"Bellek durumu: {stats.get('active',0)} kayıt","bellek"
                hits=memory.search(arg,k=5)
                if not hits: return "Eşleşen kayıt yok.","bellek"
                return "\n".join(f"[{h['id']}] {h['text']}" for h in hits),"bellek"
            return "Komutlar: /hatirla <metin>, /unut <id>, /bellek <sorgu>","bellek"
        def _memory_stats(self):
            memory=memory_resource()
            return memory.stats().get("active",0) if memory is not None else 0
        def log_message(self,*args): pass
    class LocalServer(ThreadingHTTPServer):
        daemon_threads=True
        allow_reuse_address=True
        def server_close(self):
            try:
                super().server_close()
            finally:
                persona.close()
    server=LocalServer(("127.0.0.1",port),Handler)
    server.store=store
    server.persona=persona
    server.pandora=shared_pandora  # {"loop", "worker"} (testler/kapatma)
    _close = server.server_close

    def server_close():
        nonlocal retention_thread
        retention_stop.set()
        if retention_thread is not None and retention_thread.is_alive():
            retention_thread.join(timeout=1.0)
        worker = shared_pandora.get("worker")
        if worker is not None:
            worker.stop()
        _close()
        if owns_memory and shared_memory is not None:
            shared_memory.close()
    server.server_close = server_close
    if memory_path is not None or shared_memory is not None:
        run_memory_retention()

        def retention_loop():
            while not retention_stop.wait(86_400):
                run_memory_retention()

        retention_thread = threading.Thread(target=retention_loop, name="nyxzos-memory-retention", daemon=True)
        retention_thread.start()
    return server
