"""Kalliope V4 (pilot defteri, eski veri imleci) → V5 koduyla 25.000 adıma devam.

    python -m nyxzos v4-continue --run <yazılabilir V4 run kopyası> --data-dir <parquet dizini> \
        --log <oturum günlüğü> [--log ...] --benchmark-file <sınav> [...] --val-shards <shard dizini> --dry-plan

V4 veri imleci ({source, batches, digest}) bir "kaç batch tükettim" sayacıdır; V5 ParquetStream'e çevrilemez.
Karar (lider): tüketilen ~203M token yeniden eğitilmez ve baştan oynatılmaz → devam, adım 12.400'ü kaydeden
oturumun günlüğündeki SON "Okunuyor <dosya>" satırındaki dosyadan SONRAKİ dosyadan başlar (yarım dosyanın kalanı
ve prefetch'in ileride açtığı dosyalar atlanır → tekrar yok). Başlamadan önce dosya listesi V4 kaynak kimliğiyle
birebir doğrulanır (pilot: sha256(json.dumps([[(ad, boyut)…], sorted(sorular), tokenizer_hash]))).
Eğitim: V4 train_config + lr_schedule=warmup_constant (warmup 500, tepe 3e-4: V4 yamasının lr'si), toplam 25.000;
loop.train(legacy_data_state="v4-reset"): adım/optimizer/RNG/val0 korunur, eğitim imleci yeni ParquetStream'den;
meta["data_resume"] kaynağı ve planı kaydeder. İkinci oturumdan itibaren checkpoint V5 parquet durumu taşır ve
normal devam eder (dosya listesi o durumdan okunur, günlük gerekmez).
Yol/klasör adı/kimlik bilgisi paket içinde YOK: hepsi argüman.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable, Sequence

V4_EXCLUDE = ("000_00000.parquet",)
V4_FILTER = {"min_chars": 500, "max_chars": 6500, "min_words": 65, "min_alpha_word_ratio": 0.75}
V4_VAL_SEED = 43
_QUESTION_SPLIT = re.compile(r"(?m)^\[[A-Z0-9-]+ \d{4}\]\s*")


# ------------------------------------------------------------------ pilotla birebir kimlik
def split_bracket_questions(text: str) -> list[str]:
    """Pilot: re.split(r'(?m)^\\[[A-Z0-9-]+ \\d{4}\\]\\s*', text) parçaları, strip, boşlar atılır."""
    return [q.strip() for q in _QUESTION_SPLIT.split(text) if q.strip()]


def load_v4_questions(paths: Iterable[str | Path]) -> list[str]:
    out: list[str] = []
    for p in paths:
        out.extend(split_bracket_questions(Path(p).read_text(encoding="utf-8")))
    return out


def list_v4_files(data_dir: str | Path, exclude: Sequence[str] = V4_EXCLUDE) -> list[Path]:
    """Pilot: sorted(<dizin>/*.parquet) eksi hariç tutulanlar."""
    return sorted(f for f in Path(data_dir).glob("*.parquet") if f.name not in set(exclude))


def v4_source_identity(files: Sequence[Path], questions: Sequence[str], tok_hash: str) -> str:
    """Pilot: sha256(json.dumps([[(f.name, f.stat().st_size) for f in files], sorted(qs), tok.hash]))
    (json.dumps varsayılan ayırıcılar; tuple → liste)."""
    payload = json.dumps([[(f.name, f.stat().st_size) for f in files], sorted(questions), tok_hash])
    return hashlib.sha256(payload.encode()).hexdigest()


# ------------------------------------------------------------------ günlük ayrıştırma
_OPENED = re.compile(r"(?m)^\s*Okunuyor\s+(\S+)\s*$")


def last_opened_file(log_texts: Sequence[str], step: int) -> str:
    """'Kayıt <step>' satırı içeren günlüklerden SONUNCUSU (verilen sırayla) seçilir; o günlükteki son
    'Okunuyor X' → X (kayıttan sonra açılan dosyalar dahil: onlar da tüketilmiş sayılır, tekrar edilmez).
    Bulunamazsa ValueError (tahmin yok)."""
    saved = re.compile(rf"(?m)^\s*Kayıt\s+{int(step)}\s*$")
    chosen = [t for t in log_texts if saved.search(t)]
    if not chosen:
        raise ValueError(f"'Kayıt {step}' satırı hiçbir günlükte yok — devam noktası belirlenemez")
    opened = _OPENED.findall(chosen[-1])
    if not opened:
        raise ValueError(f"'Kayıt {step}' günlüğünde 'Okunuyor <dosya>' satırı yok — devam noktası belirlenemez")
    return opened[-1]


# ------------------------------------------------------------------ plan
def plan_v4_continuation(data_dir, exclude: Sequence[str] = V4_EXCLUDE, log_paths: Sequence[str | Path] = (),
                         benchmark_paths: Sequence[str | Path] = (), tokenizer=None, state: dict | None = None
                         ) -> dict[str, Any]:
    """V4 durumundan devam planı. Kimlik uyuşmazsa / günlükte devam noktası yoksa / kalan dosya yoksa SystemExit."""
    if state is None or tokenizer is None:
        raise ValueError("state ve tokenizer gerekli")
    legacy = (state.get("data_state") or {}).get("train") or {}
    if not {"source", "batches"} <= set(legacy):
        raise SystemExit("checkpoint V4 eski veri durumu taşımıyor (data_state.train.source/batches yok)")
    files = list_v4_files(data_dir, exclude)
    if not files:
        raise SystemExit(f"parquet dosyası yok: {data_dir}")
    questions = load_v4_questions(benchmark_paths)
    from nyxzos.common.interfaces import checkpoint_tokenizer_hash

    # V4 kimliği V4'ün gördüğü tokenizer dizesiyle (= checkpoint kaydı) hesaplanır, bu sürümün kanonik hash'iyle değil
    identity = v4_source_identity(files, questions, checkpoint_tokenizer_hash(tokenizer, state.get("tokenizer_hash")))
    if identity != legacy["source"]:
        raise SystemExit("V4 kaynak kimliği uyuşmuyor: dosya listesi/boyutları, sınav soruları veya tokenizer V4 ile "
                         f"aynı değil (hesaplanan {identity[:16]}…, kayıtlı {str(legacy['source'])[:16]}…; "
                         f"{len(files)} dosya, {len(questions)} soru). Başlanmadı.")
    texts = [Path(p).read_text(encoding="utf-8", errors="replace") for p in log_paths]
    try:
        last = last_opened_file(texts, int(state["step"]))
    except ValueError as e:
        raise SystemExit(str(e)) from e
    names = [f.name for f in files]
    if last not in names:
        raise SystemExit(f"günlükteki son açılan dosya ({last}) doğrulanmış listede yok")
    idx = names.index(last)
    remaining = files[idx + 1:]
    if not remaining:
        raise SystemExit("son açılan dosyadan sonra dosya kalmadı")
    tc = state.get("train_config") or {}
    per_batch = int(tc.get("micro_batch", 4)) * int(tc.get("seq_len", 1024))
    return {"verified_identity": True, "identity": identity, "last_file": last, "remaining_files": remaining,
            "skipped_files_count": idx + 1, "total_files": len(files), "questions": questions,
            "v4_batches": int(legacy["batches"]), "v4_tokens": int(legacy["batches"]) * per_batch,
            "v4_step": int(state["step"])}


def plan_summary(plan: dict) -> dict:
    rem = plan["remaining_files"]
    return {k: v for k, v in plan.items() if k not in ("remaining_files", "questions")} | {
        "remaining_count": len(rem), "first_remaining": rem[0].name, "last_remaining": rem[-1].name,
        "question_count": len(plan["questions"])}


# ------------------------------------------------------------------ başlangıç kaynağı (depo ↔ yerel)
def _step_of(gen) -> int:
    return int(json.loads((Path(gen) / "state.json").read_text(encoding="utf-8"))["step"])


def resolve_start(run: Path, upload_dir: Path | None, upload_run: str, tok_dir: Path | None,
                  restore_root: Path | None = None) -> tuple[Path, str]:
    """Colab'da her oturum boş VM: yerel run yoksa/eskiyse depodaki en yeni DOĞRULANMIŞ V5 nesli kurulur.
    - depo adımı > yerel adım (veya yerel yok) → restore_latest(depo → run); tokenizer/ yoksa --tok'tan, LATEST yazılır.
      Restore edilemezse ve yerel V4 eski biçimdeyse SystemExit (depoda daha ileri kayıt varken ASLA v4-reset yok).
    - depo adımı < yerel adım → yerel kullanılır, uyarı.
    restore_root verilirse (--dry-plan) depo oraya açılır, run dizinine dokunulmaz. Dönen: (nesil, kaynak açıklaması)."""
    import shutil
    import warnings

    from nyxzos.train.checkpoint import latest_checkpoint
    from nyxzos.train.loop import is_v4_legacy_data_state

    local = latest_checkpoint(run)
    local_step = _step_of(local) if local is not None else -1
    local_state = json.loads((local / "state.json").read_text(encoding="utf-8")) if local is not None else {}
    local_v4 = is_v4_legacy_data_state((local_state.get("data_state") or {}).get("train"))
    local_desc = (f"V4 arşivi ({local_step})" if local_v4 else f"yerel V5 (adım {local_step})") if local else None
    if upload_dir is None:
        if local is None:
            raise SystemExit(f"geçerli checkpoint yok: {run} (ve --upload-dir verilmedi)")
        return local, local_desc
    from nyxzos.train.upload import LocalDirBackend, list_records, restore_latest

    if not Path(upload_dir).is_dir() and not local_v4:
        # Yeni VM'de depo yolu yoksa (Drive bağlanmamış) LocalDirBackend sessizce BOŞ yerel dizin açar → V4'ten /
        # sıfırdan yeniden eğitim riski. Depo yalnız ilk (V4 eski biçim) oturumda oluşturulabilir.
        raise SystemExit(f"depo dizini yok: {upload_dir} (Drive bağlı mı?). Önceki kayıtlara erişilemeden devam "
                         "edilmez; ilk oturum değilse depoyu bağlayın.")
    backend = LocalDirBackend(upload_dir)
    recs = list_records(backend, upload_run)
    remote_step = max((int(r["step"]) for r in recs if "step" in r), default=-1)
    if remote_step > local_step:
        dest = Path(restore_root) if restore_root is not None else Path(run)
        got = restore_latest(backend, upload_run, dest, require_optimizer=True)
        if got is None or int(got["step"]) <= local_step:
            raise SystemExit(f"depoda adım {remote_step} kaydı var ama doğrulanmış V5 nesli kurulamadı "
                             f"({(got or {}).get('skipped') or 'kayıt geçersiz'}); "
                             + ("V4 eski durumundan yeniden başlatılmadı (tekrar eğitim riski)." if local_v4 else
                                "yerel checkpoint daha eski; başlatılmadı."))
        gen = Path(got["path"])
        if restore_root is None:
            if not (Path(run) / "tokenizer" / "tokenizer.json").is_file():
                if tok_dir is None:
                    raise SystemExit("depodan kurulan run'da tokenizer/ yok: --tok verin")
                shutil.copytree(tok_dir, Path(run) / "tokenizer", dirs_exist_ok=True)
            tmp = Path(run) / ".LATEST.tmp"
            tmp.write_text(gen.name + "\n", encoding="utf-8")
            tmp.replace(Path(run) / "LATEST")
        return gen, f"depo (adım {got['step']})" + (f" | {local_desc}" if local_desc else "")
    if local is None:
        raise SystemExit(f"ne yerel checkpoint ne depoda kayıt var: {run}, run={upload_run}")
    if 0 <= remote_step < local_step:
        warnings.warn(f"depodaki en yeni adım ({remote_step}) yerelden ({local_step}) eski: yerel kullanılıyor",
                      stacklevel=2)
    return local, local_desc + (f" | depo (adım {remote_step})" if remote_step >= 0 else " | depo boş")


def _tr_int(n: int) -> str:
    return f"{int(n):,}".replace(",", ".")


def plan_lines(state: dict, summary: dict) -> list[str]:
    """--dry-plan insan okunur satırları: kaynak, başlangıç dosyası + dosya içi konum, V4 token notu."""
    lines = [f"kaynak: {summary.get('kaynak')}"]
    tr = (state.get("data_state") or {}).get("train") or {}
    if tr.get("kind") == "parquet":
        srcs = tr.get("sources") or []
        i = int(tr.get("file_index", 0))
        name = Path(srcs[i]["path"]).name if i < len(srcs) else "?"
        lines.append(f"başlangıç: {name} (row group {tr.get('row_group')}, satır {tr.get('row')}); "
                     f"tüketilen batch {tr.get('consumed_batches')}")
    elif "first_remaining" in summary:
        lines.append(f"başlangıç: {summary['first_remaining']} (row group 0, satır 0); "
                     f"atlanan son V4 dosyası {summary['last_file']}")
    v4_tokens = summary.get("v4_tokens") or ((state.get("meta") or {}).get("data_resume") or {}).get("v4_tokens")
    if v4_tokens:
        lines.append(f"V4'ün gördüğü {_tr_int(v4_tokens)} token tekrar edilmez")
    return lines


def _close_and_verify(uploader, a) -> bool:
    """Kapanış: son yerel nesli kuyruğa koy, yüklemenin bitmesini bekle, son kaydın depoda DOĞRULANDIĞINI denetle.
    Doğrulanmadıysa (kota, ağ, zaman aşımı, kira kaybı) stderr'e açık hata; dönüş False."""
    from nyxzos.train.checkpoint import latest_checkpoint
    from nyxzos.train.upload import list_records

    final = latest_checkpoint(a.run)
    st = uploader.close(final=final, timeout=a.upload_close_timeout)
    final_step = json.loads((final / "state.json").read_text(encoding="utf-8"))["step"] if final else None
    try:
        import tempfile

        from nyxzos.train.upload import pack_generation

        expected_sha = None
        if final is not None:  # aynı adımda FARKLI içerik (ör. yeniden eğitim) başarı sayılmasın: yerel neslin arşiv sha'sı
            with tempfile.TemporaryDirectory(prefix="v4c-verify-") as td:
                expected_sha = pack_generation(final, Path(td) / "a.tar")["sha256"]
        be = uploader.backend
        ok = expected_sha is not None and any(
            int(r["step"]) == final_step and r.get("sha256") == expected_sha
            and be.verify(r["name"], r["sha256"], int(r["size"]))
            for r in list_records(be, uploader.run))
    except Exception:  # noqa: BLE001
        ok = False
    ok = ok and bool(st.get("kapandi"))
    if not ok:
        print(f"HATA: son kayıt (adım {final_step}) depoda doğrulanmadı — kapandi={st.get('kapandi')}, "
              f"son_hata={st.get('son_hata')!r}. Yerel checkpoint {final} korunuyor; yeni oturum yerelden ya da "
              "depodaki son geçerli kayıttan sürer.", file=sys.stderr)
    return ok


# ------------------------------------------------------------------ val belgesi dışlama
def decide_val_exclusion(a, state: dict, tok, cool) -> tuple[dict, Path]:
    """Val shard belgeleri sızıntı/dedup kümesine eklensin mi? Filtre sürümünü değiştirdiği için yalnız YENİ zincir
    (V4 eski biçimden ilk oturum) veya soğuma dalının ilk oturumunda açılabilir (varsayılan açık, --val-shards varsa);
    önceden açık zincirde açık kalır (kapatılamaz), açılmamış mevcut zincirde açılamaz. Dönen: (karar, belge dosyası)."""
    import hashlib

    from nyxzos.train.loop import is_v4_legacy_data_state

    docs_file = a.run / "v4_val_docs.json"
    prev = (state.get("meta") or {}).get("val_exclusion")
    legacy = is_v4_legacy_data_state((state.get("data_state") or {}).get("train"))
    cool_new = cool is not None and not cool.get("resume")
    want = a.exclude_val_docs
    if prev:
        if want is False:
            raise SystemExit("bu zincir val belgesi dışlamayla kuruldu; --no-exclude-val-docs filtre sürümünü değiştirir")
        on, dal, start = True, prev.get("dal", "?"), prev.get("baslangic_adimi")
    elif legacy or cool_new:
        on = (a.val_shards is not None) if want is None else bool(want)
        dal, start = ("sogutma" if cool_new else "yeni_zincir"), int(state["step"])
        if not on:
            return {"acik": False, "neden": "--val-shards yok" if want is None else "--no-exclude-val-docs"}, docs_file
    else:
        if want:
            raise SystemExit("--exclude-val-docs mevcut zincirin ortasında açılamaz (filtre sürümü değişir, resume "
                             "bozulur): yalnız yeni oturum/soğuma dalında")
        return {"acik": False, "neden": "mevcut zincir dışlamasız kuruldu (resume uyumu)"}, docs_file
    if a.val_shards is None:
        raise SystemExit("val belgesi dışlama için --val-shards gerekli")
    from nyxzos.train.val_leak import val_documents

    docs = val_documents(a.val_shards, tok)
    payload = json.dumps(docs, ensure_ascii=False)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    if prev and prev.get("sha256") != digest:
        raise SystemExit("val shard'ları zincirin kurulduğundan farklı (val belgesi hash'i uyuşmuyor)")
    if a.run.is_dir():
        docs_file.write_text(payload, encoding="utf-8")
    return {"acik": True, "n_docs": len(docs), "sha256": digest, "dal": dal, "baslangic_adimi": start,
            "yukseltme": cool_new and not prev}, docs_file


# ------------------------------------------------------------------ soğuma (ayrı dal)
def cooldown_train_config(saved: dict, cmeta: dict, *, max_minutes: float | None):
    """Soğuma = WSD azalma evresi, adımlar tam S → S+N: total = S+N, decay_frac = N/(S+N) (azalma tam S'de başlar),
    ısınma yok, tepe = kaynağın S'de GERÇEKTEN kullandığı LR (start_lr; sıçrama yok), taban = min_lr."""
    from nyxzos.common.config import TrainConfig
    from nyxzos.train.schedule import phase_bounds

    raw = {k: v for k, v in saved.items() if k in TrainConfig.__dataclass_fields__}
    if isinstance(raw.get("betas"), list):
        raw["betas"] = tuple(raw["betas"])
    S, N = int(cmeta["source_step"]), int(cmeta["steps"])
    start, floor = float(cmeta["start_lr"]), float(cmeta["min_lr"])
    tc = replace(TrainConfig(**raw), lr_schedule="wsd", total_steps=S + N, warmup_steps=0, decay_frac=N / (S + N),
                 peak_lr=start, min_lr_frac=(floor / start) if start > 0 else 0.0, max_minutes=max_minutes)
    if phase_bounds(tc)[1] != S:
        raise SystemExit(f"soğuma çizelgesi kurulamadı (azalma başlangıcı {phase_bounds(tc)[1]} ≠ {S})")
    return tc


def prepare_cooldown(a, restore_root: Path | None = None) -> dict:
    """Soğuma başlangıcı. Hedef depoda (--upload-run) veya çalışma dizininde soğuma kaydı varsa ORADAN sürer (kaynaktan
    yeniden başlamaz); yoksa kaynağın en yeni doğrulanmış nesli (depoda --source-upload-run, SALT OKUNUR restore; yoksa
    yerel --run kopyası) çalışma dizinine kurulur. Kaynağa hiçbir şey yazılmaz, kaynak için kira alınmaz."""
    import shutil

    from nyxzos.common.config import TrainConfig
    from nyxzos.train.checkpoint import latest_checkpoint
    from nyxzos.train.loop import is_v4_legacy_data_state
    from nyxzos.train.schedule import lr_at
    from nyxzos.train.upload import LocalDirBackend, list_records, restore_latest

    if a.cooldown_steps < 1:
        raise SystemExit("--cooldown-steps ≥ 1 olmalı")
    if a.upload_dir is None or not a.upload_run:
        raise SystemExit("soğuma: --upload-dir ve YENİ hedef --upload-run (ör. kalliope_v5_sogutma) gerekli")
    if a.source_upload_run and a.source_upload_run == a.upload_run:
        raise SystemExit(f"soğuma: kaynak ve hedef depo adı aynı ({a.upload_run}) — ana zincire yazılmaz; yeni ad verin")
    if a.growth:
        raise SystemExit("soğuma sırasında --growth kullanılamaz")
    if not Path(a.upload_dir).is_dir():
        raise SystemExit(f"depo dizini yok: {a.upload_dir} (Drive bağlı mı?)")
    work = Path(a.cooldown_run) if a.cooldown_run else a.run.parent / f"{a.run.name}.sogutma"
    if work.resolve() == Path(a.run).resolve():
        raise SystemExit("soğuma çalışma dizini kaynak run dizini olamaz (--cooldown-run)")
    dest = Path(restore_root) if restore_root is not None else work
    dest.mkdir(parents=True, exist_ok=True)
    tok_src = Path(a.tok) if a.tok else Path(a.run) / "tokenizer"
    if restore_root is None and not (work / "tokenizer" / "tokenizer.json").is_file():
        shutil.copytree(tok_src, work / "tokenizer", dirs_exist_ok=True)
    backend = LocalDirBackend(a.upload_dir)
    if list_records(backend, a.upload_run) or latest_checkpoint(work) is not None:
        gen, source = resolve_start(work, Path(a.upload_dir), a.upload_run, tok_src, restore_root=restore_root)
        st = json.loads((gen / "state.json").read_text(encoding="utf-8"))
        cmeta = (st.get("meta") or {}).get("cooldown")
        if not cmeta:
            raise SystemExit(f"hedef '{a.upload_run}' kaydı bir soğuma kaydı değil (meta.cooldown yok) — başka ad seçin")
        if int(cmeta["steps"]) != a.cooldown_steps:
            raise SystemExit(f"hedefteki soğuma {cmeta['steps']} adımlık; --cooldown-steps {a.cooldown_steps} uyuşmuyor")
        return {"gen": gen, "source": f"hedef soğuma kaydı ({source})", "meta": cmeta, "work": work, "resume": True}
    if a.source_upload_run:
        got = restore_latest(backend, a.source_upload_run, dest, require_optimizer=True)  # yalnız okur
        if got is None:
            raise SystemExit(f"kaynak depoda ({a.source_upload_run}) doğrulanmış kayıt yok")
        gen, src_desc = Path(got["path"]), f"depo {a.source_upload_run}"
    else:
        g = latest_checkpoint(a.run)
        if g is None:
            raise SystemExit(f"yerel kaynak run'da geçerli checkpoint yok: {a.run}")
        gen = dest / g.name
        if not gen.exists():
            shutil.copytree(g, gen)
        src_desc = f"yerel {a.run}"
    st = json.loads((gen / "state.json").read_text(encoding="utf-8"))
    if is_v4_legacy_data_state((st.get("data_state") or {}).get("train")):
        raise SystemExit("soğuma kaynağı V5 parquet durumu taşımalı (V4 eski biçim değil)")
    raw = {k: v for k, v in (st.get("train_config") or {}).items() if k in TrainConfig.__dataclass_fields__}
    if isinstance(raw.get("betas"), list):
        raw["betas"] = tuple(raw["betas"])
    S = int(st["step"])
    start_lr = lr_at(max(0, S - 1), TrainConfig(**raw))  # kaynağın son adımda kullandığı LR (sıçrama yok)
    if a.cooldown_min_lr < 0 or a.cooldown_min_lr > start_lr:
        raise SystemExit(f"--cooldown-min-lr 0 ile başlangıç LR'si ({start_lr:.3g}) arasında olmalı")
    cmeta = {"source_run": a.source_upload_run or str(a.run), "source_step": S, "steps": int(a.cooldown_steps),
             "min_lr": float(a.cooldown_min_lr), "start_lr": float(start_lr), "target_run": a.upload_run,
             "kaynak": "arXiv:2405.18392 (WSD soğuma)"}
    return {"gen": gen, "source": f"{src_desc} (adım {S})", "meta": cmeta, "work": work, "resume": False}


# ------------------------------------------------------------------ süre / kredi tahmini
def measured_step_ms(run: Path, last: int = 50) -> float | None:
    """Run günlüğündeki (log.jsonl) son ölçülmüş step_time_ms değerlerinin medyanı; yoksa None."""
    import statistics

    f = Path(run) / "log.jsonl"
    if not f.is_file():
        return None
    vals = []
    for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        v = r.get("step_time_ms") if isinstance(r, dict) else None
        if isinstance(v, (int, float)) and v > 0:
            vals.append(float(v))
    return statistics.median(vals[-last:]) if vals else None


def estimate_lines(remaining_steps: int, step_ms: float | None, hw: dict, max_minutes: float | None) -> list[str]:
    """Kalan adım × adım süresi → saat, oturum sayısı ve (hw profilindeki env değişkeni tanımlıysa) kredi."""
    import math
    import os

    if step_ms is None:
        step_ms = hw.get("expected_step_ms")
    name = hw.get("name", "hw profili yok")
    if not step_ms:
        return [f"tahmini süre: bilinmiyor (ölçülmüş/beklenen adım süresi yok; {remaining_steps} adım kaldı, {name})",
                "tahmini kredi: bilinmiyor"]
    hours = remaining_steps * float(step_ms) / 3.6e6
    sess = f"; ≈{math.ceil(hours * 60 / max_minutes)} oturum × {max_minutes:g} dk" if max_minutes else ""
    lines = [f"tahmini süre: {remaining_steps} adım × {float(step_ms):.0f} ms = {hours:.2f} saat{sess} ({name})"]
    env = hw.get("hourly_credits_env")
    rate = os.environ.get(env) if env else None
    try:
        lines.append(f"tahmini kredi: {hours * float(rate):.1f} ({env}={rate}/saat)" if rate else
                     f"tahmini kredi: bilinmiyor ({env or 'hourly_credits_env'} tanımsız)")
    except ValueError:
        lines.append(f"tahmini kredi: bilinmiyor ({env}={rate!r} sayı değil)")
    return lines


def _growth_controller(a, state: dict, tc, tok, files, bench_file, val):
    """V4 state'teki growth_policy (recent, retry) ile GrowthTrialController (inline mod, otomatik sınır 118M).
    Sonda batch'leri kalan dosyaların SONUNDAN okunur (ana imlecten uzak; yalnız sonda kopyaları eğitilir)."""
    from nyxzos.data.parquet_stream import ParquetStream
    from nyxzos.growth.trial import GrowthPolicy, GrowthTrialController, val_batches_from_stream

    import warnings

    if val is None:  # karar eski/yanlış kayba dayanmasın: büyüme yalnız gerçek val akışıyla
        raise SystemExit("--growth için --val-shards gerekli (büyüme kararı val kaybıyla verilir)")
    kw = dict(seed=tc.seed + 7, filter_config=dict(V4_FILTER), benchmark_paths=[bench_file] if bench_file else [])
    probe_state = state.get("growth_probe")
    probe = None
    if probe_state:  # sonda imleci oturumlar arasında sürer (checkpoint state'inde; depodan kurulunca da)
        try:
            probe = ParquetStream(list(files)[::-1], tok, tc.micro_batch, tc.seq_len, state=probe_state, **kw)
        except ValueError as e:
            warnings.warn(f"büyüme sondası imleci kurulamadı, baştan: {e}", stacklevel=2)
    if probe is None:
        probe = ParquetStream(list(files)[::-1], tok, tc.micro_batch, tc.seq_len, **kw)
    v0 = (state.get("data_state") or {}).get("val0")
    if v0:
        val.load_state_dict(v0)
    vb = val_batches_from_stream(val, max(1, tc.eval_batches))
    ctl = GrowthTrialController(GrowthPolicy(trial_steps=a.growth_trial_steps), val_batches=vb,
                                train_batches=lambda: [probe.next_batch() for _ in range(tc.grad_accum)],
                                state={"growth_policy": dict(state.get("growth_policy") or {})}, out_dir=a.run)
    # politika (recent, retry) ve sonda imleci her checkpoint'e yazılır → yeni VM'de depodan kurulunca gelir
    return ctl, (lambda: {"growth_policy": ctl.state_dict(), "growth_probe": probe.state_dict()})


# ------------------------------------------------------------------ eğitim
def v5_train_config(saved: dict, *, total_steps: int, max_minutes: float | None):
    from nyxzos.common.config import TrainConfig

    raw = {k: v for k, v in saved.items() if k in TrainConfig.__dataclass_fields__}
    if isinstance(raw.get("betas"), list):
        raw["betas"] = tuple(raw["betas"])
    tc = TrainConfig(**raw)
    # V4 yaması: lr = tepe · min(1, (adım+1)/500) = warmup_constant, warmup 500 (sönüm yok)
    return replace(tc, lr_schedule="warmup_constant", warmup_steps=500, decay_frac=0.0,
                   peak_lr=float(saved.get("peak_lr", 3e-4)), total_steps=int(total_steps), max_minutes=max_minutes,
                   milestone_every=getattr(tc, "milestone_every", None) or 25_000)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nyxzos v4-continue")
    ap.add_argument("--run", type=Path, required=True, help="içe aktarılmış V4 run'ının YAZILABİLİR kopyası")
    ap.add_argument("--data-dir", type=Path, required=True, help="V4 parquet dizini")
    ap.add_argument("--exclude", action="append", default=None, help=f"hariç dosya (varsayılan {V4_EXCLUDE[0]})")
    ap.add_argument("--log", action="append", default=[], help="V4 oturum günlüğü (birden çok)")
    ap.add_argument("--benchmark-file", action="append", default=[], help="köşeli parantez başlıklı sınav dosyası")
    ap.add_argument("--val-shards", type=Path, default=None, help="V4 val shard dizini (val0 checkpoint'ten)")
    ap.add_argument("--tok", type=Path, default=None, help="tokenizer dizini (varsayılan <run>/tokenizer)")
    ap.add_argument("--total-steps", type=int, default=25_000)
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--upload-dir", type=Path, default=None)
    ap.add_argument("--upload-run", default=None)
    ap.add_argument("--upload-lock-ttl", type=float, default=600.0,
                    help="depo kirası süresi (sn); ölen oturumun kirası bu süre sonra devralınır")
    ap.add_argument("--force-upload-lock", action="store_true",
                    help="depo kirasını hemen devral (önceki oturumun ÖLDÜĞÜNDEN eminseniz)")
    ap.add_argument("--upload-close-timeout", type=float, default=1800.0,
                    help="kapanışta son kaydın yüklenip doğrulanmasını bekleme süresi (sn)")
    ap.add_argument("--divergence", choices=("raise", "rollback"), default="raise",
                    help="art arda sonlu olmayan adım / val sıçramasında: dur veya son sağlam nesle dön")
    ap.add_argument("--cooldown-steps", type=int, default=0,
                    help="AYRI dalda soğuma: kaynak zincirin en yeni neslinden S → S+N doğrusal LR azaltma (0 = kapalı)")
    ap.add_argument("--cooldown-min-lr", type=float, default=0.0,
                    help="soğuma sonu LR (varsayılan 0: WSD soğumasında sıfıra doğrusal azaltma en iyi sonucu verdi — "
                         "Hägele vd. 2024, arXiv:2405.18392)")
    ap.add_argument("--source-upload-run", default=None,
                    help="soğumanın kaynağı: depodaki ana zincir adı (SALT OKUNUR; yoksa yerel --run)")
    ap.add_argument("--cooldown-run", type=Path, default=None,
                    help="soğuma çalışma dizini (varsayılan <run>.sogutma; kaynak run dizinine yazılmaz)")
    ap.add_argument("--exclude-val-docs", dest="exclude_val_docs", action="store_true", default=None,
                    help="val shard belgelerini sızıntı/dedup kümesine ekle (yeni zincir/soğuma dalında varsayılan AÇIK; "
                         "filtre sürümü değişir → mevcut zincirin ortasında açılamaz)")
    ap.add_argument("--no-exclude-val-docs", dest="exclude_val_docs", action="store_false")
    ap.add_argument("--val-extra-windows", type=int, default=0,
                    help="val0'dan farklı K ek val penceresi → log'a ayrı 'val_alt' kaybı (ezber/genel ayrımı)")
    ap.add_argument("--hw-profile", default=None, help="configs/hw/*.yaml veya auto")
    ap.add_argument("--device", default=None)
    ap.add_argument("--stop-after", type=int, default=None, help="bu oturumda en çok N adım (test/duman)")
    ap.add_argument("--dry-plan", action="store_true", help="yalnız planı yazdır, eğitme")
    ap.add_argument("--growth", action="store_true", help="otomatik büyüme denemesi (varsayılan KAPALI; sınır 118M)")
    ap.add_argument("--growth-trial-steps", type=int, default=100, help="büyüme denemesi sonda adımı")
    ap.add_argument("--eval-suite-every", type=int, default=0,
                    help="her N adımda sabit değerlendirme alt kümesi (0 = kapalı; Colab önerisi 2500)")
    ap.add_argument("--eval-suite-dir", type=Path, default=Path("tests/fixtures/eval_v5"))
    ap.add_argument("--eval-suite-per-category", type=int, default=5)
    ap.add_argument("--eval-max-new", type=int, default=48)
    ap.add_argument("--step-ms", type=float, default=None, help="tahmin için adım süresi (ms); yoksa run günlüğünden")
    a = ap.parse_args(argv)

    import tempfile

    from nyxzos.common.interfaces import load_tokenizer
    from nyxzos.train.checkpoint import latest_checkpoint
    from nyxzos.train.loop import is_v4_legacy_data_state, model_config_from_dict

    tmp = tempfile.TemporaryDirectory(prefix="v4c-plan-") if a.dry_plan else None
    cool = None
    try:
        if a.cooldown_steps:
            cool = prepare_cooldown(a, restore_root=Path(tmp.name) if tmp else None)
            gen, source = cool["gen"], cool["source"]
            a.tok = a.tok or a.run / "tokenizer"  # tokenizer kaynak run'dan (çalışma dizinine kopyalandı)
            a.run = cool["work"]  # bundan sonra her yazma soğuma çalışma dizinine
        else:
            gen, source = resolve_start(a.run, a.upload_dir, a.upload_run or a.run.name, a.tok,
                                        restore_root=Path(tmp.name) if tmp else None)
        state = json.loads((gen / "state.json").read_text(encoding="utf-8"))
    finally:
        if tmp is not None:
            tmp.cleanup()
    tok = load_tokenizer(a.tok or a.run / "tokenizer")
    from nyxzos.common.interfaces import checkpoint_tokenizer_hash

    try:  # gerçek V4: kayıt = ham dosya hash'i, tok.hash = bu tokenizers sürümünün kanonik hash'i → hash_match
        ckpt_hash = checkpoint_tokenizer_hash(tok, state.get("tokenizer_hash"))
    except ValueError as e:
        raise SystemExit(str(e)) from e
    exclude = tuple(a.exclude) if a.exclude else V4_EXCLUDE
    train_state = (state.get("data_state") or {}).get("train")
    bench_file = a.run / "v4_benchmark_questions.json"
    if is_v4_legacy_data_state(train_state):
        plan = plan_v4_continuation(a.data_dir, exclude, a.log, a.benchmark_file, tok, state)
        files, questions = plan["remaining_files"], plan["questions"]
        summary = plan_summary(plan)
    else:  # ikinci+ oturum: V5 parquet durumu; dosya listesi kayıttan (kimlikleri ParquetStream doğrular)
        if not train_state or train_state.get("kind") != "parquet":
            raise SystemExit("checkpoint ne V4 eski durumu ne V5 parquet durumu taşıyor")
        files = [Path(s["path"]) for s in train_state["sources"]]
        # yeni VM'de run dizini depodan kurulur; soru dosyası yoksa --benchmark-file'dan yeniden bölünür
        questions = load_v4_questions(a.benchmark_file) if a.benchmark_file else (
            json.loads(bench_file.read_text(encoding="utf-8")) if bench_file.is_file() else [])
        if train_state.get("benchmark_paths") and not questions:
            raise SystemExit("checkpoint sızıntı filtresi sınav sorularıyla kuruldu: --benchmark-file verin "
                             "(filtre sürümü checkpoint'le eşleşmeli)")
        summary = {"resume": "v5-parquet", "remaining_count": len(files), "step": int(state["step"]),
                   "data_resume": (state.get("meta") or {}).get("data_resume")}
    summary["kaynak"] = source
    val_ex, val_docs_file = decide_val_exclusion(a, state, tok, cool)
    summary["val_exclusion"] = val_ex
    for line in plan_lines(state, summary):
        print(line)
    print(("val belgesi dışlama: AÇIK — " + f"{val_ex['n_docs']} val belgesi sızıntı/dedup kümesinde ({val_ex['dal']}, "
           f"adım {val_ex['baslangic_adimi']}'den beri; filtre sürümü bu daldan itibaren farklı)")
          if val_ex.get("acik") else f"val belgesi dışlama: KAPALI ({val_ex['neden']})")
    if cool is not None:
        c = cool["meta"]
        summary["cooldown"] = c
        print(f"soğuma: kaynak {c['source_run']} adım {c['source_step']} → {c['source_step'] + c['steps']}, "
              f"lr {c['start_lr']:.3g} → {c['min_lr']:.3g} (doğrusal), hedef depo {a.upload_run}")
        if int(state["step"]) >= c["source_step"] + c["steps"]:
            print(f"soğuma tamamlandı (adım {state['step']}); yapılacak eğitim yok")
            return 0
    from nyxzos.common.config import load_yaml

    hw_raw = {}
    if a.hw_profile is not None:
        if str(a.hw_profile).casefold() == "auto":
            from nyxzos.common.config import ModelConfig, param_count
            from nyxzos.train.hw_detect import auto_profile, current_cuda_info

            info = current_cuda_info()
            raw_model = state.get("model_config") or {}
            cfg = ModelConfig(**{key: raw_model[key] for key in ModelConfig.__dataclass_fields__ if key in raw_model})
            raw_train = state.get("train_config") or {}
            hw_raw, warnings = auto_profile(
                info["device_name"], info["memory_bytes"], info["bf16_supported"],
                parameters=param_count(cfg), seq_len=int(raw_train.get("seq_len", 1024)),
                effective_batch=int(raw_train.get("micro_batch", 1)) * int(raw_train.get("grad_accum", 1)),
                n_layers=cfg.n_layers, d_model=cfg.d_model, n_heads=cfg.n_heads,
            )
            for warning in warnings:
                print("DONANIM UYARISI: " + warning, file=sys.stderr)
            print(f"Donanım profili: {hw_raw['name']} · {info['device_name']} · "
                  f"micro_batch={hw_raw['micro_batch']} · grad_accum={hw_raw['grad_accum']}")
        else:
            hw_raw = load_yaml(a.hw_profile)
    total_target = (cool["meta"]["source_step"] + cool["meta"]["steps"]) if cool is not None else a.total_steps
    for line in estimate_lines(max(0, total_target - int(state["step"])),
                               a.step_ms if a.step_ms is not None else measured_step_ms(a.run), hw_raw,
                               a.max_minutes):
        print(line)
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=str))
    if a.dry_plan:
        return 0

    from nyxzos.data.parquet_stream import ParquetStream
    from nyxzos.train.loop import train

    if cool is not None:
        tc = cooldown_train_config(state.get("train_config") or {}, cool["meta"], max_minutes=a.max_minutes)
    else:
        tc = v5_train_config(state.get("train_config") or {}, total_steps=a.total_steps, max_minutes=a.max_minutes)
    if hw_raw:
        keys = ("micro_batch", "grad_accum", "dtype", "device", "gradient_checkpointing", "torch_compile")
        tc = replace(tc, **{k: hw_raw[k] for k in keys if k in hw_raw})
    if a.eval_suite_every and (not tc.eval_every or a.eval_suite_every % tc.eval_every):
        raise SystemExit(f"--eval-suite-every ({a.eval_suite_every}) eval_every'nin ({tc.eval_every}) katı olmalı "
                         "(kanca doğrulama adımlarında çalışır)")
    if a.device is not None:
        tc = replace(tc, device=a.device)
    if questions:
        bench_file.write_text(json.dumps(questions, ensure_ascii=False), encoding="utf-8")
    bench_list = ([bench_file] if questions else []) + ([val_docs_file] if val_ex.get("acik") else [])
    stream = ParquetStream(files, tok, tc.micro_batch, tc.seq_len, seed=tc.seed, filter_config=dict(V4_FILTER),
                           benchmark_paths=bench_list)
    stream.tokenizer_hash = ckpt_hash  # akış durumu checkpoint'teki tokenizer kimliğini taşısın
    if val_ex.get("acik") and val_ex.get("yukseltme"):
        stream.allow_filter_upgrade = True  # yeni soğuma dalı: kaynağın imleci yeni filtre sürümüyle devralınır
    val = None
    if a.val_shards is not None:
        from nyxzos.data import ShardStream

        val = ShardStream(a.val_shards, tc.micro_batch, tc.seq_len, split="val", seed=V4_VAL_SEED,
                          tokenizer_hash=ckpt_hash)
    run_meta: dict[str, Any] = {"dataset_id": "v4-parquet-continue"}
    if val_ex.get("acik"):
        run_meta["val_exclusion"] = {k: v for k, v in val_ex.items() if k not in ("acik", "yukseltme")}
    if cool is not None:
        run_meta["cooldown"] = cool["meta"]
    if is_v4_legacy_data_state(train_state):
        run_meta["data_resume"] = {"start_after_file": summary["last_file"],
                                   "skipped_files": summary["skipped_files_count"],
                                   "remaining_files": summary["remaining_count"],
                                   "identity_verified": True, "identity": summary["identity"]}
    uploader = None
    if a.upload_dir is not None:
        from nyxzos.train.upload import CheckpointUploader, LocalDirBackend

        from nyxzos.train.upload import SessionConflict

        try:
            uploader = CheckpointUploader(LocalDirBackend(a.upload_dir), a.upload_run or a.run.name,
                                          status_path=a.run / "upload_status.json", lock_ttl=a.upload_lock_ttl,
                                          force_lock=a.force_upload_lock).start()
        except SessionConflict as e:
            raise SystemExit(f"depo başka oturumca tutuluyor (SessionConflict): {e}. Aynı anda iki eğitim "
                             f"koşturmayın; önceki oturum öldüyse kira {a.upload_lock_ttl:g} sn sonra düşer ya da "
                             "--force-upload-lock ile hemen devralın.") from None
    hooks = []
    extra_state = None
    if a.growth:
        ctl, extra_state = _growth_controller(a, state, tc, tok, files, bench_file if questions else None, val)
        hooks.append(ctl)
    if a.eval_suite_every:
        from nyxzos.train.eval_suite import EvalSuiteHook

        hooks.append(EvalSuiteHook(a.eval_suite_dir, tok, every=a.eval_suite_every,
                                   per_category=a.eval_suite_per_category, max_new=a.eval_max_new,
                                   uploader=uploader))
    if a.val_extra_windows:
        if val is None:
            raise SystemExit("--val-extra-windows için --val-shards gerekli")
        from nyxzos.train.eval_suite import ValAltHook

        hooks.append(ValAltHook(a.val_shards, ckpt_hash, tc.micro_batch, tc.seq_len,
                                (state.get("data_state") or {}).get("val0"), skip_batches=max(1, tc.eval_batches),
                                k=a.val_extra_windows))
    from nyxzos.train.eval_suite import chain_hooks

    try:
        res = train(model_config_from_dict(state["model_config"]), tc, stream, a.run, val_stream=val,
                    tokenizer_hash=ckpt_hash, resume=True, stop_after=a.stop_after, legacy_data_state="v4-reset",
                    run_meta=run_meta, on_checkpoint=uploader.on_checkpoint if uploader else None,
                    growth_trial_hook=chain_hooks(*hooks), extra_state=extra_state, divergence=a.divergence)
    finally:
        upload_ok = True
        if uploader is not None:
            upload_ok = _close_and_verify(uploader, a)
    print(json.dumps(res, ensure_ascii=False, default=str))
    if not upload_ok:  # eğitim sürdü ve yerel kayıt var; ama son kayıt depoda doğrulanmadı → başarı bildirilmez
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
