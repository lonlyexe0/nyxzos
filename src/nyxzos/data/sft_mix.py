"""CLI: python -m nyxzos.data.sft_mix --out runs/sft_mix.jsonl

Küçük Türkçe SFT karışımı:
- `nyxzos.data.sft_synth` (programatik çok turlu Türkçe sohbetler)
- `tests/data/fixtures/chat_tiny.jsonl` (el yazımı temel sohbetler)
- Varsa `nyxzos.collect` editör onaylı insan bağışları (`onayli.jsonl`)

Garantiler:
- Model/öğretmen kaynaklı kayıtlar yalnız açık insan onayıyla dahil edilir ve ayrı etiketlenir.
- Origin, kaynak ve lisans etiketleri korunur.
- Aile bazlı (family_id) deterministik train/val/(test) ayrımı: aynı aile iki split'te yer almaz.
- Kaynak oranları parametrelidir; atomik JSONL ve denetim raporu üretir.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

from nyxzos.data.clean import clean_text
from nyxzos.data.dedup import StreamingDedupIndex
from nyxzos.data.leakage import GSM8K_CANARY_GUID, LeakageFilter, auto_exam_filter, merge_leakage_filters
from nyxzos.data.sft_schema import load_sft_pilot, validate_conversation, validate_pilot_record
from nyxzos.data.sft_synth import generate_conversations

FORBIDDEN_LLM_ORIGIN_TOKENS = frozenset(
    {
        "model",
        "teacher",
        "llm",
        "ai",
        "distill",
        "distilled",
        "gpt",
        "chatgpt",
        "openai",
        "claude",
        "anthropic",
        "gemini",
        "llama",
        "mistral",
        "qwen",
        "deepseek",
        "synthetic_llm",
        "llm_generated",
        "llm_synthetic",
        "model_generated",
        "assistant_model",
    }
)
_ORIGIN_SPLIT_RE = re.compile(r"[^a-z0-9]+")

DEFAULT_FIXTURE_PATH = Path(__file__).resolve().parents[3] / "tests" / "data" / "fixtures" / "chat_tiny.jsonl"
MIX_CATEGORIES = frozenset({
    "gundelik", "soru-cevap", "cok-turlu", "mantik", "matematik-aciklama",
    "talimat", "hata-duzeltme", "belirsizlik", "baglam-hatirlama", "deyim", "diger",
})
_CATEGORY_TO_PILOT = {
    "belirsizlik": "bilmiyorum", "baglam-hatirlama": "baglam-hatirlama", "diger": "gundelik",
}
_CATEGORY_ALIASES = {
    "bilmiyorum": "belirsizlik", "aciklama-isteme": "soru-cevap",
    "birim-donusumu": "matematik-aciklama", "unit-conversion": "matematik-aciklama",
    "dil-bilgisi": "soru-cevap", "language-knowledge": "soru-cevap",
    "tarih-saat": "soru-cevap", "date-time": "soru-cevap",
    "kibar-ret": "belirsizlik", "polite-refusal": "belirsizlik",
}


def _approved_model_origin(record: dict[str, Any]) -> bool:
    meta = record.get("meta") if isinstance(record.get("meta"), dict) else {}
    review = meta.get("review") if isinstance(meta.get("review"), dict) else {}
    return bool(any(record.get(k) is True or meta.get(k) is True for k in ("human_onayi", "insan_onayi"))
                or (review.get("status") == "approved" and meta.get("consent") is True))


def _load_eval_hashes(path: str | Path | None) -> set[str]:
    if path is None:
        return set()
    p = Path(path)
    hashes: set[str] = set()
    for line in p.read_text(encoding="utf-8").splitlines():
        value = line.strip().split()[0] if line.strip() and not line.lstrip().startswith("#") else ""
        if re.fullmatch(r"[0-9a-fA-F]{64}", value):
            hashes.add(value.lower())
    return hashes


def _infer_category(row: dict[str, Any]) -> str:
    meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    requested = str(row.get("mix_kategori", meta.get("mix_kategori", row.get("kategori", "gundelik"))))
    requested = _CATEGORY_ALIASES.get(requested, requested)
    if requested not in MIX_CATEGORIES:
        requested = "diger"
    return requested


def _is_memory_source(*values: Any) -> bool:
    markers = {"memory", "memory_store", "memory_export", "mnemosyne_memory", "hatirla", "user_memory", "research_memory"}
    for value in values:
        if isinstance(value, str) and value.strip().lower().replace("-", "_") in markers:
            return True
    return False


def is_forbidden_llm_origin(origin: Any) -> bool:
    """`origin` değeri model/teacher/LLM kökeni belirtiyorsa True döner."""
    if origin is None:
        return False
    raw = str(origin).strip().lower()
    if not raw:
        return False
    if raw in FORBIDDEN_LLM_ORIGIN_TOKENS:
        return True
    tokens = [tok for tok in _ORIGIN_SPLIT_RE.split(raw) if tok]
    return any(tok in FORBIDDEN_LLM_ORIGIN_TOKENS for tok in tokens)


def _record_has_forbidden_llm_origin(record: dict[str, Any]) -> bool:
    meta = record.get("meta") if isinstance(record.get("meta"), dict) else {}
    if is_forbidden_llm_origin(record.get("origin")) or is_forbidden_llm_origin(meta.get("origin")):
        return True
    for bad_key in ("teacher", "teacher_model", "llm_model", "model_name"):
        if record.get(bad_key) or meta.get(bad_key):
            return True
    return False


def _extract_origin(record: dict[str, Any], *, default_origin: str) -> str:
    meta = record.get("meta") if isinstance(record.get("meta"), dict) else {}
    top_o = record.get("origin")
    meta_o = meta.get("origin")
    if isinstance(meta_o, str) and meta_o.strip():
        return meta_o.strip()
    if isinstance(top_o, str) and top_o.strip():
        return top_o.strip()
    return default_origin


def _canonical_messages_hash(messages: Sequence[dict[str, str]]) -> str:
    payload = json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _extract_family_id(record: dict[str, Any], *, prefix: str, msg_hash: str) -> str:
    meta = record.get("meta") if isinstance(record.get("meta"), dict) else {}
    review = meta.get("review") if isinstance(meta.get("review"), dict) else {}
    for cand in (review.get("family_id"), record.get("family_id"), meta.get("family_id")):
        if isinstance(cand, str) and cand.strip():
            fid = cand.strip()
            return fid if fid.startswith(f"{prefix}:") else f"{prefix}:{fid}"
    return f"{prefix}:{msg_hash[:16]}"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


def _atomic_write_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        for row in records:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(tmp, path)


def _load_jsonl_source(
    paths: Sequence[Path],
    *,
    source_name: str,
    family_prefix: str,
    default_origin: str,
    require_approved: bool,
    mask_pii: bool,
    allow_memory_sources: bool,
    rejected: Counter[str],
) -> list[dict[str, Any]]:
    loaded: list[dict[str, Any]] = []
    canary_lower = GSM8K_CANARY_GUID.lower()
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"SFT girdi dosyası bulunamadı: {p}")
        with p.open("r", encoding="utf-8") as fh:
            for line_no, raw_line in enumerate(fh, 1):
                stripped = raw_line.strip()
                if not stripped:
                    continue
                if canary_lower in stripped.lower():
                    rejected["canary_guid"] += 1
                    continue
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError:
                    rejected["invalid_json"] += 1
                    continue
                if isinstance(obj, list):
                    obj = {"messages": obj}
                if not isinstance(obj, dict):
                    rejected["invalid_record"] += 1
                    continue

                # 1. LLM-üretimi %0 kontrolü (origin=model/teacher/... kesin ret)
                if _record_has_forbidden_llm_origin(obj) and not _approved_model_origin(obj):
                    rejected["llm_origin"] += 1
                    continue

                meta_raw = obj.get("meta") if isinstance(obj.get("meta"), dict) else {}
                is_memory = (_is_memory_source(obj.get("source"), obj.get("kaynak"), meta_raw.get("source"),
                                               meta_raw.get("kaynak"), meta_raw.get("namespace"))
                             or "namespace" in obj or "verification_status" in obj)
                if is_memory:
                    if not allow_memory_sources:
                        rejected["memory_source"] += 1
                        continue
                    if not _approved_model_origin(obj):
                        rejected["memory_unapproved"] += 1
                        continue
                if require_approved:
                    review = meta_raw.get("review") if isinstance(meta_raw.get("review"), dict) else {}
                    if not (obj.get("human_onayi") is True or obj.get("insan_onayi") is True
                            or meta_raw.get("human_onayi") is True or meta_raw.get("insan_onayi") is True
                            or review.get("status") == "approved"):
                        rejected["unapproved_donation"] += 1
                        continue
                    if meta_raw.get("consent") is False:
                        rejected["missing_consent"] += 1
                        continue

                messages = obj.get("messages")
                if not isinstance(messages, list):
                    rejected["missing_messages"] += 1
                    continue
                try:
                    validate_conversation(messages)
                except ValueError:
                    rejected["invalid_role_sequence"] += 1
                    continue

                cleaned_msgs: list[dict[str, str]] = []
                empty_turn = False
                for m in messages:
                    c_text, _ = clean_text(str(m["content"]), mask_pii_enabled=mask_pii)
                    if not c_text.strip():
                        empty_turn = True
                        break
                    cleaned_msgs.append({"role": str(m["role"]), "content": c_text})
                if empty_turn:
                    rejected["empty_turn_content"] += 1
                    continue

                origin = _extract_origin(obj, default_origin=default_origin)
                if is_forbidden_llm_origin(origin) and not _approved_model_origin(obj):
                    rejected["llm_origin"] += 1
                    continue

                mhash = _canonical_messages_hash(cleaned_msgs)
                family_id = _extract_family_id(obj, prefix=family_prefix, msg_hash=mhash)

                meta_out = dict(meta_raw)
                meta_out["origin"] = origin
                declared_source = str(meta_raw.get("source", meta_raw.get("kaynak", obj.get("source", source_name))))
                meta_out["source"] = declared_source
                meta_out["ingest_source"] = source_name
                meta_out["family_id"] = family_id
                meta_out.setdefault("source_file", str(p.name))
                meta_out.setdefault("source_line", line_no)
                meta_out.setdefault("license", meta_raw.get("license", meta_raw.get("lisans", "bilinmiyor")))
                mix_category = _infer_category(obj)

                loaded.append(
                    {
                        "messages": cleaned_msgs,
                        "origin": origin,
                        "source": source_name,
                        "declared_source": declared_source,
                        "license": str(meta_raw.get("license", meta_raw.get("lisans", "bilinmiyor"))),
                        "mix_category": mix_category,
                        "human_approved": _approved_model_origin(obj),
                        "family_id": family_id,
                        "meta": meta_out,
                        "_hash": mhash,
                    }
                )
    return loaded


def _sample_by_family(
    pool: list[dict[str, Any]],
    target: int,
    *,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Sonlu havuzdan en fazla `target` kaydı aileleri bütün tutarak deterministik seçer."""
    if target <= 0 or not pool:
        return []
    if len(pool) <= target:
        return list(pool)

    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in pool:
        by_family[row["family_id"]].append(row)

    fam_ids = sorted(by_family.keys())
    rng.shuffle(fam_ids)

    selected: list[dict[str, Any]] = []
    for fid in fam_ids:
        members = by_family[fid]
        if len(selected) + len(members) <= target:
            selected.extend(members)
        elif not selected:
            # Tek bir aile bile hedefi aşıyorsa en azından hedef kadarını al
            selected.extend(members[:target])
            break
    # Hedefin hâlâ altındaysak ve kısmi aile gerekiyorsa tekil kayıtlı kalanları ekle
    if len(selected) < target:
        used_fams = {r["family_id"] for r in selected}
        for fid in fam_ids:
            if fid in used_fams:
                continue
            need = target - len(selected)
            if need <= 0:
                break
            selected.extend(by_family[fid][:need])
    return selected


def _assign_family_splits_stratified(
    records: list[dict[str, Any]],
    *,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> dict[str, str]:
    """Aynı `family_id` yalnız tek split'te olacak şekilde kaynak-katmanlı deterministik split atar."""
    if val_ratio < 0.0 or test_ratio < 0.0 or val_ratio + test_ratio >= 1.0:
        raise ValueError("val_ratio/test_ratio negatif olamaz ve toplamları 1'den küçük olmalı")

    fams_by_source: dict[str, set[str]] = defaultdict(set)
    for row in records:
        fams_by_source[str(row["source"])].add(str(row["family_id"]))

    mapping: dict[str, str] = {}
    test_cut = int(round(test_ratio * 10_000))
    val_cut = test_cut + int(round(val_ratio * 10_000))

    for src in sorted(fams_by_source):
        fams = sorted(fams_by_source[src])
        for fid in fams:
            digest = hashlib.sha256(f"nyxzos-sft-mix:{seed}:{fid}".encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:8], "big") % 10_000
            if bucket < test_cut:
                mapping[fid] = "test"
            elif bucket < val_cut:
                mapping[fid] = "val"
            else:
                mapping[fid] = "train"

        # Her kaynakta yeterli aile varsa train ve istenen val/test boş kalmasın
        if len(fams) >= 2 and val_ratio > 0 and not any(mapping[f] == "val" for f in fams):
            donors = [f for f in fams if mapping[f] == "train"]
            if len(donors) >= 2:
                chosen = min(
                    donors,
                    key=lambda f: hashlib.sha256(f"fallback-val:{seed}:{f}".encode("utf-8")).digest(),
                )
                mapping[chosen] = "val"
        if len(fams) >= 3 and test_ratio > 0 and not any(mapping[f] == "test" for f in fams):
            donors = [f for f in fams if mapping[f] == "train"]
            if len(donors) >= 2:
                chosen = min(
                    donors,
                    key=lambda f: hashlib.sha256(f"fallback-test:{seed}:{f}".encode("utf-8")).digest(),
                )
                mapping[chosen] = "test"
        if not any(mapping[f] == "train" for f in fams):
            mapping[fams[-1]] = "train"

    # Küresel emniyet: en az 2 aile varken val_ratio > 0 ise val kesinlikle boş kalmasın
    all_fams = sorted(mapping.keys())
    if len(all_fams) >= 2 and val_ratio > 0 and "val" not in mapping.values():
        donors = [f for f in all_fams if mapping[f] == "train"]
        if len(donors) >= 2:
            chosen = min(
                donors,
                key=lambda f: hashlib.sha256(f"global-val:{seed}:{f}".encode("utf-8")).digest(),
            )
            mapping[chosen] = "val"

    return mapping


def build_sft_mix(
    out_jsonl: str | Path,
    *,
    total: int = 2000,
    synth_ratio: float = 0.70,
    fixture_ratio: float = 0.15,
    donations_ratio: float = 0.15,
    replay_ratio: float = 0.0,
    replay_paths: Sequence[str | Path] = (),
    fixture_path: str | Path | None = DEFAULT_FIXTURE_PATH,
    donations_paths: Sequence[str | Path] = (),
    require_approved_donations: bool = True,
    val_ratio: float = 0.10,
    test_ratio: float = 0.0,
    min_turns: int = 2,
    max_turns: int = 6,
    seed: int = 42,
    mask_pii: bool = True,
    allow_memory_sources: bool = False,
    eval_hashes_path: str | Path | None = None,
    near_duplicate_threshold: float = 0.88,
    category_quotas: dict[str, float] | None = None,
    train_out: str | Path | None = None,
    val_out: str | Path | None = None,
    test_out: str | Path | None = None,
    report_path: str | Path | None = None,
) -> dict[str, Any]:
    """Pilot şemasında programatik, insan ve açıkça insan onaylı öğretmen verisini karıştırır."""
    if total < 1:
        raise ValueError("total >= 1 olmalı")
    for name, val in (
        ("synth_ratio", synth_ratio),
        ("fixture_ratio", fixture_ratio),
        ("donations_ratio", donations_ratio),
        ("replay_ratio", replay_ratio),
    ):
        if not math.isfinite(float(val)) or val < 0.0:
            raise ValueError(f"{name} negatif olamaz: {val}")
    if replay_ratio > 1.0:
        raise ValueError("replay_ratio 1.0 değerini aşamaz")
    if bool(replay_paths) != (replay_ratio > 0):
        raise ValueError("replay_paths ve replay_ratio birlikte verilmeli; oran > 0 olmalı")
    if synth_ratio + fixture_ratio + donations_ratio + replay_ratio <= 0.0:
        raise ValueError("En az bir kaynak oranı > 0 olmalı")

    rejected: Counter[str] = Counter()
    rng = random.Random(seed)

    # 1. Sonlu insan kaynaklarını yükle (öncelik: onaylı bağışlar > chat_tiny fixture)
    don_paths = [Path(p) for p in donations_paths]
    donations_pool = (
        _load_jsonl_source(
            don_paths,
            source_name="collect_donations",
            family_prefix="donation",
            default_origin="human",
            require_approved=require_approved_donations,
            mask_pii=mask_pii,
            allow_memory_sources=allow_memory_sources,
            rejected=rejected,
        )
        if don_paths
        else []
    )
    replay_pool = (_load_jsonl_source(
        [Path(p) for p in replay_paths], source_name="replay", family_prefix="replay",
        default_origin="programatik", require_approved=False, mask_pii=mask_pii,
        allow_memory_sources=allow_memory_sources, rejected=rejected,
    ) if replay_paths and replay_ratio > 0 else [])

    fixture_pool: list[dict[str, Any]] = []
    if fixture_path is not None and fixture_ratio > 0.0:
        fpath = Path(fixture_path)
        fixture_pool = _load_jsonl_source(
            [fpath],
            source_name="chat_tiny",
            family_prefix="fixture",
            default_origin="human",
            require_approved=False,
            mask_pii=mask_pii,
            allow_memory_sources=allow_memory_sources,
            rejected=rejected,
        )

    # Havuz içi ve havuzlar arası birebir tekilleştirme (bağış > fixture)
    seen_hashes: set[str] = set()
    dedup_donations: list[dict[str, Any]] = []
    for row in donations_pool:
        if row["_hash"] in seen_hashes:
            rejected["exact_duplicate"] += 1
            continue
        seen_hashes.add(row["_hash"])
        dedup_donations.append(row)

    dedup_fixture: list[dict[str, Any]] = []
    for row in fixture_pool:
        if row["_hash"] in seen_hashes:
            rejected["exact_duplicate"] += 1
            continue
        seen_hashes.add(row["_hash"])
        dedup_fixture.append(row)

    dedup_replay: list[dict[str, Any]] = []
    for row in replay_pool:
        if row["_hash"] in seen_hashes:
            rejected["exact_duplicate"] += 1
            continue
        seen_hashes.add(row["_hash"])
        dedup_replay.append(row)

    # 2. Kaynak kotalarını hesapla (aktif kaynak oranlarına göre normalize edilir;
    #    sonlu havuzlar kopyalanmadan en fazla mevcut benzersiz sayıları kadar katkı verir)
    w_synth = float(synth_ratio) if synth_ratio > 0.0 else 0.0
    w_fix = float(fixture_ratio) if (fixture_ratio > 0.0 and dedup_fixture) else 0.0
    w_don = float(donations_ratio) if (donations_ratio > 0.0 and dedup_donations) else 0.0
    w_replay = float(replay_ratio) if (replay_ratio > 0.0 and dedup_replay) else 0.0
    w_sum = w_synth + w_fix + w_don + w_replay
    if w_sum <= 0.0:
        raise ValueError("Etkin kaynaklardan 0 geçerli kayıt bulundu (tüm kayıtlar reddedildi veya oranlar 0)")

    target_don = int(round(total * (w_don / w_sum))) if w_don > 0 else 0
    target_fix = int(round(total * (w_fix / w_sum))) if w_fix > 0 else 0
    target_replay = int(round(total * (w_replay / w_sum))) if w_replay > 0 else 0
    chosen_don = _sample_by_family(dedup_donations, min(target_don, len(dedup_donations)), rng=rng)
    chosen_fix = _sample_by_family(dedup_fixture, min(target_fix, len(dedup_fixture)), rng=rng)
    chosen_replay = _sample_by_family(dedup_replay, min(target_replay, len(dedup_replay)), rng=rng)

    remaining_for_synth = max(0, total - len(chosen_don) - len(chosen_fix) - len(chosen_replay))
    chosen_synth: list[dict[str, Any]] = []
    if w_synth > 0.0 and remaining_for_synth > 0:
        # Birebir tekrara düşenler olursa hedefi karşılamak için kontrollü üretim payı
        synth_seed = seed
        attempts = 0
        while len(chosen_synth) < remaining_for_synth and attempts < 4:
            need = remaining_for_synth - len(chosen_synth)
            batch_n = need if attempts == 0 else max(need * 2, 32)
            raw_synth = generate_conversations(
                batch_n,
                seed=synth_seed,
                min_turns=min_turns,
                max_turns=max_turns,
                # Split yalnız bu modülün son kapısında, son tekilleştirmeden
                # sonra bir kez atanır; üreticinin ara split'i kullanılmaz.
                val_ratio=0.0,
                test_ratio=0.0,
            )
            synth_seed += 9973
            attempts += 1
            for srow in raw_synth:
                if _record_has_forbidden_llm_origin(srow) and not _approved_model_origin(srow):
                    rejected["llm_origin"] += 1
                    continue
                msgs = srow["messages"]
                validate_conversation(msgs)
                mhash = _canonical_messages_hash(msgs)
                if mhash in seen_hashes:
                    rejected["exact_duplicate"] += 1
                    continue
                seen_hashes.add(mhash)
                origin = _extract_origin(srow, default_origin="programatik")
                fid = _extract_family_id(srow, prefix="synth", msg_hash=mhash)
                meta_out = dict(srow.get("meta", {}))
                meta_out["origin"] = origin
                meta_out["source"] = "sft_synth"
                meta_out["family_id"] = fid
                meta_out["license"] = "NYXZOS programatik"
                mix_category = _infer_category(srow)
                chosen_synth.append(
                    {
                        "messages": msgs,
                        "origin": origin,
                        "source": "sft_synth",
                        "declared_source": "sft_synth",
                        "license": "NYXZOS programatik",
                        "mix_category": mix_category,
                        "human_approved": False,
                        "family_id": fid,
                        "meta": meta_out,
                        "_hash": mhash,
                    }
                )
                if len(chosen_synth) >= remaining_for_synth:
                    break

    combined = chosen_don + chosen_fix + chosen_replay + chosen_synth
    if not combined:
        raise ValueError("Karışım için 0 geçerli sohbet kaydı üretildi")

    # Eval hash listesi + 13-gram/canary LeakageFilter; ardından exact ve MinHash/LSH.
    leakage = merge_leakage_filters(LeakageFilter(exact_hashes=_load_eval_hashes(eval_hashes_path)),
                                    auto_exam_filter())
    leakage_kept: list[dict[str, Any]] = []
    for row in combined:
        texts = [str(message["content"]) for message in row["messages"]]
        matches = [leakage.check(text) for text in texts]
        match = next((item for item in matches if item.blocked), leakage.check("\n".join(texts)))
        if match.blocked:
            rejected["eval_leakage:" + str(match.reason)] += 1
            continue
        leakage_kept.append(row)
    combined = leakage_kept
    if not combined:
        raise ValueError("Eval sızıntı filtresinden sonra geçerli kayıt kalmadı")

    near_index = StreamingDedupIndex(jaccard_threshold=near_duplicate_threshold, run_near=True)
    record_texts = ["\n".join(m["content"] for m in row["messages"]) for row in combined]
    for text in record_texts:
        near_index.add(text)
    dedup_result = near_index.finalize()
    keep_set = set(dedup_result.kept_indices)
    if len(keep_set) < len(combined):
        rejected["near_duplicate"] += len(combined) - len(keep_set)
        combined = [row for i, row in enumerate(combined) if i in keep_set]
    if not combined:
        raise ValueError("Tekilleştirmeden sonra geçerli kayıt kalmadı")

    # Kategori kotaları yalnız gerçekten mevcut kategorilere normalize edilir;
    # bulunmayan kategoriler için kayıt uydurulmaz ve eksik kota raporda görünür.
    available_categories = sorted({row["mix_category"] for row in combined})
    weights = category_quotas or {category: 1.0 for category in available_categories}
    if any(key not in MIX_CATEGORIES or not isinstance(value, (int, float)) or value < 0
           for key, value in weights.items()) or sum(weights.values()) <= 0:
        raise ValueError("category_quotas yalnız bilinen kategori adları ve pozitif toplam ağırlık içermeli")
    normalized_category_weights = {key: float(value) / sum(weights.values()) for key, value in weights.items()}
    quota_targets = {key: int(total * value) for key, value in normalized_category_weights.items()}
    for category in sorted(normalized_category_weights, key=lambda key: (-normalized_category_weights[key], key))[: total - sum(quota_targets.values())]:
        quota_targets[category] += 1
    quota_selected: list[dict[str, Any]] = []
    for category in sorted(quota_targets):
        candidates = [row for row in combined if row["mix_category"] == category]
        candidates.sort(key=lambda row: hashlib.sha256(f"{seed}:{row['_hash']}".encode()).digest())
        quota_selected.extend(candidates[:quota_targets[category]])
        if len(candidates) < quota_targets[category]:
            rejected["category_quota_unfilled"] += quota_targets[category] - len(candidates)
    if category_quotas is not None:
        combined = quota_selected
    if not combined:
        raise ValueError("Kategori kotalarına uyan kayıt kalmadı")

    # 3. Aile bazlı deterministik train / val / (test) bölmesi
    fam_to_split = _assign_family_splits_stratified(
        combined,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    final_records: list[dict[str, Any]] = []
    for row in combined:
        sp = fam_to_split[row["family_id"]]
        meta_out = dict(row["meta"])
        meta_out["split"] = sp
        clean_row = {
            "id": f"sft-{row['_hash'][:24]}",
            "messages": row["messages"],
            "kaynak": str(row.get("declared_source", row["source"])),
            "lisans": str(row.get("license", "bilinmiyor")),
            "yazar_turu": ("programatik" if row["origin"] == "programatik" else
                           "model-taslak" if _record_has_forbidden_llm_origin(row) else "insan"),
            "kisisel_veri_temizlendi": True,
            "kategori": _CATEGORY_TO_PILOT.get(row["mix_category"], row["mix_category"]),
            "mix_kategori": row["mix_category"],
            "insan_onayi": bool(row.get("human_approved", False)),
            "origin": row["origin"],
            "source": str(row.get("declared_source", row["source"])),
            "ingest_source": row["source"],
            "family_id": row["family_id"],
            "split": sp,
            "meta": meta_out,
        }
        # Son kapı: LLM-üretimi %0 ve rol sırası doğrulaması
        if _record_has_forbidden_llm_origin(clean_row) and not _approved_model_origin(clean_row):
            raise RuntimeError(f"LLM kökenli kayıt çıktıya sızdı: {clean_row['origin']!r}")
        validate_conversation(clean_row["messages"])
        validate_pilot_record(clean_row)
        final_records.append(clean_row)

    rng.shuffle(final_records)

    # Aile örtüşmesi doğrulaması (0 olmalı)
    fams_per_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for row in final_records:
        fams_per_split[row["split"]].add(row["family_id"])
    overlap = (
        (fams_per_split["train"] & fams_per_split["val"])
        | (fams_per_split["train"] & fams_per_split["test"])
        | (fams_per_split["val"] & fams_per_split["test"])
    )
    if overlap:
        raise RuntimeError(f"Aile bazlı split ihlali tespit edildi: {sorted(overlap)[:5]}")

    # 4. Atomik JSONL yazımı
    out_path = Path(out_jsonl)
    _atomic_write_jsonl(out_path, final_records)
    # Mimari eğitim yükleyicisiyle aynı sözleşmeyi dosya düzeyinde de doğrula.
    load_sft_pilot([out_path])

    by_split = {sp: [r for r in final_records if r["split"] == sp] for sp in ("train", "val", "test")}
    written_split_paths: dict[str, str | None] = {"train": None, "val": None, "test": None}
    for sp, sp_path in (("train", train_out), ("val", val_out), ("test", test_out)):
        if sp_path is not None:
            p = Path(sp_path)
            _atomic_write_jsonl(p, by_split[sp])
            written_split_paths[sp] = str(p)

    # 5. Denetim raporu
    n_total = len(final_records)
    source_counts = Counter(r.get("ingest_source", r["source"]) for r in final_records)
    origin_counts = Counter(r["origin"] for r in final_records)
    category_counts: dict[str, dict[str, int]] = {}
    source_license_counts: Counter[str] = Counter()
    for row in final_records:
        category = row["mix_kategori"]
        bucket = category_counts.setdefault(category, {"examples": 0, "tokens": 0})
        bucket["examples"] += 1
        bucket["tokens"] += sum(len(message["content"].split()) for message in row["messages"])
        source_license_counts[f'{row["kaynak"]}|{row["lisans"]}'] += 1
    req_sum = synth_ratio + fixture_ratio + donations_ratio + replay_ratio
    report: dict[str, Any] = {
        "schema_version": 1,
        "total_records": n_total,
        "requested_total": int(total),
        "seed": int(seed),
        "val_ratio": float(val_ratio),
        "test_ratio": float(test_ratio),
        "requested_ratios": {
            "synth": round(synth_ratio / req_sum, 4),
            "fixture": round(fixture_ratio / req_sum, 4),
            "donations": round(donations_ratio / req_sum, 4),
            "replay": round(replay_ratio / req_sum, 4),
        },
        "actual_ratios": {
            "synth": round(source_counts.get("sft_synth", 0) / n_total, 4),
            "fixture": round(source_counts.get("chat_tiny", 0) / n_total, 4),
            "donations": round(source_counts.get("collect_donations", 0) / n_total, 4),
            "replay": round(source_counts.get("replay", 0) / n_total, 4),
        },
        "source_counts": {
            "sft_synth": int(source_counts.get("sft_synth", 0)),
            "chat_tiny": int(source_counts.get("chat_tiny", 0)),
            "collect_donations": int(source_counts.get("collect_donations", 0)),
            "replay": int(source_counts.get("replay", 0)),
        },
        "origin_counts": dict(sorted(origin_counts.items())),
        "category_counts": dict(sorted(category_counts.items())),
        "category_quota_targets": quota_targets,
        "source_license_counts": dict(sorted(source_license_counts.items())),
        "near_duplicate_threshold": float(near_duplicate_threshold),
        "eval_hash_file": str(eval_hashes_path) if eval_hashes_path is not None else None,
        "split_counts": {sp: len(by_split[sp]) for sp in ("train", "val", "test")},
        "family_counts": {
            "total": len(fam_to_split),
            "train": len(fams_per_split["train"]),
            "val": len(fams_per_split["val"]),
            "test": len(fams_per_split["test"]),
        },
        "family_overlap_count": len(overlap),
        "llm_origin_blocked": int(rejected.get("llm_origin", 0)),
        "llm_origin_ratio": round(sum(is_forbidden_llm_origin(r["origin"]) for r in final_records) / n_total, 6),
        "token_count_method": "boşlukla ayrılmış sözcük tahmini; tokenizer token sayısı değildir",
        "rejected": dict(sorted(rejected.items())),
        "out": str(out_path),
        "train_out": written_split_paths["train"],
        "val_out": written_split_paths["val"],
        "test_out": written_split_paths["test"],
    }

    rpath = Path(report_path) if report_path is not None else out_path.with_suffix(".report.json")
    _atomic_write_text(rpath, json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    report["report_path"] = str(rpath)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="NYXZOS Türkçe SFT karışım üreticisi (%0 LLM-üretimi, aile bazlı train/val)"
    )
    parser.add_argument("--out", required=True, help="Birleşik SFT karışım JSONL çıktı yolu")
    parser.add_argument("--total", type=int, default=2000, help="Hedef toplam sohbet sayısı")
    parser.add_argument("--synth-ratio", type=float, default=0.70, help="sft_synth (programatik) kaynak oranı")
    parser.add_argument("--fixture-ratio", type=float, default=0.15, help="chat_tiny temel fixture kaynak oranı")
    parser.add_argument("--donations-ratio", type=float, default=0.15, help="collect onaylı bağış kaynak oranı")
    parser.add_argument("--replay-ratio", type=float, default=0.0, help="eski görev örneklerinin replay oranı")
    parser.add_argument("--replay", nargs="*", default=[], help="önceki SFT JSONL görev örnekleri")
    parser.add_argument(
        "--fixture",
        default=str(DEFAULT_FIXTURE_PATH),
        help="Temel sohbet fixture JSONL yolu (varsayılan: tests/data/fixtures/chat_tiny.jsonl)",
    )
    parser.add_argument("--no-fixture", action="store_true", help="Temel fixture kaynağını devre dışı bırak")
    parser.add_argument(
        "--donations",
        nargs="*",
        default=[],
        help="Varsa nyxzos.collect incele onaylı bağış JSONL dosyaları",
    )
    parser.add_argument("--val-ratio", type=float, default=0.10, help="Aile bazlı doğrulama (val) oranı")
    parser.add_argument("--test-ratio", type=float, default=0.0, help="Aile bazlı iç test oranı")
    parser.add_argument("--min-turns", type=int, default=2, help="sft_synth en az kullanıcı-asistan tur çifti")
    parser.add_argument("--max-turns", type=int, default=6, help="sft_synth en fazla kullanıcı-asistan tur çifti")
    parser.add_argument("--seed", type=int, default=42, help="Deterministik tohum")
    parser.add_argument("--train-out", default=None, help="İsteğe bağlı yalnız train JSONL çıktısı")
    parser.add_argument("--val-out", default=None, help="İsteğe bağlı yalnız val JSONL çıktısı")
    parser.add_argument("--test-out", default=None, help="İsteğe bağlı yalnız test JSONL çıktısı")
    parser.add_argument("--report", default=None, help="Denetim raporu JSON yolu (varsayılan: <out>.report.json)")
    parser.add_argument("--eval-hashes", default=None, help="eval_v5 hashes.txt sızıntı eleme dosyası")
    parser.add_argument("--near-duplicate-threshold", type=float, default=0.88)
    parser.add_argument("--category-quotas", default=None,
                        help="Kategori ağırlıkları JSON nesnesi; ör. '{\"gundelik\":2,\"mantik\":1}'")
    parser.add_argument("--allow-memory-sources", action="store_true",
                        help="Yalnız insan onaylı, PII maskeli memory_export kayıtlarına açıkça izin ver")
    args = parser.parse_args(argv)

    fixture_arg = None if args.no_fixture else args.fixture
    try:
        category_quotas = json.loads(args.category_quotas) if args.category_quotas else None
    except json.JSONDecodeError as exc:
        parser.error(f"--category-quotas geçerli JSON olmalı: {exc}")
    if category_quotas is not None and not isinstance(category_quotas, dict):
        parser.error("--category-quotas JSON nesnesi olmalı")
    report = build_sft_mix(
        out_jsonl=args.out,
        total=args.total,
        synth_ratio=args.synth_ratio,
        fixture_ratio=0.0 if args.no_fixture else args.fixture_ratio,
        donations_ratio=args.donations_ratio,
        replay_ratio=args.replay_ratio,
        replay_paths=args.replay,
        fixture_path=fixture_arg,
        donations_paths=args.donations,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        min_turns=args.min_turns,
        max_turns=args.max_turns,
        seed=args.seed,
        eval_hashes_path=args.eval_hashes,
        near_duplicate_threshold=args.near_duplicate_threshold,
        category_quotas=category_quotas,
        allow_memory_sources=args.allow_memory_sources,
        train_out=args.train_out,
        val_out=args.val_out,
        test_out=args.test_out,
        report_path=args.report,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
