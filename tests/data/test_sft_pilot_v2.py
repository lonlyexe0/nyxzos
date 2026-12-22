import json
import re
from collections import Counter
from pathlib import Path

from nyxzos.data.dedup import StreamingDedupIndex
from nyxzos.data.leakage import LeakageFilter, load_benchmark_texts
from nyxzos.data.sft_schema import load_sft_pilot


ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "data" / "sft_pilot" / "pilot_v2.jsonl"
EVAL_DIR = ROOT / "tests" / "fixtures" / "eval_v5"


def _record_text(record):
    return "\n".join(message["content"] for message in record["messages"])


def test_pilot_v2_schema_quota_drafts_and_multi_turn_shape():
    records = load_sft_pilot([PILOT])
    assert len(records) == 200
    counts = Counter(row["kategori"] for row in records)
    assert counts == {category: 20 for category in (
        "gundelik", "soru-cevap", "cok-turlu", "mantik", "matematik-aciklama",
        "talimat", "hata-duzeltme", "bilmiyorum", "baglam-hatirlama", "deyim",
    )}
    assert all(row["yazar_turu"] == "model-taslak" and (row["insan_onayi"] is False or bool(row.get("onaylayan"))) for row in records)  # onay varsa onaylayan kayıtlı
    assert all(row["kisisel_veri_temizlendi"] is True for row in records)
    multi = [row for row in records if row["kategori"] == "cok-turlu"]
    assert all(3 <= sum(message["role"] == "user" for message in row["messages"]) <= 5 for row in multi)


def test_pilot_v2_has_no_eval_v5_hash_or_ngram_overlap():
    records = load_sft_pilot([PILOT])
    hash_path = EVAL_DIR / "hashes.txt"
    exact_hashes = {line.strip().lower() for line in hash_path.read_text(encoding="utf-8").splitlines()
                    if line.strip() and not line.lstrip().startswith("#")}
    benchmark_paths = sorted(EVAL_DIR.glob("*.jsonl"))
    leakage = LeakageFilter(load_benchmark_texts(benchmark_paths), exact_hashes=exact_hashes)
    blocked = [(row["id"], message["content"]) for row in records for message in row["messages"]
               if leakage.check(message["content"]).blocked]
    assert blocked == []


def test_pilot_v2_near_duplicate_rate_is_below_five_percent_and_no_obvious_pii():
    records = load_sft_pilot([PILOT])
    dedup = StreamingDedupIndex(jaccard_threshold=0.88, shingle_size=5, num_perm=128, seed=22)
    for row in records:
        text = _record_text(row)
        assert not re.search(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", text)
        assert not re.search(r"\b(?:\+?\d[\d ()-]{8,}\d)\b", text)
        dedup.add(text)
    result = dedup.finalize()
    near_dup_rate = (result.near_dropped + result.exact_dropped) / len(records)
    assert near_dup_rate < 0.05
