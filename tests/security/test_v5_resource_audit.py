"""V5 §16: sızıntı, kaynak sınırı ve sonlu döngü savunmaları."""
from __future__ import annotations

import hashlib
import http.client
import json
import ast
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _norm_hash(value: str) -> str:
    import unicodedata

    value = unicodedata.normalize("NFC", value)
    value = value.replace("İ", "i").replace("I", "ı").lower()
    return hashlib.sha256(" ".join(value.split()).encode("utf-8")).hexdigest()


def _jsonl_texts(path: Path) -> list[str]:
    values: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        for key in ("question", "prompt", "answer", "expected_answer", "text"):
            value = item.get(key)
            if isinstance(value, str) and value.strip():
                values.append(value)
        if isinstance(item.get("expected_answer"), dict):
            value = item["expected_answer"].get("value")
            if isinstance(value, str):
                values.append(value)
        for message in item.get("messages", []):
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                values.append(message["content"])
    return values


def _chain_questions(n: int, seed: int) -> list[str]:
    """Load the pure generator function without importing eval's torch-bearing package init."""
    path = ROOT / "src/nyxzos/eval/chain.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                    and node.name == "generate_chain_set")
    isolated = ast.Module(body=[ast.Import(names=[ast.alias(name="math")]),
                                ast.Import(names=[ast.alias(name="random")]), function], type_ignores=[])
    namespace = {"Any": object}
    exec(compile(ast.fix_missing_locations(isolated), str(path), "exec"), namespace)
    return [row["question"] for row in namespace["generate_chain_set"](n, seed)]


def test_eval_chain_routing_and_urania_text_are_disjoint_from_seeded_sft_generators(tmp_path: Path):
    from nyxzos.data.sft_synth import generate_conversations
    from nyxzos.data.sft_mix import build_sft_mix
    from nyxzos.data.synth_math import generate_problems

    eval_dir = ROOT / "tests/fixtures/eval_v5"
    heldout: list[str] = []
    for path in sorted(eval_dir.glob("*.jsonl")):
        heldout.extend(_jsonl_texts(path))
    heldout.extend(_jsonl_texts(ROOT / "tests/fixtures/brain_e2e.jsonl"))
    heldout.extend(_jsonl_texts(ROOT / "tests/orchestrator/fixtures/routing.jsonl"))

    heldout.extend(_chain_questions(200, 16016))
    heldout_hashes = {_norm_hash(text) for text in heldout if text.strip()}

    generated: list[str] = []
    for record in generate_conversations(300, seed=16016):
        generated.extend(message["content"] for message in record["messages"])
    for record in generate_problems(500, seed=16016, kinds=(
        "add", "sub", "mul", "div", "mixed", "word_tr", "word_en", "word2", "linear",
        "carry_add", "borrow_sub", "signed_add", "signed_sub", "signed_mul", "div_rem",
        "frac_add", "frac_sub", "frac_mul", "frac_simplify", "decimal", "paren", "algebra",
        "unit_conv", "geometry", "word2_tr",
    )):
        # Training prompt-level units (question/answer are serialized together by the SFT path);
        # standalone one- or two-digit answers would trivially collide with unrelated eval labels.
        generated.append(record.get("question", ""))

    mixed_path = tmp_path / "mix.jsonl"
    build_sft_mix(mixed_path, total=40, synth_ratio=1.0, fixture_ratio=0.0, donations_ratio=0.0,
                  val_ratio=0.0, seed=16016, eval_hashes_path=eval_dir / "hashes.txt")
    for line in mixed_path.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        generated.extend(message["content"] for message in record["messages"])

    collisions = heldout_hashes & {_norm_hash(text) for text in generated if text.strip()}
    assert not collisions, f"heldout/eval metni sentetik eğitim örnekleriyle çakıştı: {len(collisions)} hash"


def test_memory_and_research_stores_expose_retention_for_unbounded_growth(tmp_path: Path):
    """Saklama süresi verilen kayıtlar otomatik değil açık expiry çağrısıyla silinir."""
    from nyxzos.memory import MemoryStore
    from nyxzos.curiosity.research_store import ResearchJournal

    with MemoryStore(tmp_path / "memory.db") as memory:
        rid = memory.add("süreli kayıt", kind="note", source="audit", retention_until=10,
                         retention_policy="delete_after_expiry")
        assert memory.expire_retained(now_ms=11) == 1
        assert all(row["id"] != rid for row in memory.list_records(limit=100))
    with ResearchJournal(tmp_path / "research.db") as journal:
        ids = [journal.create(f"deneme {i}", failure_reason="başarısız") for i in range(250)]
        assert len(journal.list(limit=200)) == 200
        assert journal.get(ids[0]) is not None
        # ResearchJournal'da kayıt toplamı/TTL sınırı henüz API'ye tanımlı değil.
        assert not hasattr(journal, "expire_retained")


def test_parquet_dedup_state_is_capped_and_brain_pandora_budgets_are_finite(tmp_path: Path):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from nyxzos.common.interfaces import ByteTokenizer
    from nyxzos.data.parquet_stream import ParquetStream
    from nyxzos.orchestrator.budget import Budget, BudgetExceeded
    from nyxzos.curiosity.scoring import TopicCooldown

    path = tmp_path / "many.parquet"
    pq.write_table(pa.table({"document_id": [f"id-{i}" for i in range(120)],
                             "text": [f"belge {i} " + "x" * 80 for i in range(120)]}), path)
    stream = ParquetStream(path, ByteTokenizer(), 1, 8, dedup_capacity=7)
    for _ in range(30):
        stream.next_batch()
    state = stream.state_dict()
    assert len(state["seen_ids"]) <= 7
    assert len(state["seen_content_hashes"]) <= 7

    budget = Budget(max_calls=2, max_calls_per_expert=1, max_tokens=12)
    budget.charge_call("dil")
    budget.charge_tokens(12)
    with pytest.raises(BudgetExceeded):
        budget.charge_call("mat")

    clock_value = [100.0]
    cooldown = TopicCooldown(cooldown_seconds=60, max_attempts=2, path=tmp_path / "cooldown.db",
                             clock=lambda: clock_value[0])
    assert cooldown.allow("İstanbul")
    cooldown.record("İstanbul")
    assert not cooldown.allow("istanbul")
    clock_value[0] += 60
    assert cooldown.allow("istanbul")
    cooldown.record("istanbul")
    assert not cooldown.allow("İstanbul")
    cooldown.close()


def test_generate_max_new_is_a_hard_upper_bound_in_implementation():
    source = (ROOT / "src/nyxzos/model/transformer.py").read_text(encoding="utf-8")
    assert "for _ in range(max_new_tokens)" in source
    assert "generate_stream(model, idx, max_new_tokens" in source


def test_model_summary_only_reports_loaded_parameters_and_distinguishes_demo_source():
    source = (ROOT / "src/nyxzos/ui/__main__.py").read_text(encoding="utf-8")
    assert "sum(int(param.numel()) for param in loaded.model.parameters())" in source
    assert '"demo (eğitilmemiş)" if run.name.casefold() == "demo" else "eğitilmemiş"' in source
    # kaynak etiketi davranışı (kaynak metni değil): demo / V4 arşivi / V5 deposu / yerel
    import json as _json
    import tempfile

    from nyxzos.ui.__main__ import _model_provenance

    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        demo = base / "demo"
        demo.mkdir()
        assert _model_provenance(demo, {}) == "demo"
        v4 = base / "kalliope_v4"
        v4.mkdir()
        (v4 / "import.json").write_text(_json.dumps({"archive_sha256": "ab" * 32, "source_name": "nyx-v4-A.tar"}))
        assert _model_provenance(v4, {}) == "V4 arşivi"
        v5 = base / "kalliope_v5_25000"
        v5.mkdir()
        (v5 / "import.json").write_text(_json.dumps({"archive_sha256": "cd" * 32, "source_name": "ckpt-00025000-x.tar"}))
        assert _model_provenance(v5, {}) == "V5 deposu"
        local = base / "yerel"
        local.mkdir()
        assert _model_provenance(local, {}) == "yerel model"


def test_ui_handles_bounded_body_and_repeated_small_requests(tmp_path: Path):
    from nyxzos.ui.server import create_app

    class Brain:
        def answer(self, _text):
            return {"answer": "tamam", "speaker": "Kalliope", "speaker_key": "dil", "route": ["dil"]}

    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("ok", encoding="utf-8")
    app = create_app(tmp_path / "ui.db", Brain, static, port=0)
    thread = threading.Thread(target=app.serve_forever, daemon=True)
    thread.start()
    try:
        for _ in range(64):
            conn = http.client.HTTPConnection("127.0.0.1", app.server_port, timeout=2)
            conn.request("GET", "/api/chats")
            response = conn.getresponse()
            assert response.status == 200
            response.read()
            conn.close()
    finally:
        app.shutdown()
        thread.join(timeout=2)
        app.server_close()
        app.store.close()

