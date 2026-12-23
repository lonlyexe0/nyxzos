from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from nyxzos.curiosity.research_store import ResearchJournal
from nyxzos.curiosity.web import ReadOnlyResearchClient
from nyxzos.data.review_pool import ReviewPool
from nyxzos.memory import MemoryStore
from nyxzos.train.learn import LearnError, load_pool


class _ResearchFixture(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/robots.txt":
            body = b"User-agent: *\n"
            content_type = "text/plain"
        else:
            body = (b'<html><head><title>Fixture result</title>'
                    b'<meta name="author" content="Test Author">'
                    b'<meta name="date" content="2026-12-22"></head>'
                    b'<body><p>Fixture claim: the sample value is 42.</p></body></html>')
            content_type = "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-License", "CC BY 4.0")
        self.send_header("X-Author", "Test Author")
        self.send_header("X-Published-At", "2026-12-22")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


def test_web_research_memory_review_and_learn_require_all_gates(tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _ResearchFixture)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/claim"
        client = ReadOnlyResearchClient(enabled=True, allowed_domains=["127.0.0.1"], request_budget=4,
                                        reliability=1.0, allow_loopback=True)
        low = client.fetch(url)
        assert low["untrusted"] is True and low["code_executed"] is False

        # Even a caller-supplied high confidence cannot promote a low-rated single web source.
        with MemoryStore(tmp_path / "memory.sqlite") as memory, \
                ResearchJournal(tmp_path / "research.sqlite") as journal, \
                ReviewPool(tmp_path / "review.sqlite") as review:
            low_source = {key: low[key] for key in
                          ("url", "title", "license", "accessed_at", "reliability", "reliability_score",
                           "source_type", "independent_sources_count", "verification_eligible",
                           "reliability_reasons")}
            low_id = journal.create("Fixture iddiası?", sources=[low_source], result=low["text"],
                                    confidence=0.99, status="verified", claim_key="fixture_low",
                                    claim_value="42", memory=memory)
            assert journal.get(low_id)["status"] == "completed"
            low_memory = next(row for row in memory.list_records(namespace="research")
                              if row["subject_key"] == "fixture_low")
            assert low_memory["verification_status"] == "dogrulanmadi"

            # Simulate a fetch whose reliability record includes independent corroboration.
            corroborated = client.fetch(url, independent_sources=3)
            high_source = {key: corroborated[key] for key in
                           ("url", "title", "license", "accessed_at", "reliability", "reliability_score",
                            "source_type", "independent_sources_count", "verification_eligible",
                            "reliability_reasons")}
            high_id = journal.create("Corroborated fixture claim?", sources=[high_source],
                                     result=corroborated["text"], confidence=0.9, status="verified",
                                     claim_key="fixture_high", claim_value="42", memory=memory)
            assert journal.get(high_id)["status"] == "verified"
            high_memory = next(row for row in memory.list_records(namespace="research")
                               if row["subject_key"] == "fixture_high")
            assert high_memory["verification_status"] == "dogrulandi"

            # A verified user-memory record and low-confidence research memory must not become candidates.
            memory.add("Private user fact", namespace="user", kind="research", confidence=1.0,
                       verification_status="dogrulandi", source="user")
            assert review.ingest_research(memory) == 1
            pending = review.list_candidates(status="bekliyor")
            assert len(pending) == 1
            assert pending[0]["source_ref"] == high_memory["id"]
            assert review.approved_records() == []
            with pytest.raises(LearnError, match="onaylı kayıt yok"):
                load_pool(tmp_path / "review.sqlite")

            # Explicit owner consent is the only transition into the learn input pool.
            review.review(pending[0]["id"], "onayli", consent=True, note="Sahip onayladı")
            learned_input = load_pool(tmp_path / "review.sqlite")
            assert len(learned_input["records"]) == 1
            assert learned_input["records"][0]["insan_onayi"] is True
            assert learned_input["records"][0]["meta"]["review"]["consent"] is True
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()
