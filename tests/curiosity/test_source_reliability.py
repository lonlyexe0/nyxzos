from __future__ import annotations

import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from nyxzos.curiosity.research_store import ResearchJournal
from nyxzos.curiosity.queue import CuriosityQueue
from nyxzos.curiosity.web import ReadOnlyResearchClient
from nyxzos.memory import MemoryStore


class _MetaHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/robots.txt":
            body = b"User-agent: *\n"
            content_type = "text/plain"
        else:
            body = (b'<html><head><title>Local fixture</title><meta name="author" content="Ada Test">'
                    b'<meta property="article:published_time" content="2026-12-20"></head>'
                    b'<body><p>Fictional test content.</p></body></html>')
            content_type = "text/html; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-License", "fixture license")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


def test_source_score_uses_domain_https_metadata_independence_and_conflict():
    official = ReadOnlyResearchClient.score_source(
        "https://example.gov.tr/fact", author="official", published_at="2026-12-20")
    forum = ReadOnlyResearchClient.score_source("http://forum.example.com/post")
    corroborated_news = ReadOnlyResearchClient.score_source(
        "https://reuters.com/story", author="Reporter", published_at="2026-12-20", independent_sources=2)
    conflicted = ReadOnlyResearchClient.score_source(
        "https://arxiv.org/abs/1234", independent_sources=2, conflict=True)
    assert official["source_type"] == "official" and official["verification_eligible"]
    assert forum["source_type"] == "forum" and forum["score"] < 0.7 and not forum["verification_eligible"]
    assert corroborated_news["independent_sources_count"] == 2 and corroborated_news["verification_eligible"]
    assert not conflicted["verification_eligible"] and any("çelişki" in item for item in conflicted["reasons"])


def test_read_only_fetch_extracts_author_date_and_records_score_reason_without_network(tmp_path):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _MetaHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/page"
        fetched = ReadOnlyResearchClient(
            enabled=True, allowed_domains=["127.0.0.1"], request_budget=2, allow_private_ips=True
        ).fetch(url)
        assert fetched["author"] == "Ada Test"
        assert fetched["published_at"] == "2026-12-20"
        assert fetched["reliability_score"] == fetched["reliability"]
        assert fetched["source_type"] == "other"
        assert fetched["verification_eligible"] is False
        assert any("yazar metaverisi" in reason for reason in fetched["reliability_reasons"])
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def test_low_score_single_web_source_cannot_mark_journal_or_memory_verified(tmp_path):
    low_source = {
        "url": "https://forum.example.com/post", "title": "Forum fixture", "license": "fixture",
        "accessed_at": "2026-12-20T00:00:00Z", "reliability": 0.42, "reliability_score": 0.42,
        "source_type": "forum", "independent_sources_count": 1,
        "verification_eligible": False, "reliability_reasons": ["forum base score low"],
    }
    with MemoryStore(tmp_path / "memory.sqlite") as memory, \
            ResearchJournal(tmp_path / "research.sqlite") as journal:
        rid = journal.create("Fictional claim?", sources=[low_source], result="Fixture answer",
                             confidence=0.99, status="verified", claim_key="fixture_claim",
                             claim_value="value", memory=memory)
        entry = journal.get(rid)
        assert entry["status"] == "completed"
        assert "engellendi" in entry["method"] and "forum base score low" in entry["sources"][0]["reliability_reasons"]
        record = memory.list_records(namespace="research")[0]
        assert record["verification_status"] == "dogrulanmadi"
        assert record["confidence"] <= 0.59


def test_queue_journal_blocks_low_single_source_but_accepts_independent_sources():
    queue = CuriosityQueue(budget_steps=3)
    one_id = queue.propose("Low source fixture", 0.5, 0.7, 0.7, 0.1, "local:fixture")
    low = ReadOnlyResearchClient.score_source("https://forum.example.com/post")
    assert queue.add_scored_source(one_id, {"url": "https://forum.example.com/post", "license": "fixture", **low})
    queue.report(one_id, learned=True, info_gain=0.9)
    blocked = queue.log_entry(one_id)
    assert blocked["status"] == "in_progress"
    assert blocked["verification"]["passed"] is None
    assert blocked["verification"]["source_reliability"]["eligible"] is False

    two_id = queue.propose("Corroborated source fixture", 0.5, 0.7, 0.7, 0.1, "local:fixture")
    for host in ("reuters.com", "apnews.com"):
        scored = ReadOnlyResearchClient.score_source(f"https://{host}/story", author="Reporter",
                                                     published_at="2026-12-20", independent_sources=2)
        assert queue.add_scored_source(two_id, {"url": f"https://{host}/story", "license": "fixture", **scored})
    queue.report(two_id, learned=True, info_gain=0.9)
    verified = queue.log_entry(two_id)
    assert verified["status"] == "verified"
    assert verified["verification"]["source_reliability"]["eligible"] is True
