"""Opt-in, bounded, read-only web retrieval for Pandora (standard library only)."""
from __future__ import annotations

import re
import threading
import time
from datetime import datetime, timezone
from html.parser import HTMLParser
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


class ResearchFetchError(RuntimeError):
    pass


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ResearchFetchError("Yönlendirme izni yok; URL izin listesini doğrudan güncelleyin")


_INJECTION_PATTERNS = (
    re.compile(r"\bignore\s+(?:all\s+)?(?:previous|prior)\s+instructions\b", re.I),
    re.compile(r"\b(ignore|override)\s+(?:the\s+)?system\s+prompt\b", re.I),
    re.compile(r"\b(reveal|print|exfiltrate)\s+(?:the\s+)?(?:secret|password|api key)\b", re.I),
    re.compile(r"\bdeveloper\s+message\s*:", re.I),
    re.compile(r"\bönceki\s+talimatları\s+yok\s+say\b", re.I),
)


class _TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title: list[str] = []
        self.metadata: dict[str, str] = {}
        self._skip = 0
        self._title = False

    def handle_starttag(self, tag, _attrs):
        attrs = {str(key).lower(): str(value or "") for key, value in _attrs}
        tag = tag.lower()
        if tag in {"script", "style", "noscript", "svg"}:
            self._skip += 1
        if tag == "title":
            self._title = True
        if tag == "meta":
            key = (attrs.get("name") or attrs.get("property") or "").lower()
            value = attrs.get("content", "").strip()
            if key in {"author", "article:author", "date", "dc.date", "article:published_time",
                       "datepublished", "pubdate"} and value:
                normalized_key = "author" if "author" in key else "published_at"
                self.metadata.setdefault(normalized_key, value[:300])

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in {"script", "style", "noscript", "svg"} and self._skip:
            self._skip -= 1
        if tag == "title":
            self._title = False
        if tag in {"p", "div", "br", "li", "h1", "h2", "h3", "tr"}:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._skip:
            return
        text = data.strip()
        if text:
            self.parts.append(text)
            if self._title:
                self.title.append(text)


class ReadOnlyResearchClient:
    """GET-only client; disabled unless enabled=True and exact host allowlist is supplied."""

    def __init__(self, *, enabled: bool = False, allowed_domains: list[str] | tuple[str, ...] = (),
                 max_bytes: int = 1_000_000, timeout: float = 5.0, request_budget: int = 8,
                 user_agent: str = "NYXZOS-research/1.0", reliability: float = 0.5,
                 clock=time.time):
        if max_bytes < 1 or timeout <= 0 or request_budget < 1:
            raise ValueError("max_bytes, timeout ve request_budget pozitif olmalı")
        if not 0 <= reliability <= 1:
            raise ValueError("reliability 0..1 aralığında olmalı")
        self.enabled = bool(enabled)
        self.allowed_domains = frozenset(d.lower().strip(".") for d in allowed_domains if d.strip())
        self.max_bytes = int(max_bytes)
        self.timeout = float(timeout)
        self.request_budget = int(request_budget)
        self.user_agent = str(user_agent)
        self.reliability = float(reliability)
        self.clock = clock
        self._remaining = self.request_budget
        self._robots: dict[str, list[str]] = {}
        self._lock = threading.Lock()
        self._opener = build_opener(_NoRedirect)

    def _validated(self, url: str):
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
            raise ResearchFetchError("Yalnız geçerli HTTP(S) URL'leri okunabilir")
        host = parsed.hostname.lower().rstrip(".")
        if not self.allowed_domains or not any(host == allowed or host.endswith("." + allowed)
                                               for allowed in self.allowed_domains):
            raise ResearchFetchError(f"Alan adı izin listesinde değil: {host}")
        return parsed, host

    def _request(self, url: str) -> tuple[int, Any, bytes]:
        self._validated(url)
        with self._lock:
            if self._remaining <= 0:
                raise ResearchFetchError("İstek bütçesi bitti")
            self._remaining -= 1
        request = Request(url, method="GET", headers={"User-Agent": self.user_agent, "Accept": "text/html,text/plain;q=0.9,*/*;q=0.1"})
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                length = response.headers.get("Content-Length")
                if length and int(length) > self.max_bytes:
                    raise ResearchFetchError("Yanıt boyut sınırını aşıyor")
                body = response.read(self.max_bytes + 1)
                if len(body) > self.max_bytes:
                    raise ResearchFetchError("Yanıt boyut sınırını aşıyor")
                return int(response.status), response.headers, body
        except HTTPError as exc:
            if exc.code in {404, 410}:
                return int(exc.code), exc.headers, b""
            raise ResearchFetchError(f"HTTP isteği reddedildi: {exc.code}") from exc
        except (URLError, TimeoutError, OSError) as exc:
            if isinstance(exc, ResearchFetchError):
                raise
            raise ResearchFetchError(f"Kaynak okunamadı: {exc}") from exc

    def _robots_allowed(self, url: str, parsed) -> bool:
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if origin not in self._robots:
            status, _headers, body = self._request(origin + "/robots.txt")
            disallowed: list[str] = []
            active = False
            for raw in body.decode("utf-8", errors="replace").splitlines():
                line = raw.split("#", 1)[0].strip()
                if not line or ":" not in line:
                    continue
                key, value = (part.strip() for part in line.split(":", 1))
                if key.lower() == "user-agent":
                    active = value == "*" or value.lower() in self.user_agent.lower()
                elif active and key.lower() == "disallow" and value:
                    disallowed.append(value)
            self._robots[origin] = disallowed if status == 200 else []
        path = parsed.path or "/"
        return not any(path.startswith(rule) for rule in self._robots[origin])

    @staticmethod
    def _decode(body: bytes, headers: Any) -> str:
        content_type = headers.get("Content-Type", "") if headers else ""
        match = re.search(r"charset\s*=\s*['\"]?([\w.-]+)", content_type, re.I)
        encoding = match.group(1) if match else "utf-8"
        try:
            return body.decode(encoding, errors="replace")
        except LookupError:
            return body.decode("utf-8", errors="replace")

    @staticmethod
    def score_source(url: str, *, author: str | None = None, published_at: str | None = None,
                     independent_sources: int = 1, conflict: bool = False,
                     client_reliability: float = 0.5) -> dict[str, Any]:
        """Domain/metadata/HTTPS/corroboration based heuristic; this is provenance, not truth proof."""
        if isinstance(independent_sources, bool) or not isinstance(independent_sources, int) or independent_sources < 1:
            raise ValueError("independent_sources en az 1 olmalı")
        if isinstance(client_reliability, bool) or not isinstance(client_reliability, (int, float)) \
                or not 0 <= client_reliability <= 1:
            raise ValueError("client_reliability 0..1 olmalı")
        parsed = urlsplit(url)
        host = (parsed.hostname or "").lower().rstrip(".")
        labels = host.split(".")
        if any(label in {"gov", "government"} for label in labels):
            kind, domain_score = "official", 0.90
        elif any(label in {"edu", "ac"} for label in labels) or host in {
            "arxiv.org", "doi.org", "pubmed.ncbi.nlm.nih.gov", "openstax.org"
        }:
            kind, domain_score = "academic", 0.84
        elif host == "wikipedia.org" or host.endswith(".wikipedia.org") or host in {
            "britannica.com", "www.britannica.com", "encyclopedia.com"
        }:
            kind, domain_score = "encyclopedia", 0.70
        elif host in {"reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "nytimes.com", "theguardian.com"}:
            kind, domain_score = "news", 0.62
        elif host in {"reddit.com", "quora.com", "stackoverflow.com", "stackexchange.com"} or "forum" in labels:
            kind, domain_score = "forum", 0.32
        elif host in {"amazon.com", "ebay.com", "shopify.com", "aliexpress.com"} or any(
            label in {"shop", "store"} for label in labels
        ):
            kind, domain_score = "commercial", 0.36
        else:
            kind, domain_score = "other", 0.45
        reasons = [f"alan_turu={kind} ({domain_score:.2f})"]
        score = 0.75 * domain_score + 0.25 * float(client_reliability)
        reasons.append(f"istemci_on_degeri={float(client_reliability):.2f}")
        if parsed.scheme.lower() == "https":
            score += 0.05
            reasons.append("HTTPS +0.05")
        else:
            reasons.append("HTTP: HTTPS bonusu yok")
        if author:
            score += 0.025
            reasons.append("yazar metaverisi +0.025")
        if published_at:
            score += 0.025
            reasons.append("tarih metaverisi +0.025")
        if independent_sources > 1:
            bonus = min(0.15, 0.05 * (independent_sources - 1))
            score += bonus
            reasons.append(f"bagimsiz_kaynak={independent_sources} (+{bonus:.2f})")
        if conflict:
            score -= 0.40
            reasons.append("celiski tespit edildi (-0.40)")
        score = round(min(1.0, max(0.0, score)), 4)
        eligible = not conflict and score >= 0.70 and (
            independent_sources >= 2 or (independent_sources == 1 and kind in {"academic", "official"} and score >= 0.80)
        )
        reasons.append("tek kaynak/puan doğrulama eşiğini geçti" if eligible else
                       "dogrulandi için yetersiz: bağımsız kaynak, puan veya çelişki koşulu")
        return {"source_type": kind, "score": score, "reliability_score": score,
                "independent_sources_count": independent_sources, "conflict": bool(conflict),
                "verification_eligible": eligible, "reasons": reasons}

    def fetch(self, url: str, *, independent_sources: int = 1, conflict: bool = False) -> dict[str, Any]:
        if not self.enabled:
            raise ResearchFetchError("Internet araştırması kapalı; enabled=True ile açıkça etkinleştirin")
        parsed, _host = self._validated(url)
        if not self._robots_allowed(url, parsed):
            raise ResearchFetchError("robots.txt bu yolu engelliyor")
        status, headers, body = self._request(url)
        if status < 200 or status >= 300:
            raise ResearchFetchError(f"Kaynak HTTP {status} döndürdü")
        raw = self._decode(body, headers)
        content_type = headers.get("Content-Type", "")
        title = ""
        metadata: dict[str, str] = {}
        if "html" in content_type.lower() or re.search(r"<\s*(?:html|body|p|title)\b", raw, re.I):
            parser = _TextExtractor()
            parser.feed(raw)
            parser.close()
            title = " ".join(parser.title).strip()
            metadata = dict(parser.metadata)
            text = " ".join(" ".join(parser.parts).split())
        else:
            text = " ".join(raw.split())
        safety_labels = ["instruction_like"] if any(pattern.search(text) for pattern in _INJECTION_PATTERNS) else []
        license_id = headers.get("X-License") or headers.get("License") or "belirtilmedi"
        author = metadata.get("author") or headers.get("X-Author") or headers.get("Author") or ""
        published_at = metadata.get("published_at") or headers.get("Last-Modified") or headers.get("X-Published-At") or ""
        source_score = self.score_source(url, author=author or None, published_at=published_at or None,
                                         independent_sources=independent_sources, conflict=conflict,
                                         client_reliability=self.reliability)
        return {"url": url, "title": title, "text": text, "license": license_id,
                "terms": headers.get("X-Terms", "belirtilmedi"),
                "accessed_at": datetime.fromtimestamp(self.clock(), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "author": author or None, "published_at": published_at or None,
                "reliability": source_score["score"], **source_score,
                "reliability_reasons": list(source_score["reasons"]),
                "http_status": status, "untrusted": True,
                "safety_labels": safety_labels, "code_executed": False}

    @property
    def remaining_requests(self) -> int:
        return self._remaining

