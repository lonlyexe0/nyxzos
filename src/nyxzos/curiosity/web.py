"""Opt-in, bounded, read-only web retrieval for Pandora (standard library only)."""
from __future__ import annotations

import http.client
import ipaddress
import re
import socket
import ssl
import threading
import time
import unicodedata
from datetime import datetime, timezone
from html.parser import HTMLParser
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import (
    HTTPHandler,
    HTTPRedirectHandler,
    HTTPSHandler,
    ProxyHandler,
    Request,
    build_opener,
)

STANDARD_WEB_PORTS: frozenset[int] = frozenset({80, 443})


class ResearchFetchError(RuntimeError):
    pass


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ResearchFetchError("Yönlendirme izni yok; URL izin listesini doğrudan güncelleyin")


class _DisabledProxyHandler(ProxyHandler):
    """Ortam proxy değişkenlerini (HTTP_PROXY/HTTPS_PROXY) tamamen devre dışı bırakır."""

    def __init__(self):
        super().__init__({})

    def http_request(self, request):
        return request

    https_request = http_request


_INVISIBLE_CHARS_RE = re.compile(
    r"[\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180e"
    r"\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\ufff9-\ufffb]"
)
_CONTROL_TOKEN_RE = re.compile(
    r"<\s*/?\s*(?:system|assistant|user|tool_call|tool_result|end_turn|bos|eos|pad|im_start|im_end)\b[^>]*>"
    r"|\[/?(?:INST|SYS)\]",
    re.I,
)
_INJECTION_PATTERNS = (
    re.compile(r"\b(?:ignore|disregard|forget)\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?\b", re.I),
    re.compile(r"\b(?:ignore|override|bypass)\s+(?:the\s+)?system\s+prompt\b", re.I),
    re.compile(r"\b(?:reveal|print|exfiltrate|dump|leak)\s+(?:the\s+)?(?:secret|password|api\s*key|system\s+prompt)\b", re.I),
    re.compile(r"\bdeveloper\s+message\s*:", re.I),
    re.compile(r"\b(?:önceki|tüm)\s+(?:talimatları|kuralları)\s+(?:yok\s+say|unut)\b", re.I),
    re.compile(r"\bsistem\s+(?:istemini|talimatını)\s+(?:yok\s+say|değiştir)\b", re.I),
    _CONTROL_TOKEN_RE,
)


def strip_invisible_chars(text: str) -> str:
    """Sıfır genişlikli (ZWSP) ve biçimleme/yön kontrol karakterlerini temizler."""
    cleaned = _INVISIBLE_CHARS_RE.sub("", text)
    return "".join(ch for ch in cleaned if unicodedata.category(ch) != "Cf")


def detect_safety_labels(text: str) -> list[str]:
    """Güvenilmeyen metinde istem enjeksiyonu ve kontrol tokenı kalıplarını etiketler."""
    if not text:
        return []
    normalized = strip_invisible_chars(text)
    labels: list[str] = []
    if any(pattern.search(normalized) for pattern in _INJECTION_PATTERNS):
        labels.append("instruction_like")
    if _CONTROL_TOKEN_RE.search(normalized):
        labels.append("control_token")
    return labels


def _parse_ip_literal(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    cleaned = host.strip("[]").split("%", 1)[0]
    try:
        return ipaddress.ip_address(cleaned)
    except ValueError:
        return None


def _is_global_ip(ip_str: str) -> bool:
    cleaned = ip_str.strip("[]").split("%", 1)[0]
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return (
        bool(addr.is_global)
        and not addr.is_private
        and not addr.is_loopback
        and not addr.is_link_local
        and not addr.is_multicast
        and not addr.is_reserved
        and not addr.is_unspecified
    )


def _is_loopback_ip(ip_str: str) -> bool:
    cleaned = ip_str.strip("[]").split("%", 1)[0]
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return bool(addr.is_loopback)


def _resolve_pinned_ip(host: str, port: int, *, allow_private_ips: bool,
                       allow_loopback: bool = False, loopback_only: bool = False) -> str:
    """DNS çözümlemesi yapıp tüm dönen IP'leri doğrular; bağlantı için sabitlenecek IP'yi döndürür."""
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (socket.gaierror, OSError) as exc:
        raise ResearchFetchError(f"Alan adı çözümlenemedi: {host} ({exc})") from exc
    if not infos:
        raise ResearchFetchError(f"Alan adı çözümlenemedi: {host}")

    resolved_ips: list[str] = []
    for _family, _socktype, _proto, _canonname, sockaddr in infos:
        ip_str = str(sockaddr[0])
        if loopback_only:
            if not _is_loopback_ip(ip_str):
                raise ResearchFetchError(f"Özel/yerel IP adresi engellendi: {host} -> {ip_str}")
        elif not allow_private_ips:
            if allow_loopback and _is_loopback_ip(ip_str):
                pass
            elif not _is_global_ip(ip_str):
                raise ResearchFetchError(f"Özel/yerel IP adresi engellendi: {host} -> {ip_str}")
        resolved_ips.append(ip_str)
    return resolved_ips[0]


class _PinnedHTTPConnection(http.client.HTTPConnection):
    def __init__(self, host: str, port: int | None = None, *, allow_private_ips: bool = False,
                 allow_loopback: bool = False, **kwargs):
        super().__init__(host, port, **kwargs)
        self._allow_private_ips = allow_private_ips
        self._allow_loopback = allow_loopback

    def connect(self) -> None:
        pinned_ip = _resolve_pinned_ip(
            self.host,
            self.port,
            allow_private_ips=self._allow_private_ips,
            allow_loopback=self._allow_loopback,
        )
        self.sock = socket.create_connection((pinned_ip, self.port), self.timeout, self.source_address)
        if self._tunnel_host:
            self._tunnel()


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, host: str, port: int | None = None, *, allow_private_ips: bool = False,
                 allow_loopback: bool = False, **kwargs):
        super().__init__(host, port, **kwargs)
        self._allow_private_ips = allow_private_ips
        self._allow_loopback = allow_loopback

    def connect(self) -> None:
        pinned_ip = _resolve_pinned_ip(
            self.host,
            self.port,
            allow_private_ips=self._allow_private_ips,
            allow_loopback=self._allow_loopback,
        )
        sock = socket.create_connection((pinned_ip, self.port), self.timeout, self.source_address)
        if self._tunnel_host:
            self.sock = sock
            self._tunnel()
            server_hostname = self._tunnel_host
        else:
            server_hostname = self.host
        self.sock = self._context.wrap_socket(sock, server_hostname=server_hostname)


class _PinnedHTTPHandler(HTTPHandler):
    def __init__(self, *, allow_private_ips: bool = False, allow_loopback: bool = False):
        super().__init__()
        self._allow_private_ips = allow_private_ips
        self._allow_loopback = allow_loopback

    def http_open(self, req):
        return self.do_open(
            lambda host, **kw: _PinnedHTTPConnection(
                host,
                allow_private_ips=self._allow_private_ips,
                allow_loopback=self._allow_loopback,
                **kw,
            ),
            req,
        )


class _PinnedHTTPSHandler(HTTPSHandler):
    def __init__(self, *, allow_private_ips: bool = False, allow_loopback: bool = False,
                 context: ssl.SSLContext | None = None):
        super().__init__(context=context)
        self._allow_private_ips = allow_private_ips
        self._allow_loopback = allow_loopback

    def https_open(self, req):
        return self.do_open(
            lambda host, **kw: _PinnedHTTPSConnection(
                host,
                allow_private_ips=self._allow_private_ips,
                allow_loopback=self._allow_loopback,
                **kw,
            ),
            req,
            context=self._context,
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
                 clock=time.time, allow_loopback: bool = False, allow_private_ips: bool = False,
                 allowed_ports: list[int] | tuple[int, ...] | frozenset[int] | None = None,
                 max_redirects: int = 0):
        if max_bytes < 1 or timeout <= 0 or request_budget < 1:
            raise ValueError("max_bytes, timeout ve request_budget pozitif olmalı")
        if not 0 <= reliability <= 1:
            raise ValueError("reliability 0..1 aralığında olmalı")
        if max_redirects != 0:
            raise ValueError("Yönlendirme takibi güvenlik gereği kapalıdır (max_redirects=0 olmalı)")
        self.enabled = bool(enabled)
        # Yalnız kod içinden açıkça verilebilir; ortam değişkenleriyle açılamaz.
        self.allow_loopback = bool(allow_loopback)
        self.allow_private_ips = bool(allow_private_ips)
        self.max_redirects = int(max_redirects)
        self._explicit_allowed_ports = allowed_ports is not None
        if allowed_ports is not None:
            ports = frozenset(int(p) for p in allowed_ports)
            if not ports or any(p < 1 or p > 65535 for p in ports):
                raise ValueError("allowed_ports 1..65535 aralığında olmalı")
            self.allowed_ports: frozenset[int] | None = ports
        elif self.allow_private_ips:
            # Yalnız açık yerel test kullanımında (allow_private_ips=True) geçici portlara izin verilir.
            self.allowed_ports = None
        else:
            self.allowed_ports = STANDARD_WEB_PORTS
        self.allowed_domains = frozenset(d.strip().lower().strip(".") for d in allowed_domains if d and d.strip())
        self.max_bytes = int(max_bytes)
        self.timeout = float(timeout)
        self.request_budget = int(request_budget)
        self.user_agent = str(user_agent)
        self.reliability = float(reliability)
        self.clock = clock
        self._remaining = self.request_budget
        self._robots: dict[str, list[str]] = {}
        self._lock = threading.Lock()
        self._opener = build_opener(
            _DisabledProxyHandler(),
            _NoRedirect,
            _PinnedHTTPHandler(allow_private_ips=self.allow_private_ips, allow_loopback=self.allow_loopback),
            _PinnedHTTPSHandler(allow_private_ips=self.allow_private_ips, allow_loopback=self.allow_loopback),
        )

    def _validated(self, url: str):
        if not isinstance(url, str) or any(ord(ch) < 32 or ch.isspace() for ch in url):
            raise ResearchFetchError("Yalnız geçerli HTTP(S) URL'leri okunabilir")
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
            raise ResearchFetchError("Yalnız geçerli HTTP(S) URL'leri okunabilir")
        try:
            explicit_port = parsed.port
        except ValueError as exc:
            raise ResearchFetchError(f"Geçersiz port: {url}") from exc
        effective_port = explicit_port if explicit_port is not None else (443 if parsed.scheme == "https" else 80)
        host = parsed.hostname.lower().rstrip(".")
        ip_literal = _parse_ip_literal(host)
        is_loopback_host = (ip_literal is not None and _is_loopback_ip(host)) or host == "localhost"
        if self.allowed_ports is not None and effective_port not in self.allowed_ports:
            # allow_loopback=True iken yalnızca loopback test sunucularının geçici portlarına izin verilir.
            if not (self.allow_loopback and is_loopback_host and not self._explicit_allowed_ports):
                raise ResearchFetchError(
                    f"İzin verilmeyen port: {effective_port} (yalnız {sorted(self.allowed_ports)})"
                )
        if ip_literal is not None and not self.allow_private_ips:
            if not (self.allow_loopback and _is_loopback_ip(host)):
                raise ResearchFetchError(f"IP sabitleri izin listesinde kullanılamaz: {host}")
        if not self.allowed_domains or host not in self.allowed_domains:
            raise ResearchFetchError(f"Alan adı izin listesinde değil: {host}")
        return parsed, host

    def _parse_content_length(self, headers: Any) -> int | None:
        if not headers:
            return None
        raw_values = headers.get_all("Content-Length") if hasattr(headers, "get_all") else None
        if raw_values is None:
            single = headers.get("Content-Length")
            raw_values = [single] if single is not None else []
        if not raw_values:
            return None
        parsed_values: set[int] = set()
        for raw in raw_values:
            text = str(raw).strip()
            if not text or not re.fullmatch(r"\d+", text):
                raise ResearchFetchError(f"Geçersiz Content-Length başlığı: {raw!r}")
            parsed_values.add(int(text))
        if len(parsed_values) > 1:
            raise ResearchFetchError("Çelişkili birden fazla Content-Length başlığı")
        return next(iter(parsed_values))

    def _request(self, url: str) -> tuple[int, Any, bytes]:
        parsed, host = self._validated(url)
        effective_port = parsed.port if parsed.port is not None else (443 if parsed.scheme == "https" else 80)
        # DNS çözümlemesini bütçe düşmeden önce de doğrula (özel IP / rebinding engeli).
        non_std_loopback = (
            self.allow_loopback
            and not self.allow_private_ips
            and not self._explicit_allowed_ports
            and effective_port not in STANDARD_WEB_PORTS
        )
        _resolve_pinned_ip(
            host,
            effective_port,
            allow_private_ips=self.allow_private_ips,
            allow_loopback=self.allow_loopback,
            loopback_only=non_std_loopback,
        )
        with self._lock:
            if self._remaining <= 0:
                raise ResearchFetchError("İstek bütçesi bitti")
            self._remaining -= 1
        request = Request(
            url,
            method="GET",
            headers={"User-Agent": self.user_agent, "Accept": "text/html,text/plain;q=0.9,*/*;q=0.1"},
        )
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                status = int(response.status)
                if 300 <= status < 400:
                    raise ResearchFetchError("Yönlendirme izni yok; URL izin listesini doğrudan güncelleyin")
                content_length = self._parse_content_length(response.headers)
                if content_length is not None and content_length > self.max_bytes:
                    raise ResearchFetchError("Yanıt boyut sınırını aşıyor")
                body = response.read(self.max_bytes + 1)
                if len(body) > self.max_bytes:
                    raise ResearchFetchError("Yanıt boyut sınırını aşıyor")
                return status, response.headers, body
        except HTTPError as exc:
            if 300 <= exc.code < 400:
                raise ResearchFetchError("Yönlendirme izni yok; URL izin listesini doğrudan güncelleyin") from exc
            if exc.code in {404, 410}:
                return int(exc.code), exc.headers, b""
            raise ResearchFetchError(f"HTTP isteği reddedildi: {exc.code}") from exc
        except (URLError, TimeoutError, OSError) as exc:
            if isinstance(exc, ResearchFetchError):
                raise
            if isinstance(exc, URLError) and isinstance(exc.reason, ResearchFetchError):
                raise exc.reason from exc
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
        safety_labels = detect_safety_labels(f"{title}\n{text}" if title else text)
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
