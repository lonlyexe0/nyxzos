"""Brain bilgi katmanı (V5.1): araştırma kaydı etiketi/çelişki ve persona komutları.

    rows = research_lookup(memory, "Ankara'nın nüfusu kaç?")    # memory.research_lookup varsa o; yoksa
    note = knowledge_note(rows, answer)                          #   namespace=research FTS araması
    persona_command("Kısa cevap ver.")  → ({"style": {"length": "short"}}, kalan_metin)

knowledge_note:
  - çelişkili kayıt (verification_status=celiskili; conflicts listesi) → {"tur": "celiski"}: iki (veya daha çok)
    kayıt kimlik ve güvenleriyle BİRLİKTE söylenir, hangisinin doğru olduğu iddia edilmez.
  - doğrulanmış araştırma günlüğü kaydı (research_id; Pandora) → "Araştırdım: <bulgu> (kaynak: araştırma #NYX-…,
    güven 0,85)" (V5.3);
  - günlüksüz doğrulanmış kayıt (dogrulandi) → {"tur": "dogrulanmis", "etiket": "(kaynak: araştırma #id, güven 0,95)"};
    model cevabı kaydın anahtar değerlerini (sayılar / içerik sözcüklerinin yarısı) içeriyorsa model cevabı + etiket,
    içermiyorsa kayıt metni + etiket (küçük modelin uydurmasına doğrulanmış etiket yapıştırılmaz).
Persona: yalnız KULLANICININ açık komutları (explicit=True) tercihleri değiştirir; summary() sistem istemine girer.
"""
from __future__ import annotations

import re
from typing import Any

_NUM = re.compile(r"\d+(?:[.,]\d+)?")
_WORD = re.compile(r"[^\W\d_]{4,}", re.UNICODE)


def _norm_row(r: dict) -> dict:
    return {"id": str(r.get("id")), "text": str(r.get("text", "")), "namespace": r.get("namespace", "research"),
            "verification_status": r.get("verification_status"), "confidence": r.get("confidence"),
            "conflicts": list(r.get("conflicts") or []), "source": r.get("source"),
            "research_id": r.get("research_id") or (r.get("meta") or {}).get("research_id")}


def research_lookup(memory, text: str, k: int = 3) -> list[dict]:
    """Araştırma kayıtları (namespace=research). memory.research_lookup(text, k=) varsa onu kullanır (veri arayüzü);
    yoksa tam sorgu, boşsa anahtar sözcük başına FTS araması. Çelişki kimlikleri kayıtlarla tamamlanır."""
    if memory is None:
        return []
    rows: list[dict] = []
    fn = getattr(memory, "research_lookup", None)
    try:
        if callable(fn):
            res = fn(text, k=k)
            # memory.research_lookup sözleşmesi: {"records": [...], "conflict": bool, ...}; eski/sahte: liste
            rows = list(res.get("records") or []) if isinstance(res, dict) else list(res)
        else:
            rows = list(memory.search(text, k=k, namespace="research"))
            if not rows:
                from nyxzos.orchestrator.brain import memory_keywords

                seen: dict[str, dict] = {}
                for kw in memory_keywords(text):
                    for h in memory.search(kw, k=k, namespace="research"):
                        seen.setdefault(h["id"], h)
                rows = list(seen.values())[:k]
    except Exception:  # noqa: BLE001 - bellek hatası cevabı engellemez
        return []
    out = [_norm_row(r) for r in rows if r.get("namespace", "research") == "research"]
    have = {r["id"] for r in out}
    missing = {c for r in out for c in r["conflicts"] if c not in have}
    if missing and hasattr(memory, "list_records"):
        try:
            for r in memory.list_records(namespace="research", limit=5000):
                if r["id"] in missing:
                    out.append(_norm_row(r))
        except Exception:  # noqa: BLE001
            pass
    return out


def _short(rid: str) -> str:
    return rid[-8:]


def _conf(r: dict) -> str:
    c = r.get("confidence")
    return "?" if c is None else f"{float(c):.2f}".replace(".", ",")


def source_label(r: dict) -> str:
    rid = r.get("research_id") or _short(r["id"])  # günlük kimliği (NYX-…) varsa o, yoksa kayıt kimliği sonu
    return f"(kaynak: araştırma #{rid}, güven {_conf(r)})"


def _clean_finding(text: str) -> str:
    return re.sub(r"^\[[A-Z]+-\d+\]\s*", "", " ".join(str(text).split()))


def _supports(answer: str, record: str) -> bool:
    nums = set(_NUM.findall(record))
    if nums:
        return nums <= set(_NUM.findall(answer))
    words = {w.lower() for w in _WORD.findall(record)}
    got = {w.lower() for w in _WORD.findall(answer)}
    return bool(words) and len(words & got) >= max(1, len(words) // 2)


def knowledge_note(rows: list[dict], answer: str = "") -> dict | None:
    by_id = {r["id"]: r for r in rows}
    for r in rows:
        if r["verification_status"] == "celiskili" and r["conflicts"]:
            group = [r] + [by_id[c] for c in r["conflicts"] if c in by_id]
            if len(group) < 2:
                continue
            parts = [f"“{' '.join(g['text'].split())}” {source_label(g)}" for g in group]
            return {"tur": "celiski", "kayitlar": [g["id"] for g in group],
                    "metin": "Kayıtlarım çelişkili: " + " ve ".join(parts) +
                             ". Hangisinin doğru olduğunu henüz doğrulayamadım."}
    verified = [r for r in rows if r["verification_status"] == "dogrulandi"]
    if not verified:
        return None
    best = max(verified, key=lambda r: float(r.get("confidence") or 0.0))
    if best.get("research_id"):  # Pandora / araştırma günlüğü kaydı: kaynaklı cevap doğrudan araştırmadan
        return {"tur": "dogrulanmis", "kayit": best["id"], "research_id": best["research_id"],
                "etiket": source_label(best), "kullanilan": "arastirma",
                "metin": f"Araştırdım: {_clean_finding(best['text'])} {source_label(best)}"}
    use_model = _supports(answer, best["text"])
    body = " ".join((answer if use_model else best["text"]).split())
    return {"tur": "dogrulanmis", "kayit": best["id"], "etiket": source_label(best),
            "kullanilan": "model" if use_model else "kayit", "metin": f"{body} {source_label(best)}"}


# ---------------------------------------------------------------------------------------------- persona
_PERSONA_RULES: list[tuple[re.Pattern, dict]] = [
    (re.compile(r"\b(?:kısa|öz)\s+(?:cevap|yanıt)(?:lar)?\s+ver\w*|\bkısa\s+tut\w*|\bdaha\s+kısa\s+(?:cevap|yanıt|yaz)\w*",
                re.IGNORECASE), {"style": {"length": "short"}}),
    (re.compile(r"\b(?:detaylı|ayrıntılı|uzun)\s+(?:cevap|yanıt|anlat)\w*(?:\s+ver\w*)?", re.IGNORECASE),
     {"style": {"length": "detailed"}}),
    (re.compile(r"\bnormal\s+uzunlukta\s+(?:cevap|yanıt)\w*(?:\s+ver\w*)?", re.IGNORECASE),
     {"style": {"length": "medium"}}),
    (re.compile(r"\bresmi\s+konuş\w*|\bbana\s+siz\s+diye\s+hitap\s+et\w*", re.IGNORECASE),
     {"style": {"formality": "formal", "address": "siz"}}),
    (re.compile(r"\bsamimi\s+konuş\w*|\bbana\s+sen\s+diye\s+hitap\s+et\w*", re.IGNORECASE),
     {"style": {"formality": "casual", "address": "sen"}}),
    (re.compile(r"\bemoji\s+kullanma\w*", re.IGNORECASE), {"style": {"emoji": "avoid"}}),
]


def persona_command(text: str) -> tuple[dict | None, str]:
    """Açık stil komutları → (persona değişiklikleri | None, komut çıkarılmış kalan metin)."""
    changes: dict[str, Any] = {}
    rest = text
    for pat, ch in _PERSONA_RULES:
        if pat.search(rest):
            rest = pat.sub(" ", rest)
            for k, v in ch.items():
                changes.setdefault(k, {}).update(v)
    rest = re.sub(r"^[\s,.;:!-]+|[\s,;:-]+$", "", " ".join(rest.split()))
    rest = re.sub(r"^(?:lütfen|ve|bundan\s+sonra)\b[\s,]*", "", rest, flags=re.IGNORECASE).strip(" ,.;:")
    return (changes or None), rest


def shorten(text: str, max_words: int = 30) -> str:
    """Kısa cevap: ilk cümle (en çok max_words sözcük)."""
    t = " ".join(str(text).split())
    m = re.match(r"(.+?[.!?])(\s|$)", t)
    first = m.group(1) if m else t
    words = first.split()
    return " ".join(words[:max_words]) + ("…" if len(words) > max_words else "")
