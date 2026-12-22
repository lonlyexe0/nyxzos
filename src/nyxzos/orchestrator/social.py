"""Sohbet kalıbı katmanı ve dil cevabı alaka süzgeci (V5.1, SFT öncesi).

    social_reply("Merhaba, nasılsın?", style)  → {"tur": "selam+hal", "metin": "Merhaba! İyiyim, teşekkür ederim. …"}
    reply_quality("Bugün biraz yorgunum.", "Celal Mümini! [email protected] …") → {"ok": False, "nedenler": [...]}

Sohbet kalıbı: YALNIZ kısa (≤ 8 sözcük) ve tamamen sosyal mesajlar (selam, hal hatır, teşekkür, veda, özür, onay,
tanışma); içinde bilgi isteği/soru konusu kalırsa (ör. "Merhaba, Ankara nerede?") kalıp UYGULANMAZ. Cevap kural
tabanlıdır (model çağrılmaz), persona stiline uyar (siz/sen, kısa) ve `answer_source="kural"` ile işaretlenir —
değerlendirmede model başarısı sayılmaz.

Alaka süzgeci (yalnız dil uzmanının serbest sohbet cevabına): URL/e-posta, web menü/SEO/şablon kalıbı (yorum yaz,
tüm hakları saklıdır, devamını oku …), rol taklidi (Kullanıcı:/Asistan:/Soru: satırı), sayı/simge yığını, istemle
içerik sözcüğü örtüşmesi 0 iken uzun cevap → düşürülür; Brain "Bunu iyi cevaplayamıyorum." der (asıl metin answer_raw).
Kaba sezgidir: yerinde ama örtüşmesiz cevaplar da düşebilir (değerlendirmede filtrelenen oran ayrı raporlanır).
"""
from __future__ import annotations

import re
from typing import Any

_W = "A-Za-zÇĞİÖŞÜçğıöşüâîûÂÎÛ"
_WORDS = re.compile(rf"[{_W}]+")

_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("tanisma", re.compile(rf"\b(?:benim\s+)?(?:adım|ismim)\s+[{_W}]+", re.I)),
    ("selam", re.compile(r"\b(?:merhaba|merhabalar|selam(?:lar)?|selamün\s+aleyküm|günaydın|iyi\s+günler|"
                         r"iyi\s+akşamlar|hey|hi|hello)\b", re.I)),
    ("hal", re.compile(r"\b(?:nasılsın(?:ız)?|naber|ne\s+haber|iyi\s+misin(?:iz)?|keyifler\s+nasıl|"
                       r"günün\s+nasıl(?:\s+geçiyor|\s+gidiyor)?)\b", re.I)),
    ("tesekkur", re.compile(r"\b(?:teşekkür(?:ler|\s+ederim)?|sağ\s*ol(?:un)?|eyvallah|çok\s+yardımcı\s+oldun|"
                            r"thanks|thank\s+you)\b", re.I)),
    ("veda", re.compile(r"\b(?:görüşürüz|görüşmek\s+üzere|hoşça\s*kal(?:ın)?|güle\s+güle|iyi\s+geceler|"
                        r"kendine\s+iyi\s+bak|bye)\b", re.I)),
    ("ozur", re.compile(r"\b(?:özür\s+dilerim|kusura\s+bakma(?:yın)?|pardon)\b", re.I)),
    ("onay", re.compile(r"^(?:tamam|peki|olur|anladım|evet|hı\s*hı|süper|harika|güzel)[.!]*$", re.I)),
]
# sosyal kalıp sözcükleri dışında kalan içerik bu kadarsa mesaj "tamamen sosyal" sayılır
_FILLER = {"ve", "de", "da", "çok", "sana", "size", "sen", "siz", "ben", "bugün", "yarın", "dostum", "arkadaşım",
           "efendim", "canım", "hocam", "nyx", "nyxzos", "kalliope", "bir", "iyi", "her", "şey", "için", "oldun",
           "ederim", "lar", "ler", "üzere", "geçiyor", "gidiyor", "senin", "sizin", "nasıl"}
_REQUEST = re.compile(r"\b(?:ne|neden|niçin|kim|kaç|hangi|nerede|nereye|neresi|nedir|anlat|açıkla|söyle|yaz|"
                      r"hesapla|öner|önerir|yardım\s+et|bul|çevir)\w*", re.I)


def social_kind(text: str) -> list[str] | None:
    """Tamamen sosyal kısa mesaj → kalıp türleri listesi (sıra korunur) | None."""
    t = " ".join(str(text).split())
    words = _WORDS.findall(t)
    if not words or len(words) > 8:
        return None
    kinds, rest = [], t
    for kind, rx in _PATTERNS:
        if rx.search(rest):
            kinds.append(kind)
            rest = rx.sub(" ", rest)
    if not kinds:
        return None
    left = [w.lower() for w in _WORDS.findall(rest) if w.lower() not in _FILLER and len(w) > 1]
    if left or (_REQUEST.search(rest) and "hal" not in kinds):
        return None  # sosyal kalıbın dışında içerik/istek var → model/diğer yollar
    return kinds


def _name(text: str) -> str | None:
    m = re.search(rf"\b(?:adım|ismim)\s+([{_W}]+)", text, re.I)
    return (m.group(1)[:1].upper() + m.group(1)[1:]) if m else None


def social_reply(text: str, style: dict | None = None, *, known_name: str | None = None) -> dict | None:
    """Kural tabanlı kısa Türkçe cevap (persona: address siz → 'siz' kipi; length short → tek cümle)."""
    kinds = social_kind(text)
    if kinds is None:
        return None
    st = dict(style or {})
    siz = st.get("address") == "siz" or st.get("formality") == "formal"
    short = st.get("length") == "short"
    name = _name(text) or known_name
    parts: list[str] = []
    if "tanisma" in kinds:
        parts.append(f"Memnun oldum, {name}!" if name else "Memnun oldum!")
    elif "selam" in kinds:
        word = next((w for w in ("Günaydın", "İyi akşamlar", "İyi günler") if w.lower() in text.lower()), "Merhaba")
        parts.append(f"{word}{', ' + name if name else ''}!")
    if "hal" in kinds:
        parts.append("İyiyim, teşekkür ederim. " + ("Siz nasılsınız?" if siz else "Sen nasılsın?"))
    if "tesekkur" in kinds:
        parts.append("Rica ederim!")
    if "ozur" in kinds:
        parts.append("Önemli değil.")
    if "veda" in kinds:
        parts.append("Görüşmek üzere, kendinize iyi bakın!" if siz else "Görüşmek üzere, kendine iyi bak!")
    if kinds == ["onay"]:
        parts.append("Tamam.")
    if not ({"hal", "veda", "tesekkur", "ozur"} & set(kinds)) and kinds != ["onay"]:
        parts.append("Size nasıl yardımcı olabilirim?" if siz else "Nasıl yardımcı olabilirim?")
    if short:
        parts = parts[:1]
    return {"tur": "+".join(kinds), "metin": " ".join(parts)}


# ---------------------------------------------------------------------------------------------- alaka süzgeci
_URL = re.compile(r"https?://|www\.|\b[\w.-]+\.(?:com|net|org|tr|info|io)\b|@\w+\.\w+|\[email\s*protected\]", re.I)
_BOILER = re.compile(
    r"yorum\s+yaz|e-?posta\s+(?:adresiniz|hesabınız)|gerekli\s+alanlar|tüm\s+hakları\s+saklıdır|devamını\s+oku|"
    r"ana\s*sayfa|etiketler\s*:|paylaş(?:ın)?\b|abone\s+ol|çerez(?:ler)?\s+(?:politika|kullan)|giriş\s+yap|"
    r"üye\s+ol|kategori(?:ler)?\s*:|site\s+haritası|iletişim\s+formu|ilgili\s+(?:haberler|yazılar)|©|copyright|"
    r"kez\s+okundu|okunma\s+sayısı|haberi\s+paylaş|son\s+güncelleme|yayın\s+tarihi|"
    r"click\s+here|read\s+more|subscribe|download|privacy\s+policy", re.I)
_ROLE = re.compile(r"(?im)^\s*(?:kullanıcı|asistan|user|assistant|soru|cevap|system|sistem)\s*:")
_YEAR_HEAD = re.compile(r"^\W*(?:19|20)\d{2}\s*[-–/]\s*(?:19|20)?\d{2,4}\b")  # web şablonu "2018 - 2019 …" başlığı
_STOP = {"bir", "bu", "şu", "için", "ile", "gibi", "daha", "çok", "kadar", "olan", "olarak", "ama", "veya", "ve",
         "de", "da", "mi", "mı", "ne", "nasıl", "ben", "sen", "biz", "siz", "onlar", "benim", "senin"}


def _content(text: str) -> set[str]:
    return {w.lower()[:5] for w in _WORDS.findall(text) if len(w) >= 4 and w.lower() not in _STOP}


def reply_quality(prompt: str, reply: str, *, min_len_for_overlap: int = 8) -> dict[str, Any]:
    """{"ok", "nedenler", "ortusme"} — nedenler: url_eposta, sablon_metin (yıl aralığı başlığı dahil), rol_taklidi,
    sayi_yigini, tekrar (aynı 2-gram ≥3 kez), alakasiz."""
    r = " ".join(str(reply).split())
    reasons: list[str] = []
    if _URL.search(r):
        reasons.append("url_eposta")
    if _BOILER.search(r):
        reasons.append("sablon_metin")
    if _ROLE.search(str(reply)):
        reasons.append("rol_taklidi")
    if _YEAR_HEAD.match(r):
        reasons.append("sablon_metin" if "sablon_metin" not in reasons else "yil_basligi")
    words = [w.lower() for w in _WORDS.findall(r)]
    bigrams = list(zip(words, words[1:]))
    if bigrams and max(bigrams.count(b) for b in set(bigrams)) >= 3:
        reasons.append("tekrar")
    chars = [c for c in r if not c.isspace()]
    if chars and sum(c.isdigit() or c in ".,;:+-*/()[]{}=%#" for c in chars) / len(chars) > 0.4:
        reasons.append("sayi_yigini")
    p, a = _content(prompt), _content(r)
    overlap = len(p & a) / len(p) if p else None
    if p and len(_WORDS.findall(r)) >= min_len_for_overlap and not (p & a):
        reasons.append("alakasiz")
    return {"ok": not reasons, "nedenler": reasons, "ortusme": overlap}


CANNOT = "Bunu iyi cevaplayamıyorum."
