"""SFT verisinin çeşitlilik ve şablon tekrarı ölçümü (torch bağımsız).

Kullanım:
    python -m nyxzos.eval.sft_diversity --data data/sft_gen/batch_001 [data/sft_pilot]
    python -m nyxzos.eval.sft_diversity --data data/sft_gen/batch_001 --pilot data/sft_pilot --out rapor.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml

SCHEMA_VERSION = "nyxzos-sft-diversity/1"

_TR_LOWER_MAP = str.maketrans({"İ": "i", "I": "ı"})
_WORD_RE = re.compile(r"[^\W_]+(?:['’][^\W_]+)?", re.UNICODE)
_DATE_RE = re.compile(
    r"\b(?:\d{4}-\d{1,2}-\d{1,2}|\d{1,2}[./]\d{1,2}[./]\d{2,4})(?:['’][^\W\d_]+)?",
    re.UNICODE,
)
_TIME_RE = re.compile(
    r"\b\d{1,2}:\d{2}(?::\d{2})?(?:['’][^\W\d_]+)?",
    re.UNICODE,
)
_NUMBER_RE = re.compile(
    r"(?<![^\W_])[+-]?\d+(?:[.,]\d+)*(?:\.(?=\s+[a-zçğıöşü])|['’][^\W\d_]+)?",
    re.UNICODE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+|\n+")
_LEADING_BULLET_RE = re.compile(r"^\s*(?:[-*•–—]\s+|\d+[.)]\s+)")
_OPENING_DELIM_RE = re.compile(r"[,:!?;.…—]")
_PROPER_APOSTROPHE_RE = re.compile(
    r"(?<![^\W_])(?<![°%])[A-ZÇĞİÖŞÜ][a-zçğıöşü]{1,}['’][a-zçğıöşü]+",
    re.UNICODE,
)
_CAP_WORD_RE = re.compile(r"\b([A-ZÇĞİÖŞÜ][a-zçğıöşü]{1,})\b", re.UNICODE)
_CLAUSE_BOUNDARY_CHARS = frozenset({".", "!", "?", ":", "…", "\n", '"', "“", "‘", "(", "[", "-", "—"})

# Sık kullanılan Türkçe kişi adları ve iller (anlam belirsizliği düşük olanlar cümle başında da maskelenir).
_UNAMBIGUOUS_PROPER_NAMES = frozenset({
    # Kişi adları
    "aylin", "ece", "mert", "sude", "arda", "elif", "bora", "emre", "cem", "selin",
    "ayşe", "mehmet", "zeynep", "fatma", "mustafa", "yusuf", "merve", "burak", "buse", "kerem",
    "defne", "ömer", "aslı", "baran", "ceren", "irem", "kaan", "lara", "eren", "berk",
    "ozan", "gökçe", "denizhan", "sena", "tolga", "melis", "ilayda", "onur", "gizem", "serkan",
    "derya", "hakan", "esra", "volkan", "cansu", "emir", "ali", "veli", "ahmet", "hasan",
    "hüseyin", "kemal", "leyla", "murat", "tarık", "alp", "tuğba", "tuba", "sinem", "furkan",
    "enes", "batuhan", "berfin", "ebru", "gamze", "hande", "koray", "nil", "okan", "pelin",
    "selim", "uğur", "yasemin", "yaren", "eylül", "pırıl",
    # Şehirler ve yaygın yer adları
    "adana", "adıyaman", "afyonkarahisar", "amasya", "ankara", "antalya", "artvin", "balıkesir",
    "bilecik", "bingöl", "bitlis", "bolu", "burdur", "bursa", "çanakkale", "çankırı", "çorum",
    "denizli", "diyarbakır", "düzce", "edirne", "elazığ", "erzincan", "erzurum", "eskişehir",
    "gaziantep", "giresun", "gümüşhane", "hakkari", "hatay", "ığdır", "isparta", "istanbul",
    "izmir", "kahramanmaraş", "karabük", "karaman", "kars", "kastamonu", "kayseri", "kırıkkale",
    "kırklareli", "kırşehir", "kilis", "kocaeli", "konya", "kütahya", "malatya", "manisa",
    "mardin", "mersin", "muğla", "muş", "nevşehir", "niğde", "ordu", "osmaniye", "rize",
    "sakarya", "samsun", "siirt", "sinop", "sivas", "şanlıurfa", "şırnak", "tekirdağ", "tokat",
    "trabzon", "tunceli", "uşak", "van", "yalova", "yozgat", "zonguldak", "türkiye",
})

# Hem cins ad hem özel ad olabilen Türkçe sözcükler (cümle içi büyük harf veya kesme ekiyle maskelenir).
_AMBIGUOUS_PROPER_NAMES = frozenset({
    "ada", "aydın", "barış", "beste", "can", "demir", "deniz", "duru", "ege", "ekin",
    "güneş", "ipek", "kaya", "naz", "nehir", "pınar", "toprak", "umut", "yağmur", "ağrı",
})

DEFAULT_CLICHE_OPENINGS: tuple[str, ...] = (
    "tabii",
    "tabii ki",
    "elbette",
    "kesinlikle",
    "memnuniyetle",
    "seve seve",
    "harika",
    "mükemmel",
    "rica ederim",
    "şüphesiz",
    "hay hay",
    "anladım",
    "tamam",
    "yanıt",
    "cevap",
    "gerekçesiyle açıklayayım",
    "kısaca",
    "özetle",
)

LENGTH_BINS: tuple[tuple[str, int, int | None], ...] = (
    ("0-5", 0, 5),
    ("6-10", 6, 10),
    ("11-20", 11, 20),
    ("21-40", 21, 40),
    ("41-80", 41, 80),
    ("81+", 81, None),
)

STYLE_LABELS: tuple[str, ...] = ("resmi", "samimi", "kisa", "aciklamali")

_FORMAL_PRONOUN_RE = re.compile(
    r"\b(?:siz|size|sizin|sizi|sizden|sizler\w*|efendim|sayın)\b",
    re.UNICODE,
)
_FORMAL_VERB_RE = re.compile(
    r"\b[^\W\d_]+(?:abilirsiniz|ebilirsiniz|malısınız|melisiniz|acaksınız|eceksiniz|"
    r"ıyorsunuz|iyorsunuz|uyorsunuz|üyorsunuz|ınız|iniz|unuz|ünüz)\b",
    re.UNICODE,
)
_FORMAL_LEX_RE = re.compile(
    r"\b(?:bilgilendirme|sonuç olarak|dolayısıyla|bununla birlikte|öte yandan|diğer yandan|"
    r"ek olarak|önerilmektedir|gerekmektedir|bulunmaktadır|edilmektedir|sunulmaktadır|"
    r"değerlendiril\w*|gerçekleşmektedir|sağlanmaktadır|mümkündür|uygundur|yeterlidir|"
    r"önemlidir|gereklidir|tarafından|kapsamında|doğrultusunda|itibarıyla|saygılar\w*|"
    r"rica ederiz|arz ederiz|bildiririz|sunarız|öneririz|kesinlikle mümkün değildir|"
    r"güvenilir şekilde|güvenilir biçimde|tahmin etmek mümkün değildir|yardımcı olamam)\b",
    re.UNICODE,
)
_FORMAL_PREFIX_RE = re.compile(r"^\s*(?:yanıt|cevap|bilgi|özet)\s*:", re.UNICODE)

_CASUAL_PRONOUN_RE = re.compile(
    r"\b(?:sen|sana|seni|senin|senden|senle|seninle|kendine|kendini|elindeki|yanına|aklımda|aklın\w*)\b",
    re.UNICODE,
)
_CASUAL_VERB_RE = re.compile(
    r"\b[^\W\d_]+(?:abilirsin|ebilirsin|malısın|melisin|acaksın|eceksin|"
    r"ıyorsun|iyorsun|uyorsun|üyorsun|arsın|ersin|ırsın|irsin|ursun|ürsün|"
    r"stersen|stersin|yebilirsin|yabilirsin)\b",
    re.UNICODE,
)
_CASUAL_LEX_RE = re.compile(
    r"\b(?:istersen|istersin|bence|sence|galiba|herhalde|aslında|bakalım|hadi|merak etme|"
    r"afiyet olsun|günaydın|iyi günler|hoşça kal|kolay gelsin|geçmiş olsun|harika|süper|"
    r"keyifli|hoş|rahatça|biraz|dostum|seve seve|memnun oldum|rica ederim|teşekkürler|"
    r"sağ ol|tam sana göre|iyi gelebilir|iyi olur|işe yarayabilir)\b",
    re.UNICODE,
)
_CASUAL_PREFIX_RE = re.compile(r"^\s*(?:tabii(?:\s+ki)?|elbette|hay hay)\s*[,:!]", re.UNICODE)

_EXPLANATORY_MARKER_RE = re.compile(
    r"\b(?:çünkü|nedeniyle|sebebiyle|yüzünden|dolayısıyla|bu yüzden|bu nedenle|bu sayede|"
    r"olduğundan|olduğu için|örneğin|mesela|sözgelimi|yani|diğer bir deyişle|kısacası|"
    r"adım adım|ilk olarak|öncelikle|ardından|sonrasında|son olarak|bunun sonucunda|"
    r"kurala göre|öncüle göre|çarpımıdır|toplamıdır|oranını|süreçtir|tepkimeye|"
    r"anlamına gelir|ifade eder|gösterir|oluşturur|oluşur|açığa çıkar|ancak|fakat)\b",
    re.UNICODE,
)
_EXPLANATORY_PREFIX_RE = re.compile(r"^\s*(?:gerekçesiyle açıklayayım|kısaca açıklayayım|açıklama)\s*:", re.UNICODE)
_MULTI_LIST_LINE_RE = re.compile(r"(?:^|\n)\s*(?:[-*•–—]|\d+[.)])\s+", re.UNICODE)

DEFAULT_TOPIC_POOL: dict[str, tuple[str, ...]] = {
    "matematik_hesap": (
        r"\b(?:topla\w*|çıkar\w*|çarp\w*|böl\w*|denklem\w*|kesir\w*|yüzde\w*|"
        r"karesi|küpü|ortalama\w*|üçgen\w*|dikdörtgen\w*|kare\w*|açı\w*|kenar\w*|düzine|"
        r"tam sayı\w*|toplam kaç|aritmetik|geometri\w*)\b",
    ),
    "fizik_birim": (
        r"\b(?:kuvvet\w*|kütle\w*|ivme\w*|basınç\w*|sıcaklık\w*|enerji\w*|elektrik\w*|"
        r"mıknatıs\w*|kutup\w*|ışık\w*|gölge\w*|sesin yayıl\w*|ses boşlukta|frekans\w*|"
        r"santimetre\w*|metre\w*|kilometre\w*|gram\w*|kilogram\w*|litre\w*|newton|°c|m/s|cm|kg|fiziksel)\b",
    ),
    "zaman_takvim": (
        r"\b(?:saat\w*|dakika\w*|saniye\w*|tarih\w*|takvim\w*|hafta\w*|mevsim\w*|"
        r"şubat|artık yıl|gün sonra\w*|yılda kaç|ay vardır)\b",
    ),
    "dil_yazim": (
        r"\b(?:sözcük\w*|kelime\w*|yakın anlam\w*|karşıt anlam\w*|eş anlam\w*|zıt anlam\w*|"
        r"çoğul\w*|ünlü uyumu|kalın ünlü|ince ünlü|deyim\w*|atasöz\w*|yazım\w*|imla\w*|"
        r"noktalama\w*|dil bilgisi|çevir\w*)\b",
    ),
    "mantik_bulmaca": (
        r"\b(?:öncül\w*|çıkarım\w*|sırala\w*|en sağda|en solda|en ağır|en hafif|"
        r"kurala göre|mantık\w*|lamba\w*|yarış\w*|önünde|arkasında)\b",
    ),
    "gunluk_yasam": (
        r"\b(?:yorgun\w*|mola\w*|dinlen\w*|uyku\w*|yatma\w*|oda\w*|toparla\w*|masa\w*|"
        r"çanta\w*|anahtar\w*|yağmur\w*|şemsiye\w*|hava kapalı|hobi\w*|rutin\w*|"
        r"alışkanlık\w*|evde|dışarı çık\w*|canım sık\w*|fermuar\w*|ev işi)\b",
    ),
    "yemek_mutfak": (
        r"\b(?:yemek\w*|kahvaltı\w*|tarif\w*|çorba\w*|menemen\w*|yumurta\w*|domates\w*|"
        r"biber\w*|peynir\w*|zeytin\w*|ekmek\w*|sebze\w*|bakliyat\w*|kahve\w*|çay\w*|"
        r"mutfak\w*|malzeme\w*|pişir\w*|yoğurt\w*|sarımsak\w*)\b",
    ),
    "saglik_spor": (
        r"\b(?:sağlık\w*|su iç\w*|yürüyüş\w*|egzersiz\w*|spor\w*|gözlerini dinlendir\w*|"
        r"gözlerim\w*|omuz\w*|bacak\w*|kalp\w*|vücut\w*|organ\w*|kanı|kan dolaşım\w*|"
        r"beslen\w*|nefes\w*|hareket et\w*|uyku düzen\w*)\b",
    ),
    "egitim_calisma": (
        r"\b(?:ders\w*|ödev\w*|sınav\w*|okul\w*|odaklan\w*|dikkatim\w*|not al\w*|"
        r"kitap\w*|okuma\w*|kütüphane\w*|öğren\w*|özetle\w*|sınıf\w*|atölye\w*|çalışma masa\w*)\b",
    ),
    "teknoloji_yazilim": (
        r"\b(?:bilgisayar\w*|telefon\w*|ekran\w*|uygulama\w*|bildirim\w*|internet\w*|"
        r"kod\w*|program\w*|yazılım\w*|python|fonksiyon\w*|json|algoritma\w*|dosya\w*|"
        r"şifre\w*|parola\w*|veritaban\w*)\b",
    ),
    "bilim_doga": (
        r"\b(?:fotosentez\w*|bitki\w*|çiçek\w*|fesleğen\w*|yaprak\w*|toprak\w*|hayvan\w*|"
        r"kuş\w*|tilki\w*|orman\w*|buz\b|buzu|donar|kaynar|paslan\w*|oksijen\w*|karbondioksit\w*|"
        r"klorofil\w*|güneş\w*|gezegen\w*|yıldız\w*|uydu\w*|doğa\w*|iklim\w*)\b",
    ),
    "cografya_seyahat": (
        r"\b(?:şehir\w*|şehrim\w*|başkent\w*|kıta\w*|boğaz\w*|harita\w*|ölçek\w*|yolculuk\w*|"
        r"tren\w*|otobüs\w*|uçak\w*|seyahat\w*|gezi\w*|park\w*|rota\w*|ülke\w*|"
        r"ankara\w*|istanbul\w*|izmir\w*|türkiye\w*)\b",
    ),
    "kultur_sanat": (
        r"\b(?:hikâye\w*|hikaye\w*|öykü\w*|roman\w*|şiir\w*|müzik\w*|şarkı\w*|çizim\w*|"
        r"resim\w*|film\w*|sinema\w*|tiyatro\w*|sergi\w*|fotoğraf\w*|tasarım\w*|edebiyat\w*|"
        r"sesli kitap\w*|masa oyunu\w*)\b",
    ),
    "is_planlama": (
        r"\b(?:toplantı\w*|proje\w*|görev\w*|bütçe\w*|maliyet\w*|fiyat\w*|banka\w*|"
        r"döviz\w*|güncel kur\w*|mağaza\w*|stok\w*|rapor\w*|vardiya\w*|ekip\w*)\b",
    ),
    "sosyal_iletisim": (
        r"\b(?:arkadaş\w*|doğum günü\w*|tebrik\w*|teşekkür\w*|selam\w*|"
        r"günaydın\w*|merhaba\w*|davet\w*|özür\w*|aile\w*|buluşma\w*|"
        r"adım\b|adın\b|adımı\b|tercihim\b)\b",
    ),
    "belirsizlik_guvenlik": (
        r"\b(?:bilmiyorum|bilemem|erişimim yok|öngöremem|güvenilir şekilde bilemez|"
        r"tahmin yapmak mümkün değil|emin değil\w*|yardımcı olamam|veremem|söyleyemem|"
        r"belirtilmedi|göremiyorum|anlayamadım|hangi seçenek\w*|netleştir\w*|kişisel veya güncel)\b",
    ),
}


def compile_topic_pool(
    topic_pool: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, tuple[re.Pattern[str], ...]]:
    """Konu havuzu düzenli ifadelerini bir kez derler."""
    source = topic_pool if topic_pool is not None else DEFAULT_TOPIC_POOL
    compiled: dict[str, tuple[re.Pattern[str], ...]] = {}
    for topic, patterns in source.items():
        compiled[str(topic)] = tuple(re.compile(pat, re.UNICODE | re.IGNORECASE) for pat in patterns)
    return compiled


_DEFAULT_COMPILED_TOPICS = compile_topic_pool(DEFAULT_TOPIC_POOL)


def classify_reply_style(text: str) -> dict[str, Any]:
    """Kural tabanlı bağımsız Türkçe üslup sınıflandırıcı (resmi / samimi / kisa / aciklamali).

    Kayıt metadata'sından bağımsız olarak yalnız asistan metninin dilbilgisel ve yapısal
    özelliklerini kullanır; mekanik önek sarmalayıcılarını (`superficial_prefix_only`) ayrıca işaretler.
    """
    normalized = unicodedata.normalize("NFC", text).strip()
    lowered = tr_lower(normalized)
    words = tokenize_words(normalized)
    word_count = len(words)
    sentences = extract_sentence_skeletons(normalized)
    sentence_count = max(1, len(sentences)) if words else 0

    has_formal_prefix = bool(_FORMAL_PREFIX_RE.search(lowered))
    has_casual_prefix = bool(_CASUAL_PREFIX_RE.search(lowered))
    has_explanatory_prefix = bool(_EXPLANATORY_PREFIX_RE.search(lowered))

    # Önek dışındaki gövdeyi de ölçerek yüzeysel sarmalamayı yakala.
    body = lowered
    if has_formal_prefix:
        body = _FORMAL_PREFIX_RE.sub("", lowered, count=1).strip()
    elif has_casual_prefix:
        body = _CASUAL_PREFIX_RE.sub("", lowered, count=1).strip()
    elif has_explanatory_prefix:
        body = _EXPLANATORY_PREFIX_RE.sub("", lowered, count=1).strip()
    body_words = tokenize_words(body)
    body_word_count = len(body_words)

    formal_pronouns = len(_FORMAL_PRONOUN_RE.findall(body))
    formal_verbs = len(_FORMAL_VERB_RE.findall(body))
    formal_lex = len(_FORMAL_LEX_RE.findall(body))
    formal_body_score = formal_pronouns * 1.6 + formal_verbs * 1.4 + formal_lex * 1.2
    formal_score = formal_body_score + (0.7 if has_formal_prefix else 0.0)

    casual_pronouns = len(_CASUAL_PRONOUN_RE.findall(body))
    casual_verbs = len(_CASUAL_VERB_RE.findall(body))
    casual_lex = len(_CASUAL_LEX_RE.findall(body))
    has_bang = "!" in normalized
    has_followup_q = normalized.endswith("?") and word_count >= 5
    casual_body_score = (
        casual_pronouns * 1.6
        + casual_verbs * 1.4
        + casual_lex * 1.2
        + (0.6 if has_bang else 0.0)
        + (0.5 if has_followup_q else 0.0)
    )
    casual_score = casual_body_score + (0.7 if has_casual_prefix else 0.0)

    exp_markers = len(_EXPLANATORY_MARKER_RE.findall(body))
    list_lines = len(_MULTI_LIST_LINE_RE.findall(normalized))
    has_semicolon = ";" in body
    exp_body_score = exp_markers * 1.15
    if sentence_count >= 3:
        exp_body_score += 2.0
    elif sentence_count >= 2 and body_word_count >= 16:
        exp_body_score += 1.5
    elif body_word_count >= 22:
        exp_body_score += 1.4
    if list_lines >= 2:
        exp_body_score += 1.8
    if has_semicolon and body_word_count >= 12:
        exp_body_score += 0.9
    explanatory_score = exp_body_score + (0.6 if has_explanatory_prefix else 0.0)

    short_score = 0.0
    if word_count == 0:
        short_score = 1.0
    elif word_count <= 7 and sentence_count <= 2:
        short_score = 2.6
    elif word_count <= 12 and sentence_count <= 2:
        short_score = 1.35
    elif word_count <= 16 and sentence_count == 1 and exp_markers == 0:
        short_score = 0.95

    # Yüzeysel önek tespiti: önek bir üslup iddia ediyor ama gövdede o üsluba dair gerçek ipucu yok.
    superficial_prefix_only = bool(
        (has_formal_prefix and formal_body_score < 1.0)
        or (has_casual_prefix and casual_body_score < 1.0)
        or (has_explanatory_prefix and exp_body_score < 1.5)
    )

    scores = {
        "resmi": round(formal_score, 4),
        "samimi": round(casual_score, 4),
        "kisa": round(short_score, 4),
        "aciklamali": round(explanatory_score, 4),
    }

    # Birincil sınıf seçimi: güçlü içerik üslupları arasında en yüksek skor; hiçbiri yoksa uzunluğa göre.
    tie_order = ("aciklamali", "resmi", "samimi", "kisa")
    max_score = max(scores.values())
    if max_score <= 0.0:
        primary = "kisa" if word_count <= 15 else "aciklamali"
    else:
        primary = max(tie_order, key=lambda label: scores[label])

    tags = [label for label in STYLE_LABELS if scores[label] >= 1.2]
    if primary not in tags:
        tags.append(primary)

    return {
        "primary": primary,
        "tags": tags,
        "scores": scores,
        "superficial_prefix_only": superficial_prefix_only,
    }


def tag_conversation_topics(
    messages: Sequence[Mapping[str, Any]],
    compiled_pool: Mapping[str, Sequence[re.Pattern[str]]] | None = None,
) -> list[str]:
    """Konuşmadaki kullanıcı+asistan metnini konu havuzu etiketleriyle etiketler."""
    pool = compiled_pool if compiled_pool is not None else _DEFAULT_COMPILED_TOPICS
    combined = tr_lower(
        " ".join(
            str(msg.get("content", ""))
            for msg in messages
            if isinstance(msg, Mapping) and msg.get("role") in {"user", "assistant"}
        )
    )
    if not combined.strip():
        return []
    matched = [
        topic
        for topic, patterns in pool.items()
        if any(pattern.search(combined) for pattern in patterns)
    ]
    return sorted(matched)


@dataclass(frozen=True)
class DiversityConfig:
    """'çok tekrarlı' üretici/kategori uyarıları ve rapor eşikleri."""

    min_records_for_warning: int = 10
    min_assistant_distinct_1: float = 0.15
    min_assistant_distinct_2: float = 0.35
    min_assistant_distinct_3: float = 0.50
    min_user_distinct_2: float = 0.30
    max_skeleton_repeat_rate: float = 0.60
    max_assistant_skeleton_repeat_rate: float = 0.60
    max_top_skeleton_share: float = 0.15
    max_top_opening_share: float = 0.25
    max_cliche_opening_rate: float = 0.30
    max_pilot_js_divergence: float = 0.55
    max_top_style_share: float = 0.75
    max_superficial_style_rate: float = 0.35
    min_topic_coverage_ratio: float = 0.40
    top_k_skeletons: int = 20
    top_k_openings: int = 15
    kl_smoothing: float = 1e-6
    cliche_openings: tuple[str, ...] = DEFAULT_CLICHE_OPENINGS
    topic_pool: tuple[tuple[str, tuple[str, ...]], ...] | None = None

    def __post_init__(self) -> None:
        if self.min_records_for_warning < 1:
            raise ValueError("min_records_for_warning >= 1 olmalı")
        if self.top_k_skeletons < 1 or self.top_k_openings < 1:
            raise ValueError("top_k değerleri >= 1 olmalı")
        if self.kl_smoothing <= 0:
            raise ValueError("kl_smoothing > 0 olmalı")
        for attr in (
            "min_assistant_distinct_1",
            "min_assistant_distinct_2",
            "min_assistant_distinct_3",
            "min_user_distinct_2",
            "max_skeleton_repeat_rate",
            "max_assistant_skeleton_repeat_rate",
            "max_top_skeleton_share",
            "max_top_opening_share",
            "max_cliche_opening_rate",
            "max_pilot_js_divergence",
            "max_top_style_share",
            "max_superficial_style_rate",
            "min_topic_coverage_ratio",
        ):
            val = getattr(self, attr)
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{attr} [0, 1] aralığında olmalı, verilen: {val}")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any] | None) -> DiversityConfig:
        if not data:
            return cls()
        raw: Mapping[str, Any] = data
        if isinstance(raw.get("sft_diversity"), Mapping):
            raw = raw["sft_diversity"]
        if isinstance(raw.get("thresholds"), Mapping):
            merged = {k: v for k, v in raw.items() if k != "thresholds"}
            merged.update(raw["thresholds"])
            raw = merged
        valid_names = {f.name for f in fields(cls)}
        unknown = sorted(set(raw.keys()) - valid_names)
        if unknown:
            raise ValueError(f"Bilinmeyen sft_diversity yapılandırma alanları: {unknown}")
        kwargs: dict[str, Any] = {}
        for key, value in raw.items():
            if key == "cliche_openings":
                if not isinstance(value, (list, tuple)):
                    raise ValueError("cliche_openings liste olmalı")
                kwargs[key] = tuple(tr_lower(str(item)).strip() for item in value if str(item).strip())
            elif key == "topic_pool":
                if value is None:
                    kwargs[key] = None
                elif isinstance(value, Mapping):
                    parsed_pool: list[tuple[str, tuple[str, ...]]] = []
                    for topic_name, pats in value.items():
                        if isinstance(pats, str):
                            pat_tuple = (pats,)
                        elif isinstance(pats, (list, tuple)):
                            pat_tuple = tuple(str(p) for p in pats if str(p).strip())
                        else:
                            raise ValueError(f"topic_pool[{topic_name!r}] desen listesi olmalı")
                        if not pat_tuple:
                            raise ValueError(f"topic_pool[{topic_name!r}] boş olamaz")
                        parsed_pool.append((str(topic_name), pat_tuple))
                    if not parsed_pool:
                        raise ValueError("topic_pool boş olamaz")
                    kwargs[key] = tuple(parsed_pool)
                else:
                    raise ValueError("topic_pool sözlük olmalı")
            elif key in {"min_records_for_warning", "top_k_skeletons", "top_k_openings"}:
                kwargs[key] = int(value)
            else:
                kwargs[key] = float(value)
        return cls(**kwargs)

    def compiled_topic_pool(self) -> dict[str, tuple[re.Pattern[str], ...]]:
        if self.topic_pool is None:
            return _DEFAULT_COMPILED_TOPICS
        return compile_topic_pool({name: pats for name, pats in self.topic_pool})

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["cliche_openings"] = list(self.cliche_openings)
        payload["topic_pool"] = (
            {name: list(pats) for name, pats in self.topic_pool} if self.topic_pool is not None else None
        )
        return payload


def load_diversity_config(path: str | Path | None) -> DiversityConfig:
    """YAML veya JSON yapılandırma dosyasından eşikleri yükler."""
    if path is None:
        return DiversityConfig()
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Yapılandırma dosyası bulunamadı: {cfg_path}")
    text = cfg_path.read_text(encoding="utf-8")
    if cfg_path.suffix.lower() == ".json":
        parsed = json.loads(text)
    else:
        parsed = yaml.safe_load(text)
    if parsed is None:
        return DiversityConfig()
    if not isinstance(parsed, Mapping):
        raise ValueError(f"Yapılandırma kök nesnesi sözlük olmalı: {cfg_path}")
    return DiversityConfig.from_dict(parsed)


def tr_lower(text: str) -> str:
    """Türkçe İ/i ve I/ı uyumlu küçük harf dönüşümü."""
    return unicodedata.normalize("NFC", text).translate(_TR_LOWER_MAP).lower()


def tokenize_words(text: str) -> list[str]:
    """Türkçe sözcük dizisini (kesme işaretli ekleri birleşik tutarak) çıkarır."""
    return _WORD_RE.findall(tr_lower(text))


def _is_after_clause_boundary(text: str, pos: int) -> bool:
    idx = pos - 1
    while idx >= 0 and text[idx].isspace():
        idx -= 1
    if idx < 0:
        return True
    return text[idx] in _CLAUSE_BOUNDARY_CHARS


def _mask_proper_names(text: str) -> str:
    masked = _PROPER_APOSTROPHE_RE.sub("<AD>", text)

    def _replace_cap(match: re.Match[str]) -> str:
        word = match.group(1)
        lowered = tr_lower(word)
        if lowered in _UNAMBIGUOUS_PROPER_NAMES:
            return "<AD>"
        at_boundary = _is_after_clause_boundary(masked, match.start())
        if not at_boundary:
            return "<AD>"
        return word

    return _CAP_WORD_RE.sub(_replace_cap, masked)


def mask_template_skeleton(text: str) -> str:
    """Sayılar, tarih/saatler ve özel adlar maskelenmiş normalize metin iskeleti."""
    normalized = unicodedata.normalize("NFC", text.strip())
    if not normalized:
        return ""
    step = _DATE_RE.sub("<SAYI>", normalized)
    step = _TIME_RE.sub("<SAYI>", step)
    step = _NUMBER_RE.sub("<SAYI>", step)
    step = _mask_proper_names(step)
    step = tr_lower(step)
    step = re.sub(r"\s+", " ", step).strip()
    step = re.sub(r"[.!?…]+$", "", step).strip()
    return step


def extract_sentence_skeletons(text: str) -> list[str]:
    """Metni cümlelere bölüp her cümle için maskeli şablon iskeleti üretir."""
    normalized = unicodedata.normalize("NFC", text.strip())
    if not normalized:
        return []
    # Tarih/saat/sayıları cümle bölmeden önce maskele ki ondalık/tarih noktaları cümleyi bölmesin.
    pre_masked = _DATE_RE.sub("<SAYI>", normalized)
    pre_masked = _TIME_RE.sub("<SAYI>", pre_masked)
    pre_masked = _NUMBER_RE.sub("<SAYI>", pre_masked)
    skeletons: list[str] = []
    for raw_sentence in _SENTENCE_SPLIT_RE.split(pre_masked):
        cleaned = _LEADING_BULLET_RE.sub("", raw_sentence).strip()
        if not cleaned:
            continue
        masked = _mask_proper_names(cleaned)
        masked = tr_lower(masked)
        masked = re.sub(r"\s+", " ", masked).strip()
        masked = re.sub(r"[.!?…]+$", "", masked).strip()
        if masked and re.search(r"[^\W_]", masked, re.UNICODE):
            skeletons.append(masked)
    return skeletons


def extract_opening(text: str) -> tuple[str, str]:
    """Asistan cevabının (açılış_ifadesi, ilk_sözcük) çiftini döndürür."""
    cleaned = _LEADING_BULLET_RE.sub("", unicodedata.normalize("NFC", text)).strip()
    cleaned = cleaned.lstrip("\"'“‘(").strip()
    if not cleaned:
        return "", ""
    all_words = tokenize_words(cleaned)
    if not all_words:
        return "", ""
    first_word = all_words[0]
    match = _OPENING_DELIM_RE.search(cleaned)
    if match is not None:
        prefix_words = tokenize_words(cleaned[: match.start()])
        if 1 <= len(prefix_words) <= 4:
            return " ".join(prefix_words), first_word
    return " ".join(all_words[: min(2, len(all_words))]), first_word


def _extract_category(record: Mapping[str, Any]) -> str:
    meta = record.get("meta") if isinstance(record.get("meta"), Mapping) else {}
    for value in (
        record.get("producer_category"),
        record.get("kategori"),
        record.get("category"),
        record.get("mix_kategori"),
        meta.get("mix_kategori"),
    ):
        if isinstance(value, str) and value.strip():
            return value.strip()
    return "bilinmiyor"


def _extract_producer(record: Mapping[str, Any], source_path: Path | None = None) -> str:
    meta = record.get("meta") if isinstance(record.get("meta"), Mapping) else {}
    explicit = record.get("producer") or meta.get("producer")
    if isinstance(explicit, str) and explicit.strip():
        return explicit.strip()
    source = record.get("source")
    version = record.get("producer_version") or meta.get("producer_version")
    if isinstance(source, str) and source.strip():
        base = source.strip()
        if isinstance(version, str) and version.strip():
            return f"{base}:{version.strip()}"
        return base
    for key in ("kaynak", "origin", "yazar_turu"):
        val = record.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    if source_path is not None:
        return source_path.stem
    return "bilinmiyor"


def _is_pilot_record(record: Mapping[str, Any], source_path: Path | None = None) -> bool:
    meta = record.get("meta") if isinstance(record.get("meta"), Mapping) else {}
    review = meta.get("review") if isinstance(meta.get("review"), Mapping) else {}
    if record.get("insan_onayi") is True or record.get("human_onayi") is True:
        return True
    if record.get("inceleme_durumu") == "onayli" or review.get("status") == "approved":
        return True
    if record.get("yazar_turu") in {"insan", "insan_kitle"}:
        return True
    if source_path is not None:
        parts_lower = [tr_lower(p) for p in source_path.parts]
        if any("pilot" in part for part in parts_lower[-2:]):
            return True
    return False


def _discover_jsonl_files(paths: Sequence[str | Path]) -> list[Path]:
    found: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        path = Path(raw)
        if not path.exists():
            raise FileNotFoundError(f"Veri yolu bulunamadı: {path}")
        if path.is_file():
            resolved = path.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(path)
        elif path.is_dir():
            candidates = sorted(p for p in path.rglob("*.jsonl") if not p.name.startswith("."))
            if not candidates:
                raise ValueError(f"Dizinde JSONL dosyası bulunamadı: {path}")
            for candidate in candidates:
                resolved = candidate.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    found.append(candidate)
        else:
            raise ValueError(f"Geçersiz veri yolu: {path}")
    return found


def load_sft_records(paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    """Dosya veya dizinlerden SFT JSONL kayıtlarını okur ve kaynak/pilot etiketlerini ekler."""
    files = _discover_jsonl_files(paths)
    records: list[dict[str, Any]] = []
    for file_path in files:
        with file_path.open(encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, 1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    item = json.loads(stripped)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{file_path}:{line_no}: geçersiz JSONL: {exc}") from exc
                if not isinstance(item, dict):
                    raise ValueError(f"{file_path}:{line_no}: kayıt JSON nesnesi olmalı")
                records.append(_annotate_record(item, file_path))
    return records


def _annotate_record(record: Mapping[str, Any], source_path: Path | None = None) -> dict[str, Any]:
    messages_raw = record.get("messages")
    messages: list[dict[str, str]] = []
    if isinstance(messages_raw, list):
        for msg in messages_raw:
            if isinstance(msg, Mapping):
                role = str(msg.get("role", "")).strip().lower()
                content = msg.get("content")
                if role in {"system", "user", "assistant"} and isinstance(content, str):
                    messages.append({"role": role, "content": content})
    meta = record.get("meta") if isinstance(record.get("meta"), Mapping) else {}
    declared_style_raw = record.get("assistant_style") or meta.get("assistant_style")
    declared_style = str(declared_style_raw).strip() if isinstance(declared_style_raw, str) and declared_style_raw.strip() else None
    return {
        "id": record.get("id"),
        "messages": messages,
        "category": _extract_category(record),
        "producer": _extract_producer(record, source_path),
        "is_pilot": _is_pilot_record(record, source_path),
        "declared_style": declared_style,
        "source_path": str(source_path) if source_path is not None else None,
    }


def _normalize_records(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for rec in records:
        if (
            "messages" in rec
            and "category" in rec
            and "producer" in rec
            and "is_pilot" in rec
            and isinstance(rec["messages"], list)
        ):
            normalized.append(dict(rec))
        else:
            normalized.append(_annotate_record(rec))
    return normalized


def _distinct_stats(token_lists: Sequence[list[str]]) -> dict[str, Any]:
    total_tokens = sum(len(tokens) for tokens in token_lists)
    vocab: set[str] = set()
    result: dict[str, Any] = {}
    for n in (1, 2, 3):
        grams: list[tuple[str, ...]] = []
        for tokens in token_lists:
            if len(tokens) >= n:
                grams.extend(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))
        total_n = len(grams)
        unique_n = len(set(grams))
        if n == 1:
            vocab = {g[0] for g in grams}
        result[f"distinct_{n}"] = round(unique_n / total_n, 6) if total_n else 0.0
        result[f"total_{n}grams"] = total_n
        result[f"unique_{n}grams"] = unique_n
    result["total_tokens"] = total_tokens
    result["unique_tokens"] = len(vocab)
    return result


def _skeleton_stats(skeletons: Sequence[str], top_k: int) -> dict[str, Any]:
    total = len(skeletons)
    if total == 0:
        return {
            "total_sentences": 0,
            "unique_skeletons": 0,
            "unique_ratio": 0.0,
            "repeat_rate": 0.0,
            "non_unique_sentence_rate": 0.0,
            "top1_share": 0.0,
            "top_skeletons": [],
        }
    counts = Counter(skeletons)
    unique = len(counts)
    non_unique_sentences = sum(c for c in counts.values() if c > 1)
    top_items = [
        {"skeleton": skel, "count": count, "share": round(count / total, 6)}
        for skel, count in counts.most_common(top_k)
    ]
    return {
        "total_sentences": total,
        "unique_skeletons": unique,
        "unique_ratio": round(unique / total, 6),
        "repeat_rate": round((total - unique) / total, 6),
        "non_unique_sentence_rate": round(non_unique_sentences / total, 6),
        "top1_share": top_items[0]["share"] if top_items else 0.0,
        "top_skeletons": top_items,
    }


def _percentile(ordered: Sequence[int | float], pct: float) -> float:
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return float(ordered[0])
    pos = pct * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(ordered[lo])
    frac = pos - lo
    return float(ordered[lo] * (1.0 - frac) + ordered[hi] * frac)


def _length_bin_label(word_count: int) -> str:
    for label, lo, hi in LENGTH_BINS:
        if word_count >= lo and (hi is None or word_count <= hi):
            return label
    return LENGTH_BINS[-1][0]


def _numeric_distribution(values: Sequence[int]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "min": 0,
            "p10": 0.0,
            "p25": 0.0,
            "median": 0.0,
            "mean": 0.0,
            "std": 0.0,
            "p75": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "max": 0,
        }
    ordered = sorted(values)
    mean_val = statistics.mean(ordered)
    std_val = statistics.pstdev(ordered) if len(ordered) > 1 else 0.0
    return {
        "count": len(ordered),
        "min": ordered[0],
        "p10": round(_percentile(ordered, 0.10), 3),
        "p25": round(_percentile(ordered, 0.25), 3),
        "median": round(_percentile(ordered, 0.50), 3),
        "mean": round(mean_val, 3),
        "std": round(std_val, 3),
        "p75": round(_percentile(ordered, 0.75), 3),
        "p90": round(_percentile(ordered, 0.90), 3),
        "p95": round(_percentile(ordered, 0.95), 3),
        "max": ordered[-1],
    }


def _opening_stats(assistant_texts: Sequence[str], config: DiversityConfig) -> dict[str, Any]:
    openings: list[str] = []
    first_words: list[str] = []
    cliche_set = set(config.cliche_openings)
    cliche_counter: Counter[str] = Counter()
    cliche_total = 0

    for text in assistant_texts:
        phrase, first_word = extract_opening(text)
        if not phrase:
            continue
        openings.append(phrase)
        first_words.append(first_word)
        matched_cliche: str | None = None
        if phrase in cliche_set:
            matched_cliche = phrase
        elif first_word in cliche_set:
            matched_cliche = first_word
        else:
            for item in config.cliche_openings:
                if " " in item and (phrase == item or phrase.startswith(item + " ")):
                    matched_cliche = item
                    break
        if matched_cliche is not None:
            cliche_total += 1
            cliche_counter[matched_cliche] += 1

    total = len(openings)
    if total == 0:
        return {
            "total_replies": 0,
            "unique_openings": 0,
            "unique_first_words": 0,
            "diversity_ratio": 0.0,
            "entropy_bits": 0.0,
            "normalized_entropy": 0.0,
            "top1_share": 0.0,
            "top_openings": [],
            "cliche_count": 0,
            "cliche_rate": 0.0,
            "cliche_counts": {},
        }

    counts = Counter(openings)
    entropy = -sum((c / total) * math.log2(c / total) for c in counts.values())
    norm_entropy = entropy / math.log2(total) if total > 1 else 0.0
    top_items = [
        {"opening": phrase, "count": count, "share": round(count / total, 6)}
        for phrase, count in counts.most_common(config.top_k_openings)
    ]
    return {
        "total_replies": total,
        "unique_openings": len(counts),
        "unique_first_words": len(set(first_words)),
        "diversity_ratio": round(len(counts) / total, 6),
        "entropy_bits": round(entropy, 6),
        "normalized_entropy": round(norm_entropy, 6),
        "top1_share": top_items[0]["share"] if top_items else 0.0,
        "top_openings": top_items,
        "cliche_count": cliche_total,
        "cliche_rate": round(cliche_total / total, 6),
        "cliche_counts": dict(cliche_counter.most_common()),
    }


def _style_stats(
    assistant_entries: Sequence[tuple[str, str | None]],
) -> dict[str, Any]:
    counts: Counter[str] = Counter({label: 0 for label in STYLE_LABELS})
    tag_counts: Counter[str] = Counter({label: 0 for label in STYLE_LABELS})
    superficial_count = 0
    comparable = 0
    agreements = 0
    confusion: Counter[str] = Counter()
    total = 0

    for text, declared in assistant_entries:
        if not text.strip():
            continue
        total += 1
        classified = classify_reply_style(text)
        primary = classified["primary"]
        counts[primary] += 1
        for tag in classified["tags"]:
            tag_counts[tag] += 1
        if classified["superficial_prefix_only"]:
            superficial_count += 1
        if declared in STYLE_LABELS:
            comparable += 1
            if declared == primary:
                agreements += 1
            confusion[f"{declared}->{primary}"] += 1

    if total == 0:
        return {
            "total_replies": 0,
            "counts": {label: 0 for label in STYLE_LABELS},
            "shares": {label: 0.0 for label in STYLE_LABELS},
            "tag_rates": {label: 0.0 for label in STYLE_LABELS},
            "entropy_bits": 0.0,
            "normalized_entropy": 0.0,
            "top1_style": None,
            "top1_share": 0.0,
            "superficial_prefix_count": 0,
            "superficial_prefix_rate": 0.0,
            "declared_vs_detected": None,
        }

    nonzero = [counts[label] for label in STYLE_LABELS if counts[label] > 0]
    entropy = -sum((c / total) * math.log2(c / total) for c in nonzero)
    norm_entropy = entropy / math.log2(len(STYLE_LABELS))
    top1_style = max(STYLE_LABELS, key=lambda label: counts[label])
    declared_block = None
    if comparable > 0:
        declared_block = {
            "comparable_count": comparable,
            "agreement_count": agreements,
            "agreement_rate": round(agreements / comparable, 6),
            "confusion": dict(confusion.most_common()),
        }
    return {
        "total_replies": total,
        "counts": {label: counts[label] for label in STYLE_LABELS},
        "shares": {label: round(counts[label] / total, 6) for label in STYLE_LABELS},
        "tag_rates": {label: round(tag_counts[label] / total, 6) for label in STYLE_LABELS},
        "entropy_bits": round(entropy, 6),
        "normalized_entropy": round(norm_entropy, 6),
        "top1_style": top1_style,
        "top1_share": round(counts[top1_style] / total, 6),
        "superficial_prefix_count": superficial_count,
        "superficial_prefix_rate": round(superficial_count / total, 6),
        "declared_vs_detected": declared_block,
    }


def _topic_coverage_stats(
    records: Sequence[Mapping[str, Any]],
    compiled_pool: Mapping[str, Sequence[re.Pattern[str]]],
) -> dict[str, Any]:
    pool_names = sorted(compiled_pool.keys())
    pool_size = len(pool_names)
    topic_counts: Counter[str] = Counter()
    untagged = 0
    multi_topic = 0
    total = len(records)

    for rec in records:
        tags = tag_conversation_topics(rec.get("messages", ()), compiled_pool)
        if not tags:
            untagged += 1
        else:
            if len(tags) >= 2:
                multi_topic += 1
            topic_counts.update(tags)

    covered = sorted(t for t in pool_names if topic_counts[t] > 0)
    missing = sorted(t for t in pool_names if topic_counts[t] == 0)
    total_tags = sum(topic_counts.values())
    if total_tags > 0 and pool_size > 1:
        entropy = -sum((c / total_tags) * math.log2(c / total_tags) for c in topic_counts.values() if c > 0)
        norm_entropy = entropy / math.log2(pool_size)
        top1_topic, top1_count = topic_counts.most_common(1)[0]
        top1_share = top1_count / total_tags
    elif total_tags > 0:
        entropy = 0.0
        norm_entropy = 0.0
        top1_topic, top1_count = topic_counts.most_common(1)[0]
        top1_share = 1.0
    else:
        entropy = 0.0
        norm_entropy = 0.0
        top1_topic = None
        top1_share = 0.0

    ordered_counts = dict(topic_counts.most_common())
    return {
        "pool_size": pool_size,
        "covered_count": len(covered),
        "coverage_ratio": round(len(covered) / pool_size, 6) if pool_size else 0.0,
        "covered_topics": covered,
        "missing_topics": missing,
        "counts": ordered_counts,
        "shares": {
            topic: round(count / total, 6) if total else 0.0
            for topic, count in ordered_counts.items()
        },
        "untagged_count": untagged,
        "untagged_rate": round(untagged / total, 6) if total else 0.0,
        "multi_topic_count": multi_topic,
        "multi_topic_rate": round(multi_topic / total, 6) if total else 0.0,
        "entropy_bits": round(entropy, 6),
        "normalized_entropy": round(norm_entropy, 6),
        "top1_topic": top1_topic,
        "top1_share": round(top1_share, 6),
    }


def _extract_group_distributions(
    records: Sequence[Mapping[str, Any]],
    compiled_pool: Mapping[str, Sequence[re.Pattern[str]]] | None = None,
) -> dict[str, Counter[str]]:
    pool = compiled_pool if compiled_pool is not None else _DEFAULT_COMPILED_TOPICS
    assistant_unigrams: Counter[str] = Counter()
    user_unigrams: Counter[str] = Counter()
    reply_length_bins: Counter[str] = Counter()
    turn_counts: Counter[str] = Counter()
    openings: Counter[str] = Counter()
    styles: Counter[str] = Counter()
    topics: Counter[str] = Counter()
    categories: Counter[str] = Counter()

    for rec in records:
        categories[str(rec["category"])] += 1
        messages = rec.get("messages", [])
        topics.update(tag_conversation_topics(messages, pool))
        n_assistant = 0
        for msg in messages:
            role = msg.get("role")
            content = msg.get("content", "")
            tokens = tokenize_words(content)
            if role == "user":
                user_unigrams.update(tokens)
            elif role == "assistant":
                n_assistant += 1
                assistant_unigrams.update(tokens)
                reply_length_bins[_length_bin_label(len(tokens))] += 1
                phrase, _ = extract_opening(content)
                if phrase:
                    openings[phrase] += 1
                if content.strip():
                    styles[classify_reply_style(content)["primary"]] += 1
        turn_counts[str(n_assistant)] += 1

    return {
        "assistant_unigrams": assistant_unigrams,
        "user_unigrams": user_unigrams,
        "reply_length_bins": reply_length_bins,
        "turn_counts": turn_counts,
        "openings": openings,
        "styles": styles,
        "topics": topics,
        "categories": categories,
    }


def compute_divergences(
    target_counts: Mapping[str, int],
    pilot_counts: Mapping[str, int],
    *,
    smoothing: float = 1e-6,
) -> dict[str, Any]:
    """İki ayrık dağılım arasında KL(target || pilot), KL(pilot || target) ve JS (bit) hesaplar."""
    total_p = sum(v for v in target_counts.values() if v > 0)
    total_q = sum(v for v in pilot_counts.values() if v > 0)
    if total_p == 0 or total_q == 0:
        return {
            "kl_target_to_pilot": None,
            "kl_pilot_to_target": None,
            "js_divergence": None,
            "support_size": 0,
            "overlap_keys": 0,
        }
    keys = set(k for k, v in target_counts.items() if v > 0) | set(k for k, v in pilot_counts.items() if v > 0)
    overlap = len(set(k for k, v in target_counts.items() if v > 0) & set(k for k, v in pilot_counts.items() if v > 0))
    support_size = len(keys)
    denom_smooth = 1.0 + support_size * smoothing

    js_sum = 0.0
    kl_pq = 0.0
    kl_qp = 0.0
    for key in keys:
        p = target_counts.get(key, 0) / total_p
        q = pilot_counts.get(key, 0) / total_q
        m = 0.5 * (p + q)
        if p > 0.0:
            js_sum += 0.5 * p * math.log2(p / m)
        if q > 0.0:
            js_sum += 0.5 * q * math.log2(q / m)

        p_sm = (p + smoothing) / denom_smooth
        q_sm = (q + smoothing) / denom_smooth
        kl_pq += p_sm * math.log2(p_sm / q_sm)
        kl_qp += q_sm * math.log2(q_sm / p_sm)

    return {
        "kl_target_to_pilot": round(max(0.0, kl_pq), 6),
        "kl_pilot_to_target": round(max(0.0, kl_qp), 6),
        "js_divergence": round(max(0.0, min(1.0, js_sum)), 6),
        "support_size": support_size,
        "overlap_keys": overlap,
    }


def _compare_distributions_to_pilot(
    target_dists: Mapping[str, Counter[str]],
    pilot_dists: Mapping[str, Counter[str]],
    *,
    smoothing: float,
    include_categories: bool,
) -> dict[str, Any]:
    axes = ("assistant_unigrams", "user_unigrams", "reply_length_bins", "turn_counts", "openings", "styles", "topics")
    if include_categories:
        axes = (*axes, "categories")
    by_axis: dict[str, Any] = {}
    js_values: list[float] = []
    kl_values: list[float] = []
    for axis in axes:
        div = compute_divergences(target_dists[axis], pilot_dists[axis], smoothing=smoothing)
        by_axis[axis] = div
        if axis != "categories":
            if div["js_divergence"] is not None:
                js_values.append(div["js_divergence"])
            if div["kl_target_to_pilot"] is not None:
                kl_values.append(div["kl_target_to_pilot"])
    return {
        "axes": by_axis,
        "mean_js_divergence": round(statistics.mean(js_values), 6) if js_values else None,
        "mean_kl_target_to_pilot": round(statistics.mean(kl_values), 6) if kl_values else None,
    }


def compute_group_metrics(
    records: Sequence[Mapping[str, Any]],
    config: DiversityConfig,
) -> dict[str, Any]:
    """Bir kayıt grubu için tüm çeşitlilik ve kalite metriklerini hesaplar."""
    user_token_lists: list[list[str]] = []
    assistant_token_lists: list[list[str]] = []
    assistant_texts: list[str] = []
    assistant_style_entries: list[tuple[str, str | None]] = []
    user_skeletons: list[str] = []
    assistant_skeletons: list[str] = []
    reply_word_lengths: list[int] = []
    reply_char_lengths: list[int] = []
    reply_length_bin_counts: Counter[str] = Counter({label: 0 for label, _, _ in LENGTH_BINS})
    turn_counter: Counter[int] = Counter()
    all_word_counts: Counter[str] = Counter()
    user_word_counts: Counter[str] = Counter()
    assistant_word_counts: Counter[str] = Counter()
    compiled_pool = config.compiled_topic_pool()

    for rec in records:
        messages = rec.get("messages", [])
        declared_style = rec.get("declared_style")
        n_assistant = 0
        for msg in messages:
            role = msg.get("role")
            content = msg.get("content", "")
            tokens = tokenize_words(content)
            if role == "user":
                user_token_lists.append(tokens)
                user_word_counts.update(tokens)
                all_word_counts.update(tokens)
                user_skeletons.extend(extract_sentence_skeletons(content))
            elif role == "assistant":
                n_assistant += 1
                assistant_texts.append(content)
                assistant_style_entries.append((content, declared_style))
                assistant_token_lists.append(tokens)
                assistant_word_counts.update(tokens)
                all_word_counts.update(tokens)
                assistant_skeletons.extend(extract_sentence_skeletons(content))
                reply_word_lengths.append(len(tokens))
                reply_char_lengths.append(len(content))
                reply_length_bin_counts[_length_bin_label(len(tokens))] += 1
        turn_counter[n_assistant] += 1

    total_records = len(records)
    turn_values = [t for t, count in turn_counter.items() for _ in range(count)]
    multi_turn = sum(count for t, count in turn_counter.items() if t >= 2)
    total_replies = len(reply_word_lengths)

    all_skeletons = [*user_skeletons, *assistant_skeletons]
    total_all_words = sum(all_word_counts.values())
    total_user_words = sum(user_word_counts.values())
    total_assistant_words = sum(assistant_word_counts.values())

    return {
        "record_count": total_records,
        "user_messages": len(user_token_lists),
        "assistant_messages": total_replies,
        "distinct": {
            "user": _distinct_stats(user_token_lists),
            "assistant": _distinct_stats(assistant_token_lists),
        },
        "template_skeletons": {
            "all": _skeleton_stats(all_skeletons, config.top_k_skeletons),
            "user": _skeleton_stats(user_skeletons, config.top_k_skeletons),
            "assistant": _skeleton_stats(assistant_skeletons, config.top_k_skeletons),
        },
        "reply_length": {
            "words": _numeric_distribution(reply_word_lengths),
            "chars": _numeric_distribution(reply_char_lengths),
            "word_bins": {
                label: {
                    "count": reply_length_bin_counts[label],
                    "share": round(reply_length_bin_counts[label] / total_replies, 6) if total_replies else 0.0,
                }
                for label, _, _ in LENGTH_BINS
            },
        },
        "turn_distribution": {
            "counts": {str(t): turn_counter[t] for t in sorted(turn_counter)},
            "shares": {
                str(t): round(turn_counter[t] / total_records, 6) if total_records else 0.0
                for t in sorted(turn_counter)
            },
            "multi_turn_rate": round(multi_turn / total_records, 6) if total_records else 0.0,
            "stats": _numeric_distribution(turn_values),
        },
        "vocabulary": {
            "all_size": len(all_word_counts),
            "user_size": len(user_word_counts),
            "assistant_size": len(assistant_word_counts),
            "all_total_words": total_all_words,
            "user_total_words": total_user_words,
            "assistant_total_words": total_assistant_words,
            "all_ttr": round(len(all_word_counts) / total_all_words, 6) if total_all_words else 0.0,
            "assistant_ttr": round(len(assistant_word_counts) / total_assistant_words, 6)
            if total_assistant_words
            else 0.0,
            "hapax_legomena": sum(1 for c in all_word_counts.values() if c == 1),
        },
        "openings": _opening_stats(assistant_texts, config),
        "style_distribution": _style_stats(assistant_style_entries),
        "topic_coverage": _topic_coverage_stats(records, compiled_pool),
    }


def _evaluate_group_warning(
    scope: str,
    name: str,
    metrics: Mapping[str, Any],
    config: DiversityConfig,
    *,
    pilot_cmp: Mapping[str, Any] | None = None,
    is_pilot_group: bool = False,
) -> dict[str, Any] | None:
    record_count = int(metrics.get("record_count", 0))
    if record_count < config.min_records_for_warning:
        return None
    reasons: list[dict[str, Any]] = []
    asst_dist = metrics["distinct"]["assistant"]
    user_dist = metrics["distinct"]["user"]
    all_skel = metrics["template_skeletons"]["all"]
    asst_skel = metrics["template_skeletons"]["assistant"]
    openings = metrics["openings"]

    def _add_low(metric_name: str, value: float, threshold: float, label: str) -> None:
        if value < threshold:
            reasons.append({
                "metric": metric_name,
                "value": value,
                "threshold": threshold,
                "comparison": "<",
                "message": f"{label} ({value:.3f}) eşik altında (< {threshold:.3f})",
            })

    def _add_high(metric_name: str, value: float, threshold: float, label: str) -> None:
        if value > threshold:
            reasons.append({
                "metric": metric_name,
                "value": value,
                "threshold": threshold,
                "comparison": ">",
                "message": f"{label} ({value:.3f}) eşik üstünde (> {threshold:.3f})",
            })

    if asst_dist["total_1grams"] > 0:
        _add_low("assistant_distinct_1", asst_dist["distinct_1"], config.min_assistant_distinct_1, "asistan distinct-1")
    if asst_dist["total_2grams"] > 0:
        _add_low("assistant_distinct_2", asst_dist["distinct_2"], config.min_assistant_distinct_2, "asistan distinct-2")
    if asst_dist["total_3grams"] > 0:
        _add_low("assistant_distinct_3", asst_dist["distinct_3"], config.min_assistant_distinct_3, "asistan distinct-3")
    if user_dist["total_2grams"] > 0:
        _add_low("user_distinct_2", user_dist["distinct_2"], config.min_user_distinct_2, "kullanıcı distinct-2")

    if all_skel["total_sentences"] > 0:
        _add_high("skeleton_repeat_rate", all_skel["repeat_rate"], config.max_skeleton_repeat_rate, "genel şablon iskeleti tekrarı")
        _add_high("top_skeleton_share", all_skel["top1_share"], config.max_top_skeleton_share, "en sık şablon iskeleti payı")
    if asst_skel["total_sentences"] > 0:
        _add_high(
            "assistant_skeleton_repeat_rate",
            asst_skel["repeat_rate"],
            config.max_assistant_skeleton_repeat_rate,
            "asistan şablon iskeleti tekrarı",
        )
    if openings["total_replies"] > 0:
        _add_high("top_opening_share", openings["top1_share"], config.max_top_opening_share, "en sık açılış ifadesi payı")
        _add_high("cliche_opening_rate", openings["cliche_rate"], config.max_cliche_opening_rate, "klişe açılış oranı")

    style_dist = metrics.get("style_distribution") or {}
    if style_dist.get("total_replies", 0) > 0:
        _add_high("top_style_share", float(style_dist["top1_share"]), config.max_top_style_share, "baskın üslup payı")
        _add_high(
            "superficial_style_rate",
            float(style_dist["superficial_prefix_rate"]),
            config.max_superficial_style_rate,
            "yüzeysel üslup öneki oranı",
        )

    topic_cov = metrics.get("topic_coverage") or {}
    if scope == "producer" and topic_cov.get("pool_size", 0) > 0:
        _add_low(
            "topic_coverage_ratio",
            float(topic_cov["coverage_ratio"]),
            config.min_topic_coverage_ratio,
            "konu havuzu kapsam oranı",
        )

    if not is_pilot_group and pilot_cmp is not None:
        mean_js = pilot_cmp.get("mean_js_divergence")
        if isinstance(mean_js, (int, float)):
            _add_high("pilot_mean_js_divergence", float(mean_js), config.max_pilot_js_divergence, "pilot ile ortalama JS farkı")

    if not reasons:
        return None
    return {
        "severity": "cok_tekrarli",
        "scope": scope,
        "name": name,
        "record_count": record_count,
        "reasons": reasons,
    }


def analyze_sft_diversity(
    records: Iterable[Mapping[str, Any]],
    *,
    pilot_records: Iterable[Mapping[str, Any]] | None = None,
    config: DiversityConfig | None = None,
    auto_detect_pilot: bool = True,
) -> dict[str, Any]:
    """SFT kayıtlarını kategori ve üretici başına çeşitlilik, iskelet tekrarı ve pilot KL/JS ile analiz eder."""
    cfg = config or DiversityConfig()
    data = _normalize_records(records)

    pilot_source = "none"
    explicit_pilot: list[dict[str, Any]] = []
    if pilot_records is not None:
        explicit_pilot = _normalize_records(pilot_records)
        if explicit_pilot:
            pilot_source = "explicit"
    elif auto_detect_pilot:
        detected = [rec for rec in data if rec.get("is_pilot")]
        non_pilot = [rec for rec in data if not rec.get("is_pilot")]
        if detected and non_pilot:
            explicit_pilot = detected
            pilot_source = "auto_detected"

    by_category_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_producer_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_prod_cat_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in data:
        cat = rec["category"]
        prod = rec["producer"]
        by_category_rows[cat].append(rec)
        by_producer_rows[prod].append(rec)
        by_prod_cat_rows[f"{prod}::{cat}"].append(rec)

    overall_metrics = compute_group_metrics(data, cfg)
    by_category = {cat: compute_group_metrics(by_category_rows[cat], cfg) for cat in sorted(by_category_rows)}
    by_producer = {prod: compute_group_metrics(by_producer_rows[prod], cfg) for prod in sorted(by_producer_rows)}
    by_producer_category = {
        key: compute_group_metrics(by_prod_cat_rows[key], cfg) for key in sorted(by_prod_cat_rows)
    }

    compiled_pool = cfg.compiled_topic_pool()
    pilot_comparison: dict[str, Any]
    if explicit_pilot:
        pilot_overall_dists = _extract_group_distributions(explicit_pilot, compiled_pool)
        pilot_by_cat_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in explicit_pilot:
            pilot_by_cat_rows[rec["category"]].append(rec)
        pilot_by_cat_dists = {
            cat: _extract_group_distributions(rows, compiled_pool) for cat, rows in pilot_by_cat_rows.items()
        }

        target_for_overall = (
            [rec for rec in data if not rec.get("is_pilot")] if pilot_source == "auto_detected" else data
        )
        overall_cmp = _compare_distributions_to_pilot(
            _extract_group_distributions(target_for_overall, compiled_pool),
            pilot_overall_dists,
            smoothing=cfg.kl_smoothing,
            include_categories=True,
        )
        prod_cmp: dict[str, Any] = {}
        for prod in sorted(by_producer_rows):
            prod_cmp[prod] = _compare_distributions_to_pilot(
                _extract_group_distributions(by_producer_rows[prod], compiled_pool),
                pilot_overall_dists,
                smoothing=cfg.kl_smoothing,
                include_categories=True,
            )
        cat_cmp: dict[str, Any] = {}
        for cat in sorted(by_category_rows):
            cat_target_rows = (
                [rec for rec in by_category_rows[cat] if not rec.get("is_pilot")]
                if pilot_source == "auto_detected"
                else by_category_rows[cat]
            )
            if not cat_target_rows:
                cat_target_rows = by_category_rows[cat]
            pilot_ref_dists = pilot_by_cat_dists.get(cat)
            compared_against = "same_category" if pilot_ref_dists is not None else "overall_pilot"
            if pilot_ref_dists is None:
                pilot_ref_dists = pilot_overall_dists
            cmp_entry = _compare_distributions_to_pilot(
                _extract_group_distributions(cat_target_rows, compiled_pool),
                pilot_ref_dists,
                smoothing=cfg.kl_smoothing,
                include_categories=False,
            )
            cmp_entry["compared_against"] = compared_against
            cmp_entry["pilot_category_count"] = len(pilot_by_cat_rows.get(cat, ()))
            cat_cmp[cat] = cmp_entry

        pilot_comparison = {
            "available": True,
            "pilot_source": pilot_source,
            "pilot_record_count": len(explicit_pilot),
            "target_record_count": len(target_for_overall),
            "unit": "bits",
            "smoothing": cfg.kl_smoothing,
            "overall": overall_cmp,
            "by_producer": prod_cmp,
            "by_category": cat_cmp,
        }
    else:
        pilot_comparison = {
            "available": False,
            "pilot_source": "none",
            "pilot_record_count": 0,
            "reason": "Pilot (insan incelemeli) referans verisi verilmedi veya bulunamadı.",
        }

    warnings: list[dict[str, Any]] = []
    flagged_producers: list[str] = []
    flagged_categories: list[str] = []

    for prod, metrics in by_producer.items():
        is_pilot_prod = all(rec.get("is_pilot") for rec in by_producer_rows[prod])
        p_cmp = pilot_comparison["by_producer"].get(prod) if pilot_comparison["available"] else None
        warn = _evaluate_group_warning("producer", prod, metrics, cfg, pilot_cmp=p_cmp, is_pilot_group=is_pilot_prod)
        if warn is not None:
            warnings.append(warn)
            flagged_producers.append(prod)

    for cat, metrics in by_category.items():
        is_pilot_cat = all(rec.get("is_pilot") for rec in by_category_rows[cat])
        c_cmp = pilot_comparison["by_category"].get(cat) if pilot_comparison["available"] else None
        warn = _evaluate_group_warning("category", cat, metrics, cfg, pilot_cmp=c_cmp, is_pilot_group=is_pilot_cat)
        if warn is not None:
            warnings.append(warn)
            flagged_categories.append(cat)

    if len(by_producer) > 1:
        for key, metrics in by_producer_category.items():
            is_pilot_pc = all(rec.get("is_pilot") for rec in by_prod_cat_rows[key])
            warn = _evaluate_group_warning("producer_category", key, metrics, cfg, is_pilot_group=is_pilot_pc)
            if warn is not None:
                warnings.append(warn)

    return {
        "schema_version": SCHEMA_VERSION,
        "record_count": len(data),
        "pilot_record_count": len(explicit_pilot),
        "pilot_source": pilot_source,
        "config": cfg.to_dict(),
        "overall": overall_metrics,
        "by_category": by_category,
        "by_producer": by_producer,
        "by_producer_category": by_producer_category,
        "pilot_comparison": pilot_comparison,
        "warnings": warnings,
        "flagged_producers": sorted(flagged_producers),
        "flagged_categories": sorted(flagged_categories),
    }


def format_summary(report: Mapping[str, Any]) -> str:
    """Raporu terminalde okunabilir kısa Türkçe özete dönüştürür."""
    ov = report["overall"]
    lines = [
        f"SFT Çeşitlilik Raporu — toplam {report['record_count']} kayıt"
        + (f" (pilot referans: {report['pilot_record_count']})" if report["pilot_record_count"] else ""),
        (
            f"Genel | asistan d1/d2/d3: {ov['distinct']['assistant']['distinct_1']:.3f}/"
            f"{ov['distinct']['assistant']['distinct_2']:.3f}/{ov['distinct']['assistant']['distinct_3']:.3f} | "
            f"kullanıcı d1/d2/d3: {ov['distinct']['user']['distinct_1']:.3f}/"
            f"{ov['distinct']['user']['distinct_2']:.3f}/{ov['distinct']['user']['distinct_3']:.3f}"
        ),
        (
            f"İskelet tekrarı (genel/asistan): {ov['template_skeletons']['all']['repeat_rate']:.1%}/"
            f"{ov['template_skeletons']['assistant']['repeat_rate']:.1%} | "
            f"sözcük dağarcığı: {ov['vocabulary']['all_size']} (asistan: {ov['vocabulary']['assistant_size']}) | "
            f"çok turlu: {ov['turn_distribution']['multi_turn_rate']:.1%}"
        ),
        (
            f"Cevap uzunluğu (sözcük): medyan={ov['reply_length']['words']['median']:.1f}, "
            f"ort={ov['reply_length']['words']['mean']:.1f}, p90={ov['reply_length']['words']['p90']:.1f} | "
            f"açılış çeşitliliği: {ov['openings']['unique_openings']}/{ov['openings']['total_replies']} "
            f"(klişe: {ov['openings']['cliche_rate']:.1%})"
        ),
        (
            "Üslup (kural tabanlı): "
            + ", ".join(f"{k}={ov['style_distribution']['shares'][k]:.1%}" for k in STYLE_LABELS)
            + f" | yüzeysel önek: {ov['style_distribution']['superficial_prefix_rate']:.1%}"
            + (
                f" | beyan uyumu: {ov['style_distribution']['declared_vs_detected']['agreement_rate']:.1%}"
                if ov["style_distribution"]["declared_vs_detected"]
                else ""
            )
        ),
        (
            f"Konu kapsamı: {ov['topic_coverage']['covered_count']}/{ov['topic_coverage']['pool_size']} "
            f"({ov['topic_coverage']['coverage_ratio']:.1%}), "
            f"etiketsiz: {ov['topic_coverage']['untagged_rate']:.1%}, "
            f"çok konulu: {ov['topic_coverage']['multi_topic_rate']:.1%}"
            + (
                f" | eksik: {', '.join(ov['topic_coverage']['missing_topics'])}"
                if ov["topic_coverage"]["missing_topics"]
                else ""
            )
        ),
    ]

    if report["by_producer"]:
        lines.append("\nÜreticiler:")
        for prod, metrics in report["by_producer"].items():
            ad = metrics["distinct"]["assistant"]
            ask = metrics["template_skeletons"]["assistant"]
            sd = metrics["style_distribution"]
            tc = metrics["topic_coverage"]
            decl_part = (
                f", beyan_uyum={sd['declared_vs_detected']['agreement_rate']:.1%}"
                if sd["declared_vs_detected"]
                else ""
            )
            lines.append(
                f"  - {prod} (n={metrics['record_count']}): asst d1/d2/d3="
                f"{ad['distinct_1']:.3f}/{ad['distinct_2']:.3f}/{ad['distinct_3']:.3f}, "
                f"iskelet tekrar={ask['repeat_rate']:.1%}, vocab={metrics['vocabulary']['all_size']}, "
                f"üslup={sd['top1_style']}({sd['top1_share']:.0%}, yüzeysel={sd['superficial_prefix_rate']:.1%}{decl_part}), "
                f"konu={tc['covered_count']}/{tc['pool_size']}({tc['coverage_ratio']:.0%})"
            )

    if report["by_category"]:
        lines.append("\nKategoriler:")
        for cat, metrics in report["by_category"].items():
            ad = metrics["distinct"]["assistant"]
            ask = metrics["template_skeletons"]["assistant"]
            lines.append(
                f"  - {cat} (n={metrics['record_count']}): asst d1/d2/d3="
                f"{ad['distinct_1']:.3f}/{ad['distinct_2']:.3f}/{ad['distinct_3']:.3f}, "
                f"iskelet tekrar={ask['repeat_rate']:.1%}, vocab={metrics['vocabulary']['all_size']}"
            )

    pilot_cmp = report.get("pilot_comparison", {})
    if pilot_cmp.get("available"):
        overall_cmp = pilot_cmp["overall"]
        axes = overall_cmp["axes"]
        lines.append(
            f"\nPilot ile KL/JS farkı ({pilot_cmp['pilot_source']}, bit): "
            f"ort JS={overall_cmp['mean_js_divergence']:.4f}, "
            f"ort KL={overall_cmp['mean_kl_target_to_pilot']:.4f} | "
            f"asst_unigram JS={axes['assistant_unigrams']['js_divergence']:.4f}, "
            f"uzunluk JS={axes['reply_length_bins']['js_divergence']:.4f}, "
            f"tur JS={axes['turn_counts']['js_divergence']:.4f}, "
            f"açılış JS={axes['openings']['js_divergence']:.4f}, "
            f"üslup JS={axes['styles']['js_divergence']:.4f}, "
            f"konu JS={axes['topics']['js_divergence']:.4f}"
        )

    top_skels = ov["template_skeletons"]["all"]["top_skeletons"][:5]
    if top_skels:
        lines.append("\nEn sık şablon iskeletleri (ilk 5):")
        for item in top_skels:
            lines.append(f"  - [{item['count']} | {item['share']:.1%}] {item['skeleton']}")

    warnings = report.get("warnings", [])
    if warnings:
        lines.append(f"\nUyarılar ('çok tekrarlı', toplam {len(warnings)}):")
        for warn in warnings:
            reason_text = "; ".join(r["message"] for r in warn["reasons"])
            lines.append(f"  ! [{warn['scope']}] {warn['name']} (n={warn['record_count']}): {reason_text}")
    else:
        lines.append("\nUyarı yok.")

    return "\n".join(lines)


def format_tasks_finding(
    report: Mapping[str, Any],
    *,
    label: str = "batch_004",
    target_producer: str | None = None,
) -> str:
    """TASKS.md İstekler bölümü için tek satırlık ölçüm bulgusu üretir."""
    if target_producer and target_producer in report.get("by_producer", {}):
        metrics = report["by_producer"][target_producer]
        prod_name = target_producer
    else:
        metrics = report["overall"]
        prod_name = target_producer or label
    ad = metrics["distinct"]["assistant"]
    ask = metrics["template_skeletons"]["assistant"]
    sd = metrics["style_distribution"]
    tc = metrics["topic_coverage"]
    style_text = "/".join(f"{k}:{sd['shares'][k]:.0%}" for k in STYLE_LABELS)
    decl_text = (
        f", beyan↔algılanan uyum {sd['declared_vs_detected']['agreement_rate']:.1%}"
        if sd["declared_vs_detected"]
        else ""
    )
    missing_text = f" (eksik: {', '.join(tc['missing_topics'])})" if tc["missing_topics"] else ""
    pilot_part = ""
    pilot_cmp = report.get("pilot_comparison", {})
    if pilot_cmp.get("available"):
        cmp_entry = (
            pilot_cmp.get("by_producer", {}).get(target_producer)
            if target_producer
            else pilot_cmp.get("overall")
        ) or pilot_cmp.get("overall")
        if cmp_entry and cmp_entry.get("mean_js_divergence") is not None:
            axes = cmp_entry["axes"]
            pilot_part = (
                f"; pilot ort JS={cmp_entry['mean_js_divergence']:.3f} bit "
                f"(unigram={axes['assistant_unigrams']['js_divergence']:.3f}, "
                f"üslup={axes['styles']['js_divergence']:.3f}, "
                f"konu={axes['topics']['js_divergence']:.3f})"
            )
    flagged_cats = report.get("flagged_categories", [])
    flag_part = (
        f"; 'çok tekrarlı' kategori ({len(flagged_cats)}): {', '.join(flagged_cats[:8])}"
        + ("..." if len(flagged_cats) > 8 else "")
        if flagged_cats
        else "; 'çok tekrarlı' kategori uyarısı yok"
    )
    return (
        f"- [bilis → veri] SFT çeşitlilik denetimi ({label} / {prod_name}, n={metrics['record_count']}): "
        f"asst d1/d2/d3={ad['distinct_1']:.3f}/{ad['distinct_2']:.3f}/{ad['distinct_3']:.3f}, "
        f"asst iskelet tekrarı={ask['repeat_rate']:.1%}, vocab={metrics['vocabulary']['all_size']}, "
        f"üslup ({style_text}; yüzeysel önek={sd['superficial_prefix_rate']:.1%}{decl_text}), "
        f"konu kapsamı={tc['covered_count']}/{tc['pool_size']} ({tc['coverage_ratio']:.0%}, "
        f"etiketsiz={tc['untagged_rate']:.1%}){missing_text}{pilot_part}{flag_part}."
    )


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m nyxzos.eval.sft_diversity",
        description="SFT verisinin kategori ve üretici başına çeşitlilik, şablon tekrarı ve pilot KL/JS analizi.",
    )
    parser.add_argument(
        "--data",
        required=True,
        nargs="+",
        action="extend",
        type=Path,
        help="SFT JSONL dosyaları veya dizinleri (örn. data/sft_gen/batch_001 data/sft_pilot).",
    )
    parser.add_argument(
        "--pilot",
        nargs="+",
        action="extend",
        type=Path,
        default=None,
        help="İsteğe bağlı pilot (insan incelemeli) referans JSONL dosyası veya dizini.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Uyarı eşiklerini içeren isteğe bağlı YAML veya JSON dosyası.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Raporlanacak en sık şablon iskeleti sayısı (varsayılan: config/20).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="İsteğe bağlı JSON rapor çıktı yolu.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Standart çıktıya özet yerine tam JSON raporu yaz.",
    )
    parser.add_argument(
        "--finding-label",
        type=str,
        default=None,
        help="Verilirse TASKS.md İstekler biçiminde tek satırlık [bilis → veri] bulgu satırı da yazdırır.",
    )
    args = parser.parse_args(argv)

    config = load_diversity_config(args.config)
    if args.top_k is not None:
        if args.top_k < 1:
            parser.error("--top-k en az 1 olmalı")
        cfg_dict = config.to_dict()
        cfg_dict["top_k_skeletons"] = args.top_k
        config = DiversityConfig.from_dict(cfg_dict)

    records = load_sft_records(args.data)
    pilot_records = load_sft_records(args.pilot) if args.pilot else None

    report = analyze_sft_diversity(records, pilot_records=pilot_records, config=config)
    report["inputs"] = {
        "data": [str(p) for p in args.data],
        "pilot": [str(p) for p in args.pilot] if args.pilot else [],
        "config": str(args.config) if args.config else None,
    }

    if args.out is not None:
        _write_json_atomic(args.out, report)

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif args.finding_label:
        print(format_tasks_finding(report, label=args.finding_label))
    else:
        print(format_summary(report))
        if args.out is not None:
            print(f"JSON: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
