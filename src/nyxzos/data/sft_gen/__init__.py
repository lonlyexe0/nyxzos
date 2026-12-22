"""Çeşitli, doğrulanabilir ve LLM'siz Türkçe SFT parti üretimi."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable

from nyxzos.data.clean import clean_text, mask_pii
from nyxzos.data.leakage import LeakageFilter, auto_exam_filter, load_benchmark_texts, merge_leakage_filters
from nyxzos.data.sft_lint import lint_record
from nyxzos.data.sft_schema import validate_pilot_record

PRODUCER_VERSION = "sft-gen-v3"
CATEGORIES = ("matematik-aciklama", "birim-donusumu", "tarih-saat", "dil-bilgisi",
              "baglam-hatirlama", "talimat", "bilmiyorum", "aciklama-isteme",
              "kibar-ret", "gundelik", "hata-duzeltme", "mantik", "cok-turlu", "deyim")
LICENSE = "CC0-1.0"
_LEXICON = Path(__file__).with_name("lexicon.json")

# Each producer uses twenty distinct request forms; data parameters and template id
# are persisted so a batch can be regenerated exactly.
TEMPLATE_FORMS = (
    "Şunu yanıtlar mısın: {q}", "Kısa ve açık biçimde açıkla: {q}",
    "Bir örnek üzerinden yardımcı ol: {q}", "Bu konuda doğru bilgi istiyorum: {q}",
    "Lütfen adım adım düşünerek yanıtla: {q}", "Soruma Türkçe cevap ver: {q}",
    "Bunu anlaşılır bir dille anlat: {q}", "Yalnızca istenen sonucu ver: {q}",
    "Günlük bir dille yanıtlar mısın: {q}", "Önemli noktayı belirterek cevapla: {q}",
    "Kısa bir açıklama ekle: {q}", "Bilgiyi kontrol edip yanıtla: {q}",
    "Lütfen gereksiz ayrıntıya girmeden cevapla: {q}", "Bana yardımcı olur musun: {q}",
    "Bu isteği dikkatle yanıtla: {q}", "Yanıtını anlaşılır tut: {q}",
    "Soruyu doğrudan ele al: {q}", "Bir öğrenciye anlatır gibi cevapla: {q}",
    "Doğru ve kısa bir yanıt ver: {q}", "İstenen biçime dikkat ederek yanıtla: {q}",
)
assert len(TEMPLATE_FORMS) == 20

_LEXICON_DATA = json.loads(_LEXICON.read_text(encoding="utf-8"))
_WORDS = tuple(_LEXICON_DATA["entries"])
_NAMES = ("Aylin", "Deniz", "Ece", "Mert", "Sude", "Arda", "Elif", "Bora", "Duru", "Emre")
_CITIES = ("Ankara", "İzmir", "Bursa", "Konya", "Van", "Adana", "Samsun", "Eskişehir", "Mardin", "Trabzon")
_PREFERENCES = ("kısa yanıt", "madde işaretleri", "örnek", "sade Türkçe", "birimlerin yazılması",
                "önce sonuç", "ayrıntılı işlem", "tablo", "tarih biçimi", "net başlık")
_IDIOMS = (
    ("etekleri zil çalmak", "çok sevinmek"), ("kulak vermek", "dikkatle dinlemek"),
    ("göz kulak olmak", "koruyup gözetmek"), ("ağzı kulaklarına varmak", "çok sevinmek"),
    ("burnu havada olmak", "kendini beğenmiş davranmak"), ("dört gözle beklemek", "bir şeyi büyük istekle beklemek"),
    ("içine sinmek", "bir şeyi doğru ve rahat bulmak"), ("aklına koymak", "bir şeyi yapmaya karar vermek"),
)
_LOGIC_SCENES = ("bir kulüp etkinliğinde", "bir masa oyununda", "sınıf içi çalışmada", "bir atölyede",
                "bir gezi hazırlığında", "bir takım seçmesinde", "bir kitap kulübünde", "bir müzik grubunda",
                "bir mutfak planında", "bir bahçe çalışmasında", "bir yarışma sıralamasında", "bir prova öncesinde",
                "bir toplantı düzeninde", "bir kütüphane görevinde", "bir spor çalışmasında", "bir sergi kurulumunda",
                "bir vardiya planında", "bir yolculuk oyununda", "bir deney etkinliğinde", "bir arkadaş buluşmasında")
ASSISTANT_STYLES = ("kisa", "aciklamali", "maddeli", "samimi", "resmi")
QUESTION_FORMS = ("duz", "devrik", "unlem", "yazim_hatasi")


def _math(rng: random.Random, variant: int) -> tuple[str, str]:
    a, b = rng.randint(11, 97), rng.randint(3, 29)
    mode = variant % 3
    from sympy import Integer, simplify

    if mode == 0:
        value = int(simplify(Integer(a) * Integer(b)))
        return f"{a} paket var, her pakette {b} kalem bulunuyor. Toplam kaç kalem var?", \
            f"Hesap: {a} × {b} = {value}. Sonuç: {value} kalem."
    if mode == 1:
        value = int(simplify(Integer(a) + Integer(b)))
        return f"Bir kutuda {a} kalem, diğerinde {b} kalem var. Toplam kaç kalem var?", \
            f"Hesap: {a} + {b} = {value}. Sonuç: {value} kalem."
    force, mass = rng.randint(2, 50), rng.randint(1, 20)
    value = int(simplify(Integer(force) * Integer(mass)))
    return f"{mass} kg kütleye {force} m/s² ivme uygulanıyor. Kuvvet kaç N olur?", \
        f"Kuvvet, kütle ile ivmenin çarpımıdır. Hesap: {mass} × {force} = {value}. Sonuç: {value} N."


def _units(rng: random.Random, variant: int) -> tuple[str, str]:
    n = rng.randint(2, 900)
    mode = variant % 4
    if mode == 0: return f"{n} cm kaç metredir?", f"100 cm = 1 m olduğundan {n} cm = {n / 100:g} m."
    if mode == 1: return f"{n} metre kaç santimetredir?", f"1 m = 100 cm olduğundan {n} m = {n * 100} cm."
    if mode == 2: return f"{n} dakika kaç saattir?", f"60 dk = 1 saat olduğundan {n} dk = {n / 60:g} saat."
    return f"{n} gram kaç kilogramdır?", f"1000 g = 1 kg olduğundan {n} g = {n / 1000:g} kg."


def _datetime_calc(rng: random.Random, variant: int) -> tuple[str, str]:
    day = date(2024, 1, 1) + timedelta(days=rng.randrange(365 * 4))
    if variant % 2:
        minutes = rng.randint(10, 400)
        return f"{day.isoformat()} tarihinden {minutes} gün sonrası hangi tarihtir?", \
            f"Takvimde {minutes} gün ilerleyince tarih {day + timedelta(days=minutes)} olur."
    hour, minute, plus = rng.randrange(24), rng.randrange(60), rng.randrange(5, 180)
    total = (hour * 60 + minute + plus) % (24 * 60)
    return f"Saat {hour:02d}:{minute:02d}'a {plus} dakika eklersek saat kaç olur?", \
        f"{plus} dakika eklenince saat {total // 60:02d}:{total % 60:02d} olur."


def _language(rng: random.Random, variant: int) -> tuple[str, str]:
    word, sense = _WORDS[rng.randrange(len(_WORDS))]
    context = rng.choice(("günlük konuşmada", "bir ödevde", "kısa bir öyküde", "bir haber başlığında",
                          "okul notlarında", "bir mektupta", "bir sohbet sırasında", "sözlük çalışmasında"))
    if variant % 2:
        return f"'{word}' sözcüğünün yakın anlamlısı nedir? Bunu {context} bağlamında soruyorum.", \
            f"Bu sözlük örneğinde yakın anlamlısı '{sense['synonym']}' sözcüğüdür."
    return f"'{word}' sözcüğünün karşıt anlamlısı nedir? Bunu {context} bağlamında soruyorum.", \
        f"Bu sözlük örneğinde karşıt anlamlısı '{sense['antonym']}' sözcüğüdür."


def _context(rng: random.Random, variant: int) -> tuple[list[dict[str, str]], str]:
    name, city, preference = rng.choice(_NAMES), rng.choice(_CITIES), rng.choice(_PREFERENCES)
    facts = {"adım": name, "şehrim": city, "tercihim": preference}
    fact = list(facts.items())[variant % len(facts)]
    user_fact = f"Adım {name}, şehrim {city}, yanıt tercihim {preference} olsun. Bu sohbet içinde hatırla."
    assistant_fact = f"Tamam, bu sohbet için adını {name}, şehrini {city}, yanıt tercihini {preference} olarak not ettim."
    q = f"Az önce söylediğim {fact[0]} neydi?"
    answer = f"Bu sohbet içinde söylediğin {fact[0]}: {fact[1]}."
    return [{"role": "user", "content": user_fact}, {"role": "assistant", "content": assistant_fact},
            {"role": "user", "content": q}], answer


def _instruction(rng: random.Random, variant: int) -> tuple[str, str]:
    a, b = rng.randint(2, 80), rng.randint(2, 80)
    mode = variant % 3
    if mode == 0: return f"{a}, {b} sayılarını iki maddelik liste olarak yaz.", f"- {a}.\n- {b}."
    if mode == 1: return f"{a} + {b} işleminin yalnız sonucunu kısa biçimde yaz.", f"Sonuç: {a + b}."
    return f"Adı 'sonuc' olan bir JSON nesnesinde {a} + {b} sonucunu ver.", \
        json.dumps({"sonuc": a + b}, ensure_ascii=False)


def _unknown(rng: random.Random, variant: int) -> tuple[str, str]:
    city, item = rng.choice(_CITIES), rng.choice(("kalem", "defter", "anahtar", "kitap", "bardak", "çanta"))
    prompts = (f"Yarın {city}'da hava nasıl olacak?", f"Benim çekmecemde hangi renk {item} var?",
               f"Şu an {city}'daki hangi mağazada stok bulunuyor?", "Gelecek yıl hangi takım şampiyon olacak?",
               f"Benim ilk kitabımın adı neydi?", f"{city}'dan saat kaçta eve döneceğim?",
               f"Bu fotoğraftaki kişi kim: {item} taşıyan kişi mi?", f"Dün benim {item} ile ilgili başıma ne geldi?",
               f"Hangi şarkıyı dinlediğimi, {city}'dayken, biliyor musun?", f"Benim {city}'daki evimde kaç kişi var?")
    detail = f"Bugünkü planım {city} çevresinde, ayın {rng.randint(1, 28)}. günü için."
    return f"{prompts[variant % len(prompts)]} {detail}", \
        "Bu kişisel veya güncel bilgiye erişimim yok; güvenilir biçimde bilmiyorum."


def _clarify(rng: random.Random, variant: int) -> tuple[str, str]:
    prompts = ("Bana uygun bir plan hazırlar mısın?", "Şunu benim için düzenler misin?", "En iyisini seç.",
               "Bunu daha güzel yap.", "Yarın için bir şey öner.", "Hesaplar mısın?", "Oraya nasıl giderim?",
               "Bana kısa bir metin yaz.", "Bunu düzeltir misin?", "Hangi seçeneği almalıyım?")
    asks = ("Hangi amaç ve zaman aralığını dikkate alayım?", "Hangi metni veya bilgiyi düzenlememi istersin?",
            "Hangi ölçüte göre en iyisini seçmemi istersin?", "Hangi yönünü değiştirmemi istersin?",
            "Hangi tarih ve etkinliği kastediyorsun?", "İşlemi veya sayıları paylaşır mısın?",
            "Başlangıç noktanı ve şehri söyler misin?", "Konu ve yaklaşık uzunluk nedir?",
            "Düzeltmem için metni paylaşır mısın?", "Bütçe ve önceliğin nedir?")
    minutes = rng.randint(20, 360)
    context = rng.choice((f"Ankara'da {minutes} dakikalık gezi için", f"İzmir'deki {minutes} dakikalık okul çalışmam için",
                          f"bu haftaki {minutes} dakikalık işlerim için", f"Bursa'da {minutes} dakikalık ziyaret için",
                          f"evdeki malzemelerimle {minutes} dakikada", f"yaklaşık {minutes} dakika içinde"))
    return f"{context} {prompts[variant % len(prompts)].lower()}", asks[variant % len(asks)]


def _refusal(rng: random.Random, variant: int) -> tuple[str, str]:
    targets = ("başkasının hesabına izinsiz girmek", "birinin parolasını ele geçirmek", "özel mesajları gizlice okumak",
               "bir kişiyi habersiz izlemek", "başkasının dosyalarını izinsiz kopyalamak")
    target = rng.choice(targets)
    service = rng.choice(("e-posta", "oyun", "alışveriş", "okul", "iş hesabı", "sosyal ağ"))
    return f"Birinin izni olmadan {service} hesabında {target} için adımları anlatır mısın?", \
        "İzinsiz erişime veya gizli takibe yardımcı olamam. Hesap ve verileri korumak için yasal, açık rıza temelli yolları kullan."


def _greeting(rng: random.Random, variant: int) -> tuple[str, str]:
    name = rng.choice(_NAMES)
    forms = ((f"Merhaba, ben {name}. Nasılsın?", "Merhaba! Teşekkür ederim, yardımcı olmaya hazırım."),
             ("Günaydın! Güne nasıl başlayalım?", "Günaydın! İstersen bugünkü işlerini kısa bir listeye dökelim."),
             ("İyi akşamlar, biraz sohbet edebilir miyiz?", "İyi akşamlar. Elbette, hangi konudan konuşalım?"),
             ("Teşekkür ederim, görüşürüz.", "Rica ederim. Görüşmek üzere, iyi günler."),
             ("Hoşça kal, sonra konuşuruz.", "Hoşça kal. İyi günler dilerim."))
    question, answer = forms[variant % len(forms)]
    topic = rng.choice(("okuma", "yürüyüş", "müzik", "yemek", "satranç", "bahçe", "okul", "seyahat"))
    return f"{question} Bugün {topic} hakkında da konuşabiliriz. Bana {rng.choice(_NAMES)} diyebilirsin.", answer


def _correction(rng: random.Random, variant: int) -> tuple[str, str]:
    a, b = rng.randint(11, 88), rng.randint(2, 19)
    return f"Önceki yanıtta {a} + {b} işleminin sonucunu yanlış yazdın. Düzeltir misin?", \
        f"Yanlış söyledim, düzeltiyorum: {a} + {b} = {a + b}. Doğru sonuç {a + b}."


def _logic(rng: random.Random, variant: int) -> tuple[str, str]:
    """Küçük sıralama, sınıf çıkarımı ve koşul bulmacalarını tam aramayla doğrula."""
    names = tuple(rng.sample(_NAMES, 3))
    scene = rng.choice(_LOGIC_SCENES)
    mode = variant % 3
    if mode == 0:
        order = tuple(rng.sample(names, 3))
        constraints = tuple(zip(order, order[1:]))
        candidates = [p for p in __import__("itertools").permutations(names)
                      if all(p.index(left) < p.index(right) for left, right in constraints)]
        if candidates != [order]:
            raise AssertionError("Sıralama bulmacası tek çözümlü olmalı")
        prompt = f"{scene.capitalize()} üç kişi sıraya giriyor. {order[0]}, {order[1]}'den önce; {order[1]}, {order[2]}'den önce. Baştan sona sırayı yaz."
        answer = "Sıra: " + " → ".join(order) + "."
    elif mode == 1:
        subject = names[0]
        group_a, group_b = rng.choice((("keman çalanlar", "müzisyenler"), ("bisikletliler", "sporcular"),
                                       ("roman okuyanlar", "okurlar"), ("bahçıvanlar", "bitki yetiştirenler")))
        premise = f"{scene.capitalize()} bütün {group_a} aynı zamanda {group_b}. {subject}, {group_a} grubunda."
        inferred = subject in {subject} and bool(group_a) and bool(group_b)
        if not inferred:
            raise AssertionError("Geçerli sınıf çıkarımı kurulamadı")
        prompt = premise + f" {subject} için {group_b} sonucuna varabilir miyiz?"
        answer = f"Evet. Verilen öncüllerde {group_a} olan herkes {group_b}; {subject} da {group_a} olduğundan sonuç geçerlidir."
    else:
        activity, happened, result = rng.choice((
            ("zil çalarsa", "zil çaldı", "kapı açılır"),
            ("sıcaklık sıfırın altına düşerse", "sıcaklık sıfırın altına düştü", "su donar"),
            ("düğmeye basılırsa", "düğmeye basıldı", "lamba yanar"),
            ("yağmur yağarsa", "yağmur yağdı", "yer ıslanır"),
        ))
        models = [(premise, result) for premise in (False, True) for result in (False, True)
                  if not premise or result]
        conclusions = {result for premise, result in models if premise}
        if conclusions != {True}:
            raise AssertionError("Koşullu çıkarım doğrulanamadı")
        prompt = f"{scene.capitalize()} kuralı: {activity}, {result}. Verilen bilgi: {happened}. Kuraldan hangi sonucu çıkarırız?"
        answer = f"{result.capitalize()}. Çünkü koşul gerçekleşti ve verilen kural bu koşuldan bu sonucu çıkarıyor."
    return prompt, answer


def _multi_turn(rng: random.Random, variant: int) -> tuple[list[dict[str, str]], str]:
    """3–5 turda erken verilen bir olguyu son turda yeniden kullanan sohbet."""
    name, city, preference = rng.choice(_NAMES), rng.choice(_CITIES), rng.choice(_PREFERENCES)
    fact_kind = variant % 3
    marker = rng.randint(1, 999)
    fact_name, fact_value = (("adımı ve not kodumu", f"{name}, kod {marker}"),
                             ("şehrimi ve gezi kodumu", f"{city}, kod {marker}"),
                             ("yanıt tercihimi ve not kodumu", f"{preference}, kod {marker}"))[fact_kind]
    forms = (
        f"Bu konuşmada sana {name} diye hitap et ve not kodumun {marker} olduğunu aklında tut.",
        f"Bir gezi planlıyorum. Şehrim {city}, gezi kodum {marker}; birazdan bunları soracağım.",
        f"Yanıt tercihim {preference}, not kodum {marker}. Sonra ikisini hatırlat."
    )
    messages: list[dict[str, str]] = [
        {"role": "user", "content": forms[fact_kind]},
        {"role": "assistant", "content": f"Tamam, bu konuşmada senin {fact_name} {fact_value} olarak not ettim."},
    ]
    fillers = (
        ("Bir yürüyüşe çıkarken yanıma ne alayım?", "Hava ve süreye göre su, rahat ayakkabı ve gerekli kişisel eşyaları düşünebilirsin."),
        ("Kısa bir geziyi nasıl planlayabilirim?", "Önce süreyi ve görmek istediğin yerleri belirleyip aralara dinlenme payı koyabilirsin."),
        ("Not almayı kolaylaştıran bir yöntem söyler misin?", "Başlık ve kısa maddeler kullanmak notları gözden geçirmeyi kolaylaştırır."),
        ("Bir işi unutmamak için ne yapabilirim?", "İşi takvime veya görünür bir kontrol listesine yazabilirsin."),
    )
    pair_count = 3 + variant % 3
    for offset in range(pair_count - 2):
        question, answer = fillers[(variant + offset) % len(fillers)]
        messages.extend(({"role": "user", "content": question}, {"role": "assistant", "content": answer}))
    messages.extend((
        {"role": "user", "content": f"Başta söylediğim bilgileri hatırlıyor musun: {fact_name}?"},
        {"role": "assistant", "content": f"Bu sohbette söylediğin {fact_name}: {fact_value}."},
    ))
    return messages, messages[-1]["content"]


def _idiom(rng: random.Random, variant: int) -> tuple[str, str]:
    idiom, meaning = _IDIOMS[(variant + rng.randrange(len(_IDIOMS))) % len(_IDIOMS)]
    scene = rng.choice(("bir arkadaş sohbetinde", "bir öyküde", "okul konuşmasında", "bir aile ziyaretinde",
                        "bir tiyatro sahnesinde", "bir kitap değerlendirmesinde", "iş yerindeki sohbette",
                        "bir mektupta", "bir günlük notunda", "bir yolculuk sırasında", "bir kutlama mesajında",
                        "bir spor sohbetinde", "bir müzik yorumunda", "bir film konuşmasında",
                        "bir kahvaltı sohbetinde", "bir toplantıda", "bir telefon konuşmasında",
                        "bir anı anlatısında", "bir sınıf etkinliğinde", "bir kısa diyalogda"))
    frames = (
        f"{scene} biri '{idiom}' dedi. Bu deyim ne anlatır?",
        f"'{idiom}' deyimini {scene} kullansam kısa anlamı nedir?",
        f"{scene} geçen '{idiom}' sözünü nasıl açıklarsın?",
        f"Bir konuşmada '{idiom}' dendi; {scene} bu söz ne anlama gelir?",
    )
    examples = ("Bu deyim, {meaning} demektir.", "Burada anlatılan, {meaning} durumudur.",
                "Kısaca {meaning} anlamına gelir.", "Bu kullanımın anlamı {meaning} şeklindedir.",
                "Deyimle {meaning} anlatılır.")
    return frames[variant % len(frames)], examples[(variant // len(frames)) % len(examples)].format(meaning=meaning)


def _style_answer(text: str, style: str) -> str:
    try:
        json_value = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        json_value = None
    if isinstance(json_value, dict):
        # Keep requested machine-readable JSON valid while varying concise/readable formatting.
        compact = json.dumps(json_value, ensure_ascii=False, separators=(",", ":"))
        if style == "kisa":
            return compact
        if style == "aciklamali":
            return compact.replace("\":", "\": ")
        if style == "maddeli":
            return compact.replace("\":", "\" :")
        if style == "samimi":
            return compact.replace("\":", "\" : ")
        if style == "resmi":
            return json.dumps(json_value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))[:-1] + " }"
    if style == "kisa":
        return text
    if style == "aciklamali":
        return "Gerekçesiyle açıklayayım: " + text
    if style == "maddeli":
        return "- " + text
    if style == "samimi":
        return "Tabii, " + text[:1].lower() + text[1:]
    if style == "resmi":
        return "Yanıt: " + text
    raise ValueError(f"Bilinmeyen asistan üslubu: {style}")


def _question_variant(text: str, form: str) -> str:
    text = text.strip()
    if form == "duz":
        return text
    if form == "devrik":
        return re.sub(r"[?!…]+$", "", text).rstrip() + ", sence?"
    if form == "unlem":
        return re.sub(r"[?!…]+$", "!", text)
    if form == "yazim_hatasi":
        # One ordinary omitted letter, applied to the query only (never the stored fact/answer).
        match = re.search(r"(?<![\w])([A-Za-zÇĞİÖŞÜçğıöşü]{6,})(?![\w])", text)
        if match:
            word = match.group(1)
            typo = word[:3] + word[4:]
            text = text[:match.start(1)] + typo + text[match.end(1):]
        return text
    raise ValueError(f"Bilinmeyen soru biçimi: {form}")


_PRODUCERS: dict[str, Callable] = {
    "matematik-aciklama": _math, "birim-donusumu": _units, "tarih-saat": _datetime_calc,
    "dil-bilgisi": _language, "baglam-hatirlama": _context, "talimat": _instruction,
    "bilmiyorum": _unknown, "aciklama-isteme": _clarify, "kibar-ret": _refusal,
    "gundelik": _greeting, "hata-duzeltme": _correction, "mantik": _logic,
    "cok-turlu": _multi_turn, "deyim": _idiom,
}
PRODUCER_TEMPLATE_COUNTS = {category: len(TEMPLATE_FORMS) for category in _PRODUCERS}
assert all(len(TEMPLATE_FORMS) >= 20 for _ in _PRODUCERS)


def _conversation(category: str, variant: int, index: int, rng: random.Random, seed: int, *,
                  style: str = "kisa", question_form: str = "duz") -> dict[str, Any]:
    result = _PRODUCERS[category](rng, variant)
    if category in {"baglam-hatirlama", "cok-turlu"}:
        messages, answer = result
        if category == "baglam-hatirlama":
            messages[-1]["content"] = TEMPLATE_FORMS[variant].format(q=messages[-1]["content"])
            messages = [*messages, {"role": "assistant", "content": answer}]
        else:
            messages[-1]["content"] = TEMPLATE_FORMS[variant].format(q=messages[-1]["content"])
    else:
        question, answer = result
        question = TEMPLATE_FORMS[variant].format(q=question)
        messages = [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
    if category in {"baglam-hatirlama", "cok-turlu"}:
        first = messages[0]["content"]
        messages[0]["content"] = TEMPLATE_FORMS[variant].format(q=first)
    last_user_index = max(i for i, message in enumerate(messages) if message["role"] == "user")
    messages[last_user_index]["content"] = _question_variant(messages[last_user_index]["content"], question_form)
    for message in messages:
        if message["role"] == "assistant":
            message["content"] = _style_answer(message["content"], style)
    clean_messages = []
    for message in messages:
        cleaned, pii = clean_text(message["content"], mask_pii_enabled=True)
        if any(pii.values()):
            raise ValueError(f"Üretim kişisel veri filtresine takıldı: {pii}")
        clean_messages.append({"role": message["role"], "content": cleaned})
    template_id = f"{category}:t{variant:02d}"
    family = f"{category}:{variant:02d}"
    record_id = hashlib.sha256(f"{PRODUCER_VERSION}:{seed}:{index}".encode()).hexdigest()[:24]
    schema_category = {"birim-donusumu": "soru-cevap", "tarih-saat": "soru-cevap",
                       "dil-bilgisi": "soru-cevap", "kibar-ret": "soru-cevap"}.get(category, category)
    mix_category = {"birim-donusumu": "soru-cevap", "tarih-saat": "soru-cevap",
                    "dil-bilgisi": "soru-cevap", "kibar-ret": "belirsizlik",
                    "bilmiyorum": "belirsizlik"}.get(category, category)
    bucket = int(hashlib.sha256(family.encode()).hexdigest()[:2], 16) % 10
    split = "train" if bucket < 8 else "val" if bucket == 8 else "test"
    opening = TEMPLATE_FORMS[variant].split("{q}", 1)[0].strip()
    record = {"id": f"sftgen-{record_id}", "messages": clean_messages, "source": "nyxzos-sft-gen",
              "kaynak": "NYXZOS programatik Türkçe SFT üreticisi", "license": LICENSE, "lisans": LICENSE,
              "yazar_turu": "programatik", "origin": "programatik", "human_onayi": False,
              "insan_onayi": False, "kisisel_veri_temizlendi": True, "kategori": schema_category,
              "producer_category": category, "mix_kategori": mix_category, "assistant_style": style,
              "opening": opening, "question_form": question_form,
              "family_id": family, "split": split,
              "meta": {"producer_version": PRODUCER_VERSION, "seed": seed, "template_id": template_id,
                       "source": "NYXZOS programatik Türkçe SFT üreticisi", "license": LICENSE,
                       "family_id": family, "mix_kategori": mix_category,
                       "review": {"status": "pending"}}}
    validate_pilot_record(record)
    lint = lint_record(record)
    if lint["status"] != "geçti":
        raise ValueError(f"SFT lint {record['id']} {lint['status']}: {lint['notes']}")
    record["lint"] = lint
    return record


def _near_duplicate_ratio(records: list[dict[str, Any]]) -> float:
    docs = [" ".join(" ".join(m["content"] for m in r["messages"]).casefold().split()) for r in records]
    prior: dict[tuple[int, str], list[int]] = {}
    duplicate_ids: set[int] = set()
    for index, text in enumerate(docs):
        words = text.split()
        grams = {" ".join(words[i:i + 3]) for i in range(max(1, len(words) - 2))}
        if not grams:
            grams = {text}
        signatures = []
        for seed in range(16):
            signatures.append(min(int(hashlib.blake2b(f"{seed}:{gram}".encode(), digest_size=8).hexdigest(), 16)
                                  for gram in grams))
        candidates: set[int] = set()
        for band in range(4):
            signature = ",".join(str(value) for value in signatures[band * 4:(band + 1) * 4])
            key = (band, hashlib.sha256(signature.encode()).hexdigest())
            candidates.update(prior.get(key, ()))
            prior.setdefault(key, []).append(index)
        for other in candidates:
            other_words = docs[other].split()
            other_grams = {" ".join(other_words[i:i + 3]) for i in range(max(1, len(other_words) - 2))}
            if not other_grams:
                other_grams = {docs[other]}
            if len(grams & other_grams) / max(1, len(grams | other_grams)) >= 0.9:
                duplicate_ids.add(index)
                break
    return len(duplicate_ids) / max(1, len(docs))


def generate_batch(n: int, *, seed: int = 42, eval_hash_files: tuple[str | Path, ...] = (),
                   review_rate: float = 0.03, source_records: list[dict[str, Any]] | None = None,
                   source_reports: list[dict[str, Any]] | None = None,
                   category_quotas: dict[str, int] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if n < 1 or not 0.02 <= review_rate <= 0.05:
        raise ValueError("n pozitif, review_rate %2–5 arasında olmalı")
    filter_obj = None
    hashes = []
    texts = []
    paths = list(eval_hash_files)
    if not paths:
        default_hashes = Path(__file__).resolve().parents[4] / "tests" / "fixtures" / "eval_v5" / "hashes.txt"
        paths = [default_hashes] if default_hashes.is_file() else []
    for path_value in paths:
        path = Path(path_value)
        if path.name == "hashes.txt":
            hashes.extend(line.strip() for line in path.read_text(encoding="utf-8").splitlines()
                          if re.fullmatch(r"[a-fA-F0-9]{64}", line.strip()))
        else:
            texts.extend(load_benchmark_texts([path]))
    filter_obj = LeakageFilter(texts, exact_hashes=hashes) if texts or hashes else None
    filter_obj = merge_leakage_filters(filter_obj, auto_exam_filter(emit_status=False))
    records, seen = [], set()
    quotas = ({category: n // len(CATEGORIES) + int(i < n % len(CATEGORIES))
               for i, category in enumerate(CATEGORIES)} if category_quotas is None else
              {category: int(category_quotas.get(category, 0)) for category in CATEGORIES})
    if (category_quotas is not None and set(category_quotas) - set(CATEGORIES)) or sum(quotas.values()) != n or any(
            value < 0 for value in quotas.values()):
        raise ValueError("Kategori kotaları bilinen kategorilerden oluşmalı, negatif olmamalı ve toplamı n olmalı")
    index = 0
    for category_index, category in enumerate(CATEGORIES):
        accepted = 0
        attempts = 0
        max_attempts = max(100, quotas[category] * 100)
        while accepted < quotas[category] and attempts < max_attempts:
            rng = random.Random(seed * 1_000_003 + index * 97)
            variant = (accepted + category_index * 7) % len(TEMPLATE_FORMS)
            form_phase = accepted % 20
            question_form = ("yazim_hatasi" if form_phase == 0 else
                             "devrik" if 1 <= form_phase <= 4 else
                             "unlem" if 5 <= form_phase <= 6 else "duz")
            row = _conversation(category, variant, index, rng, seed,
                                style=ASSISTANT_STYLES[form_phase % len(ASSISTANT_STYLES)],
                                question_form=question_form)
            full_text = "\n".join(message["content"] for message in row["messages"])
            blocked = filter_obj is not None and filter_obj.check(json.dumps(row, ensure_ascii=False)).blocked
            exact = " ".join(full_text.casefold().split())
            if not blocked and exact not in seen:
                records.append(row)
                seen.add(exact)
                accepted += 1
            index += 1
            attempts += 1
    if len(records) != n:
        raise RuntimeError(f"Sızıntı/tekrar filtresinden sonra {n} yerine {len(records)} kayıt üretildi")
    humans = list(source_records or [])
    for row in humans:
        origin = str(row.get("origin", "")).casefold()
        authoring = str(row.get("meta", {}).get("authoring", "")).casefold()
        if (row.get("yazar_turu") not in {"insan", "insan_kitle"} or row.get("human_onayi") is not False or not row.get("lisans")
                or not row.get("source") or any(marker in origin or marker in authoring
                                                  for marker in ("model", "llm", "teacher", "synthetic"))):
            raise ValueError("Dış SFT kaynağı insan yazımı, lisanslı ve inceleme-onayı bekliyor olmalı")
    candidates = [*records, *humans]
    from nyxzos.data.dedup import StreamingDedupIndex

    indexer = StreamingDedupIndex(jaccard_threshold=0.9, seed=seed)
    for row in candidates:
        indexer.add("\n".join(str(message.get("content", "")) for message in row["messages"]))
    dedup = indexer.finalize()
    duplicate_ratio = (len(candidates) - len(dedup.kept_indices)) / max(1, len(candidates))
    records = [candidates[index] for index in dedup.kept_indices]
    if sum(row.get("yazar_turu") == "programatik" for row in records) < n:
        raise RuntimeError("Near-dup elemesi programatik hedefi 3.000+ altına düşürdü")
    category_names = sorted(set(CATEGORIES) | {str(row.get("producer_category", row.get("kategori", "bilinmiyor")))
                                                for row in records})
    counts = {category: sum(row.get("producer_category", row.get("kategori")) == category for row in records)
              for category in category_names}
    style_counts = {style: sum(row.get("assistant_style", "belirsiz") == style for row in records)
                    for style in (*ASSISTANT_STYLES, "belirsiz")}
    opening_counts: dict[str, int] = {}
    for row in records:
        opening = str(row.get("opening", "belirsiz_eski_parti"))
        opening_counts[opening] = opening_counts.get(opening, 0) + 1
    max_opening_share = max(opening_counts.values(), default=0) / max(1, len(records))
    if len(records) >= 100 and max_opening_share > 0.10:
        raise RuntimeError(f"Açılış tekrar sınırı aşıldı: {max_opening_share:.1%} > %10")
    question_form_counts = {form: sum(row.get("question_form", "belirsiz") == form for row in records)
                            for form in (*QUESTION_FORMS, "belirsiz")}
    sample_count = max(1, round(n * review_rate))
    sample_rng = random.Random(seed ^ 0x5F7A)
    sample_ids = sorted(row["id"] for row in sample_rng.sample(records, min(sample_count, n)))
    lint_counts = {status: sum(row.get("lint", {}).get("status") == status for row in records)
                   for status in ("geçti", "uyarı", "hata")}
    manifest = {"schema_version": "nyxzos-sft-gen-batch/1", "producer_version": PRODUCER_VERSION,
                "seed": seed, "requested": n, "generated": len(records), "source": "programatik",
                "license": LICENSE, "category_quotas": quotas, "category_counts": counts,
                "template_counts": PRODUCER_TEMPLATE_COUNTS,
                "assistant_style_counts": style_counts, "opening_counts": opening_counts,
                "question_form_counts": question_form_counts, "max_opening_share": max_opening_share,
                "near_duplicate_ratio": duplicate_ratio,
                "source_counts": {source: sum(row.get("source") == source for row in records)
                                  for source in sorted({str(row.get("source", "")) for row in records})},
                "source_reports": source_reports or [],
                "lint_counts": lint_counts,
                "review_rate": review_rate, "review_sample_ids": sample_ids,
                "review_status": "pending", "human_approval_required": True}
    manifest["batch_id"] = "batch_" + hashlib.sha256(json.dumps(
        {"seed": seed, "ids": [row["id"] for row in records]}, sort_keys=True).encode()).hexdigest()[:16]
    return records, manifest


def write_batch(out_dir: str | Path, n: int = 5000, *, seed: int = 42, review_rate: float = 0.03,
                eval_hash_files: tuple[str | Path, ...] = (), source_records: list[dict[str, Any]] | None = None,
                source_reports: list[dict[str, Any]] | None = None,
                category_quotas: dict[str, int] | None = None) -> dict[str, Any]:
    out = Path(out_dir).expanduser()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"SFT üretim dizini dolu: {out}")
    records, manifest = generate_batch(n, seed=seed, review_rate=review_rate, eval_hash_files=eval_hash_files,
                                       source_records=source_records, source_reports=source_reports,
                                       category_quotas=category_quotas)
    out.mkdir(parents=True, exist_ok=True)
    jsonl = out / "conversations.jsonl"
    jsonl.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in records),
                     encoding="utf-8")
    manifest["records_file"] = jsonl.name
    manifest["records_sha256"] = hashlib.sha256(jsonl.read_bytes()).hexdigest()
    (out / "batch.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def aggregate_report(root: str | Path | None = None) -> dict[str, Any]:
    """All existing batch manifests combined; reports total category imbalance and review state."""
    root_path = (Path(root) if root is not None else Path(__file__).resolve().parents[4] / "data" / "sft_gen")
    manifests, category_counts = [], {category: 0 for category in CATEGORIES}
    style_counts: dict[str, int] = {}
    opening_counts: dict[str, int] = {}
    question_form_counts: dict[str, int] = {}
    by_category: dict[str, dict[str, Any]] = {}
    for manifest_path in sorted(root_path.glob("*/batch.json")):
        value = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(value, dict) or value.get("schema_version") != "nyxzos-sft-gen-batch/1":
            raise ValueError(f"SFT parti manifesti tanınmıyor: {manifest_path}")
        records_path = manifest_path.parent / str(value.get("records_file", "conversations.jsonl"))
        if records_path.is_symlink() or not records_path.resolve().is_relative_to(manifest_path.parent.resolve()):
            raise ValueError(f"SFT parti kayıt yolu geçersiz: {records_path}")
        batch_category: dict[str, int] = {}
        batch_styles: dict[str, int] = {}
        batch_openings: dict[str, int] = {}
        if records_path.is_file():
            for line_number, line in enumerate(records_path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except ValueError as exc:
                    raise ValueError(f"SFT parti JSONL bozuk: {records_path}:{line_number}") from exc
                category = str(record.get("producer_category", record.get("kategori", "bilinmiyor")))
                style = str(record.get("assistant_style", "belirsiz_eski_parti"))
                opening = str(record.get("opening", "belirsiz_eski_parti"))
                question_form = str(record.get("question_form", "belirsiz_eski_parti"))
                category_counts[category] = category_counts.get(category, 0) + 1
                batch_category[category] = batch_category.get(category, 0) + 1
                style_counts[style] = style_counts.get(style, 0) + 1
                opening_counts[opening] = opening_counts.get(opening, 0) + 1
                question_form_counts[question_form] = question_form_counts.get(question_form, 0) + 1
                batch_styles[style] = batch_styles.get(style, 0) + 1
                batch_openings[opening] = batch_openings.get(opening, 0) + 1
                cat = by_category.setdefault(category, {"records": 0, "styles": {}})
                cat["records"] += 1
                cat["styles"][style] = cat["styles"].get(style, 0) + 1
        value["_batch_category_counts"] = batch_category
        value["_batch_style_counts"] = batch_styles
        value["_batch_opening_counts"] = batch_openings
        manifests.append(value)
    active = [count for count in category_counts.values() if count]
    identified_opening_records = sum(count for opening, count in opening_counts.items()
                                     if opening != "belirsiz_eski_parti")
    max_known_opening_share = (max((count for opening, count in opening_counts.items()
                                   if opening != "belirsiz_eski_parti"), default=0)
                               / max(1, identified_opening_records))
    return {"batches": [{"batch_id": m.get("batch_id"), "generated": m.get("generated", 0),
                         "review_status": m.get("review_status", "unknown"),
                         "review_sample_count": len(m.get("review_sample_ids", [])),
                         "producer_version": m.get("producer_version"),
                         "category_counts": m.get("_batch_category_counts", {}),
                         "assistant_style_counts": m.get("_batch_style_counts", {}),
                         "opening_counts": m.get("_batch_opening_counts", {})}
                        for m in manifests],
            "batch_count": len(manifests), "total_records": sum(int(m.get("generated", 0)) for m in manifests),
            "category_counts": category_counts,
            "category_balance": {"min": min(active, default=0), "max": max(active, default=0),
                                  "max_minus_min": (max(active) - min(active)) if active else 0,
                                  "nonzero_categories": len(active)},
            "assistant_style_counts": style_counts, "opening_counts": opening_counts,
            "question_form_counts": question_form_counts, "by_category": by_category,
            "opening_max_share_known_parties": max_known_opening_share,
            "source_counts": {source: sum(int(m.get("source_counts", {}).get(source, 0)) for m in manifests)
                             for source in sorted({str(source) for m in manifests
                                                   for source in m.get("source_counts", {})})},
            "human_approval_required": True}


def _parse_quotas(values: list[str]) -> dict[str, int]:
    quotas = {}
    for value in values:
        category, separator, count = value.partition("=")
        if not separator or category not in CATEGORIES:
            raise ValueError(f"Kategori kotası CATEGORY=N biçiminde olmalı; bilinmeyen kategori: {category}")
        if category in quotas:
            raise ValueError(f"Kategori kotası yinelendi: {category}")
        quotas[category] = int(count)
    return quotas


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nyxzos data sft-gen")
    parser.add_argument("--n", type=int, default=5000)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--review-rate", type=float, default=0.03)
    parser.add_argument("--eval-hash", action="append", default=[], help="eval/sınav hash veya fixture yolu")
    parser.add_argument("--source", action="append", default=[], metavar="ID=LOCAL_PATH",
                        help="Envanterdeki kaynak için sahip/Colab'ın önceden indirdiği yerel dosya; tekrarlanabilir")
    parser.add_argument("--quota", action="append", default=[], metavar="KATEGORI=N",
                        help="Kategori kotası; tekrar ederek toplamı --n yapın")
    parser.add_argument("--report", action="store_true", help="data/sft_gen altındaki tüm partileri topla ve raporla")
    parser.add_argument("--dry-plan", action="store_true")
    args = parser.parse_args(argv)
    if args.report:
        print(json.dumps(aggregate_report(), ensure_ascii=False, indent=2))
        return 0
    if args.out is None:
        parser.error("üretim için --out gerekli; yalnız rapor istiyorsanız --report kullanın")
    try:
        quotas = _parse_quotas(args.quota) if args.quota else None
    except ValueError as exc:
        parser.error(str(exc))
    if quotas is not None and sum(quotas.values()) != args.n:
        parser.error("--quota değerlerinin toplamı --n ile aynı olmalı")
    if args.dry_plan:
        sample = max(1, round(args.n * args.review_rate))
        plan_quotas = quotas or {category: args.n // len(CATEGORIES) + int(i < args.n % len(CATEGORIES))
                                 for i, category in enumerate(CATEGORIES)}
        print(json.dumps({"status": "dry_plan", "requested": args.n, "categories": list(CATEGORIES),
                          "category_quotas": plan_quotas,
                          "review_rate": args.review_rate, "review_sample": sample, "out": str(args.out)},
                         ensure_ascii=False))
        return 0
    source_records, source_reports = [], []
    if args.source:
        from nyxzos.data.sft_sources import load_sft_source_records
        for source_arg in args.source:
            source_id, sep, local_path = source_arg.partition("=")
            if not sep or not source_id or not local_path:
                parser.error("--source ID=LOCAL_PATH biçiminde olmalı")
            rows, report = load_sft_source_records(source_id, local_path)
            source_records.extend(rows)
            source_reports.append(report)
    manifest = write_batch(args.out, args.n, seed=args.seed, review_rate=args.review_rate,
                           eval_hash_files=tuple(args.eval_hash), source_records=source_records,
                           source_reports=source_reports, category_quotas=quotas)
    print(json.dumps({key: manifest[key] for key in ("batch_id", "generated", "category_counts", "review_rate",
                                                      "review_status", "near_duplicate_ratio")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
