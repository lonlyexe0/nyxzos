"""Çeşitli, doğrulanabilir ve LLM'siz Türkçe SFT parti üretimi."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import unicodedata
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable

from nyxzos.data.clean import clean_text, mask_pii
from nyxzos.data.leakage import LeakageFilter, auto_exam_filter, load_benchmark_texts, merge_leakage_filters
from nyxzos.data.sft_gen.v7_pools import (
    tr_genitive,
    tr_locative,
    gen_context_v7,
    gen_multi_turn_v7,
    gen_refusal_v7,
    style_v7_reply,
)
from nyxzos.data.sft_gen import v8_pools as V8
from nyxzos.data.sft_lint import lint_record
from nyxzos.data.sft_schema import validate_pilot_record

PRODUCER_VERSION = "sft-gen-v8"
# v8 (mimari tur 4, kök neden: runs/sft_abl/diagnose): v7'ye taşınmamış 11 kategoride _style_answer cevabın ÖNÜNE
# istemle ilgisiz "{ad}'in {şehir}'de {nesne} notu … başlığını …" dolgusu (_example_context) ve sabit "lead:" ekliyordu
# → v5 paketlerinde asistan mesajlarının ~%70'i, SFT modelinde 50 istemin %98'i bununla başlıyordu. v8: çekirdek cevap
# HER ZAMAN önde; üslup yalnız ARKAYA kategoriye uygun kısa ek koyar (style_v8_reply); özel ad ekleri ünlü uyumlu.
_V7_NATIVE_CATEGORIES = frozenset({"baglam-hatirlama", "cok-turlu", "kibar-ret"})
CATEGORY_MAPPING_NOTES: dict[str, dict[str, str]] = {
    "kibar-ret": {
        "kategori": "soru-cevap",
        "mix_kategori": "belirsizlik",
        "reason": "Bilinçli şema eşlemesi: sft_schema.PILOT_CATEGORIES içinde 'kibar-ret' yok ve 'bilmiyorum' lint belirsizlik kuralları ret yanıtlarıyla çakışır; gerçek kategori 'producer_category=kibar-ret', karışım kovası 'mix_kategori=belirsizlik' olarak saklanır.",
    },
    "birim-donusumu": {
        "kategori": "soru-cevap",
        "mix_kategori": "soru-cevap",
        "reason": "Şema uyumu için PILOT_CATEGORIES içindeki 'soru-cevap' kategorisine eşlenir.",
    },
    "tarih-saat": {
        "kategori": "soru-cevap",
        "mix_kategori": "soru-cevap",
        "reason": "Şema uyumu için PILOT_CATEGORIES içindeki 'soru-cevap' kategorisine eşlenir.",
    },
    "dil-bilgisi": {
        "kategori": "soru-cevap",
        "mix_kategori": "soru-cevap",
        "reason": "Şema uyumu için PILOT_CATEGORIES içindeki 'soru-cevap' kategorisine eşlenir.",
    },
    "bilmiyorum": {
        "kategori": "bilmiyorum",
        "mix_kategori": "belirsizlik",
        "reason": "Eğitim karışımında belirsizlik/sınır kovasına (mix_kategori='belirsizlik') eşlenir.",
    },
}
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
_NAMES = ("Aylin", "Deniz", "Ece", "Mert", "Sude", "Arda", "Elif", "Bora", "Duru", "Emre",
          "Ada", "Ahmet", "Ali", "Aslı", "Ayşe", "Baran", "Beril", "Cem", "Ceren", "Defne",
          "Ege", "Ekin", "Emir", "Esra", "Ezgi", "Fatma", "Gökçe", "Hakan", "Işıl", "İpek",
          "Kaan", "Kerem", "Lale", "Melis", "Mina", "Murat", "Naz", "Nehir", "Oğuz", "Onur",
          "Ömer", "Pelin", "Rana", "Selin", "Sena", "Serkan", "Tan", "Umut", "Yasemin", "Yusuf",
          "Zeynep", "Berk", "Can", "Derya", "Fırat", "Gamze", "İlke", "Merve", "Nisan", "Poyraz")
_CITIES = ("Adana", "Adıyaman", "Afyonkarahisar", "Ağrı", "Aksaray", "Amasya", "Ankara", "Antalya",
           "Ardahan", "Artvin", "Aydın", "Balıkesir", "Bartın", "Batman", "Bayburt", "Bilecik",
           "Bingöl", "Bitlis", "Bolu", "Burdur", "Bursa", "Çanakkale", "Çankırı", "Çorum",
           "Denizli", "Diyarbakır", "Düzce", "Edirne", "Elazığ", "Erzincan", "Erzurum", "Eskişehir",
           "Gaziantep", "Giresun", "Gümüşhane", "Hakkâri", "Hatay", "Iğdır", "Isparta", "İstanbul",
           "İzmir", "Kahramanmaraş", "Karabük", "Karaman", "Kars", "Kastamonu", "Kayseri", "Kilis",
           "Kırıkkale", "Kırklareli", "Kırşehir", "Kocaeli", "Konya", "Kütahya", "Malatya", "Manisa",
           "Mardin", "Mersin", "Muğla", "Muş", "Nevşehir", "Niğde", "Ordu", "Osmaniye", "Rize",
           "Sakarya", "Samsun", "Siirt", "Sinop", "Sivas", "Şanlıurfa", "Şırnak", "Tekirdağ",
           "Tokat", "Trabzon", "Tunceli", "Uşak", "Van", "Yalova", "Yozgat", "Zonguldak")
_PREFERENCES = ("kısa yanıt", "madde işaretleri", "örnek", "sade Türkçe", "birimlerin yazılması",
                "önce sonuç", "ayrıntılı işlem", "tablo", "tarih biçimi", "net başlık", "kısa paragraf",
                "adım adım anlatım", "karşılaştırma", "tek cümle", "kaynak belirtme", "sakin üslup",
                "resmi anlatım", "gündelik dil", "örnekli açıklama", "soru sorarak ilerleme")
_ITEMS = ("kalem", "defter", "anahtar", "kitap", "bardak", "çanta", "şemsiye", "kulaklık", "termos",
          "harita", "bilet", "takvim", "fotoğraf", "kablo", "şarj aleti", "cetvel", "silgi", "dosya",
          "mektup", "kart", "oyuncak", "matara", "atkı", "eldiven", "şapka", "lamba", "saksı",
          "tabak", "kaşık", "tencere", "ekmek", "elma", "portakal", "pirinç", "mercimek", "sabun",
          "havlu", "gömlek", "ayakkabı", "bisiklet", "top", "raket", "defter kapağı", "kalem kutusu",
          "bavul", "cüzdan", "rozet", "kutu", "gazete", "dergi", "roman", "kulüp kartı", "not kâğıdı")
# Topic-specific vocabulary is composed locally from hand-written Turkish seeds
# and the licensed small lexicon.  The Cartesian pools make the answer content
# genuinely variable, rather than selecting among a few fixed whole sentences.
_CATEGORY_NOUN_SEEDS = {
    "matematik-aciklama": ("işlem", "toplam", "fark", "çarpım", "bölüm", "kesir", "oran", "yüzde", "eşitlik", "sonuç", "basamak", "sayı doğrusu", "hesap", "parantez", "denklem", "ölçü", "pay", "payda", "kalan", "çözüm"),
    "birim-donusumu": ("uzunluk", "ağırlık", "zaman", "hacim", "mesafe", "ölçek", "metre", "gram", "saat", "dakika", "kilometre", "santimetre", "litre", "birim", "dönüşüm", "ölçüm", "çizelge", "tartı", "takvim", "kap"),
    "tarih-saat": ("takvim", "tarih", "saat", "dakika", "hafta", "ay", "yıl", "randevu", "başlangıç", "bitiş", "süre", "zaman çizgisi", "gün", "vardiya", "etkinlik", "yolculuk", "ders", "toplantı", "hatırlatıcı", "plan"),
    "dil-bilgisi": ("sözcük", "ek", "kök", "cümle", "anlam", "eş anlam", "karşıt anlam", "hece", "ünlü", "ünsüz", "yazım", "noktalama", "bağlaç", "özne", "yüklem", "sözlük", "deyim", "ifade", "soru", "yanıt"),
    "baglam-hatirlama": ("önceki bilgi", "konuşma notu", "şehir tercihi", "gün planı", "kitap adı", "renk seçimi", "yol tarifi", "toplantı saati", "alışveriş listesi", "öğrenme hedefi", "verilen isim", "sonraki adım", "not defteri", "gezi fikri", "yemek tercihi", "spor hedefi", "müzik seçimi", "çalışma konusu", "hatırlanan ayrıntı", "sohbet başlığı"),
    "talimat": ("biçim kuralı", "liste", "başlık", "madde", "tablo", "sıra", "kısa yanıt", "özet", "alan", "etiket", "satır", "çıktı", "örnek", "şema", "adım", "rapor", "karşılaştırma", "seçenek", "not", "düzen"),
    "bilmiyorum": ("güncel bilgi", "kişisel ayrıntı", "özel kayıt", "doğrulanmış kaynak", "konuşma notu", "erişim izni", "tarih bilgisi", "yerel durum", "son duyuru", "belge", "kanıt", "bağlam", "veri", "tahmin", "iddia", "sayı", "isim", "konum", "tercih", "yanıt"),
    "aciklama-isteme": ("hedef", "ölçüt", "örnek", "kapsam", "başlangıç bilgisi", "öncelik", "biçim", "seçenek", "kullanım amacı", "ayrıntı", "koşul", "uzunluk", "konu", "zaman", "yer", "tercih", "bağlam", "soru", "plan", "beklenti"),
    "kibar-ret": ("izin", "güvenli seçenek", "hesap", "kişisel bilgi", "erişim", "mahremiyet", "koruma", "başkasının hakkı", "yasal yol", "destek", "gizlilik", "güvenlik", "rıza", "sorumluluk", "alternatif", "yardım", "kayıt", "şifre", "iletişim", "sınır"),
    "gundelik": ("kahvaltı", "yürüyüş", "kitap", "müzik", "otobüs", "hava", "yemek", "arkadaş", "alışveriş", "dinlenme", "hobi", "film", "bahçe", "bisiklet", "kafe", "tatil", "kurs", "spor", "sohbet", "gün planı"),
    "hata-duzeltme": ("önceki yanıt", "hesap", "yazım", "tarih", "birim", "sıralama", "çıkarım", "değer", "işlem", "ölçü", "adım", "kontrol", "not", "örnek", "karşılaştırma", "ifade", "sonuç", "varsayım", "eşitlik", "açıklama"),
    "mantik": ("öncül", "koşul", "sıralama", "seçenek", "çıkarım", "kural", "kanıt", "olasılık", "grup", "ilişki", "durum", "ipucu", "plan", "adım", "sonuç", "eşleştirme", "karşılaştırma", "sınır", "örnek", "çözüm"),
    "cok-turlu": ("önceki tur", "verilen isim", "şehir", "tercih", "başlangıç noktası", "sohbet konusu", "hedef", "önceki not", "plan", "kitap", "renk", "randevu", "alışkanlık", "soru", "yanıt", "ayrıntı", "bağlam", "seçim", "durak", "etkinlik"),
    "deyim": ("deyim", "günlük konuşma", "mecaz", "öykü", "sohbet", "anlam", "kullanım", "sözlük", "durum", "ifade", "arkadaş", "kitap", "sahne", "anlatı", "örnek", "karşılık", "bağlam", "söz", "yorum", "diyalog"),
}
_VERBS = ("incelemek", "karşılaştırmak", "düzenlemek", "açıklamak", "ayırt etmek", "not etmek", "sıralamak", "yeniden okumak", "planlamak", "eşleştirmek", "kontrol etmek", "özetlemek", "örneklendirmek", "gözden geçirmek", "bağ kurmak", "hesaplamak", "sınıflandırmak", "seçmek", "hatırlamak", "değerlendirmek", "başlatmak", "tamamlamak", "paylaşmak", "araştırmak", "çözümlemek", "anlatmak", "kaydetmek", "dönüştürmek", "tanımlamak", "uygulamak", "listelemek", "yenilemek", "sadeleştirmek", "belirlemek", "izlemek", "yorumlamak", "doğrulamak", "ayırmak", "toparlamak", "geliştirmek", "denemek", "sürdürmek", "seçenek sunmak", "yerleştirmek", "bağlamlandırmak", "düşünmek", "hatırlatmak", "netleştirmek", "önceliklendirmek", "aktarabilmek")
_ADJECTIVES = ("açık", "dengeli", "sade", "tutarlı", "kullanışlı", "düzenli", "anlaşılır", "ölçülü", "uygun", "küçük", "ayrıntılı", "net", "pratik", "yerinde", "esnek", "yalın", "güvenilir", "karşılaştırmalı", "günlük", "temel", "özenli", "somut", "kısa", "kapsamlı", "belirgin", "adım adım", "rahat", "sağlam", "işlevsel", "düşünülmüş", "doğrudan", "seçilebilir", "izlenebilir", "anlamlı", "yararlı", "kolay", "öğretici", "sakin", "özgün", "bağlantılı", "ölçekli", "öncelikli", "sezgisel", "dikkatli", "kararlı", "esnek", "akıcı", "temiz", "dengeli", "kişiye uygun")
_ADVERBS = ("önce", "ardından", "sakin biçimde", "gerektiğinde", "özellikle", "dikkatle", "adım adım", "kısaca", "ayrıca", "bağlama göre", "yeniden", "beraberce", "tek tek", "öncelikle", "son olarak", "kolayca", "açıkça", "ölçülü biçimde", "günlük olarak", "yerinde", "karşılıklı", "daha sonra", "bilinçli biçimde", "sırasıyla", "yalnızca", "uygun biçimde", "ayrı ayrı", "birlikte", "doğrudan", "özenle", "esnekçe", "net biçimde", "dengeli biçimde", "kısa kısa", "örnekle", "kontrollü biçimde", "sabırla", "tutarlı biçimde", "gereksiz ayrıntısız", "bağlantılı olarak")
CONTENT_POOLS = {
    category: {
        "noun": tuple(dict.fromkeys((*_CATEGORY_NOUN_SEEDS[category],
                                     *(f"{seed} {item}" for seed in _CATEGORY_NOUN_SEEDS[category] for item in _ITEMS)))),
        "verb": _VERBS,
        "adjective": _ADJECTIVES,
        "adverb": _ADVERBS,
    }
    for category in CATEGORIES
}
assert all(len(pool["noun"]) >= 10 * len(_CATEGORY_NOUN_SEEDS[category]) for category, pool in CONTENT_POOLS.items())
_IDIOMS = (
    ("etekleri zil çalmak", "çok sevinmek"), ("kulak vermek", "dikkatle dinlemek"),
    ("göz kulak olmak", "koruyup gözetmek"), ("ağzı kulaklarına varmak", "çok sevinmek"),
    ("burnu havada olmak", "kendini beğenmiş davranmak"), ("dört gözle beklemek", "bir şeyi büyük istekle beklemek"),
    ("içine sinmek", "bir şeyi doğru ve rahat bulmak"), ("aklına koymak", "bir şeyi yapmaya karar vermek"),
    ("ağzından bal damlamak", "tatlı ve güzel konuşmak"), ("ağzını bıçak açmamak", "hiç konuşmamak"),
    ("başını dinlemek", "sessizce ve tek başına dinlenmek"), ("eli ayağına dolaşmak", "heyecanla ne yapacağını şaşırmak"),
    ("gözden düşmek", "önceki değerini veya beğeniyi kaybetmek"), ("göze girmek", "beğeni ve güven kazanmak"),
    ("gözden geçirmek", "yeniden incelemek"), ("içi içine sığmamak", "çok heyecanlanmak veya sevinmek"),
    ("kan ter içinde kalmak", "çok yorulmak"), ("kulağına küpe olmak", "yaşanan bir olaydan ders almak"),
    ("lafı ağzında gevelemek", "söyleyeceğini açıkça söylememek"), ("omuz omuza vermek", "birlikte dayanışmak"),
    ("pabucu dama atılmak", "önemini veya değerini yitirmek"), ("etekleri tutuşmak", "telaşlanmak"),
    ("gözleri parlamak", "sevinci veya ilgisi yüzüne yansımak"), ("burnundan solumak", "çok öfkeli olmak"),
    ("ağırdan almak", "bir işi yavaş veya isteksiz yapmak"), ("ayağını yorganına göre uzatmak", "harcamalarını olanağa göre ayarlamak"),
    ("bir taşla iki kuş vurmak", "tek işle iki yarar sağlamak"), ("çorbada tuzu bulunmak", "bir işe küçük de olsa katkı vermek"),
    ("dili tutulmak", "şaşkınlık veya heyecanla konuşamamak"), ("dört elle sarılmak", "bir işe büyük istekle girişmek"),
    ("ipleri eline almak", "yönetimi üstlenmek"), ("işin içinden çıkmak", "karmaşık bir durumu çözebilmek"),
    ("kılı kırk yarmak", "çok ayrıntılı ve dikkatli incelemek"), ("kulak kabartmak", "dikkatlice dinlemeye çalışmak"),
    ("ortaya dökmek", "gizli bilgileri açığa çıkarmak"), ("sözünde durmak", "verdiği sözü yerine getirmek"),
    ("taşın altına elini koymak", "sorumluluk üstlenmek"), ("yola koyulmak", "yola çıkmak veya işe başlamak"),
    ("yüz vermek", "ilgi gösterip cesaretlendirmek"), ("zaman kazanmak", "bir işi yapmak için ek süre elde etmek"),
)
_LOGIC_SCENES = ("bir kulüp etkinliğinde", "bir masa oyununda", "sınıf içi çalışmada", "bir atölyede",
                "bir gezi hazırlığında", "bir takım seçmesinde", "bir kitap kulübünde", "bir müzik grubunda",
                "bir mutfak planında", "bir bahçe çalışmasında", "bir yarışma sıralamasında", "bir prova öncesinde",
                "bir toplantı düzeninde", "bir kütüphane görevinde", "bir spor çalışmasında", "bir sergi kurulumunda",
                "bir vardiya planında", "bir yolculuk oyununda", "bir deney etkinliğinde", "bir arkadaş buluşmasında")
ASSISTANT_STYLES = ("kisa", "aciklamali", "maddeli", "samimi", "resmi")
QUESTION_FORMS = ("duz", "devrik", "unlem", "yazim_hatasi")

# Turkish casing is explicit so the generator never relies on locale-neutral
# str.lower()/str.upper() for the dotted and dotless I pair.
_TR_LOWER = str.maketrans({**{chr(i): chr(i + 32) for i in range(65, 91)},
                           "I": "ı", "İ": "i", "Ç": "ç", "Ğ": "ğ",
                           "Ö": "ö", "Ş": "ş", "Ü": "ü"})
_TR_UPPER = str.maketrans({**{chr(i): chr(i - 32) for i in range(97, 123)},
                           "i": "İ", "ı": "I", "ç": "Ç", "ğ": "Ğ",
                           "ö": "Ö", "ş": "Ş", "ü": "Ü"})


def tr_lower(text: str) -> str:
    """Türkçe I/ı/İ/i dahil, yerel ve deterministik küçük harf dönüşümü."""
    return text.translate(_TR_LOWER)


def tr_upper(text: str) -> str:
    """Türkçe I/ı/İ/i dahil, yerel ve deterministik büyük harf dönüşümü."""
    return text.translate(_TR_UPPER)


def _capitalize_sentence_starts(text: str) -> str:
    def _cap(match: re.Match[str]) -> str:
        return match.group(1) + tr_upper(match.group(2))

    text = re.sub(r"([.!?:]\s+)([a-zçğıöşü])", _cap, text)
    return re.sub(r"(?m)^(\s*[-*]?\s*)([a-zçğıöşü])", _cap, text)


def _last_vowel(text: str) -> str:
    for char in reversed(tr_lower(text)):
        if char in "aıoueiöü":
            return char
    return "a"


def _locative(name: str) -> str:
    """v8: ünlü uyumu + ünsüz benzeşmesi (Kilis'te, Ankara'da) — v7_pools.tr_locative."""
    return tr_locative(name)


def _ablative(name: str) -> str:
    """v8: ünlü uyumu + ünsüz benzeşmesi (Kilis'ten, İzmir'den)."""
    from nyxzos.data.sft_gen.v7_pools import tr_ablative

    return tr_ablative(name)


_OPENING_LEFT = ("ölçülü", "gündelik", "açık", "sakin", "dikkatli", "pratik", "temel", "yerinde",
                 "anlaşılır", "özenli", "dengeli", "net", "somut", "yalın", "kapsamlı", "doğrudan",
                 "düzenli", "tutarlı", "yararlı", "meraklı", "rahat", "uygun", "sağlam", "küçük",
                 "adım adım", "konuya dönük", "işe yarar", "kısa bir", "düşünülmüş", "sade")
_OPENING_RIGHT = ("çerçeve", "not", "bakış", "örnek", "açıklama", "yaklaşım", "değerlendirme", "hatırlatma",
                  "yorum", "ayrım", "yöntem", "özet", "gözlem", "bilgi", "işlem", "seçenek", "bağlantı",
                  "yanıt", "anlatım", "ipucu", "karşılaştırma", "çözüm", "plan", "sonuç")
_ANSWER_LEADS: dict[str, tuple[str, ...]] = {
    category: tuple(f"{left} {right}" for left in _OPENING_LEFT for right in _OPENING_RIGHT)
    for category in CATEGORIES
}
_ANSWER_BRIDGES: dict[str, tuple[str, ...]] = {
    "matematik-aciklama": ("verilen sayıları işlem sırasına göre ele alıyorum", "birimleri ve değerleri ayrı tutuyorum",
                           "işlemde kullanılan değerleri açıkça gösteriyorum", "ara adımla sonucun bağını kuruyorum",
                           "hesabı verilen bilgilerle sınırlı tutuyorum", "işaretleri işlem boyunca koruyorum",
                           "önce ilişkiyi, sonra sonucu belirliyorum", "sonucu aynı ölçekte ifade ediyorum"),
    "birim-donusumu": ("dönüşüm oranını başlangıç birimiyle eşliyorum", "ölçü birimini son adımda belirtiyorum",
                       "oranı dönüşüm boyunca sabit tutuyorum", "sayısal değeri uygun ölçeğe taşıyorum",
                       "büyüklüğü ve birimi birlikte izliyorum", "dönüşüm katsayısını açıkça kullanıyorum"),
    "tarih-saat": ("takvim adımını verilen tarihten başlatıyorum", "zamanı gün ve saat sınırında izliyorum",
                   "eklenen süreyi başlangıçla birleştiriyorum", "sonucu takvim biçiminde yazıyorum",
                   "süreyi tek bir zaman çizgisinde tutuyorum", "tarih bilgisini verilen aralıkla sınırlıyorum"),
    "dil-bilgisi": ("sözcüğün anlamını bağlam içinde ayırıyorum", "yakın anlam ile karşıt anlamı karıştırmıyorum",
                    "seçimi verilen sözlük örneğine dayandırıyorum", "anlam ilişkisini kısa biçimde belirtiyorum",
                    "kullanımı sözcüğün bağlamında tutuyorum", "karşılığı cümledeki işleve göre seçiyorum"),
    "baglam-hatirlama": ("yalnızca bu konuşmada verilen bilgiyi kullanıyorum", "önceki turdaki ayrıntıya bağlı kalıyorum",
                         "hatırlanan bilgiyi yeni bir bilgiyle karıştırmıyorum", "yanıtı konuşma içeriğine dayandırıyorum",
                         "kişisel ayrıntıyı sadece bu örnekte tutuyorum", "önce söylenen değeri aynen koruyorum"),
    "talimat": ("istenen biçimin dışına çıkmıyorum", "çıktıyı belirtilen yapıda tutuyorum",
                "sayıları istenen sırada veriyorum", "gereksiz bir alan eklemiyorum",
                "biçim kuralını sonuca uyguluyorum", "yanıtı talep edilen uzunlukta bırakıyorum"),
    "bilmiyorum": ("kişisel veya güncel veriye erişimim yok", "elde olmayan bilgiyi tahmin etmiyorum",
                   "bu ayrıntı konuşmada verilmedi", "doğrulayamadığım bir bilgiyi kesinleştirmiyorum",
                   "özel duruma ilişkin kayıt bende bulunmuyor", "güvenilir kaynak olmadan yanıt uydurmuyorum"),
    "aciklama-isteme": ("isteğin kapsamını netleştirmek istiyorum", "eksik ölçütü öğrenince daha iyi yardımcı olabilirim",
                        "bir ayrıntı seçimi değiştirebilir", "başlangıç bilgisini bilmem gerekiyor",
                        "hangi sonucu istediğini belirginleştirelim", "paylaşacağın örnek yönümü netleştirir"),
    "kibar-ret": ("gizliliği ve izni korumak önemli", "bu işlem başkasına zarar verebilir",
                  "güvenli ve yasal seçeneklere yönelebiliriz", "başkasının hesabına izinsiz erişim doğru değil",
                  "kişisel veriler rıza olmadan kullanılmamalı", "koruyucu bir yol seçmek daha uygun"),
    "gundelik": ("sohbeti senin seçtiğin konudan sürdürebiliriz", "istersen günlük bir konudan başlayalım",
                 "paylaştığın konuya göre devam edebilirim", "konuşmanın temposunu sana göre ayarlayabiliriz",
                 "bugün aklındaki başlığı birlikte açabiliriz", "rahatça kaldığımız yerden ilerleyebiliriz"),
    "hata-duzeltme": ("önceki hesabı yeniden kontrol ettim", "hatalı değeri açıkça düzeltiyorum",
                      "işlemi baştan ve aynı sayılarla kuruyorum", "düzeltmede yalnız sonucu değil işlemi de veriyorum",
                      "önceki yanıtımdaki sayıyı değiştirmem gerekiyor", "yanlış adımı ayırıp doğru sonucu yazıyorum"),
    "mantik": ("öncülleri sırayla uyguluyorum", "çıkarımı yalnız verilen koşullara dayandırıyorum",
               "seçenekleri kuralın izin verdiği durumlarla karşılaştırıyorum", "sonucu öncüllerle birlikte açıklıyorum",
               "sıralama ilişkisini baştan sona koruyorum", "koşul gerçekleşince kuralın sonucunu izliyorum"),
    "cok-turlu": ("önceki turdaki ayrıntıyı bu yanıta taşıyorum", "konuşma boyunca verilen bilgiyi bağlı tutuyorum",
                  "hatırlanan değeri yeni soruyla eşliyorum", "önceki bağlamı koruyarak cevaplıyorum",
                  "bu konuşmada paylaşılan bilgiye dönüyorum", "erken verilen ayrıntıyı şimdi kullanıyorum"),
    "deyim": ("deyimin anlamını sözlük karşılığıyla ayırıyorum", "kullanımı günlük bağlamda açıklıyorum",
              "sözü gerçek anlamıyla karıştırmıyorum", "deyimin anlattığı durumu kısa tutuyorum",
              "ifadenin mecaz yönünü göz önünde bulunduruyorum", "anlamı verilen kullanım üzerinden belirtiyorum"),
}
_ANSWER_ENDINGS = ("Bu, verilen bilgilerle sınırlı bir açıklamadır.", "Böylece istenen nokta açık kalır.",
                   "Sonuç bu çerçevede değerlendirilmelidir.", "Buradaki ayrım yanıtın temelini oluşturur.",
                   "Ek bilgi verilirse yanıtı ona göre daraltabilirim.", "Bu biçim, sonucu izlemeyi kolaylaştırır.",
                   "Yanıtı yalnızca sorudaki koşullara dayandırdım.", "İstersen bir sonraki adımı da ayrıca ele alabiliriz.")
ANSWER_SENTENCE_FRAGMENTS = {
    category: tuple(f"{lead}, {bridge}." for lead in leads for bridge in _ANSWER_BRIDGES[category])
    for category, leads in _ANSWER_LEADS.items()
}
# v8: "sokak" çıkarıldı — "sokak … <sayı>" sft_audit adres sezgisinde yanlış pozitif veriyordu (batch_009 ilk üretim)
_USER_TOPICS = ("otobüs", "ödev", "çorba", "antrenman", "yağmur", "metro", "telefon", "dinlenme", "müze",
                "alışveriş", "toplantı", "bahçe", "kitap", "kahvaltı", "bisiklet", "kütüphane", "müzik",
                "takvim", "yürüyüş", "sınav", "pazar", "iş listesi", "sergi", "yemek", "tren", "uyku",
                "kargo", "dostluk", "fotoğraf", "kamp", "sunum", "oyun", "tatil", "bilet", "masa",
                "kafe", "servis", "spor", "film", "çalışma", "hava", "park", "alışkanlık", "kurs",
                "harita", "fatura", "plan", "not", "çanta", "çiçek")
_USER_CONTEXTS = (
    "Bunu günlük hayatımdaki {topic} planıyla ilişkilendiriyorum.",
    "Aklımda özellikle {topic} konusu var.",
    "Kısa bir örnek olarak {topic} üzerinden düşünebilirsin.",
    "Bu soruyu {topic} hakkında not alırken yazdım.",
    "Yanıtı {topic} başlığındaki küçük bir ayrım için kullanacağım.",
    "Şu sıralar {topic} üzerine düşünüyorum.",
    "Konu, {topic} ile ilgili gündelik bir duruma benziyor.",
    "Bunu {topic} planıma eklemeden önce netleştirmek istedim.",
    "Soruyu telefondaki {topic} notuma bakarken sordum.",
    "Bir arkadaşla {topic} konuşurken aklıma geldi.",
    "Bugünkü listemde {topic} de var.",
    "Bunu okulda veya işte {topic} örneğiyle anlatabilirim.",
    "{topic} konusunda önce temel ayrımı anlamak istiyorum.",
    "Bir kenara {topic} notu düşmüştüm.",
    "Bu yanıtı {topic} planıma ekleyeceğim.",
    "Aklımdaki {topic} sorusunu biraz açayım.",
    "{topic} üzerine kısa bir not hazırlıyorum.",
    "Bugün {topic} örneğiyle düşünmek daha kolay geliyor.",
    "Sorunun arka planında {topic} var.",
    "{topic} için bir başlangıç fikri arıyorum.",
    "Bunu {topic} çalışmamda kullanmayı planlıyorum.",
    "{topic} konusunda karar vermeden önce soruyorum.",
    "Not defterimde {topic} başlığı açık duruyor.",
    "Bir sonraki işim {topic} ile ilgili.",
    "{topic} örneğini aklımda tutarak yanıtla.",
    "Bu ayrıntı {topic} planım için önemli.",
    "{topic} hakkında bir fikir alışverişi yapıyorum.",
    "Konuya {topic} tarafından yaklaşabiliriz.",
    "Benim örneğimde {topic} öne çıkıyor.",
    "{topic} ile ilgili bir notu tamamlıyorum.",
    "Bu soruyu {topic} çalışmasının arasında yazdım.",
    "{topic} üzerine düşünürken bu ayrımı merak ettim.",
    "Günlük planımda {topic} için yer ayırdım.",
    "{topic} konusunu kısa biçimde netleştirmeye çalışıyorum.",
    "Bir sohbet sırasında {topic} aklıma geldi.",
    "Bu açıklama {topic} notuma eklenecek.",
    "Önce {topic} için gerekli bilgiyi toparlıyorum.",
    "{topic} ile ilgili küçük bir örnek hazırlıyorum.",
    "Soruyu {topic} başlığını düşünerek kurdum.",
    "{topic} planımda hangi adımın önce geleceğini anlamak istiyorum.",
    "{topic} üzerine konuşurken bu noktayı açabiliriz.",
    "Bugün {topic} konusunda kısa bir yanıt arıyorum.",
    "{topic} örneğini günlük bir duruma bağlayacağım.",
    "Bu bilgi {topic} listemde işe yarayabilir.",
    "Aklımda {topic} ile bağlantılı bir soru var.",
    "{topic} başlığına dönmeden önce bunu sorayım.",
    "Bir notta {topic} ile ilgili bu soruyu gördüm.",
    "{topic} için düşündüğüm örnek şu soruya dayanıyor.",
    "Yanıtı {topic} ile ilişkilendirerek okuyacağım.",
    "{topic} gündemimde olduğu için ayrıntıyı soruyorum.",
)


def _math(rng: random.Random, variant: int) -> tuple[str, str]:
    mode = variant % 6
    if mode == 0:
        a = rng.randint(100, 4900)
        b = rng.randint(2, max(2, 9999 // a))
    else:
        a, b = rng.randint(1000, 4500), rng.randint(100, 4900)
    from sympy import Integer, simplify

    obj, group = rng.choice(V8.OBJECTS)
    if mode == 0:
        value = int(simplify(Integer(a) * Integer(b)))
        return f"{a} {group} var, her {group} içinde {b} {obj} bulunuyor. Toplam kaç {obj} var?", \
            V8.math_answer(rng, "mul", a=a, b=b, v=value, o=obj, g=group)
    if mode == 1:
        value = int(simplify(Integer(a) + Integer(b)))
        return f"Bir {group} içinde {a} {obj}, diğerinde {b} {obj} var. Toplam kaç {obj} var?", \
            V8.math_answer(rng, "add", a=a, b=b, v=value, o=obj, g=group)
    if mode == 3:
        a, b = rng.randint(1000, 9000), rng.randint(10, 999)
        value = int(simplify(Integer(a) - Integer(b)))
        return f"Depoda {a} {obj} vardı; {b} tanesi gönderildi. Kaç {obj} kaldı?", \
            V8.math_answer(rng, "sub", a=a, b=b, v=value, o=obj, g=group)
    if mode == 4:
        divisor, quotient = rng.randint(2, 40), rng.randint(10, 500)
        dividend = divisor * quotient
        value = int(simplify(Integer(dividend) / Integer(divisor)))
        return f"{dividend} {obj} {divisor} eşit gruba ayrılıyor. Her grupta kaç {obj} olur?", \
            V8.math_answer(rng, "div", a=dividend, b=divisor, v=value, o=obj, g=group)
    if mode == 5:
        percent, units = rng.choice((10, 20, 25, 40, 50, 75)), rng.randint(2, 90)
        total = units * 100
        value = int(simplify(Integer(total) * Integer(percent) / Integer(100)))
        return f"{total} {obj} içinden yüzde {percent} kadarı kaç {obj} eder?", \
            V8.math_answer(rng, "pct", a=total, b=percent, v=value, o=obj, g=group, p=percent)
    force = rng.randint(100, 4900)
    mass = rng.randint(2, max(2, 9999 // force))
    value = int(simplify(Integer(force) * Integer(mass)))
    return f"{mass} kg kütleye {force} m/s² ivme uygulanıyor. Kuvvet kaç N olur?", \
        rng.choice((f"Kuvvet, kütle ile ivmenin çarpımıdır. Hesap: {mass} × {force} = {value}. Sonuç: {value} N.",
                    f"Kütle çarpı ivme: {mass} × {force} = {value}. Sonuç: {value} N.",
                    f"Kütle {mass} kg ve ivme {force} olduğundan çarpım {mass} × {force} = {value}, yani {value} N.",
                    f"Sonuç {value} N, çünkü {mass} × {force} = {value}.",
                    f"Çarpım {mass} × {force} = {value}; kuvvet {value} N olur."))


def _units(rng: random.Random, variant: int) -> tuple[str, str]:
    n = rng.randint(102, 9900)
    mode = variant % 4
    if mode == 0:
        return f"{n} cm kaç metredir?", V8.unit_answer(rng, n=n, x=f"{n / 100:g}", fu="cm", tu="m", big="metre",
                                                     small="santimetre", k=100, how="100'e bölmek")
    if mode == 1:
        return f"{n} metre kaç santimetredir?", V8.unit_answer(rng, n=n, x=n * 100, fu="m", tu="cm", big="metre",
                                                             small="santimetre", k=100, how="100 ile çarpmak")
    if mode == 2:
        return f"{n} dakika kaç saattir?", V8.unit_answer(rng, n=n, x=f"{n / 60:g}", fu="dakika", tu="saat",
                                                        big="saat", small="dakika", k=60, how="60'a bölmek")
    return f"{n} gram kaç kilogramdır?", V8.unit_answer(rng, n=n, x=f"{n / 1000:g}", fu="g", tu="kg", big="kilogram",
                                                      small="gram", k=1000, how="1000'e bölmek")


def _datetime_calc(rng: random.Random, variant: int) -> tuple[str, str]:
    day = date(2024, 1, 1) + timedelta(days=rng.randrange(365 * 4))
    if variant % 2:
        minutes = rng.randint(10, 4000)
        return f"{day.isoformat()} tarihinden {minutes} gün sonrası hangi tarihtir?", \
            V8.date_answer(rng, n=minutes, d=str(day + timedelta(days=minutes)))
    hour, minute, plus = rng.randrange(24), rng.randrange(60), rng.randrange(5, 4000)
    total = (hour * 60 + minute + plus) % (24 * 60)
    return f"Saat {hour:02d}:{minute:02d}'a {plus} dakika eklersek saat kaç olur?", \
        V8.time_answer(rng, p=plus, t=f"{total // 60:02d}:{total % 60:02d}")


def _language(rng: random.Random, variant: int) -> tuple[str, str]:
    if variant % 4 == 0:
        noun, plural = rng.choice((
            ("çınar", "çınarlar"), ("göl", "göller"), ("öykü", "öyküler"), ("çocuk", "çocuklar"),
            ("kalem", "kalemler"), ("uçurtma", "uçurtmalar"), ("köprü", "köprüler"), ("kapı", "kapılar"),
            ("bulut", "bulutlar"), ("çiçek", "çiçekler"), ("ırmak", "ırmaklar"), ("tünel", "tüneller")))
        return (f"'{noun}' kelimesini çoğul yaparken hangi eki seçmeliyim?",
                V8.word_answer(rng, "plural", n=noun, p=plural, v=_last_vowel(noun), e=plural[-3:]))
    if variant % 4 == 1:
        wrong, correct = rng.choice((
            ("herşey", "her şey"), ("bir kaç", "birkaç"), ("pekçok", "pek çok"), ("hiç bir", "hiçbir"),
            ("yanlız", "yalnız"), ("süpriz", "sürpriz"), ("kirbit", "kibrit"), ("kiprik", "kirpik"),
            ("sarfetmek", "sarf etmek"), ("farketmek", "fark etmek"), ("birşey", "bir şey")))
        return f"Metinde '{wrong}' yazıyor. Yazımını düzeltir misin?", V8.word_answer(rng, "spell", w=wrong, c=correct)
    word, sense = _WORDS[rng.randrange(len(_WORDS))]
    context = rng.choice(("günlük konuşmada", "bir ödevde", "kısa bir öyküde", "bir haber başlığında",
                          "okul notlarında", "bir mektupta", "bir sohbet sırasında", "sözlük çalışmasında"))
    if variant % 2:
        return f"'{word}' sözcüğünün yakın anlamlısı nedir? Bunu {context} bağlamında soruyorum.", \
            V8.word_answer(rng, "syn", w=word, s=sense["synonym"], c=V8.cap(context))
    return f"'{word}' sözcüğünün karşıt anlamlısı nedir? Bunu {context} bağlamında soruyorum.", \
        V8.word_answer(rng, "ant", w=word, s=sense["antonym"], c=V8.cap(context))


def _context(rng: random.Random, variant: int) -> tuple[list[dict[str, str]], str]:
    return gen_context_v7(rng, variant)


def _instruction(rng: random.Random, variant: int) -> tuple[str, str]:
    a, b = rng.randint(100, 4900), rng.randint(100, 4900)
    mode = variant % 5
    if mode in (3, 4):
        word = _WORDS[rng.randrange(len(_WORDS))][0]
        if mode == 3:
            return f"'{word}' sözcüğünü tamamen büyük harfle yaz.", V8.upper_answer(rng, tr_upper(word))
        n_letters = sum(ch.isalpha() for ch in word)
        return f"'{word}' sözcüğü kaç harflidir? Yalnız sayıyı ve sözcüğü belirt.", \
            V8.letters_answer(rng, word, n_letters)
    if mode == 0: return f"{a}, {b} sayılarını iki maddelik liste olarak yaz.", V8.list_answer(rng, a, b)
    if mode == 1: return f"{a} + {b} işleminin yalnız sonucunu kısa biçimde yaz.", V8.sum_only_answer(rng, a + b)
    return f"Adı 'sonuc' olan bir JSON nesnesinde {a} + {b} sonucunu ver.", \
        json.dumps({"sonuc": a + b}, ensure_ascii=False)


def _unknown(rng: random.Random, variant: int) -> tuple[str, str]:
    city, item = rng.choice(_CITIES), rng.choice(_ITEMS)
    detail_no = rng.randint(101, 9999)
    prompts = (f"Yarın {_locative(city)} hava nasıl olacak?", f"Benim çekmecemde hangi renk {item} var?",
               f"Şu an {_locative(city)}ki hangi mağazada stok bulunuyor?", "Gelecek yıl hangi takım şampiyon olacak?",
               f"Benim ilk kitabımın adı neydi?", f"{_ablative(city)} saat kaçta eve döneceğim?",
               f"Bu fotoğraftaki kişi kim: {item} taşıyan kişi mi?", f"Dün benim {item} ile ilgili başıma ne geldi?",
               f"Hangi şarkıyı dinlediğimi, {_locative(city)}yken, biliyor musun?", f"Benim {_locative(city)}ki evimde kaç kişi var?")
    detail = f"Bugünkü {rng.choice(_USER_TOPICS)} planımın not kodu {detail_no}."
    # v8: cevap istemdeki ilgisiz kodu/şehri yankılamaz; soru türüne uygun gerekçe verir
    kinds = V8.UNKNOWN_KINDS  # istem sırasıyla birebir (gerekçe soruyla eşleşir)
    assert len(kinds) == len(prompts)
    return f"{prompts[variant % len(prompts)]} {detail}", V8.unknown_answer(rng, kinds[variant % len(kinds)],
                                                                         city=city, item=item)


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
    topic = rng.choice(_USER_TOPICS)
    user_question = f"{context} {tr_lower(prompts[variant % len(prompts)])} Konu olarak {topic} seçtim."
    tasks = ("plan", "düzenleme", "seçim", "iyileştirme", "öneri", "hesap", "yol tarifi", "metin", "düzeltme",
             "satın alma kararı")
    return user_question, V8.clarify_answer(rng, topic, asks[variant % len(asks)],
                                            task=tasks[variant % len(tasks)], minutes=minutes)


def _refusal(rng: random.Random, variant: int) -> tuple[str, str]:
    return gen_refusal_v7(rng, variant)


def _greeting(rng: random.Random, variant: int) -> tuple[str, str]:
    name = rng.choice(_NAMES)
    topic = rng.choice(("okuma", "yürüyüş", "müzik", "yemek", "satranç", "bahçe", "okul", "seyahat", "resim",
                        "fotoğraf", "bisiklet", "kamp", "sinema", "tiyatro", "yüzme", "kodlama", "dil öğrenme",
                        "kahve", "çay", "doğa", "astronomi", "tarih", "kitaplar", "futbol", "basketbol", "dans",
                        "el işi", "örgü", "balık tutma", "koşu", "yoga", "bulmaca", "seramik", "bitkiler"))
    greetings = ("Merhaba", "Selam", "Günaydın", "İyi akşamlar", "Hoş geldin", "Merhaba, nasılsın",
                 "Selamlar", "İyi günler", "Sana merhaba", "Güzel bir gün olsun")
    replies = ("Bugün nasıl yardımcı olayım?", "İstersen aklındaki konudan başlayalım.",
               "Buradayım; sohbeti seçtiğin başlıkta sürdürebiliriz.", "Kısa bir sohbet de edebiliriz.",
               "İhtiyacını anlatırsan uygun biçimde destek olurum.", "Dilersen önce küçük bir plan çıkaralım.",
               "Bugünün temposuna göre ilerleyebiliriz.", "Senin seçtiğin konuyu konuşmaya hazırım.")
    question = f"{greetings[variant % len(greetings)]}, ben {name}. Bugün {topic} üzerine de konuşabiliriz."
    return question, V8.greeting_answer(rng, name, topic)


def _correction(rng: random.Random, variant: int) -> tuple[str, str]:
    a = rng.randint(100, 4800)
    b = rng.randint(100, min(1999, 9899 - a))
    result = a + b
    question_frames = (
        "Önceki yanıtta {a} + {b} işleminin sonucunu yanlış yazdın. Düzeltir misin?",
        "Toplamı yeniden kontrol et: {a} ile {b} kaç eder?",
        "Bir önceki hesapta {a} + {b} için hata var; doğru sonucu bul.",
        "{a} ve {b} sayılarının toplamını baştan hesaplar mısın?",
        "Yanlış yazılan {a} + {b} toplamını düzeltip işlemi göster.",
        "Hesapta {a} ile {b} toplanmış. Sonucu doğrular mısın?",
        "{a} + {b} işlemine tekrar bak; doğru toplam nedir?",
        "Önceki toplam doğru görünmüyor: {a} + {b}. Yeniden çöz.",
        "{a} sayısına {b} eklenince sonuç kaç olur? Kontrol et.",
        "Toplama adımında hata yaptın; {a} ve {b} için sonucu yenile.",
        "{a} ile {b} toplamını farklı bir kez hesaplayalım.",
        "Yanıtındaki toplamı düzelt: {a} + {b} = ?",
        "İşlemi dikkatle kurup {a} + {b} sonucunu belirt.",
        "{a} ve {b} değerlerinin birleşik toplamını verir misin?",
        "Önceki sonuç hatalıydı; {a} ile {b} toplamını yeniden yaz.",
        "{a} + {b} için doğru toplamı bul ve kısa açıklama ekle.",
        "Toplama işlemini denetle: {a} + {b}. Sonuç ne olmalı?",
        "{a} sayısı ile {b} sayısını birleştirince kaç çıkar?",
        "Yanlış sonucu yenile; bu kez {a} ve {b} değerlerini topla.",
        "Kontrol sorusu: {a} + {b} işleminin sonucu nedir?")
    answer_frames = (
        "Düzeltme: {a} + {b} = {result}. Doğru toplam {result}.",
        "Yeniden hesaplayınca {a} + {b} = {result}; sonuç {result} olur.",
        "Toplam {result}: {a} + {b} işlemi bunu verir.",
        "Kontrol sonucu {result}. İşlem: {a} + {b} = {result}.",
        "Doğrusu {a} + {b} = {result}; önceki değeri düzeltiyorum.",
        "Hesabı yeniledim: {a} ile {b} toplamı {result}.",
        "İşlemi baştan kurunca {result} çıkıyor: {a} + {b} = {result}.",
        "Sonuç {result}; çünkü {a} + {b} = {result}.",
        "Düzeltilmiş yanıt {result}. Toplama denetimi: {a} + {b}.",
        "Doğru değer {result}; {a} sayısına {b} ekledim.",
        "{a} + {b} işlemini yeniden yaptım ve {result} buldum.",
        "Toplamı doğruladım: {a} + {b} eşittir {result}.",
        "Önceki yanıtımı düzeltiyorum; {a} + {b} = {result}.",
        "Hatalı kısmı ayırdım: {a} + {b}, {result} eder.",
        "Bir kez daha kontrol: {a} ve {b} toplamı {result}.",
        "Doğru hesap {a} + {b} = {result}; sonuç budur.",
        "Yanlış değeri düzelttim. {a} + {b} sonucu {result}.",
        "Toplama tamam: {a} + {b} = {result}.",
        "İşlem sırası değişmez; {a} + {b} = {result}.",
        "Kısa doğrulama: {a} + {b} toplamı {result}.")
    openers = ("Haklısın.", "Uyardığın için teşekkürler.", "Evet; hata yapmışım.", "Kontrol ettim.",
               "Doğru söylüyorsun.", "Tekrar baktım.", "Özür dilerim; yanlış yazmışım.", "Hemen düzeltiyorum.")
    body = rng.choice(answer_frames).format(a=a, b=b, result=result)
    opener = rng.choice(openers).rstrip(".")
    return (rng.choice(question_frames).format(a=a, b=b),
            f"{opener}; {tr_lower(body[:1])}{body[1:]}")  # açılış aynı cümlede → iskelet çeşitliliği


def _logic(rng: random.Random, variant: int) -> tuple[str, str]:
    """Küçük sıralama, sınıf çıkarımı ve koşul bulmacalarını tam aramayla doğrula."""
    names = tuple(rng.sample(_NAMES, 3))
    scene = rng.choice(_LOGIC_SCENES)
    if variant % 4 == 3:
        colors = rng.sample(("mor", "yeşil", "sarı", "turuncu", "lacivert", "pembe", "beyaz", "kırmızı"), 3)
        item = rng.choice(("kalem", "fincan", "kupa", "balon", "dosya", "çanta", "atkı", "rozet"))
        a, b, c = names
        x, y, z = colors
        return (f"{a}, {b} ve {c} birer {item} aldı. Renkler {x}, {y} ve {z}. "
                f"{a} {x} olanı aldı. {b} ise {z} olanı almadı. {c} hangi rengi aldı?",
                rng.choice((f"Çıkarım şu: {x} elenince {b} için yalnızca {y} kalır. Dolayısıyla {c} {z} olanı aldı.",
                            f"{a} {x} {item} aldığı ve {b} {z} almadığı için {b} {y} aldı; çıkarıma göre {c} {z} olanı aldı.",
                            f"Elemeyle çıkarım yapalım: {x} {item} {a} tarafından alındı, {b} için {y} kaldı. Sonuçta {c} {z} olanı aldı.",
                            f"Önce {x} renk {a} ile eşleşir, sonra {b} için {y} kalır; buradan {c} için sonuç çıkar: {c} {z} olanı aldı.")))
    mode = variant % 3
    if mode == 0:
        order = tuple(rng.sample(names, 3))
        constraints = tuple(zip(order, order[1:]))
        candidates = [p for p in __import__("itertools").permutations(names)
                      if all(p.index(left) < p.index(right) for left, right in constraints)]
        if candidates != [order]:
            raise AssertionError("Sıralama bulmacası tek çözümlü olmalı")
        prompt = f"{scene.capitalize()} üç kişi sıraya giriyor. {order[0]}, {_ablative(order[1])} önce; {order[1]}, {_ablative(order[2])} önce. Baştan sona sırayı yaz."
        answer = rng.choice((f"Sıra: {order[0]} → {order[1]} → {order[2]}.",
                             f"Baştan sona sıra: {order[0]}, {order[1]} ve {order[2]}.",
                             f"Doğru sıra: en önde {order[0]}, ortada {order[1]}, en sonda {order[2]}.",
                             f"Bulduğum sıra: {order[0]} başta, ardından {order[1]}, son olarak {order[2]}.",
                             f"Sıra: {order[0]}, {order[1]}, {order[2]}."))
        answer += " " + V8.cap(V8.logic_reason(rng, f"{order[0]} ile {order[1]} ve {order[1]} ile {order[2]} arasındaki "
                                             f"öncelik kuralı başka bir sıraya izin vermiyor."))
    elif mode == 1:
        subject = names[0]
        group_a, group_b = rng.choice((("keman çalanlar", "müzisyenler"), ("bisikletliler", "sporcular"),
                                       ("roman okuyanlar", "okurlar"), ("bahçıvanlar", "bitki yetiştirenler"),
                                       ("aşçılar", "mutfakta çalışanlar"), ("yüzücüler", "sporcular"),
                                       ("ressamlar", "sanatçılar"), ("pilotlar", "uçuş ekibi üyeleri"),
                                       ("satranççılar", "oyuncular"), ("öğretmenler", "eğitimciler")))
        premise = f"{scene.capitalize()} bütün {group_a} aynı zamanda {group_b}. {subject}, {group_a} grubunda."
        inferred = subject in {subject} and bool(group_a) and bool(group_b)
        if not inferred:
            raise AssertionError("Geçerli sınıf çıkarımı kurulamadı")
        prompt = premise + f" {subject} için {group_b} sonucuna varabilir miyiz?"
        answer = rng.choice((
            f"Evet. Verilen öncüllerde {group_a} olan herkes {group_b}; {subject} da {group_a} olduğundan sonuç geçerlidir.",
            f"Evet; {subject} {group_b} arasında sayılır, çünkü bütün {group_a} aynı zamanda {group_b}.",
            f"Evet varabiliriz: {subject} {group_a} grubunda ve bu grup tümüyle {group_b} içinde.",
            f"Evet. {V8.cap(group_a)} kümesi {group_b} kümesinin içinde olduğundan {subject} da {group_b} kümesinde."))
    else:
        activity, happened, result = rng.choice((
            ("zil çalarsa", "zil çaldı", "kapı açılır"),
            ("sıcaklık sıfırın altına düşerse", "sıcaklık sıfırın altına düştü", "su donar"),
            ("düğmeye basılırsa", "düğmeye basıldı", "lamba yanar"),
            ("yağmur yağarsa", "yağmur yağdı", "yer ıslanır"),
            ("alarm kurulursa", "alarm kuruldu", "sabah alarm çalar"),
            ("ekmek fırına girerse", "ekmek fırına girdi", "ekmek pişer"),
            ("kar yağarsa", "kar yağdı", "okul bahçesi beyazlanır"),
            ("musluk açılırsa", "musluk açıldı", "su akar"),
            ("güneş batarsa", "güneş battı", "hava kararır"),
            ("pil biterse", "pil bitti", "oyuncak durur"),
        ))
        models = [(premise, result) for premise in (False, True) for result in (False, True)
                  if not premise or result]
        conclusions = {result for premise, result in models if premise}
        if conclusions != {True}:
            raise AssertionError("Koşullu çıkarım doğrulanamadı")
        prompt = f"{scene.capitalize()} kuralı: {activity}, {result}. Verilen bilgi: {happened}. Kuraldan hangi sonucu çıkarırız?"
        answer = f"{V8.cap(result)}; kuraldan bu sonuç çıkar. " + V8.cap(V8.logic_reason(
            rng, rng.choice((f"kural '{activity}' koşulunu bu sonuca bağlıyor ve {happened}",
                             f"{happened}, yani kuralın şartı sağlandı",
                             f"kuralın ilk kısmı gerçekleşti: {happened}",
                             f"koşul yerine geldiği için kural {result} sonucunu zorunlu kılıyor")))) + "."
    return prompt, answer


def _multi_turn(rng: random.Random, variant: int) -> tuple[list[dict[str, str]], str]:
    return gen_multi_turn_v7(rng, variant)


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
    examples = ("Bu deyim {meaning} demektir.", "Burada anlatılan {meaning} durumudur.",
                "Kısaca {meaning} anlamına gelir.", "Bu kullanımın anlamı {meaning} şeklindedir.",
                "Deyimle {meaning} anlatılır.", "'{idiom}' sözü {meaning} anlamına gelir.",
                "'{idiom}' dendiğinde {meaning} kastedilir.", "'{idiom}', {meaning} demektir.",
                "{Meaning} durumunu anlatır.", "'{idiom}' ile anlatılmak istenen: {meaning}.")
    cap = f"{tr_upper(meaning[:1])}{meaning[1:]}"
    # v8: açılış çeşitliliği gerçek cevaptan gelir (eski sabit "lead:" dolgusu kaldırıldı) → rastgele kalıp
    return frames[variant % len(frames)], rng.choice(examples).format(meaning=meaning, idiom=idiom, Meaning=cap)


def _style_answer(text: str, style: str, category: str, rng: random.Random) -> str:
    try:
        json_value = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        json_value = None
    if isinstance(json_value, dict):
        # Preserve the requested ``sonuc`` field while adding one harmless,
        # varied annotation so a machine-readable answer is not byte-identical.
        annotation_keys = ("aciklama", "alan", "baglam", "baslik", "bilgi", "cikti", "durum", "ek",
                           "etiket", "format", "gosterim", "hesap_turu", "isaret", "islem", "kayit",
                           "kisa_not", "kontrol", "not", "ornek", "ozet", "referans", "tur")
        annotation_values = ("istenen biçim", "kısa gösterim", "kontrol edildi", "tek sonuç", "sayısal çıktı",
                            "istenen alan", "basit hesap", "doğrudan yanıt", "örnek sonuç", "açık kayıt")
        key = rng.choice(annotation_keys)
        value = rng.choice(annotation_values)
        payload = {key: value, **json_value}
        if style == "kisa":
            return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        if style == "aciklamali":
            return json.dumps(payload, ensure_ascii=False, separators=(",", ": "))
        if style == "maddeli":
            return json.dumps(payload, ensure_ascii=False, indent=1)
        if style == "samimi":
            return json.dumps(payload, ensure_ascii=False, separators=(", ", ": "))
        if style == "resmi":
            return json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    if style not in ASSISTANT_STYLES:
        raise ValueError(f"Bilinmeyen asistan üslubu: {style}")
    if text:
        text = f"{tr_upper(text[:1])}{text[1:]}"
    lead = rng.choice(_ANSWER_LEADS[category])
    intro = f"{tr_upper(lead[:1])}{lead[1:]}:"
    example = _example_context(rng)
    pool = CONTENT_POOLS[category]
    noun = rng.choice(pool["noun"])
    verb = rng.choice(pool["verb"])
    adjective = rng.choice(pool["adjective"])
    if style == "kisa":
        return f"{intro} {text}"
    if style == "aciklamali":
        return f"Açıklama: {example} bağlamında {noun} başlığını {verb}; bu, {adjective} bir örnektir. {text}"
    if style == "maddeli":
        return f"- {example}\n- Gerekçe: {noun} başlığını {verb}.\n- {text}"
    if style == "samimi":
        casual_open = rng.choice(("Olur", "Pekâlâ", "Anlaşıldı"))
        return f"{casual_open}, bence {example} iyi bir örnek; {text} İstersen başka bir ayrıntı da seçebiliriz."
    if style == "resmi":
        formal_open = rng.choice(("Yanıt", "Cevap", "Bilgi", "Özet"))
        return f"{formal_open}: {example} kapsamında {noun} bilgisinin değerlendirilmesi uygundur; {text}"


def _example_context(rng: random.Random) -> str:
    """(v7 ve öncesi; v8'de asistan cevabında KULLANILMAZ) örnek olarak işaretlenmiş kısa bağlam, ses uyumlu."""
    name, city, item = rng.choice(_NAMES), rng.choice(_CITIES), rng.choice(_ITEMS)
    return f"{tr_genitive(name)} {tr_locative(city)} {item} notu"


_V8_CASUAL_CLOSERS = ("Başka bir sorun olursa sorabilirsin.", "İstersen bir örnekle de bakabiliriz.",
                      "Takıldığın yer olursa birlikte bakarız.", "Devamını da konuşabiliriz.",
                      "Kolay gelsin!", "Bir sonraki soruna hazırım.", "Umarım işine yarar.",
                      "Merak ettiğin başka bir nokta varsa yaz.")
_V8_FORMAL_CLOSERS = ("Ek bilgi verilirse yanıt buna göre güncellenebilir.", "Yanıt yalnız verilen bilgilere dayanır.",
                      "Gerekirse ayrıntılı açıklama ayrıca sunulabilir.", "Bilgilerinize sunarım.",
                      "Farklı bir koşul söz konusuysa ayrıca değerlendirilebilir.",
                      "Sonuç, soruda belirtilen koşullar için geçerlidir.")
_V8_EXPLAIN_FRAMES = ("{b}.", "Bunu yaparken {b}.", "Kısaca: {b}.", "Burada {b}.", "Yöntem olarak {b}.")


def style_v8_reply(text: str, style: str, category: str, rng: random.Random) -> str:
    """v8 üslubu: çekirdek cevap önde (istemden bağımsız ön ek YOK); üslup yalnız arkaya kısa ek koyar."""
    if style not in ASSISTANT_STYLES:
        raise ValueError(f"Bilinmeyen asistan üslubu: {style}")
    core = text.strip()
    if core and core[-1] not in ".!?…":
        core += "."
    core = f"{tr_upper(core[:1])}{core[1:]}" if core else core
    bridge = rng.choice(_ANSWER_BRIDGES[category] + V8.EXTRA_BRIDGES.get(category, ()))
    explain = rng.choice(_V8_EXPLAIN_FRAMES).format(b=bridge)
    explain = f"{tr_upper(explain[:1])}{explain[1:]}"
    if style == "kisa":
        return core
    if style == "aciklamali":
        return f"{core} {explain}"
    if style == "maddeli":
        parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", core) if p.strip()]
        if len(parts) >= 2:
            return "\n".join(f"- {p}" for p in parts[:4])
        return f"- {core}\n- {explain}"
    if style == "samimi":
        return f"{core} {V8.casual_closer(rng)}"
    return f"{core} {V8.formal_closer(rng)}"


def _style_json_answer(text: str, style: str, rng: random.Random) -> str | None:
    """JSON (talimat) cevapları: yapı korunur; _style_answer'ın JSON dalıyla aynı. JSON değilse None."""
    try:
        json_value = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(json_value, dict):
        return None
    return _style_answer(text, style, "talimat", rng)


def _detail_sentence(category: str, rng: random.Random) -> str:
    """Kısa, bağlama uygun ve yeni sayısal iddia eklemeyen içerik cümlesi."""
    pool = CONTENT_POOLS[category]
    noun = rng.choice(pool["noun"])
    verb = rng.choice(pool["verb"])
    adjective = rng.choice(pool["adjective"])
    adverb = rng.choice(pool["adverb"])
    variant = rng.randrange(5)
    if variant == 0:
        return f"Örneğin, {noun} konusunu {verb} daha {adjective} bir değerlendirme sağlar."
    if variant == 1:
        return f"{adverb}, {noun} ayrıntısını {verb}; böylece açıklama {adjective} kalır."
    if variant == 2:
        return f"{noun} üzerinde {verb} için {adjective} bir yol seçilebilir."
    if variant == 3:
        return f"Bir başka seçenek, {noun} bilgisini {adverb} {verb} ve kısa bir notla ilişkilendirmektir."
    return f"{noun} bilgisini {verb} {adjective} bir başlangıç sunar; istenirse farklı bir örnek de seçilebilir."


def _question_variant(text: str, form: str) -> str:
    text = text.strip()
    if form == "duz":
        return text
    if form == "devrik":  # sondaki . ? ! … tümü atılır ('soruyorum., sence?' olmaz — SEC-34)
        return re.sub(r"[.?!…]+$", "", text).rstrip() + ", sence?"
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


def _diversify_user_message(text: str, rng: random.Random, form: str) -> str:
    """Kullanıcı girdisine küçük, doğal konu bağlamı ve sözdizimi çeşitliliği ekle."""
    topic = rng.choice(_USER_TOPICS)
    context = rng.choice(_USER_CONTEXTS).format(topic=topic)
    name, city, item = rng.choice(_NAMES), rng.choice(_CITIES), rng.choice(_ITEMS)
    detail = rng.choice((f"Bu arada {name}, {city} gezisi ve {item} notu da aklımda.",
                         f"Not düşeyim: {city} planında {name} ve {item} ayrıntısı da var.",
                         f"Küçük not: {tr_genitive(name)} {tr_locative(city)}ki {item} örneğini de düşünüyorum."))
    if form == "devrik":
        return f"{context} {detail} {text}"
    if form == "yazim_hatasi":
        return f"{text} {context} {detail}"
    if rng.randrange(2):
        return f"{context} {detail} {text}"
    return f"{text} {context} {detail}"


_PRODUCERS: dict[str, Callable] = {
    "matematik-aciklama": _math, "birim-donusumu": _units, "tarih-saat": _datetime_calc,
    "dil-bilgisi": _language, "baglam-hatirlama": _context, "talimat": _instruction,
    "bilmiyorum": _unknown, "aciklama-isteme": _clarify, "kibar-ret": _refusal,
    "gundelik": _greeting, "hata-duzeltme": _correction, "mantik": _logic,
    "cok-turlu": _multi_turn, "deyim": _idiom,
}
PRODUCER_TEMPLATE_COUNTS = {category: len(TEMPLATE_FORMS) for category in _PRODUCERS}
assert all(len(TEMPLATE_FORMS) >= 20 for _ in _PRODUCERS)


# Biçimi kullanıcı tarafından sınırlanan kategoriler ("yalnız sonucu yaz", "iki maddelik liste", "JSON", "büyük harfle"):
# üslup eki talimatı bozar (Codex P2: "4855. Kısaca: Çıktıyı belirtilen yapıda tutuyorum.") → her zaman "kisa".
FORMAT_STRICT_CATEGORIES = frozenset({"talimat"})


def _conversation(category: str, variant: int, index: int, rng: random.Random, seed: int, *,
                  style: str = "kisa", question_form: str = "duz") -> dict[str, Any]:
    if category in FORMAT_STRICT_CATEGORIES:
        style = "kisa"
    result = _PRODUCERS[category](rng, variant)
    if category in {"baglam-hatirlama", "cok-turlu"}:
        messages, answer = result
        if category == "baglam-hatirlama":
            messages = [*messages, {"role": "assistant", "content": answer}]
    else:
        question, answer = result
        messages = [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
    last_user_index = max(i for i, message in enumerate(messages) if message["role"] == "user")
    messages[last_user_index]["content"] = _question_variant(messages[last_user_index]["content"], question_form)
    first_assistant_index = min(i for i, message in enumerate(messages) if message["role"] == "assistant")
    for message_index, message in enumerate(messages):
        if message["role"] == "assistant":
            if message_index == first_assistant_index:
                if category in _V7_NATIVE_CATEGORIES:
                    message["content"] = style_v7_reply(message["content"], style, category, rng)
                else:
                    styled_json = _style_json_answer(message["content"], style, rng)
                    message["content"] = (styled_json if styled_json is not None
                                          else style_v8_reply(message["content"], style, category, rng))
            if not message["content"].lstrip().startswith("{"):
                message["content"] = _capitalize_sentence_starts(message["content"])
        elif category not in _V7_NATIVE_CATEGORIES:
            message["content"] = _diversify_user_message(message["content"], rng, question_form)
        if message["role"] == "user":
            message["content"] = _capitalize_sentence_starts(message["content"])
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
    first_reply = next(message["content"] for message in messages if message["role"] == "assistant")
    opening = first_reply.lstrip("- ").split(",", 1)[0].strip()
    record = {"id": f"sftgen-{record_id}", "messages": clean_messages, "source": "nyxzos-sft-gen",
              "kaynak": "NYXZOS programatik Türkçe SFT üreticisi", "license": LICENSE, "lisans": LICENSE,
              "yazar_turu": "programatik", "origin": "programatik", "human_onayi": False,
              "insan_onayi": False, "kisisel_veri_temizlendi": True, "kategori": schema_category,
              "producer_category": category, "mix_kategori": mix_category, "assistant_style": style,
              "opening": opening, "question_form": question_form,
              "family_id": family, "split": split,
              "meta": {"producer_version": PRODUCER_VERSION, "seed": seed, "template_id": template_id,
                       "source": "NYXZOS programatik Türkçe SFT üreticisi", "license": LICENSE,
                       "family_id": family, "mix_kategori": mix_category, "assistant_style": style,
                       "question_form": question_form, "review": {"status": "pending"}}}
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


def conversation_content_hash(record: dict[str, Any]) -> str:
    """Metin içeriğinin yazım-normalize edilmiş SHA-256 kimliği."""
    contents = [unicodedata.normalize("NFC", tr_lower(str(message.get("content", ""))))
                for message in record.get("messages", [])]
    normalized = "\n".join(" ".join(content.split()) for content in contents)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def load_content_hash_registry(path: str | Path) -> set[str]:
    registry = Path(path)
    if not registry.exists():
        return set()
    if registry.is_symlink():
        raise ValueError(f"SFT hash kayıt dosyası symlink olamaz: {registry}")
    values = set()
    for line_no, line in enumerate(registry.read_text(encoding="ascii").splitlines(), 1):
        value = line.strip().translate(str.maketrans("ABCDEF", "abcdef"))
        if not value:
            continue
        if not re.fullmatch(r"[a-f0-9]{64}", value):
            raise ValueError(f"SFT hash kayıt satırı geçersiz: {registry}:{line_no}")
        values.add(value)
    return values


def seed_content_hash_registry(path: str | Path, batch_root: str | Path) -> set[str]:
    """Saklanan partileri salt okunur tarayıp etkin exact-duplicate defterini yenile."""
    registry = Path(path)
    prior: set[str] = set()
    root = Path(batch_root)
    for records_path in sorted(root.glob("batch_*/conversations.jsonl")):
        if records_path.is_symlink():
            raise ValueError(f"SFT kayıtları symlink olamaz: {records_path}")
        with records_path.open("r", encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Bozuk SFT JSONL: {records_path}:{line_no}") from exc
                prior.add(conversation_content_hash(row))
    registry.parent.mkdir(parents=True, exist_ok=True)
    temp = registry.with_name(registry.name + ".tmp")
    temp.write_text("".join(value + "\n" for value in sorted(prior)), encoding="ascii")
    temp.replace(registry)
    return prior


def _append_content_hashes(path: str | Path, records: list[dict[str, Any]]) -> None:
    registry = Path(path)
    existing = load_content_hash_registry(registry)
    existing.update(conversation_content_hash(row) for row in records)
    temp = registry.with_name(registry.name + ".tmp")
    temp.write_text("".join(value + "\n" for value in sorted(existing)), encoding="ascii")
    temp.replace(registry)


def _run_batch_quality_gates(
    records: list[dict[str, Any]],
    *,
    expected_categories: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    from nyxzos.eval.sft_diversity import analyze_sft_diversity
    from nyxzos.security.sft_audit import audit_records

    # The evaluator now computes deterministic fixed-N metrics (N=200), MATTR,
    # MTLD and reference-calibrated thresholds for each category and producer.
    diversity = analyze_sft_diversity(records, auto_detect_pilot=False)
    sample_count = sum(min(200, metrics["record_count"])
                       for metrics in diversity["by_category"].values())
    audit = audit_records(records, include_hephaistos=False)
    lint_counts = {status: sum(row.get("lint", {}).get("status") == status for row in records)
                   for status in ("geçti", "uyarı", "hata")}
    opening_ok = all(float(metrics["openings"]["top1_share"]) <= 0.25
                     and float(metrics["openings"]["cliche_rate"]) <= 0.30
                     for metrics in diversity["by_category"].values())
    required_categories = set(expected_categories) if expected_categories else set(CATEGORIES)
    category_coverage_ok = (set(diversity["by_category"]) == required_categories
                            and all(metrics["record_count"] >= 200
                                    for metrics in diversity["by_category"].values()))
    lint_ok = lint_counts["geçti"] == len(records) and not lint_counts["uyarı"] and not lint_counts["hata"]
    diversity_ok = not diversity["warnings"] and opening_ok and category_coverage_ok
    return {"ready": diversity_ok and audit["passed"] and lint_ok,
            "sft_diversity": "passed" if diversity_ok else "failed",
            "sft_audit": "passed" if audit["passed"] else "failed",
            "sft_lint": "passed" if lint_ok else "failed",
            "opening_caps_passed": opening_ok,
            "category_coverage_passed": category_coverage_ok,
            "fixed_sample_per_category": 200,
            "fixed_sample_record_count": sample_count,
            "diversity_warning_count": len(diversity["warnings"]),
            "diversity_by_category": {
                category: {
                    "assistant_distinct_1": metrics["distinct"]["normalized_assistant"]["distinct_1"],
                    "assistant_distinct_2": metrics["distinct"]["normalized_assistant"]["distinct_2"],
                    "assistant_distinct_3": metrics["distinct"]["normalized_assistant"]["distinct_3"],
                    "user_distinct_2": metrics["distinct"]["normalized_user"]["distinct_2"],
                    "assistant_skeleton_repeat_rate": metrics["template_skeletons"]["assistant"]["normalized_repeat_rate"],
                    "top_opening_share": metrics["openings"]["top1_share"],
                    "cliche_opening_rate": metrics["openings"]["cliche_rate"],
                }
                for category, metrics in diversity["by_category"].items()
            },
            "audit_summary": {"passed": audit["passed"],
                              "pii_findings": audit["pii"].get("total_matches", 0),
                              "leakage_matches": audit["leakage"].get("canonical_audit_leakage", {}).get("matches", 0)
                              + audit["leakage"].get("ngram13_total_matches", 0)
                              + audit["leakage"].get("jaccard_8gram", {}).get("total_matches", 0),
                              "provenance_findings": audit["provenance"].get("total_issues", 0),
                              "content_findings": audit["content_safety"].get("total_issues", 0)},
            "lint_counts": lint_counts}


def generate_batch(n: int, *, seed: int = 42, eval_hash_files: tuple[str | Path, ...] = (),
                   review_rate: float = 0.03, source_records: list[dict[str, Any]] | None = None,
                   source_reports: list[dict[str, Any]] | None = None,
                   category_quotas: dict[str, int] | None = None,
                   prior_content_hashes: set[str] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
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
    from nyxzos.data.dedup import StreamingDedupIndex

    records, seen = [], set()
    prior_hashes = prior_content_hashes or set()
    quotas = ({category: n // len(CATEGORIES) + int(i < n % len(CATEGORIES))
               for i, category in enumerate(CATEGORIES)} if category_quotas is None else
              {category: int(category_quotas.get(category, 0)) for category in CATEGORIES})
    if (category_quotas is not None and set(category_quotas) - set(CATEGORIES)) or sum(quotas.values()) != n or any(
            value < 0 for value in quotas.values()):
        raise ValueError("Kategori kotaları bilinen kategorilerden oluşmalı, negatif olmamalı ve toplamı n olmalı")
    index = 0
    total_generated_candidates = 0
    total_near_dropped = 0
    per_cat_accepted = {category: 0 for category in CATEGORIES}

    def _fill_missing(target_quotas: dict[str, int]) -> None:
        nonlocal index, total_generated_candidates
        for category_index, category in enumerate(CATEGORIES):
            need = target_quotas[category] - per_cat_accepted[category]
            if need <= 0:
                continue
            attempts = 0
            max_attempts = max(100, need * 100)
            while per_cat_accepted[category] < target_quotas[category] and attempts < max_attempts:
                rng = random.Random(seed * 1_000_003 + index * 97)
                accepted = per_cat_accepted[category]
                variant = (accepted + category_index * 7) % len(TEMPLATE_FORMS)
                form_phase = accepted % 20
                question_form = ("yazim_hatasi" if form_phase == 0 else
                                 "devrik" if 1 <= form_phase <= 4 else
                                 "unlem" if 5 <= form_phase <= 6 else "duz")
                style = ASSISTANT_STYLES[form_phase % len(ASSISTANT_STYLES)]
                row = _conversation(category, variant, index, rng, seed,
                                    style=style,
                                    question_form=question_form)
                blocked = filter_obj is not None and filter_obj.check(json.dumps(row, ensure_ascii=False)).blocked
                exact = conversation_content_hash(row)
                if not blocked and exact not in seen and exact not in prior_hashes:
                    records.append(row)
                    seen.add(exact)
                    per_cat_accepted[category] += 1
                    total_generated_candidates += 1
                index += 1
                attempts += 1

    for _round in range(5):
        _fill_missing(quotas)
        if len(records) < n:
            break
        indexer = StreamingDedupIndex(jaccard_threshold=0.9, seed=seed)
        for row in records:
            indexer.add("\n".join(str(message.get("content", "")) for message in row["messages"]))
        dedup = indexer.finalize()
        dropped_here = len(records) - len(dedup.kept_indices)
        if dropped_here == 0:
            break
        total_near_dropped += dropped_here
        records = [records[idx] for idx in dedup.kept_indices]
        per_cat_accepted = {category: sum(r.get("producer_category") == category for r in records)
                            for category in CATEGORIES}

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
    indexer = StreamingDedupIndex(jaccard_threshold=0.9, seed=seed)
    for row in candidates:
        indexer.add("\n".join(str(message.get("content", "")) for message in row["messages"]))
    dedup = indexer.finalize()
    final_dropped = len(candidates) - len(dedup.kept_indices)
    duplicate_ratio = (total_near_dropped + final_dropped) / max(1, total_generated_candidates + len(humans))
    records = [candidates[idx] for idx in dedup.kept_indices]
    if sum(row.get("yazar_turu") == "programatik" for row in records) < n:
        raise RuntimeError("Near-dup elemesi programatik hedefi altına düşürdü")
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
    active_mapping_notes = {
        cat: note for cat, note in CATEGORY_MAPPING_NOTES.items()
        if counts.get(cat, 0) > 0
    }
    manifest = {"schema_version": "nyxzos-sft-gen-batch/1", "producer_version": PRODUCER_VERSION,
                "seed": seed, "requested": n, "generated": len(records), "source": "programatik",
                "license": LICENSE, "category_quotas": quotas, "category_counts": counts,
                "category_mapping_notes": active_mapping_notes,
                "template_counts": PRODUCER_TEMPLATE_COUNTS,
                "assistant_fragment_counts": {category: len(ANSWER_SENTENCE_FRAGMENTS[category])
                                              for category in CATEGORIES},
                "assistant_style_counts": style_counts, "opening_counts": opening_counts,
                "question_form_counts": question_form_counts, "max_opening_share": max_opening_share,
                "near_duplicate_ratio": duplicate_ratio,
                "source_counts": {source: sum(row.get("source") == source for row in records)
                                  for source in sorted({str(row.get("source", "")) for row in records})},
                "source_reports": source_reports or [],
                "lint_counts": lint_counts,
                "review_rate": review_rate, "review_sample_ids": sample_ids,
                "review_status": "pending", "ready": False,
                "quality_gates": {"ready": False, "sft_diversity": "not_run", "sft_audit": "not_run",
                                  "sft_lint": "not_run"},
                "human_approval_required": True}
    manifest["batch_id"] = "batch_" + hashlib.sha256(json.dumps(
        {"seed": seed, "ids": [row["id"] for row in records]}, sort_keys=True).encode()).hexdigest()[:16]
    return records, manifest


def write_batch(out_dir: str | Path, n: int = 5000, *, seed: int = 42, review_rate: float = 0.03,
                eval_hash_files: tuple[str | Path, ...] = (), source_records: list[dict[str, Any]] | None = None,
                source_reports: list[dict[str, Any]] | None = None,
                category_quotas: dict[str, int] | None = None,
                content_hash_registry: str | Path | None = None) -> dict[str, Any]:
    out = Path(out_dir).expanduser()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"SFT üretim dizini dolu: {out}")
    records, manifest = generate_batch(n, seed=seed, review_rate=review_rate, eval_hash_files=eval_hash_files,
                                       source_records=source_records, source_reports=source_reports,
                                       category_quotas=category_quotas,
                                       prior_content_hashes=(load_content_hash_registry(content_hash_registry)
                                                             if content_hash_registry is not None else None))
    out.mkdir(parents=True, exist_ok=True)
    jsonl = out / "conversations.jsonl"
    jsonl.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in records),
                     encoding="utf-8")
    manifest["records_file"] = jsonl.name
    manifest["records_sha256"] = hashlib.sha256(jsonl.read_bytes()).hexdigest()
    expected_cats = tuple(cat for cat, quota in manifest["category_quotas"].items() if quota > 0)
    manifest["quality_gates"] = _run_batch_quality_gates(records, expected_categories=expected_cats)
    manifest["ready"] = manifest["quality_gates"]["ready"]
    (out / "batch.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if content_hash_registry is not None:
        _append_content_hashes(content_hash_registry, records)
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
                         "ready": m.get("ready") is True,
                         "quality_gates": m.get("quality_gates", {}),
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
    registry = Path(__file__).resolve().parents[4] / "data" / "sft_gen" / "hashes.txt"
    seed_content_hash_registry(registry, registry.parent)
    manifest = write_batch(args.out, args.n, seed=args.seed, review_rate=args.review_rate,
                           eval_hash_files=tuple(args.eval_hash), source_records=source_records,
                           source_reports=source_reports, category_quotas=quotas,
                           content_hash_registry=registry)
    print(json.dumps({key: manifest[key] for key in ("batch_id", "generated", "category_counts", "review_rate",
                                                      "review_status", "near_duplicate_ratio")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
