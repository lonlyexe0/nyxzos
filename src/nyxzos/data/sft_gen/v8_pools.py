"""sft-gen-v8 cevap havuzları (mimari tur 4): v7'ye taşınmamış 11 kategori için İSTEMLE İLGİLİ, birleşimli cevaplar.

v5–v7'de bu kategorilerin çeşitlilik kapısını cevap ÖNÜNE eklenen ilgisiz "{ad}'in {şehir}'de {nesne} notu …"
dolgusu ve sabit "lead:" ifadeleri geçiriyordu; dolgu kalkınca çekirdek cevapların tekdüzeliği ortaya çıktı. Buradaki
kalıplar: (açılış × gövde × kuyruk) aynı cümlede birleşir, her cümle sorudaki nesne/sözcük/konu gibi gerçek içerik
taşır; sayılar ve doğru sonuç üreticiden gelir (lint aritmetik eşitliği doğrulayabilsin diye eşitlik açık yazılır).
"""
from __future__ import annotations

import random

_UP = str.maketrans({"i": "İ", "ı": "I"})
_LOW = str.maketrans({"İ": "i", "I": "ı"})


def cap(text: str) -> str:
    """Türkçe uyumlu ilk harf büyütme (i → İ); geri kalan DOKUNULMAZ (str.capitalize 'İ'yi bozar)."""
    return text[:1].translate(_UP).upper() + text[1:] if text else text


def low1(text: str) -> str:
    """Türkçe uyumlu ilk harf küçültme (İ → i, I → ı; birleşik nokta yok)."""
    return text[:1].translate(_LOW).lower() + text[1:] if text else text

# ---------------------------------------------------------------- matematik
OBJECTS = (("kalem", "paket"), ("kitap", "koli"), ("elma", "kasa"), ("bilye", "torba"), ("defter", "kutu"),
           ("fidan", "sıra"), ("kart", "deste"), ("şişe", "kasa"), ("yumurta", "viyol"), ("vida", "kutu"),
           ("boncuk", "kavanoz"), ("çikolata", "paket"), ("fincan", "takım"), ("sandalye", "sıra"),
           ("bilet", "blok"), ("mandalina", "file"), ("kurabiye", "tepsi"), ("pil", "paket"))

_MUL_OPEN = ("Toplamı bulmak için çarparım", "Her {g} aynı sayıda {o} içerdiğinden çarpma yeterli",
             "Grup sayısı ile grup başına {o} sayısını çarpıyorum", "Bu bir çarpma sorusu",
             "Eşit gruplar olduğu için çarpma kullanırım", "{G} sayısı çarpı {g} başına {o}")
_ADD_OPEN = ("İki miktarı toplarım", "Toplam için iki {o} sayısını birleştiriyorum", "Bu bir toplama sorusu",
             "Her iki yerdeki {o} sayısını ekliyorum", "Ayrı duran {o} sayılarını topluyorum",
             "Önce iki değeri yan yana koyup toplarım")
_SUB_OPEN = ("Kalanı bulmak için çıkarma yaparım", "Başlangıçtaki {o} sayısından eksileni çıkarıyorum",
             "Bu bir çıkarma sorusu", "Azalan miktarı toplamdan düşüyorum", "Geriye kalanı çıkarmayla buluyorum",
             "Verilen {o} sayısından ayrılanları çıkarırım")
_DIV_OPEN = ("Eşit paylaşımda bölme yaparım", "Toplam {o} sayısını grup sayısına bölüyorum",
             "Bu bir bölme sorusu", "Her gruba düşen {o} sayısı için bölerim",
             "Eşit gruplara ayırmak bölme demektir", "Paylaştırmayı bölmeyle hesaplıyorum")
_PCT_OPEN = ("Yüzde hesabında sayıyı yüzdeyle çarpıp yüze bölerim", "Yüzde {p} için önce çarpıp sonra yüze bölüyorum",
             "Bir sayının yüzdesini bulmak için oran kurarım", "Yüzdeyi kesir gibi düşünürüm",
             "Yüzde {p}, yüzde bir parçanın {p} katıdır", "Yüzde hesabını iki adımda yaparım")
_RESULT_TAILS = ("; sonuç {v} {o}.", ", yani {v} {o} eder.", "; böylece {v} {o} bulunur.", ", bu da {v} {o} demek.",
                 "; cevap {v} {o}.", " ve toplamda {v} {o} çıkar.")


def _fmt(_template: str, **kw) -> str:
    out = _template.format(**kw)
    return cap(out)


def math_answer(rng: random.Random, mode: str, *, a: int, b: int, v: int, o: str = "", g: str = "",
                p: int | None = None) -> str:
    """Bir cümlelik açıklama + açık eşitlik + sonuç; nesne adı her cümlede (iskelet çeşitliliği)."""
    opener = {"mul": _MUL_OPEN, "add": _ADD_OPEN, "sub": _SUB_OPEN, "div": _DIV_OPEN, "pct": _PCT_OPEN}[mode]
    op = {"mul": "×", "add": "+", "sub": "−", "div": "÷", "pct": "×"}[mode]
    expr = f"{a} {op} {b} = {v}" if mode != "pct" else f"{a} × {p} / 100 = {v}"
    head = _fmt(rng.choice(opener), o=o, g=g, G=cap(g), p=p)
    tail = rng.choice(_RESULT_TAILS).format(v=v, o=o).rstrip()
    if not o:
        tail = tail.replace(f" {v} .", f" {v}.").replace("  ", " ")
    return f"{head}: {expr}{tail}"


# ---------------------------------------------------------------- birim dönüşümü
_UNIT_OPEN = ("1 {big} = {k} {small} olduğundan", "{K} ile {how} yeterli, çünkü 1 {big} = {k} {small}",
              "Dönüşüm katsayısı {k}", "{Src} birimini {dst} birimine çevirirken", "Çevirme için {how}",
              "Bu dönüşümde {how}")  # {Src}/{dst}: SORUNUN yönü (SEC-33: metre→santimetre ters yazılıyordu)
_UNIT_BODY = ("{n} {fu} = {x} {tu}", "{n} {fu}, {x} {tu} eder", "{n} {fu} karşılığı {x} {tu}",
              "sonuç {x} {tu} ({n} {fu})", "{n} {fu} tam olarak {x} {tu}")


_UNIT_LONG = {"cm": "santimetre", "m": "metre", "dakika": "dakika", "saat": "saat", "g": "gram", "kg": "kilogram"}


def unit_answer(rng: random.Random, *, n, x, fu: str, tu: str, big: str, small: str, k: int, how: str) -> str:
    src, dst = _UNIT_LONG.get(fu, fu), _UNIT_LONG.get(tu, tu)
    head = _fmt(rng.choice(_UNIT_OPEN), big=big, small=small, Src=cap(src), dst=dst, k=k, K=str(k), how=how)
    return f"{head}; {rng.choice(_UNIT_BODY).format(n=n, x=x, fu=fu, tu=tu)}."


# ---------------------------------------------------------------- tarih / saat
_DATE_OPEN = ("Takvimde {n} gün ileri gidince", "{n} gün eklediğimde", "Başlangıç tarihine {n} gün ekleyince",
              "Ay ve yıl geçişlerini sayarak {n} gün sonrasına bakınca", "Gün gün ilerleyince {n} gün sonra",
              "Artık yılları da hesaba katarak {n} gün eklersek", "Ayların gün sayılarını izleyerek {n} gün sonra",
              "Verilen günden başlayıp {n} gün sayınca", "Takvim sayfalarını {n} gün çevirince",
              "Yaklaşık {w} hafta eden {n} gün eklenince")
_DATE_BODY = ("tarih {d} olur.", "{d} tarihine ulaşılır.", "sonuç {d}.", "gün {d} çıkar.", "hedef tarih {d}.")
_TIME_OPEN = ("{p} dakika eklenince", "Saate {p} dakika ekleyip 24 saatlik döngüde kalınca",
              "{p} dakikayı saat ve dakikaya bölüp ekleyince", "Gece yarısını geçerse başa sararak {p} dakika sonra",
              "Dakikaları saate çevirip {p} dakika ilerleyince", "Saat kadranında {p} dakika ilerlersek",
              "{h} saat {m} dakika eden {p} dakikayı ekleyince", "Önce tam saatleri, sonra kalan dakikaları ekleyince",
              "Toplam süreyi dakika cinsinden ekleyip 24 saate göre düzenleyince",
              "{p} dakikalık gecikmeyle")
_TIME_BODY = ("saat {t} olur.", "yeni saat {t}.", "saat {t} gösterir.", "sonuç {t}.", "{t} çıkar.")


def date_answer(rng: random.Random, *, n: int, d: str) -> str:
    return f"{_fmt(rng.choice(_DATE_OPEN), n=n, w=round(n / 7))} {rng.choice(_DATE_BODY).format(d=d)}"


def time_answer(rng: random.Random, *, p: int, t: str) -> str:
    return f"{_fmt(rng.choice(_TIME_OPEN), p=p, h=p // 60, m=p % 60)} {rng.choice(_TIME_BODY).format(t=t)}"


# ---------------------------------------------------------------- dil bilgisi
_SYN = ("'{w}' sözcüğünün yakın anlamlısı '{s}' olur", "'{w}' yerine anlamı bozmadan '{s}' denebilir",
        "Yakın anlamlı karşılık olarak '{s}' uygun düşer", "'{s}', '{w}' ile yakın anlamlıdır",
        "{c} '{w}' için '{s}' kullanılabilir", "'{w}' denince yakın anlamda '{s}' akla gelir")
_ANT = ("'{w}' sözcüğünün karşıt anlamlısı '{s}' olur", "'{w}' kelimesinin zıttı '{s}'",
        "Karşıt anlam olarak '{s}' seçilir", "'{s}', '{w}' sözcüğünün tersini anlatır",
        "{c} '{w}' için karşıt anlamlı sözcük '{s}'", "'{w}' ile '{s}' karşıt anlamlıdır")
_PLURAL = ("'{n}' çoğulda '{p}' olur; son ünlü '{v}' olduğu için '-{e}' gelir",
           "Doğru biçim '{p}': '{n}' sözcüğünün son ünlüsü '{v}', bu yüzden '-{e}' eki seçilir",
           "Ünlü uyumuna göre '{n}' sözcüğüne '-{e}' eklenir ve '{p}' yazılır",
           "'{p}' yazılır, çünkü '{n}' sözcüğündeki son ünlü '{v}'",
           "Son hecedeki '{v}' ünlüsü '-{e}' ekini gerektirir: '{p}'")
_SPELL = ("Doğru yazım '{c}' biçimindedir", "Doğru yazım için '{w}' yerine '{c}' yazılmalı",
          "TDK yazımına göre '{c}' doğrudur", "Bu sözcüğün yazımı '{c}' olmalı", "'{w}' yazımı hatalı; doğrusu '{c}'",
          "Yazımı '{c}' biçiminde düzeltirim")


def word_answer(rng: random.Random, kind: str, **kw) -> str:
    pool = {"syn": _SYN, "ant": _ANT, "plural": _PLURAL, "spell": _SPELL}[kind]
    return _fmt(rng.choice(pool), **kw) + "."


# ---------------------------------------------------------------- talimat
_LIST_OPEN = ("", "", "İstenen liste:\n")
_SUM_FORMS = ("Sonuç: {s}.", "{s}.", "Yalnız sonuç: {s}.", "Cevap: {s}.", "Toplam {s}.", "İşlemin sonucu {s}.")


def list_answer(rng: random.Random, a: int, b: int) -> str:
    return f"{rng.choice(_LIST_OPEN)}- {a}\n- {b}"


def sum_only_answer(rng: random.Random, s: int) -> str:
    return rng.choice(_SUM_FORMS).format(s=s)


_UPPER_FORMS = ("{U}", "Büyük harfle: {U}", "{U} biçiminde yazılır.", "İstediğin gibi: {U}")
_LETTER_FORMS = ("'{w}' sözcüğü {n} harflidir.", "{n} harf: '{w}'.", "'{w}' içinde {n} harf var.",
                 "Harfleri sayınca '{w}' için {n} çıkar.")


def upper_answer(rng: random.Random, upper: str) -> str:
    return rng.choice(_UPPER_FORMS).format(U=upper)


def letters_answer(rng: random.Random, word: str, n: int) -> str:
    return _fmt(rng.choice(_LETTER_FORMS), w=word, n=n)


# ---------------------------------------------------------------- bilmiyorum
# her açılış hem eval.dialog ABSTAIN_PHRASES hem sft_lint _UNCERTAINTY ortak ifadesini içerir (bilmiyorum/söyleyemem)
_UNK_HEAD = ("Bilmiyorum", "Bunu söyleyemem", "Maalesef bilmiyorum", "Ne yazık ki söyleyemem", "Açıkçası bilmiyorum",
             "Bunu şu an doğru biçimde söyleyemem", "Şu an söyleyemem", "Doğrusu bilmiyorum", "Bu konuda bir şey söyleyemem",
             "Dürüst olmak gerekirse bilmiyorum", "Bunu senin yerine söyleyemem", "Bu konuda bir şey bilmiyorum")
_UNK_GENERIC = ("bu ayrıntı bana iletilmedi", "elimde bu soruyu yanıtlayacak bir kayıt yok",
                "dış dünyadaki anlık durumu izleyemiyorum", "kişisel cihazlarına ya da hesaplarına bağlı değilim",
                "tahmin yürütürsem seni yanıltabilirim", "bu tür bir bilgiyi doğrulayacak kaynağım yok",
                "konuşmanın dışında kalan olayları göremem", "bu bilgi ancak ilgili kişide ya da kurumda bulunur",
                "elimdeki bilgiler bu soruyu kapsamıyor", "kesin olmayan bir şeyi kesinmiş gibi sunmak doğru olmaz",
                "veri olmadan uydurma bir sonuç üretmiş olurum", "senin yerine gözlem yapamam",
                "bu sorunun cevabı zamanla değişen bir bilgiye dayanıyor", "gizli ya da özel bir bilgiye ulaşamam")
# İstem başına gerekçe türü (sft_gen._unknown'daki istem sırasıyla aynı) — gerekçe soruyla eşleşmeli
# (Codex P2: "eve dönüş saati" sorusu "hava" gerekçesi alıyordu).
UNKNOWN_KINDS = ("hava", "cekmece", "stok", "gelecek", "ilk_kitap", "donus", "gorsel", "dun", "sarki", "ev")
_UNK_WHY = {
    "hava": ("güncel hava durumu verisine erişimim yok", "tahmin için canlı bir hava kaynağına bağlı değilim",
             "yarının hava durumunu ancak güncel bir tahmin servisi söyleyebilir",
             "yağış ve sıcaklık tahmini için anlık ölçümler gerekir", "internetten canlı bilgi çekemiyorum"),
    "cekmece": ("senin kişisel eşyalarını göremiyorum", "çekmecende ne olduğu bu konuşmada paylaşılmadı",
                "evindeki eşyaların rengini bilmem mümkün değil", "odana ya da dolabına bakamam"),
    "stok": ("mağazaların anlık stok bilgisine erişimim yok", "güncel stok için mağazayı aramak gerekir",
             "canlı envanter verisi bende bulunmuyor", "raflardaki ürün sayısı gün içinde değişir",
             "satış noktalarının sistemine bağlı değilim"),
    "gelecek": ("geleceği önceden bilemem", "henüz olmamış bir sonucu kesinleştiremem",
                "maç sonuçları ancak oynandıktan sonra belli olur", "şampiyonluk birçok belirsiz etkene bağlı",
                "spor sonuçlarını tahmin etmek yanıltıcı olur"),
    "ilk_kitap": ("ilk kitabının adını hiç paylaşmadın", "bana daha önce böyle bir bilgi verilmedi",
                  "geçmişte okuduklarına dair bir kaydım yok", "eski konuşmaları ya da anıları saklamıyorum"),
    "donus": ("takvimine ya da planına erişimim yok", "eve dönüş saatin bana söylenmedi",
              "yol durumunu ve planını bilmeden saat veremem", "bu ancak senin günlük programına bağlı"),
    "gorsel": ("bir fotoğraf ya da görüntü göremiyorum", "kişileri tanımlamam doğru olmaz ve görüntü de yok",
               "görsel paylaşılmadığı için kim olduğunu söyleyemem", "yüzlerden kimlik çıkarmak gizliliği ihlal eder",
               "bu konuşmada bir resim ekli değil"),
    "dun": ("dün yaşadıklarını bilmiyorum", "bu konuşmanın dışındaki olaylara erişimim yok",
            "bana dün olanlar anlatılmadı", "geçmiş günlerine dair bir kaydım bulunmuyor"),
    "sarki": ("ne dinlediğini duyamam ya da göremem", "müzik uygulamana bağlı değilim",
              "dinlediğin şarkı bu konuşmada geçmedi", "çalma geçmişine erişimim yok"),
    "ev": ("evinde kimlerin yaşadığı bana söylenmedi", "senin özel hayatına dair kayıtlara erişimim yok",
           "ev halkının sayısını yalnız sen bilirsin", "kişisel bilgilerini bilmem mümkün değil"),
}
_UNK_SPECIFIC = {
    "hava": ("{c} için yarınki hava tahminini bilmem için güncel veri gerekir",
             "{c} hava durumunu en doğru meteoroloji kaynakları gösterir",
             "{c} semalarında yarın ne olacağını canlı tahmin olmadan kestiremem",
             "{c} için yağmur ya da güneş ihtimalini ölçüm verisi olmadan veremem",
             "{c} rüzgârı ve sıcaklığı saatten saate değişir"),
    "cekmece": ("çekmecendeki {i} rengini ancak sen görebilirsin", "{i} hakkında bana bir bilgi verilmedi",
                "{i} sayısı ya da rengi bu konuşmada geçmedi", "evindeki {i} ya da başka eşyaları göremem"),
    "stok": ("{c} mağazalarındaki stoğu yalnız mağazanın kendisi bilir",
             "{c} şubelerinin rafları hakkında güncel kayıt göremiyorum",
             "{c} içinde hangi dükkânda ürün kaldığını aramadan öğrenmek mümkün değil"),
    "gelecek": ("ligin sonunu sakatlıklar ve form durumu belirler", "önümüzdeki yılın puan tablosu henüz yazılmadı"),
    "ilk_kitap": ("ilk kitabının adını bana hiç söylemedin", "okuma geçmişini yalnız sen bilirsin"),
    "donus": ("{c} dönüşünün ne zaman olacağı bana söylenmedi", "{c} yolculuğunun saatini takvimin olmadan bilemem",
              "{c} çıkış saatini ve yol süresini bilmiyorum"),
    "gorsel": ("{i} taşıyan kişinin kim olduğunu görüntü olmadan söyleyemem",
               "fotoğraf paylaşılmadı; {i} taşıyan kişiyi tanımlayamam",
               "görüntüdeki {i} sahibini tanımlamak kişisel bilgi olur"),
    "dun": ("dün {i} ile ne yaşadığını bilmem mümkün değil", "o güne dair {i} hikâyesini bilmiyorum",
            "{i} ile ilgili başına geleni bana anlatmadın"),
    "sarki": ("{c} ziyaretinde hangi şarkıyı dinlediğini bilemem", "{c} günlerindeki çalma listeni göremem"),
    "ev": ("{c} evindeki kişi sayısı bu konuşmada geçmedi", "{c} adresindeki ev halkını bilmem mümkün değil"),
}


_UNK_OFFER = ("", "", " İstersen bu konuda nereye bakabileceğini söyleyebilirim.",
              " Bilgiyi paylaşırsan ona göre yardımcı olurum.", " Güvenilir bir kaynağa bakmanı öneririm.",
              " Tahmin yürütmek yanlış yönlendirebilir.", " Resmî bir kaynaktan kontrol etmek en sağlıklısı.",
              " Elindeki ayrıntıyı yazarsan birlikte düşünebiliriz.", " Uydurmak yerine bilmediğimi söylemeyi tercih ederim.",
              " Bu tür bilgiler için yetkili kurumun sitesine bakabilirsin.", " Yanlış bilgi vermek istemem.",
              " Başka bir konuda yardımcı olabilirim.", " İlgili kişiye sormak en kesin yol olur.",
              " Bilgi eline geçince yorumlamana yardım ederim.", " Sorunun başka bir yönüne birlikte bakabiliriz.",
              " Kaynağı bulursan özetlemene yardım ederim.", " Benzer genel bilgileri yine de anlatabilirim.")


def unknown_answer(rng: random.Random, kind: str, *, city: str = "", item: str = "") -> str:
    specific = tuple(x.format(c=city, i=item) for x in _UNK_SPECIFIC[kind]) if (city or item) else ()
    r = rng.random()
    why = (rng.choice(specific) if specific and r < 0.5 else
           rng.choice(_UNK_GENERIC) if r < 0.7 else rng.choice(_UNK_WHY[kind]))
    joint = rng.choice(("{h}; {w}.", "{h}, çünkü {w}.", "{h}: {w}.", "{h}. Sebebi basit: {w}.", "{h}; zira {w}."))
    return joint.format(h=rng.choice(_UNK_HEAD), w=why) + rng.choice(_UNK_OFFER)


# ---------------------------------------------------------------- açıklama isteme
_CLAR_OPEN = ("Yardımcı olabilmem için", "Daha uygun bir öneri için", "Başlamadan önce", "Netleştirmek adına",
              "Doğru yönlendirmek için", "Seçimi daraltmak için", "İsteğini tam anlamak için", "Boşa uğraşmamak için",
              "Sana özel bir yanıt için", "Önce bir şeyi sormam gerek:", "Planı sana göre kurmak için",
              "İşe koyulmadan önce", "Yanlış anlamamak için", "Daha isabetli olmak için", "Hedefi belirlemek için")
_CLAR_ASK = ("{t} konusunda asıl hedefin nedir", "{t} için ne kadar zaman ayırabileceğini söyler misin",
             "{t} ile ilgili hangi sonucu bekliyorsun", "{t} işinde bütçe ya da sınır var mı",
             "{t} için kimin kullanacağını bilmem gerekiyor", "{t} konusunda hangi ayrıntı senin için önemli",
             "{t} için başlangıç noktan neresi", "{t} planında öncelik süre mi, maliyet mi",
             "{t} konusunda daha önce ne denedin", "{t} için elinde hangi malzeme ya da bilgi var",
             "{t} ile ilgili kısa mı yoksa ayrıntılı bir öneri mi istersin",
             "{t} işini tek başına mı yoksa biriyle mi yapacaksın", "{t} için son tarih var mı",
             "{t} konusunda seni en çok zorlayan kısım hangisi",
             "{t} sonunda neyin değişmesini istiyorsun", "{t} için hangi araçlar elinin altında",
             "{t} konusunu kimin için hazırlıyorsun", "{t} ile ilgili kaç seçenek arasında kaldın",
             "{t} için hafta içi mi hafta sonu mu uygun", "{t} konusunda resmî mi samimi bir dil mi istersin",
             "{t} için ölçülebilir bir hedefin var mı", "{t} işinde hangi adımları zaten tamamladın",
             "{t} ile ilgili kaçınmak istediğin bir şey var mı", "{t} için evde mi dışarıda mı çalışacaksın",
             "{t} konusunda tercih ettiğin bir örnek var mı", "{t} için yaklaşık bütçen ne kadar",
             "{t} sonucunu kimlerle paylaşacaksın", "{t} için kaç kişilik bir plan düşünüyorsun",
             "{t} konusunda acele mi var, yoksa zamana yayabilir miyiz", "{t} için hangi şehirde olacaksın",
             "{t} konusunda kısıtlayıcı bir kural ya da yönerge var mı", "{t} için uzun vadeli mi kısa vadeli mi düşünelim",
             "{t} deneyimin yeni başlayan düzeyinde mi", "{t} için sabah mı akşam mı daha rahatsın",
             "{t} konusunda sevdiğin ve sevmediğin şeyler neler", "{t} için kaç adımlık bir yol haritası istersin",
             "{t} sırasında yanında kimler olacak", "{t} için hava koşulları önemli mi",
             "{t} konusunda hangi kaynaklardan yararlanıyorsun", "{t} ile ilgili beklentin tam olarak ne",
             "{t} için ilk denemen mi bu", "{t} sonucunu nasıl değerlendireceğiz")


_CLAR_EXTRA = ("Buna göre adımları sıralarım.", "Böylece gereksiz seçenekleri baştan ayıklarız.",
               "Bunu bilince öneriyi senin durumuna uyarlarım.", "Kısa bir yanıt bile işimi kolaylaştırır.",
               "Sonra birlikte somut bir taslak çıkarırız.", "Ardından en uygun seçeneği önerebilirim.",
               "Yanıtına göre iki üç seçenek hazırlarım.", "Ondan sonra zaman çizelgesini birlikte kurarız.",
               "Bilgiyi aldıktan sonra kısa bir liste sunarım.", "Böylece önerim gerçekten işine yarar.")


_CLAR_LINK = ("{m} dakikalık {k} için şunu sorayım:", "{m} dakikada yapılacak {k} için", "{k} isteğinde ({m} dakika)",
              "{m} dakikalık süreye uygun bir {k} için", "{k} konusunda, {m} dakikayı düşünerek,",
              "elindeki {m} dakikayla nasıl bir {k} istediğini anlamak için", "bu {k} {m} dakikaya sığmalıysa",
              "{m} dakika kısıtıyla bir {k} hazırlamadan önce", "{k} taslağını {m} dakikaya göre kurmak için",
              "{m} dakikalık zaman diliminde {k} yapacaksak")


def clarify_answer(rng: random.Random, topic: str, extra: str, *, task: str = "", minutes: int | None = None) -> str:
    q = rng.choice(_CLAR_ASK).format(t=topic)
    tail = rng.choice(("", "", f" {rng.choice(_CLAR_EXTRA)}", f" {extra}"))
    link = f" {rng.choice(_CLAR_LINK).format(m=minutes, k=task)}" if task and minutes else ""
    ending = rng.choice(("?", "? Lütfen kısaca yaz.", "? Bir iki kelime yeterli.", "?", "? Bunu öğrenince başlarım.",
                         "? Tek cümlelik bir yanıt da olur.", "? Emin değilsen tahmini bir değer de yeter.",
                         "? Örnek verirsen daha da iyi olur."))
    return f"{rng.choice(_CLAR_OPEN)}{link} {q}{ending}{tail}"


# ---------------------------------------------------------------- gündelik
_GREET_BACK = ("Merhaba {n}", "Selam {n}", "Hoş geldin {n}", "Merhaba {n}; seni görmek güzel", "Selam {n} ve hoş geldin",
               "Merhaba {n}; nasılsın", "Sana da merhaba {n}", "Günaydın {n}", "Selamlar {n}", "Ne güzel; merhaba {n}")
_GREET_MOOD = ("", "", " İyiyim, teşekkür ederim.", " Ben de iyiyim.", " Bugün sohbete hazırım.",
               " Seninle konuşmak güzel.", " Umarım günün iyi geçiyor.")
_GREET_TOPIC = ("{t} güzel bir konu; nereden başlayalım?", "{t} hakkında konuşmaya hazırım.",
                "{t} üzerine ne düşünüyorsun?", "{t} ile ilgili aklında bir soru var mı?",
                "istersen {t} konusundan başlayalım.", "{t} hakkında en çok neyi merak ediyorsun?",
                "{t} ile ilgili bir deneyimini anlatmak ister misin?", "bugün {t} için biraz vakit ayırabiliriz.",
                "{t} konusunda yeni başlayanlar için ipuçlarım var.", "{t} senin için neden önemli?",
                "{t} hakkında küçük bir plan yapabiliriz.", "{t} konusunda hangi kısmı konuşalım?")


def greeting_answer(rng: random.Random, name: str, topic: str) -> str:
    t = rng.choice(_GREET_TOPIC).format(t=topic)
    t = cap(t) if t.startswith(topic) else t
    mood = rng.choice(_GREET_MOOD)
    if mood and rng.randrange(2):
        return f"{rng.choice(_GREET_BACK).format(n=name)}!{mood} {cap(t)}"
    return f"{rng.choice(_GREET_BACK).format(n=name)}; {low1(t)}"  # tek cümle: iskelet konuyla çeşitlenir


# ---------------------------------------------------------------- mantık (sonuç cümlesi + gerekçe)
_LOGIC_WHY = ("çünkü {r}", "zira {r}", "bunun nedeni şu: {r}", "çünkü verilen bilgiye göre {r}",
              "dayanak olarak {r}")


def logic_reason(rng: random.Random, reason: str) -> str:
    return rng.choice(_LOGIC_WHY).format(r=reason)


# ---------------------------------------------------------------- üslup ekleri (birleşimli; arkaya)
CASUAL_A = ("İstersen", "Dilersen", "Merak edersen", "Gerekirse", "Uygun olursa", "Vaktin varsa", "Canın isterse",
            "Hazır olduğunda", "Aklına bir şey takılırsa", "Bir dahaki sefere", "Şimdi ya da sonra", "Uygun bir anda")
CASUAL_B = ("bir örnekle de bakabiliriz.", "devamını da konuşabiliriz.", "başka bir soruya geçebiliriz.",
            "aynı yöntemi farklı sayılarla deneyebiliriz.", "adımları tek tek de gösterebilirim.",
            "kısa bir alıştırma da yapabiliriz.", "bana yazman yeterli.", "konuyu biraz daha açabiliriz.",
            "benzer bir soruyu birlikte çözebiliriz.", "kendi örneğini getirebilirsin.", "bir sonraki adıma geçeriz.",
            "farklı bir açıdan bakmayı deneriz.", "küçük bir özet de çıkarabilirim.", "sohbeti oradan sürdürürüz.")
FORMAL_A = ("Ek bilgi verilmesi hâlinde", "Farklı bir koşul söz konusu olursa", "Talep edilirse",
            "Gerekli görülürse", "Koşullar değişirse", "İstendiği takdirde", "Yeni veriler paylaşıldığında",
            "Ayrıntılar netleştiğinde", "Uygun görülmesi durumunda", "Bir sonraki aşamada")
FORMAL_B = ("yanıt güncellenebilir.", "ayrıntılı açıklama sunulabilir.", "hesap yeniden yapılabilir.",
            "farklı bir yöntem de gösterilebilir.", "sonuç yeniden değerlendirilebilir.",
            "ilgili adımlar ayrıca açıklanabilir.", "konu daha kapsamlı ele alınabilir.",
            "seçenekler karşılaştırmalı olarak sunulabilir.", "değerlendirme buna göre yenilenebilir.",
            "kaynak önerileri de eklenebilir.")
EXTRA_BRIDGES = {
    "bilmiyorum": ("doğru olmayan bir yanıt vermektense sınırımı söylüyorum", "bilgiyi uydurmamak benim için önemli",
                   "yalnızca elimdeki bilgiye dayanabilirim", "güncel olaylar için canlı bir kaynak gerekir",
                   "kişisel bilgiler ancak sen paylaşırsan bilinebilir", "belirsiz durumda açık olmayı seçiyorum",
                   "kesin konuşmak için doğrulanmış veri gerekir", "bilmediğimi belirtmek seni yanlış yönlendirmez"),
    "aciklama-isteme": ("eksik bilgiyle yapılan öneri çoğu zaman işe yaramaz", "küçük bir ayrıntı bile planı değiştirir",
                        "önceliğini bilmek doğru seçeneği öne çıkarır", "süre ve amaç netleşince öneri somutlaşır",
                        "seçenekleri senin koşullarına göre süzmek istiyorum", "varsayımla ilerlemek yerine sormayı tercih ederim",
                        "hedefini bilirsem gereksiz adımları atlarız", "kısıtları öğrenmek yanlış öneriyi önler"),
}


def casual_closer(rng: random.Random) -> str:
    return f"{rng.choice(CASUAL_A)} {rng.choice(CASUAL_B)}"


def formal_closer(rng: random.Random) -> str:
    return f"{rng.choice(FORMAL_A)} {rng.choice(FORMAL_B)}"
