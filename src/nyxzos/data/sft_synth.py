"""LLM'siz, programatik günlük Türkçe çok turlu sohbet JSONL üreticisi."""
from __future__ import annotations

import argparse
import contextvars
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Callable, Sequence


_ACTIVE_SUFFIX_AUDIT: contextvars.ContextVar[list[dict[str, str]] | None] = contextvars.ContextVar(
    "sft_synth_suffix_audit", default=None
)


def check_vowel_harmony(stem: str, form: str, suffix: str, *, proper: bool = False) -> bool:
    """Ek biçimini gövdenin son ünlüsüne göre doğrula; desteklenen ekler: locative/dative/li."""
    if not stem:
        return False
    vowels = "aıoueiöüâîû"
    last_vowel = next((char.lower() for char in reversed(stem) if char.lower() in vowels), "e")
    apostrophe = "'" if proper else ""
    if suffix == "locative":
        final_consonant = "t" if stem[-1].lower() in "fstkçşhp" else "d"
        vowel = "a" if last_vowel in "aıouâ" else "e"
        expected = stem + apostrophe + final_consonant + vowel
    elif suffix == "dative":
        vowel = "a" if last_vowel in "aıouâ" else "e"
        buffer = "y" if stem[-1].lower() in "aıoueiöü" else ""
        expected = stem + apostrophe + buffer + vowel
    elif suffix == "li":
        li_suffix = {"a": "lı", "ı": "lı", "o": "lu", "u": "lu", "e": "li", "i": "li",
                     "ö": "lü", "ü": "lü", "â": "lı", "î": "li", "û": "lu"}[last_vowel]
        expected = stem + apostrophe + li_suffix
    else:
        return False
    return form == expected


def _audit_suffix(stem: str, form: str, suffix: str, proper: bool) -> str:
    if not check_vowel_harmony(stem, form, suffix, proper=proper):
        raise ValueError(f"Ünlü uyumu hatası: {stem!r} + {suffix} -> {form!r}")
    audit = _ACTIVE_SUFFIX_AUDIT.get()
    if audit is not None:
        audit.append({"stem": stem, "form": form, "suffix": suffix, "proper": str(proper).lower()})
    return form


def check_generated_suffixes(records: Sequence[dict]) -> bool:
    """Üretimde denetlenmiş her ek biçimini tekrar doğrula."""
    return all(
        check_vowel_harmony(item["stem"], item["form"], item["suffix"], proper=item["proper"] == "true")
        for record in records for item in record.get("suffix_audit", [])
    )


def locative(word: str, *, proper: bool = False) -> str:
    """Türkçe bulunma hâli: son ünlü uyumu + sert ünsüz benzeşmesi."""
    if not word:
        raise ValueError("word boş olamaz")
    vowels = "aıouâ"
    last_vowel = next((char.lower() for char in reversed(word) if char.lower() in "aıoueiöüâîû"), "e")
    suffix_vowel = "a" if last_vowel in vowels else "e"
    suffix_consonant = "t" if word[-1].lower() in "fstkçşhp" else "d"
    form = word + ("'" if proper else "") + suffix_consonant + suffix_vowel
    return _audit_suffix(word, form, "locative", proper)


def dative(word: str, *, proper: bool = False) -> str:
    """Türkçe yönelme hâli (-e/-a; ünlüyle bitende kaynaştırma y)."""
    if not word:
        raise ValueError("word boş olamaz")
    last_vowel = next((char.lower() for char in reversed(word) if char.lower() in "aıoueiöüâîû"), "e")
    suffix = "a" if last_vowel in "aıouâ" else "e"
    apostrophe = "'" if proper else ""
    buffer = "y" if word[-1].lower() in "aıoueiöü" else ""
    return _audit_suffix(word, word + apostrophe + buffer + suffix, "dative", proper)


def with_li(word: str, *, proper: bool = False) -> str:
    """Türkçe aitlik/sıfat eki (-lı/-li/-lu/-lü)."""
    if not word:
        raise ValueError("word boş olamaz")
    last_vowel = next((char.lower() for char in reversed(word) if char.lower() in "aıoueiöüâîû"), "e")
    suffix = {"a": "lı", "ı": "lı", "o": "lu", "u": "lu", "e": "li", "i": "li", "ö": "lü", "ü": "lü",
              "â": "lı", "î": "li", "û": "lu"}[last_vowel]
    return _audit_suffix(word, word + ("'" if proper else "") + suffix, "li", proper)


NAMES = ("Aylin", "Deniz", "Ece", "Cem", "Elif", "Mert", "Duru", "Can", "Selin", "Emre",
         "Ayşe", "Mehmet", "Zeynep", "Fatma", "Mustafa", "Yusuf", "Merve", "Burak", "Buse", "Kerem",
         "Defne", "Arda", "Ada", "Eylül", "Ömer", "Aslı", "Baran", "Ceren", "İrem", "Kaan",
         "Lara", "Sude", "Eren", "Yağmur", "Berk", "Naz", "Ozan", "Pınar", "Umut", "Gökçe",
         "Denizhan", "Sena", "Bora", "Nehir", "Tolga", "Melis", "Ege", "İlayda", "Onur", "Beste",
         "Gizem", "Serkan", "Derya", "Hakan", "Esra", "Volkan", "Cansu", "Barış", "İpek", "Emir")
CITIES = ("Adana", "Adıyaman", "Afyonkarahisar", "Ağrı", "Amasya", "Ankara", "Antalya", "Artvin", "Aydın",
          "Balıkesir", "Bilecik", "Bingöl", "Bitlis", "Bolu", "Burdur", "Bursa", "Çanakkale", "Çankırı",
          "Çorum", "Denizli", "Diyarbakır", "Edirne", "Elazığ", "Erzincan", "Erzurum", "Eskişehir", "Gaziantep",
          "Giresun", "Gümüşhane", "Hakkâri", "Hatay", "Isparta", "Mersin", "İstanbul", "İzmir", "Kars", "Kastamonu",
          "Kayseri", "Kırklareli", "Kırşehir", "Kocaeli", "Konya", "Kütahya", "Malatya", "Manisa", "Kahramanmaraş",
          "Mardin", "Muğla", "Muş", "Nevşehir", "Niğde", "Ordu", "Rize", "Sakarya", "Samsun", "Siirt", "Sinop",
          "Sivas", "Tekirdağ", "Tokat", "Trabzon", "Tunceli", "Şanlıurfa", "Uşak", "Van", "Yozgat", "Zonguldak",
          "Aksaray", "Bayburt", "Karaman", "Kırıkkale", "Batman", "Şırnak", "Bartın", "Ardahan", "Iğdır",
          "Yalova", "Karabük", "Kilis", "Osmaniye", "Düzce")
WEATHER = ("güneşli", "bulutlu", "yağmurlu", "serin", "rüzgârlı")
MEALS = ("mercimek çorbası", "sebzeli makarna", "omlet", "pilav", "yoğurtlu salata", "menemen")
HOBBIES = ("kitap okumak", "yürüyüş yapmak", "resim çizmek", "müzik dinlemek", "bahçeyle uğraşmak", "satranç oynamak")
PLACES = ("kütüphane", "müze", "durak", "market", "park")
EXPERTS = {
    "Nyx": "ana beyin; isteği anlar ve uygun uzmana yönlendirir",
    "Kalliope": "Türkçe ve İngilizce dil uzmanı",
    "Urania": "matematik uzmanı",
    "Mnemosyne": "NYXZOS'un bellek modülü",
    "Pandora": "NYXZOS'un merak modülü",
    "Atlas": "fizik uzmanı olarak planlanmıştır; henüz eğitilmemiştir",
    "Hephaistos": "kodlama uzmanı olarak planlanmıştır; henüz eğitilmemiştir",
    "Gaia": "dünya modeli uzmanı olarak planlanmıştır; henüz eğitilmemiştir",
}

TOPIC_CONTEXT = {
    "selamlasma": "günlük sohbet", "hal_hatir": "günlük yaşam", "hava": "hava durumu",
    "yemek": "yemek", "okul": "okul ve öğrenme", "is": "iş yaşamı", "hobi": "hobiler",
    "yol_tarifi": "yol tarifi", "alisveris": "alışveriş", "nezaket": "nezaket",
    "basit_bilgi": "uzmanlar", "spor": "spor", "muzik": "müzik", "kitap": "kitaplar",
    "seyahat": "seyahat", "teknoloji": "temel teknoloji", "aile": "aile", "hayvan": "hayvanlar",
    "mevsim": "mevsimler", "sehir": "şehirler",
}

Scenario = tuple[str, str, Callable[[random.Random], tuple[str, str]]]


def _scenarios() -> list[Scenario]:
    scenarios: list[Scenario] = []
    for i, template in enumerate((
        lambda r: (f"Merhaba, ben {r.choice(NAMES)}. Nasılsın?", "Merhaba! Teşekkür ederim, yardımcı olmaya hazırım."),
        lambda r: (f"Selam! Bugün nasılsın, {r.choice(NAMES)}?", "İyiyim, teşekkür ederim. Senin günün nasıl geçiyor?"),
        lambda r: ("Günaydın! Güne nasıl başlayalım?", "Günaydın! Önce bugün yapmak istediklerini sıralayabiliriz."),
        lambda r: ("İyi akşamlar, biraz sohbet edebilir miyiz?", "İyi akşamlar. Elbette, hangi konudan konuşalım?"),
        lambda r: ("Merhaba! Sen kimsin?", "Merhaba, ben Kalliope. Türkçe ve İngilizce sohbetlerde yardımcı olurum."),
    )):
        scenarios.append((f"selamlasma-{i:02d}", "selamlasma", template))

    for i, template in enumerate((
        lambda r: (f"{r.choice(NAMES)} bugün biraz yorgunum.", "Üzüldüm. İstersen biraz dinlenebilir veya kısa bir mola verebilirsin."),
        lambda r: ("Moralim biraz düşük. Ne yapabilirim?", "Bunu duyduğuma üzüldüm. Güvendiğin biriyle konuşmak iyi gelebilir."),
        lambda r: ("Bugün güzel bir haber aldım, çok mutluyum!", "Harika, sevincini paylaştığın için teşekkür ederim!"),
    )):
        scenarios.append((f"hal-hatir-{i:02d}", "hal_hatir", template))

    for i, template in enumerate((
        lambda r: (f"{locative(r.choice(CITIES), proper=True)} hava nasıl?", "Anlık hava durumunu bilmiyorum; güncel tahmine bakmanı öneririm."),
        lambda r: (f"Yarın {locative(r.choice(CITIES), proper=True)} yağmur yağacak mı?", "Geleceğe dönük hava tahminine erişimim yok; güvenilir bir hava durumu kaynağını kontrol et."),
        lambda r: (f"Hava {r.choice(WEATHER)} olursa dışarı çıkarken ne giyeyim?", "Hava tahminini bilmiyorum; rahat ve katmanlı giyinmek işe yarayabilir."),
        lambda r: (f"{r.choice(CITIES)} için hava durumunu söyler misin?", "Güncel hava verisine erişemiyorum, bu yüzden kesin bilgi veremem."),
    )):
        scenarios.append((f"hava-{i:02d}", "hava", template))

    for i, template in enumerate((
        lambda r: ("Akşam için kolay bir yemek önerir misin?", f"{r.choice(MEALS).capitalize()} deneyebilirsin; evdeki malzemelere göre uyarlayabilirsin."),
        lambda r: (f"{r.choice(MEALS).capitalize()} yapacağım. Yanına ne iyi gider?", "Yanına basit bir salata veya yoğurt ekleyebilirsin."),
        lambda r: ("Yemek hazırlamak için az vaktim var.", "Kolay bir tarif için elindeki malzemeleri yazarsan seçenek önerebilirim."),
        lambda r: ("Vejetaryen bir akşam yemeği fikri verir misin?", f"{r.choice(MEALS).capitalize()} uygun olabilir; içeriğini tercihine göre seç."),
    )):
        scenarios.append((f"yemek-{i:02d}", "yemek", template))

    for i, template in enumerate((
        lambda r: ("Ders çalışmaya nereden başlamalıyım?", "Konuları küçük parçalara ayırıp kısa bir çalışma planı yapabilirsin."),
        lambda r: (f"{r.choice(NAMES)}, sınava hazırlanıyorum. Nasıl plan yapayım?", "Önce sınav tarihini ve konuları belirle; sonra düzenli tekrar aralıkları koy."),
        lambda r: ("Okuduğum metni daha iyi nasıl hatırlarım?", "Kendi cümlelerinle kısa notlar çıkarıp aralıklı tekrar yapmayı deneyebilirsin."),
        lambda r: ("Bir ödevim var ve nereden başlayacağımı bilmiyorum.", "Ödev yönergesini okuyup işi küçük adımlara bölmek iyi bir başlangıç olur."),
    )):
        scenarios.append((f"okul-{i:02d}", "okul", template))

    for i, template in enumerate((
        lambda r: ("İşlerimi gün içinde nasıl daha iyi düzenlerim?", "Öncelikleri belirleyip yapılacakları kısa bir listeye yazabilirsin."),
        lambda r: (f"{r.choice(NAMES)}, toplantıya hazırlanıyorum. Ne yapmalıyım?", "Amacı ve gündem maddelerini önceden not etmek hazırlığı kolaylaştırır."),
        lambda r: ("Çalışırken dikkatim dağılıyor.", "Kısa çalışma aralıkları ve küçük molalar denemek yardımcı olabilir."),
        lambda r: ("Bugün çok işim var, hangisinden başlayayım?", "Acil ve önemli olanları ayırıp tek bir küçük işle başlayabilirsin."),
    )):
        scenarios.append((f"is-{i:02d}", "is", template))

    for i, template in enumerate((
        lambda r: (f"Boş zamanımda {r.choice(HOBBIES)} istiyorum.", "Kulağa keyifli geliyor. Küçük bir zaman aralığı ayırarak başlayabilirsin."),
        lambda r: ("Yeni bir hobi bulmak istiyorum. Nasıl seçeyim?", "Merak ettiğin birkaç etkinliği deneyip hangisinden keyif aldığını gözlemleyebilirsin."),
        lambda r: (f"{r.choice(HOBBIES).capitalize()} için başlangıç önerin var mı?", "Önce temel bir kaynak veya başlangıç rehberi seçip kısa sürelerle pratik yap."),
        lambda r: ("Hafta sonu evde sakin bir etkinlik önerir misin?", f"{r.choice(HOBBIES).capitalize()} sakin bir seçenek olabilir."),
    )):
        scenarios.append((f"hobi-{i:02d}", "hobi", template))

    for i, template in enumerate((
        lambda r: (f"{dative(r.choice(PLACES))} nasıl gidebilirim?", "Başlangıç noktanı ve bulunduğun şehri bilmiyorum; bunları yazarsan yardımcı olmaya çalışırım."),
        lambda r: (f"Yakındaki {r.choice(PLACES)} nerede?", "Konumunu göremiyorum; bulunduğun yeri paylaşırsan yol tarifi konusunda yardımcı olabilirim."),
        lambda r: (f"{r.choice(CITIES)} içinde toplu taşımayla yol tarifi verir misin?", "Güncel güzergâh bilgim yok; belediyenin ulaşım uygulamasını kontrol etmen daha doğru olur."),
        lambda r: (f"{dative(r.choice(PLACES))} yürüyerek kaç dakika sürer?", "Mesafeyi ve başlangıç noktanı bilmiyorum; bu yüzden süre tahmini veremem."),
    )):
        scenarios.append((f"yol-tarifi-{i:02d}", "yol_tarifi", template))

    for i, template in enumerate((
        lambda r: (f"{r.choice(MEALS).capitalize()} için alışveriş listesi yapabilir misin?", "Elbette. Tarifte kullanacağın malzemeleri yazarsan listeyi düzenleyebilirim."),
        lambda r: ("Bu ürünün güncel fiyatını biliyor musun?", "Güncel fiyatı bilmiyorum; mağazaya ve tarihe göre değişebilir."),
        lambda r: ("Markette temel bir alışverişi nasıl planlayayım?", "Önce ihtiyaçlarını kontrol edip liste hazırlayabilir, bütçeni de belirleyebilirsin."),
        lambda r: (f"{with_li(r.choice(CITIES))} yöresel bir ürün arıyorum.", "Belirli mağaza stoklarına erişemiyorum; ürün adını yerel mağazalarda arayabilirsin."),
    )):
        scenarios.append((f"alisveris-{i:02d}", "alisveris", template))

    for i, template in enumerate((
        lambda r: ("Çok teşekkür ederim, yardımcı oldun.", "Rica ederim. Başka bir konuda yardımcı olabilir miyim?"),
        lambda r: ("Lütfen bunu bir kez daha açıklar mısın?", "Elbette. Hangi kısmı açıklamamı istersin?"),
        lambda r: ("Kusura bakma, sözünü kestim.", "Sorun değil, devam edebilirsin."),
        lambda r: ("Şimdilik bu kadar, iyi günler.", "İyi günler, görüşmek üzere!"),
    )):
        scenarios.append((f"nezaket-{i:02d}", "nezaket", template))

    sport_facts = {
        "basketbol": "Basketbol, topu rakip takımın potasından geçirerek sayı kazanmayı amaçlayan bir takım oyunudur.",
        "futbol": "Futbol, iki takımın topu rakip kaleye göndererek gol aradığı bir takım oyunudur.",
        "voleybol": "Voleybolda takımlar topu file üzerinden karşı sahaya göndermeye çalışır.",
        "tenis": "Teniste oyuncular topu rakibin sahasına raketle gönderir.",
        "yüzme": "Yüzme, suda ilerlemeye dayalı bir spor dalıdır.",
        "satranç": "Satranç, iki oyuncunun taşlarla oynadığı bir strateji oyunudur.",
        "atletizm": "Atletizm; koşu, atlama ve atma gibi yarışmaları kapsar.",
        "bisiklet": "Bisiklet sporunda sporcu, pedalları çevirerek bisikleti hareket ettirir.",
    }
    for sport, fact in sport_facts.items():
        scenarios.append((f"spor-{sport}", "spor", lambda _r, s=sport, f=fact:
                          (f"{s.capitalize()} hakkında doğrulanabilir temel bir bilgi söyler misin?", f)))

    music_facts = {
        "piyano": "Piyanoda tuşlar, mekanizma aracılığıyla tellere vuran çekiçleri çalıştırır.",
        "gitar": "Gitarda ses, titreşen tellerden oluşur.",
        "keman": "Keman, yayla çalınabilen telli bir çalgıdır.",
        "flüt": "Flüt, üflemeli çalgılar ailesindedir.",
        "davul": "Davul, vurmalı çalgılar arasında yer alır.",
        "bağlama": "Bağlama, telli bir çalgıdır ve mızrapla da çalınabilir.",
    }
    for instrument, fact in music_facts.items():
        scenarios.append((f"muzik-{instrument}", "muzik", lambda _r, i=instrument, f=fact:
                          (f"{i.capitalize()} nasıl bir çalgıdır?", f)))

    for genre, description in (("roman", "uzun kurmaca anlatı biçimidir"),
                               ("şiir", "duygu ve düşüncelerin ölçülü veya serbest dizelerle anlatılabildiği edebî türdür"),
                               ("öykü", "genellikle romana göre daha kısa kurmaca anlatıdır"),
                               ("biyografi", "bir kişinin yaşamını anlatan yazı türüdür"),
                               ("masal", "olağanüstü ögeler içerebilen sözlü veya yazılı anlatı türüdür")):
        scenarios.append((f"kitap-{genre}", "kitap", lambda _r, g=genre, d=description:
                          (f"{g.capitalize()} nedir?", f"{g.capitalize()}, {d}.")))

    for i, template in enumerate((
        lambda r: (f"{r.choice(CITIES)} gezisi planlıyorum. Güncel sefer saatlerini biliyor musun?", "Güncel sefer saatlerine erişimim yok; taşıyıcının resmî bilgisini kontrol et."),
        lambda r: (f"{dative(r.choice(CITIES), proper=True)} giderken hangi belgeler gerekir?", "Gerekli belgeler güzergâha ve yolcunun durumuna göre değişebilir; resmî seyahat bilgisini kontrol et."),
        lambda r: ("Bir şehir gezisi için programı nasıl düzenleyeyim?", "İlgi duyduğun yerleri ve ulaşım aralıklarını önceden listeleyebilirsin."),
        lambda r: ("Haritada ölçek ne işe yarar?", "Harita ölçeği, haritadaki uzaklık ile gerçekteki uzaklık arasındaki oranı gösterir."),
        lambda r: ("Seyahat notlarımı nasıl toparlayabilirim?", "Tarih, konum ve kısa notlar için tek bir liste kullanabilirsin."),
    )):
        scenarios.append((f"seyahat-{i:02d}", "seyahat", template))

    tech_facts = {
        "web tarayıcısı": "Web tarayıcısı, web sayfalarını açıp görüntülemeye yarayan bir yazılımdır.",
        "klavye": "Klavye, bilgisayara metin ve komut girmek için kullanılan bir giriş aygıtıdır.",
        "fare": "Bilgisayar faresi, ekrandaki işaretçiyi hareket ettirmeye yarayan bir giriş aygıtıdır.",
        "yönlendirici": "Yönlendirici, ağlar arasında veri iletimini yönlendiren bir ağ aygıtıdır.",
        "dosya": "Dosya, bilgisayarda adlandırılmış veri birimidir.",
        "arama motoru": "Arama motoru, web içeriğini sorgulara göre bulmaya yardımcı olan bir hizmettir.",
    }
    for term, fact in tech_facts.items():
        scenarios.append((f"teknoloji-{term.replace(' ', '-')}", "teknoloji", lambda _r, t=term, f=fact:
                          (f"{t.capitalize()} ne işe yarar?", f)))

    for i, template in enumerate((
        lambda r: (f"Ailemle hafta sonu {r.choice(('masa oyunu', 'yemek', 'yürüyüş', 'sohbet'))} planlıyoruz. Fikir verir misin?", "Herkesin ilgisini sorup ortak bir etkinlik seçebilirsiniz."),
        lambda r: ("Aile içinde iş bölümü nasıl yapılabilir?", "Görevleri konuşup herkesin zamanına ve isteğine göre paylaşabilirsiniz."),
        lambda r: ("Aile büyüklerimin anlattıklarını unutmamak istiyorum.", "İzinleri varsa anlattıklarını kısa notlar halinde kaydedebilirsin."),
        lambda r: ("Aile üyelerimle bir gezi planını nasıl konuşayım?", "Tarih, bütçe ve herkesin tercihlerini birlikte gözden geçirebilirsiniz."),
    )):
        scenarios.append((f"aile-{i:02d}", "aile", template))

    animal_facts = {
        "kedi": "Kedi, memeli bir hayvandır.", "köpek": "Köpek, evcilleştirilmiş bir memeli hayvandır.",
        "yunus": "Yunuslar, suda yaşayan memeli hayvanlardır.", "arı": "Arılar, çiçeklerden nektar ve polen toplayabilir.",
        "kaplumbağa": "Kaplumbağalar, omurgalı hayvanlardır ve sert bir kabukları bulunur.",
        "penguen": "Penguenler kuştur; uçamaz ve yüzebilirler.",
        "kelebek": "Kelebekler, yaşam döngüsünde başkalaşım geçiren böceklerdir.",
    }
    for animal, fact in animal_facts.items():
        scenarios.append((f"hayvan-{animal}", "hayvan", lambda _r, a=animal, f=fact:
                          (f"{a.capitalize()} hakkında genel bir bilgi verir misin?", f)))

    for i, template in enumerate((
        lambda r: (f"{r.choice(('ilkbahar', 'yaz', 'sonbahar', 'kış'))} mevsiminde günler nasıl değişir?", "Mevsimlere göre gün uzunluğu ve hava koşulları değişir; değişimin yönü bulunduğun yarımküreye bağlıdır."),
        lambda r: ("Mevsimler neden oluşur?", "Mevsimler, Dünya'nın eksen eğikliği ve Güneş çevresindeki dolanımıyla ilişkilidir."),
        lambda r: ("Yıl içinde hava durumu mevsimlerle aynı şey midir?", "Hayır. Mevsim genel dönemdir; hava durumu kısa süreli atmosfer koşullarını anlatır."),
        lambda r: ("Mevsim değişince takvim de değişir mi?", "Takvim mevsimi oluşturmaz; mevsimler astronomik ve iklimsel döngülerle ilişkilidir."),
    )):
        scenarios.append((f"mevsim-{i:02d}", "mevsim", template))

    def city_country(r: random.Random) -> tuple[str, str]:
        city = r.choice(CITIES)
        return f"{city} hangi ülkededir?", f"{city}, Türkiye'de bulunan bir ildir."

    for i, template in enumerate((
        city_country,
        lambda r: (f"{r.choice(CITIES)} hakkında yerel ve güncel bilgi verir misin?", "Güncel yerel ayrıntıları bilmiyorum; belediyenin veya resmî kurumların kaynaklarına bakabilirsin."),
        lambda r: ("Türkiye'nin başkenti neresidir?", "Türkiye'nin başkenti Ankara'dır."),
        lambda r: ("Bir şehirde belediye ne tür bir kurumdur?", "Belediye, yerel hizmetler için görev yapan yerel yönetim kurumudur."),
        lambda r: (f"{r.choice(CITIES)} adını doğru yazdım mı?", "Şehir adını yazım kılavuzundan veya resmî yerel kaynaktan kontrol edebilirsin."),
    )):
        scenarios.append((f"sehir-{i:02d}", "sehir", template))

    for expert, description in EXPERTS.items():
        scenarios.append((f"uzman-{expert.lower()}", "basit_bilgi",
                          lambda _r, name=expert, desc=description: (f"{name} kimdir?", f"{name}, {desc}.")))
    return scenarios


SCENARIOS = _scenarios()
FOLLOWUPS: dict[str, tuple[tuple[str, str], ...]] = {
    "selamlasma": (("Teşekkür ederim, senin günün nasıl?", "Ben bir yapay zekâ asistanıyım; sohbet etmeye ve yardımcı olmaya hazırım."),
                   ("Bugün kısa bir sohbet iyi gelir.", "Elbette. İstersen gününün nasıl geçtiğini anlatabilirsin.")),
    "hal_hatir": (("Biraz konuşmak iyi geldi.", "Buna sevindim. İstersen aklındaki konuyu anlatabilirsin."),
                  ("Şimdi biraz dinleneceğim.", "Umarım dinlenmek iyi gelir. Kendine zaman ayır.")),
    "hava": (("Peki, hava durumunu nereden öğrenebilirim?", "Güncel tahmin için güvenilir bir meteoroloji kaynağına bakabilirsin."),
             ("Anladım, teşekkürler.", "Rica ederim.")),
    "yemek": (("Tarifi daha kolay hale getirebilir miyim?", "Evet, elindeki malzemelerle sadeleştirebilirsin."),
              ("Alerjim varsa ne yapmalıyım?", "Alerjin olan malzemeyi kullanma; gerekiyorsa sağlık uzmanına danış.")),
    "okul": (("Çalışmaya ara vermek gerekir mi?", "Evet, kısa molalar vermek odaklanmayı sürdürmeye yardımcı olabilir."),
             ("Teşekkür ederim, deneyeceğim.", "Rica ederim, kolay gelsin.")),
    "is": (("Günün sonunda ne yaptığımı gözden geçireyim mi?", "Kısa bir değerlendirme yarının işlerini planlamana yardımcı olabilir."),
           ("İyi fikir, teşekkürler.", "Rica ederim, işlerinde kolaylıklar.")),
    "hobi": (("Bunu haftada birkaç kez yapmayı düşünüyorum.", "Düzenli ama sürdürülebilir bir zaman belirlemek iyi bir başlangıçtır."),
             ("Yeni başlayan biri için sabırlı olmak zor mu?", "Yeni bir beceride ilerleme zaman alabilir; küçük adımlarla devam et.")),
    "yol_tarifi": (("Başlangıç noktamı yazarsam daha net olur mu?", "Evet, başlangıç noktası ve şehir bilgisi gerekir."),
                   ("Güncel ulaşım bilgisini kontrol edeceğim.", "İyi fikir; güzergâhlar zamanla değişebilir.")),
    "alisveris": (("Bütçemi de hesaba katacağım.", "İhtiyaç listesi ve bütçe belirlemek seçim yapmayı kolaylaştırır."),
                  ("Fiyatları karşılaştırmak mantıklı mı?", "Evet, ürün özelliklerini ve güncel fiyatları karşılaştırabilirsin.")),
    "nezaket": (("Çok naziksin, teşekkürler.", "Rica ederim."),
                ("Sonra tekrar görüşürüz.", "Görüşmek üzere, iyi günler.")),
    "basit_bilgi": (("Bunu anladım, teşekkürler.", "Rica ederim. Başka bir uzmanı da sorabilirsin."),
                    ("Daha fazla bilgi verir misin?", "Bildiğim çerçevede yardımcı olurum; emin olmadığım ayrıntıyı uydurmam.")),
    "spor": (("Kuralları nereden doğrulayabilirim?", "İlgili sporun resmî federasyonunun kural metni iyi bir kaynaktır."),
             ("Bunu başlangıç seviyesinde nasıl öğrenirim?", "Temel kuralları ve güvenilir başlangıç kaynaklarını sırayla inceleyebilirsin."),
             ("Bu etkinliğin güncel sonucunu biliyor musun?", "Güncel maç sonuçlarına erişimim yok; resmî sonuç sayfasını kontrol et.")),
    "muzik": (("Bu çalgının sesini nasıl öğrenebilirim?", "Çalgının temel tekniğini güvenilir bir başlangıç kaynağından inceleyebilirsin."),
              ("Bir orkestrada farklı çalgılar birlikte çalar mı?", "Evet, orkestrada farklı çalgı grupları birlikte müzik yapar."),
              ("Bir parçanın bestecisini nasıl doğrularım?", "Albüm notları veya yayınevi gibi güvenilir kaynaklara bakabilirsin.")),
    "kitap": (("Bu türde bir kitap seçmek için neye bakayım?", "Konu tanıtımını okuyup ilgi alanına ve yaş grubuna uygunluğunu kontrol edebilirsin."),
              ("Bir kitabın yazarını bilmiyorsan ne yaparsın?", "Emin olmadığım yazarı uydurmam; kitabın künye sayfasını kontrol etmek gerekir."),
              ("Kütüphane kataloğu ne işe yarar?", "Katalog, kütüphanedeki eserleri bulmaya ve konumlarını görmeye yardımcı olur.")),
    "seyahat": (("Güncel ulaşım bilgisini nereden kontrol edebilirim?", "Taşıyıcının veya ilgili resmî kurumun güncel duyurularına bakabilirsin."),
                ("Planım değişirse ne yapayım?", "Bilet koşullarını ve resmî değişiklik seçeneklerini kontrol et."),
                ("Bir gezi notunda neleri tutayım?", "Tarih, yer ve doğrulanmış ulaşım bilgilerini ayrı ayrı not edebilirsin.")),
    "teknoloji": (("Bu aygıt bozulursa önce ne yapayım?", "Önce kullanım kılavuzundaki güvenli temel kontrolleri incele."),
                  ("Bu terimi kısa bir örnekle açıklar mısın?", "Örneği hangi cihaz veya uygulama için istediğini söylersen daha net anlatabilirim."),
                  ("Güvenilir teknik bilgi nerede bulunur?", "Üreticinin resmî belgeleri ve güvenilir teknik kaynaklar iyi başlangıç noktalarıdır.")),
    "aile": (("Bu konuyu ailemle nasıl konuşabilirim?", "Sakin bir zamanda kendi ihtiyacını açıkça anlatıp diğerlerini de dinleyebilirsin."),
             ("Herkesin tercihi farklıysa ne yapalım?", "Seçenekleri birlikte konuşup ortak bir çözüm arayabilirsiniz."),
             ("Bir anıyı kaydetmek için izin gerekir mi?", "Başka kişilerin özel sözlerini paylaşmadan önce izinlerini almak iyi bir yaklaşımdır.")),
    "hayvan": (("Bu hayvanın türünü nasıl doğrularım?", "Güvenilir bir doğa rehberi veya uzman kaynağına başvurabilirsin."),
               ("Evcil hayvan bakımı hakkında kesin önerin var mı?", "Hayvanın türü ve durumu önemlidir; bakım konusunda veteriner kaynaklarını izlemek gerekir."),
               ("Hayvanlar hakkında çocuklara nasıl anlatayım?", "Gözlemleyebilecekleri özelliklerden başlayıp doğrulanmış bilgileri kısa anlatabilirsin.")),
    "mevsim": (("Bulunduğum yarımküre neden önemli?", "Kuzey ve güney yarımkürelerde mevsimler yılın karşıt dönemlerinde yaşanır."),
               ("Hava tahminiyle mevsim bilgisini ayırmalı mıyım?", "Evet. Mevsim uzun dönemli dönemleri, tahmin ise belirli günlerde beklenen havayı anlatır."),
               ("Mevsimlerin tarihleri her yerde aynı mıdır?", "Mevsim tanımları ve yerel iklim özellikleri bölgeye göre farklılık gösterebilir.")),
    "sehir": (("Şehirdeki güncel etkinlikleri biliyor musun?", "Güncel etkinlik takvimine erişimim yok; belediyenin duyurularına bakabilirsin."),
              ("Bir şehir hakkında doğrulanmış bilgiyi nerede bulurum?", "Belediye ve ilgili resmî kurumların kaynaklarını kontrol edebilirsin."),
              ("Şehir adı değişmiş olabilir mi?", "Emin değilsen güncel resmî idari kaynakta kontrol etmek gerekir.")),
}


def _vocative(name: str, sentence: str) -> str:
    first = sentence.split(maxsplit=1)[0].strip(".,!?:;") if sentence else ""
    proper_words = set(NAMES) | set(CITIES) | set(EXPERTS)
    base = first.split("'", 1)[0]
    continuation = sentence if first in proper_words or base in proper_words or not sentence else sentence[0].lower() + sentence[1:]
    return f"{name}, {continuation}"


def _contextual_user(text: str, name: str, city: str, rng: random.Random) -> str:
    city_at = locative(city, proper=True)
    variants = (
        f"{name}, {city_at}yken şunu merak ettim: {text}",
        f"{city_at} aklıma geldi, {name}: {text}",
        f"Ben {name}; {city_at} bunu düşünüyordum: {text}",
        f"{name} olarak sorayım; {city_at} şunu merak ettim: {text}",
    )
    return rng.choice(variants)


def unique_sentence_ratio(records: Sequence[dict], *, role: str | None = None) -> float:
    """Tekil cümlelerin mesajlara oranı; `role` verilirse yalnız o rolü ölçer."""
    sentences = [message["content"].strip() for record in records for message in record.get("messages", [])
                 if (role is None or message.get("role") == role) and message.get("content", "").strip()]
    return len(set(sentences)) / len(sentences) if sentences else 1.0


def question_answer_is_consistent(record: dict) -> bool:
    """İlk konu çiftiyle konuşma ve konu metadatasının tutarlı olduğunu doğrula."""
    check = record.get("qa_check", {})
    messages = record.get("messages", [])
    if len(messages) < 4 or check.get("topic") != record.get("topic"):
        return False
    return (check.get("question") in messages[2].get("content", "")
            and check.get("answer") in messages[3].get("content", "")
            and messages[2].get("role") == "user" and messages[3].get("role") == "assistant")


def assign_family_splits(family_ids: Sequence[str], *, val_ratio: float = 0.1,
                         test_ratio: float = 0.1, seed: int = 42) -> dict[str, str]:
    """Aynı şablon ailesini tek split'e atayan seed'li, tekrar üretilebilir eşleme."""
    if val_ratio < 0 or test_ratio < 0 or val_ratio + test_ratio >= 1:
        raise ValueError("val_ratio/test_ratio negatif olamaz ve toplamları 1'den küçük olmalı")
    families = sorted(set(str(fid) for fid in family_ids))
    mapping: dict[str, str] = {}
    for family in families:
        digest = hashlib.sha256(f"sft-synth:{seed}:{family}".encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:8], "big") % 10_000
        test_cut = int(round(test_ratio * 10_000))
        val_cut = test_cut + int(round(val_ratio * 10_000))
        mapping[family] = "test" if bucket < test_cut else ("val" if bucket < val_cut else "train")
    if len(families) >= 3:
        for missing in ("val", "test"):
            if (val_ratio if missing == "val" else test_ratio) > 0 and missing not in mapping.values():
                donors = [family for family in families if mapping[family] == "train"]
                if donors:
                    chosen = min(donors, key=lambda family: hashlib.sha256(f"fallback:{seed}:{missing}:{family}".encode()).digest())
                    mapping[chosen] = missing
        if "train" not in mapping.values():
            mapping[families[-1]] = "train"
    return mapping


def generate_conversations(n: int, *, seed: int = 42, min_turns: int = 2, max_turns: int = 6,
                           val_ratio: float = 0.1, test_ratio: float = 0.1) -> list[dict]:
    """SFT biçiminde, LLM kullanmadan günlük sohbet JSONL kayıtları üret."""
    if n < 0:
        raise ValueError("n >= 0 olmalı")
    if min_turns < 1 or max_turns < min_turns:
        raise ValueError("1 <= min_turns <= max_turns olmalı")
    rng = random.Random(seed)
    scenarios = SCENARIOS[:]
    records = []
    for _ in range(n):
        suffix_audit: list[dict[str, str]] = []
        audit_token = _ACTIVE_SUFFIX_AUDIT.set(suffix_audit)
        try:
            family_id, topic, builder = rng.choice(scenarios)
            turn_count = rng.randint(min_turns, max_turns)
            person, city = rng.choice(NAMES), rng.choice(CITIES)
            city_at = locative(city, proper=True)
            first_user, first_assistant = builder(rng)
            topic_phrase = TOPIC_CONTEXT[topic]
            intro_user = f"Ben {person}; {city_at} yaşıyorum. Bu sohbette {topic_phrase} hakkında konuşmak istiyorum."
            intro_assistant = f"Memnun oldum, {person}. {city} ve {topic_phrase} notunu aklımda tutacağım."
            contextual_question = _contextual_user(first_user, person, city, rng)
            contextual_answer = f"{person}, adını ve {city} notunu hatırlıyorum. {first_assistant}"
            messages = [
                {"role": "user", "content": intro_user},
                {"role": "assistant", "content": intro_assistant},
                {"role": "user", "content": contextual_question},
                {"role": "assistant", "content": contextual_answer},
            ]
            followups = FOLLOWUPS[topic]
            for _turn in range(2, turn_count):
                user_text, assistant_text = rng.choice(followups)
                if "{name}" in user_text:
                    user_text = user_text.format(name=person)
                messages.extend([
                    {"role": "user", "content": _contextual_user(user_text, person, city, rng)},
                    {"role": "assistant", "content": f"{person}, {assistant_text}"},
                ])
            record = {"messages": messages, "family_id": family_id, "topic": topic,
                      "origin": "programatik", "qa_check": {"topic": topic, "question": first_user,
                                                                  "answer": first_assistant},
                      "suffix_audit": suffix_audit}
            if not question_answer_is_consistent(record):
                raise ValueError(f"Tutarsız üretilmiş soru-cevap: {family_id}")
            records.append(record)
        finally:
            _ACTIVE_SUFFIX_AUDIT.reset(audit_token)
    from nyxzos.data.leakage import filter_generated_records
    records = filter_generated_records(records, lambda item: json.dumps(item, ensure_ascii=False, sort_keys=True))
    family_splits = assign_family_splits([row["family_id"] for row in records],
                                         val_ratio=val_ratio, test_ratio=test_ratio, seed=seed)
    for record in records:
        record["split"] = family_splits[record["family_id"]]
        record["meta"] = {"origin": "programatik", "family_id": record["family_id"],
                          "topic": record["topic"], "split": record["split"]}
    return records


def write_jsonl(records: Sequence[dict], path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp.{os.getpid()}")
    with tmp.open("w", encoding="utf-8", newline="\n") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    os.replace(tmp, out)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LLM'siz programatik Türkçe çok turlu sohbet üreticisi")
    parser.add_argument("--n", type=int, default=5000, help="Üretilecek sohbet sayısı")
    parser.add_argument("--seed", type=int, default=42, help="Tekrar üretilebilir tohum")
    parser.add_argument("--out", required=True, help="Çıktı JSONL yolu")
    parser.add_argument("--min-turns", type=int, default=2, help="En az kullanıcı-asistan tur çifti")
    parser.add_argument("--max-turns", type=int, default=6, help="En fazla kullanıcı-asistan tur çifti")
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    args = parser.parse_args(argv)
    records = generate_conversations(args.n, seed=args.seed, min_turns=args.min_turns,
                                      max_turns=args.max_turns, val_ratio=args.val_ratio,
                                      test_ratio=args.test_ratio)
    write_jsonl(records, args.out)
    summary = {"n": len(records), "seed": args.seed, "origin": "programatik",
               "split_counts": {name: sum(row["split"] == name for row in records)
                                for name in ("train", "val", "test")},
               "families": len({row["family_id"] for row in records}), "out": str(args.out)}
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
