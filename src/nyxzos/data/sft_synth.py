"""LLM'siz, programatik günlük Türkçe çok turlu sohbet JSONL üreticisi."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
from pathlib import Path
from typing import Callable, Sequence


def locative(word: str, *, proper: bool = False) -> str:
    """Türkçe bulunma hâli: son ünlü uyumu + sert ünsüz benzeşmesi."""
    if not word:
        raise ValueError("word boş olamaz")
    vowels = "aıouâ"
    last_vowel = next((char.lower() for char in reversed(word) if char.lower() in "aıoueiöüâîû"), "e")
    suffix_vowel = "a" if last_vowel in vowels else "e"
    suffix_consonant = "t" if word[-1].lower() in "fstkçşhp" else "d"
    return word + ("'" if proper else "") + suffix_consonant + suffix_vowel


def dative(word: str, *, proper: bool = False) -> str:
    """Türkçe yönelme hâli (-e/-a; ünlüyle bitende kaynaştırma y)."""
    if not word:
        raise ValueError("word boş olamaz")
    last_vowel = next((char.lower() for char in reversed(word) if char.lower() in "aıoueiöüâîû"), "e")
    suffix = "a" if last_vowel in "aıouâ" else "e"
    apostrophe = "'" if proper else ""
    buffer = "y" if word[-1].lower() in "aıoueiöü" else ""
    return word + apostrophe + buffer + suffix


def with_li(word: str, *, proper: bool = False) -> str:
    """Türkçe aitlik/sıfat eki (-lı/-li/-lu/-lü)."""
    if not word:
        raise ValueError("word boş olamaz")
    last_vowel = next((char.lower() for char in reversed(word) if char.lower() in "aıoueiöüâîû"), "e")
    suffix = {"a": "lı", "ı": "lı", "o": "lu", "u": "lu", "e": "li", "i": "li", "ö": "lü", "ü": "lü",
              "â": "lı", "î": "li", "û": "lu"}[last_vowel]
    return word + ("'" if proper else "") + suffix


NAMES = ("Aylin", "Deniz", "Ece", "Cem", "Elif", "Mert", "Duru", "Can", "Selin", "Emre")
CITIES = ("Ankara", "İzmir", "İstanbul", "Bursa", "Antalya", "Trabzon", "Konya", "Eskişehir")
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
}


def _vocative(name: str, sentence: str) -> str:
    first = sentence.split(maxsplit=1)[0].strip(".,!?:;") if sentence else ""
    proper_words = set(NAMES) | set(CITIES) | set(EXPERTS)
    base = first.split("'", 1)[0]
    continuation = sentence if first in proper_words or base in proper_words or not sentence else sentence[0].lower() + sentence[1:]
    return f"{name}, {continuation}"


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
        family_id, topic, builder = rng.choice(scenarios)
        turn_count = rng.randint(min_turns, max_turns)
        first_user, first_assistant = builder(rng)
        if rng.random() < 0.45:
            first_user = _vocative(rng.choice(NAMES), first_user)
        elif rng.random() < 0.25:
            first_user = "Bir konuda danışabilir miyim? " + first_user
        messages = [{"role": "user", "content": first_user},
                    {"role": "assistant", "content": first_assistant}]
        followups = FOLLOWUPS[topic]
        for _turn in range(1, turn_count):
            user_text, assistant_text = rng.choice(followups)
            if "{name}" in user_text:
                user_text = user_text.format(name=rng.choice(NAMES))
            if rng.random() < 0.3:
                user_text = _vocative(rng.choice(NAMES), user_text)
            messages.extend([{"role": "user", "content": user_text},
                             {"role": "assistant", "content": assistant_text}])
        records.append({"messages": messages, "family_id": family_id, "topic": topic,
                        "origin": "programatik"})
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
