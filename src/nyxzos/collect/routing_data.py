"""Deterministic synthetic routing utterances, grouped by template family."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

_NUMBER_WORDS_TR = {
    0: "sıfır", 1: "bir", 2: "iki", 3: "üç", 4: "dört", 5: "beş", 6: "altı",
    7: "yedi", 8: "sekiz", 9: "dokuz", 10: "on", 11: "on bir", 12: "on iki",
    13: "on üç", 14: "on dört", 15: "on beş", 16: "on altı", 17: "on yedi",
    18: "on sekiz", 19: "on dokuz", 20: "yirmi", 21: "yirmi bir", 30: "otuz",
    40: "kırk", 50: "elli", 100: "yüz",
}
_NUMBER_WORDS_EN = {
    0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six",
    7: "seven", 8: "eight", 9: "nine", 10: "ten", 11: "eleven", 12: "twelve",
    13: "thirteen", 14: "fourteen", 15: "fifteen", 16: "sixteen", 17: "seventeen",
    18: "eighteen", 19: "nineteen", 20: "twenty", 21: "twenty-one", 30: "thirty",
    40: "forty", 50: "fifty", 100: "one hundred",
}

# (family_id, intent, experts, template list)
_FAMILIES: tuple[tuple[str, str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("chat_tr_greeting", "chat", ("dil",), ("Merhaba, bugün nasılsın?", "Selam! Günün nasıl geçiyor?", "Biraz sohbet edelim mi?")),
    ("chat_tr_advice", "chat", ("dil",), ("Yeni bir hobi arıyorum, ne önerirsin?", "Akşam için güzel bir film önerir misin?", "Bu konuda ne düşünüyorsun?")),
    ("chat_tr_midname", "chat", ("dil",), ("Dün Atlas hakkında bir belgesel izledim, çok etkileyiciydi.", "Arkadaşım Urania'nın yeni kitabından söz etti, sen okudun mu?", "Kalliope bugün toplantıya geç kaldı, sonra özür diledi.")),
    ("chat_tr_number", "chat", ("dil",), ("Otobüsüm saat {n}:30'da geliyor, biraz bekleyeceğim.", "Bu hafta {n} kitap okudum ve çok keyif aldım.", "{n} gün sonra tatile çıkıyorum, heyecanlıyım.")),
    ("chat_en_greeting", "chat", ("dil",), ("Hello, how has your day been?", "Hi there! Want to chat for a bit?", "Good morning, what are you up to?")),
    ("chat_en_advice", "chat", ("dil",), ("Could you recommend a relaxing weekend activity?", "I am choosing a book for my trip. Any ideas?", "What do you think about learning a new hobby?")),
    ("chat_en_midname", "chat", ("dil",), ("I read an article about Atlas yesterday; it was fascinating.", "My friend mentioned Urania in a conversation, and I got curious.", "Kalliope arrived late to the meeting but apologized.")),
    ("expr_tr_add", "math_expr", ("mat",), ("{a} + {b} kaç eder?", "{a} ile {b} toplamı nedir?", "Hesaplar mısın: {a} artı {b}")),
    ("expr_tr_sub", "math_expr", ("mat",), ("{a} eksi {b} kaçtır?", "{a}'den {b} çıkarınca sonuç ne?", "Şunu hesapla: {a} - {b}")),
    ("expr_tr_mul", "math_expr", ("mat",), ("{a} çarpı {b} kaç eder?", "{a} x {b} = ?", "{a} ile {b}'yi çarpar mısın?")),
    ("expr_tr_div", "math_expr", ("mat",), ("{a} bölü {b} kaçtır?", "{a} / {b} sonucunu bul.", "{a} sayısını {b}'ye böl.")),
    ("expr_tr_words", "math_expr", ("mat",), ("{aw} artı {bw} kaç eder?", "{aw} ile {bw} toplamı nedir?", "{aw} + {bw} işlemini yap.")),
    ("expr_en_add", "math_expr", ("mat",), ("What is {a} plus {b}?", "Add {a} and {b}.", "Calculate: {a} + {b}")),
    ("expr_en_mul_words", "math_expr", ("mat",), ("What is {aw} times {bw}?", "Multiply {aw} by {bw}.", "{aw} multiplied by {bw}, please.")),
    ("word_tr_shopping", "math_word", ("mat", "dil"), ("Bir kalem {a} lira. {b} kalem kaç lira tutar?", "{a} liralık ürüne {b} lira indirim geldi; yeni fiyat kaç?")),
    ("word_tr_objects", "math_word", ("mat", "dil"), ("Bir kutuda {a} bilye var, {b} tanesini verdim. Kaç kaldı?", "{a} kişiye eşit olarak {b} kurabiye dağıtırsak kişi başı kaç düşer?")),
    ("word_tr_time", "math_word", ("mat", "dil"), ("Saatte {a} km giden araç {b} saatte kaç km gider?", "Yol {a} km, {b} kilometresini tamamladım. Ne kadar kaldı?")),
    ("word_tr_words", "math_word", ("mat", "dil"), ("{aw} kutunun her birinde {bw} top var. Toplam kaç top eder?", "{aw} liradan {bw} tane ürün aldım, toplam ne öderim?")),
    ("word_en_shopping", "math_word", ("mat", "dil"), ("A notebook costs {a} dollars. How much do {b} notebooks cost?", "There are {a} apples and {b} are eaten. How many remain?")),
    ("word_en_travel", "math_word", ("mat", "dil"), ("A bus travels {a} miles each hour. How far in {b} hours?", "Share {a} cards equally among {b} players. How many each?")),
    ("address_dil", "addressed:dil", ("dil",), ("@Kalliope {request}", "Kalliope, {request}", "Kalliope'ye sor: {request}")),
    ("address_mat", "addressed:mat", ("mat",), ("@Urania {request}", "Urania, {request}", "Urania'ya sor: {request}")),
    ("address_memory", "addressed:bellek", ("bellek",), ("@Mnemosyne {request}", "Mnemosyne, {request}", "Mnemosyne'ye sor: {request}")),
    ("address_curiosity", "addressed:merak", ("merak",), ("@Pandora {request}", "Pandora, {request}", "Pandora'ya sor: {request}")),
    ("not_yet_physics", "not_yet:fizik", (), ("@Atlas bana kuantum fiziğini açıkla.", "Atlas, yerçekimi nasıl çalışır?", "Atlas'a sor: ışık neden kırılır?")),
    ("not_yet_code", "not_yet:kod", (), ("@Hephaistos bir Python fonksiyonu yaz.", "Hephaistos, bu kodu düzenler misin?", "Hephaistos'a sor: döngü nasıl kurulur?")),
    ("not_yet_world", "not_yet:dunya", (), ("@Gaia bu bölgenin iklimini anlat.", "Gaia, dünya modeliyle şehirleri karşılaştır.", "Gaia'ya sor: bu harita ne gösteriyor?")),
    ("memory_remember", "memory_cmd", ("bellek",), ("/hatirla {fact}", "Bunu hatırla: {fact}", "Unutma, {fact}")),
    ("memory_forget", "memory_cmd", ("bellek",), ("/unut {query}", "Şunu hafızadan sil: {query}", "Bu bilgiyi unut: {query}")),
    ("memory_search", "memory_cmd", ("bellek",), ("/bellek {query}", "Hafızamda {query} hakkında ne var?", "Daha önce {query} ile ilgili ne söylemiştim?")),
)

_FACTS = ("Ankara Türkiye'nin başkentidir.", "Mavi bisikletim depoda duruyor.", "Kedimin adı Zeytin.",
          "Yarın saat üçte kütüphaneye gideceğim.", "En sevdiğim çiçek papatyadır.")
_QUERIES = ("Ankara", "bisiklet", "kedimin adı", "kütüphane planım", "çiçek tercihim")
_REQUESTS = ("şu fikri açıklar mısın?", "buna kısa bir yanıt verir misin?", "yardımcı olabilir misin?",
             "bu konuda ne düşünüyorsun?")
_EMOJI = ("", " 🙂", " 🤔", " ✨", " 😅")


def _number(rng: random.Random, *, english: bool = False) -> tuple[str, str]:
    value = rng.choice((2, 3, 4, 5, 7, 8, 10, 12, 15, 18, 20, 21, 30, 42, 100))
    words = _NUMBER_WORDS_EN if english else _NUMBER_WORDS_TR
    as_words = rng.random() < 0.45
    return (words.get(value, str(value)) if as_words else str(value), words.get(value, str(value)))


def _render(template: str, rng: random.Random, family_id: str) -> str:
    english = "_en_" in family_id or family_id.startswith("expr_en") or family_id.startswith("word_en")
    a, aw = _number(rng, english=english)
    b, bw = _number(rng, english=english)
    text = template.format(a=a, b=b, aw=aw, bw=bw, n=rng.choice((3, 5, 8, 12, 21)),
                           request=rng.choice(_REQUESTS), fact=rng.choice(_FACTS), query=rng.choice(_QUERIES))
    if rng.random() < 0.16:
        # Typo injection is limited to a non-command word; labels remain untouched.
        words = text.split()
        names = {"kalliope", "urania", "mnemosyne", "pandora", "atlas", "hephaistos", "gaia"}
        candidates = [i for i, word in enumerate(words)
                      if len(word.strip(".,!?;:@/")) > 4 and not word.startswith("/")
                      and not word.startswith("@")
                      and word.strip(".,!?;:@/'’").split("'")[0].split("’")[0].casefold() not in names]
        if candidates:
            wi = rng.choice(candidates)
            word = words[wi]
            start = next((i for i, ch in enumerate(word) if ch.isalpha()), None)
            if start is not None:
                words[wi] = word[:start] + word[start + 1:]
                text = " ".join(words)
    if rng.random() < 0.14:
        text = rng.choice((text.lower(), text.upper(), text.capitalize()))
    if rng.random() < 0.22:
        text += rng.choice(_EMOJI)
    return text


def generate_rows(n: int = 3000, seed: int = 21) -> list[dict[str, object]]:
    """Generate labeled utterances; all variants of a template family share one split."""
    if n < 0:
        raise ValueError("n negatif olamaz")
    rng = random.Random(seed)
    family_order = list(_FAMILIES)
    rng.shuffle(family_order)
    n_families = len(family_order)
    train_end = max(1, int(n_families * 0.8))
    dev_end = max(train_end + 1, int(n_families * 0.9)) if n_families > 2 else train_end
    family_splits = {row[0]: ("train" if i < train_end else "dev" if i < dev_end else "test")
                     for i, row in enumerate(family_order)}
    by_id = {row[0]: row for row in _FAMILIES}
    counters = {family_id: 0 for family_id, *_ in _FAMILIES}
    rows: list[dict[str, object]] = []
    for position in range(n):
        family_id = family_order[position % n_families][0]
        _, intent, experts, templates = by_id[family_id]
        local_seed = seed * 1_000_003 + position * 97 + counters[family_id]
        local_rng = random.Random(local_seed)
        counters[family_id] += 1
        text = _render(local_rng.choice(templates), local_rng, family_id)
        rows.append({"text": text, "intent": intent, "experts": list(experts),
                     "split": family_splits[family_id], "family_id": family_id})
    return rows


def write_jsonl(out: str | Path, n: int = 3000, seed: int = 21) -> int:
    rows = generate_rows(n=n, seed=seed)
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministik TR/EN etiketli yönlendirici verisi üret")
    parser.add_argument("--n", type=int, default=3000)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=21)
    args = parser.parse_args(argv)
    count = write_jsonl(args.out, n=args.n, seed=args.seed)
    print(json.dumps({"written": count, "out": str(args.out), "seed": args.seed}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
