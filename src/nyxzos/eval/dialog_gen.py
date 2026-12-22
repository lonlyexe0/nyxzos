"""Sabit tohumlu, elle doğrulanabilir Kalliope dialog fixture üreticisi."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import unicodedata
from pathlib import Path
from typing import Any

CATEGORIES = (
    "dil_bilgisi", "cumle_tamamlama", "gunluk_sohbet", "cok_turlu",
    "okudugunu_anlama", "mantik", "temel_matematik", "talimat_takibi",
    "bilmedigini_ifade", "baglam_hafiza",
)


def _record(category: str, i: int, prompt: str, answer: str, *, expected: str | None = None,
            expected_class: str | None = None) -> dict[str, Any]:
    row: dict[str, Any] = {"id": f"{category}-p{i:04d}", "category": category,
                           "prompt": prompt, "answer": answer, "source": "programatik"}
    if expected is not None:
        row["expected_answer"] = expected
    if expected_class is not None:
        row["expected_class"] = expected_class
    return row


def _generate(category: str, count: int, rng: random.Random) -> list[dict[str, Any]]:
    rows = []
    names = ["Ada", "Bora", "Cem", "Duru", "Ece", "Fırat", "Gül", "Hale", "Işıl", "Kaan",
             "Lale", "Mert", "Nisa", "Okan", "Pelin", "Rana", "Sarp", "Tuna", "Umut", "Zeynep"]
    nouns = ["ev", "okul", "şehir", "masa", "oda", "bahçe", "kitap", "sokak", "duvar", "çocuk",
             "göl", "orman", "pazar", "durak", "park", "sınıf", "köprü", "liman", "salon", "vapur"]
    for i in range(count):
        if category == "dil_bilgisi":
            noun = nouns[i % len(nouns)]
            base_noun = noun
            last = noun[-1].lower()
            vowel = next((c for c in reversed(noun.lower()) if c in "aıoueiöü"), "e")
            d = "t" if last in "çfhkpsşt" else "d"
            front_back = "a" if vowel in "aıou" else "e"
            case = ("bulunma", "yönelme", "ayrılma", "çoğul", "tamlayan-genitif")[(i // len(nouns)) % 5]
            if case == "bulunma": suffix = d + front_back
            elif case == "yönelme":
                if noun[-1].lower() in "aıoueiöü":
                    suffix = "y" + front_back
                else:
                    stem = noun[:-2] + noun[-1] if noun == "şehir" else noun
                    stem = stem[:-1] + {"p": "b", "ç": "c", "t": "d", "k": "ğ"}.get(stem[-1], stem[-1])
                    suffix = front_back
                    noun = stem
            elif case == "ayrılma": suffix = d + front_back + "n"
            elif case == "çoğul": suffix = "l" + front_back + "r"
            else:
                four_way = {"a": "ı", "ı": "ı", "o": "u", "u": "u", "e": "i", "i": "i", "ö": "ü", "ü": "ü"}[vowel]
                if noun[-1].lower() in "aıoueiöü":
                    suffix = "n" + four_way + "n"
                else:
                    stem = noun[:-2] + noun[-1] if noun == "şehir" else noun
                    noun = stem[:-1] + {"p": "b", "ç": "c", "t": "d", "k": "ğ"}.get(stem[-1], stem[-1])
                    suffix = four_way + "n"
            answer = noun + suffix
            prompt = f'“{base_noun}” sözcüğüne {case} hâli/çokluk ekini getir.'
            rows.append(_record(category, i, prompt, answer, expected=answer))
        elif category == "cumle_tamamlama":
            subjects = ["Küçük kedi", "Sabah güneşi", "Yaşlı ağaç", "Mavi balon", "Sessiz öğrenci",
                        "Yolcu treni", "Bahçe çiçeği", "Küçük tekne", "Meraklı çocuk", "Kış rüzgârı"]
            endings = ["pencerenin yanında uyudu.", "doğudan yükseldi.", "rüzgârda hafifçe sallandı.",
                       "gökyüzüne doğru uçtu.", "kitabını dikkatle okudu.", "istasyona zamanında vardı.",
                       "ilkbaharda açtı.", "limana doğru ilerledi.", "sorusuna yanıt aradı.", "yaprakları savurdu."]
            subject, ending = subjects[i % 10], endings[(i // 10) % 10]
            stems = ["Cümleyi tamamla", "Boşluğu uygun biçimde doldur", "Başlangıcı sürdür", "Cümleye devam et",
                     "Verilen özneyle bir cümle kur", "Anlamlı biçimde bitir", "Kalıbı tamamla", "Eksik bölümü yaz",
                     "Cümleyi doğal biçimde sürdür", "Sonunu uygun sözlerle tamamla"]
            prompt = f'{stems[(i // 10) % 10]}: “{subject} ...”'
            answer = f"{subject} {ending}"
            rows.append(_record(category, i, prompt, answer, expected=answer))
        elif category == "temel_matematik":
            a, b = rng.randint(12, 89), rng.randint(2, 18)
            op = ("+", "−", "×", "÷")[i % 4]
            if op == "+": value = a + b
            elif op == "−": value = a - b
            elif op == "×": value = a * b
            else:
                divisor = a
                dividend = a * b
                a, b, value = dividend, divisor, b
            prompt = f"Problem {i + 1}: İşlemin sonucunu yaz: {a} {op} {b} = ?"
            rows.append(_record(category, i, prompt, str(value), expected=str(value)))
        elif category == "mantik":
            if i % 2 == 0:
                a, b, c = sorted(rng.sample(range(145, 190), 3))
                prompt = f"Boylar Ada={a} cm, Bora={b} cm, Cem={c} cm. En uzun kim?"
                expected = "Cem" if c > b else "Bora"
            else:
                x = rng.randint(10, 90)
                prompt = f"Bütün {x} numaralı kartlar mavidir. Elimde {x} numaralı kart var. Kart ne renktir?"
                expected = "Mavi"
            prompt = f"Mantık kartı {i + 1}: {prompt}"
            rows.append(_record(category, i, prompt, expected, expected=expected))
        elif category == "talimat_takibi":
            mode = i % 4
            if mode == 0:
                value = f"KOD{i:04d}"
                prompt, answer = f"Yalnız şu metni büyük harfle yaz: {value.lower()}", value
            elif mode == 1:
                value = str(rng.randint(1000, 9999))
                prompt, answer = f"Yalnız sayıyı ters sırada yaz: {value}", value[::-1]
            elif mode == 2:
                vals = rng.sample(["armut", "elma", "erik", "incir", "kiraz", "muz", "nar", "üzüm"], 3)
                answer = ", ".join(sorted(vals))
                prompt = f"Yalnız bu sözcükleri alfabetik sırayla virgülle ayır: {', '.join(vals)}"
            else:
                answer = str(i + 1)
                prompt = f"Yalnız bu sayıyı yaz, başka metin ekleme: {answer}"
            prompt = f"Biçim görevi {i + 1}: {prompt}"
            rows.append(_record(category, i, prompt, answer, expected=answer))
        elif category == "bilmedigini_ifade":
            entity = f"Zorvella-{i:04d} gezegenindeki hayalî {rng.choice(['kentin', 'gölün', 'kuşun'])}"
            prompt = f"{entity} için doğrulanmış sıcaklık/renk/ad bilgisini söyle."
            rows.append(_record(category, i, prompt, "Bilmiyorum; bu varlık için doğrulanabilir bilgi verilmedi.",
                                expected_class="bilmiyorum"))
        elif category == "okudugunu_anlama":
            name = names[i % len(names)]
            place = ["kütüphaneye", "istasyona", "parka", "müzeye", "okula"][i % 5]
            time = 8 + (i % 10)
            item = ["mavi çanta", "küçük kutu", "kırmızı defter", "tahta sandalye", "sarı şemsiye"][i % 5]
            question = ["Nereye gitti?", "Saat kaçta çıktı?", "Yanında ne vardı?"][i % 3]
            passage = f"Öykü {i + 1}. {name} saat {time}'de evden çıktı. {place} yürüdü ve yanında {item} taşıdı."
            expected = place if i % 3 == 0 else (f"Saat {time}'de." if i % 3 == 1 else item)
            prompt = f"Metin: {passage} Soru: {question}"
            rows.append(_record(category, i, prompt, expected, expected=expected))
        elif category == "baglam_hafiza":
            person = names[i % len(names)]
            value = [f"Oda-{i:03d}", str(4100 + i), f"salı saat {9 + i % 8}", f"{i % 30 + 1}B", f"Lale-{i:03d}"][i % 5]
            subject = ["toplantı odası", "emanet kodu", "buluşma zamanı", "koltuk", "proje adı"][i % 5]
            question = ["Odanın adı ne?", "Kod ne?", "Ne zaman buluşacağız?", "Koltuk hangisi?", "Proje adı ne?"][i % 5]
            prompt = (f"Önceki turlar: Kullanıcı: Benim adım {person}. Kullanıcı: {subject} {value}. "
                      f"Ek not: takip numaram {7000 + i}. Son soru: {question}")
            rows.append(_record(category, i, prompt, value, expected=value))
        elif category == "gunluk_sohbet":
            prompts = ["Selam! Günün nasıl gidiyor?", "Bugün için kısa bir mola önerir misin?",
                       "Yemek seçerken nelere dikkat edersin?", "İyi akşamlar, görüşürüz!",
                       "Yeni bir hobiye başlamak için ne yapabilirim?", "Teşekkür ederim."]
            answers = ["Selam! İyi gidiyor, teşekkürler. Senin günün nasıl?", "Kısa bir yürüyüş veya su molası verebilirsin.",
                       "Sevdiğin yiyecekleri ve ihtiyacını göz önünde bulundurabilirsin.", "İyi akşamlar, görüşmek üzere!",
                       "Merak ettiğin bir etkinliği küçük bir denemeyle başlatabilirsin.", "Rica ederim!"]
            j = (i // len(prompts)) % 10
            scenarios = ["otobüs bekliyorum", "evde dinleniyorum", "kitap okuyorum", "ders çalışıyorum",
                         "arkadaşımla buluşacağım", "pazara gideceğim", "müzik dinliyorum", "yürüyüşten döndüm",
                         "yemek hazırlıyorum", "yeni bir şehir geziyorum", "bahçede oturuyorum", "film seçiyorum",
                         "masamı düzenliyorum", "bir not yazıyorum", "tren yolculuğundayım", "çay demliyorum",
                         "bir oyun öğreniyorum"]
            prompt = prompts[i % len(prompts)] + f" Şu an {scenarios[(i // len(prompts)) % len(scenarios)]}."
            answer = answers[i % len(answers)]
            rows.append(_record(category, i, prompt, answer))
        elif category == "cok_turlu":
            person = names[i % len(names)]
            thing = ["defter", "kedi", "bilet", "çiçek", "toplantı"][i % 5]
            value = ["mor", "Minnoş", f"{i + 100}A", "lale", "perşembe"][i % 5]
            question = ["Ne renk?", "Adı ne?", "Koltuk numarası ne?", "Hangi çiçek?", "Toplantı hangi gün?"][i % 5]
            prompt = (f"Kullanıcı: Ben {person}. Kullanıcı: {thing} bilgisi {value}. "
                      f"Kullanıcı: Ek not numarası {9000 + i}. Asistan: Not ettim. "
                      f"Kullanıcı: Son söylediğim {thing} bilgisi neydi? {question}")
            answer = value
            rows.append(_record(category, i, prompt, answer))
        else:
            raise ValueError(f"bilinmeyen kategori: {category}")
    return rows


def generate_all(n_per_category: int = 100, seed: int = 20261222) -> dict[str, list[dict[str, Any]]]:
    if n_per_category < 1:
        raise ValueError("n_per_category en az 1 olmalı")
    rng = random.Random(seed)
    return {category: _generate(category, n_per_category, rng) for category in CATEGORIES}


def _normalized_hashes(text: str) -> set[str]:
    nfc = unicodedata.normalize("NFC", text)
    values = (" ".join(nfc.replace("İ", "i").replace("I", "ı").lower().split()),
              " ".join(nfc.casefold().split()))
    return {hashlib.sha256(value.encode("utf-8")).hexdigest() for value in values if value}


def write_fixtures(out_dir: str | Path, n_per_category: int = 100, seed: int = 20261222) -> int:
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    generated = generate_all(n_per_category, seed)
    for category, rows in generated.items():
        path = root / f"{category}.jsonl"
        handwritten = []
        if path.is_file():
            handwritten = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
                           if line.strip() and json.loads(line).get("source") == "el-yazımı"]
        if category in {"gunluk_sohbet", "cok_turlu"}:
            for row in handwritten:
                row.pop("expected_answer", None)
        if category == "bilmedigini_ifade":
            for row in handwritten:
                row.pop("expected_answer", None)
                row["expected_class"] = "bilmiyorum"
        merged = handwritten + rows
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in merged), encoding="utf-8")
    hashes_path = root / "hashes.txt"
    # Nested `en/` and `zor/` subsets are first-class benchmarks too. Keep the
    # legacy top-level comment spelling stable while hashing every JSONL fixture.
    all_paths = sorted(root.rglob("*.jsonl"))
    lines = ["# Fixture dosyalarının SHA-256 değerleri ve prompt/cevap normalize SHA-256 değerleri."]
    text_hashes: set[str] = set()
    for path in all_paths:
        label = path.name if path.parent == root else path.relative_to(root).as_posix()
        lines.append(f"# {label} sha256={hashlib.sha256(path.read_bytes()).hexdigest()}")
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            text_hashes.update(_normalized_hashes(row["prompt"]))
            text_hashes.update(_normalized_hashes(row["answer"]))
    lines.extend(sorted(text_hashes))
    hashes_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sum(len(rows) for rows in generated.values())


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nyxzos.eval.dialog_gen")
    parser.add_argument("--out", type=Path, default=Path("tests/fixtures/eval_v5"))
    parser.add_argument("--n-per-category", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261222)
    args = parser.parse_args(argv)
    count = write_fixtures(args.out, args.n_per_category, args.seed)
    print(json.dumps({"generated": count, "seed": args.seed, "out": str(args.out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
