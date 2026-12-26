"""Human-review lint for SFT pilot drafts; findings never approve or reject automatically."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

from nyxzos.data.clean import mask_pii
from nyxzos.data.sft_schema import validate_conversation
from nyxzos.eval.math_verify import verify
from nyxzos.eval.sft_seams import detect_record_seams

DEFAULT_PILOTS = (
    Path(__file__).resolve().parents[3] / "data" / "sft_pilot" / "pilot_v1.jsonl",
    Path(__file__).resolve().parents[3] / "data" / "sft_pilot" / "pilot_v2.jsonl",
)
_EQUATION = re.compile(r"(?P<lhs>(?:\d+(?:[.,]\d+)?|\(|\)|\s|[+\-−×*/÷]){1,100})\s*=\s*(?P<rhs>[+\-−]?\d+(?:[.,]\d+)?)")
_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
_MATH_CATEGORIES = {"matematik-aciklama", "matematik", "fizik-aciklama", "fizik"}
_UNKNOWN_CUES = re.compile(
    r"\b(?:yarın|gelecek yıl|dün|geçen ay|şu an|benim|evimde|çekmecemde|hangi renk|"
    r"hangi saatte|saat kaçta|hangi mağazada|stokta|fotoğraf\w*|bu ses kaydı|hangi şark\w*|"
    r"ilk kitabım|başarılı olur muyum|olacak mı|kaç kişi var|hangi modeli alacağım|"
    r"hangi ölçüt|orası|önceki bağlam|hangi eşyayı|hangi yeri|hangi kişi)\b",
    re.IGNORECASE,
)
_UNCERTAINTY = re.compile(
    r"\b(?:bilmiyorum|bilemem|veremem|söyleyemem|belirleyemem|çıkaramıyorum|anlayamadım|"
    r"erişimim yok|göremiyorum|öngöremem|belirleyemiyorum|mümkün değil|bana söylemedin|bu bilgi bende yok|"
    r"önceki mesajlarda.*(?:belirtilmedi|tarif edilmedi)|metin.*görünmüyor|seçenekleri.*yazar mısın|"
    r"güvenilir şekilde bilemez|tahmin etmek mümkün değildir|kesin olarak.*(?:söyleyemem|bilemem)|"
    r"bunu.*(?:bilemem|bilmiyorum))\b",
    re.IGNORECASE,
)


def _equations(text: str) -> list[tuple[str, str]]:
    found = []
    for match in _EQUATION.finditer(text):
        lhs = re.sub(r"\s+", "", match.group("lhs"))
        if not lhs or not (lhs[0].isdigit() or lhs[0] == "(" or
                           (lhs[0] in "+-−" and len(lhs) > 1 and (lhs[1].isdigit() or lhs[1] == "("))):
            continue
        if not (lhs[-1].isdigit() or lhs[-1] == ")"):
            continue
        lhs = lhs.replace("×", "*").replace("÷", "/").replace("−", "-")
        rhs = match.group("rhs").replace("−", "-").replace(",", ".")
        lhs = lhs.replace(",", ".")
        if any(char.isdigit() for char in lhs):
            found.append((lhs, rhs))
    return found


def _numeric_check(record: dict[str, Any], assistant_text: str) -> list[dict[str, str]]:
    if record.get("kategori") not in _MATH_CATEGORIES:
        return []
    if re.search(r"\b[a-zA-Z]\s*(?:=|\+|−|-|×|/|\*)|(?:=|\+|−|-|×|/|\*)\s*[a-zA-Z]\b", assistant_text):
        return [{"severity": "uyarı", "reason": "Değişkenli denklem otomatik çözümlenemedi; sahip adımları kontrol etmeli."}]
    equations = _equations(assistant_text)
    if not equations:
        if re.search(r"\d", assistant_text):
            return [{"severity": "uyarı", "reason": "Sayısal iddia var ancak güvenli aritmetik eşitliği otomatik doğrulanamadı; sahip kontrol etmeli."}]
        return [{"severity": "uyarı", "reason": "Matematik/fizik açıklamasında doğrulanabilir eşitlik bulunamadı; sahip kontrol etmeli."}]
    notes = []
    for lhs, rhs in equations:
        result = verify(rhs, lhs, timeout=0.2)
        if result["ok"] is False:
            notes.append({"severity": "hata", "reason": f"Aritmetik eşitlik doğrulanmadı: {lhs} = {rhs} ({result['reason']})."})
        elif result["ok"] is None:
            notes.append({"severity": "uyarı", "reason": f"Eşitlik zaman aşımına uğradı: {lhs} = {rhs}."})
    return notes


def lint_record(
    record: dict[str, Any],
    *,
    min_chars: int = 4,
    max_chars: int = 1800,
    promote_seams_to_status: bool = False,
) -> dict[str, Any]:
    """Lint one pilot record and return a non-binding `geçti`/`uyarı`/`hata` result.

    Otomatik dikiş dedektörü (`eval.sft_seams.detect_record_seams`) her çağrıda çalışır ve
    bulguları `seam_warnings` alanında (`severity="uyarı"`) döndürür; asla `"hata"` üretmez.
    `promote_seams_to_status=True` verildiğinde (örn. `lint_files` / CLI) dikiş uyarıları
    `notes` ve `status="uyarı"` alanına da işlenir (mevcut üretici `sft_gen` kilitlenmez).
    """
    notes: list[dict[str, str]] = []
    messages = record.get("messages")
    try:
        validate_conversation(messages if isinstance(messages, list) else [])
    except (TypeError, ValueError) as exc:
        notes.append({"severity": "hata", "reason": f"Rol sırası/konuşma şeması: {exc}"})
    if not isinstance(messages, list):
        messages = []

    user_texts = [str(m.get("content", "")) for m in messages if isinstance(m, dict) and m.get("role") == "user"]
    assistant_texts = [str(m.get("content", "")) for m in messages if isinstance(m, dict) and m.get("role") == "assistant"]
    all_texts = [str(m.get("content", "")) for m in messages if isinstance(m, dict)]

    repeated = set()
    for text in all_texts:
        normalized = " ".join(text.casefold().split())
        if normalized and normalized in repeated:
            notes.append({"severity": "uyarı", "reason": "Aynı mesaj bu konuşmada tekrar ediyor."})
            break
        if normalized:
            repeated.add(normalized)
        if len(text) < min_chars or len(text) > max_chars:
            notes.append({"severity": "uyarı", "reason": f"Mesaj uzunluğu {len(text)}; önerilen aralık {min_chars}–{max_chars} karakter."})
        if re.search(r" {2,}", text):
            notes.append({"severity": "uyarı", "reason": "Çift veya daha fazla boşluk var."})
        first_char = next((c for c in text.lstrip() if not c.isspace()), None)
        if first_char and first_char.isalpha() and first_char.islower():
            notes.append({"severity": "uyarı", "reason": "Cümle küçük harfle başlıyor."})
        valid_json_object = False
        if text.lstrip().startswith(("{", "[")):
            try:
                json.loads(text)
                valid_json_object = True
            except (TypeError, ValueError):
                pass
        if text.strip() and not valid_json_object and not re.search(r"[.!?…][\"'’”»)]*$", text.strip()):
            notes.append({"severity": "uyarı", "reason": "Son noktalama işareti eksik olabilir."})
        _, pii_counts = mask_pii(text)
        for kind, count in pii_counts.items():
            if count:
                notes.append({"severity": "hata", "reason": f"Olası kişisel veri: {kind} ({count})."})
    if len(messages) > 2 and len(assistant_texts) != len(user_texts):
        notes.append({"severity": "hata", "reason": "Çok turlu konuşmada kullanıcı/asistan tur sayısı eşleşmiyor."})
    if len(assistant_texts) != len(set(" ".join(x.casefold().split()) for x in assistant_texts)):
        notes.append({"severity": "uyarı", "reason": "Asistan yanıtı konuşma içinde birebir yineleniyor."})
    if len(messages) > 2:
        pairs: dict[str, set[str]] = {}
        start = 1 if messages and isinstance(messages[0], dict) and messages[0].get("role") == "system" else 0
        for index in range(start, len(messages) - 1, 2):
            user_msg, assistant_msg = messages[index:index + 2]
            if not (isinstance(user_msg, dict) and isinstance(assistant_msg, dict)):
                continue
            if user_msg.get("role") != "user" or assistant_msg.get("role") != "assistant":
                continue
            prompt_key = " ".join(str(user_msg.get("content", "")).casefold().split())
            answer_key = " ".join(str(assistant_msg.get("content", "")).casefold().split())
            pairs.setdefault(prompt_key, set()).add(answer_key)
            if prompt_key and prompt_key == answer_key:
                notes.append({"severity": "uyarı", "reason": "Asistan turu önceki kullanıcı iletisini aynen tekrar ediyor."})
        if any(len(answers) > 1 for answers in pairs.values()):
            notes.append({"severity": "uyarı", "reason": "Aynı kullanıcı istemine bir konuşmada farklı yanıtlar verilmiş; tutarlılığı sahip incelemeli."})

    category = str(record.get("kategori", ""))
    if category == "bilmiyorum":
        prompt = " ".join(user_texts)
        answer = " ".join(assistant_texts)
        if not _UNKNOWN_CUES.search(prompt):
            notes.append({"severity": "uyarı", "reason": "İstem, kaba bilinmeyen/erişilemeyen bilgi sezgisinde tanınmadı; örnek gerçekten bilinmeyen olmalı."})
        if not _UNCERTAINTY.search(answer):
            notes.append({"severity": "hata", "reason": "Bilmiyorum örneği asistan yanıtında belirsizliği açıkça ifade etmiyor."})
    elif category in _MATH_CATEGORIES:
        notes.extend(_numeric_check(record, "\n".join(assistant_texts)))

    seam_warnings = detect_record_seams(record)
    if promote_seams_to_status and seam_warnings:
        notes.extend(
            {"severity": "uyarı", "rule": item["rule"], "reason": item["reason"]}
            for item in seam_warnings
        )

    severity = "hata" if any(n["severity"] == "hata" for n in notes) else (
        "uyarı" if notes else "geçti")
    return {"id": record.get("id"), "status": severity, "notes": notes,
            "seam_warnings": seam_warnings, "human_approval_required": True}


def lint_files(paths: Iterable[str | Path]) -> dict[str, Any]:
    results = []
    seen: dict[str, str] = {}
    seam_rule_counts: Counter[str] = Counter()
    seam_records = 0
    for path_value in paths:
        path = Path(path_value)
        if not path.is_file():
            raise FileNotFoundError(f"SFT pilot dosyası bulunamadı: {path}")
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                results.append({"id": f"{path.name}:{line_no}", "status": "hata",
                                "notes": [{"severity": "hata", "reason": f"Bozuk JSONL: {exc}"}],
                                "seam_warnings": [],
                                "human_approval_required": True})
                continue
            item = lint_record(record, promote_seams_to_status=True)
            if item["seam_warnings"]:
                seam_records += 1
                for rule in {w["rule"] for w in item["seam_warnings"]}:
                    seam_rule_counts[rule] += 1
            full_text = "\n".join(str(m.get("content", "")) for m in record.get("messages", [])
                                   if isinstance(m, dict))
            digest = " ".join(full_text.casefold().split())
            if digest and digest in seen:
                item["notes"].append({"severity": "uyarı", "reason": f"Tam konuşma {seen[digest]} kaydıyla aynı."})
                item["status"] = "uyarı" if item["status"] == "geçti" else item["status"]
            elif digest:
                seen[digest] = str(item.get("id") or f"{path.name}:{line_no}")
            item["file"] = str(path)
            item["line"] = line_no
            results.append(item)
    counts = Counter(item["status"] for item in results)
    return {"records": results, "counts": {key: counts.get(key, 0) for key in ("geçti", "uyarı", "hata")},
            "seam_records": seam_records,
            "seam_counts": dict(sorted(seam_rule_counts.items(), key=lambda kv: (-kv[1], kv[0]))),
            "total": len(results), "human_approval_required": True}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m nyxzos data sft-lint")
    parser.add_argument("--pilot", action="append", type=Path, default=[], help="Pilot JSONL; yinelenebilir")
    parser.add_argument("--json", type=Path, help="Tam kayıt bazlı lint JSON raporu")
    args = parser.parse_args(argv)
    report = lint_files(args.pilot or DEFAULT_PILOTS)
    print("Pilot SFT lint özeti (onay yine sahibin kararında)")
    print(f"Kayıt: {report['total']}  Geçti: {report['counts']['geçti']}  "
          f"Uyarı: {report['counts']['uyarı']}  Hata: {report['counts']['hata']}  "
          f"Dikişli: {report['seam_records']}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
