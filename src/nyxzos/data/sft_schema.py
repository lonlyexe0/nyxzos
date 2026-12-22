"""Torch bağımsız sohbet SFT ve pilot kayıt şema doğrulayıcıları."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Sequence

VALID_ROLES = frozenset({"system", "user", "assistant"})
PILOT_AUTHOR_KINDS = frozenset({"insan", "insan_kitle", "ogretmen", "model-taslak", "programatik"})
PILOT_CATEGORIES = frozenset({
    "gundelik", "soru-cevap", "bilmiyorum", "cok-turlu", "aciklama-isteme",
    "mantik", "matematik-aciklama", "talimat", "hata-duzeltme", "baglam-hatirlama", "deyim",
})
PILOT_REQUIRED = ("id", "messages", "kaynak", "lisans", "yazar_turu", "kisisel_veri_temizlendi", "kategori")


def validate_conversation(messages: Sequence[dict[str, Any]]) -> None:
    """Konuşmanın `system? (user assistant)+` rol sırasına uyduğunu doğrular."""
    if not messages:
        raise ValueError("Boş konuşma geçersiz")
    idx = 0
    if not isinstance(messages[0], dict):
        raise ValueError("Mesaj dict olmalı (tur 0)")
    first_role = messages[0].get("role")
    if first_role not in VALID_ROLES:
        raise ValueError(f"Geçersiz rol: {first_role!r} (izinli: {sorted(VALID_ROLES)})")
    if not isinstance(messages[0].get("content"), str):
        raise ValueError("İçerik str olmalı (tur 0)")
    if first_role == "system":
        idx = 1
    rest = messages[idx:]
    if len(rest) < 2 or len(rest) % 2:
        raise ValueError("Konuşma sırası 'system? (user assistant)+' biçiminde olmalı")
    for offset, msg in enumerate(rest):
        turn_idx = idx + offset
        if not isinstance(msg, dict):
            raise ValueError(f"Mesaj dict olmalı (tur {turn_idx})")
        role, content = msg.get("role"), msg.get("content")
        if role not in VALID_ROLES:
            raise ValueError(f"Geçersiz rol: {role!r} (tur {turn_idx})")
        if not isinstance(content, str):
            raise ValueError(f"İçerik str olmalı (tur {turn_idx}, rol={role!r})")
        expected = "user" if offset % 2 == 0 else "assistant"
        if role != expected:
            raise ValueError(f"Geçersiz rol sırası (tur {turn_idx}): beklenen {expected!r}, bulunan {role!r}")


def validate_pilot_record(rec: dict[str, Any]) -> None:
    missing = [key for key in PILOT_REQUIRED if key not in rec]
    if missing:
        raise ValueError(f"pilot kaydında eksik alanlar: {missing}")
    validate_conversation(rec["messages"])
    if rec["yazar_turu"] not in PILOT_AUTHOR_KINDS:
        raise ValueError(f"yazar_turu {rec['yazar_turu']!r} ∉ {sorted(PILOT_AUTHOR_KINDS)}")
    if rec["kategori"] not in PILOT_CATEGORIES:
        raise ValueError(f"kategori {rec['kategori']!r} ∉ {sorted(PILOT_CATEGORIES)}")
    if rec["kisisel_veri_temizlendi"] is not True:
        raise ValueError(f"{rec['id']}: kişisel veri temizliği onaylanmadı")
    for key in ("kaynak", "lisans"):
        if not isinstance(rec[key], str) or not rec[key].strip():
            raise ValueError(f"{rec['id']}: {key} boş olamaz")


def load_sft_pilot(paths: Iterable[str | Path]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for path in paths:
        for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            record = json.loads(line)
            try:
                validate_pilot_record(record)
            except ValueError as exc:
                raise ValueError(f"{path}:{number}: {exc}") from exc
            if record["id"] in seen:
                raise ValueError(f"{path}:{number}: yinelenen id {record['id']}")
            seen.add(record["id"])
            out.append(record)
    return out
