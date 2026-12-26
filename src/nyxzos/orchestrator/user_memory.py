"""Kullanıcı beyanlarından hafıza (V5.1): yalnız KULLANICI METNİ, kural tabanlı, düşük güven.

    facts = extract_user_facts("Adım Ali. Kahveyi sütsüz içerim.")
    remember(store, facts)          # namespace=user, kind olay|kullanici_tercihi, güven 0,3, dogrulanmadi
    user_context(store, query)      # istemin sistem kısmı için kısa bağlam (çelişkili kayıtlar hariç)

Kurallar:
- Model (asistan) çıktısı ASLA buradan geçmez; Brain yalnız kullanıcının mesajını verir.
- Soru cümleleri ('?' ile biten veya soru eki/sözcüğü içeren) beyan sayılmaz ("Adım neydi?" kayıt üretmez).
- Aynı özne (subject_key "user:<özne>") için yeni ve FARKLI değer → eski kayıt 'celiskili' olur (güven ≤ 0,2),
  yeni kayıt dogrulanmadi kalır; aynı değer tekrar edilirse yeni kayıt açılmaz.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

USER_KINDS = ("olay", "kullanici_tercihi")
USER_CONFIDENCE = 0.3
SOURCE = "kullanici_beyani"
_WORD = r"[A-Za-zÇĞİÖŞÜçğıöşü]+"
_QUESTION = re.compile(r"\?\s*$|\b(?:mı|mi|mu|mü|mısın|misin|ne|neydi|nedir|nerede|kim|kaç|hangi|nasıl)\b",
                       re.IGNORECASE)
_VOWELS = set("aeıioöuü")


def _strip_accusative(word: str) -> str:
    """Belirtme hâli eki: ünlüden sonra kaynaştırmalı (kahve+yi), ünsüzden sonra tek ünlü (çay+ı)."""
    w = re.sub(r"['’]", "", word)
    if len(w) > 4 and w[-1] in "ıiuü" and w[-2] == "y" and w[-3] in _VOWELS:  # kök ≥3 harf (çay+ı ≠ ça+yı)
        return w[:-2]
    if len(w) > 2 and w[-1] in "ıiuü" and w[-2] == "y":
        return w[:-1]
    if len(w) > 2 and w[-1] in "ıiuü" and w[-2] not in _VOWELS:
        return w[:-1]
    return w
_PATTERNS: list[tuple[str, str, re.Pattern]] = [
    ("olay", "ad", re.compile(rf"\b(?:benim\s+)?(?:adım|ismim)\s+({_WORD})", re.IGNORECASE)),
    ("olay", "yas", re.compile(r"\b(\d{1,3})\s+yaşındayım\b", re.IGNORECASE)),
    ("olay", "konum", re.compile(rf"\b({_WORD})['’]?(?:da|de|ta|te)\s+(?:yaşıyorum|oturuyorum)\b", re.IGNORECASE)),
    ("olay", "meslek", re.compile(rf"\b(?:mesleğim|işim)\s+({_WORD})", re.IGNORECASE)),
]
_PREF = re.compile(rf"\b({_WORD})\s+((?:{_WORD}\s+){{0,3}}?)(severim|sevmem|seviyorum|sevmiyorum|tercih ederim|içerim|"
                   r"içmem|yerim|yemem|kullanırım|kullanmam)\b", re.IGNORECASE)
_TEMPLATES = {"ad": "Kullanıcının adı {v}.", "yas": "Kullanıcı {v} yaşında.", "konum": "Kullanıcı {v} şehrinde yaşıyor.",
              "meslek": "Kullanıcının mesleği {v}."}
_SUBJECT_TR = {"ad": "adı", "yas": "yaşı", "konum": "yaşadığı yer", "meslek": "mesleği"}


@dataclass
class UserFact:
    kind: str
    subject: str
    value: str
    text: str
    sentence: str


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


def extract_user_facts(text: str) -> list[UserFact]:
    out: list[UserFact] = []
    for sent in _sentences(text):
        if _QUESTION.search(sent):
            continue
        for kind, subject, rx in _PATTERNS:
            m = rx.search(sent)
            if m:
                v = m.group(1)
                v = v[:1].upper() + v[1:] if subject in ("ad", "konum") else v
                out.append(UserFact(kind, subject, v, _TEMPLATES[subject].format(v=v), sent))
        m = _PREF.search(sent)
        if m:
            noun = _strip_accusative(m.group(1).lower())
            if noun not in ("ben", "bunu", "şunu", "onu"):
                phrase = " ".join(x for x in (m.group(1), m.group(2).strip(), m.group(3)) if x).lower()
                out.append(UserFact("kullanici_tercihi", noun, phrase, f"Kullanıcı tercihi: {phrase}.", sent))
    return out


def _norm(v: str) -> str:
    return " ".join(str(v).lower().split())


def active_user_records(store) -> list[dict]:
    recs = []
    for kind in USER_KINDS:
        recs.extend(store.list_records(namespace="user", kind=kind, limit=1000))
    return [r for r in recs if r.get("verification_status") != "celiskili"]


def remember(store, facts: list[UserFact], *, turn: str | None = None) -> list[dict]:
    """Beyanları kaydet; aynı öznede farklı değer → eski 'celiskili'. Dönen: [{id, subject, action, conflicts}]."""
    done = []
    for f in facts:
        key = f"user:{f.subject}"
        same = [r for r in active_user_records(store) if r.get("subject_key") == key]
        if any(_norm((r.get("meta") or {}).get("value", "")) == _norm(f.value) for r in same):
            done.append({"id": None, "subject": f.subject, "action": "zaten_var", "conflicts": []})
            continue
        conflicts = [r["id"] for r in same]
        # Önce yeni kayıt, SONRA eskiyi geçersiz kıl: MemoryStore.add aynı öznede "farklı doğrulama durumu"nu
        # çelişki sayar; eski önce 'celiskili' yapılırsa yeni beyan da 'celiskili' işaretlenirdi.
        rid = store.add(f.text, kind=f.kind, source=SOURCE, namespace="user", confidence=USER_CONFIDENCE,
                        verification_status="dogrulanmadi", subject_key=key,
                        meta={"subject_key": key, "value": f.value, "sentence": f.sentence, "turn": turn,
                              "supersedes": conflicts})
        for r in same:
            store.update_record(r["id"], verification_status="celiskili", confidence=min(r["confidence"], 0.2))
        # Yeni beyan her zaman etkin kalır: store, eski (etkin ya da zaten 'celiskili', ör. etkin kayıt silinmişse)
        # kayıtlarla durum/sayı/olumsuzluk farkını çelişki sayıp yeni kaydı işaretlemiş olabilir → geri al.
        store.update_record(rid, verification_status="dogrulanmadi", confidence=USER_CONFIDENCE)
        done.append({"id": rid, "subject": f.subject, "action": "kaydedildi", "conflicts": conflicts})
    return done


def user_context(store, query: str, k: int = 5) -> tuple[str, list[str]]:
    """Kullanıcı beyanları (çelişkili hariç): sorguyla FTS eşleşenler önce, sonra en yeniler; en çok k."""
    recs = active_user_records(store)
    if not recs:
        return "", []
    try:
        hit_ids = [h["id"] for h in store.search(query, k=10, namespace="user")]
    except Exception:  # noqa: BLE001 - arama hatası bağlamı engellemez
        hit_ids = []
    rank = {rid: i for i, rid in enumerate(hit_ids)}
    recs.sort(key=lambda r: (rank.get(r["id"], 10 ** 6), -int(r.get("created_at") or 0)))
    chosen = recs[:k]
    parts = []
    for r in chosen:
        subj = str(r.get("subject_key", "")).removeprefix("user:")
        val = (r.get("meta") or {}).get("value", r.get("text"))
        parts.append(f"{_SUBJECT_TR.get(subj, subj)}: {val}")
    return "Kullanıcı beyanları (doğrulanmadı): " + "; ".join(parts), [r["id"] for r in chosen]


def strip_question_echo(answer: str, question: str) -> str:
    """Cevap soruyu (ilk ≥4 sözcüğünü) tekrar ederek başlıyorsa o öneki at (bağlam tekrarı kesimi)."""
    q = re.findall(r"[^\W_]+", question.lower())
    if len(q) < 4:
        return answer
    words = list(re.finditer(r"[^\W_]+", answer))
    n = 0
    while n < min(len(q), len(words)) and words[n].group().lower() == q[n]:
        n += 1
    if n < 4:
        return answer
    rest = answer[words[n - 1].end():].lstrip(" ?!.,:;-—\n")
    return rest if rest else answer


# ---------------------------------------------------------------- geri çağırma (V5.1/27,5k bulgusu)
# Ön-SFT dil modeli bağlamdaki beyanı kullanamıyor ("Benim adım neydi?" → alakasız metin). Kullanıcının kendi
# beyanını soran sorular kural tabanlı hafıza cevabına gider; değer YALNIZ kullanıcının kendi metninden gelir.
_RECALL: list[tuple[str, re.Pattern]] = [
    ("ad", re.compile(r"\b(?:benim\s+)?(?:adım|ismim)\s+(?:ne(?:ydi|dir)?|neymiş|ne\s+idi)\b|\bben\s+kimim\b|"
                      r"\badımı\s+(?:hatırlıyor\s+mu|biliyor\s+mu)\w*", re.IGNORECASE)),
    ("yas", re.compile(r"\bkaç\s+yaşında(?:yım|ydım)\b|\byaşım\s+(?:ne|kaç)\w*", re.IGNORECASE)),
    ("konum", re.compile(r"\bnerede\s+(?:yaşıyorum|oturuyorum|yaşıyordum)\b|\bhangi\s+şehirde\s+(?:yaşıyorum|"
                         r"oturuyorum)\b", re.IGNORECASE)),
    ("meslek", re.compile(r"\b(?:mesleğim|işim)\s+(?:ne(?:ydi|dir)?)\b|\bne\s+iş\s+yapıyorum\b", re.IGNORECASE)),
]
_PREF_RECALL = re.compile(r"\b(?:ne(?:yi)?|hangi\s+\w+)\s+(?:severim|seviyorum|tercih\s+ederim|içerim|yerim)\b|"
                          r"\btercih(?:im|lerim)\s+(?:ne(?:ydi|dir)?)\b", re.IGNORECASE)
_ANSWER = {"ad": "Adın {v}", "yas": "{v} yaşındasın", "konum": "{v}'da yaşıyorsun", "meslek": "Mesleğin {v}"}


def recall_subject(text: str) -> str | None:
    """Kullanıcının KENDİ beyanını soran soru → özne ('ad', 'yas', 'konum', 'meslek', 'tercih') | None."""
    for subj, rx in _RECALL:
        if rx.search(text):
            return subj
    return "tercih" if _PREF_RECALL.search(text) else None


def recall_answer(store, history: list[dict] | None, subject: str) -> dict | None:
    """Önce bu sohbetin kullanıcı turları (yeni → eski), sonra hafızadaki etkin kullanıcı kayıtları. Bulunamazsa None.
    {"answer", "value", "kaynak": "sohbet"|"hafiza", "record_id"}"""
    for turn in reversed(list(history or [])):
        if turn.get("role") != "user":
            continue
        facts = [f for f in extract_user_facts(str(turn.get("content", "")))
                 if (f.subject == subject) or (subject == "tercih" and f.kind == "kullanici_tercihi")]
        if facts:
            f = facts[-1]
            if subject in _ANSWER:
                ans = f"{_ANSWER[subject].format(v=f.value)} — bu sohbette söylemiştin."
            else:
                ans = f"Bu sohbette “{f.value[:1].upper() + f.value[1:]}” demiştin."
            return {"answer": ans, "value": f.value, "kaynak": "sohbet", "record_id": None}
    if store is None or not hasattr(store, "list_records"):
        return None
    try:
        recs = active_user_records(store)
    except Exception:  # noqa: BLE001
        return None
    if subject == "tercih":
        recs = [r for r in recs if r.get("kind") == "kullanici_tercihi"]
    else:
        recs = [r for r in recs if r.get("subject_key") == f"user:{subject}"]
    if not recs:
        return None
    r = max(recs, key=lambda x: int(x.get("created_at") or 0))
    v = (r.get("meta") or {}).get("value", r.get("text"))
    if subject in _ANSWER:
        ans = f"{_ANSWER[subject].format(v=v)} — daha önce söylemiştin (hafızamda kayıtlı, doğrulanmadı)."
    else:
        ans = f"Daha önce “{str(v)[:1].upper() + str(v)[1:]}” demiştin (hafızamda kayıtlı, doğrulanmadı)."
    return {"answer": ans, "value": v, "kaynak": "hafiza", "record_id": r["id"]}
