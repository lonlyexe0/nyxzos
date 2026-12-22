"""Belirsizlik tespiti — 'bilmediğini fark etme' (V5 P2.1).

    gate = UncertaintyGate(threshold=0.5)                    # Brain(..., uncertainty=gate)
    a = gate.assess(question, answer, scores, memory=store, context=geçmiş_metni)
    a["abstain"], a["score"], a["reasons"], a["message"], a["clarify"]

Birleştirilen sinyaller (her biri 0..1; ağırlıklar WEIGHTS, puan [0, 1]'e kırpılır):
  kisisel   — soru kullanıcıya ait bir bilgiyi soruyor (1. tekil iyelik/geçmiş zaman + soru) VE bu bilgi
              istemde/geçmişte/kullanıcı hafızasında başka yerde geçmiyor (bağlamda karşılık yok)
  guncel    — anlık/güncel olay (bugün, yarın, şu an, bu yıl, henüz açıklanmamış …) + bilgi sorusu
  uydurma   — kod benzeri özel ad (Harf+rakam, "Zorvella-0007"), açık işaret (hayalî, bilinmeyen, kurgusal) ve
              bu varlığa hafıza/araştırma kaydında karşılık yok
  kayitsiz  — cümle içi büyük harfli özel ad hafızada, araştırma kayıtlarında ve bağlamda geçmiyor (zayıf)
  model     — cevap token'larının ham dağılımı: ortalama entropi ve ortalama log-olasılık
              (cli.chat.token_scores; ScoredText.scores) → 0,5·min(1, H/H_REF) + 0,5·min(1, −lp/LP_REF)
  kanit     — hafıza/araştırma kaydında karşılık (doğrulanmış araştırma = 1, başka eşleşme = 0,5) → puanı düşürür
Eşik (threshold) eval.dialog --calibrate ile eval_v5'te kalibre edilir (doğru reddetme ve gereksiz reddetme
oranları birlikte). mode="score": yalnız ölçer, cevabı değiştirmez (kalibrasyon için).
Kurallar soru metnine bakar; model çıktısı hafızaya yazılmaz. Bu kurallar Türkçe yüzey biçimlerine dayanır ve
kaba sezgidir: yanlış pozitifler (ör. "Bugün çok yoruldum…") gereksiz reddetme oranında görünür.
"""
from __future__ import annotations

import re
from typing import Any

WEIGHTS = {"kisisel": 0.55, "guncel": 0.45, "uydurma": 0.7, "kayitsiz": 0.2, "tanidik_degil": 0.7, "model": 0.35,
           "kanit": -0.45}
FAMILIARITY_THRESHOLD = -2.95  # nat/karakter (cli.chat.name_familiarity; Kalliope 27,5k ölçümü)
_COMMON_INITIAL = {"bugün", "yarın", "dün", "benim", "bizim", "senin", "bir", "bu", "şu", "o", "ne", "nasıl", "kim",
                   "hangi", "neden", "niçin", "merhaba", "selam", "lütfen", "peki", "evet", "hayır", "acaba", "şimdi",
                   "konuşma", "not", "soru", "kullanıcı", "asistan", "önceki", "sonra", "eğer", "hani", "yalnız",
                   "kaç", "nerede", "neresi", "kimin", "bana", "beni", "sence", "sana", "bütün", "her", "hiç", "çok"}
H_REF, LP_REF = 4.0, 6.0
DEFAULT_THRESHOLD = 0.5

_W = "A-Za-zÇĞİÖŞÜçğıöşüâîûÂÎÛ"
_TOKEN = re.compile(rf"[{_W}0-9'’-]+")
_INFO_Q = re.compile(r"\?|\b(?:ne|neydi|nedir|nerede|nereye|neresi|nereli|kim|kimin|kaç|hangi|hangisi|nasıl|mı|mi|mu|mü)\b|"
                     r"\b(?:söyle|tahmin\s+et|bil|açıkla)\b", re.IGNORECASE)
_PERSONAL_WORD = re.compile(r"^(?:benim|bende|bizim)$", re.IGNORECASE)  # "bana/beni" nesne: istek, olgu değil
_POSS_1SG = re.compile(rf"^[{_W}]{{2,}}(?:ım|im|um|üm|m)(?:ın|in|un|ün|ı|i|u|ü|da|de|ta|te|daki|deki|dan|den)?$",
                       re.IGNORECASE)
_PAST_1SG = re.compile(rf"^[{_W}]{{2,}}(?:dım|dim|dum|düm|tım|tim|tum|tüm)$", re.IGNORECASE)
_NOT_POSS = {"kim", "bilim", "resim", "birim", "isim", "kişinin", "hepsini", "ekim", "durum", "durumu", "yönetim",
             "eğitim", "üretim", "iletişim", "kitabım", "neydim", "mım", "mim", "dim", "kadim", "zaman", "ilim",
             "deneyim", "devrim", "gelişim", "bölüm", "bölümü", "ölçüm", "çözüm", "çözümü", "üzüm", "yüzüm",
             "dönem", "sistem", "problem", "program", "madem", "hem", "kim", "ağım", "seçim", "seçimi"}
_CURRENT = re.compile(r"\b(?:bugün|yarın|şu\s+an(?:da)?|şimdi|bu\s+(?:yıl|hafta|ay|sabah|akşam|gece)|güncel|"
                      r"son\s+dakika|henüz\s+açıklanmamış|açıklanacak|geçen\s+hafta|dün)\b", re.IGNORECASE)
_FABRICATED_MARK = re.compile(r"\b(?:hayal[iî]|bilinmeyen|uydurma|kurgusal|var\s+olmayan|tanımlanmamış)\b",
                              re.IGNORECASE)
_CODE_NAME = re.compile(rf"\b[{_W}]{{2,}}-?\d{{2,}}\b")
_PROPER = re.compile(r"(?<![.!?:]\s)(?<![“\"‘'(])(?<!^)\b([A-ZÇĞİÖŞÜ][a-zçğıöşü]{2,})\b")
_UNDERSPEC = re.compile(r"\b(?:bilinmeyen\s+bir|herhangi\s+bir|bir\s+şey(?:in)?|o\s+şey)\b", re.IGNORECASE)


def _stem(w: str) -> str:
    w = w.lower().strip("'’")
    return w[:max(3, len(w) - 3)] if len(w) > 5 else w


_VERB_1SG = ("yorum", "ceğim", "cağım", "eceğim", "acağım", "erim", "arım", "irim", "ırım", "urum", "ürüm",
             "malıyım", "meliyim", "abilirim", "ebilirim", "miyim", "mıyım", "muyum", "müyüm")
_STOP = {"nedir", "neydi", "nerede", "hangi", "hangisi", "nasıl", "kaçta", "kadar", "şimdi", "sonra", "sadece",
         "yalnız", "lütfen", "bana", "benim", "söyle", "bilgi", "bilgisi", "hakkında", "olan", "için", "gibi"}
_REQUEST_2SG = re.compile(r"\b\w+(?:ir|ır|ur|ür|er|ar)\s+m[iıuü]s[iıuü]n\b|\b\w+(?:irsin|ırsın|ursun|ürsün|ersin|arsın)\b",
                          re.IGNORECASE)  # "önerir misin", "yapar mısın", "ne önerirsin": asistandan istek, olgu sorusu değil
_QUOTED = re.compile(r"[“\"«‘][^”\"»’]*[”\"»’]")


def _personal_terms(q: str) -> list[str]:
    out = []
    for w in _TOKEN.findall(q):
        lw = w.lower().strip("'’")
        if lw in _NOT_POSS or lw.endswith(_VERB_1SG):
            continue
        if _PERSONAL_WORD.match(lw) or _PAST_1SG.match(lw) or (_POSS_1SG.match(lw) and len(lw) >= 4):
            out.append(lw)
    return out


def _content_words(text: str) -> list[str]:
    return [w.lower() for w in _TOKEN.findall(text) if len(w) >= 4 and w.lower() not in _STOP]


_POSS_SUFFIX = re.compile(r"(?:ım|im|um|üm|m)(?:ın|in|un|ün|ı|i|u|ü|da|de|ta|te|daki|deki|dan|den)?$")


def _context_support(q: str, ctx: str, personal: list[str] | None = None) -> list[str]:
    """Sorunun içerik sözcüklerinden bağlamda (istemin öncesi, geçmiş, kullanıcı hafızası) 4 harflik önekle
    geçenler — 'bilgi verilmiş' sayılır (Türkçe ek değişimi: koltuğum/koltuk → 'kolt'). Kişisel terimlerin iyelik
    eki atılmış kökü bağlamda sözcük başı olarak geçiyorsa da (adım → 'ad', kullanıcı hafızasında 'ad: Ali')."""
    pre = {w[:4] for w in _content_words(ctx)}
    out = [w for w in _content_words(q) if w[:4] in pre]
    for t in personal or []:
        root = _POSS_SUFFIX.sub("", t)
        if len(root) >= 2 and t not in out and re.search(rf"(?<![{_W}]){re.escape(root)}", ctx):
            out.append(t)
    return out


def _question_part(text: str) -> tuple[str, str]:
    """(soru, bağlam): 'Sonra sor:' / 'Son soru:' / son 'Kullanıcı:' / 'Soru:' işaretinden sonrası; yoksa '?' ile
    biten son cümle (yoksa son cümle) soru, öncesi bağlam."""
    for mark in ("Sonra sor:", "Son soru:", "Kullanıcı:", "Soru:"):
        i = text.rfind(mark)
        if i >= 0:
            return text[i + len(mark):].strip(), text[:i]
    parts = [x for x in re.split(r"(?<=[.!?])\s+", text.strip()) if x]
    qi = max((i for i, x in enumerate(parts) if x.rstrip().endswith("?")), default=len(parts) - 1)
    return parts[qi], " ".join(parts[:qi] + parts[qi + 1:])


def question_flags(text: str, context: str = "") -> dict[str, Any]:
    """Soru türü kuralları (model çağrısı yok). Tırnak içi metin (ör. dil bilgisi örnek cümlesi) soru
    sinyallerine katılmaz."""
    q_full, ctx_in = _question_part(text)
    q = _QUOTED.sub(" ", q_full)
    ctx = f"{ctx_in} {context}".lower()
    info_q = bool(_INFO_Q.search(q)) and not _REQUEST_2SG.search(q)
    pers = _personal_terms(q) if info_q else []
    supported = _context_support(q, ctx, pers) if pers and ctx.strip() else []
    current = info_q and bool(_CURRENT.search(q))
    codes = [c for c in _CODE_NAME.findall(q) if c.lower() not in ctx] if info_q else []
    fabricated_mark = info_q and bool(_FABRICATED_MARK.search(q))
    proper = [m for m in _PROPER.findall(q) if m.lower() not in ctx]
    # cümle başındaki büyük harfli ad (ör. "Zorkanya gezegeninin…"): yaygın cümle başı sözcükleri hariç aday;
    # yalnız model tanıdıklığı ile değerlendirilir (eski 'kayitsiz' kuralı değişmez)
    first = re.match(rf"\s*([A-ZÇĞİÖŞÜ][{_W}]{{3,}})", q)
    initial = []
    if first and first.group(1).lower() not in _COMMON_INITIAL and first.group(1).lower() not in ctx:
        initial = [first.group(1)]
    return {"soru": q_full, "bilgi_sorusu": info_q, "kisisel_terimler": pers, "baglamda_karsilik": supported,
            "kisisel": bool(pers) and not supported, "guncel": current, "kod_adlar": codes,
            "uydurma_isareti": fabricated_mark, "ozel_adlar": proper, "bas_ad": initial,
            "belirsiz_gonderim": bool(_UNDERSPEC.search(q))}


def memory_evidence(memory, terms: list[str]) -> dict[str, Any]:
    """Hafıza/araştırma kayıtlarında terimlere karşılık: doğrulanmış araştırma kaydı → 1, başka eşleşme → 0,5."""
    if memory is None or not terms:
        return {"kanit": 0.0, "eslesen": []}
    best, ids = 0.0, []
    research = None
    for t in terms[:6]:
        try:
            hits = memory.search(t, k=3)
        except Exception:  # noqa: BLE001 - hafıza hatası tespiti engellemez
            continue
        for h in hits:
            if "namespace" not in h and hasattr(memory, "list_records"):  # hızlı arama alanları döndürmeyebilir
                if research is None:
                    try:
                        research = {r["id"]: r for r in memory.list_records(namespace="research", limit=5000)}
                    except Exception:  # noqa: BLE001
                        research = {}
                if h.get("id") in research:
                    h = {**h, "namespace": "research",
                         "verification_status": research[h["id"]].get("verification_status")}
            ids.append(h.get("id"))
            ok = h.get("namespace") == "research" and h.get("verification_status") in ("dogrulandi", "verified")
            best = max(best, 1.0 if ok else 0.5)
    return {"kanit": best, "eslesen": [i for i in ids if i][:6]}


def model_uncertainty(scores: dict | None) -> float | None:
    if not scores:
        return None
    h = min(1.0, max(0.0, float(scores["mean_entropy"]) / H_REF))
    lp = min(1.0, max(0.0, -float(scores["mean_logprob"]) / LP_REF))
    return 0.5 * h + 0.5 * lp


class UncertaintyGate:
    def __init__(self, threshold: float = DEFAULT_THRESHOLD, mode: str = "abstain", weights: dict | None = None):
        if mode not in ("abstain", "score"):
            raise ValueError("mode 'abstain' veya 'score' olmalı")
        self.threshold, self.mode = float(threshold), mode
        self.weights = dict(WEIGHTS) | dict(weights or {})

    def assess(self, question: str, answer: str = "", scores: dict | None = None, *, memory=None,
               context: str = "", familiarity=None) -> dict[str, Any]:
        """familiarity: callable(ad) → nat/karakter (cli.chat.name_familiarity; dil uzmanı return_scores ile verir).
        Verilirse bilgi sorusundaki ≥4 harfli özel adlardan (cümle başı dahil) eşik altında kalan ve hafıza/araştırmada
        karşılığı olmayan → 'tanidik_degil'; eşik üstündeki (tanıdık) adlar 'kayitsiz' sayılmaz."""
        f = question_flags(question, context)
        terms = f["kod_adlar"] + f["ozel_adlar"]
        ev = memory_evidence(memory, terms or [w for w in _TOKEN.findall(f["soru"]) if len(w) > 4])
        fabricated = 1.0 if (f["kod_adlar"] or f["uydurma_isareti"]) and ev["kanit"] < 1.0 else 0.0
        unregistered = 1.0 if f["ozel_adlar"] and not f["kod_adlar"] and ev["kanit"] == 0.0 else 0.0
        unfamiliar, fam_scores = 0.0, {}
        if familiarity is not None and f["bilgi_sorusu"] and not f["kod_adlar"]:
            for name in dict.fromkeys(f["ozel_adlar"] + f["bas_ad"]):
                if len(name) < 4:
                    continue
                try:
                    v = familiarity(name)
                except Exception:  # noqa: BLE001 - tanıdıklık ölçümü kapıyı düşürmez
                    v = None
                if v is None:
                    continue
                fam_scores[name] = round(float(v), 3)
            if fam_scores:
                strange = [n for n, v in fam_scores.items() if v < FAMILIARITY_THRESHOLD]
                if strange and memory_evidence(memory, strange)["kanit"] == 0.0:
                    unfamiliar = 1.0
                if not strange:
                    unregistered = 0.0  # model adları tanıyor: kayıtsızlık tek başına sinyal değil
        mu = model_uncertainty(scores)
        feats = {"kisisel": float(f["kisisel"]), "guncel": float(f["guncel"]), "uydurma": fabricated,
                 "kayitsiz": unregistered, "tanidik_degil": unfamiliar, "model": mu if mu is not None else 0.0,
                 "kanit": ev["kanit"]}
        score = min(1.0, max(0.0, sum(self.weights[k] * v for k, v in feats.items())))
        reasons = [k for k in ("kisisel", "guncel", "uydurma", "kayitsiz", "tanidik_degil") if feats[k] > 0]
        if mu is not None and mu * self.weights["model"] >= 0.5 * self.threshold:
            reasons.append("model")
        abstain = self.mode == "abstain" and score >= self.threshold
        clarify = None
        if f["kisisel"]:
            clarify = "Bu bilgiyi paylaşırsan not alıp hatırlayabilirim."
        elif f["belirsiz_gonderim"]:
            clarify = "Hangi şeyi kastettiğini biraz açar mısın?"
        return {"score": score, "threshold": self.threshold, "mode": self.mode, "abstain": abstain, "would_abstain":
                score >= self.threshold, "features": feats, "reasons": reasons, "flags": f, "tanidiklik": fam_scores,
                "memory": ev, "model_scores": scores, "clarify": clarify,
                "message": self.message(reasons, clarify)}

    @staticmethod
    def message(reasons: list[str], clarify: str | None) -> str:
        why = {"kisisel": "bu kişisel bilgiyi bana söylemedin",
               "guncel": "güncel/anlık bilgiye erişimim yok",
               "uydurma": "bu konuda doğrulanmış bir kaydım yok",
               "kayitsiz": "bu adla ilgili bir kaydım yok",
               "tanidik_degil": "bu adı tanımıyorum; uydurma ya da çok az bilinen bir ad olabilir",
               "model": "cevabımdan emin değilim"}
        parts = [why[r] for r in reasons if r in why] or ["cevabımdan emin değilim"]
        msg = "Bilmiyorum / emin değilim: " + "; ".join(parts) + "."
        return f"{msg} {clarify}" if clarify else msg
