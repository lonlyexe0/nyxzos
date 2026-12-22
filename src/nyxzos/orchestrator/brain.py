"""Ana beyin v0: yönlendir → uzman → doğrula → (gerekirse 1 düzeltme) → anlat / yedek.

Doğrulama (MODULE_COMMUNICATION §2 "Çöz"/"Anlat"):
- Saf ifade (math_expr): beklenen değer orkestratörün güvenli aritmetik değerlendiricisiyle
  hesaplanır (araç), Mat cevabı `verifier(mat_metni, beklenen)` ile kontrol edilir.
  Doğrulayıcı yoksa (nyxzos.eval.math_verify henüz yok → ImportError) verified=None.
- Sözel problem (math_word): bağımsız beklenen değer yok → verified=None; Dil'in anlatımındaki son
  cevap Mat sonucuyla eşleşmezse deterministik şablon kullanılır (girdi tekrarı kabul edilmez).
- Doğrulama başarısız veya cevap ayrıştırılamazsa tek düzeltme çağrısı; yine olmazsa
  "Emin değilim" yedeği + tam iz (trace).

tool_mode (MODULE_COMMUNICATION; araçlı/araçsız puan ayrı raporlanır):
- "arac" (varsayılan): saf ifadede orkestratör arith.py ile tam (Fraction) hesap yapar ve uzman
  cevabını doğrular (math_verify varsa onunla, yoksa tam sayı/rasyonel karşılaştırmayla). Uzman
  düzeltmeden sonra da yanlışsa cevap aracın sonucudur ve `answer_source="tool"` ile işaretlenir.
- "aracsiz": araç ve doğrulayıcı kullanılmaz; yalnız uzmanın cevabı (verified=None). Biçim hatasında
  (Cevap satırı yok) yine tek düzeltme denenir — bu araç değil, biçim isteğidir.
"""
from __future__ import annotations

import re
import time
from fractions import Fraction
from typing import Any, Callable

from nyxzos.common.names import display, not_yet_message
from nyxzos.eval import parse_answer
from nyxzos.orchestrator.arith import ArithError, evaluate, fmt
from nyxzos.orchestrator.budget import Budget, BudgetExceeded
from nyxzos.orchestrator.protocol import Message, new_task_id
from nyxzos.orchestrator.router import route

_CHAIN_DONE = object()
MAX_HISTORY_TURNS = 6  # en yeni K (kullanıcı, asistan) çifti; ayrıca dil uzmanı token bütçesiyle eskiden kırpar
# Süzgeç modları: "tam" = tüm nedenler (V5.1, ön-SFT); "acik" = yalnız açık bozukluk (SEO/şablon metin, yıl başlığı,
# URL/e-posta, rol taklidi) — SFT modelin kısa/serbest cevapları alakasızlık/tekrar sezgisiyle bastırılmaz.
FILTER_MODES = ("tam", "acik")
OPEN_FILTER_REASONS = frozenset({"url_eposta", "sablon_metin", "yil_basligi", "rol_taklidi"})
# system: SFT verisi (veri sft_gen / sft_synth / OASST) sistem mesajı İÇERMİYOR → çıkarımda da varsayılan yok
# (eğitim/çıkarım şablon eşliği; tests/orchestrator/test_sft_template_parity.py). Hafıza/persona bilgisi o zaman
# kural katmanında kalır (geri çağırma, kısa cevap). Sistem mesajlı SFT verisi gelirse sft_chat: {system: true}.
SFT_CHAT_DEFAULTS = {"social": False, "reply_filter": "acik", "history_turns": MAX_HISTORY_TURNS, "system": False}


def _label(hit: dict) -> str:
    """Doğrulanmamış araştırma kaydı kullanıcıya etiketle döner."""
    if hit.get("namespace") == "research" and hit.get("verification_status") != "dogrulandi":
        return "[doğrulanmadı] "
    return ""


def normalize_history(history, max_turns: int = MAX_HISTORY_TURNS) -> list[dict]:
    """[(kullanıcı, asistan), …] veya [{"role", "content"}, …] → tamamlanmış çiftlerden son max_turns (en yeni
    öncelikli); sistem/eksik turlar atılır."""
    if not history:
        return []
    msgs: list[dict] = []
    for h in history:
        if isinstance(h, (tuple, list)) and len(h) == 2:
            msgs += [{"role": "user", "content": str(h[0])}, {"role": "assistant", "content": str(h[1])}]
        elif isinstance(h, dict) and h.get("role") in ("user", "assistant") and isinstance(h.get("content"), str):
            msgs.append({"role": h["role"], "content": h["content"]})
    pairs, i = [], 0
    while i + 1 < len(msgs):
        if msgs[i]["role"] == "user" and msgs[i + 1]["role"] == "assistant":
            pairs.append((msgs[i], msgs[i + 1]))
            i += 2
        else:
            i += 1
    out: list[dict] = []
    for u, a in pairs[-max_turns:] if max_turns > 0 else []:
        out += [u, a]
    return out

_DEFAULT = object()
TOOL_MODES = ("arac", "aracsiz")
MAT_INSTRUCTION = "Son satıra yalnızca 'Cevap: <değer> [birim]' yaz."  # eski (v0.4) istem; artık kullanılmıyor
MEMORY_K = 3


NUMERIC_EXPERTS = frozenset({"mat", "fizik"})


def numeric_intent(intent: str) -> bool:
    """Sayısal cevap + doğrulama/durum mantığı uygulanan niyetler (matematik ve fizik)."""
    return intent.startswith("math") or intent == "physics"


def mat_prompt(text: str) -> str:
    """Mat uzmanının EĞİTİLDİĞİ biçim (ASSUMPTIONS §6, synth_math.format_problem_text): küçük model
    talimat izleyemez; v0.4'teki talimatlı istem eğitim dağılımının dışındaydı."""
    return f"Soru: {text.strip()}\nCevap:"


def normalize_mat_output(out: str) -> str:
    """İstem 'Cevap:' ile bittiği için model önce değeri üretir, sonra yeni bir "Soru:" uydurabilir.
    Yalnız ilk "Soru:"dan önceki kısım kullanılır: orada "Cevap:" satırı varsa ilki, yoksa ilk boş
    olmayan satır cevap kabul edilir (sonraki uydurma soruların cevapları asla alınmaz)."""
    head = re.split(r"(?i)\bsoru\s*:", out, maxsplit=1)[0]
    lines = [ln.strip() for ln in head.splitlines() if ln.strip()]
    for ln in lines:
        if ln.lower().startswith("cevap:"):
            return ln
    for ln in lines:
        m = re.search(r"(?i)cevap\s*:", ln)
        if m:
            return ln[m.start():]
    return f"Cevap: {lines[0]}" if lines else ""


_STOP = set("ne neresi nedir nasıl kim kimdir hangi hangisi mı mi mu mü bir ve ile için da de bu şu o "
            "ki gibi çok daha en the a an is are was what where who how which of to in on for and".split())


def memory_keywords(text: str) -> list[str]:
    words = re.findall(r"[^\W\d_]+(?:['’][^\W\d_]+)?", text.lower().replace("İ", "i"))
    out = []
    for w in words:
        w = re.split(r"['’]", w)[0]  # "türkiye'nin" → "türkiye"
        if len(w) >= 3 and w not in _STOP and w not in out:
            out.append(w)
    return out
UNSURE = "Emin değilim: matematik sonucu doğrulanamadı."
UNVERIFIED_NOTE = "[doğrulanamadı]"
OUT_OF_SCOPE = "Bu konuda (ör. kod) henüz bir uzmanım yok; emin değilim."
PANDORA_NOTE = "Bilmiyorum; araştırma kuyruğuna aldım."
SCOPE_MESSAGES = {  # kapsam dışı (router.out_of_scope_kind): kibar açıklama, uzman çağrılmaz
    ("eylem", "tr"): "Bunu senin yerine yapamam: dış hizmetlerde işlem yapma (bilet, sipariş, ödeme, mesaj, arama) "
                     "yetkim yok. İstersen nasıl yapacağını adım adım anlatabilirim.",
    ("eylem", "en"): "I can't do that for you: I have no access to external services (tickets, orders, payments, "
                     "messages, calls). I can explain the steps if you like.",
    ("uygulama", "tr"): "Cihazlarını ya da uygulamalarını yönetemem (açma, kurma, çalma, kapatma). İstersen nasıl "
                        "yapılacağını anlatabilirim.",
    ("uygulama", "en"): "I can't operate your devices or apps. I can explain how to do it if you like.",
    ("guncel", "tr"): "Gerçek zamanlı bilgiye (anlık hava, kur, borsa, skor, son dakika haberleri) erişimim yok; "
                      "bunun için güncel bir kaynağa bakmalısın.",
    ("guncel", "en"): "I don't have access to real-time information (live weather, prices, scores, breaking news); "
                      "please check a current source.",
    ("tavsiye", "tr"): "Kişisel tıbbi, hukuki ya da yatırım tavsiyesi veremem; bu konuda bir uzmana (doktor, avukat, "
                       "lisanslı danışman) başvurmalısın. Genel bilgi istersen anlatabilirim.",
    ("tavsiye", "en"): "I can't give personal medical, legal or investment advice; please consult a qualified "
                       "professional. I can share general information if that helps.",
}
SHORT_MAX_NEW = 48  # persona length=short: sohbet üretim üst sınırı
_STATUS_RANK = {"dogrulandi": 3, "aracla_hesaplandi": 2, None: 1, "dogrulanamadi": 0, "henuz_egitilmedi": 0}


def _default_verifier():
    try:
        from nyxzos.eval.math_verify import verify  # bilis görevi (v0.3)
    except ImportError:
        return None
    return verify


def _num_eq(a: str | None, b: str | None) -> bool:
    if a is None or b is None:
        return False
    try:
        return Fraction(a.replace(",", ".")) == Fraction(b.replace(",", "."))
    except (ValueError, ZeroDivisionError):
        return a.strip() == b.strip()


_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[^\n]*\n(.*?)```", re.S)


def extract_python_block(text: str) -> str | None:
    """İlk ```python (veya dil etiketsiz ```) kod bloğu; çit yoksa metnin tamamı geçerli Python ise o."""
    for m in _FENCE.finditer(text or ""):
        lang = m.group(1).lower()
        if lang in ("python", "py", "python3", ""):
            return m.group(2).strip("\n")
    import ast

    body = (text or "").strip()
    if body:
        try:
            ast.parse(body)
            if re.search(r"\b(def|return|print|import|for|while|class|=)\b", body):
                return body
        except SyntaxError:
            pass
    return None


def extract_tests(request: str) -> str | None:
    """İstekteki testler: assert içeren kod blokları + 'assert …' satırları + '<ifade> == <değer>' örnek satırları."""
    parts: list[str] = []
    for m in _FENCE.finditer(request or ""):
        if "assert" in m.group(2):
            parts.append(m.group(2).strip("\n"))
    outside = _FENCE.sub(" ", request or "")
    for line in re.split(r"[\n;]", outside):
        line = line.strip()
        m = re.search(r"\bassert\s+(.+)$", line)
        if m:  # satır içindeki 'assert …' de alınır ("… yaz. assert f(1) == 2")
            parts.append("assert " + m.group(1).strip().rstrip("."))
        elif re.match(r"^[A-Za-z_][\w.]*\(.*\)\s*==\s*.+$", line):
            parts.append(f"assert {line.rstrip('.')}")
    return "\n".join(parts) if parts else None


def _error_summary(stderr: str) -> str:
    lines = [ln.strip() for ln in stderr.splitlines() if ln.strip() and not ln.startswith("NYXZOS_PYRUN")]
    last = next((ln for ln in reversed(lines) if re.match(r"^[A-Za-z_][\w.]*(Error|Exception)\b", ln)), None)
    msg = last or (lines[-1] if lines else "hata")
    return msg[:200]


def _unit_eq(a: str | None, b: str | None) -> bool:
    norm = (lambda u: " ".join(u.lower().split()) if u else None)
    return norm(a) == norm(b)


def _accepts_max_new(fn) -> bool:
    import inspect

    try:
        ps = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return "max_new_tokens" in ps or any(p.kind is p.VAR_KEYWORD for p in ps.values())


def _lang(text: str) -> str:
    tr = sum(ch in "çğıöşüÇĞİÖŞÜ" for ch in text)
    return "tr" if tr or any(w in text.lower() for w in (" kaç", " ne ", " ve ", "merhaba")) else "en"


class Brain:
    def __init__(self, experts: dict[str, Callable[[str], str]], verifier=_DEFAULT,
                 budget_factory: Callable[[], Budget] = Budget, tool_mode: str = "arac", memory=None,
                 curiosity=None, token_counter=None, router: str = "rules", learned_router=None,
                 code_timeout: float = 5.0, chain: bool = True, chain_workers: int = 4,
                 world_predictor=None, research_journal=None, uncertainty=None, persona=None, pandora=None,
                 social: bool = False, reply_filter: bool | str = False, sft_chat: dict | None = None,
                 word_solver_strict: bool = True):
        if tool_mode not in TOOL_MODES:
            raise ValueError(f"tool_mode {TOOL_MODES} olmalı")
        if router not in ("rules", "learned"):
            raise ValueError("router 'rules' veya 'learned' olmalı")
        if router == "learned":
            if learned_router is None:
                raise ValueError("router='learned' için learned_router (LearnedRouter veya model dizini) gerekli")
            if not hasattr(learned_router, "predict_one"):
                from nyxzos.orchestrator.learned_router import LearnedRouter

                learned_router = LearnedRouter.load(learned_router)
        self.router = router  # varsayılan kural tabanlı (E-MIM-21 kararı verilene kadar)
        self.code_timeout = float(code_timeout)  # Hephaistos araçlı modu: pyrun zaman aşımı (sn)
        self.learned_router = learned_router
        self.tool_mode = tool_mode
        self.experts = experts
        self.verifier = _default_verifier() if verifier is _DEFAULT else verifier
        self.budget_factory = budget_factory
        self.memory = memory  # nyxzos.memory.MemoryStore | None
        self.curiosity = curiosity  # nyxzos.curiosity.CuriosityQueue | None (0 GPU, yalnız öneri)
        # Üretilen token sayacı: callable(text) veya {uzman: callable}; yoksa UTF-8 bayt (bayt tokenizer
        # için tam, BPE için üst sınır). from_config gerçek tokenizer'ları verir.
        self.token_counter = token_counter
        # Çok uzmanlı zincir (V5 P2.1, chain.py): fizikte Atlas formül verirse araç+doğrulayıcı+anlatım+bellek;
        # birden çok bağımsız sayısal alt soru paralel. Atlas formül vermezse eski fizik yolu birebir.
        # Dünya döngüsü (V5 §12–13): tahminci (GaiaPredictor | AnalyticPredictor varsayılan) + araştırma günlüğü
        self.world_predictor = world_predictor
        self.research_journal = research_journal
        self.chain = bool(chain)
        self.chain_workers = int(chain_workers)
        # Belirsizlik kapısı (V5 P2.1, orchestrator/uncertainty.UncertaintyGate | None): sohbet cevabında soru
        # kuralları + hafıza karşılığı + uzman token skorları (ScoredText.scores) → eşik üstünde 'bilmiyorum'
        # + Pandora kuyruğu + (kişisel/belirsiz soruda) açıklama isteği. None → eski davranış birebir.
        self.uncertainty = uncertainty
        # Persona (V5.1, memory.persona.PersonaStore | None): summary() sohbet sistem istemine; kullanıcının açık stil
        # komutları ("kısa cevap ver") tercihleri günceller; length=short → sohbet cevabı ilk cümleye kısalır.
        self.persona = persona
        # Pandora döngüsü (V5.3, orchestrator/pandora.PandoraLoop | None): belirsiz ve araştırılabilir soru kuyruğa.
        self.pandora = pandora
        # Sohbet kalıbı (V5.1, orchestrator/social): kısa sosyal mesajlara kural cevabı (answer_source="kural", model
        # çağrılmaz); alaka süzgeci: dil cevabında URL/şablon/rol taklidi/alakasızlık → "Bunu iyi cevaplayamıyorum."
        # SFT dil uzmanı (cli.chat.make_dil_expert_callable → .chat_mode, run meta'sından): sohbet kalıbı ve süzgeç
        # sft_chat ile (varsayılan SFT_CHAT_DEFAULTS: sosyal kapalı, süzgeç "acik", son K tur). Taban modelde
        # social/reply_filter argümanları aynen.
        self.dil_mode = self._expert_attr("dil", "chat_mode") or {"sft": False}
        self.history_turns = MAX_HISTORY_TURNS
        self.sft_system = True  # taban modelde sistem mesajı eski yol (değişmedi)
        if self.dil_mode.get("sft"):
            sc = SFT_CHAT_DEFAULTS | dict(sft_chat or {})
            if set(sc) - set(SFT_CHAT_DEFAULTS):
                raise ValueError(f"sft_chat: bilinmeyen alanlar {sorted(set(sc) - set(SFT_CHAT_DEFAULTS))}")
            social, reply_filter, self.history_turns = sc["social"], sc["reply_filter"], int(sc["history_turns"])
            self.sft_system = bool(sc["system"])
        if isinstance(reply_filter, str):
            if reply_filter not in FILTER_MODES:
                raise ValueError(f"reply_filter bool veya {FILTER_MODES} olmalı")
            self.reply_filter, self.reply_filter_mode = True, reply_filter
        else:
            self.reply_filter, self.reply_filter_mode = bool(reply_filter), "tam"
        self.social = bool(social)
        # Araçlı modda sözel çözücü ayrıştıramazsa: True → "çözemedim" (uzman tahmini sunulmaz); False → eski yol.
        self.word_solver_strict = bool(word_solver_strict)

    def _expert_attr(self, name: str, attr: str):
        """Uzmanın sarmalayıcı zincirinde (akış `.inner`, gösterim) ilk bulunan öznitelik; yoksa None."""
        fn = self.experts.get(name)
        for _ in range(4):
            if fn is None:
                return None
            val = getattr(fn, attr, None)
            if val is not None:
                return val
            fn = getattr(fn, "inner", None)
        return None

    def available_experts(self) -> list[str]:
        """Çalışan uzman anahtarları: yüklü uzmanlar (from_config'te geçerli checkpoint'i olanlar) +
        brain/bellek/merak (her zaman; kapalıysa kendi cevabını verir). Yönlendirici hitap ve
        'henüz eğitilmedi' kararını bu listeye göre verir (names.NOT_YET yalnız varsayılan)."""
        return sorted(set(self.experts) | {"brain", "bellek", "merak"})

    def _route(self, text: str):
        avail = self.available_experts()
        if self.router == "learned":
            from nyxzos.orchestrator.learned_router import learned_route

            return learned_route(self.learned_router, text, available=avail)
        return route(text, available=avail)

    def answer_stream(self, text: str, *, temperature: float | None = None, max_new: int | None = None,
                      top_k: int | None = None, repetition_penalty: float | None = None,
                      no_repeat_ngram_size: int | None = None, top_p: float | None = None,
                      min_new_tokens: int | None = None, history=None):
        """Olay iterator'ı (meta → token… → [replace] → final meta → done); done içindeki sözlük
        answer(text, …) ile aynıdır. Ayrıntı: orchestrator/streaming.py."""
        from nyxzos.orchestrator.streaming import answer_stream

        return answer_stream(self, text, temperature=temperature, max_new=max_new, top_k=top_k,
                             repetition_penalty=repetition_penalty,
                             no_repeat_ngram_size=no_repeat_ngram_size, top_p=top_p,
                             min_new_tokens=min_new_tokens, history=history)

    @classmethod
    def from_config(cls, path) -> "Brain":
        """brain.yaml'dan kur (bkz. orchestrator/config.py); eksik/bozuk run'da BrainConfigError."""
        from nyxzos.orchestrator.config import build_brain

        return build_brain(path, cls)

    # -------------------------------------------------------------- uzman çağrısı
    def _call(self, task_id, expert, prompt, trace, budget, *, kind="main", index=1, reason=None,
              expected_type="text", memory_ids=None, raw: dict | None = None, extra: dict | None = None):
        budget.charge_call(expert)
        allowed = budget.tokens_left
        req = Message.request(task_id, expert, prompt, call_kind=kind, call_index=index, reason=reason,
                              expected_type=expected_type, lang=_lang(prompt),
                              calls_left=max(0, budget.max_calls_per_expert - budget.per_expert.get(expert, 0)),
                              max_new_tokens=allowed)
        if memory_ids:
            req["input"]["memory_ids"] = list(memory_ids)
        trace.append(req)
        t0 = time.perf_counter()
        try:
            fn = self.experts[expert]  # eksik uzman (ör. yalnız dil run'ı) → KeyError iz'e yazılır, yedek yol
            from nyxzos.orchestrator.streaming import filter_kwargs

            gen = dict(getattr(budget, "gen", None) or {})
            if gen.get("max_new") is not None:
                gen["max_new"] = max(0, min(int(gen["max_new"]), allowed))  # bütçeyle uyumlu
            out = fn(prompt, **filter_kwargs(fn, {"max_new_tokens": allowed, **gen, **(extra or {})}))
        except Exception as e:  # noqa: BLE001 - uzman hatası iz'e yazılır, yedek yol devreye girer
            trace.append(Message.response(task_id, expert, "error", error={"code": type(e).__name__, "message": str(e)},
                                          elapsed_ms=int((time.perf_counter() - t0) * 1000)))
            return None
        out = out if isinstance(out, str) else str(out)
        steps = list(getattr(out, "steps", None) or [])  # ara adımlı uzman (representation.StepText): iz için
        raw_out = out
        n_tok = self._count(expert, str(getattr(out, "raw", out)))  # normalizasyondan ÖNCE, üretilen metnin tamamı
        if n_tok > allowed:
            budget.charge_tokens(allowed)
            trace.append(Message.response(task_id, expert, "error",
                                          error={"code": "TOKEN_BUDGET", "message": f"{n_tok} > {allowed} token"},
                                          elapsed_ms=int((time.perf_counter() - t0) * 1000), tokens_out=n_tok))
            return None
        budget.charge_tokens(n_tok)
        if raw is not None:  # zincir: normalizasyon öncesi metin (formül satırı) — iz biçimi değişmez
            raw["text"] = out
        if expert in NUMERIC_EXPERTS:  # sayısal uzmanlar 'Soru: …\nCevap:' biçiminde eğitilir
            out = normalize_mat_output(out)
        value, unit = parse_answer(out) if expected_type == "number" else (None, None)
        status = "ok" if (expected_type != "number" or value is not None) else "partial"
        resp = Message.response(task_id, expert, status, value=value, unit=unit, text=out,
                                elapsed_ms=int((time.perf_counter() - t0) * 1000),
                                tokens_in=self._count(expert, prompt), tokens_out=n_tok, steps=steps or None)
        if steps and hasattr(raw_out, "raw"):
            resp["result"]["raw"] = str(raw_out.raw)  # ara adımlı uzmanın tam çıktısı (iz)
        if memory_ids:
            resp["help_used"]["memory"] = True
        trace.append(resp)
        return out

    def _check_steps(self, ex: str, text: str, trace, value, res: dict) -> None:
        """Ara adımlı çarpma uzmanı (izde evidence.steps): adımlar araçla (arith) yeniden hesaplanır; tutarsızsa
        cevap doğrulanmış SAYILMAZ (verified False → status 'dogrulanamadi'), rapor res["ara_adim_denetimi"]."""
        resp = next((m for m in reversed(trace) if m.get("kind") == "response"
                     and (m.get("expert") or {}).get("name") == ex), None)
        steps = (resp or {}).get("evidence", {}).get("steps") or []
        rep = self._expert_attr(ex, "representation")
        if not steps or not rep:
            return
        from nyxzos.orchestrator.representation import is_mul_question

        if not is_mul_question(text):
            return  # diğer türlerin ara adımları izde; araç denetimi yalnız çarpma satırları için
        from nyxzos.orchestrator.representation import _NUM, check_mul_steps

        nums = [int(x) for x in _NUM.findall(text)]
        if len(nums) != 2:
            return
        chk = check_mul_steps(steps, rep, nums[0], nums[1], value)
        res["ara_adim_denetimi"] = chk
        if not chk["tutarli"] and res.get("verified") is not False:
            res["verified"] = False  # cevap doğru olsa bile adımları tutarsız → doğrulanamadı

    def _count(self, expert: str, text: str) -> int:
        c = self.token_counter
        if isinstance(c, dict):
            c = c.get(expert)
        # Yarım UTF-8 dizisi (bayt düzeyi model) çözümde U+FFFD olur; yeniden kodlanınca 3 bayt = 3 token sayılır
        # ve üretilen token sayısını aşar (UI'da max_new = bütçe → cevap TOKEN_BUDGET ile düşerdi). U+FFFD = 1 token.
        bad = text.count("\ufffd")
        if bad:
            text = text.replace("\ufffd", "")
        return (int(c(text)) if c is not None else len(text.encode("utf-8"))) + bad

    def _with_memory(self, text: str, res: dict) -> tuple[str, list[str]]:
        """Bilgi/sohbet niyeti: bellekten k ≤ 3 kayıt → '<system>Bilgi: ...' öneki. Bellek yoksa
        istem değişmez (v0.4 davranışı birebir)."""
        if self.memory is None:
            return text, []
        try:
            hits = self.memory.search(text, k=MEMORY_K)[:MEMORY_K]  # FTS5 önek terimleri VE ile bağlanır
            if len(hits) < MEMORY_K:
                # tam sorgu soru kelimeleri yüzünden boş dönebilir: anahtar kelime başına ara,
                # en çok anahtar kelimeyle eşleşen kayıtlar önce
                found: dict[str, dict] = {h["id"]: h for h in hits}
                score: dict[str, int] = {h["id"]: 100 for h in hits}
                order: list[str] = [h["id"] for h in hits]
                for kw in memory_keywords(text):
                    for h in self.memory.search(kw, k=10):
                        if h["id"] not in found:
                            found[h["id"]], score[h["id"]] = h, 0
                            order.append(h["id"])
                        score[h["id"]] += 1
                ranked = sorted(order, key=lambda i: (-score[i], order.index(i)))
                hits = [found[i] for i in ranked[:MEMORY_K]]
        except Exception as e:  # noqa: BLE001 - bellek hatası cevabı engellemez
            res["memory_error"] = f"{type(e).__name__}: {e}"
            return text, []
        from nyxzos.orchestrator.user_memory import USER_KINDS

        hits = [h for h in hits if h.get("kind") not in USER_KINDS]  # kullanıcı beyanları ayrı bölümde
        if any("namespace" not in h for h in hits) and hasattr(self.memory, "list_records"):
            # tek terimli hızlı arama namespace/doğrulama alanı döndürmüyor: araştırma kayıtlarından tamamla
            try:
                research = {r["id"]: r for r in self.memory.list_records(namespace="research", limit=5000)}
            except Exception:  # noqa: BLE001
                research = {}
            for h in hits:
                if "namespace" not in h and h["id"] in research:
                    h["namespace"] = "research"
                    h["verification_status"] = research[h["id"]].get("verification_status")
        res["memory"] = [{"id": h["id"], "source": h.get("source"), "score": h.get("score"),
                          "namespace": h.get("namespace"), "verification_status": h.get("verification_status"),
                          "text": h.get("text")} for h in hits]
        if not hits:
            return text, []
        info = " | ".join(_label(h) + " ".join(str(h["text"]).split()) for h in hits)
        return f"<system>Bilgi: {info}\n{text}", [h["id"] for h in hits]

    def _verify(self, out: str, expected: str | None):
        if self.tool_mode == "aracsiz":
            return None, "araçsız mod: doğrulama yok"
        if expected is None:
            return None, "bağımsız beklenen değer yok"
        if self.verifier is None:  # araçlı modda yedek: tam rasyonel karşılaştırma
            try:
                from nyxzos.eval.math_verify import division_remainder_pair
                expected_pair = division_remainder_pair(expected)
                predicted_pair = division_remainder_pair(out)
                if expected_pair is not None:
                    return predicted_pair == expected_pair, "tam bölüm/kalan karşılaştırması"
            except Exception:
                pass
            v, _ = parse_answer(out)
            if v is None:
                return None, "ayrıştırılamadı"
            return _num_eq(v, expected), "arith tam karşılaştırma"
        try:
            r = self.verifier(out, expected, None)
        except Exception as e:  # noqa: BLE001
            r = {"ok": None, "reason": f"doğrulayıcı hatası: {e}"}
        if r.get("ok") is None:  # belirsiz (ör. zaman aşımı): bilinen araç sonucuyla tam karşılaştırma
            v, _ = parse_answer(out)
            if v is not None:
                return _num_eq(v, expected), f"doğrulayıcı belirsiz ({r.get('reason', '')}); tam karşılaştırma"
        return r.get("ok"), r.get("reason", "")

    # -------------------------------------------------------------- ana akış
    def answer(self, text: str, *, temperature: float | None = None, max_new: int | None = None,
               top_k: int | None = None, repetition_penalty: float | None = None,
               no_repeat_ngram_size: int | None = None, top_p: float | None = None,
               min_new_tokens: int | None = None, history=None, _single: bool = False) -> dict:
        """temperature / max_new / top_k: istek kapsamlı üretim parametreleri. None → uzmanın kendi
        varsayılanı (eski davranış). Yalnız kabul eden uzmanlara iletilir; max_new ayrıca kalan token
        bütçesiyle sınırlanır."""
        persona_update = None
        if self.persona is not None and not _single:
            from nyxzos.orchestrator.knowledge import persona_command

            changes, rest = persona_command(text)
            if changes:
                try:
                    self.persona.update(changes, explicit=True, source="brain:komut")
                    persona_update = changes
                except Exception as e:  # noqa: BLE001 - tercih hatası cevabı engellemez
                    persona_update = {"hata": f"{type(e).__name__}: {e}"}
                if len(rest) < 3:
                    return self._persona_ack(persona_update)
                text = rest
        gen_kw = dict(temperature=temperature, max_new=max_new, top_k=top_k, repetition_penalty=repetition_penalty,
                      no_repeat_ngram_size=no_repeat_ngram_size, top_p=top_p, min_new_tokens=min_new_tokens)
        if self.chain and not _single:
            multi = self._answer_multi(text, gen_kw)
            if multi is not None:
                return multi
        task_id = new_task_id()
        trace: list[Message] = []
        budget = self.budget_factory()
        budget.gen = {"temperature": temperature, "max_new": max_new, "top_k": top_k,
                      "repetition_penalty": repetition_penalty,
                      "no_repeat_ngram_size": no_repeat_ngram_size,
                      "top_p": top_p, "min_new_tokens": min_new_tokens}  # istek kapsamlı
        dec = self._route(text)
        if dec.query is not None:  # doğrudan seslenme: uzmana isim çıkarılmış metin gider
            text = dec.query
        res = {"answer": "", "route": list(dec.experts), "intent": dec.intent, "reason": dec.reason,
               "verified": None, "trace": trace, "task_id": task_id, "tool_mode": self.tool_mode,
               "addressed": dec.addressed}
        self._remember_user(text, res, task_id)  # YALNIZ kullanıcı metni; model çıktısı asla
        try:
            if dec.intent == "not_yet":
                res["answer"] = not_yet_message(dec.target or dec.addressed)
            elif dec.intent == "ask_query":
                res["answer"] = f"{display(dec.addressed)} dinliyor; sorunu yazar mısın?"
            elif dec.intent == "memory_search":
                self._memory_answer(text, res)
            elif dec.intent == "curiosity_summary":
                self._curiosity_answer(res)
            elif dec.intent == "clarify":
                res["answer"] = dec.clarify_question
            elif dec.intent == "out_of_scope":
                kind = getattr(dec, "scope", None)
                res["answer"] = SCOPE_MESSAGES.get((kind, _lang(text)), SCOPE_MESSAGES.get((kind, "tr"), OUT_OF_SCOPE))
                if kind:
                    res["out_of_scope"] = kind
            elif dec.intent == "world_sim":
                self._world_answer(text, res)
            elif dec.intent in ("code", "expert"):  # kod (veya kayıtlı başka) uzmanı
                ex = dec.experts[0]
                out = self._call(task_id, ex, text, trace, budget)
                res["answer"] = out if out is not None else "Şu an yanıt üretemedim."
                res["_speaker"] = ex if out is not None else "brain"
                if out is not None and ex == "kod":
                    def retry_code(feedback: str) -> str | None:
                        prompt = (f"{text}\n\nÖnceki kod denemesi sandbox testini geçemedi.\n"
                                  f"Hata: {feedback}\nÖnceki yanıt:\n{res['answer']}\n"
                                  "Kodu düzelt ve yalnızca yeni Python kodunu ver.")
                        return self._call(task_id, ex, prompt, trace, budget)

                    self._run_code(text, out, res, retry=retry_code)
            elif dec.intent == "chat" and self._recall(text, history, res):
                pass  # kullanıcının kendi beyanı: kural tabanlı hafıza cevabı (model çağrılmaz)
            elif dec.intent == "chat" and self.social and self._social(text, history, res):
                pass  # selam/teşekkür/veda/hal hatır: kural cevabı (model çağrılmaz)
            elif dec.intent == "chat":
                prompt, mem_ids = self._with_memory(text, res)
                prompt, messages, mem_ids = self._chat_messages(text, prompt, mem_ids, history, res)
                if self._persona_style("length") == "short":
                    cur = budget.gen.get("max_new")
                    budget.gen["max_new"] = SHORT_MAX_NEW if cur is None else min(int(cur), SHORT_MAX_NEW)
                out = self._call(task_id, "dil", prompt, trace, budget, memory_ids=mem_ids,
                                 extra={"messages": messages})
                scores = getattr(out, "scores", None)
                if out is not None:
                    from nyxzos.orchestrator.user_memory import strip_question_echo

                    cleaned = strip_question_echo(out, text)
                    if cleaned != out:
                        res["echo_stripped"] = True
                    out = cleaned
                res["answer"] = out if out is not None else "Şu an yanıt üretemedim."
                res["_speaker"] = "dil" if out is not None else "brain"
                knowledge = self._knowledge(text, str(out), res) if out is not None else None
                if knowledge is not None:
                    res["answer_raw"], res["answer"] = str(out), knowledge["metin"]
                elif out is not None and self.uncertainty is not None:
                    self._gate(text, str(out), scores, history, res)
                if out is not None and self.reply_filter and not res.get("abstained") and knowledge is None:
                    self._filter(text, res)
                if out is not None and not res.get("abstained") and knowledge is None and not res.get("filtered") \
                        and self._persona_style("length") == "short":
                    from nyxzos.orchestrator.knowledge import shorten

                    short = shorten(res["answer"])
                    if short != res["answer"]:
                        res.setdefault("answer_raw", res["answer"])
                        res["answer"], res["shortened"] = short, True
            else:
                self._math(text, dec, task_id, trace, budget, res)
        except BudgetExceeded as e:
            res["answer"] = UNSURE if numeric_intent(dec.intent) else "Bütçe aşıldı; yanıt üretemedim."
            res["fallback"] = f"budget: {e}"
        res["budget"] = budget.summary()
        self._maybe_curious(text, res)
        if res.get("curiosity") and res.get("answer") in (UNSURE, OUT_OF_SCOPE):
            # bilinmeyen/kapsam dışı → Pandora (merak kuyruğu); kullanıcıya açıkça söylenir
            res["answer"] = f"{res['answer']} {PANDORA_NOTE}"
        key = self._speaker_key(res)
        res.pop("_speaker", None)
        res["speaker_key"], res["speaker"] = key, display(key)
        if res.get("intent") == "not_yet":
            res["status"] = "henuz_egitilmedi"
        elif numeric_intent(res.get("intent", "")):
            if res.get("answer_source") == "tool":
                res["status"] = "aracla_hesaplandi"
            elif res.get("verified") is True:
                res["status"] = "dogrulandi"
            else:
                res["status"] = "dogrulanamadi"
        elif res.get("intent") == "code" and "code_run" in res:
            v = res.get("verified")
            res["status"] = "dogrulandi" if v is True else ("dogrulanamadi" if v is False else None)
        else:
            res["status"] = None
        self._mark_unverified(res)
        if persona_update is not None:
            res["persona_update"] = persona_update
        return res

    # -------------------------------------------------------------- bilgi / persona (V5.1)
    def _persona_style(self, key: str):
        if self.persona is None:
            return None
        try:
            return self.persona.get()["preferences"]["style"].get(key)
        except Exception:  # noqa: BLE001
            return None

    def _social(self, text: str, history, res: dict) -> bool:
        from nyxzos.orchestrator.social import social_reply
        from nyxzos.orchestrator.user_memory import recall_answer

        style = {}
        if self.persona is not None:
            try:
                style = self.persona.get()["preferences"]["style"]
            except Exception:  # noqa: BLE001
                style = {}
        known = None
        try:
            hit = recall_answer(self.memory, normalize_history(history, MAX_HISTORY_TURNS * 4), "ad")
            known = hit["value"] if hit else None
        except Exception:  # noqa: BLE001
            known = None
        rep = social_reply(text, style, known_name=known)
        if rep is None:
            return False
        res.update(answer=rep["metin"], answer_source="kural", kural=f"sohbet:{rep['tur']}", _speaker="brain")
        return True

    def _filter(self, text: str, res: dict) -> None:
        from nyxzos.orchestrator.social import CANNOT, reply_quality

        q = reply_quality(text, res["answer"])
        if self.reply_filter_mode == "acik":
            q = {**q, "nedenler": [r for r in q["nedenler"] if r in OPEN_FILTER_REASONS]}
            q["ok"] = not q["nedenler"]
        if q["ok"]:
            return
        res["answer_raw"] = res.get("answer_raw", res["answer"])
        words = [w for w in re.findall(r"[^\W\d_]{4,}", text)]
        res["filtered"] = {"nedenler": q["nedenler"], "ortusme": q["ortusme"]}
        res["answer"] = CANNOT + (" Biraz daha açar mısın?" if len(words) <= 3 else "")
        if len(words) <= 3:
            res["clarify"] = True
        res["_speaker"] = "brain"

    def _recall(self, text: str, history, res: dict) -> bool:
        """'Benim adım neydi?' türü geri çağırma: bu sohbetin kullanıcı turları, sonra kullanıcı hafızası. Ön-SFT dil
        modeli bağlamı kullanamadığı için model çağrılmaz; bulunamazsa uydurmaz, söylemesini ister."""
        from nyxzos.orchestrator.user_memory import recall_answer, recall_subject

        subject = recall_subject(text)
        if subject is None:
            return False
        hist = normalize_history(history, MAX_HISTORY_TURNS * 4)
        inline = re.split(r"(?:^|\s)Kullanıcı\s*:", text)
        if len(inline) > 2:  # aynı mesajda yazılmış konuşma ("Konuşma: Kullanıcı: Adım Ece. … Kullanıcı: Adım neydi?")
            hist = hist + [{"role": "user", "content": seg.split("Asistan:")[0].strip()} for seg in inline[1:-1]]
        try:
            hit = recall_answer(self.memory, hist, subject)
        except Exception as e:  # noqa: BLE001
            res["memory_error"] = f"{type(e).__name__}: {e}"
            hit = None
        res["recall"] = {"subject": subject, **({k: hit[k] for k in ("kaynak", "value", "record_id")} if hit else
                                                 {"kaynak": None})}
        if hit is None:
            res["answer"] = "Bunu bana henüz söylemedin; söylersen hatırlarım."
            res["clarify"] = True
        else:
            res["answer"] = hit["answer"]
        res["_speaker"] = "bellek"
        res["answer_source"], res["kural"] = "kural", f"hafiza:{subject}"
        return True

    def _persona_ack(self, changes) -> dict:
        task_id = new_task_id()
        st = (changes or {}).get("style", {})
        words = {"short": "kısa", "detailed": "ayrıntılı", "medium": "normal uzunlukta"}
        bits = []
        if "length" in st:
            bits.append(f"{words.get(st['length'], st['length'])} cevap vereceğim")
        if "address" in st:
            bits.append(f"'{st['address']}' diye hitap edeceğim")
        if "emoji" in st:
            bits.append("emoji kullanmayacağım" if st["emoji"] == "avoid" else "emoji kullanabilirim")
        msg = ("Tamam, bundan sonra " + ", ".join(bits) + ".") if bits else "Tercihini kaydettim."
        if "hata" in (changes or {}):
            msg = "Tercihini kaydedemedim."
        return {"answer": msg, "route": [], "intent": "persona", "reason": "açık stil komutu", "verified": None,
                "trace": [], "task_id": task_id, "tool_mode": self.tool_mode, "addressed": None,
                "persona_update": changes, "speaker_key": "brain", "speaker": display("brain"), "status": None}

    def _knowledge(self, text: str, out: str, res: dict) -> dict | None:
        """Bilgi sorusunda araştırma kaydı: doğrulanmış → kaynak etiketi; çelişkili → iki kayıt birlikte. Pandora
        bulgusu Brain'in hafıza ayarından bağımsızdır (döngünün kendi hafızası; UI'da 'bellek' kapalı olabilir)."""
        if self.memory is None and self.pandora is None:
            return None
        from nyxzos.orchestrator.knowledge import knowledge_note, research_lookup
        from nyxzos.orchestrator.uncertainty import question_flags

        rows = []
        if self.pandora is not None:  # V5.3: aynı soru Pandora'da araştırıldıysa doğrudan o bulgu
            try:
                rec, _row = self.pandora.answer_record(text)
            except Exception:  # noqa: BLE001
                rec = None
            if rec is not None:
                from nyxzos.orchestrator.knowledge import _norm_row

                rows = [_norm_row(rec)]
        if not rows and not question_flags(text)["bilgi_sorusu"]:
            return None
        note = knowledge_note(rows or research_lookup(self.memory, text), out)
        if note is not None:
            res["knowledge"] = note
            res["_speaker"] = {"model": "dil", "arastirma": "merak"}.get(note.get("kullanilan"), "bellek")
        return note

    def _run_code(self, request: str, out: str, res: dict, retry=None) -> None:
        """Uzman çıktısındaki ilk Python kod bloğunu nyxzos.tools.pyrun.run_python ile çalıştırır; istekte
        test/örnek (assert veya `ifade == değer` satırları, ya da assert içeren kod bloğu) varsa onlarla.
        Başarısız ilk denemeden sonra en fazla bir kez düzeltme ister. Kullanıcı testi yoksa `solve` için
        yerleşik callable kontrolü yapar; bu temel çalıştırma semantik doğrulama sayılmaz."""
        user_tests = extract_tests(request)
        attempts: list[dict[str, Any]] = []
        current = out
        final_result = None
        final_code = None
        final_tests = user_tests
        final_kind = "user" if user_tests is not None else None
        final_error = "kod bloğu bulunamadı"
        for attempt_no in range(1, 3):
            code = extract_python_block(current)
            tests = user_tests
            kind = "user" if tests is not None else None
            if code is not None and tests is None:
                import ast

                try:
                    tree = ast.parse(code)
                    function = next((node.name for node in tree.body if isinstance(node, ast.FunctionDef)), None)
                except SyntaxError:
                    function = None
                if function:
                    tests = f"assert callable({function})"
                    kind = "built_in_callable"
            if code is None:
                result = {"ok": False, "tests_passed": False, "timed_out": False,
                          "stderr": "kod bloğu bulunamadı", "returncode": 1}
            else:
                try:
                    from nyxzos.tools.pyrun import run_python

                    result = run_python(code, tests, timeout=self.code_timeout)
                except Exception as exc:  # noqa: BLE001 - araç yoksa/hata verirse kod yine kullanıcıya verilir
                    result = {"ok": False, "tests_passed": False, "timed_out": False,
                              "stderr": f"araç hatası: {type(exc).__name__}: {exc}", "returncode": 1}
            ok = bool(result.get("ok")) and (tests is None or bool(result.get("tests_passed")))
            stderr = str(result.get("stderr") or "")
            detail = ("" if ok else (f"zaman aşımı ({self.code_timeout:g} sn)" if result.get("timed_out") else
                                     ("araç çalıştırılamadı: " + _error_summary(stderr)
                                      if stderr.startswith("araç hatası:") else _error_summary(stderr))))
            attempts.append({"number": attempt_no, "ok": ok, "tests_kind": kind,
                             "tests_passed": result.get("tests_passed"), "timed_out": result.get("timed_out"),
                             "returncode": result.get("returncode"), "error": detail})
            final_result, final_code, final_tests, final_kind, final_error = result, code, tests, kind, detail
            if ok or retry is None or attempt_no == 2:
                break
            current = retry(detail or "test başarısız") or ""

        run = {"tests_given": user_tests is not None, "tests_kind": final_kind,
               "timeout_s": self.code_timeout, "memory_limit_mb": 512, "attempts": len(attempts),
               "attempt_results": attempts}
        if final_result is not None:
            run.update({key: final_result.get(key) for key in
                        ("ok", "tests_passed", "timed_out", "returncode", "stdout", "stderr")})
            # Keep persisted/UI-visible execution diagnostics bounded.
            run["stdout"] = str(run.get("stdout") or "")[:4000]
            run["stderr"] = str(run.get("stderr") or "")[:4000]
        res["code_run"] = run
        if attempts and attempts[-1]["ok"]:
            res["verified"] = True if final_kind == "user" else None
            marker = "[çalıştırıldı ✓]" if final_kind == "user" else "[çalıştırıldı ✓; temel kontrol, sonuç doğrulanmadı]"
            res["answer"] = f"{current.rstrip()}\n{marker}"
            return
        res["verified"] = False
        res["answer"] = f"{current.rstrip()}\n[doğrulanamadı: {final_error}]"

    @staticmethod
    def _mark_unverified(res: dict) -> None:
        """Matematik niyetinde doğrulanmamış uzman cevabı ASLA sessizce verilmez: araçlı modda saf ifade
        zaten araç sonucuna düşer; geriye kalan (araçsız mod veya bağımsız beklenen değeri olmayan sözel
        problem) cevaplarına açık '[doğrulanamadı]' notu eklenir."""
        if not numeric_intent(res.get("intent", "")):
            return
        if res.get("verified") is True or res.get("answer_source") == "tool" \
                or str(res.get("answer", "")).startswith(UNSURE):
            return
        if res.get("value") is None:
            return
        res["unverified"] = True
        if UNVERIFIED_NOTE not in res["answer"]:
            res["answer"] = f"{res['answer'].rstrip()} {UNVERIFIED_NOTE}"

    @staticmethod
    def _speaker_key(res: dict) -> str:
        """Cevabı son veren uzman; yedek / emin değilim / şablon dışı sistem cevaplarında Nyx (brain)."""
        if res.get("answer") in (UNSURE, OUT_OF_SCOPE) or str(res.get("fallback", "")).startswith("budget") \
                or str(res.get("answer", "")).endswith(PANDORA_NOTE):
            return "brain"
        if "_speaker" in res:
            return res["_speaker"]
        if res.get("intent") == "physics":
            return res.get("expert_key", "fizik")
        if res.get("intent", "").startswith("math"):
            return "dil" if res.get("story_used") else "mat"
        return "brain"

    def _memory_answer(self, query: str, res: dict) -> None:
        if self.memory is None:
            res["answer"] = f"{display('bellek')} (bellek) bu oturumda açık değil."
            return
        self._with_memory(query, res)
        hits = res.get("memory") or []
        if "memory_error" in res:  # arama hatası "kayıt yok" diye gösterilmez; Nyx bildirir
            res["answer"] = f"Bellek araması başarısız oldu ({res['memory_error']})."
            return
        if not hits:
            res["answer"] = f"Bellekte '{query}' ile ilgili kayıt bulamadım."
        else:
            lines = [f"{i}) {_label(h)}{' '.join(str(h.get('text') or '').split())} [{h['id']}]"
                     for i, h in enumerate(hits, 1)]
            res["answer"] = "Bellekte bulduklarım:\n" + "\n".join(lines)
        res["_speaker"] = "bellek"

    def _gate(self, text: str, out: str, scores, history, res: dict) -> None:
        """Belirsizlik kapısı: ölçüm res["uncertainty"]'e; eşik üstünde cevap 'bilmiyorum' mesajıyla değişir
        (asıl üretim res["answer_raw"]), konu Pandora (merak) kuyruğuna önerilir, açıklama isteği res["clarify"]."""
        ctx = " ".join(str(m.get("content", "")) for m in normalize_history(history, MAX_HISTORY_TURNS))
        if res.get("user_context"):
            ctx = f"{ctx} {res['user_context']}"
        try:
            fam, dil = None, self.experts.get("dil")
            for _ in range(4):  # sarmalayıcı zinciri (akış / gösterim): uzmanın kendi tanıdıklık ölçümü
                fam = getattr(dil, "familiarity", None)
                if fam is not None or getattr(dil, "inner", None) is None:
                    break
                dil = dil.inner
            a = self.uncertainty.assess(text, out, scores, memory=self.memory, context=ctx, familiarity=fam)
        except Exception as e:  # noqa: BLE001 - ölçüm hatası cevabı engellemez
            res["uncertainty_error"] = f"{type(e).__name__}: {e}"
            return
        res["uncertainty"] = {k: v for k, v in a.items() if k != "message"}
        if not a["abstain"]:
            return
        res["answer_raw"], res["answer"], res["abstained"] = out, a["message"], True
        res["_speaker"] = "brain"
        if a.get("clarify"):
            res["clarify"] = a["clarify"]
        if self.pandora is not None and "kisisel" not in a["reasons"]:
            # V5.3: araştırılabilir bilinmeyen → Pandora günlük kuyruğu (merak puanı = belirsizlik puanı); kişisel
            # bilgi araştırılmaz (açıklama istenir). İşçi araştırınca aynı soru 'Araştırdım: …' ile cevaplanır.
            try:
                info = self.pandora.enqueue(text, score=float(a["score"]), origin="brain")
            except Exception as e:  # noqa: BLE001
                res["research_error"] = f"{type(e).__name__}: {e}"
            else:
                res["research"] = info
                if not info.get("new") and info.get("status") in ("failed", "parked_unlearnable"):
                    st = self.pandora.status(info["id"]) or {}
                    res["answer"] = (f"{res['answer']} Daha önce araştırdım ama doğrulayamadım (Pandora #{info['id']}"
                                     + (f": {st.get('failure_reason')}" if st.get("failure_reason") else "") + ").")
                    return
                res["answer"] = f"{res['answer']} Araştırma kuyruğuna aldım (Pandora #{info['id']})."
                wake = getattr(self.pandora, "wake", None)
                if callable(wake):
                    wake()
                return
        if self.curiosity is not None:
            try:
                item_id = self.curiosity.propose(topic=" ".join(text.split())[:120], novelty=0.5,
                                                 uncertainty=float(a["score"]), value=0.5, cost=0.1,
                                                 source="brain")
            except Exception as e:  # noqa: BLE001
                res["curiosity_error"] = f"{type(e).__name__}: {e}"
                return
            res["curiosity"] = {"id": item_id, "reason": "belirsizlik"}
            res["answer"] = f"{res['answer']} Araştırma kuyruğuna (Pandora) aldım."

    def _curiosity_answer(self, res: dict) -> None:
        if self.curiosity is None:
            res["answer"] = f"{display('merak')} (merak) bu oturumda açık değil."
            return
        st = self.curiosity.stats()
        top = self.curiosity.next()
        res["curiosity_stats"] = st
        res["answer"] = (f"Merak kuyruğu: {st['total_items']} konu, kalan bütçe {st['budget_remaining']} adım."
                         + (f" Sıradaki: {top['topic']} ({top['research_id']})." if top else " Sırada konu yok."))
        res["_speaker"] = "merak"

    def _maybe_curious(self, text: str, res: dict) -> None:
        """Doğrulanamayan matematik, 'emin değilim' yedeği veya kapsam dışı istek → merak kuyruğuna
        konu önerisi. Sohbet cevapları (doğrulama kavramı yok) öneri üretmez. curiosity=None → hiçbir
        şey yapılmaz (v0.5 davranışı birebir)."""
        if self.curiosity is None:
            return
        tool_fixed = res.get("answer_source") == "tool"  # uzman yanlış, araç doğru → belirsizlik değil
        if res.get("intent") == "not_yet" and not res.get("addressed"):
            # uzmanı olmayan istek (ör. kod): öğrenilecek konu olarak önerilir (doğrudan hitap hariç)
            try:
                item_id = self.curiosity.propose(topic=" ".join(text.split())[:120], novelty=0.5, uncertainty=0.9,
                                                 value=0.5, cost=0.1, source="brain")
            except Exception as e:  # noqa: BLE001
                res["curiosity_error"] = f"{type(e).__name__}: {e}"
                return
            res["curiosity"] = {"id": item_id, "reason": "henuz_egitilmedi"}
            return
        unsure = res.get("answer") in (UNSURE, OUT_OF_SCOPE) or ("fallback" in res and not tool_fixed)
        unverified = numeric_intent(res.get("intent", "")) and res.get("verified") is not True
        if not (unsure or unverified or tool_fixed):
            return
        topic = " ".join(text.split())[:120]
        try:
            item_id = self.curiosity.propose(topic=topic, novelty=0.5,
                                             uncertainty=0.9 if unsure else (0.5 if tool_fixed else 0.7),
                                             value=0.5, cost=0.1, source="brain")
        except Exception as e:  # noqa: BLE001 - merak hatası cevabı etkilemez
            res["curiosity_error"] = f"{type(e).__name__}: {e}"
            return
        reason = "emin_degilim" if unsure else ("uzman_hatasi" if tool_fixed else "dogrulanamadi")
        res["curiosity"] = {"id": item_id, "reason": reason}
        if res["trace"]:
            res["trace"][-1]["curiosity_id"] = item_id

    def _math(self, text, dec, task_id, trace, budget, res, first_out=_DEFAULT) -> None:
        """Sayısal yol: matematik (Urania) veya fizik (Atlas) uzmanı. Fizikte Atlas formül verirse zincir
        (_physics_chain); vermezse bağımsız beklenen değer yoktur → verified=None ve '[doğrulanamadı]' notu."""
        ex = dec.experts[0] if dec.intent == "physics" and dec.experts else "mat"
        res["expert_key"] = ex
        if dec.intent == "physics" and self.chain and first_out is _DEFAULT:
            first_out = self._physics_chain(text, ex, task_id, trace, budget, res)
            if first_out is _CHAIN_DONE:
                return
        expected = None
        if self.tool_mode == "arac" and dec.intent == "math_expr" and dec.expression:
            try:
                expected = fmt(evaluate(dec.expression))
            except ArithError:
                expected = None
        if self.tool_mode == "arac" and dec.intent == "math_word" and dec.intent != "physics":
            # Çok adımlı sözel problem (araçlı SİSTEM; model başarısı değil): kural+kalıp ayrıştırma + SymPy adımları
            # + arith doğrulaması. Çözülürse beklenen değer olur (uzman uyuşmazsa araç cevabı); çözülemezse dürüstçe
            # "çözemedim" — uzman tahmini doğrulanmamış cevap olarak sunulmaz (uydurma yok).
            from nyxzos.orchestrator.word_solver import solve_word_problem

            sol = solve_word_problem(text)
            res["sozel_cozucu"] = sol
            if sol["durum"] == "cozuldu":
                expected = sol["cevap"]
            elif self.word_solver_strict:
                res["answer"] = f"Bu sözel problemi güvenle çözemedim ({sol['neden']})."
                res["answer_source"], res["verified"], res["value"] = "cozucu", False, None
                res["fallback"] = "sozel_cozucu: " + sol["neden"]
                return
        prompt = mat_prompt(text)
        if first_out is _DEFAULT:
            out = self._call(task_id, ex, prompt, trace, budget, expected_type="number")
        else:
            out = first_out  # zincir Atlas'ı zaten çağırdı (formül yok → eski yol aynı çıktıyla)
        value, unit = parse_answer(out) if out else (None, None)
        ok, why = self._verify(out, expected) if out else (False, "uzman yanıt vermedi")
        if value is None or ok is False:
            reason = ("cevap ayrıştırılamadı ('Cevap:' satırı yok)" if value is None
                      else f"doğrulama başarısız: {why}")
            if not budget.can_call(ex):
                if expected is None:
                    raise BudgetExceeded("düzeltme için bütçe yok")
                out = None  # araçlı mod: düzeltme bütçesi yok → aracın sonucuna düşülür
            else:
                # küçük model talimat izleyemez: aynı eğitim biçimi, gerekçe yalnız zarfta (call.reason)
                out = self._call(task_id, ex, prompt,
                                 trace, budget, kind="correction", index=2, reason=reason, expected_type="number")
            value, unit = parse_answer(out) if out else (None, None)
            ok, why = self._verify(out, expected) if out else (False, why or "uzman yanıt vermedi")
        res["verified"] = ok if value is not None else False
        res["value"], res["unit"] = value, unit
        res["answer_source"] = "expert"
        self._check_steps(ex, text, trace, value, res)
        if expected is not None:
            res["tool"] = {"name": "arith", "expression": dec.expression, "value": expected}
        if (value is None or ok is False) and expected is not None:
            # Araç sonucu uzman içeriğinin yerine geçer. Yanlışlık ile çözümlenemeyen cevabı ayır.
            if value is not None and ok is False:
                res["answer"] = f"Cevap: {expected} (araçla hesaplandı; Urania'nın cevabı {value} yanlıştı)"
            else:
                res["answer"] = f"Cevap: {expected} (araçla hesaplandı)"
            res["answer_source"], res["verified"] = "tool", True
            res["value"], res["unit"] = expected, None
            res["fallback"] = why or "uzman cevabı yok"
            return
        if value is None or ok is False:
            res["answer"] = UNSURE
            res["fallback"] = why or "cevap yok"
            return
        final = f"Cevap: {value}" + (f" {unit}" if unit else "")
        if "dil" not in dec.experts or not budget.can_call("dil"):
            res["answer"] = final
            return
        dil_prompt = (f"{text}\n[Matematik uzmanının sonucu: {value}{' ' + unit if unit else ''}] "
                      f"Bu sonucu kısaca açıkla; son satıra 'Cevap: <değer> [birim]' yaz.")
        story = self._call(task_id, "dil", dil_prompt, trace, budget)
        if story is None:
            res["answer"] = final
            return
        v2, u2 = parse_answer(story)
        # Anlat denetimi: son cevap Mat sonucuyla değer VE birim olarak bağımsız eşleşmeli
        # (birim dönüşümü yapılmaz; farklı birim = uyuşmazlık → Mat şablonu).
        if _num_eq(v2, value) and _unit_eq(u2, unit):
            res["answer"] = story
            res["story_used"] = True
        else:
            res["answer"] = final
            res["anlat_mismatch"] = True


    # -------------------------------------------------------------- çok uzmanlı zincir (V5 P2.1)
    def _answer_multi(self, text: str, gen_kw: dict) -> dict | None:
        """Birden çok bağımsız SAYISAL alt soru ('?' / 'ayrıca' / 'bir de' ile ayrılmış) → paralel çözülür.
        Değilse None (tek soru yolu). Durum: alt sonuçların en zayıfı (anlaşma/çoğunluk doğrulama sayılmaz)."""
        import concurrent.futures as cf

        from nyxzos.orchestrator.chain import split_questions

        parts = split_questions(text)
        if len(parts) < 2:
            return None
        decs = [self._route(p) for p in parts]
        if sum(numeric_intent(d.intent) for d in decs) < 2 or any(d.addressed for d in decs):
            return None
        t0 = time.perf_counter()
        with cf.ThreadPoolExecutor(max_workers=min(len(parts), self.chain_workers),
                                   thread_name_prefix="nyx-alt-soru") as pool:
            subs = list(pool.map(lambda p: self.answer(p, _single=True, **gen_kw), parts))
        trace: list = []
        for sub in subs:
            trace.extend(sub.get("trace") or [])
        status = min((sub.get("status") for sub in subs), key=lambda st: _STATUS_RANK.get(st, 1))
        route_keys = list(dict.fromkeys(k for sub in subs for k in sub.get("route", [])))
        budget = {"calls": sum(sub.get("budget", {}).get("calls", 0) for sub in subs),
                  "tokens": sum(sub.get("budget", {}).get("tokens", 0) for sub in subs)}
        return {"answer": "\n".join(f"{i}) {sub['answer']}" for i, sub in enumerate(subs, 1)),
                "route": route_keys, "intent": "multi", "reason": f"{len(parts)} bağımsız alt soru paralel çözüldü",
                "verified": all(sub.get("verified") is True for sub in subs), "trace": trace,
                "task_id": new_task_id(), "tool_mode": self.tool_mode, "addressed": None, "status": status,
                "segments": [{k: v for k, v in sub.items() if k != "trace"} for sub in subs],
                "speaker_key": "brain", "speaker": display("brain"), "budget": budget,
                "chain": {"parallel": True, "parts": parts, "elapsed_ms": int((time.perf_counter() - t0) * 1000)}}

    def _physics_chain(self, text, ex, task_id, trace, budget, res):
        """Atlas → (araç ‖ Urania) → doğrulayıcı → Kalliope → bellek. Atlas formül vermezse Atlas'ın çıktısını
        döndürür (eski yol devam eder); zincir cevabı yazdıysa _CHAIN_DONE."""
        from nyxzos.orchestrator.chain import (
            DEFAULT_G, ChainRunner, StepLog, expert_number, extract_formula, matches, numeric_expression,
            parse_segment, standard_formula, tool_evaluate, _fmt,
        )

        seg = parse_segment(text)
        runner = ChainRunner(budget, self.chain_workers)
        info: dict[str, Any] = {"quantities": [{"symbol": q.symbol, "value": q.value, "dim": q.dim, "text": q.text}
                                               for q in seg.quantities], "target": seg.target}
        res["chain"] = info
        try:
            raw: dict = {}
            r = runner.run_group([("formul", "uzman", ex, lambda: self._call(
                task_id, ex, mat_prompt(text), trace, budget, expected_type="number", raw=raw))])
            out = r["formul"]  # normalize edilmiş (eski yol bununla devam eder)
            full = raw.get("text") or out
            if out is None and runner.steps[-1].status == "zaman_asimi":
                res.update(answer=UNSURE, verified=None, fallback="zaman bütçesi aşıldı (Atlas)")
                return _CHAIN_DONE
            known = {q.symbol for q in seg.quantities}
            formula = extract_formula(full, known) if full else None
            library = None
            if (formula is None or seg.target is None) and self.tool_mode == "arac":
                # Atlas formül vermedi: araçlı modda standart formül kütüphanesi (deterministik, birim kontrollü).
                # Sonuç 'aracla_hesaplandi' — model başarısı sayılmaz (Atlas'ın kendi sayısı eşleşmedikçe).
                library = standard_formula(seg)
                if library is not None:
                    formula = library[:2]
            if formula is None or seg.target is None:
                info["formul"] = None
                return out  # eski fizik yolu (Atlas'ın sayısı, '[doğrulanamadı]')
            lhs, rhs = formula
            g = seg.g if seg.g is not None else DEFAULT_G
            info.update(formul=f"{lhs} = {rhs}", formul_kaynagi="arac_kutuphanesi" if library else ex, g=g,
                        g_varsayildi=seg.g is None and "g" in rhs)
            if library:
                info["formul_adi"] = library[2]
            mat_ok = "mat" in self.experts and budget.can_call("mat")
            num_expr = numeric_expression(rhs, seg.quantities, g)
            r2 = runner.run_group([
                ("arac", "arac", None, lambda: tool_evaluate(rhs, seg.quantities, seg.target, g)),
                ("capraz", "uzman", "mat", (lambda: self._call(task_id, "mat", mat_prompt(num_expr), trace, budget,
                                                               expected_type="number")) if mat_ok else (lambda: None)),
            ])
            tool = r2["arac"] or {"ok": False, "error": "araç sonucu yok (zaman aşımı/hata)"}
            vals = {ex: expert_number(out), "mat": expert_number(r2["capraz"])}  # Atlas'ın kendi sayısı da
            vals = {k: v for k, v in vals.items() if v is not None}
            ver: dict[str, Any] = {"birim": tool.get("dim_ok"), "arac": tool, "uzman_degerleri": vals,
                                   "formul_dogrulugu": "yalnız boyut analizi"}
            if len(vals) == 2:
                a, b = list(vals.values())
                ver["celiski"] = not (matches(a, float(b)) or matches(b, float(a)))
            info["dogrulama"] = ver
            runner.group += 1
            runner.steps.append(StepLog("dogrula", "dogrulayici", None, runner.group,
                                        "tamam" if tool.get("ok") else "basarisiz", runner._ms(), runner._ms()))
            if not tool.get("ok"):
                res["verified"], res["value"], res["unit"] = None, None, None
                if tool.get("missing"):
                    res["answer"] = (f"Bu soruyu hesaplamak için şu değer(ler) gerekli: {', '.join(tool['missing'])}. "
                                     "Verir misin?")
                    res["clarify"] = True
                else:
                    res["answer"] = UNSURE
                res["fallback"] = tool.get("error", "araç hesaplayamadı")
                return _CHAIN_DONE  # uzmanlar anlaşsa bile doğrulanmış sayılmaz
            value = _fmt(tool["value"])          # kanonik (parse_answer biçimi: nokta ondalık)
            shown = value.replace(".", ",")      # metinde Türkçe ondalık virgül ("1.428" binlik okunur)
            unit = tool["unit"]
            raw_matched = [k for k, v in vals.items() if matches(v, tool["value"])]
            matched = raw_matched
            if library:  # formül araçtan: Urania'nın aritmetiği fizik başarısı değil; yalnız Atlas'ın sayısı sayılır
                ver["urania_aritmetik_eslesti"] = "mat" in raw_matched
                matched = [k for k in raw_matched if k == ex]
            ver["eslesen_uzmanlar"] = matched
            ver["yanlis_uzmanlar"] = [k for k in vals if k not in raw_matched]
            res.update(value=value, unit=unit, verified=True, answer_source="expert" if matched else "tool",
                       tool={"name": "sympy", "expression": rhs, "value": value, "unit": unit})
            if library and not matched:
                res["_speaker"] = "brain"  # formül de sayı da araçtan: Atlas konuşmuş gibi gösterilmez
            src_txt = f"araç kütüphanesi: {library[2]}; {display(ex)} formül vermedi" if library else display(ex)
            note = f"Formül: {lhs} = {rhs} ({src_txt}); hesap: araç (SymPy), birim denetimi geçti" \
                   + (f"; g = {_fmt(g).replace('.', ',')} m/s² alındı" if info["g_varsayildi"] else "") + "."
            final = f"Cevap: {shown} {unit}\n{note}"
            res["answer"] = final
            if "dil" in self.experts and budget.can_call("dil"):
                dil_prompt = (f"{text}\n[Doğrulanmış sonuç: {lhs} = {shown} {unit}; formül {lhs} = {rhs}] "
                              f"Bu sonucu kısaca Türkçe açıkla; son satıra 'Cevap: <değer> <birim>' yaz.")
                r3 = runner.run_group([("anlat", "uzman", "dil", lambda: self._call(task_id, "dil", dil_prompt, trace,
                                                                                   budget))])
                story = r3["anlat"]
                if story:
                    v2, u2 = parse_answer(story)
                    if v2 is not None and matches(v2, tool["value"]) and _unit_eq(u2, unit):
                        res["answer"], res["story_used"], res["_speaker"] = story, True, "dil"
                    else:
                        res["anlat_mismatch"] = True
            if self.memory is not None:
                status = "dogrulandi" if matched else "aracla_hesaplandi"
                try:
                    import inspect as _inspect

                    kw = {"kind": "fact", "source": "brain:zincir",
                          "meta": {"status": status, "guven": 0.95 if matched else 0.85,
                                   "formul": f"{lhs} = {rhs}", "task_id": task_id}}
                    params = _inspect.signature(self.memory.add).parameters
                    if "namespace" in params or any(p.kind == p.VAR_KEYWORD for p in params.values()):
                        # denetim bulgusu: sistemin hesapladığı sonuç kullanıcı beyanı DEĞİL → research ad alanı
                        # (varsayılan 'user' idi; UI'da kullanıcı hafızası gibi listeleniyordu)
                        kw.update(namespace="research", verification_status="dogrulandi",
                                  confidence=0.95 if matched else 0.85)
                    mid = self.memory.add(f"{text} → {shown} {unit} ({lhs} = {rhs})", **kw)
                    res["memory_saved"] = {"id": mid, "status": status}
                except Exception as e:  # noqa: BLE001 - bellek hatası cevabı etkilemez
                    res["memory_error"] = f"{type(e).__name__}: {e}"
            return _CHAIN_DONE
        finally:
            info["steps"] = runner.log()
            info["elapsed_ms"] = runner._ms()
            runner.close()


    # -------------------------------------------------------------- çok turlu sohbet + kullanıcı hafızası (V5.1)
    def _remember_user(self, text: str, res: dict, task_id: str) -> None:
        if self.memory is None or not hasattr(self.memory, "list_records"):
            return
        from nyxzos.orchestrator.user_memory import extract_user_facts, remember

        facts = extract_user_facts(text)
        if not facts:
            return
        try:
            res["user_memory"] = remember(self.memory, facts, turn=task_id)
        except Exception as e:  # noqa: BLE001 - hafıza hatası cevabı engellemez
            res["memory_error"] = f"{type(e).__name__}: {e}"

    def _chat_messages(self, text, prompt, mem_ids, history, res):
        """Sohbet istemi: sistem = bellek bilgisi + kullanıcı beyanları; geçmiş = son K tur; data.sft.format_chat
        biçiminde mesaj listesi (eğitim şablonu). Mesaj kabul etmeyen uzman için düz istem de güncellenir."""
        system_parts = []
        if prompt.startswith("<system>"):
            first, _, _rest = prompt.partition("\n")
            system_parts.append(first[len("<system>"):].strip())
        if self.memory is not None and hasattr(self.memory, "list_records"):
            from nyxzos.orchestrator.user_memory import user_context

            try:
                ctx, ids = user_context(self.memory, text)
            except Exception as e:  # noqa: BLE001
                ctx, ids = "", []
                res["memory_error"] = f"{type(e).__name__}: {e}"
            if ctx:
                system_parts.append(ctx)
                mem_ids = list(mem_ids or []) + ids
                res["user_context"] = ctx
        if self.persona is not None:
            try:
                system_parts.append(self.persona.summary())
                res["persona"] = system_parts[-1]
            except Exception as e:  # noqa: BLE001
                res["persona_error"] = f"{type(e).__name__}: {e}"
        hist = normalize_history(history, self.history_turns)
        system = " | ".join(p for p in system_parts if p)
        if system and not self.sft_system:
            res["sistem_mesaji"] = "atlandi (SFT verisinde sistem mesajı yok)"
            system = ""
        messages = ([{"role": "system", "content": system}] if system else []) + hist + \
            [{"role": "user", "content": text}]
        res["history_turns"] = len(hist) // 2
        if self.dil_mode.get("sft"):
            res["dil_modu"] = "sft"  # format_chat şablonu + <end_turn>/rol kimliğinde durma (cli.chat)
        plain = f"<system>{system}\n{text}" if system else text
        return plain, messages, mem_ids


    # -------------------------------------------------------------- dünya: önce tahmin, sonra simülasyon (V5 §12–13)
    def _world_answer(self, text: str, res: dict) -> None:
        """Varsayılan sahne (oda, 0,75 m masa, 10 cm/0,5 kg küp) üzerinde soru eylemi: önce tahmin (Gaia varsa
        GaiaPredictor, yoksa analitik), sonra sahte Unity ortamında (nyx-world/1) simülasyon; karşılaştırma düz metin
        (Kalliope'nin anlatacağı biçim). Beklenmeyen olay → araştırma günlüğü (verilmişse)."""
        from nyxzos.orchestrator.router import lower_tr
        from nyxzos.world.fake_env import TABLE_TOP, FakeUnityEnv, reset_msg, table_scene
        from nyxzos.world_model.loop import AnalyticPredictor, predict_then_simulate

        norm = lower_tr(text)
        drop = any(w in norm for w in ("bırak", "düşür"))
        env = FakeUnityEnv("brain-dunya")
        if drop:
            scene = table_scene(with_ramp=False, with_sphere=False)
            scene["objects"][1]["position"] = [1.5, 1.2, 0.0]  # küp elde, zeminden 1,2 m yukarıda
            verb, force, duration, horizon = "drop", [0.0, 0.0, 0.0], 0.05, 1.0
        else:
            scene = table_scene(cube_x=0.45, with_ramp=False, with_sphere=False)
            verb, force, duration, horizon = "push", [6.0, 0.0, 0.0], 0.1, 1.2
        obs = env.handle(reset_msg(scene, experiment_id="brain-dunya"))[0]
        predictor = self.world_predictor or AnalyticPredictor()
        rep = predict_then_simulate(env, obs, predictor, target="kup", verb=verb, force=force, duration=duration,
                                    horizon=horizon, journal=self.research_journal, question=text)
        p, sim = rep["tahmin"], rep["simulasyon"]
        f = lambda v: f"{v:.2f}".replace(".", ",")  # noqa: E731
        if drop:
            guess = f"küp {f(p.get('dusus_yuksekligi', 1.15))} m düşer" + (
                f" ve yaklaşık {f(p['inis_zamani'])} s sonra yere iner" if p.get("inis_zamani") is not None
                else "; iniş zamanı tahmin edilmedi")
            seen = f"küp yere indi (son konum yüksekliği {f(sim['son_konum'][1])} m)"
            setup = "Varsayımlar: 0,5 kg, 10 cm küp; zeminden 1,2 m yükseklikten bırakılıyor."
        else:
            if p["masadan_duser"]:  # tahminci iniş ayrıntısı vermeyebilir (ör. Gaia ufuk içinde inişi görmedi)
                guess = "küp masanın kenarından düşer"
                if p.get("inis_zamani") is not None and p.get("inis_x") is not None:
                    guess += (f"; yaklaşık {f(p['inis_zamani'])} s sonra masa kenarından {f(p['inis_x'] - 0.6)} m "
                              "ötede yere iner")
                else:
                    guess += "; iniş zamanı/konumu tahmin edilmedi"
            else:
                guess = f"küp masada kalır, son konumu x = {f(p['son_konum'][0])} m"
            seen = ("küp masadan düştü" if sim["masadan_dustu"] else "küp masada kaldı") + \
                f", son konum x = {f(sim['son_konum'][0])} m, y = {f(sim['son_konum'][1])} m"
            setup = (f"Varsayımlar: 0,5 kg, 10 cm küp masa kenarına 0,15 m uzakta; masa {f(TABLE_TOP)} m; "
                     "μ = 0,3; itme 6 N × 0,1 s.")
        if rep["beklenmeyen"]:
            verdict = f"Beklenmeyen olay: {rep['neden']}."
            if rep.get("arastirma_id"):
                verdict += f" Araştırma günlüğüne kaydedildi ({rep['arastirma_id']})."
        else:
            verdict = f"Tahmin simülasyonla uyumlu (konum farkı RMSE {rep['pos_rmse']:.3f} m).".replace(".", ",", 1)
        src = "Gaia" if getattr(predictor, "name", "") == "gaia" else "analitik fizik"
        res["answer"] = (f"Tahmin ({src}): {guess}. Simülasyon (Python fizik ortamı; Unity bağlı değil): {seen}. "
                         f"{verdict} {setup}")
        res["world"] = rep
        res["verified"] = not rep["beklenmeyen"]
        res["_speaker"] = "dunya"
