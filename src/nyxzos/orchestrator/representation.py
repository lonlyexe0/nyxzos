"""Uzman run'ının sayı gösterimi (BE1: E6 ters cevapla eğitildi, Brain çevirmiyordu → araçsız 0/24).

    from nyxzos.orchestrator.representation import read_representation, wrap_expert
    rep = read_representation(run_dir, override={"reverse_answer": False})   # config geçersiz kılar
    fn = wrap_expert(make_expert_callable(...), rep)                         # gösterim yoksa fn aynen döner

Kaynak (alan başına öncelik): config override > <run>/gosterim.json > <run>/results.json > <run>/../results.json
> en son checkpoint'in state.json "train_options"ı (position_coupling, abacus, nope) > varsayılan. Alanlar (train.recipes mat_smoke ile aynı):
  reverse_answer   — model cevap rakamlarını ters yazar → çıktıdaki ilk rakam dizisi geri çevrilir
  reverse_operands — eğitimde sorudaki sayılar ters → istemdeki soru sayıları ters çevrilir
  pad_width        — eğitimde işlenenler sıfırla doldurulmuş → istemde aynı dolgu; cevaptaki baştaki sıfırlar atılır
  answer_pad       — eğitim cevabı sıfırla doldurulmuş → cevaptaki baştaki sıfırlar atılır
  abacus, nope     — model düzeyinde; checkpoint'ten kendiliğinden kurulur (yalnız bilgi için okunur). Eğitimdeki
                     rastgele Abacus ofseti çıkarımda 0 (abacus_offset verilmez).
  position_coupling — konum kimlikleri (arXiv:2405.20671): çıkarımda eğitimdeki şema ofset 0 ile uygulanır
                     (position_fn_for; cli.chat.make_expert_callable checkpoint'ten OTOMATİK kurar). Eğitimdeki
                     rastgele konum ofseti (rand_pos_offset) çıkarımda 0 (bitişik konumlar).
  mul_scratchpad   — çarpma ara adımlı eğitildi (none|partial|full[:hiza]): çarpma sorusunda istem "Soru: q\n"
                     (eğitim öneki; sondaki "Cevap:" atılır), çıktıdan YALNIZ açık 'Cevap:' satırı kullanıcıya
                     (gösterim dönüşümü yalnız o satıra), ara adımlar StepText.steps → Brain izi (evidence.steps).
İstem dönüşümü yalnız "Soru: …" kısmına uygulanır (önce dolgu, sonra ters — eğitimle aynı sıra). Sarılmış
uzman akış (.stream) sunmaz: ters rakamlar kullanıcıya akmasın diye tek parça üretilir.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

KEYS = ("reverse_answer", "reverse_operands", "pad_width", "answer_pad", "abacus", "nope", "position_coupling",
        "mul_scratchpad", "scratchpads", "code_plan")
_DEFAULTS: dict[str, Any] = {"reverse_answer": False, "reverse_operands": False, "pad_width": None,
                             "answer_pad": False, "abacus": None, "nope": False,
                             "position_coupling": None, "mul_scratchpad": "none", "scratchpads": {},
                             "code_plan": "none"}
_NUM = re.compile(r"\d+")
_SORU = re.compile(r"(Soru:\s*)(.*?)(\n|$)", re.S)


def read_representation(run_dir, override: dict | None = None) -> dict[str, Any]:
    """{alan: değer, ..., "kaynak": {alan: kaynak}}; override'daki bilinmeyen alan → ValueError."""
    override = dict(override or {})
    bad = set(override) - set(KEYS)
    if bad:
        raise ValueError(f"gösterim: bilinmeyen alanlar {sorted(bad)} (geçerli: {list(KEYS)})")
    run = Path(run_dir)
    srcs: list[tuple[str, dict]] = []
    for name, f in (("gosterim.json", run / "gosterim.json"), ("results.json", run / "results.json"),
                    ("../results.json", run.parent / "results.json")):
        if f.is_file():
            try:
                d = json.loads(f.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(d, dict):
                if name.endswith("results.json") and isinstance(d.get("abacus"), dict):
                    d = d | {"abacus": d["abacus"].get("rand_offset")}
                if isinstance(d.get("mul_scratchpad"), dict):  # results.json: {"mod": …, …}
                    d = d | {"mul_scratchpad": d["mul_scratchpad"].get("mod")}
                srcs.append((name, d))
    to = checkpoint_train_options(run)
    if to:
        srcs.append(("state.json", {"position_coupling": to.get("position_coupling"),
                                    "abacus": to.get("abacus_rand_offset") if to.get("abacus_positions") else None,
                                    "nope": to.get("nope")}))
    rep: dict[str, Any] = {}
    kaynak: dict[str, str] = {}
    for k in KEYS:
        if k in override:
            rep[k], kaynak[k] = override[k], "config"
            continue
        for name, d in srcs:
            if k in d and d[k] is not None:
                rep[k], kaynak[k] = d[k], name
                break
        else:
            rep[k], kaynak[k] = _DEFAULTS[k], "varsayılan"
    rep["kaynak"] = kaynak
    return rep


def checkpoint_train_options(run_dir) -> dict:
    """<run>/LATEST'in (yoksa en son gen-*) state.json'ındaki "train_options" ({} yoksa/okunamazsa)."""
    run = Path(run_dir)
    gens = []
    latest = run / "LATEST"
    if latest.is_file():
        gens.append(run / latest.read_text(encoding="utf-8").strip())
    gens += sorted(run.glob("gen-*"), reverse=True)
    for g in gens:
        f = g / "state.json"
        if f.is_file():
            try:
                return dict(json.loads(f.read_text(encoding="utf-8")).get("train_options") or {})
            except (OSError, ValueError, TypeError):
                return {}
    return {}


def position_fn_for(tokenizer, info: dict | None):
    """Position Coupling şeması ({max_offset, operand_lsb, answer_lsb}) → çıkarım konum fonksiyonu (ofset 0;
    train.recipes.position_coupling_fns'in değerlendirme yolu, mat_eval_only ile aynı). info boşsa None."""
    if not info:
        return None
    from nyxzos.train.recipes import position_coupling_fns

    return position_coupling_fns(tokenizer, info)[1]


def loaded_position_fn(loaded):
    """Yüklenmiş run'ın checkpoint'indeki (state["train_options"]["position_coupling"]) şemadan konum fonksiyonu;
    PC'siz run → None (eski yol birebir)."""
    opts = (getattr(loaded, "state", None) or {}).get("train_options") or {}
    return position_fn_for(loaded.tokenizer, opts.get("position_coupling"))


def needs_wrap(rep: dict) -> bool:
    return bool(rep.get("reverse_answer") or rep.get("reverse_operands") or rep.get("pad_width")
                or rep.get("answer_pad") or uses_scratchpad(rep) or code_plan_mode(rep) != "none")


CODE_PLAN_MODES = ("none", "comment", "first")
_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.S)


def code_plan_mode(rep: dict) -> str:
    mode = str(rep.get("code_plan") or "none")
    return mode if mode in CODE_PLAN_MODES else "none"


def split_plan_code(text: str, mode: str) -> tuple[list[str], str | None]:
    """Planlı kod çıktısı → (plan satırları, yalnız kod). comment: kod bloğunun başındaki '#' satırları plan;
    first: bloktan önceki 'Plan:' altındaki '- ' satırları plan. Kod bloğu yoksa (…, None)."""
    m = next((x for x in _FENCE.finditer(text or "") if x.group(1).lower() in ("python", "py", "python3", "")), None)
    if m is None:
        return [], None
    body = m.group(2).strip("\n")
    plan: list[str] = []
    if mode == "comment":
        lines = body.split("\n")
        i = 0
        while i < len(lines) and lines[i].lstrip().startswith("#"):
            plan.append(lines[i].lstrip()[1:].strip())
            i += 1
        body = "\n".join(lines[i:])
    elif mode == "first":
        head = (text or "")[:m.start()]
        plan = [ln.strip()[1:].strip() for ln in head.splitlines() if ln.strip().startswith(("-", "*"))]
    return [p for p in plan if p], body


def uses_scratchpad(rep: dict) -> bool:
    return str(rep.get("mul_scratchpad") or "none").split(":")[0] not in ("", "none") or any(
        str(v) != "none" for v in (rep.get("scratchpads") or {}).values())


# Diğer ara adımlı türler (data.synth_math.kind_scratchpad_lines; gosterim.json "scratchpads": {tür: mod}) —
# soru metninden tür tanıma, synth_math şablonlarına göre TUTUCU (eşleşmezse eski "Cevap:" istemi).
_KIND_RE = {
    "div_rem": re.compile(r"kalan", re.I),
    "frac_add": re.compile(r"\d+/\d+\s*\+\s*\d+/\d+|kesirlerine \+ işlemi"),
    "percent": re.compile(r"%\d|yüzde \d", re.I),
    "paren": re.compile(r"\(\s*\d+\s*[+−-]\s*\d+\s*\)|(?:farkını|toplamını) bulup \d+ ile çarpın"),
    "algebra": re.compile(r"\d+x\b|\bx'|\bx değerini", re.I),
}


def scratchpad_kind(prompt: str, rep: dict) -> str | None:
    """Bu istem ara adımlı eğitilmiş bir türe mi ait? 'mul' veya scratchpads'teki tür adı; değilse None."""
    if str(rep.get("mul_scratchpad") or "none").split(":")[0] not in ("", "none") and is_mul_question(prompt):
        return "mul"
    m = _SORU.search(prompt)
    q = m.group(2) if m else prompt
    for kind, mode in (rep.get("scratchpads") or {}).items():
        if str(mode) != "none" and kind in _KIND_RE and _KIND_RE[kind].search(q):
            return kind
    return None


_MUL_OP = re.compile(r"×|\*|çarp", re.I)


def is_mul_question(prompt: str) -> bool:
    """İki tam sayılı çarpma sorusu mu (eğitimdeki synth_math çarpma şablonları: "a × b", "a * b", "çarpımı")."""
    m = _SORU.search(prompt)
    q = m.group(2) if m else prompt
    return len(_NUM.findall(q)) == 2 and bool(_MUL_OP.search(q)) and not re.search(r"[/.,]\d", q)


class StepText(str):
    """Kullanıcıya giden cevap satırı (str); .steps = ara adım satırları, .raw = uzmanın tam çıktısı (iz)."""
    steps: list[str]
    raw: str


def split_scratchpad(text: str) -> tuple[str, list[str]]:
    """(ilk 'Soru:'dan önceki açık 'Cevap:' satırı ya da "", o satırdan önceki ara adımlar)."""
    head = re.split(r"(?i)\bsoru\s*:", text or "", maxsplit=1)[0]
    steps = []
    for ln in head.splitlines():
        m = re.search(r"(?i)cevap\s*:", ln)
        if m:
            return ln[m.start():].strip(), steps
        if ln.strip():
            steps.append(ln.strip())
    return "", steps


def adapt_prompt(prompt: str, rep: dict) -> str:
    """'Soru: …' kısmındaki sayılar: önce pad_width dolgusu, sonra (reverse_operands) ters."""
    pw = int(rep.get("pad_width") or 0)
    rev = bool(rep.get("reverse_operands"))
    if not pw and not rev:
        return prompt

    def fix_q(q: str) -> str:
        if pw:
            q = _NUM.sub(lambda m: m.group().zfill(pw), q)
        if rev:
            q = _NUM.sub(lambda m: m.group()[::-1], q)
        return q

    m = _SORU.search(prompt)
    if m is None:  # eğitim biçimi dışı istem: tüm metin soru sayılır
        return fix_q(prompt)
    return prompt[:m.start(2)] + fix_q(m.group(2)) + prompt[m.end(2):]


def _is_non_integer(text: str, m: re.Match) -> bool:
    """Eşleşen rakam dizisi bir kesrin/ondalığın parçası mı ("12/5", "3.75", "3,75")?"""
    after, before = text[m.end():m.end() + 2], text[max(0, m.start() - 2):m.start()]
    return bool(re.match(r"[/.,]\d", after) or re.search(r"\d[/.,]$", before))


def adapt_output(text: str, rep: dict) -> str:
    """Çıktıdaki ilk rakam dizisi: (reverse_answer) geri çevrilir; (pad_width/answer_pad/ters) baştaki sıfırlar
    atılır ("0" korunur). Diğer metin aynen kalır."""
    m = _NUM.search(text or "")
    if m is None:
        return text
    digits = m.group()
    if _is_non_integer(text, m):  # kesir/ondalık: eğitimdeki reverse_digits bunları ters yazmaz
        return text
    if rep.get("reverse_answer"):
        digits = digits[::-1]
    if rep.get("pad_width") or rep.get("answer_pad") or rep.get("reverse_answer"):
        digits = digits.lstrip("0") or "0"
    return text[:m.start()] + digits + text[m.end():]


_KISMI = re.compile(r"^kısmi:\s*(\d+)\s*×\s*(\d+)\s*=\s*(\d+)\s*$")
_TOPLAM = re.compile(r"^toplam:\s*(\d+)\s*\+\s*(\d+)\s*=\s*(\d+)\s*$")


def check_mul_steps(steps: list[str], rep: dict, a: int, b: int, answer: str | None) -> dict:
    """Ara adımların kendi içinde tutarlılığı (orchestrator.arith ile yeniden hesap; model yönündeki sayılar önce
    gösterimden çevrilir): her "kısmi: A × M = P" — A = a, M = çarpanın j. basamağı (':hiza' ise d·10^j yazımı),
    P = a·d·10^j; her "toplam: S + P = S'" — S + P = S' ve birikim zinciri; son değer (full: son toplam,
    partial: kısmi çarpımların toplamı) = 'Cevap:' değeri. Dönüş {"tutarli", "satir", "hatalar"}."""
    from nyxzos.orchestrator.arith import ArithError, evaluate

    rev_op, rev_ans = bool(rep.get("reverse_operands")), bool(rep.get("reverse_answer"))
    align = str(rep.get("mul_scratchpad") or "").endswith(":hiza")

    def op(t):
        return int(t[::-1] if rev_op else t)

    def an(t):
        return int(t[::-1] if rev_ans else t)

    def calc(expr):
        try:
            return int(evaluate(expr))
        except (ArithError, ValueError):
            return None

    errs: list[str] = []
    digits = [int(c) for c in reversed(str(b))]
    partials, sums, j = [], [], 0
    for ln in steps:
        m, t = _KISMI.match(ln), _TOPLAM.match(ln)
        if m:
            A, mult, P = op(m.group(1)), op(m.group(2)), an(m.group(3))
            if j >= len(digits):
                errs.append(f"fazla kısmi satır: {ln}")
                break
            want_mult = digits[j] * 10 ** j if align else digits[j]
            if A != a:
                errs.append(f"kısmi {j + 1}: çarpılan {A} ≠ {a}")
            if mult != want_mult:
                errs.append(f"kısmi {j + 1}: çarpan {mult} ≠ {want_mult}")
            exact = calc(f"{A} * {mult}" + ("" if align else f" * {10 ** j}"))
            if exact is None or P != exact:
                errs.append(f"kısmi {j + 1}: {P} ≠ araç {exact}")
            partials.append(P)
            j += 1
        elif t:
            S, P, S2 = an(t.group(1)), an(t.group(2)), an(t.group(3))
            exact = calc(f"{S} + {P}")
            if exact is None or S2 != exact:
                errs.append(f"toplam {len(sums) + 1}: {S2} ≠ araç {exact}")
            sums.append(S2)
        else:
            errs.append(f"tanınmayan satır: {ln}")
    if j != len(digits):
        errs.append(f"kısmi satır sayısı {j} ≠ çarpan basamağı {len(digits)}")
    final = sums[-1] if sums else (calc(" + ".join(map(str, partials))) if partials else None)
    try:
        got = int(str(answer)) if answer is not None else None
    except ValueError:
        got = None
    if final is not None and got is not None and final != got:
        errs.append(f"ara adım sonucu {final} ≠ cevap {got}")
    return {"tutarli": not errs, "satir": len(steps), "hatalar": errs[:5]}


def wrap_expert(fn: Callable, rep: dict) -> Callable:
    """Gösterim gerekmiyorsa fn'in kendisi; aksi halde istem/çıktı uyarlayan sarmalayıcı (üretim kwargs'ı
    fn'in kabul ettikleriyle süzülür; .stream yok)."""
    if not needs_wrap(rep):
        return fn
    from nyxzos.orchestrator.streaming import filter_kwargs

    def wrapped(prompt: str, **kw):
        if code_plan_mode(rep) != "none":  # planlı Hephaistos: plan ize, yalnız kod kullanıcıya
            raw = str(fn(prompt, **filter_kwargs(fn, kw)))
            plan, code = split_plan_code(raw, code_plan_mode(rep))
            if code is None:
                return raw
            out = StepText(f"```python\n{code}\n```")
            out.steps, out.raw = [f"plan: {p}" for p in plan], raw
            return out
        if uses_scratchpad(rep) and scratchpad_kind(prompt, rep) is not None:
            p = adapt_prompt(prompt, rep)
            p = re.sub(r"\n?Cevap:\s*$", "\n", p) if p.rstrip().endswith("Cevap:") else p
            raw = str(fn(p, **filter_kwargs(fn, kw)))
            line, steps = split_scratchpad(raw)
            out = StepText(adapt_output(line, rep) if line else "")
            out.steps, out.raw = steps, raw  # ara adımlar izde; kullanıcıya yalnız cevap satırı
            return out
        return adapt_output(fn(adapt_prompt(prompt, rep), **filter_kwargs(fn, kw)), rep)

    wrapped.representation = {k: rep.get(k) for k in KEYS}  # type: ignore[attr-defined]
    wrapped.inner = fn  # type: ignore[attr-defined]
    return wrapped
