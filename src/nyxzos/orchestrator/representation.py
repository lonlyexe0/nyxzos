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
        "mul_scratchpad")
_DEFAULTS: dict[str, Any] = {"reverse_answer": False, "reverse_operands": False, "pad_width": None,
                             "answer_pad": False, "abacus": None, "nope": False,
                             "position_coupling": None, "mul_scratchpad": "none"}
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
                or rep.get("answer_pad") or uses_scratchpad(rep))


def uses_scratchpad(rep: dict) -> bool:
    return str(rep.get("mul_scratchpad") or "none").split(":")[0] not in ("", "none")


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


def wrap_expert(fn: Callable, rep: dict) -> Callable:
    """Gösterim gerekmiyorsa fn'in kendisi; aksi halde istem/çıktı uyarlayan sarmalayıcı (üretim kwargs'ı
    fn'in kabul ettikleriyle süzülür; .stream yok)."""
    if not needs_wrap(rep):
        return fn
    from nyxzos.orchestrator.streaming import filter_kwargs

    def wrapped(prompt: str, **kw):
        if uses_scratchpad(rep) and is_mul_question(prompt):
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
