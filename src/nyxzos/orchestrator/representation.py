"""Uzman run'ının sayı gösterimi (BE1: E6 ters cevapla eğitildi, Brain çevirmiyordu → araçsız 0/24).

    from nyxzos.orchestrator.representation import read_representation, wrap_expert
    rep = read_representation(run_dir, override={"reverse_answer": False})   # config geçersiz kılar
    fn = wrap_expert(make_expert_callable(...), rep)                         # gösterim yoksa fn aynen döner

Kaynak (alan başına öncelik): config override > <run>/gosterim.json > <run>/results.json > <run>/../results.json
> varsayılan. Alanlar (train.recipes mat_smoke ile aynı):
  reverse_answer   — model cevap rakamlarını ters yazar → çıktıdaki ilk rakam dizisi geri çevrilir
  reverse_operands — eğitimde sorudaki sayılar ters → istemdeki soru sayıları ters çevrilir
  pad_width        — eğitimde işlenenler sıfırla doldurulmuş → istemde aynı dolgu; cevaptaki baştaki sıfırlar atılır
  answer_pad       — eğitim cevabı sıfırla doldurulmuş → cevaptaki baştaki sıfırlar atılır
  abacus, nope     — model düzeyinde; checkpoint'ten kendiliğinden kurulur (yalnız bilgi için okunur)
İstem dönüşümü yalnız "Soru: …" kısmına uygulanır (önce dolgu, sonra ters — eğitimle aynı sıra). Sarılmış
uzman akış (.stream) sunmaz: ters rakamlar kullanıcıya akmasın diye tek parça üretilir.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

KEYS = ("reverse_answer", "reverse_operands", "pad_width", "answer_pad", "abacus", "nope", "position_coupling")
_DEFAULTS: dict[str, Any] = {"reverse_answer": False, "reverse_operands": False, "pad_width": None,
                             "answer_pad": False, "abacus": None, "nope": False,
                             "position_coupling": None}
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
                srcs.append((name, d))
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


def needs_wrap(rep: dict) -> bool:
    return bool(rep.get("reverse_answer") or rep.get("reverse_operands") or rep.get("pad_width")
                or rep.get("answer_pad"))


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
        return adapt_output(fn(adapt_prompt(prompt, rep), **filter_kwargs(fn, kw)), rep)

    wrapped.representation = {k: rep.get(k) for k in KEYS}  # type: ignore[attr-defined]
    wrapped.inner = fn  # type: ignore[attr-defined]
    return wrapped
