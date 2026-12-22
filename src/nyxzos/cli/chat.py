"""Çok turlu sohbet REPL CLI: `python -m nyxzos.cli.chat`.

İki çalışma modu:
- Tek model (v0.2): `--run runs/X [--ckpt ...] [--once "soru"]`
- Ana beyin (v0.3): `--brain --dil-run runs/A --mat-run runs/B [--once "soru"]`
  (`--dil-run` ve `--mat-run` aynı dizin olabilir; bu durumda model tek kez yüklenir.)
"""
from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path
from typing import Any, Callable, Sequence, TextIO

import torch

from nyxzos.cli.common import LoadedRun, load_run, make_generator
from nyxzos.common.interfaces import (
    ASSISTANT_ID,
    BOS_ID,
    END_TURN_ID,
    EOS_ID,
    SYSTEM_ID,
    Tokenizer,
    USER_ID,
)
from nyxzos.common.names import AVAILABLE, DISPLAY_NAMES, NOT_YET, display
from nyxzos.data.sft import REPLY_STOP_IDS, cut_reply, cut_role_text, fit_chat_prompt, format_chat
from nyxzos.eval.math_verify import verify
from nyxzos.memory import MemoryStore

EXIT_COMMANDS: frozenset[str] = frozenset({"/cikis", "/çıkış", "/exit", "/quit"})
STOP_IDS: tuple[int, ...] = REPLY_STOP_IDS  # <end_turn>/<eos> + rol taklidi (data.sft — eğitimle aynı şablon)


def _messages(history: Sequence[tuple[str, str]], user_msg: str, system: str | None = None) -> list[dict]:
    msgs: list[dict] = [{"role": "system", "content": system}] if system else []
    for u_text, a_text in history:
        msgs += [{"role": "user", "content": u_text}, {"role": "assistant", "content": a_text}]
    return msgs + [{"role": "user", "content": user_msg}]


def encode_chat_turns(
    tokenizer: Tokenizer,
    history: Sequence[tuple[str, str]],
    user_msg: str,
    system: str | None = None,
) -> list[int]:
    """Çıkarım istemi = data.sft.format_chat(..., add_generation_prompt=True) — SFT eğitim şablonuyla aynı."""
    return format_chat(_messages(history, user_msg, system), tokenizer, add_generation_prompt=True)[0]


def build_chat_prompt(
    tokenizer: Tokenizer,
    history: Sequence[tuple[str, str]],
    user_msg: str,
    max_seq_len: int,
    system: str | None = None,
) -> tuple[list[int], list[tuple[str, str]]]:
    """Sohbet istemi (data.sft.fit_chat_prompt): sığmazsa önce en eski turlar, sonra sistem mesajı atılır;
    tek kullanıcı mesajı bile sığmazsa çerçeve korunup metnin sonu tutulur. Dönen: (istem, korunan_geçmiş)."""
    ids, kept = fit_chat_prompt(_messages(history, user_msg, system), tokenizer, max_seq_len)
    turns = [m for m in kept if m["role"] != "system"][:-1]
    pairs = [(turns[k]["content"], turns[k + 1]["content"]) for k in range(0, len(turns), 2)]
    return ids, pairs


def truncate_at_stop(ids: Sequence[int], stop_ids: tuple[int, ...] = STOP_IDS) -> list[int]:
    """İlk <end_turn>/<eos> veya rol kimliğinde (rol taklidi) keser (data.sft.cut_reply)."""
    return cut_reply(ids, stop_ids)


def decode_reply(tokenizer: Tokenizer, new_ids: Sequence[int]) -> str:
    """Üretimi kimlik düzeyinde (cut_reply) ve metin düzeyinde (cut_role_text) rol taklidine karşı keser."""
    return cut_role_text(tokenizer.decode(cut_reply(new_ids)))


class ChatSession:
    """Çok turlu tek-model sohbet oturumu durumu."""

    def __init__(
        self,
        model: torch.nn.Module,
        tokenizer: Tokenizer,
        max_seq_len: int,
        *,
        device: torch.device | None = None,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_k: int | None = 50,
        seed: int | None = None,
        system: str | None = None,
    ) -> None:
        self.system = system
        self.model = model
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        if device is None:
            param = next(model.parameters(), None)
            device = param.device if param is not None else torch.device("cpu")
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_k = top_k if (top_k is not None and top_k > 0) else None
        self.generator = make_generator(seed, device)
        self.history: list[tuple[str, str]] = []

    def reply(self, user_msg: str) -> str:
        """Yeni kullanıcı mesajına asistan yanıtı üretir ve geçmişi günceller."""
        import nyxzos.model as nyx_model

        prompt_ids, kept_history = build_chat_prompt(
            self.tokenizer,
            self.history,
            user_msg,
            self.max_seq_len,
            system=self.system,
        )
        self.history = kept_history
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)

        out = nyx_model.generate(
            self.model,
            idx,
            max_new_tokens=self.max_new_tokens,
            temperature=self.temperature,
            top_k=self.top_k,
            eos_id=END_TURN_ID,
            generator=self.generator,
        )
        new_ids = out[0, idx.size(1) :].tolist()
        answer = decode_reply(self.tokenizer, new_ids)
        self.history.append((user_msg, answer))
        return answer


class ScoredText(str):
    """Skorlu uzman çıktısı: str gibi davranır (Brain/uzman sözleşmesi aynı); `.scores` = token_scores sözlüğü."""

    scores: dict


def _scored(text: str, scores: dict | None):
    if scores is None:
        return text
    out = ScoredText(text)
    out.scores = scores
    return out


@torch.no_grad()
def token_scores(model, prompt_ids: Sequence[int], new_ids: Sequence[int], device, max_seq_len: int,
                 position_fn=None) -> dict | None:
    """Üretilen token'ların modelin HAM dağılımı (sıcaklık/top-p uygulanmadan) altındaki skorları, tek bir
    öğretmen-zorlamalı ileri geçişle: ortalama log-olasılık, en düşük log-olasılık, ortalama entropi (nat).
    Bağlam max_seq_len'i aşarsa soldan kırpılır. Üretim yoksa None."""
    new_ids = list(new_ids)
    if not new_ids:
        return None
    seq = (list(prompt_ids) + new_ids)[-max_seq_len:]
    n = min(len(new_ids), len(seq) - 1)
    x = torch.tensor([seq[:-1]], dtype=torch.long, device=device)
    was = model.training
    model.eval()
    try:
        logits, _ = model(x, positions=position_fn(x).to(x.device)) if position_fn is not None else model(x)
    finally:
        model.train(was)
    logp = torch.log_softmax(logits[0, -n:].float(), dim=-1)
    tgt = torch.tensor(seq[-n:], dtype=torch.long, device=logp.device)
    chosen = logp.gather(1, tgt[:, None])[:, 0]
    ent = -(logp.exp() * logp).sum(-1)
    return {"mean_logprob": float(chosen.mean()), "min_logprob": float(chosen.min()),
            "mean_entropy": float(ent.mean()), "max_entropy": float(ent.max()), "n_tokens": int(n)}


@torch.no_grad()
def name_familiarity(model, tokenizer, name: str, device, prefix: str = "Bugün") -> float | None:
    """Özel adın dil modeli altındaki tanıdıklığı: nötr önekten ("Bugün") sonra " <ad>" token'larının toplam
    log-olasılığı / karakter sayısı (nat/karakter). Uydurma adlar birçok düşük olasılıklı parçaya bölünür. Kalliope
    27,5k ölçümü (yerel, 2 ayrık ad kümesi): gerçek ≥4 harfli adlar −0,8…−2,7, uydurma −3,1…−5,0 (eşik −2,95);
    3 harfli adlar (Nil, Ege) güvenilmez → ≥4 harf. Ad boşsa None."""
    name = str(name).strip()
    if not name:
        return None
    pre, nm = tokenizer.encode(prefix), tokenizer.encode(" " + name)
    ids = [BOS_ID] + pre + nm
    ids = ids[-int(getattr(getattr(model, "cfg", None), "max_seq_len", 1024)):]
    was = model.training
    model.eval()
    try:
        logits, _ = model(torch.tensor([ids], dtype=torch.long, device=device))
    finally:
        model.train(was)
    lp = torch.log_softmax(logits[0].float(), dim=-1)
    n = len(nm)
    rows = lp[len(ids) - n - 1: len(ids) - 1]
    tgt = torch.tensor(nm, dtype=torch.long, device=rows.device)
    return float(rows.gather(1, tgt[:, None]).sum()) / len(name)


def _dil_messages(prompt: str) -> list[dict]:
    """Düz dil istemi → mesajlar: ilk satır "<system>…" ise sistem mesajı, kalanı kullanıcı mesajı."""
    sys_text: str | None = None
    user_text = prompt
    if prompt.startswith("<system>"):
        first_line, sep, rest = prompt.partition("\n")
        sys_text = first_line[len("<system>"):].strip()
        user_text = rest if sep else ""
    return _messages([], user_text, sys_text)


def encode_dil_expert_prompt(tokenizer: Tokenizer, prompt: str, max_seq_len: int) -> list[int]:
    """`Brain` dil uzmanı istemi: ilk satır "<system>…" ise sistem mesajı, kalanı kullanıcı mesajı;
    data.sft.fit_chat_prompt ile kodlanır (SFT eğitim şablonuyla aynı)."""
    sys_text: str | None = None
    user_text = prompt
    if prompt.startswith("<system>"):
        first_line, sep, rest = prompt.partition("\n")
        sys_text = first_line[len("<system>") :].strip()
        user_text = rest if sep else ""
    return fit_chat_prompt(_messages([], user_text, sys_text), tokenizer, max_seq_len)[0]


def chat_mode(state: dict | None) -> dict[str, Any]:
    """Run state.json'undan dil modu: {"sft": bool, "kaynak": str | None, "parent": ...}.
    SFT sayılır: meta.data_kind == "sft" (train --sft / Colab SFT adımı bunu yazar) ya da state/meta "sft" alanı
    doğru. Yalnız "parent" (init_from) SFT DEMEK DEĞİL — ön eğitim devamı / soğuma da ebeveyn yazar (Kalliope 27,5k)."""
    st = state or {}
    meta = st.get("meta") or {}
    parent = st.get("parent")
    parent = parent.get("run") or parent.get("path") or parent if isinstance(parent, dict) else parent
    if str(meta.get("data_kind") or st.get("data_kind") or "").lower() == "sft":
        return {"sft": True, "kaynak": "meta.data_kind", "parent": parent}
    for where, d in (("state.sft", st), ("meta.sft", meta)):
        if d.get("sft"):
            return {"sft": True, "kaynak": where, "parent": parent}
    return {"sft": False, "kaynak": None, "parent": parent}


def _generate_until_stop(model, idx, n: int, stop_ids: tuple[int, ...], **kw) -> list[int]:
    """SFT yolu: ilk <end_turn>/<eos>/rol kimliğinde (rol taklidi) üretim HEMEN durur (bütçe boşa harcanmaz);
    örnekleme/determinizm generate ile aynı (generate_stream)."""
    import nyxzos.model as nyx_model

    stops, out = set(stop_ids), []
    for t in nyx_model.generate_stream(model, idx, n, eos_id=END_TURN_ID, **kw):
        out.append(int(t))
        if int(t) in stops:
            break
    return out


def make_dil_expert_callable(
    loaded: LoadedRun,
    *,
    max_new_tokens: int = 128,
    temperature: float = 0.7,
    top_k: int | None = 50,
    repetition_penalty: float = 1.0,
    no_repeat_ngram_size: int = 0,
    top_p: float = 1.0,
    min_new_tokens: int = 0,
    seed: int | None = None,
    return_scores: bool = False,
    sft: bool | None = None,
    reseed_each_call: bool = False,
) -> Callable[[str], str]:
    """`Brain` dil uzmanı için rol kimliklerini (`SYSTEM`/`USER`/`END_TURN`/`ASSISTANT`) kullanan sarmalayıcı.
    return_scores=True → dönüş ScoredText (str alt sınıfı, `.scores` = token_scores; belirsizlik tespiti için).
    sft None → run meta'sından (chat_mode). SFT: data.sft.format_chat şablonu (sistem + Brain'in verdiği son K tur),
    ilk <end_turn>/<eos>/rol kimliğinde üretim durur, metin düzeyinde rol taklidi kesilir. Taban (ön eğitim) modelde
    mevcut yol BİREBİR (aynı istem kodlaması, <end_turn>'e kadar üretim, sonra kesim). `_call.chat_mode` = mod.
    reseed_each_call=True (seed verilmişse): her çağrı aynı tohumdan (değerlendirme: aynı istem → aynı cevap,
    soru sırasından bağımsız; make_expert_callable ile aynı sözleşme)."""
    mode = chat_mode(getattr(loaded, "state", None))
    if sft is not None:
        mode = {**mode, "sft": bool(sft), "kaynak": "arguman"}
    eff_top_k = top_k if (top_k is not None and top_k > 0) else None
    default_max_new, default_temperature = max_new_tokens, temperature
    default_repetition_penalty = float(repetition_penalty)
    default_no_repeat_ngram_size = int(no_repeat_ngram_size)
    default_top_p = float(top_p)
    default_min_new_tokens = int(min_new_tokens)
    gen = make_generator(seed, loaded.device)

    def call_gen():
        return make_generator(seed, loaded.device) if reseed_each_call and seed is not None else gen

    def _call(prompt: str, max_new_tokens: int | None = None, max_new: int | None = None,
              temperature: float | None = None, top_k: int | None = None,
              repetition_penalty: float | None = None, no_repeat_ngram_size: int | None = None,
              top_p: float | None = None, min_new_tokens: int | None = None,
              messages: list[dict] | None = None) -> str:
        """İstek kapsamlı parametreler; None → yapıcı varsayılanı (make_expert_callable ile aynı kural).
        messages (Brain sohbet yolu: sistem + geçmiş + kullanıcı) → data.sft.fit_chat_prompt (eğitim şablonu;
        sığmazsa en eski turlar atılır, üretim payı bırakılır); yoksa düz istem (eski yol)."""
        import nyxzos.model as nyx_model

        n = default_max_new if max_new is None else int(max_new)
        if max_new_tokens is not None:
            n = max(0, min(n, int(max_new_tokens)))
        temp = default_temperature if temperature is None else float(temperature)
        k = eff_top_k if top_k is None else (int(top_k) if int(top_k) > 0 else None)
        rep = repetition_penalty if repetition_penalty is not None else default_repetition_penalty
        no_repeat = no_repeat_ngram_size if no_repeat_ngram_size is not None else default_no_repeat_ngram_size
        nucleus = top_p if top_p is not None else default_top_p
        minimum = min_new_tokens if min_new_tokens is not None else default_min_new_tokens
        T = loaded.model_config.max_seq_len
        if messages or mode["sft"]:
            # Üretim payı ayrılır ama kullanıcının son mesajı ASLA bunun için silinmez: oda en az
            # min(son kullanıcı mesajının istemi, T/2); gerekirse üretim üst sınırı kısalır. (Eski: room = T − n →
            # max_new ≈ T iken istem [BOS, <user>, <end_turn>, <assistant>]'a iniyordu — kullanıcı metni yok.)
            msgs = list(messages) if messages else _dil_messages(prompt)
            user_only = format_chat([msgs[-1]], loaded.tokenizer, add_generation_prompt=True)[0]
            room = max(4, T - n, min(len(user_only), T // 2))
            prompt_ids = fit_chat_prompt(msgs, loaded.tokenizer, room)[0]
            n = max(1, min(n, T - len(prompt_ids)))
        else:  # taban, mesajsız istem: eski yol birebir
            prompt_ids = encode_dil_expert_prompt(loaded.tokenizer, prompt, T)
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=loaded.device)
        gen_options = _generation_options(rep, no_repeat, nucleus, minimum)
        if mode["sft"]:
            new_ids = _generate_until_stop(loaded.model, idx, n, STOP_IDS, temperature=temp, top_k=k,
                                           generator=call_gen(), **gen_options)
        else:
            out = nyx_model.generate(
                loaded.model,
                idx,
                max_new_tokens=n,
                temperature=temp,
                top_k=k,
                eos_id=END_TURN_ID,
                generator=call_gen(),
                **gen_options,
            )
            new_ids = out[0, idx.size(1) :].tolist()
        text = decode_reply(loaded.tokenizer, new_ids)
        if not return_scores:
            return text
        return _scored(text, token_scores(loaded.model, prompt_ids, new_ids, loaded.device,
                                          loaded.model_config.max_seq_len))

    _call.chat_mode = mode
    if return_scores:  # belirsizlik kapısı: özel ad tanıdıklığı (uydurma varlık sezgisi)
        _call.familiarity = lambda name: name_familiarity(loaded.model, loaded.tokenizer, name, loaded.device)
    return _call


def make_expert_callable(
    loaded: LoadedRun,
    *,
    max_new_tokens: int = 128,
    temperature: float = 0.7,
    top_k: int | None = 50,
    repetition_penalty: float = 1.0,
    no_repeat_ngram_size: int = 0,
    top_p: float = 1.0,
    min_new_tokens: int = 0,
    seed: int | None = None,
    reseed_each_call: bool = False,
    position_fn=None,
    auto_positions: bool = True,
    return_scores: bool = False,
) -> Callable[[str], str]:
    """Yüklenmiş bir run'ı `Brain` uzman arayüzüne (`Callable[[str], str]`) sarar.
    position_fn None ve auto_positions=True → checkpoint'teki konum şeması (train_options.position_coupling,
    ör. Urania E27) çıkarımda ofset 0 ile OTOMATİK uygulanır (orchestrator.representation.loaded_position_fn);
    PC'siz run'da eski yol birebir. Abacus/NoPE checkpoint'ten kurulur; eğitimdeki rastgele ofsetler çıkarımda 0.
    return_scores=True → dönüş ScoredText (str; `.scores` = token_scores). Varsayılan kapalı: dönüş düz str.
    reseed_each_call=True (seed verilmişse): her çağrı aynı tohumdan başlar → aynı istem, aynı ağırlık = aynı
    cevap (değerlendirme/karşılaştırma); varsayılan kapalı (sohbette ardışık örnekleme sürer)."""
    eff_top_k = top_k if (top_k is not None and top_k > 0) else None
    default_max_new, default_temperature = max_new_tokens, temperature
    default_repetition_penalty = float(repetition_penalty)
    default_no_repeat_ngram_size = int(no_repeat_ngram_size)
    default_top_p = float(top_p)
    default_min_new_tokens = int(min_new_tokens)
    gen = make_generator(seed, loaded.device)
    if position_fn is None and auto_positions:
        from nyxzos.orchestrator.representation import loaded_position_fn

        position_fn = loaded_position_fn(loaded)

    def _call(prompt: str, max_new_tokens: int | None = None, max_new: int | None = None,
              temperature: float | None = None, top_k: int | None = None,
              repetition_penalty: float | None = None, no_repeat_ngram_size: int | None = None,
              top_p: float | None = None, min_new_tokens: int | None = None) -> str:
        """İstek kapsamlı parametreler (Brain.answer/answer_stream'den): max_new_tokens = Brain'in kalan
        bütçesi (üst sınır), max_new/temperature/top_k = istek değerleri; None → yapıcı varsayılanı."""
        import nyxzos.model as nyx_model

        n = default_max_new if max_new is None else int(max_new)
        if max_new_tokens is not None:
            n = max(0, min(n, int(max_new_tokens)))
        temp = default_temperature if temperature is None else float(temperature)
        k = eff_top_k if top_k is None else (int(top_k) if int(top_k) > 0 else None)
        rep = default_repetition_penalty if repetition_penalty is None else float(repetition_penalty)
        no_repeat = default_no_repeat_ngram_size if no_repeat_ngram_size is None else int(no_repeat_ngram_size)
        nucleus = default_top_p if top_p is None else float(top_p)
        minimum = default_min_new_tokens if min_new_tokens is None else int(min_new_tokens)
        prompt_ids = [BOS_ID] + loaded.tokenizer.encode(prompt)
        if len(prompt_ids) > loaded.model_config.max_seq_len:
            prompt_ids = prompt_ids[-loaded.model_config.max_seq_len :]
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=loaded.device)
        gen_options = _generation_options(rep, no_repeat, nucleus, minimum)
        out = nyx_model.generate(
            loaded.model,
            idx,
            max_new_tokens=n,
            temperature=temp,
            top_k=k,
            eos_id=END_TURN_ID,
            generator=(make_generator(seed, loaded.device) if reseed_each_call and seed is not None else gen),
            **gen_options,
            **({"position_fn": position_fn} if position_fn is not None else {}),  # ör. Position Coupling
        )
        new_ids = out[0, idx.size(1) :].tolist()
        text = decode_reply(loaded.tokenizer, new_ids)
        if not return_scores:
            return text
        return _scored(text, token_scores(loaded.model, prompt_ids, new_ids, loaded.device,
                                          loaded.model_config.max_seq_len, position_fn))

    _call.position_fn = position_fn  # type: ignore[attr-defined]  # izlenebilirlik (None → düz konumlar)
    if return_scores:
        _call.familiarity = lambda name: name_familiarity(loaded.model, loaded.tokenizer, name, loaded.device)
    return _call


def _generation_options(repetition_penalty: float, no_repeat_ngram_size: int,
                        top_p: float, min_new_tokens: int) -> dict[str, float | int]:
    """Disabled settings are omitted to preserve exact legacy calls and fake adapters."""
    options: dict[str, float | int] = {}
    if repetition_penalty != 1.0:
        options["repetition_penalty"] = repetition_penalty
    if no_repeat_ngram_size:
        options["no_repeat_ngram_size"] = no_repeat_ngram_size
    if top_p != 1.0:
        options["top_p"] = top_p
    if min_new_tokens:
        options["min_new_tokens"] = min_new_tokens
    return options


def handle_memory_command(msg: str, memory: MemoryStore | None) -> str | None:
    """`/hatirla`, `/unut`, `/bellek` komutlarını işler; bellek komutu değilse `None` döner."""
    parts = msg.strip().split(maxsplit=1)
    if not parts:
        return None
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("/hatirla", "/hatırla"):
        if memory is None:
            return "Bellek kapalı (--memory <sqlite_yolu> ile açın)."
        if not arg:
            return "Kullanım: /hatirla <metin>"
        rid = memory.add(arg, kind="note", source="cli_chat")
        return f"Kaydedildi: {rid}"

    if cmd == "/unut":
        if memory is None:
            return "Bellek kapalı (--memory <sqlite_yolu> ile açın)."
        if not arg:
            return "Kullanım: /unut <id>"
        ok = memory.delete(arg)
        return f"Silindi: {arg}" if ok else f"Kayıt bulunamadı: {arg}"

    if cmd == "/bellek":
        mem_tag = display("bellek")
        if memory is None:
            return f"[{mem_tag}] Bellek kapalı (--memory <sqlite_yolu> ile açın)."
        if not arg:
            st = memory.stats()
            return f"[{mem_tag}] Bellek durumu: aktif={st['active']}, silinmeyi_bekleyen={st['pending_purge']}"
        hits = memory.search(arg, k=5)
        if not hits:
            return f"[{mem_tag}] Eşleşen kayıt yok."
        return "\n".join(
            f"[{mem_tag}] [{h['id']}] ({h['kind']}, skor={h['score']:.3f}) {h['text']}" for h in hits
        )

    return None


def format_speaker_reply(speaker: str | None, text: str) -> str:
    """Ana beyin yanıtını `[<speaker>] <metin>` biçiminde yazar (alan yoksa `[Nyx]`)."""
    raw = speaker.strip() if isinstance(speaker, str) else ""
    spk = display(raw) if raw in DISPLAY_NAMES else (raw or display("brain"))
    return f"[{spk}] {text}" if text else f"[{spk}]"


def format_brain_greeting(*, memory_enabled: bool = False, curiosity_enabled: bool = False) -> str:
    """`--brain` etkileşimli başlangıç karşılaması: tüm uzmanların görünen adı ve durumu."""
    nyx = display("brain")
    lines = [
        f"[{nyx}] NYXZOS sohbetine hoş geldin (/cikis ile çık).",
        "Uzmanlar:",
    ]
    for key, name in DISPLAY_NAMES.items():
        if key in NOT_YET:
            status = "henüz eğitilmedi"
        elif key == "brain":
            status = "aktif"
        elif key == "bellek":
            status = "açık" if memory_enabled else "kapalı (--memory ile açılır)"
        elif key == "merak":
            status = "açık" if curiosity_enabled else "kapalı"
        elif key in AVAILABLE:
            status = "hazır"
        else:
            status = "hazır"
        lines.append(f"  - {name} ({key}): {status}")
    return "\n".join(lines)


class BrainChatSession:
    """`nyxzos.orchestrator.Brain` üzerinden dil+mat uzmanlı sohbet oturumu."""

    def __init__(self, brain: Any, memory: MemoryStore | None = None) -> None:
        self.brain = brain
        self.memory = memory
        self.history: list[tuple[str, str]] = []
        self.last_result: dict[str, Any] | None = None
        self.last_speaker: str | None = None

    def reply(self, user_msg: str) -> str:
        import inspect

        try:  # geçmiş kabul eden Brain'e son turlar (eğitim şablonuyla dil uzmanına gider)
            takes_history = "history" in inspect.signature(self.brain.answer).parameters
        except (TypeError, ValueError):
            takes_history = False
        res = self.brain.answer(user_msg, history=list(self.history)) if takes_history else self.brain.answer(user_msg)
        self.last_result = res
        answer = str(res.get("answer", "")) if isinstance(res, dict) else str(res)
        raw_speaker = res.get("speaker") if isinstance(res, dict) else None
        formatted = format_speaker_reply(raw_speaker, answer)
        self.last_speaker = formatted.split("]", 1)[0].lstrip("[")
        self.history.append((user_msg, answer))
        return formatted


def build_brain_session(
    dil_run: str | Path,
    mat_run: str | Path,
    *,
    dil_ckpt: str | Path | None = None,
    mat_ckpt: str | Path | None = None,
    memory: MemoryStore | None = None,
    device: str = "auto",
    max_new_tokens: int = 128,
    temperature: float = 0.7,
    top_k: int | None = 50,
    seed: int | None = None,
) -> BrainChatSession:
    """`nyxzos.orchestrator.Brain` nesnesini dil + mat run dizinleriyle kurar."""
    try:
        import nyxzos.orchestrator as nyx_orch

        brain_cls = getattr(nyx_orch, "Brain", None)
    except Exception as exc:
        raise RuntimeError(f"nyxzos.orchestrator yüklenemedi: {exc}") from exc

    if brain_cls is None:
        raise RuntimeError(
            "nyxzos.orchestrator.Brain bulunamadı; ana beyin modülü (mimari görevi) henüz hazır değil."
        )

    dil_path = Path(dil_run)
    mat_path = Path(mat_run)
    dil_loaded = load_run(dil_path, ckpt=dil_ckpt, device=device)

    same_run = dil_path.resolve() == mat_path.resolve() and dil_ckpt == mat_ckpt
    mat_loaded = dil_loaded if same_run else load_run(mat_path, ckpt=mat_ckpt, device=device)

    experts = {
        "dil": make_dil_expert_callable(
            dil_loaded,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            seed=seed,
        ),
        "mat": make_expert_callable(
            mat_loaded,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            seed=None if seed is None else seed + 1,
        ),
    }
    init_params = inspect.signature(brain_cls.__init__).parameters
    brain_kwargs: dict[str, Any] = {"experts": experts, "verifier": verify}
    if memory is not None and "memory" in init_params:
        brain_kwargs["memory"] = memory

    try:
        brain = brain_cls(**brain_kwargs)
    except NotImplementedError as exc:
        raise RuntimeError(
            "nyxzos.orchestrator.Brain henüz uygulanmadı (mimari görevi bekleniyor)."
        ) from exc

    return BrainChatSession(brain, memory=memory)


def run_repl(
    session: ChatSession | BrainChatSession,
    *,
    memory: MemoryStore | None = None,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    interactive: bool | None = None,
) -> int:
    """Etkileşimli veya boru hattı (stdin pipe) sohbet döngüsü. `/cikis` ile çıkar."""
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout
    is_tty = interactive if interactive is not None else bool(getattr(in_stream, "isatty", lambda: False)())
    mem = memory if memory is not None else getattr(session, "memory", None)

    if is_tty and isinstance(session, BrainChatSession):
        curiosity_enabled = getattr(session.brain, "curiosity", None) is not None
        out_stream.write(
            format_brain_greeting(
                memory_enabled=mem is not None,
                curiosity_enabled=curiosity_enabled,
            )
            + "\n"
        )
        out_stream.flush()

    while True:
        if is_tty:
            out_stream.write("Sen: ")
            out_stream.flush()
        line = in_stream.readline()
        if line == "":
            break
        msg = line.strip()
        if not msg:
            continue
        if msg.lower() in EXIT_COMMANDS:
            break
        mem_reply = handle_memory_command(msg, mem)
        if mem_reply is not None:
            out_stream.write(f"{mem_reply}\n")
            out_stream.flush()
            continue
        response = session.reply(msg)
        if is_tty and not isinstance(session, BrainChatSession):
            out_stream.write(f"NYXZOS: {response}\n")
        else:
            out_stream.write(f"{response}\n")
        out_stream.flush()
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m nyxzos.cli.chat",
        description="Eğitilmiş NYXZOS run diziniyle (veya --brain ana beyinle) çok turlu sohbet başlatır.",
    )
    p.add_argument("--run", default=None, help="Tek-model run dizini (ör. runs/smoke)")
    p.add_argument("--ckpt", default=None, help="İsteğe bağlı checkpoint adı veya yolu")
    p.add_argument("--brain", action="store_true", help="Ana beyin (nyxzos.orchestrator.Brain) modunu aç")
    p.add_argument("--config", default=None,
                   help="--brain: brain.yaml (Brain.from_config — UI ile AYNI uzmanlar/kapı/hafıza/persona/Pandora)")
    p.add_argument("--dil-run", default=None, help="--brain için dil uzmanı run dizini")
    p.add_argument("--mat-run", default=None, help="--brain için matematik uzmanı run dizini")
    p.add_argument("--dil-ckpt", default=None, help="--brain dil uzmanı checkpoint adı/yolu")
    p.add_argument("--mat-ckpt", default=None, help="--brain mat uzmanı checkpoint adı/yolu")
    p.add_argument("--memory", default=None, help="SQLite bellek dosyası yolu (ör. runs/memory.db veya :memory:)")
    p.add_argument("--once", default=None, help="Tek soru sorup yanıtı yazdır ve çık")
    p.add_argument("--max-new", type=int, default=128, help="Tur başına en fazla yeni token")
    p.add_argument("--temperature", type=float, default=0.7, help="Örnekleme sıcaklığı (0 = argmax)")
    p.add_argument("--top-k", type=int, default=50, help="Top-k süzgeci (≤0 ise kapalı)")
    p.add_argument("--seed", type=int, default=None, help="Deterministik üretim tohumu")
    p.add_argument("--device", default="auto", help="Cihaz: auto | cpu | mps | cuda")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    mem_store: MemoryStore | None = MemoryStore(args.memory) if args.memory else None
    try:
        session: ChatSession | BrainChatSession
        if args.brain and args.config:
            from nyxzos.orchestrator import Brain

            brain = Brain.from_config(args.config)  # hafıza/persona/merak yapılandırmadan (UI ile aynı)
            session = BrainChatSession(brain, memory=getattr(brain, "memory", None) or mem_store)
        elif args.brain:
            dil_run = args.dil_run or args.run
            mat_run = args.mat_run or args.run
            if not dil_run or not mat_run:
                parser.error("--brain kullanımı için --dil-run ve --mat-run (veya ortak --run) gereklidir.")
            session = build_brain_session(
                dil_run,
                mat_run,
                dil_ckpt=args.dil_ckpt or args.ckpt,
                mat_ckpt=args.mat_ckpt or args.ckpt,
                memory=mem_store,
                device=args.device,
                max_new_tokens=args.max_new,
                temperature=args.temperature,
                top_k=args.top_k,
                seed=args.seed,
            )
        else:
            if not args.run:
                parser.error("--run gereklidir (veya --brain --dil-run ... --mat-run ... kullanın).")
            loaded = load_run(args.run, ckpt=args.ckpt, device=args.device)
            session = ChatSession(
                loaded.model,
                loaded.tokenizer,
                loaded.model_config.max_seq_len,
                device=loaded.device,
                max_new_tokens=args.max_new,
                temperature=args.temperature,
                top_k=args.top_k,
                seed=args.seed,
            )

        if args.once is not None:
            mem_reply = handle_memory_command(args.once, mem_store)
            if mem_reply is not None:
                print(mem_reply)
                return 0
            print(session.reply(args.once))
            return 0
        return run_repl(session, memory=mem_store)
    finally:
        if mem_store is not None:
            mem_store.close()


if __name__ == "__main__":
    raise SystemExit(main())
