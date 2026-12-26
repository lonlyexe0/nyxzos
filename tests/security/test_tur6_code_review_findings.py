"""Tur 6 salt-okunur kod incelemesi bulgu kanıt testleri (mimari tur 2–4 & bilis v7.1).

İncelenen modüller:
- mimari tur 2–4: train/regularize.py, train/loop.py, train/sft_ablation.py, train/sft_diagnose.py,
                  data/sft_gen/__init__.py (v8), data/sft_gen/v8_pools.py
- bilis  v7.1   : data/sft_gen/v7_pools.py

Her bulgu `@pytest.mark.xfail(strict=True)` ile kanıtlanır ve `test_xfail_findings_status.py`
envanterine (`SEC-27..35`) bağlıdır; sahibi düzelttiğinde otomatik olarak `xfail→pass` (`XPASS(strict)`) verir.
"""
from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest


# --------------------------------------------------------------------------- mimari: regularize / loop
@pytest.mark.xfail(
    strict=True,
    reason=(
        "BULGU [P1 — mimari] src/nyxzos/train/regularize.py:55-66, src/nyxzos/train/loop.py:303-339: "
        "accumulate_step birleşik loss=(ce + coef*kl) değerini asistan hedef sayısı (n/total_n) ile ağırlıklandırıyor; "
        "KL ise PAD olmayan tüm girdi konumları üzerinden ortalandığı için grad_accum>1 tek büyük batch'le uyuşmuyor "
        "(max_grad_diff≈0.25) ve 0 asistan tokenlı mikro-batch'te KL tamamen atlanıyor."
    ),
)
def test_finding_kl_to_base_grad_accum_diverges_from_single_batch():
    import torch
    from nyxzos.common.config import ModelConfig
    from nyxzos.common.interfaces import PAD_ID
    from nyxzos.model import Transformer
    from nyxzos.train import regularize as R
    from nyxzos.train.loop import accumulate_step

    cfg = ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=16)
    torch.manual_seed(42)
    m_single = Transformer(cfg)
    base_ref = copy.deepcopy(m_single)
    with torch.no_grad():
        for p in m_single.blocks[0].parameters():
            p.add_(0.3)
    m_accum = copy.deepcopy(m_single)
    R.attach_kl_to_base(m_single, copy.deepcopy(base_ref), coef=1.0)
    R.attach_kl_to_base(m_accum, copy.deepcopy(base_ref), coef=1.0)

    g = torch.Generator().manual_seed(7)
    x0 = torch.randint(9, 64, (1, 12), generator=g)
    y0 = torch.full((1, 12), PAD_ID, dtype=torch.long)
    y0[0, 11] = 15  # 1 asistan tokenı, 12 girdi tokenı
    x1 = torch.randint(9, 64, (1, 12), generator=g)
    y1 = torch.randint(9, 64, (1, 12), generator=g)  # 12 asistan tokenı, 12 girdi tokenı

    m_single.train()
    m_accum.train()
    accumulate_step(m_single, [(torch.cat([x0, x1], dim=0), torch.cat([y0, y1], dim=0))], "cpu", None)
    accumulate_step(m_accum, [(x0, y0), (x1, y1)], "cpu", None)
    max_grad_diff = max(
        (p1.grad - p2.grad).abs().max().item()
        for p1, p2 in zip(m_single.parameters(), m_accum.parameters())
        if p1.grad is not None and p2.grad is not None
    )
    assert max_grad_diff < 1e-4, f"grad_accum KL sapması çok büyük: {max_grad_diff:.6f}"


@pytest.mark.xfail(
    strict=True,
    reason=(
        "BULGU [P1 — mimari] src/nyxzos/train/regularize.py:48-50, src/nyxzos/train/loop.py:514-518,713-715: "
        "(1) attach_kl_to_base coef=inf değerini kabul edip ilk adımda NaN kayıp üretiyor; "
        "(2) loop.py train_options'a kl_to_base=0.0 yazmadığı için devamda (resume) 0.0 -> 0.2 değişikliği sessizce kabul ediliyor."
    ),
)
def test_finding_kl_to_base_accepts_inf_coef_and_allows_silent_enable_on_resume(tmp_path: Path):
    import torch
    from nyxzos.common.config import ModelConfig, TrainConfig
    from nyxzos.common.interfaces import ByteTokenizer, ListTokenStream
    from nyxzos.model import Transformer
    from nyxzos.train import regularize as R, train

    cfg = ModelConfig(vocab_size=64, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=16)
    m = Transformer(cfg)
    with pytest.raises(ValueError):
        R.attach_kl_to_base(m, copy.deepcopy(m), coef=float("inf"))

    cfg2 = ModelConfig(vocab_size=264, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=32)
    ids = ByteTokenizer().encode("Merhaba dünya, bu küçük bir devam test metnidir. " * 40)
    tc3 = TrainConfig(seq_len=32, micro_batch=2, total_steps=3, peak_lr=1e-3, eval_every=0, ckpt_every=3,
                      keep_last=1, device="cpu", log_every=1)
    train(cfg2, tc3, ListTokenStream(ids, 2, 32), tmp_path / "base")
    train(cfg2, tc3, ListTokenStream(ids, 2, 32), tmp_path / "sft", init_from=tmp_path / "base")
    tc6 = TrainConfig(**{**tc3.__dict__, "total_steps": 6})
    with pytest.raises(ValueError, match="kl_to_base"):
        train(cfg2, tc6, ListTokenStream(ids, 2, 32), tmp_path / "sft", init_from=tmp_path / "base",
              kl_to_base=0.2)


# --------------------------------------------------------------------------- mimari: sft_ablation
@pytest.mark.xfail(
    strict=True,
    reason=(
        "BULGU [P1 — mimari] src/nyxzos/train/sft_ablation.py:113-128: "
        "prepare_data aynı out dizininde farklı veriyle çağrıldığında eski out/shard önbelleğini "
        "parmak izi doğrulamadan sessizce geri döndürüyor."
    ),
)
def test_finding_sft_ablation_prepare_data_returns_stale_shard_cache(tmp_path: Path):
    from nyxzos.common.interfaces import ByteTokenizer
    from nyxzos.train.sft_ablation import prepare_data

    base = tmp_path / "base"
    ByteTokenizer().save(base / "tokenizer")
    p1 = tmp_path / "p1.jsonl"
    p1.write_text(
        json.dumps({"messages": [{"role": "user", "content": "Birinci kısa soru"},
                                 {"role": "assistant", "content": "Birinci cevap"}]}) + "\n",
        encoding="utf-8",
    )
    p2 = tmp_path / "p2.jsonl"
    p2.write_text(
        json.dumps({"messages": [{"role": "user", "content": "İkinci çok daha uzun ve tamamen farklı bir soru metni burada"},
                                 {"role": "assistant", "content": "İkinci çok daha uzun ve tamamen farklı yanıt metni burada"}]}) + "\n",
        encoding="utf-8",
    )
    out = tmp_path / "prep"
    s1 = prepare_data(p1, base, out)
    idx1 = json.loads((s1 / "index.json").read_text(encoding="utf-8"))
    s2 = prepare_data(p2, base, out)
    idx2 = json.loads((s2 / "index.json").read_text(encoding="utf-8"))
    assert idx2["total_tokens"] != idx1["total_tokens"]


@pytest.mark.xfail(
    strict=True,
    reason=(
        "BULGU [P2 — mimari] src/nyxzos/train/sft_ablation.py:72-101: "
        "self_replay n=1 verildiğinde n_val=max(1, round(val_frac*1))=1 yüzünden boş (0 satırlı) train Parquet yazıyor "
        "ve kısa/EOS çıktılarda while döngüsünde üst-deneme sınırı bulunmuyor."
    ),
)
def test_finding_sft_ablation_self_replay_n1_writes_empty_train_split(tmp_path: Path):
    import pyarrow.parquet as pq
    import torch
    from nyxzos.common.config import ModelConfig
    from nyxzos.common.interfaces import ByteTokenizer
    from nyxzos.train.sft_ablation import self_replay

    tok = ByteTokenizer()
    cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=64)

    class _AlwaysLetterModel:
        def eval(self):
            return self

        def __call__(self, idx, kv_cache=None):
            b, t = idx.shape
            logits = torch.full((b, t, cfg.vocab_size), -100.0)
            logits[:, :, ord("a") + 9] = 10.0  # her adımda geçerli karakter
            return logits, None

    loaded = SimpleNamespace(model=_AlwaysLetterModel(), tokenizer=tok, device="cpu", model_config=cfg)
    with mock.patch("nyxzos.cli.common.load_run", return_value=loaded):
        out = tmp_path / "replay_n1"
        self_replay(tmp_path / "fake_base", out, n=1, length=30, batch=1, seed=0, device="cpu")
    train_rows = pq.read_table(out / "train" / "part-00000.parquet").num_rows
    assert train_rows > 0


# --------------------------------------------------------------------------- mimari: sft_diagnose
@pytest.mark.xfail(
    strict=True,
    reason=(
        "BULGU [P2 — mimari] src/nyxzos/train/sft_diagnose.py:24,35,41-52,110-115: "
        "w.lower() Türkçe 'İ' harfini 'i\\u0307' yaptığından prompt_word_recall 'İstanbul'da' eşleşmesini kaçırıyor "
        "(0.333 yerine 0.667 olmalı) ve _WORD tipografik kesme '’' işaretini tanımıyor."
    ),
)
def test_finding_sft_diagnose_turkish_i_recall_and_typographic_apostrophe():
    from nyxzos.train import sft_diagnose as D

    assert D.words("İstanbul'da") == D.words("istanbul'da")
    sens = D.prompt_sensitivity(["İstanbul'da hava nasıl?"], ["istanbul'da hava güzel."])
    assert sens["prompt_word_recall"] == pytest.approx(2 / 3)
    assert D.words("Serkan’ın Kırıkkale’de kalem notu", skeleton=True) == ["<ad>'In", "<ad>'dA", "kalem", "notu"]


# --------------------------------------------------------------------------- mimari: sft_gen v8 & v8_pools
@pytest.mark.xfail(
    strict=True,
    reason=(
        "BULGU [P1 — mimari] src/nyxzos/data/sft_gen/__init__.py:415-429: "
        "_unknown() içinde prompts[5] ('... saat kaçta eve döneceğim?') için kinds[5] 'gecmis' yerine 'hava' "
        "yazılmış; batch_008'de 31 kayıt eve dönüş saati sorusuna hava durumu/meteoroloji gerekçesi veriyor."
    ),
)
def test_finding_sft_gen_v8_unknown_return_home_question_answered_with_weather():
    from nyxzos.data.sft_gen import _unknown

    weather_words = ("hava", "meteoroloji", "yağmur", "rüzgâr", "sıcaklık", "sema")
    bad = []
    for seed in range(60):
        q, a = _unknown(random.Random(seed), variant=5)
        assert "saat kaçta eve döneceğim" in q
        if any(w in a.lower() for w in weather_words):
            bad.append((q, a))
    assert bad == [], f"eve dönüş saati sorusuna hava durumu cevabı verildi ({len(bad)}/60): {bad[0]}"


@pytest.mark.xfail(
    strict=True,
    reason=(
        "BULGU [P1 — mimari] src/nyxzos/data/sft_gen/v8_pools.py:54-64: "
        "_UNIT_OPEN[3] sabit '{Small} birimini {big} birimine çevirirken' kullandığından metre -> santimetre "
        "(mode=1) sorusunda ters dönüşüm yönü ('Santimetre birimini metre birimine çevirirken') üretiyor."
    ),
)
def test_finding_sft_gen_v8_units_metre_to_cm_prints_reversed_direction():
    from nyxzos.data.sft_gen import _units

    bad = []
    for seed in range(100):
        q, a = _units(random.Random(seed), variant=1)
        assert "metre kaç santimetredir" in q
        if "Santimetre birimini metre birimine çevirirken" in a:
            bad.append((q, a))
    assert bad == [], f"metre->cm sorusunda ters yön açıklaması ({len(bad)}/100): {bad[0]}"


@pytest.mark.xfail(
    strict=True,
    reason=(
        "BULGU [P2 — mimari] src/nyxzos/data/sft_gen/__init__.py:797-801: "
        "_question_variant(form='devrik') yalnız [?!…]+$ sildiği için nokta ('.') ile biten sorularda "
        "'soruyorum., sence?' biçiminde bozuk noktalama üretiyor (batch_008'de 476 kayıt)."
    ),
)
def test_finding_sft_gen_v8_question_variant_devrik_creates_period_comma():
    from nyxzos.data.sft_gen import _question_variant

    out = _question_variant("Bunu bir ödevde bağlamında soruyorum.", "devrik")
    assert ".," not in out, f"bozuk noktalama üretildi: {out!r}"


# --------------------------------------------------------------------------- bilis: v7_pools.py (v7.1)
@pytest.mark.xfail(
    strict=True,
    reason=(
        "BULGU [P2 — bilis] src/nyxzos/data/sft_gen/v7_pools.py:216,238,523-529,605-615: "
        "(1) _TRAVEL_MODES 'ana gar girişi' öğesi '{terminal} girişinden' şablonunda 'ana gar girişi girişinden' üretiyor; "
        "(2) gece treni / masa oyunu akşamı / sabah yürüyüşü tüm _TIMES saatleriyle çelişkili eşleşiyor (batch_007'de 27 kayıt); "
        "(3) style_v7_reply samimi/resmi özel ad ve kısaltmaların ilk harfini küçültüyor ('Ankara' -> 'ankara', 'TDK' -> 'tDK')."
    ),
)
def test_finding_v7_pools_terminal_duplication_time_contradiction_and_proper_noun_lowering():
    from nyxzos.data.sft_gen import v7_pools as V7

    # (1) 'ana gar girişi girişinden' çift sözcük üretilmemeli + gece treni sabah saatinde olmamalı
    dup_hits = []
    time_hits = []
    for seed in range(250):
        msgs, _ = V7.gen_context_v7(random.Random(seed), variant=1)
        u0 = msgs[0]["content"]
        if "girişi girişinden" in u0:
            dup_hits.append(u0)
        if "gece treni" in u0 and any(t in u0 for t in ("08.30", "09.15", "10.00", "10.45", "11.30", "13.00")):
            time_hits.append(u0)
    assert dup_hits == [], f"çift sözcük bulundu: {dup_hits[0]}"
    assert time_hits == [], f"gece treni gündüz saatinde: {time_hits[0]}"

    # (2) style_v7_reply özel ad / kısaltma baş harfini bozmamalı
    styled = V7.style_v7_reply("Ankara konusunda yardımcı olamam.", "samimi", "kibar-ret", random.Random(0))
    assert "Ankara" in styled
