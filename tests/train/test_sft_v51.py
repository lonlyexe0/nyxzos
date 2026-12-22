"""V5.1 P1.3: Türkçe sohbet SFT — tek şablon (eğitim = çıkarım), maske, rol taklidi kesimi, taban koruması,
pilot veri şeması, minik modelde asistan kaybının düşmesi, V4 tokenizer özel kimlikleri."""
import hashlib
import json
from pathlib import Path

import pytest
import torch

from nyxzos.cli.chat import build_chat_prompt, decode_reply, encode_chat_turns, encode_dil_expert_prompt
from nyxzos.common.config import ModelConfig, TrainConfig
from nyxzos.common.interfaces import (
    ASSISTANT_ID, BOS_ID, END_TURN_ID, EOS_ID, PAD_ID, SPECIAL_TOKENS, SYSTEM_ID, USER_ID, ByteTokenizer,
)
from nyxzos.data.sft import (
    cut_reply, cut_role_text, fit_chat_prompt, format_chat, has_role_imitation, load_sft_pilot, validate_pilot_record,
)

ROOT = Path(__file__).resolve().parents[2]
PILOT = ROOT / "data" / "sft_pilot" / "pilot_v1.jsonl"
TOK = ByteTokenizer()
CONV = [{"role": "system", "content": "Kısa cevap ver."},
        {"role": "user", "content": "Merhaba"}, {"role": "assistant", "content": "Selam!"},
        {"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}]


def test_mask_only_assistant_content_and_end_turn_multi_turn():
    ids, mask = format_chat(CONV, TOK)
    assert ids[0] == BOS_ID and ids[-1] == EOS_ID and len(ids) == len(mask)
    on = [t for t, m in zip(ids, mask) if m]
    assert on == TOK.encode("Selam!") + [END_TURN_ID] + TOK.encode("4") + [END_TURN_ID]
    for t, m in zip(ids, mask):  # rol/özel kimlikler (<end_turn> hariç) asla kayba girmez
        if t in (BOS_ID, EOS_ID, SYSTEM_ID, USER_ID, ASSISTANT_ID):
            assert m == 0


def test_training_prefix_equals_inference_prompt_everywhere():
    """Eğitim dizisinde k. <assistant>'a kadarki önek = format_chat(gen) = cli/chat istemi (+ Brain tek tur)."""
    ids, _ = format_chat(CONV, TOK)
    a_pos = [i for i, t in enumerate(ids) if t == ASSISTANT_ID]
    turns = [(1, []), (3, [("Merhaba", "Selam!")])]
    for k, (ui, hist) in enumerate(turns):
        prefix = ids[: a_pos[k] + 1]
        assert format_chat(CONV[: ui + 1], TOK, add_generation_prompt=True)[0] == prefix
        assert encode_chat_turns(TOK, hist, CONV[ui]["content"], system="Kısa cevap ver.") == prefix
        assert build_chat_prompt(TOK, hist, CONV[ui]["content"], 512, system="Kısa cevap ver.")[0] == prefix
    brain = encode_dil_expert_prompt(TOK, "<system>Kısa cevap ver.\nMerhaba", 512)
    assert brain == ids[: a_pos[0] + 1]


def test_fit_drops_old_turns_then_system_then_truncates_user():
    full, _ = format_chat(CONV[:4], TOK, add_generation_prompt=True)
    ids, kept = fit_chat_prompt(CONV[:4], TOK, len(full) - 1)
    assert kept[0]["role"] == "system" and len(kept) == 2  # eski çift düştü, sistem kaldı
    ids, kept = fit_chat_prompt(CONV[:4], TOK, 8)
    assert ids[:2] == [BOS_ID, USER_ID] and ids[-2:] == [END_TURN_ID, ASSISTANT_ID] and len(ids) == 8
    with pytest.raises(ValueError):
        format_chat(CONV, TOK, add_generation_prompt=True)  # üretim istemi kullanıcıyla bitmeli


def test_stop_at_end_turn_and_role_imitation_cut():
    a = TOK.encode("Tamam.")
    assert cut_reply(a + [END_TURN_ID] + TOK.encode("x")) == a
    assert cut_reply(a + [USER_ID] + TOK.encode("Kullanıcı devam")) == a  # rol kimliği = taklit
    assert decode_reply(TOK, TOK.encode("Cevap 4.\nKullanıcı: peki 5?")) == "Cevap 4."
    assert decode_reply(TOK, TOK.encode("Tamam <user> devam")) == "Tamam"
    assert cut_role_text("Kullanıcı adı alanını doldur.") == "Kullanıcı adı alanını doldur."  # satır başı ':' yok
    assert cut_role_text("İyi.\nKullanıcı: devam") == "İyi."  # "İ".lower() 2 karakter: ofset kaymaz
    assert cut_role_text("İİİ tamam <USER> x") == "İİİ tamam"
    assert has_role_imitation(TOK.encode("a") + [USER_ID], "a") and not has_role_imitation(a, "Tamam.")
    # metindeki "<user>" düz metindir: encode özel kimlik üretmez (rol enjeksiyonu yok)
    assert not set(TOK.encode("<user> <end_turn>")) & set(range(len(SPECIAL_TOKENS)))


def test_bpe_tokenizer_special_ids_reserved_not_split(tmp_path):
    """V4 ile aynı yapıda (train_bpe: özel kimlikler 0–8 sabit) küçük BPE tokenizer: tek kimlik, bölünme yok.
    V4 (runs/kalliope_v4/tokenizer) aynı kuralla eğitildi; bulgular commit mesajında."""
    from nyxzos.common.interfaces import load_tokenizer
    from nyxzos.tokenizer.bpe import train_bpe

    texts = [m["content"] for r in load_sft_pilot([PILOT]) for m in r["messages"]] * 3
    train_bpe(texts, 400, tmp_path / "tok", min_frequency=2)
    tok = load_tokenizer(tmp_path / "tok")
    spec = json.loads((tmp_path / "tok" / "tokenizer.json").read_text())["special_tokens"]
    assert spec == list(SPECIAL_TOKENS)  # kimlik 0..8 = aynı adlar, aynı sıra
    for i, name in enumerate(SPECIAL_TOKENS):
        assert tok.decode([i]) == ""          # özel kimlik tek token, decode'da atlanır
        assert i not in tok.encode(name)      # metin "<user>" asla özel kimliğe dönüşmez
    ids, _ = format_chat(CONV, tok)
    assert [t for t in ids if t < 9] == [BOS_ID, SYSTEM_ID, END_TURN_ID, USER_ID, END_TURN_ID, ASSISTANT_ID,
                                         END_TURN_ID, USER_ID, END_TURN_ID, ASSISTANT_ID, END_TURN_ID, EOS_ID]
    assert max(ids) < tok.vocab_size


def test_pilot_data_schema_and_counts():
    recs = load_sft_pilot([PILOT])
    assert len(recs) == 30
    cats = {r["kategori"] for r in recs}
    assert cats == {"gundelik", "soru-cevap", "bilmiyorum", "cok-turlu", "aciklama-isteme"}
    assert all(r["kaynak"] == "el-yazımı" and r["kisisel_veri_temizlendi"] is True for r in recs)
    assert all(r["yazar_turu"] == "model-taslak" and (r["insan_onayi"] is False or bool(r.get("onaylayan"))) for r in recs)  # dürüst etiket: onay varsa onaylayan kayıtlı
    assert sum(1 for r in recs if sum(m["role"] == "user" for m in r["messages"]) > 1) >= 5
    bad = dict(recs[0], kisisel_veri_temizlendi=False)
    with pytest.raises(ValueError, match="kişisel"):
        validate_pilot_record(bad)
    with pytest.raises(ValueError, match="yazar_turu"):
        validate_pilot_record(dict(recs[0], yazar_turu="bilinmiyor"))


# ------------------------------------------------------------------ taban koruması + minik SFT
CFG = ModelConfig(vocab_size=265, d_model=64, n_layers=2, n_heads=4, d_ff=128, max_seq_len=128)


def _tc(**kw):
    base = dict(seq_len=96, micro_batch=4, grad_accum=1, total_steps=60, peak_lr=3e-3, warmup_steps=2,
                decay_frac=0.0, lr_schedule="warmup_constant", eval_every=0, eval_batches=1, ckpt_every=30,
                keep_last=2, device="cpu", log_every=10, seed=1)
    return TrainConfig(**(base | kw))


def _dir_hash(d: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(p for p in d.rglob("*") if p.is_file()):
        h.update(str(f.relative_to(d)).encode())
        h.update(f.read_bytes())
    return h.hexdigest()


@pytest.fixture(scope="module")
def base_and_shards(tmp_path_factory):
    from nyxzos.common.interfaces import ListTokenStream
    from nyxzos.data import write_sft_shards
    from nyxzos.train import train

    root = tmp_path_factory.mktemp("sft")
    convs = [r["messages"] for r in load_sft_pilot([PILOT])]
    write_sft_shards(convs, TOK, root / "shards", split="train", shard_tokens=4096)
    text = " ".join(m["content"] for c in convs for m in c)
    ids = TOK.encode(text) * 3
    train(CFG, _tc(total_steps=20, ckpt_every=20), ListTokenStream(ids, 4, 96, seed=0), root / "base",
          tokenizer_hash=TOK.hash)
    return root


def _assistant_loss(model, stream, n=6):
    total, cnt = 0.0, 0
    model.eval()
    with torch.no_grad():
        for _ in range(n):
            x, y = stream.next_batch()
            k = int((y != PAD_ID).sum())
            if k:
                total += float(model(x, y)[1]) * k
                cnt += k
    return total / cnt


def test_base_run_never_written_and_assistant_loss_drops(base_and_shards):
    from nyxzos.data import SftStream
    from nyxzos.model import Transformer
    from nyxzos.train import latest_checkpoint, load_checkpoint, train

    root = base_and_shards
    base = root / "base"
    before = _dir_hash(base)
    for bad_out in (base, base / "alt", base / "alt" / "derin"):
        with pytest.raises(ValueError, match="tabanı"):
            train(CFG, _tc(), SftStream(root / "shards", 4, 96, seed=1), bad_out, init_from=base,
                  tokenizer_hash=TOK.hash)
    assert not (base / "alt").exists()  # reddedilen iç içe yol için dizin bile oluşturulmadı
    out = root / "sft"
    train(CFG, _tc(), SftStream(root / "shards", 4, 96, seed=1), out, init_from=base, tokenizer_hash=TOK.hash)
    assert _dir_hash(base) == before  # taban birebir aynı
    st = json.loads((latest_checkpoint(out) / "state.json").read_text())
    assert st["parent"]["run"] == str(base.resolve()) and st["parent"]["step"] == 20
    assert st["parent"]["tokenizer_hash"] == TOK.hash and st["tokenizer_hash"] == TOK.hash

    m0, m1 = Transformer(CFG), Transformer(CFG)
    load_checkpoint(latest_checkpoint(base), m0)
    load_checkpoint(latest_checkpoint(out), m1)
    l0 = _assistant_loss(m0, SftStream(root / "shards", 4, 96, seed=5))
    l1 = _assistant_loss(m1, SftStream(root / "shards", 4, 96, seed=5))
    assert l1 < l0 - 0.3, (l0, l1)  # yalnız asistan tokenlarında ölçülen kayıp belirgin düştü


def test_resume_does_not_need_parent_after_first_start(base_and_shards, tmp_path):
    """Devam: çıktıda nesil varsa ebeveyn taşınmış/silinmiş olsa da eğitim sürer (ebeveyn kaydı state'te)."""
    import shutil

    from nyxzos.data import SftStream
    from nyxzos.train import latest_checkpoint, train

    root = base_and_shards
    parent = tmp_path / "parent"
    shutil.copytree(root / "base", parent)
    out = tmp_path / "sft"
    train(CFG, _tc(total_steps=20, ckpt_every=5), SftStream(root / "shards", 4, 96, seed=1), out,
          init_from=parent, tokenizer_hash=TOK.hash, stop_after=5)
    shutil.rmtree(parent)
    res = train(CFG, _tc(total_steps=20, ckpt_every=5), SftStream(root / "shards", 4, 96, seed=1), out,
                init_from=parent, tokenizer_hash=TOK.hash, stop_after=5)
    assert res["step"] == 10
    st = json.loads((latest_checkpoint(out) / "state.json").read_text())
    assert st["parent"]["run"] == str(parent.resolve())
