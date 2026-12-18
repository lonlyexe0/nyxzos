"""nyxzos.cli testleri: common.load_run, generate, chat (şablon, kırpma, REPL, --once)."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn

import nyxzos.model as nyx_model
import nyxzos.orchestrator as nyx_orch
import nyxzos.train as nyx_train
from nyxzos.cli.chat import (
    BrainChatSession,
    ChatSession,
    build_brain_session,
    build_chat_prompt,
    main as chat_main,
    run_repl,
    truncate_at_stop,
)
from nyxzos.cli.common import load_run, resolve_device
from nyxzos.cli.generate import generate_text, main as gen_main
from nyxzos.eval.math_verify import verify as math_verify
from nyxzos.common.config import ModelConfig, to_dict
from nyxzos.common.interfaces import (
    ASSISTANT_ID,
    BOS_ID,
    ByteTokenizer,
    CKPT_COMPLETE,
    CKPT_LATEST,
    CKPT_MANIFEST,
    CKPT_MODEL,
    CKPT_STATE,
    END_TURN_ID,
    EOS_ID,
    PAD_ID,
    USER_ID,
)


class _FakeTransformer(nn.Module):
    """Gerçek nyxzos.model.Transformer ile aynı imzaya sahip küçük test modeli."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        logits = self.head(self.emb(idx))
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=PAD_ID)
        return logits, loss


@torch.no_grad()
def _fake_generate(
    model: nn.Module,
    idx: torch.Tensor,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_k: int | None = None,
    eos_id: int | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    out = idx.clone()
    max_seq = model.cfg.max_seq_len
    for _ in range(max_new_tokens):
        ctx = out[:, -max_seq:]
        logits, _ = model(ctx)
        next_logits = logits[:, -1, :]
        if temperature <= 0:
            nxt = torch.argmax(next_logits, dim=-1, keepdim=True)
        else:
            scaled = next_logits / temperature
            if top_k is not None and 0 < top_k < scaled.size(-1):
                v, _ = torch.topk(scaled, top_k)
                scaled = scaled.masked_fill(scaled < v[:, -1:], float("-inf"))
            probs = torch.softmax(scaled, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1, generator=generator)
        out = torch.cat([out, nxt], dim=1)
        if eos_id is not None and int(nxt.item()) == eos_id:
            break
    return out


def _make_fake_run(tmp_path: Path, cfg: ModelConfig) -> tuple[Path, _FakeTransformer, Path]:
    """Sahte run dizini: tokenizer/, gen-00000010/{model.safetensors, state.json, manifest.sha256, COMPLETE}, LATEST."""
    run_dir = tmp_path / "run_demo"
    run_dir.mkdir()
    ByteTokenizer().save(run_dir / "tokenizer")

    gen_dir = run_dir / "gen-00000010"
    gen_dir.mkdir()

    torch.manual_seed(42)
    ref_model = _FakeTransformer(cfg)
    model_file = gen_dir / CKPT_MODEL
    save_file(ref_model.state_dict(), str(model_file))

    state = {
        "step": 10,
        "model_config": to_dict(cfg),
        "tokenizer_hash": ByteTokenizer().hash,
        "growth_history": [],
    }
    state_file = gen_dir / CKPT_STATE
    state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")

    manifest_lines = []
    for f in (model_file, state_file):
        digest = hashlib.sha256(f.read_bytes()).hexdigest()
        manifest_lines.append(f"{digest}  {f.name}")
    (gen_dir / CKPT_MANIFEST).write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")
    (gen_dir / CKPT_COMPLETE).write_text("ok\n", encoding="utf-8")
    (run_dir / CKPT_LATEST).write_text(f"{gen_dir.name}\n", encoding="utf-8")
    return run_dir, ref_model, gen_dir


def _patch_model_and_train(monkeypatch: pytest.MonkeyPatch, generate_fn=None) -> None:
    def _latest(root: str | Path) -> Path | None:
        latest_file = Path(root) / CKPT_LATEST
        if not latest_file.is_file():
            return None
        cand = Path(root) / latest_file.read_text(encoding="utf-8").strip()
        return cand if (cand / CKPT_COMPLETE).is_file() else None

    def _load(path: str | Path, model: nn.Module, optimizer: Any = None, map_location: str = "cpu") -> dict[str, Any]:
        ckpt_dir = Path(path)
        tensors = load_file(str(ckpt_dir / CKPT_MODEL), device=map_location)
        model.load_state_dict(tensors)
        return json.loads((ckpt_dir / CKPT_STATE).read_text(encoding="utf-8"))

    monkeypatch.setattr(nyx_model, "Transformer", _FakeTransformer)
    monkeypatch.setattr(nyx_model, "generate", generate_fn or _fake_generate)
    monkeypatch.setattr(nyx_train, "latest_checkpoint", _latest)
    monkeypatch.setattr(nyx_train, "load_checkpoint", _load)


def test_resolve_device_cpu_and_auto():
    assert resolve_device("cpu") == torch.device("cpu")
    auto_dev = resolve_device("auto")
    assert auto_dev.type in {"cuda", "mps", "cpu"}


def test_load_run_loads_weights_config_and_tokenizer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = ModelConfig(vocab_size=ByteTokenizer.vocab_size, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=64)
    run_dir, ref_model, gen_dir = _make_fake_run(tmp_path, cfg)
    _patch_model_and_train(monkeypatch)

    loaded = load_run(run_dir, device="cpu")
    assert loaded.ckpt_path == gen_dir
    assert loaded.model_config == cfg
    assert loaded.model.training is False
    assert isinstance(loaded.tokenizer, ByteTokenizer)
    assert loaded.state["step"] == 10
    for k, v in ref_model.state_dict().items():
        assert torch.equal(loaded.model.state_dict()[k], v)

    # Açık --ckpt adı ile de yüklenebilmeli.
    loaded_explicit = load_run(run_dir, ckpt="gen-00000010", device="cpu")
    assert loaded_explicit.ckpt_path == gen_dir


def test_load_run_missing_paths_raise(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _patch_model_and_train(monkeypatch)
    with pytest.raises(FileNotFoundError):
        load_run(tmp_path / "nonexistent", device="cpu")

    empty_run = tmp_path / "empty"
    empty_run.mkdir()
    with pytest.raises(FileNotFoundError):
        load_run(empty_run, device="cpu")


def test_cli_generate_deterministic_and_cli_main(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    cfg = ModelConfig(vocab_size=ByteTokenizer.vocab_size, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=64)
    run_dir, _, _ = _make_fake_run(tmp_path, cfg)

    captured_idx: list[list[int]] = []

    def _spy_generate(model, idx, max_new_tokens, temperature=1.0, top_k=None, eos_id=None, generator=None):
        captured_idx.append(idx[0].tolist())
        return _fake_generate(model, idx, max_new_tokens, temperature, top_k, eos_id, generator)

    _patch_model_and_train(monkeypatch, generate_fn=_spy_generate)
    loaded = load_run(run_dir, device="cpu")

    out1 = generate_text(loaded.model, loaded.tokenizer, "Merhaba", max_new_tokens=12, temperature=0.8, top_k=20, seed=9)
    out2 = generate_text(loaded.model, loaded.tokenizer, "Merhaba", max_new_tokens=12, temperature=0.8, top_k=20, seed=9)
    assert out1 == out2
    assert out1.startswith("Merhaba")
    assert captured_idx[0] == [BOS_ID] + ByteTokenizer().encode("Merhaba")

    rc = gen_main(["--run", str(run_dir), "--prompt", "Merhaba", "--max-new", "8", "--temperature", "0", "--top-k", "10", "--seed", "0", "--device", "cpu"])
    assert rc == 0
    stdout = capsys.readouterr().out.strip()
    assert stdout.startswith("Merhaba")


def test_chat_template_token_id_sequence():
    tok = ByteTokenizer()
    history = [("Selam", "Merhaba!")]
    ids, kept = build_chat_prompt(tok, history, "Nasılsın?", max_seq_len=256)

    expected = (
        [BOS_ID, USER_ID]
        + tok.encode("Selam")
        + [END_TURN_ID, ASSISTANT_ID]
        + tok.encode("Merhaba!")
        + [END_TURN_ID, USER_ID]
        + tok.encode("Nasılsın?")
        + [END_TURN_ID, ASSISTANT_ID]
    )
    assert ids == expected
    assert kept == history


def test_chat_context_trimming_drops_oldest_turns_first():
    tok = ByteTokenizer()
    history = [
        ("birinci tur uzun mesaj 1111111111", "birinci cevap 1111111111"),
        ("ikinci tur mesaj 222222", "ikinci cevap 222222"),
        ("üçüncü tur", "üçüncü cevap"),
    ]
    user_msg = "dördüncü soru"
    # Yalnız son 1 geçmiş tur + yeni soru sığacak sıkı bütçe.
    one_turn_len = len(build_chat_prompt(tok, history[-1:], user_msg, max_seq_len=1024)[0])
    ids, kept = build_chat_prompt(tok, history, user_msg, max_seq_len=one_turn_len)

    assert len(ids) <= one_turn_len
    assert kept == history[-1:]
    assert ids[0] == BOS_ID
    assert ids[-2:] == [END_TURN_ID, ASSISTANT_ID]

    # Tek başına kullanıcı mesajı bile max_seq_len'i aşarsa çerçeve korunur ve uzunluk ≤ max_seq_len kalır.
    tiny_ids, tiny_kept = build_chat_prompt(tok, history, "çok uzun tek kullanıcı sorusu " * 5, max_seq_len=12)
    assert tiny_kept == []
    assert len(tiny_ids) == 12
    assert tiny_ids[:2] == [BOS_ID, USER_ID]
    assert tiny_ids[-2:] == [END_TURN_ID, ASSISTANT_ID]


def test_chat_truncate_at_end_turn_and_eos():
    tok = ByteTokenizer()
    a_ids = tok.encode("evet")
    b_ids = tok.encode("fazla")
    assert truncate_at_stop(a_ids + [END_TURN_ID] + b_ids) == a_ids
    assert truncate_at_stop(a_ids + [EOS_ID] + b_ids) == a_ids


def test_chat_repl_pipe_and_once_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    cfg = ModelConfig(vocab_size=ByteTokenizer.vocab_size, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=128)
    run_dir, _, _ = _make_fake_run(tmp_path, cfg)
    tok = ByteTokenizer()

    replies = iter([tok.encode("tamam") + [END_TURN_ID], tok.encode("ikinci") + [EOS_ID] + tok.encode("atik")])

    def _scripted_generate(model, idx, max_new_tokens, temperature=1.0, top_k=None, eos_id=None, generator=None):
        assert eos_id == END_TURN_ID
        nxt = next(replies)
        add = torch.tensor([nxt], dtype=torch.long, device=idx.device)
        return torch.cat([idx, add], dim=1)

    _patch_model_and_train(monkeypatch, generate_fn=_scripted_generate)
    loaded = load_run(run_dir, device="cpu")
    session = ChatSession(loaded.model, loaded.tokenizer, loaded.model_config.max_seq_len, device=loaded.device)

    fake_in = io.StringIO("Birinci soru\n\nİkinci soru\n/cikis\nÜçüncü soru\n")
    fake_out = io.StringIO()
    rc = run_repl(session, stdin=fake_in, stdout=fake_out, interactive=False)
    assert rc == 0
    assert fake_out.getvalue().splitlines() == ["tamam", "ikinci"]
    assert session.history == [("Birinci soru", "tamam"), ("İkinci soru", "ikinci")]

    # --once modu testi
    replies_once = iter([tok.encode("tek yanit") + [END_TURN_ID]])
    monkeypatch.setattr(
        nyx_model,
        "generate",
        lambda m, idx, *a, **kw: torch.cat([idx, torch.tensor([next(replies_once)], dtype=torch.long)], dim=1),
    )
    rc_once = chat_main(["--run", str(run_dir), "--once", "Merhaba", "--device", "cpu"])
    assert rc_once == 0
    assert capsys.readouterr().out.strip() == "tek yanit"


def test_chat_brain_missing_orchestrator_raises_clear_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = ModelConfig(vocab_size=ByteTokenizer.vocab_size, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=64)
    run_dir, _, _ = _make_fake_run(tmp_path, cfg)
    monkeypatch.delattr(nyx_orch, "Brain", raising=False)

    with pytest.raises(RuntimeError, match="Brain"):
        build_brain_session(run_dir, run_dir, device="cpu")


def test_chat_brain_same_and_distinct_runs_with_fake_brain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    cfg = ModelConfig(vocab_size=ByteTokenizer.vocab_size, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=64)
    run_a, _, _ = _make_fake_run(tmp_path / "a", cfg) if (tmp_path / "a").mkdir() is None else (None, None, None)
    run_b, _, _ = _make_fake_run(tmp_path / "b", cfg) if (tmp_path / "b").mkdir() is None else (None, None, None)
    tok = ByteTokenizer()

    def _fixed_gen(model, idx, max_new_tokens, temperature=1.0, top_k=None, eos_id=None, generator=None):
        add = torch.tensor([tok.encode("yanit") + [END_TURN_ID]], dtype=torch.long, device=idx.device)
        return torch.cat([idx, add], dim=1)

    _patch_model_and_train(monkeypatch, generate_fn=_fixed_gen)

    load_calls: list[Path] = []
    import nyxzos.cli.chat as chat_mod

    orig_load_run = chat_mod.load_run

    def _spy_load_run(run_dir, ckpt=None, device="auto"):
        load_calls.append(Path(run_dir))
        return orig_load_run(run_dir, ckpt=ckpt, device=device)

    monkeypatch.setattr(chat_mod, "load_run", _spy_load_run)

    created_brains: list[Any] = []

    class _FakeBrain:
        def __init__(self, experts, verifier=None):
            self.experts = experts
            self.verifier = verifier
            created_brains.append(self)

        def answer(self, text: str) -> dict[str, Any]:
            if any(ch.isdigit() for ch in text):
                out = self.experts["mat"](text)
                return {"answer": f"mat:{out}", "route": ["mat"], "verified": True, "trace": []}
            out = self.experts["dil"](text)
            return {"answer": f"dil:{out}", "route": ["dil"], "verified": None, "trace": []}

    monkeypatch.setattr(nyx_orch, "Brain", _FakeBrain, raising=False)

    # Aynı dizin: model yalnızca 1 kez yüklenmeli; speaker alanı yoksa varsayılan '[Nyx]'
    rc = chat_main(
        ["--brain", "--dil-run", str(run_a), "--mat-run", str(run_a), "--once", "merhaba", "--device", "cpu"]
    )
    assert rc == 0
    assert capsys.readouterr().out.strip() == "[Nyx] dil:yanit"
    assert len(load_calls) == 1
    assert set(created_brains[-1].experts.keys()) == {"dil", "mat"}
    assert created_brains[-1].verifier is math_verify

    # İki farklı dizin: ikisi de ayrı yüklenmeli ve REPL pipe çalışmalı
    load_calls.clear()
    session = build_brain_session(run_a, run_b, device="cpu")
    assert isinstance(session, BrainChatSession)
    assert len(load_calls) == 2

    fake_in = io.StringIO("selam\n2 + 2\n/cikis\n")
    fake_out = io.StringIO()
    assert run_repl(session, stdin=fake_in, stdout=fake_out, interactive=False) == 0
    assert fake_out.getvalue().splitlines() == ["[Nyx] dil:yanit", "[Nyx] mat:yanit"]


def test_real_transformer_and_checkpoint_roundtrip_via_cli(tmp_path: Path):
    """Gerçek nyxzos.model.Transformer ve nyxzos.train.save_checkpoint ile uçtan uca CLI yükleme."""
    cfg = ModelConfig(vocab_size=ByteTokenizer.vocab_size, d_model=32, n_layers=1, n_heads=2, d_ff=64, max_seq_len=64)
    run_dir = tmp_path / "real_run"
    run_dir.mkdir()
    ByteTokenizer().save(run_dir / "tokenizer")

    model = nyx_model.Transformer(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    nyx_train.save_checkpoint(
        run_dir,
        model,
        opt,
        {
            "step": 1,
            "model_config": to_dict(cfg),
            "tokenizer_hash": ByteTokenizer().hash,
            "growth_history": [],
        },
    )

    loaded = load_run(run_dir, device="cpu")
    txt = generate_text(loaded.model, loaded.tokenizer, "Test", max_new_tokens=6, temperature=0.0, device=loaded.device)
    assert txt.startswith("Test")


def test_chat_memory_commands_and_brain_memory_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    from nyxzos.cli.chat import handle_memory_command
    from nyxzos.memory import MemoryStore

    # Bellek kapalıyken nazik uyarı
    assert "Bellek kapalı" in (handle_memory_command("/hatirla test", None) or "")
    assert handle_memory_command("normal mesaj", None) is None

    cfg = ModelConfig(vocab_size=ByteTokenizer.vocab_size, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=64)
    run_dir, _, _ = _make_fake_run(tmp_path, cfg)
    tok = ByteTokenizer()

    def _fixed_gen(model, idx, max_new_tokens, temperature=1.0, top_k=None, eos_id=None, generator=None):
        add = torch.tensor([tok.encode("selam") + [END_TURN_ID]], dtype=torch.long, device=idx.device)
        return torch.cat([idx, add], dim=1)

    _patch_model_and_train(monkeypatch, generate_fn=_fixed_gen)

    # 1. Brain memory parametresini desteklediğinde memory aktarılır
    captured_mem: list[Any] = []

    class _BrainWithMem:
        def __init__(self, experts, verifier=None, memory=None):
            self.experts = experts
            self.memory = memory
            captured_mem.append(memory)

        def answer(self, text: str) -> dict[str, Any]:
            return {"answer": f"ok:{text}", "route": ["dil"], "verified": None, "trace": []}

    monkeypatch.setattr(nyx_orch, "Brain", _BrainWithMem, raising=False)

    db_path = tmp_path / "chat_mem.db"
    with MemoryStore(db_path) as mem:
        session = build_brain_session(run_dir, run_dir, memory=mem, device="cpu")
        assert captured_mem[-1] is mem

        fake_in = io.StringIO(
            "/hatirla Ankara Türkiye'nin başkentidir.\n"
            "/bellek başkent\n"
            "Merhaba\n"
            "/cikis\n"
        )
        fake_out = io.StringIO()
        assert run_repl(session, stdin=fake_in, stdout=fake_out, interactive=False) == 0
        lines = fake_out.getvalue().splitlines()
        assert lines[0].startswith("Kaydedildi: ")
        saved_id = lines[0].split(": ", 1)[1].strip()
        assert lines[1].startswith("[Mnemosyne] ")
        assert "başkentidir" in lines[1] and saved_id in lines[1]
        assert lines[2] == "[Nyx] ok:Merhaba"

        # /unut sonrası kayıt aramada 0 kez dönmeli
        forget_msg = handle_memory_command(f"/unut {saved_id}", mem)
        assert forget_msg == f"Silindi: {saved_id}"
        assert handle_memory_command("/bellek başkent", mem) == "[Mnemosyne] Eşleşen kayıt yok."

    # 2. Brain memory parametresini henüz almıyorsa (eski imza) yine de çökmez ve --memory CLI çalışır
    class _BrainNoMem:
        def __init__(self, experts, verifier=None):
            self.experts = experts

        def answer(self, text: str) -> dict[str, Any]:
            return {"answer": "cevap", "route": ["dil"], "verified": None, "trace": []}

    monkeypatch.setattr(nyx_orch, "Brain", _BrainNoMem, raising=False)
    rc = chat_main(
        [
            "--brain",
            "--dil-run",
            str(run_dir),
            "--mat-run",
            str(run_dir),
            "--memory",
            str(db_path),
            "--once",
            "/hatirla Kitaplarımızdan biri kayıp.",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    assert capsys.readouterr().out.strip().startswith("Kaydedildi: ")


def test_chat_brain_speaker_tags_mnemosyne_and_startup_greeting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    import re

    from nyxzos.cli.chat import format_brain_greeting, handle_memory_command
    from nyxzos.common.names import DISPLAY_NAMES, NOT_YET, display
    from nyxzos.memory import MemoryStore

    cfg = ModelConfig(vocab_size=ByteTokenizer.vocab_size, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=64)
    run_dir, _, _ = _make_fake_run(tmp_path, cfg)
    tok = ByteTokenizer()

    def _fixed_gen(model, idx, max_new_tokens, temperature=1.0, top_k=None, eos_id=None, generator=None):
        add = torch.tensor([tok.encode("cevap") + [END_TURN_ID]], dtype=torch.long, device=idx.device)
        return torch.cat([idx, add], dim=1)

    _patch_model_and_train(monkeypatch, generate_fn=_fixed_gen)

    class _SpeakerFakeBrain:
        def __init__(self, experts, verifier=None, memory=None):
            self.experts = experts
            self.memory = memory

        def answer(self, text: str) -> dict[str, Any]:
            if "+" in text:
                return {"answer": "Cevap: 5", "speaker": "Urania", "route": ["mat"], "trace": []}
            if "merhaba" in text.lower():
                return {"answer": "Selam!", "speaker": "Kalliope", "route": ["dil"], "trace": []}
            # speaker alanı eksik → varsayılan '[Nyx]'
            return {"answer": "Genel yanıt", "route": ["dil"], "trace": []}

    monkeypatch.setattr(nyx_orch, "Brain", _SpeakerFakeBrain, raising=False)

    # 1. --once çıktıları speaker etiketli olmalı
    assert chat_main(["--brain", "--run", str(run_dir), "--once", "2 + 3", "--device", "cpu"]) == 0
    assert capsys.readouterr().out.strip() == "[Urania] Cevap: 5"

    assert chat_main(["--brain", "--run", str(run_dir), "--once", "Merhaba", "--device", "cpu"]) == 0
    assert capsys.readouterr().out.strip() == "[Kalliope] Selam!"

    assert chat_main(["--brain", "--run", str(run_dir), "--once", "Bilinmeyen", "--device", "cpu"]) == 0
    assert capsys.readouterr().out.strip() == "[Nyx] Genel yanıt"

    # 2. /bellek çıktısı [Mnemosyne] öneki ve 3 ondalık skorla olmalı
    assert handle_memory_command("/bellek", None) == "[Mnemosyne] Bellek kapalı (--memory <sqlite_yolu> ile açın)."
    with MemoryStore(":memory:") as mem:
        assert handle_memory_command("/bellek", mem).startswith("[Mnemosyne] Bellek durumu:")
        mem.add("Ankara Türkiye'nin başkentidir.")
        bellek_out = handle_memory_command("/bellek başkent", mem) or ""
        assert bellek_out.startswith("[Mnemosyne] ")
        assert re.search(r"skor=\d+\.\d{3}\)", bellek_out)
        assert "skor=0.000)" not in bellek_out

        # 3. Başlangıç karşılaması: görünen adlar + NOT_YET olanlar 'henüz eğitilmedi'
        greeting = format_brain_greeting(memory_enabled=True, curiosity_enabled=False)
        for key, name in DISPLAY_NAMES.items():
            assert name in greeting
            if key in NOT_YET:
                assert f"{name} ({key}): henüz eğitilmedi" in greeting
        assert f"{display('bellek')} (bellek): açık" in greeting

        # 4. Etkileşimli REPL başlangıç karşılamasını gösterir ve '[<speaker>]' doğrudan yazar
        session = build_brain_session(run_dir, run_dir, memory=mem, device="cpu")
        fake_in = io.StringIO("2 + 3\n/bellek başkent\n/cikis\n")
        fake_out = io.StringIO()
        assert run_repl(session, stdin=fake_in, stdout=fake_out, interactive=True) == 0
        out_text = fake_out.getvalue()
        assert "Atlas (fizik): henüz eğitilmedi" in out_text
        assert "Hephaistos (kod): henüz eğitilmedi" in out_text
        assert "Gaia (dunya): henüz eğitilmedi" in out_text
        assert "[Urania] Cevap: 5" in out_text
        assert "NYXZOS: [Urania]" not in out_text
        assert "[Mnemosyne] " in out_text


