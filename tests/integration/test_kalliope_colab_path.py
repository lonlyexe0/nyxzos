"""v1.2 (3): Colab'dan gelen Kalliope checkpoint'i yerelde uçtan uca — gerçek (minik) bf16 checkpoint
→ eval.lm raporu → calistir.sh'in yazdığı biçimde brain yaml → Brain.from_config → arayüz SSE cevabı.
Gerçek eğitim yok: rastgele ağırlıklı 1 katmanlı model; amaç yolun kırılmadığını göstermek."""
from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

import torch
import yaml

from nyxzos.common.config import ModelConfig, to_dict
from nyxzos.common.interfaces import ByteTokenizer
from nyxzos.eval.lm import main as lm_main
from nyxzos.model import Transformer
from nyxzos.orchestrator import Brain
from nyxzos.train import save_checkpoint
from nyxzos.ui.__main__ import make_brain_factory
from nyxzos.ui.server import create_app


def _colab_run(root: Path, *, dtype) -> Path:
    """Colab defteri 05/07 çıktısının yapısı: tokenizer/ + gen-XXXXXXXX/ + LATEST (bf16 ağırlık)."""
    root.mkdir(parents=True)
    tok = ByteTokenizer()
    tok.save(root / "tokenizer")
    cfg = ModelConfig(vocab_size=tok.vocab_size, d_model=16, n_layers=1, n_heads=2, d_ff=32, max_seq_len=64)
    torch.manual_seed(0)
    model = Transformer(cfg).to(dtype=dtype)
    save_checkpoint(root, model, None, {"step": 25000, "model_config": to_dict(cfg), "tokenizer_hash": tok.hash})
    return root


def _post_sse(base: str, path: str, payload: dict) -> list[tuple[str, dict]]:
    req = urllib.request.Request(base + path, data=json.dumps(payload).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        body = r.read().decode("utf-8")
    events = []
    for block in body.strip().split("\n\n"):
        lines = block.splitlines()
        ev = next((ln[7:] for ln in lines if ln.startswith("event: ")), None)
        data = next((ln[6:] for ln in lines if ln.startswith("data: ")), None)
        if ev:
            events.append((ev, json.loads(data)))
    return events


def test_colab_kalliope_checkpoint_eval_brain_and_ui(tmp_path, capsys):
    dil = _colab_run(tmp_path / "kalliope_colab", dtype=torch.bfloat16)
    mat = _colab_run(tmp_path / "mat", dtype=torch.float32)

    # 1) eval.lm (PLAN "Nasıl denenir": python -m nyxzos.eval.lm --run runs/kalliope_colab --out ...)
    text = tmp_path / "val.txt"
    text.write_text("Ankara Türkiye'nin başkentidir.\n", encoding="utf-8")
    prompts = tmp_path / "prompts.txt"
    prompts.write_text("Merhaba, nasılsın?\n", encoding="utf-8")
    out = tmp_path / "kalliope_eval"
    assert lm_main(["--run", str(dil), "--text", str(text), "--prompts", str(prompts), "--max-new", "3",
                    "--device", "cpu", "--out", str(out)]) == 0
    capsys.readouterr()
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["evaluation_dtype"] == "torch.float32"
    assert report["language_model"]["bits_per_byte"] > 0

    # 2) calistir.sh --model'in ürettiği yaml biçimi (tests/test_calistir_model.py ile aynı anahtarlar)
    cfg_path = tmp_path / "brain.yaml"
    cfg_path.write_text(yaml.safe_dump({"dil_run": str(dil), "mat_run": str(mat), "tool_mode": "arac",
                                        "memory_db": str(tmp_path / "mem.db")}), encoding="utf-8")
    brain = Brain.from_config(cfg_path)
    res = brain.answer("Merhaba, bugün nasılsın?")
    assert res["speaker_key"] == "dil" and isinstance(res["answer"], str)

    # 3) Arayüz: aynı yaml ile sunucu, SSE meta → token/final → done
    static = tmp_path / "static"
    static.mkdir()
    (static / "index.html").write_text("ok", encoding="utf-8")
    app = create_app(tmp_path / "ui.db", make_brain_factory(cfg_path), static, port=0)
    th = threading.Thread(target=app.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{app.server_port}"
        req = urllib.request.Request(base + "/api/chats", data=b'{"title":"kalliope"}', method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            chat = json.loads(r.read())
        events = _post_sse(base, f"/api/chats/{chat['id']}/messages", {"content": "Merhaba, nasılsın?"})
        kinds = [e for e, _ in events]
        assert kinds[0] == "meta" and kinds[-1] == "done" and "final" in kinds
        meta = events[0][1]
        assert meta.get("speaker") == "Kalliope" or meta.get("speaker_key") == "dil"
        with urllib.request.urlopen(base + "/api/stats", timeout=10) as r:
            stats = json.loads(r.read())
        assert "kalliope_colab" in json.dumps(stats, ensure_ascii=False)
    finally:
        app.shutdown()
        th.join(timeout=3)
        app.server_close()
        app.store.close()
