"""V5 §6 growth-check: gerçek checkpoint biçimiyle aday matrisi, tolerans önerisi, moment/gradyan, CLI JSON."""
import json

import pytest
import torch

from nyxzos.common.config import ModelConfig, TrainConfig, to_dict
from nyxzos.common.interfaces import ByteTokenizer
from nyxzos.growth.check import growth_check, main, summary_lines
from nyxzos.model import Transformer
from nyxzos.train.checkpoint import save_checkpoint
from nyxzos.train.loop import make_optimizer

CFG = ModelConfig(vocab_size=265, d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=64)
TC = TrainConfig(peak_lr=1e-3, device="cpu")


@pytest.fixture()
def run(tmp_path):
    torch.manual_seed(0)
    m = Transformer(CFG)
    opt = make_optimizer(m, TC)
    x = torch.randint(0, 265, (2, 33))
    for _ in range(2):
        m(x[:, :-1], x[:, 1:])[1].backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    r = tmp_path / "run"
    save_checkpoint(r, m, opt, {"step": 2, "model_config": to_dict(CFG), "train_config": to_dict(TC),
                                "tokenizer_hash": ByteTokenizer().hash})
    ByteTokenizer().save(r / "tokenizer")
    txt = tmp_path / "metin.txt"
    txt.write_text("Annem sabah kahvaltı için simit ve çay hazırladı. " * 40, encoding="utf-8")
    return r, txt


def test_matrix_tolerance_moments_gradient(run):
    r, txt = run
    rep = growth_check(r, text_file=txt, batches=2, seq_len=32, device="cpu")
    assert [(c["d_ff"], bool(c["ffn_split"])) for c in rep["adaylar"]] == [(320, False), (320, True), (576, False),
                                                                          (576, True)]
    for c in rep["adaylar"]:
        f32, bf = c["sonuclar"]["float32/tf32_off"], c["sonuclar"]["bfloat16/tf32_off"]
        for r_ in (f32, bf):
            for k in ("max_abs", "max_rel", "kl_mean", "kl_max", "top1_agree", "tolerans", "ok"):
                assert k in r_
        assert "atlandi" not in f32
        if c["ffn_split"]:
            assert f32["max_abs"] == 0.0 and bf["max_abs"] == 0.0  # parçalı hesap: birebir
        assert c["ok"]
    split = rep["adaylar"][1]
    assert split["moment_aktarimi"]["ok"] and split["moment_aktarimi"]["buyuyen_tensor"] == 3 * CFG.n_layers
    g = split["gradyan_akisi"]
    assert g["ok"] and g["w2_yeni_grad"] > 0 and g["w1_yeni_grad_ilk"] == 0 and g["w1_yeni_grad_adim_sonrasi"] > 0
    assert set(rep["tolerans_onerisi"]) == {"float32/tf32_off", "bfloat16/tf32_off"}
    assert rep["tolerans_onerisi"]["bfloat16/tf32_off"]["atol"] > rep["tolerans_onerisi"]["float32/tf32_off"]["atol"]
    assert rep["gecti"] and summary_lines(rep)[0].startswith("growth-check gen-00000002")


def test_cli_writes_json_and_requires_data(run, tmp_path, capsys):
    r, txt = run
    out = tmp_path / "rapor.json"
    assert main(["--run", str(r), "--text-file", str(txt), "--batches", "1", "--seq-len", "16",
                 "--deltas", "256", "--dtypes", "float32", "--out", str(out)]) == 0
    rep = json.loads(out.read_text())
    assert rep["gecti"] and len(rep["adaylar"]) == 2 and "GEÇTİ" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="val-shards veya --text-file"):
        main(["--run", str(r)])


def test_notebook_cell_is_generic_and_compiles():
    from pathlib import Path

    nb = json.loads((Path(__file__).resolve().parents[2] / "notebooks" / "11_growth_check.ipynb").read_text())
    code = "".join(next(c for c in nb["cells"] if c["cell_type"] == "code")["source"])
    compile(code, "11_growth_check", "exec")
    assert 'os.environ["NYXZOS_RUN_DIR"]' in code and "growth-check" in code
    assert "drive/" not in code.lower() and "MyDrive" not in code
