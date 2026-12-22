"""BE1: ters-gösterimli uzman (E6) Brain'de otomatik uyarlanır — sahte uzmanla, eğitim yok."""
import json
import re

import pytest

from nyxzos.orchestrator import Brain
from nyxzos.orchestrator.representation import (adapt_output, adapt_prompt, needs_wrap, read_representation,
                                                wrap_expert)


def reversed_expert(reverse_operands: bool, pad: int = 0, answer_pad: bool = False):
    """E6/E14 gibi eğitilmiş sahte Urania: istemdeki sayıları eğitim gösteriminde bekler (ters/dolgulu),
    toplamı TERS rakamlarla yazar. Gösterim yanlışsa yanlış toplar."""
    def fn(prompt: str, **kw) -> str:
        q = prompt.split("Soru:", 1)[1].split("\n", 1)[0]
        nums = re.findall(r"\d+", q)[:2]
        if pad and any(len(n) != pad for n in nums):
            return " 0"  # dolgusuz istem → eğitim dağılımı dışı
        vals = [int(n[::-1]) if reverse_operands else int(n) for n in nums]
        s = str(sum(vals))
        if answer_pad:
            s = s.zfill(max(len(n.lstrip("0")) for n in nums) + 1)
        return " " + s[::-1]
    return fn


def _brain(mat):
    return Brain({"dil": lambda s, **k: "", "mat": mat}, tool_mode="aracsiz")


def test_bug_reproduced_without_adaptation():
    r = _brain(reversed_expert(False)).answer("128 + 7 kaç eder?")
    assert r["value"] != "135"  # ham ters çıktı "531" → BE1'deki 0/24


@pytest.mark.parametrize("rep_kw,exp_kw", [
    ({"reverse_answer": True}, {"reverse_operands": False}),
    ({"reverse_answer": True, "reverse_operands": True}, {"reverse_operands": True}),
    ({"reverse_answer": True, "reverse_operands": True, "answer_pad": True},
     {"reverse_operands": True, "answer_pad": True}),
    ({"reverse_answer": True, "pad_width": 6}, {"reverse_operands": False, "pad": 6}),
])
def test_brain_answers_correctly_with_adaptation(tmp_path, rep_kw, exp_kw):
    (tmp_path / "gosterim.json").write_text(json.dumps(rep_kw))
    rep = read_representation(tmp_path)
    assert all(rep[k] == v for k, v in rep_kw.items()) and rep["kaynak"]["reverse_answer"] == "gosterim.json"
    mat = wrap_expert(reversed_expert(**exp_kw), rep)
    for q, exp in (("128 + 7 kaç eder?", "135"), ("What is 990 + 15?", "1005"), ("4 + 5 kaç eder?", "9")):
        r = _brain(mat).answer(q)
        assert r["value"] == exp, (rep_kw, q, r["answer"])


def test_config_override_and_sources(tmp_path):
    (tmp_path / "results.json").write_text(json.dumps({"pad_width": 8, "abacus": {"rand_offset": 32}}))
    (tmp_path / "gosterim.json").write_text(json.dumps({"reverse_answer": True}))
    rep = read_representation(tmp_path, override={"reverse_answer": False})
    assert rep["reverse_answer"] is False and rep["kaynak"]["reverse_answer"] == "config"
    assert rep["pad_width"] == 8 and rep["kaynak"]["pad_width"] == "results.json" and rep["abacus"] == 32
    with pytest.raises(ValueError):
        read_representation(tmp_path, override={"ters": True})
    (tmp_path / "bos").mkdir()
    plain = read_representation(tmp_path / "bos" / "run")  # meta verisiz run (üst dizinde de yok)
    assert not needs_wrap(plain) and plain["kaynak"]["reverse_answer"] == "varsayılan"
    f = lambda p, **k: p  # noqa: E731
    assert wrap_expert(f, plain) is f  # gösterim yoksa dokunulmaz


def test_adapt_helpers():
    rep = {"reverse_operands": True, "pad_width": 5}
    assert adapt_prompt("Soru: 12 + 345 kaç eder?\nCevap:", rep) == "Soru: 21000 + 54300 kaç eder?\nCevap:"
    assert adapt_output(" 753000\nSoru: 1", {"reverse_answer": True}) == " 357\nSoru: 1"
    assert adapt_output(" -35", {"reverse_answer": True}) == " -53"
    assert adapt_output(" 000", {"answer_pad": True}) == " 0"
    assert adapt_output("yok", {"reverse_answer": True}) == "yok"


def test_from_config_reads_run_representation(tmp_path):
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("nyxzos_test_config_helpers",
                                                  Path(__file__).with_name("test_config.py"))
    helpers = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(helpers)

    helpers.fake_run(tmp_path / "dil")
    helpers.fake_run(tmp_path / "mat")
    (tmp_path / "mat" / "gosterim.json").write_text(json.dumps({"reverse_answer": True, "reverse_operands": True}))
    b = Brain.from_config(helpers.write_cfg(tmp_path))
    assert b.experts["mat"].representation["reverse_answer"] is True
    assert b.config["experts"]["mat"]["gosterim"]["kaynak"]["reverse_answer"] == "gosterim.json"
    assert not hasattr(b.experts["dil"], "representation")
    b.answer("12 + 7 kaç eder?")  # uçtan uca çalışır (rastgele model; değer önemsiz)
    # config ile geçersiz kılma (eski biçim mat_gosterim)
    b2 = Brain.from_config(helpers.write_cfg(tmp_path, mat_gosterim={"reverse_answer": False, "reverse_operands": False}))
    assert not hasattr(b2.experts["mat"], "representation")
    assert b2.config["experts"]["mat"]["gosterim"]["kaynak"]["reverse_answer"] == "config"
