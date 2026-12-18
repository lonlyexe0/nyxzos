from nyxzos.orchestrator.brain import Brain
from nyxzos.common.names import DISPLAY_NAMES

class Expert:
    def __init__(self, answer): self.answer_text = answer
    def __call__(self, prompt): return self.answer_text

def make_brain(answer, mode, verifier=None):
    return Brain({"mat": Expert(answer), "dil": Expert("Açıklama. Cevap: 84")},
                 verifier=verifier, tool_mode=mode)

def test_math_status_speaker_and_consistent_tool_text():
    r=make_brain("Cevap: 110", "arac").answer("Urania, 12 × 7 kaç?")
    assert r["status"] == "aracla_hesaplandi"
    assert r["speaker"] == DISPLAY_NAMES["mat"]
    assert r["verified"] is True
    assert r["answer"] == "Cevap: 84 (araçla hesaplandı; Urania'nın cevabı 110 yanlıştı)"
    assert "doğru" not in r["answer"]

def test_correct_math_answer_is_verified():
    r=make_brain("Cevap: 84", "arac").answer("Urania, 12 × 7 kaç?")
    assert r["status"] == "dogrulandi" and r["verified"] is True
    assert r["speaker"] == DISPLAY_NAMES["mat"]

def test_unverifiable_answer_falls_back_to_tool_without_claiming_wrong():
    r=make_brain("sonuç belirsiz", "arac").answer("Urania, 12 × 7 kaç?")
    assert r["status"] == "aracla_hesaplandi"
    assert r["speaker"] == DISPLAY_NAMES["mat"]
    assert r["answer"] == "Cevap: 84 (araçla hesaplandı)"
    assert "yanlış" not in r["answer"]

def test_toolless_wrong_answer_is_unverified():
    r=make_brain("Cevap: 110", "aracsiz").answer("Urania, 12 × 7 kaç?")
    assert r["status"] == "dogrulanamadi" and r["verified"] is None
    assert r["speaker"] == DISPLAY_NAMES["mat"]

def test_chat_status_is_none_and_dil_speaker():
    r=Brain({"dil": Expert("Merhaba")}).answer("Merhaba")
    assert r["status"] is None
    assert r["speaker"] == DISPLAY_NAMES["dil"]

def test_not_yet_atlas_status_and_nyx_speaker():
    r=Brain({}).answer("Atlas, yardım et")
    assert r["status"] == "henuz_egitilmedi"
    assert r["speaker"] == DISPLAY_NAMES["brain"]
