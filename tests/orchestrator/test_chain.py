"""V5 P2.1: çok uzmanlı zincir — sıra, paralellik, çelişki→doğrulayıcı, birim hatası, Pandora, bütçe, bellek."""
import threading
import time

from nyxzos.curiosity import CuriosityQueue
from nyxzos.orchestrator import Brain, validate_message
from nyxzos.orchestrator.brain import PANDORA_NOTE
from nyxzos.orchestrator.budget import Budget
from nyxzos.orchestrator.chain import extract_formula, matches, parse_segment, split_questions, tool_evaluate

Q = "Kütlesi 5 kg olan bir cisim 10 metre yükseklikten bırakılırsa yere kaç saniyede düşer?"
Q2 = "8 metre yükseklikten bırakılan bir taş yere kaç saniyede düşer?"


class Fake:
    def __init__(self, out, log=None, name="", sleep=0.0):
        self.out, self.log, self.name, self.sleep = out, log, name, sleep
        self.calls = []

    def __call__(self, prompt, **kw):
        if self.log is not None:
            self.log.append((self.name, time.perf_counter()))
        self.calls.append(prompt)
        if self.sleep:
            time.sleep(self.sleep)
        return self.out(prompt) if callable(self.out) else self.out


def _brain(atlas, mat="Cevap: 1,428", dil="Cisim yaklaşık 1,43 saniyede düşer; kütle etkilemez.\nCevap: 1,428 s",
           log=None, **kw):
    ex = {"fizik": Fake(atlas, log, "fizik"), "mat": Fake(mat, log, "mat"), "dil": Fake(dil, log, "dil")}
    return Brain(ex, **kw), ex


def _valid(res):
    for m in res["trace"]:
        assert validate_message(m) == [], m


def test_parsing_quantities_target_formula_and_tool():
    seg = parse_segment(Q)
    assert [(q.symbol, q.value, q.dim) for q in seg.quantities] == [("m", 5.0, "mass"), ("h", 10.0, "length")]
    assert seg.target == "time" and seg.physics
    assert extract_formula("Serbest düşme: t = √(2h/g) olur.", {"m", "h"}) == ("t", "sqrt(2h/g)")
    ok = tool_evaluate("sqrt(2*h/g)", seg.quantities, "time", 9.81)
    assert ok["ok"] and abs(ok["value"] - 1.42784) < 1e-4 and ok["unit"] == "s"
    assert matches("1,43".replace(",", "."), ok["value"]) and not matches("1.5", ok["value"])
    assert split_questions("2+2 kaç? Ayrıca 3+3 kaç?") == ["2+2 kaç?", "3+3 kaç?"]


def test_chain_order_and_verified_answer_and_memory():
    log = []

    class Mem:
        def __init__(self):
            self.added = []

        def add(self, text, kind="note", source=None, meta=None):
            self.added.append((text, kind, source, meta))
            return "m1"

        def search(self, *a, **k):
            return []

    mem = Mem()
    b, ex = _brain("t = sqrt(2*h/g)\nCevap: 1,43 s", log=log, memory=mem)
    res = b.answer(Q)
    assert res["intent"] == "physics" and res["status"] == "dogrulandi" and res["story_used"]
    assert res["answer"].endswith("Cevap: 1,428 s") and res["speaker_key"] == "dil"
    steps = {s["id"]: s for s in res["chain"]["steps"]}
    assert steps["formul"]["group"] < steps["arac"]["group"] == steps["capraz"]["group"] < steps["dogrula"]["group"] \
        < steps["anlat"]["group"]
    order = [n for n, _ in log]
    assert order.index("fizik") < order.index("mat") < order.index("dil")
    assert "sqrt(2*10/9.81)" in ex["mat"].calls[0]  # Urania'ya saf sayısal ifade
    assert res["chain"]["dogrulama"]["eslesen_uzmanlar"] == ["fizik", "mat"]
    text, kind, source, meta = mem.added[0]
    assert source == "brain:zincir" and meta["status"] == "dogrulandi" and meta["guven"] == 0.95
    assert res["memory_saved"] == {"id": "m1", "status": "dogrulandi"}
    _valid(res)


def test_conflict_goes_to_verifier_and_agreement_is_not_correctness():
    # Atlas 2,0 der, Urania 1,428 → çelişki; araç karar verir, Urania doğru
    b, _ = _brain("t = sqrt(2*h/g)\nCevap: 2,0 s", dil="x")
    res = b.answer(Q)
    v = res["chain"]["dogrulama"]
    assert v["celiski"] is True and v["eslesen_uzmanlar"] == ["mat"] and v["yanlis_uzmanlar"] == ["fizik"]
    assert res["status"] == "dogrulandi" and res["value"] == "1.428" and res["answer"].startswith("Cevap: 1,428 s")
    # İki uzman AYNI yanlış sayıda anlaşır → çelişki yok ama doğrulama da yok: araç sonucu
    b, _ = _brain("t = sqrt(2*h/g)\nCevap: 2,0 s", mat="Cevap: 2,0", dil="x")
    res = b.answer(Q)
    assert res["chain"]["dogrulama"]["celiski"] is False and res["status"] == "aracla_hesaplandi"
    assert res["answer_source"] == "tool" and res["value"] == "1.428"


def test_unit_error_caught_even_if_experts_agree():
    b, _ = _brain("t = sqrt(2*h*g)\nCevap: 14 s", mat="Cevap: 14")
    res = b.answer(Q)
    assert res["status"] == "dogrulanamadi" and res["chain"]["dogrulama"]["birim"] is False
    assert "birim hatası" in res["fallback"] and res["chain"]["dogrulama"]["uzman_degerleri"] == {"fizik": "14",
                                                                                                  "mat": "14"}
    assert "14" not in res["answer"]  # doğrulanmamış (anlaşmalı) sayı kullanıcıya verilmez


def test_missing_data_asks_clarification():
    b, _ = _brain("t = d / v")
    res = b.answer("10 metre yol alan bir araç kaç saniyede varır?  serbest düşme değil")
    assert res["status"] == "dogrulanamadi"
    res = _brain("t = h / v")[0].answer(Q)
    assert res.get("clarify") is True and "v" in res["answer"] and "Verir misin" in res["answer"]


def test_unknown_falls_to_pandora():
    q = CuriosityQueue(budget_steps=10)
    b, _ = _brain("bilmiyorum", curiosity=q, tool_mode="aracsiz")  # araçsız: kütüphane yedeği yok
    res = b.answer(Q)
    assert res["answer"].endswith(PANDORA_NOTE) and res["curiosity"]["reason"] == "emin_degilim"
    assert res["status"] == "dogrulanamadi" and q.next() is not None


def test_tool_library_when_atlas_gives_no_formula():
    """27,5k bulgusu: Atlas formül üretemeyince araçlı modda standart formül kütüphanesi (aracla_hesaplandi)."""
    b, ex = _brain("Cevap: 50 W", dil="Yaklaşık 1,43 saniyede düşer.\nCevap: 1,428 s")
    res = b.answer(Q)
    ch = res["chain"]
    assert ch["formul"] == "t = sqrt(2*h/g)" and ch["formul_kaynagi"] == "arac_kutuphanesi"
    assert res["status"] == "aracla_hesaplandi" and res["answer_source"] == "tool" and res["value"] == "1.428"
    assert ch["dogrulama"]["yanlis_uzmanlar"] == ["fizik"]  # Atlas'ın 50 W'ı yanlış
    assert ch["dogrulama"]["eslesen_uzmanlar"] == [] and ch["dogrulama"]["urania_aritmetik_eslesti"]  # Urania ≠ fizik
    from nyxzos.orchestrator.chain import parse_segment, standard_formula

    cases = {
        "10 metre yükseklikten bırakılan taş yere hangi hızla çarpar, hızı kaç m/s olur?": ("v", "sqrt(2*g*h)"),
        "120 metre yolu 8 saniyede alan aracın hızı kaç m/s?": ("v", "d/t"),
        "15 m/s hızla 4 saniye giden araç kaç metre yol alır?": ("d", "v*t"),
        "37 kg kütleli bloğa 19 m/s² ivme için gereken kuvvet kaç N?": ("F", "m*a"),
        "2 kg kütleli ve 3 m/s hızla giden topun momentumu nedir?": ("p", "m*v"),
        "4 kg kütleli ve 5 m/s hızla giden cismin kinetik enerjisi kaç J?": ("E", "m*v**2/2"),
        "3 kg kütleli cisim 12 metre yüksekte; potansiyel enerjisi kaç J?": ("E", "m*g*h"),
    }
    for q, want in cases.items():
        got = standard_formula(parse_segment(q))
        assert got and got[:2] == want, (q, got)
    assert standard_formula(parse_segment("5 kg kütleli cismin rengi ne?")) is None


def test_old_physics_path_unchanged_without_formula():
    qf = "Atlas, 37 kg kütleli bir bloğa 19 m/s² ivme kazandırmak için gereken kuvvet kaç N olur?"
    b, ex = _brain("Cevap: 703 N", tool_mode="aracsiz")
    res = b.answer(qf)
    assert res["answer"] == "Cevap: 703 N [doğrulanamadı]" and res["status"] == "dogrulanamadi"
    assert ex["mat"].calls == [] and res["chain"]["formul"] is None
    arac, _ = _brain("Cevap: 703 N")  # araçlı: kütüphane F = m·a; Atlas'ın kendi sayısı eşleşti → doğrulandı
    ra = arac.answer(qf)
    assert ra["status"] == "dogrulandi" and ra["chain"]["formul_kaynagi"] == "arac_kutuphanesi"
    assert ra["chain"]["dogrulama"]["eslesen_uzmanlar"] == ["fizik"]
    off = Brain({"fizik": Fake("t = sqrt(2*h/g)\nCevap: 1,43 s")}, chain=False).answer(Q)
    assert "chain" not in off and off["status"] == "dogrulanamadi"


def test_call_budget_exceeded_degrades_gracefully():
    b, ex = _brain("t = sqrt(2*h/g)", budget_factory=lambda: Budget(max_calls=1))
    res = b.answer(Q)
    assert ex["mat"].calls == [] and ex["dil"].calls == []
    assert res["status"] == "aracla_hesaplandi" and res["answer"].startswith("Cevap: 1,428 s")
    assert res["budget"]["calls"] == 1


def test_time_budget_exceeded():
    ex = {"fizik": Fake("t = sqrt(2*h/g)", sleep=0.8), "mat": Fake("Cevap: 1,428"), "dil": Fake("x")}
    b = Brain(ex, budget_factory=lambda: Budget(max_seconds=0.2))
    t0 = time.perf_counter()
    res = b.answer(Q)
    assert time.perf_counter() - t0 < 0.6
    assert res["status"] == "dogrulanamadi" and "zaman" in res["fallback"]
    assert res["chain"]["steps"][0]["status"] == "zaman_asimi" and res["budget"]["max_seconds"] == 0.2


def test_independent_subquestions_run_in_parallel():
    active, peak, lock = [0], [0], threading.Lock()

    def slow_atlas(prompt):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        time.sleep(0.3)
        with lock:
            active[0] -= 1
        return "t = sqrt(2*h/g)"

    b = Brain({"fizik": Fake(slow_atlas), "mat": Fake("Cevap: 1,428")})
    t0 = time.perf_counter()
    res = b.answer(f"{Q} Ayrıca {Q2}")
    dt = time.perf_counter() - t0
    assert res["intent"] == "multi" and len(res["segments"]) == 2 and peak[0] == 2 and dt < 0.55
    assert res["answer"].startswith("1) Cevap: 1,428 s") and "2) Cevap: 1,277 s" in res["answer"]
    assert res["status"] == "aracla_hesaplandi"  # 2. alt soruda Urania 1,428 dedi (yanlış) → en zayıf durum
    _valid(res)


def test_chain_tool_and_urania_are_parallel():
    log = []
    b, _ = _brain("t = sqrt(2*h/g)", mat=lambda p: (time.sleep(0.2), "Cevap: 1,428")[1], log=log)
    res = b.answer(Q)
    steps = {s["id"]: s for s in res["chain"]["steps"]}
    assert steps["arac"]["end_ms"] <= steps["capraz"]["end_ms"]          # araç Urania'yı beklemedi
    assert abs(steps["arac"]["start_ms"] - steps["capraz"]["start_ms"]) < 50


def test_stream_done_equals_answer():
    b, _ = _brain("t = sqrt(2*h/g)\nCevap: 1,43 s")
    events = list(b.answer_stream(Q))
    done = events[-1]["answer"]
    assert done["status"] == "dogrulandi" and done["answer"].endswith("Cevap: 1,428 s")
    assert events[-2]["final"] is True and events[-2]["status"] == "dogrulandi"
