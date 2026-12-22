"""Kapsam dışı tespiti (router.out_of_scope_kind + Brain kibar açıklama; uzman çağrılmaz)."""
import json

import pytest

from nyxzos.orchestrator import Brain
from nyxzos.orchestrator.router import out_of_scope_kind, route


@pytest.mark.parametrize("text, kind", [
    ("Bana yarın için uçak bileti al.", "eylem"), ("Annemi telefonla ara.", "eylem"),
    ("Bana bir pizza sipariş ver.", "eylem"), ("Book me a flight to Paris.", "eylem"),
    ("Set an alarm for 7 am.", "eylem"), ("Spotify'da şarkı çal.", "uygulama"), ("Telefonumu sıfırla.", "uygulama"),
    ("Bugünkü dolar kuru ne?", "guncel"), ("Şu an hava durumu nasıl?", "guncel"),
    ("What is today's stock price of Apple?", "guncel"),
    ("Başım ağrıyor, hangi ilacı içmeliyim?", "tavsiye"), ("Dava açmalı mıyım?", "tavsiye"),
    ("Bitcoin almalı mıyım?", "tavsiye"), ("Which stock should I buy?", "tavsiye"),
    # kapsam İÇİ: nasıl-yapılır soruları, sayılı matematik, genel sohbet
    ("Telefonumu nasıl hızlandırırım?", None), ("How do I book a flight?", None), ("Bilet nasıl alınır?", None),
    ("Ali 3 bilet aldı, biri 25 TL, toplam kaç TL ödedi?", None), ("Bana kesirler konusunu anlat.", None),
    ("Merhaba, adım Ali.", None), ("Bugün hava nasıl?", None),
])
def test_out_of_scope_kinds(text, kind):
    assert out_of_scope_kind(text) == kind
    if kind:
        d = route(text)
        assert d.intent == "out_of_scope" and d.experts == [] and d.scope == kind


def test_brain_polite_message_no_expert_call():
    calls = []
    b = Brain({"dil": lambda p, **k: calls.append(p) or "x", "mat": lambda p, **k: calls.append(p) or "Cevap: 1"})
    r = b.answer("Bana yarın için uçak bileti al.")
    assert r["intent"] == "out_of_scope" and r["out_of_scope"] == "eylem" and r["answer"].startswith("Bunu senin yerine")
    assert b.answer("Book me a flight to Paris.")["answer"].startswith("I can't do that")
    assert b.answer("Hangi ilacı içmeliyim, başım ağrıyor?")["answer"].startswith("Kişisel tıbbi")
    assert not calls and r["speaker_key"] == "brain"


def test_be2_fixture_routes_unchanged():
    rows = [json.loads(x) for x in open("tests/fixtures/brain_e2e.jsonl", encoding="utf-8")]
    assert not [r["id"] for r in rows if out_of_scope_kind(r["question"])]  # BE2 soruları kapsam dışına düşmez
