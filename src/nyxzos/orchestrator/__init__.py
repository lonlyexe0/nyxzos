"""Görev: mimari (claude) — ana beyin v0: kural tabanlı yönlendirici + doğrulayıcı (MODULE_COMMUNICATION.md). Arayüz:
    from nyxzos.orchestrator import Brain, route, Message
    route(text: str) -> RouteDecision(experts: list[str], reason: str)   # "dil", "mat" veya ikisi sırayla; parametresiz
    Message: nyx-expert/0.1 JSON şeması (protocol.py), validate_message(dict) -> list[str] (hata listesi)
    Brain(experts: dict[str, Callable[[str], str]], verifier=nyxzos.eval.math_verify.verify).answer(text) -> dict
        # {"answer": str, "route": [...], "verified": bool|None, "trace": [Message...]}; uzman çağrısı sayısı bütçe ile sınırlı (budget.py)
    Uzmanlar test için sahte callable olabilir; gerçek uzman = cli.common ile yüklenen model + generate.

    Gerçek token akışı (ui/server.py bunu bağlar):
    for ev in Brain(...).answer_stream(text):          # olay sözlükleri, sırayla
        {"type": "meta", "final": False, "route", "intent", "addressed", "speaker", "speaker_key", "status": "running"}
        {"type": "meta", "final": False, "expert", "speaker", "call": "main"|"correction"}   # her uzman çağrısı
        {"type": "token", "text": str, "expert"}       # artımlı metin; yarım UTF-8 karakter asla gelmez
        {"type": "replace", "text": str, "reason"}     # ekrandaki metni bununla DEĞİŞTİR ("" = temizle):
                                                       #  yeni uzman çağrısı başladı veya son cevap akandan farklı
                                                       #  (doğrulama → araç sonucu, şablon, '[doğrulanamadı]' notu)
        {"type": "meta", "final": True, "status": "dogrulandi"|"aracla_hesaplandi"|"dogrulanamadi"|"henuz_egitilmedi"|None,
         "verified", "speaker", "speaker_key", "answer_source", "unverified"}   # Brain.answer ile aynı (tek kaynak)
        {"type": "done", "answer": dict}               # Brain.answer(text) ile aynı sözlük
    Akışlı uzman: callable + `.stream(prompt, max_new_tokens=None)` → str parçaları. Hazır yapıcı:
        from nyxzos.orchestrator.streaming import model_expert, safe_text_deltas, StreamingExpert
        model_expert(loaded.model, loaded.tokenizer, device=..., max_new_tokens=64, temperature=0.0,
                     stop_ids=(END_TURN_ID, EOS_ID))   # generate_stream + güvenli UTF-8 çözme
    `.stream` olmayan uzmanlar tek "token" olayıyla çalışır (geri uyum).

    Çok uzmanlı zincir (V5 P2.1, chain.py; Brain(chain=True) varsayılan): fizikte Atlas formül verirse
    Atlas → (araç SymPy ‖ Urania) → doğrulayıcı (birim/boyut + sayı karşılaştırma, çelişki → araç) → Kalliope →
    bellek; res["chain"] = {quantities, target, formul, dogrulama, steps[{id, kind, expert, group, status,
    start_ms, end_ms}]}. Birden çok bağımsız sayısal alt soru → intent "multi", paralel, res["segments"].
    Budget(max_seconds=...) zaman bütçesi. İz (trace) biçimi değişmedi (yalnız fizik/kod uzman adları geçerli).

    Öğrenilmiş yönlendirici (E-MIM-21, deney kodu; varsayılan KAPALI):
    Brain(experts, router="rules"|"learned", learned_router=LearnedRouter | model_dizini)
    python -m nyxzos.orchestrator.learned_router fit|eval --data etiketli.jsonl ...   (bkz. learned_router.py)
"""
from nyxzos.orchestrator.brain import Brain  # noqa: E402,F401
from nyxzos.orchestrator.protocol import Message, validate_message  # noqa: E402,F401
from nyxzos.orchestrator.router import RouteDecision, route  # noqa: E402,F401
from nyxzos.orchestrator.budget import Budget, BudgetExceeded  # noqa: E402,F401
from nyxzos.orchestrator.streaming import StreamingExpert, model_expert, safe_text_deltas  # noqa: E402,F401
