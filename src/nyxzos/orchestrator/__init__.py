"""Görev: mimari (claude) — ana beyin v0: kural tabanlı yönlendirici + doğrulayıcı (MODULE_COMMUNICATION.md). Arayüz:
    from nyxzos.orchestrator import Brain, route, Message
    route(text: str) -> RouteDecision(experts: list[str], reason: str)   # "dil", "mat" veya ikisi sırayla; parametresiz
    Message: nyx-expert/0.1 JSON şeması (protocol.py), validate_message(dict) -> list[str] (hata listesi)
    Brain(experts: dict[str, Callable[[str], str]], verifier=nyxzos.eval.math_verify.verify).answer(text) -> dict
        # {"answer": str, "route": [...], "verified": bool|None, "trace": [Message...]}; uzman çağrısı sayısı bütçe ile sınırlı (budget.py)
    Uzmanlar test için sahte callable olabilir; gerçek uzman = cli.common ile yüklenen model + generate.
"""
