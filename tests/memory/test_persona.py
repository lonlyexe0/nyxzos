from nyxzos.memory.persona import PersonaStore


def test_persona_preferences_confidence_summary_and_reversible_history(tmp_path):
    with PersonaStore(tmp_path / "persona.db") as persona:
        initial = persona.get()
        assert initial["version"] == 0
        inferred = persona.update({"style": {"length": "short"}, "interests": ["fizik"],
                                   "experience_priorities": ["örnekle açıklama"]})
        assert inferred["preferences"]["confidence"]["style.length"] == 0.35
        assert inferred["preferences"]["confidence"]["interests"] == 0.35
        assert inferred["preferences"]["confidence"]["experience_priorities"] == 0.35
        explicit = persona.update({"style": {"emoji": "avoid"}, "priorities": ["doğruluk"]}, explicit=True)
        assert explicit["preferences"]["confidence"]["style.emoji"] == 0.95
        assert "yanıt uzunluğu short" in persona.summary()
        assert "fizik" in persona.summary()
        assert "deneyime bağlı öncelikler" in persona.summary()
        rolled = persona.rollback(1)
        assert rolled["version"] == 3
        assert rolled["preferences"]["style"]["length"] == "short"
        assert rolled["preferences"]["priorities"] == []
        assert [item["version"] for item in persona.history()] == [3, 2, 1, 0]


def test_persona_rejects_unknown_values_and_no_history_rollback(tmp_path):
    with PersonaStore(tmp_path / "persona.db") as persona:
        try:
            persona.update({"style": {"length": "infinite"}})
            assert False, "geçersiz stil reddedilmeli"
        except ValueError:
            pass
        try:
            persona.rollback(4)
            assert False, "gelecek sürüme geri alma reddedilmeli"
        except ValueError:
            pass
