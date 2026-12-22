from nyxzos.memory import MemoryStore


def test_research_lookup_requires_namespace_source_confidence_and_verification():
    with MemoryStore(":memory:") as memory:
        good = memory.add("Suyun kaynama sıcaklığı deniz seviyesinde 100 C", kind="research",
                          namespace="research", source="https://example.test/water", confidence=0.92,
                          verification_status="dogrulandi", subject_key="water-good",
                          meta={"research_id": "RSH-good"})
        memory.add("Suyun kaynama sıcaklığı 90 C", kind="research", namespace="research",
                   source="https://example.test/weak", confidence=0.69,
                   verification_status="dogrulandi", subject_key="water-low", meta={"research_id": "RSH-low"})
        memory.add("Suyun kaynama sıcaklığı 101 C", kind="research", namespace="research",
                   source="https://example.test/unverified", confidence=0.99,
                   verification_status="dogrulanmadi", subject_key="water-unverified",
                   meta={"research_id": "RSH-unverified"})
        memory.add("Suyun kaynama sıcaklığı 99 C", kind="research", namespace="research",
                   source="RSH-nosource", confidence=0.99, verification_status="dogrulandi",
                   subject_key="water-no-source", meta={"research_id": "RSH-nosource"})
        memory.add("Suyun kaynama sıcaklığı deniz seviyesinde 100 C", kind="research",
                   source="https://example.test/user", confidence=0.99, verification_status="dogrulandi",
                   meta={"research_id": "RSH-user"})

        result = memory.research_lookup("suyun kaynama sıcaklığı", k=2)
        assert result["conflict"] is False
        assert [row["id"] for row in result["records"]] == [good]
        assert result["records"][0]["research_id"] == "RSH-good"
        assert result["records"][0]["source"] == "https://example.test/water"


def test_research_lookup_returns_both_conflicting_sourced_journal_records():
    with MemoryStore(":memory:") as memory:
        first = memory.add("Atlas deneyinde cismin hızı 10 m/s", kind="research", namespace="research",
                           source="https://example.test/a", confidence=0.95,
                           verification_status="dogrulandi", subject_key="atlas deney hızı",
                           meta={"research_id": "RSH-a"})
        second = memory.add("Atlas deneyinde cismin hızı 14 m/s", kind="research", namespace="research",
                            source="https://example.test/b", confidence=0.9,
                            verification_status="yanlis", subject_key="atlas deney hızı",
                            meta={"research_id": "RSH-b"})
        result = memory.research_lookup("Atlas deneyinde cismin hızı", k=1)
        assert result["conflict"] is True
        records = {row["id"]: row for row in result["records"]}
        assert set(records) == {first, second}
        assert all(row["verification_status"] == "celiskili" for row in records.values())
        assert {row["research_id"] for row in records.values()} == {"RSH-a", "RSH-b"}
        assert {row["source"] for row in records.values()} == {"https://example.test/a", "https://example.test/b"}
