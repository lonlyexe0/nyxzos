"""LLM'siz Türkçe SFT sohbet üreticisi testleri."""
import json

from nyxzos.data.sft import validate_conversation
from nyxzos.data.sft_synth import (
    assign_family_splits,
    check_generated_suffixes,
    check_vowel_harmony,
    dative,
    generate_conversations,
    locative,
    main,
    question_answer_is_consistent,
    unique_sentence_ratio,
    with_li,
    write_jsonl,
)


def test_generated_records_are_valid_multiturn_programmatic_sft():
    records = generate_conversations(120, seed=7)
    assert len(records) == 120
    for record in records:
        validate_conversation(record["messages"])
        assert record["origin"] == record["meta"]["origin"] == "programatik"
        assert record["family_id"] == record["meta"]["family_id"]
        assert record["split"] == record["meta"]["split"] in {"train", "val", "test"}
        assert 2 <= len(record["messages"]) // 2 <= 6


def test_turkish_suffix_helpers_follow_vowel_and_consonant_harmony():
    assert locative("ev") == "evde"
    assert locative("okul") == "okulda"
    assert locative("kitap") == "kitapta"
    assert locative("Ankara", proper=True) == "Ankara'da"
    assert locative("İzmir", proper=True) == "İzmir'de"
    assert dative("ev") == "eve"
    assert dative("okul") == "okula"
    assert dative("Ankara", proper=True) == "Ankara'ya"
    assert with_li("Ankara") == "Ankaralı"
    assert with_li("İzmir") == "İzmirli"
    assert with_li("İstanbul") == "İstanbullu"
    assert not check_vowel_harmony("Ankara", "Ankara'de", "locative", proper=True)
    assert not check_vowel_harmony("İzmir", "İzmir'da", "locative", proper=True)


def test_sentence_diversity_and_family_split_determinism(tmp_path):
    records = generate_conversations(300, seed=42)
    utterances = [message["content"] for record in records for message in record["messages"]]
    assert len(set(utterances)) / len(utterances) > 0.10

    family_ids = [record["family_id"] for record in records]
    splits = assign_family_splits(family_ids, seed=42)
    assert splits == assign_family_splits(family_ids, seed=42)
    actual = {}
    for record in records:
        actual.setdefault(record["family_id"], set()).add(record["split"])
    assert all(len(values) == 1 for values in actual.values())
    assert {record["family_id"]: record["split"] for record in records} == splits

    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    write_jsonl(records, first)
    write_jsonl(generate_conversations(300, seed=42), second)
    assert first.read_bytes() == second.read_bytes()
    assert json.loads(first.read_text(encoding="utf-8").splitlines()[0])["origin"] == "programatik"


def test_seed_changes_generated_data_but_keeps_family_boundaries():
    left = generate_conversations(100, seed=11)
    right = generate_conversations(100, seed=12)
    assert left != right
    for rows in (left, right):
        by_family = {}
        for row in rows:
            by_family.setdefault(row["family_id"], set()).add(row["split"])
        assert all(len(splits) == 1 for splits in by_family.values())


def test_cli_writes_requested_jsonl(tmp_path, capsys):
    output = tmp_path / "generated" / "chat.jsonl"
    assert main(["--n", "12", "--seed", "3", "--out", str(output)]) == 0
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 12
    assert json.loads(capsys.readouterr().out)["origin"] == "programatik"
    assert len({row["family_id"] for row in rows}) > 1


def test_5000_dialogues_cover_topics_track_name_and_exceed_diversity_target():
    records = generate_conversations(5_000, seed=42)
    required_topics = {
        "spor", "muzik", "kitap", "seyahat", "teknoloji", "aile", "hayvan",
        "mevsim", "sehir", "hava", "yemek", "okul", "is", "hobi", "yol_tarifi",
    }
    assert required_topics.issubset({record["topic"] for record in records})
    assert unique_sentence_ratio(records) >= 0.70
    assert check_generated_suffixes(records)

    for record in records:
        validate_conversation(record["messages"])
        assert question_answer_is_consistent(record)
        intro = record["messages"][0]["content"]
        person = intro.removeprefix("Ben ").split(";", 1)[0]
        assert person in record["messages"][2]["content"]
        assert person in record["messages"][3]["content"]
        assert all(check_vowel_harmony(item["stem"], item["form"], item["suffix"],
                                       proper=item["proper"] == "true")
                   for item in record["suffix_audit"])


def test_factual_topic_answers_match_the_question_family():
    from random import Random
    from nyxzos.data.sft_synth import EXPERTS, SCENARIOS

    for family_id, topic, builder in SCENARIOS:
        question, answer = builder(Random(31))
        assert question.strip() and answer.strip()
        if family_id.startswith("uzman-"):
            expert = next(name for name in EXPERTS if family_id == f"uzman-{name.lower()}")
            assert question == f"{expert} kimdir?"
            assert answer.startswith(expert + ", ")
        elif family_id.startswith("spor-"):
            assert family_id.removeprefix("spor-") in answer.lower()
        elif family_id.startswith("muzik-"):
            assert family_id.removeprefix("muzik-") in answer.lower()
        elif family_id.startswith("hayvan-"):
            assert family_id.removeprefix("hayvan-") in answer.lower()
        elif family_id == "sehir-00":
            city = question.removesuffix(" hangi ülkededir?")
            assert city in answer and "Türkiye'de bulunan bir il" in answer
