from __future__ import annotations

import json

from nyxzos.world.protocol import check
from nyxzos.world.scenarios import FAMILIES, generate_scenarios


def test_seeded_world_suite_has_300_protocol_valid_seen_and_unseen_scenes():
    first = generate_scenarios(300, 2026)
    second = generate_scenarios(300, 2026)
    assert len(first) == 300
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)
    assert {scene["family"] for scene in first} == set(FAMILIES)
    assert {scene["condition_split"] for scene in first} == {"gorulmus", "gorulmemis"}
    for scene in first:
        check(scene["observation"])
        assert scene["action"]["target"] in {obj["id"] for obj in scene["observation"]["objects"]}
        assert scene["reference"]["event"] in {"duser", "dusmez"}
        assert len(scene["reference"]["final_position_m"]) == 2
        if scene["condition_split"] == "gorulmemis":
            assert (scene["condition"]["mass_kg"] > 5.0 or scene["condition"]["friction"] > 0.5)


def test_scenario_count_below_minimum_is_rejected():
    try:
        generate_scenarios(299)
    except ValueError as exc:
        assert "300" in str(exc)
    else:
        raise AssertionError("300'den küçük set kabul edilmemeli")
