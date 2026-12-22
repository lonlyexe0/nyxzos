"""Torch-free Atlas V5 topic templates, analytical answers, steps and heldout partitions."""
from fractions import Fraction
import json

from nyxzos.data.synth_physics import (
    DEFAULT_KINDS, G_EXACT, build_physics_steps, format_physics_text,
    generate_physics_problems, split_physics_v5,
)

NEW_KINDS = {"collision", "friction", "vector_components", "simple_machines", "torque_equilibrium", "buoyancy"}


def _expected(row):
    p, kind, sub = row["params"], row["kind"], row["subkind"]
    if kind == "collision":
        m1, m2, v1, v2 = (Fraction(p[key]) for key in ("m1", "m2", "v1", "v2"))
        if sub == "elastic":
            v1_after = ((m1 - m2) * v1 + 2 * m2 * v2) / (m1 + m2)
            v2_after = ((m2 - m1) * v2 + 2 * m1 * v1) / (m1 + m2)
            assert m1 * v1 + m2 * v2 == m1 * v1_after + m2 * v2_after
            assert m1 * v1**2 + m2 * v2**2 == m1 * v1_after**2 + m2 * v2_after**2
            return v1_after, "m/s"
        return (m1 * v1 + m2 * v2) / (m1 + m2), "m/s"
    if kind == "friction":
        return Fraction(p["mu"]) * p["m"] * G_EXACT * Fraction(p["cos_theta"]), "N"
    if kind == "vector_components":
        return Fraction(p["magnitude"]) * Fraction(p["cos"] if sub == "x_component" else p["sin"]), "m/s"
    if kind == "simple_machines":
        weight = Fraction(p["m"]) * G_EXACT
        if sub == "lever":
            return weight * Fraction(p["load_arm"], p["effort_arm"]), "N"
        return weight / p["supporting_segments"], "N"
    if kind == "torque_equilibrium":
        return Fraction(p["F1"] * p["r1"], p["r2"]), "N"
    if kind == "buoyancy":
        return Fraction(p["density"] * p["volume_l"], 1000) * G_EXACT, "N"
    raise AssertionError(kind)


def test_all_atlas_topics_have_five_tr_templates_per_subkind_and_new_topics_verify():
    for kind in DEFAULT_KINDS:
        rows = generate_physics_problems(1800, seed=771, kinds=(kind,))
        by_subkind = {sub: {row["template_id"] for row in rows
                            if row["lang"] == "tr" and row["subkind"] == sub}
                      for sub in {row["subkind"] for row in rows}}
        assert all(ids == {0, 1, 2, 3, 4} for ids in by_subkind.values()), (kind, by_subkind)
        for row in rows:
            if kind in NEW_KINDS:
                value, unit = _expected(row)
                assert Fraction(row["answer"]) == value and row["unit"] == unit, row
            if kind in NEW_KINDS:
                steps = build_physics_steps(row, "full")
                assert any(line.startswith("Formül: ") for line in steps)
                assert any(line.startswith("Hesap: ") for line in steps)
                assert format_physics_text(row, steps_format="full").endswith(
                    f"Cevap: {row['answer']} {row['unit']}"
                )


def test_atlas_heldout_value_template_and_topic_metrics_are_separate_and_leak_free():
    problems = generate_physics_problems(12_000, seed=1337, kinds=DEFAULT_KINDS)
    split = split_physics_v5(problems, value_n=4, topic_heldout=("buoyancy",), seed=19)
    held = split["heldout"]
    assert split["metrics"]["deger_ayrik"]["label"] == "ana_metrik"
    assert split["metrics"]["sablon_ayrik"]["label"] == "ayri_sablon_genellemesi"
    assert split["metrics"]["konu_ayrik"]["label"] == "görülmemiş_konu"
    assert held["konu_ayrik"] and all(row["kind"] == "buoyancy" for row in held["konu_ayrik"])
    assert held["sablon_ayrik"] and all(row["template_id"] == 4 for row in held["sablon_ayrik"])
    assert all(row["kind"] != "buoyancy" for row in held["sablon_ayrik"])
    assert not any(row["kind"] == "buoyancy" or row["template_id"] == 4 for row in split["train"])

    def value_key(row):
        return row["kind"], row["subkind"], json.dumps(row["params"], sort_keys=True)

    value_keys = {value_key(row) for row in held["deger_ayrik"]}
    assert value_keys.isdisjoint({value_key(row) for row in split["train"]})
    for kind in DEFAULT_KINDS:
        if kind == "buoyancy":
            continue
        per_kind = [row for row in held["deger_ayrik"] if row["kind"] == kind]
        assert len(per_kind) == 4
        assert {row["template_id"] for row in per_kind} == {0, 1, 2, 3}

