"""Question diversity (2026-12-13): wider seed number ranges, more archetypes for high-weight sub-skills,
cross-run seed memory, weighted sub-skill sampling for mock tests, and non-repeating contexts/styles."""

import json
import random
from pathlib import Path

from src.diversity import PHRASING_STYLES, REAL_WORLD_CONTEXTS, sample_diversity_directive
from src.frequency_forecaster import allocate_blueprint_slots
from src.schema import load_syllabus
from src.seed_memory import SeedUsageMemory, params_fingerprint
from src.sympy_seeds import ARCHETYPES, archetypes_for, generate_verified_seed

BLUEPRINT = Path(__file__).resolve().parent.parent / "data" / "reports" / "topic_blueprint_2570.json"


def _probs() -> dict[str, float]:
    return json.loads(BLUEPRINT.read_text(encoding="utf-8"))["subskill_probs"]


def test_every_archetype_has_a_wide_number_space():
    for aid, arch in ARCHETYPES.items():
        distinct = {arch.build(random.Random(i)).params_description_th for i in range(600)}
        assert len(distinct) >= 15, f"{aid} only yields {len(distinct)} distinct number sets"


def test_top_weight_sub_skills_have_several_archetypes():
    probs = _probs()
    s2c = {sk: ch.id for s in load_syllabus().strands for ch in s.chapters for sk in ch.sub_skills}
    top = sorted(probs, key=probs.get, reverse=True)[:18]
    thin = [sk for sk in top if len(archetypes_for(s2c[sk], sk)) < 2]
    assert thin == [], f"high-weight sub-skills with a single archetype: {thin}"


def test_memory_rotates_archetypes_across_runs(tmp_path):
    mem = SeedUsageMemory(path=tmp_path / "m.json")
    got = [
        generate_verified_seed("matrices", seed=i, sub_skill_id="determinant_inverse_adjoint", memory=mem).archetype_id
        for i in range(3)
    ]
    assert len(set(got)) == 3  # three archetypes fit this sub-skill: each used once before any repeats
    # A fresh process reloads the same memory from disk and continues the rotation.
    mem2 = SeedUsageMemory(path=tmp_path / "m.json")
    assert mem2.stats()["uses"] == 3
    nxt = generate_verified_seed("matrices", seed=99, sub_skill_id="determinant_inverse_adjoint", memory=mem2)
    assert nxt.archetype_id == got[0]


def test_memory_avoids_reusing_a_number_set(tmp_path):
    mem = SeedUsageMemory(path=tmp_path / "m.json")
    others = set(ARCHETYPES) - {"prob_two_red_balls"}
    fps = []
    # Same 3 RNG seeds over and over (like an app restart repeating the same random stream): without memory
    # this would repeat number sets; with memory each call finds one not used yet.
    for i in range(18):
        s = generate_verified_seed(
            "probability", seed=i % 3, sub_skill_id="classical_probability_sample_space",
            exclude_archetypes=others, memory=mem,
        )
        fps.append(params_fingerprint(s.archetype_id, s.params_description_th))
    assert len(set(fps)) == len(fps)


def test_memory_can_be_disabled(monkeypatch):
    monkeypatch.setenv("SEED_MEMORY", "0")
    assert SeedUsageMemory.enabled() is False
    monkeypatch.setenv("SEED_MEMORY", "1")
    assert SeedUsageMemory.enabled() is True


def test_weighted_subskill_sampling_respects_bounds_and_varies():
    probs = _probs()
    syl = load_syllabus()
    fixed = allocate_blueprint_slots(probs)
    assert [s.sub_skill_id for s in fixed] == [s.sub_skill_id for s in allocate_blueprint_slots(probs)]
    seen = set()
    for i in range(30):
        slots = allocate_blueprint_slots(probs, rng=random.Random(i))
        assert len(slots) == 30
        assert sum(1 for s in slots if s.question_format.value == "numeric") == 5
        counts = {}
        for s in slots:
            counts[s.strand_id] = counts.get(s.strand_id, 0) + 1
        for strand in syl.strands:
            assert strand.min_questions <= counts.get(strand.id, 0) <= strand.max_questions
        seen |= {s.sub_skill_id for s in slots}
    assert len(seen) > 30


def test_mock_test_sampling_can_be_switched_off(monkeypatch):
    from src.generator import build_slots_for_mode

    probs = _probs()
    monkeypatch.setenv("MOCK_SAMPLE_SUBSKILLS", "0")
    a = [s.sub_skill_id for s in build_slots_for_mode("mock_test", probs, seed=1)]
    b = [s.sub_skill_id for s in build_slots_for_mode("mock_test", probs, seed=2)]
    assert a == b == [s.sub_skill_id for s in allocate_blueprint_slots(probs)]


def test_contexts_and_styles_do_not_repeat_within_an_exam():
    used: set[str] = set()
    hints = [sample_diversity_directive("calculus", used_archetypes=used, seeded=True)[1] for _ in range(6)]
    styles = [next(st for st in PHRASING_STYLES if st in h) for h in hints]
    contexts = [next(c for c in REAL_WORLD_CONTEXTS if c in h) for h in hints]
    assert len(set(styles)) == 6 and len(set(contexts)) == 6


def test_seeded_slot_gets_no_structural_archetype_hint():
    arch_id, hint = sample_diversity_directive("functions", used_archetypes=set(), seeded=True)
    assert arch_id == ""
    assert "แนวโครงสร้างโจทย์" not in hint
    arch_id, hint = sample_diversity_directive("functions", used_archetypes=set(), seeded=False)
    assert arch_id and "แนวโครงสร้างโจทย์" in hint


def test_diversity_report_cli_shows_fewer_repeats(capsys):
    from src.diversity_report import diversity_report

    rep = diversity_report(_probs(), n_exams=4, seed=7)
    assert rep["current_default"]["same_shape_as_previous_exam_pct"] < rep["fixed_subskills_no_memory"]["same_shape_as_previous_exam_pct"]
    from src.pipeline import main

    assert main(["diversity-report", "--exams", "3"]) == 0
    assert "same_shape_as_previous_exam_pct" in capsys.readouterr().out
