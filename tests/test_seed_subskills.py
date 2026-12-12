"""SymPy seeds are keyed by sub-skill: every archetype declares the sub-skill(s) it fits, and a slot only gets
a seed that fits its own sub-skill (never a same-chapter archetype for a different sub-skill)."""

import pytest

from src import run_log
from src.schema import QuestionFormat, load_syllabus
from src.sympy_seeds import ARCHETYPES, archetypes_for, generate_verified_seed, seed_coverage
from src.verifier import _parse_numeric, run_sympy_code


def _skill_to_chapter() -> dict[str, str]:
    syl = load_syllabus()
    return {sk: ch.id for s in syl.strands for ch in s.chapters for sk in ch.sub_skills}


def test_every_archetype_declares_valid_sub_skills_of_its_chapter():
    s2c = _skill_to_chapter()
    for aid, arch in ARCHETYPES.items():
        assert arch.sub_skills, f"{aid} declares no sub-skill"
        for sk in arch.sub_skills:
            assert sk in s2c, f"{aid}: unknown sub-skill {sk}"
            assert s2c[sk] == arch.chapter_id, f"{aid}: {sk} is not in chapter {arch.chapter_id}"


def test_every_sub_skill_has_at_least_one_seed():
    rows = seed_coverage()
    assert len(rows) == len(_skill_to_chapter())
    missing = [r["sub_skill_id"] for r in rows if r["n_archetypes"] == 0]
    assert missing == []


@pytest.mark.parametrize("aid", sorted(ARCHETYPES))
def test_each_archetype_verifies_exactly_at_all_levels(aid):
    arch = ARCHETYPES[aid]
    others = set(ARCHETYPES) - {aid}
    for rng_seed in range(6):
        for lv in (1, 2, 3):
            s = generate_verified_seed(
                arch.chapter_id,
                seed=rng_seed,
                difficulty_level=lv,
                sub_skill_id=arch.sub_skills[0],
                exclude_archetypes=others,
            )
            assert s is not None and s.archetype_id == aid
            ok, computed = run_sympy_code(s.sympy_code)
            assert ok, f"{aid} seed={rng_seed} lv={lv}: {computed}"
            expected = _parse_numeric(s.exact_answer)
            assert expected is not None
            # The stated answer must be exact, not a rounded version of the SymPy value.
            assert abs(float(computed) - expected) <= 1e-9 * max(1.0, abs(expected)), (aid, computed, s.exact_answer)


def test_seed_matches_slot_sub_skill_only():
    for sk, ch in _skill_to_chapter().items():
        allowed = {a.archetype_id for a in archetypes_for(ch, sk)}
        for rng_seed in range(8):
            s = generate_verified_seed(ch, seed=rng_seed, sub_skill_id=sk)
            assert s is not None and s.archetype_id in allowed, (sk, s and s.archetype_id)


def test_de_moivre_slot_never_gets_conjugate_root_seed():
    # The reported wrong-answer case: a polar/De Moivre slot was given the quadratic-conjugate seed.
    for rng_seed in range(30):
        s = generate_verified_seed("complex_numbers", seed=rng_seed, sub_skill_id="polar_form_demoivre_roots")
        assert s is not None
        assert s.archetype_id in {"complex_demoivre_power", "complex_nth_roots_quadrant"}


def test_unknown_sub_skill_gets_no_seed_instead_of_a_mismatched_one():
    assert generate_verified_seed("complex_numbers", seed=1, sub_skill_id="not_a_real_skill") is None
    # Chapter-level call (no sub-skill) still works for callers that do not know the sub-skill.
    assert generate_verified_seed("complex_numbers", seed=1) is not None


def test_exclusion_rotates_within_sub_skill_then_allows_repeat():
    used: set[str] = set()
    got = []
    for i in range(3):
        s = generate_verified_seed("vectors_3d", seed=i, sub_skill_id="dot_product_angle_projection", exclude_archetypes=used)
        used.add(s.archetype_id)
        got.append(s.archetype_id)
    assert set(got[:2]) == {"vec_dot_from_norms", "vec_scalar_projection"}
    assert got[2] in {"vec_dot_from_norms", "vec_scalar_projection"}


def test_pick_seed_for_slot_uses_sub_skill_and_counts_matches():
    from src.generator import _pick_seed_for_slot

    with run_log.track_run() as stats:
        s = _pick_seed_for_slot(
            "complex_numbers", QuestionFormat.MCQ_5, sub_skill_id="polar_form_demoivre_roots", exclude_archetypes=set()
        )
        none = _pick_seed_for_slot("complex_numbers", QuestionFormat.MCQ_5, sub_skill_id="not_a_real_skill")
    assert s is not None and s.archetype_id in {"complex_demoivre_power", "complex_nth_roots_quadrant"}
    assert none is None
    counters = stats.snapshot()
    assert counters.get("seed_matched") == 1
    assert counters.get("seed_none_for_subskill") == 1


def test_seed_coverage_cli_reports_full_coverage(capsys):
    from src.pipeline import main

    assert main(["seed-coverage"]) == 0
    out = capsys.readouterr().out
    assert "51/51" in out
