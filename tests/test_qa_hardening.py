"""Regression tests for QA report fixes: foreign words, theta->0, broken cases, solution contradictions, chapter quotas, and multi-archetype seeds."""

from __future__ import annotations

from collections import Counter

from src.frequency_forecaster import allocate_blueprint_slots, predict_subskill_distribution
from src.schema import QuestionFormat, load_syllabus
from src.sympy_seeds import generate_verified_seed
from src.verifier import check_latex_and_choice_quality, run_sympy_code


def test_blocks_foreign_language_drift() -> None:
    err = check_latex_and_choice_quality(
        stem_latex="เลือกพนักงานชาย exactamente 3 คน จากทั้งหมด 7 คน",
        question_format=QuestionFormat.MCQ_5,
        choices_latex=["$10$", "$20$", "$35$", "$40$", "$50$"],
    )
    assert err is not None and "Foreign" in err


def test_blocks_theta_corrupted_to_zero() -> None:
    err1 = check_latex_and_choice_quality(
        stem_latex="กำหนดมุมแหลม 0 ที่ทำให้ $\\sin(0) = 3/5$ จงหาค่า $289\\sin(20)$",
        question_format=QuestionFormat.NUMERIC,
        choices_latex=[],
    )
    assert err1 is not None

    err2 = check_latex_and_choice_quality(
        stem_latex="กำหนดสามเหลี่ยมมุมฉากที่มีมุมหนึ่งทำให้ $\\tan(0) = 3/4$",
        question_format=QuestionFormat.NUMERIC,
        choices_latex=[],
    )
    assert err2 is not None


def test_blocks_broken_cases_and_bare_if_in_math() -> None:
    err1 = check_latex_and_choice_quality(
        stem_latex=r"กำหนด $\bigvee f(x)=$ \begin{cases} 2x+1 & x<1 \\ x^2+k & x\ge 1 \end{cases} \]",
        question_format=QuestionFormat.NUMERIC,
        choices_latex=[],
    )
    assert err1 is not None

    err2 = check_latex_and_choice_quality(
        stem_latex=r"กำหนด $f(x) = x^2 if a > 0$",
        question_format=QuestionFormat.NUMERIC,
        choices_latex=[],
    )
    assert err2 is not None and "if" in err2.lower()


def test_blocks_solution_self_contradiction() -> None:
    sol = (
        "ขั้นที่ 3: แทน x = 1 จะได้ 1 + a + b + c = -5\n"
        "ขั้นที่ 4: ย้ายข้างจะได้ a + b + c = -6\n"
        "ขั้นที่ 5: ดังนั้น a + b + c = -5 ตรงกับตัวเลือกที่ 3"
    )
    err = check_latex_and_choice_quality(
        stem_latex="กำหนด $p(x) = x^3 + ax^2 + bx + c$ โดย $p(1) = -5$ จงหา $a+b+c$",
        question_format=QuestionFormat.MCQ_5,
        choices_latex=["$-12$", "$-8$", "$-5$", "$2$", "$7$"],
        solution_steps_th=sol,
    )
    assert err is not None and "contradiction" in err.lower()


def test_all_16_chapters_guaranteed_and_capped() -> None:
    syllabus = load_syllabus()
    all_chapters = {ch.id for s in syllabus.strands for ch in s.chapters}
    # Extreme skewed probs (functions & expo_log super high, logic near zero)
    probs = {sk: 0.001 for sk in syllabus.valid_sub_skill_ids()}
    for s in syllabus.strands:
        for ch in s.chapters:
            if ch.id in ("functions", "expo_log"):
                for sk in ch.sub_skills:
                    probs[sk] = 0.25
    slots = allocate_blueprint_slots(probs)
    assert len(slots) == 30
    ch_counts = Counter(sl.chapter_id for sl in slots)
    assert set(ch_counts.keys()) == all_chapters, f"Missing chapters: {all_chapters - set(ch_counts.keys())}"
    assert ch_counts["logic"] >= 1
    for ch_id, cnt in ch_counts.items():
        if ch_id != "calculus":
            assert cnt <= 3, f"Chapter {ch_id} exceeded cap of 3: {cnt}"


def test_multi_archetype_seeds_avoid_duplicates_and_verify_sympy() -> None:
    for ch_id in ("real_numbers", "functions", "matrices", "prob_distributions"):
        used: set[str] = set()
        s1 = generate_verified_seed(ch_id, seed=101, exclude_archetypes=used)
        assert s1 is not None and s1.archetype_id
        used.add(s1.archetype_id)
        s2 = generate_verified_seed(ch_id, seed=102, exclude_archetypes=used)
        assert s2 is not None and s2.archetype_id
        assert s1.archetype_id != s2.archetype_id, f"{ch_id} repeated archetype {s1.archetype_id}"
        for s in (s1, s2):
            ok, out = run_sympy_code(s.sympy_code)
            assert ok, f"Seed {s.archetype_id} failed SymPy: {out}"
