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


def test_persistent_ratings_store_and_summary(tmp_path) -> None:
    from src.ratings import get_rating_summary, load_effective_ratings, ratings_to_jsonl_bytes, record_rating

    rpath = tmp_path / "ratings.jsonl"
    res1 = record_rating(
        stars=4,
        mode="mock_test",
        difficulty_level=1,
        job_id="job_a",
        question_count=30,
        item_label="MOCK-TEST (30 ข้อ) • Level 1",
        ratings_path=rpath,
    )
    assert res1["ok"] is True
    assert res1["summary"]["count"] == 1
    assert res1["summary"]["average"] == 4.0

    # Updating star for same job_id keeps latest without double-counting
    res2 = record_rating(
        stars=5,
        mode="mock_test",
        difficulty_level=1,
        job_id="job_a",
        question_count=30,
        item_label="MOCK-TEST (30 ข้อ) • Level 1",
        ratings_path=rpath,
    )
    assert res2["summary"]["count"] == 1
    assert res2["summary"]["total_events"] == 2
    assert res2["summary"]["average"] == 5.0

    # Second distinct job (single question with item_label & stem_preview)
    record_rating(
        stars=3,
        mode="question",
        difficulty_level=2,
        job_id="job_b",
        question_count=1,
        item_label="ข้อเดี่ยว • แคลคูลัสเบื้องต้น (calc_derivative)",
        stem_preview="กำหนด f(x) = x^3 - 3x",
        ratings_path=rpath,
    )
    summ = get_rating_summary(ratings_path=rpath)
    assert summ["count"] == 2
    assert summ["average"] == 4.0
    assert summ["distribution"]["5"] == 1
    assert summ["distribution"]["3"] == 1
    assert "mock_test" in summ["by_mode"] and "question" in summ["by_mode"]
    assert summ["by_level"]["1"]["average"] == 5.0
    assert summ["by_level"]["2"]["average"] == 3.0

    eff = load_effective_ratings(ratings_path=rpath)
    assert len(eff) == 2
    assert eff[0]["job_id"] == "job_b"
    assert eff[0]["item_label"].startswith("ข้อเดี่ยว")
    assert "f(x)" in eff[0]["stem_preview"]
    assert len(ratings_to_jsonl_bytes(ratings_path=rpath)) > 0


def test_normalizes_bracket_and_paren_latex_delimiters_for_streamlit() -> None:
    from src.pdf_renderer import _auto_wrap_bare_latex
    from src.verifier import sanitize_latex_text

    raw = r"กำหนดให้ $x$ เป็นจำนวนจริงที่สอดคล้องสมการ \[ \log_{2}(x - 3) + \log_{2}(x - 9) = 4 \] จงหาค่า $x$ เมื่อ \( x > 9 \)"
    wrapped = _auto_wrap_bare_latex(raw)
    assert r"\[" not in wrapped and r"\]" not in wrapped
    assert r"\(" not in wrapped and r"\)" not in wrapped
    assert r"$\log_{2}(x - 3) + \log_{2}(x - 9) = 4$" in wrapped
    assert r"$x > 9$" in wrapped

    san = sanitize_latex_text(raw)
    assert r"\[" not in san and r"\]" not in san



def test_sanitizes_textquotedbl_escaped_eq_denom1_and_thai_typo() -> None:
    from src.pdf_renderer import _auto_wrap_bare_latex, _escape_keep_latex
    from src.verifier import sanitize_latex_text

    # Regression: \textquotedbl must not corrupt \textquotedblleft into '"left'
    assert sanitize_latex_text(r"มีค่าความจริงเป็น \textquotedblleft จริง\textquotedblright") == "มีค่าความจริงเป็น “จริง”"
    assert sanitize_latex_text('มีค่าความจริงเป็น "left จริง"right ทั้งหมด') == "มีค่าความจริงเป็น “จริง” ทั้งหมด"
    # Regression: B(n \= 40), \frac{493}{1}, and Thai typo 'มุมแลาด'
    assert sanitize_latex_text(r"ทวินาม $B(n \= 40, p = \frac{1}{4})$") == r"ทวินาม $B(n = 40, p = \frac{1}{4})$"
    assert sanitize_latex_text(r"$\frac{493}{1}$") == "$493$"
    assert sanitize_latex_text("กำหนดมุมแลาด $\\theta$") == "กำหนดมุมแหลม $\\theta$"
    # PDF renderer upgrades choice fractions to \dfrac and simplifies denom-1
    assert _auto_wrap_bare_latex(r"\frac{7}{9}", is_choice=True) == r"$\dfrac{7}{9}$"
    assert _escape_keep_latex(r"\frac{493}{1}", is_choice=True) == "493"


def test_blocks_missing_comma_item_and_duplicate_sub_labels() -> None:
    err_comma = check_latex_and_choice_quality(
        stem_latex="ข้อมูล 5 จำนวนคือ 6, 11, , 18, 20 จงหาค่า $x$",
        question_format=QuestionFormat.NUMERIC,
        choices_latex=[],
    )
    assert err_comma is not None and "commas" in err_comma.lower()

    err_dup = check_latex_and_choice_quality(
        stem_latex="พิจารณา:\n(ก) $p$\n(ข) $q$\n(ค) $r$\n(ค) $r$\n(ง) $s$",
        question_format=QuestionFormat.NUMERIC,
        choices_latex=[],
    )
    assert err_dup is not None and "(ค)" in err_dup

    err_left = check_latex_and_choice_quality(
        stem_latex='จำนวนข้อความที่เป็น "left จริง"right มีกี่ข้อ',
        question_format=QuestionFormat.NUMERIC,
        choices_latex=[],
    )
    assert err_left is not None


