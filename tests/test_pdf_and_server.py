"""Tests for QUESTION/MINI-TEST/MOCK-TEST slot builders, A-Level 61 PDF renderer, and FastAPI endpoints."""

from pathlib import Path

from src.generator import build_slots_for_mode
from src.llm_router import (
    build_openai_payload,
    clear_cooldowns,
    is_model_in_cooldown,
    mark_model_cooldown,
    recommend_batch_size,
    recommend_workers,
)
from src.frequency_forecaster import predict_subskill_distribution
from src.pdf_renderer import render_exam_bundle
from src.schema import QuestionFormat
from src.server import api_providers, serve_index


def test_build_slots_for_all_three_modes():
    probs = predict_subskill_distribution([], target_year_be=2570, mode="model_b_tier1_tier2")

    q_slots = build_slots_for_mode("question", probs, seed=42)
    assert len(q_slots) == 1

    mini_slots = build_slots_for_mode("mini_test", probs, seed=42)
    assert len(mini_slots) == 15
    assert len({s.chapter_id for s in mini_slots}) == 15
    assert sum(1 for s in mini_slots if s.question_format == QuestionFormat.MCQ_5) == 12
    assert sum(1 for s in mini_slots if s.question_format == QuestionFormat.NUMERIC) == 3

    mock_slots = build_slots_for_mode("mock_test", probs, seed=42)
    assert len(mock_slots) == 30
    assert sum(1 for s in mock_slots if s.question_format == QuestionFormat.MCQ_5) == 25
    assert sum(1 for s in mock_slots if s.question_format == QuestionFormat.NUMERIC) == 5


def test_render_authentic_alevel_61_pdf_bundle(tmp_path: Path):
    sample_items = [
        {
            "slot_number": 1,
            "chapter_id": "sequences_series",
            "chapter_th": "ลำดับและอนุกรม",
            "sub_skill_id": "financial_math_compound_annuity",
            "question_format": "mcq_5",
            "difficulty_stars": 4,
            "stem_latex": "ฝากเงินต้น $10{,}000$ บาท อัตราดอกเบี้ย $2\\%$ ต่อปี คิดดอกเบี้ยทบต้นทุกปี ครบ $2$ ปีจะมีเงินรวมกี่บาท",
            "choices_latex": ["$10{,}200$", "$10{,}404$", "$10{,}600$", "$10{,}800$", "$11{,}000$"],
            "answer": "2",
            "sympy_computed_answer": "10404.0",
            "solution_steps_th": "ใช้สูตรดอกเบี้ยทบต้น $S = P(1+r)^n = 10000(1.02)^2 = 10404$",
            "key_trap": "ใช้ดอกเบี้ยเชิงเดียวแทนดอกเบี้ยทบต้น",
        },
        {
            "slot_number": 2,
            "chapter_id": "calculus",
            "chapter_th": "แคลคูลัสเบื้องต้น",
            "sub_skill_id": "differentiation_tangent_rate",
            "question_format": "numeric",
            "difficulty_stars": 5,
            "stem_latex": "กำหนด $f(x) = x^3 - 3x^2 + 5$ จงหาความชันของเส้นสัมผัสที่ $x = 3$",
            "choices_latex": [],
            "answer": "9",
            "sympy_computed_answer": "9.0",
            "solution_steps_th": "$f'(x) = 3x^2 - 6x$ ดังนั้น $f'(3) = 27 - 18 = 9$",
            "key_trap": "แทนค่า $x=3$ ลงใน $f(x)$ แทน $f'(x)$",
        },
    ]
    bundle = render_exam_bundle(
        sample_items, mode="mini_test", target_year_be=2570, out_dir=tmp_path, difficulty_level=2
    )

    for key in ("exam_pdf", "solutions_pdf"):
        pdf_path = bundle[key]
        assert pdf_path.exists()
        raw = pdf_path.read_bytes()
        assert raw.startswith(b"%PDF-")
        assert len(raw) > 5000

    exam_html = bundle["exam_html"].read_text(encoding="utf-8")
    sol_html = bundle["solutions_html"].read_text(encoding="utf-8")
    assert "MOCK" in exam_html and "MOCK" in sol_html
    assert "#7e22ce" in exam_html and "#7e22ce" in sol_html  # Level 2 Purple MOCK color
    assert "@top-right" in exam_html and "counter(page)" in exam_html
    assert "ปีการศึกษา" not in exam_html and "ปี 2570" not in sol_html
    assert "ดินสอดำเบอร์ 2B" not in exam_html
    assert "ชื่อ – นามสกุล:" in exam_html
    assert "เลขที่นั่งสอบ:" not in exam_html and "สถานที่สอบ:" not in exam_html and "ห้องสอบ:" not in exam_html
    assert "★★★★☆" in exam_html
    assert "★★★★★" in exam_html


def test_server_index_and_providers_contract():
    html_resp = serve_index()
    assert html_resp.status_code == 200
    body = html_resp.body.decode("utf-8")
    assert "QUESTION" in body
    assert "MINI-TEST" in body
    assert "MOCK-TEST" in body

    providers = api_providers()["providers"]
    ids = {p["id"] for p in providers}
    assert {"gemini", "openai", "anthropic", "openrouter", "ollama"} <= ids


def test_verified_question_pool_non_repeating_checkout(tmp_path: Path):
    from src.question_pool import VerifiedQuestionPool

    pool = VerifiedQuestionPool(pool_path=tmp_path / "pool.jsonl")
    sample = {
        "slot_number": 9,
        "chapter_id": "calculus",
        "sub_skill_id": "differentiation_tangent_rate",
        "question_format": "mcq_5",
        "verified_sympy": True,
        "stem_latex": "จงหาความชันของเส้นโค้ง $y = x^2$ ที่ $x = 3$",
        "choices_latex": ["2", "4", "6", "8", "10"],
        "answer": "3",
        "sympy_code": "x = sp.Symbol('x')\nANSWER = sp.diff(x**2, x).subs(x, 3)",
        "solution_steps_th": "หาอนุพันธ์ $y' = 2x$ แทน $x=3$ ได้ $6$",
        "sympy_computed_answer": "6",
        "gate_trace": {"answer_source": "seed"},
    }
    poisoned = dict(sample, stem_latex="เมทริกซ์ขนาด 3imes3 จงหาคำตอบ", solution_steps_th="ขออภัย ปรับเวกเตอร์ใหม่เพื่อให้ลงตัว")
    assert pool.add(poisoned) == ""
    pool.add(sample)
    pool.add(sample)  # idempotent duplicate
    assert pool.stats() == {"total": 1, "unused": 1, "served": 0}

    hit = pool.checkout("differentiation_tangent_rate", "mcq_5", slot_number=1)
    assert hit is not None
    assert hit["slot_number"] == 1
    assert hit["from_pool"] is True
    assert pool.checkout("differentiation_tangent_rate", "mcq_5", slot_number=2) is None
    assert pool.stats() == {"total": 1, "unused": 0, "served": 1}


def test_job_cancellation_immediate_signal():
    import threading
    import pytest
    from src.llm_router import JobCancelledError, check_cancelled
    from src.server import JOBS, JobState, api_cancel_job, serve_index

    job = JobState(
        job_id="test_cancel_1",
        mode="question",
        provider="ollama",
        model="qwen3.5:4b",
        target_year_be=2570,
        status="running",
    )
    JOBS[job.job_id] = job
    try:
        res = api_cancel_job(job.job_id)
        assert res["ok"] is True
        assert res["status"] == "cancelled"
        assert job.cancel_event.is_set()
        with pytest.raises(JobCancelledError):
            check_cancelled(job.cancel_event)
    finally:
        JOBS.pop(job.job_id, None)

    body = serve_index().body.decode("utf-8")
    assert "cancelCurrentJob()" in body


def test_sympy_error_formatter_includes_chapter_and_reason():
    from src.server import _format_user_friendly_error

    err = RuntimeError("Slot 6 (เมทริกซ์ / matrix_operations_transpose) failed SymPy verification: SymPy='32.0' does not match choice #2 ('30')")
    msg = _format_user_friendly_error(err, provider="ollama", model="qwen3.5:4b")
    assert "เมทริกซ์ / matrix_operations_transpose" in msg
    assert "SymPy='32.0' does not match choice #2 ('30')" in msg


def test_deterministic_mcq_choices_and_stem_integrity_all_16_chapters():
    import random
    from src.sympy_seeds import (
        _SEEDERS,
        build_deterministic_mcq_choices,
        generate_verified_seed,
        verify_seed_numbers_in_stem,
    )
    from src.verifier import verify_generated_question

    for ch_id in _SEEDERS:
        seed = generate_verified_seed(ch_id, seed=123)
        assert seed is not None
        choices, ans_idx = build_deterministic_mcq_choices(seed.exact_answer, ch_id, rng=random.Random(42))
        assert len(choices) == 5
        assert ans_idx in {"1", "2", "3", "4", "5"}

        ver = verify_generated_question(
            stem_latex=f"โจทย์ทดสอบบท {ch_id}: {seed.params_description_th}",
            question_format=QuestionFormat.MCQ_5,
            choices_latex=choices,
            expected_answer=ans_idx,
            sympy_code=seed.sympy_code,
            chapter_id=ch_id,
        )
        assert ver.passed, f"{ch_id} failed deterministic SymPy gate: {ver.error}"

        ok, err = verify_seed_numbers_in_stem(seed, seed.params_description_th)
        assert ok, f"{ch_id} stem integrity false negative: {err}"

    # Verify Stem Integrity Gate rejects hallucinated/altered numbers
    calc_seed = generate_verified_seed("sets", seed=123)
    assert calc_seed is not None
    ok_bad, err_bad = verify_seed_numbers_in_stem(calc_seed, "กลุ่มตัวอย่างทั้งหมด 999 คน ชอบ A 1 คน")
    assert not ok_bad and err_bad is not None


def test_verifier_rounding_latex_and_sympy_edge_cases():
    import math
    from src.verifier import _numbers_match, _parse_numeric, run_sympy_code

    # 1. Exact A-Level 2-decimal rounding equivalence (23.4375 -> 23.44 passes, 23.45 fails)
    assert _numbers_match(23.4375, 23.44, "23.44") is True
    assert _numbers_match(23.4375, 23.45, "23.45") is False
    assert _numbers_match(0.25, 25.0, "25%") is True

    # 2. Advanced LaTeX expressions (\dfrac, nth root, log base, e^x, degrees)
    assert math.isclose(_parse_numeric(r"$\dfrac{3}{2}$"), 1.5, rel_tol=1e-6)
    assert math.isclose(_parse_numeric(r"$\sqrt[3]{27}$"), 3.0, rel_tol=1e-6)
    assert math.isclose(_parse_numeric(r"$\log_{2}{8}$"), 3.0, rel_tol=1e-6)
    assert math.isclose(_parse_numeric(r"$e^2$"), math.e**2, rel_tol=1e-6)
    assert math.isclose(_parse_numeric(r"$45^\circ$"), 45.0, rel_tol=1e-6)

    # 3. SymPy worker convenience aliases (sp.comb, sp.perm, single-key dict, statistics)
    ok_comb, val_comb = run_sympy_code("ANSWER = sp.comb(5, 2) + sp.perm(4, 2)")
    assert ok_comb and math.isclose(float(val_comb), 22.0, rel_tol=1e-6)

    ok_dict, val_dict = run_sympy_code("x = sp.Symbol('x')\nANSWER = sp.solve([sp.Eq(2*x - 6, 0)], [x])")
    assert ok_dict and math.isclose(float(val_dict), 3.0, rel_tol=1e-6)


def test_alevel_sympy_gate_and_latex_auto_repair():
    import pytest
    from src.verifier import ALevelSymPyGate, run_sympy_code, sanitize_latex_text

    # 1. Sequences & Series (n=3 -> a3=2+6=8, b3=1*2^2=4 -> sum=12)
    assert ALevelSymPyGate.verify_sequence_n(2, 3, 1, 2, 12) == 3
    assert ALevelSymPyGate.verify_infinite_series("1 / (2**n)", start_idx=1) == 1

    # 2. Functions (parabola vertex inside closed interval [-1, 3] for x^2 - 2x = (x-1)^2 - 1 -> [-1, 3])
    assert ALevelSymPyGate.verify_function_range("x**2 - 2*x", -1, 3) == (-1, 3)
    assert ALevelSymPyGate.verify_piecewise_continuity([("x + 2", 1), ("3*x", None)]) is True
    with pytest.raises(AssertionError):
        ALevelSymPyGate.verify_piecewise_continuity([("x + 2", 1), ("5*x", None)])

    # 3. Conics (Pythagorean triples & impossible hyperbola-asymptote intersection)
    assert ALevelSymPyGate.verify_conic_params("ellipse", 5, 4, 3) is True
    assert ALevelSymPyGate.verify_conic_params("hyperbola", 3, 4, 5) is True
    with pytest.raises(AssertionError):
        ALevelSymPyGate.verify_conic_params("ellipse", 3, 4, 5)
    with pytest.raises(AssertionError):
        ALevelSymPyGate.verify_curves_intersect("x**2/9 - y**2/16 - 1", "y - 4*x/3")

    # 4. 3D Vectors (area & volume + zero-area rejection)
    assert ALevelSymPyGate.verify_vector_area([1, 0, 0], [0, 3, 0]) == 3
    assert ALevelSymPyGate.verify_vector_volume([2, 0, 0], [0, 3, 0], [0, 0, 4]) == 24
    with pytest.raises(AssertionError):
        ALevelSymPyGate.verify_vector_area([1, 2, 3], [2, 4, 6])

    # 5. Sandbox exposes ALevelSymPyGate directly & sanitize_latex_text auto-repairs eaten escapes
    ok_gate, val_gate = run_sympy_code("ANSWER = ALevelSymPyGate.verify_vector_volume([1,0,0],[0,2,0],[0,0,5])")
    assert ok_gate and float(val_gate) == 10.0
    assert sanitize_latex_text("rac{1}{2} + heta") == r"\frac{1}{2} + \theta"


def test_special_math_and_logic_symbols_preserved_end_to_end():
    from src.pdf_renderer import render_exam_html
    from src.sympy_seeds import generate_verified_seed
    from src.verifier import check_latex_and_choice_quality, sanitize_latex_text

    # Ensure \neq, \neg, \notin, \forall, \exists, \land, \lor, \rightarrow, \leftrightarrow, \equiv, \sim, sets, vectors, matrices all survive intact
    stem = (
        r"กำหนด $\forall x \in \mathbb{R}$ ที่ $x \neq 0$ และ $x \notin \emptyset$ "
        r"พิจารณาประพจน์ $(\neg p \lor q) \leftrightarrow (p \rightarrow q) \equiv (\sim p \land r)$ "
        r"และ $\exists y \in A \cup B \cap C$ โดยที่ $\vec{u} \times \vec{v}$ และ $\begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$"
    )
    cleaned = sanitize_latex_text(stem)
    for token in (
        r"\forall", r"\exists", r"\neq", r"\notin", r"\emptyset",
        r"\neg", r"\lor", r"\land", r"\rightarrow", r"\leftrightarrow", r"\equiv", r"\sim",
        r"\cup", r"\cap", r"\vec{u}", r"\times", r"\begin{bmatrix}",
    ):
        assert token in cleaned, f"Missing symbol after sanitize_latex_text: {token}"

    assert check_latex_and_choice_quality(cleaned, QuestionFormat.MCQ_5, ["0", "1", "2", "3", "4"]) is None

    # Verify _seed_logic emits proper LaTeX symbols (no bare ASCII -> or <->)
    # (statements are now drawn from a bank, so check the symbols across several seeds)
    logic_text = ""
    for rs in range(12):
        logic_seed = generate_verified_seed("logic", seed=rs)
        assert logic_seed is not None
        logic_text += logic_seed.params_description_th
    for token in (r"\rightarrow", r"\land", r"\lor", r"\leftrightarrow", r"\sim"):
        assert token in logic_text, token

    # Verify HTML/PDF template keeps all LaTeX commands intact for KaTeX
    html_out = render_exam_html(
        [{
            "slot_number": 1,
            "chapter_id": "logic",
            "chapter_th": "ตรรกศาสตร์เบื้องต้น",
            "sub_skill_id": "truth_table_equivalence",
            "question_format": "mcq_5",
            "difficulty_stars": 3,
            "stem_latex": cleaned,
            "choices_latex": ["0", "1", "2", "3", "4"],
            "answer": "3",
        }],
        mode="mini_test",
        target_year_be=2570,
    )
    assert r"\neq" in html_out and r"\neg" in html_out and r"\forall" in html_out and r"\leftrightarrow" in html_out

    # Verify conj(z_2) / conjugate(z) auto-converts to standard IPST \overline{...}
    assert sanitize_latex_text(r"$|z_1^2 \cdot conj(z_2)|$") == r"$|z_1^2 \cdot \overline{z_2}|$"
    assert sanitize_latex_text("conjugate(z)") == r"\overline{z}"
    cx_seed = generate_verified_seed("complex_numbers", seed=42)
    assert cx_seed is not None and "conj(" not in cx_seed.params_description_th

    # Verify prose-mode raw backslash leaks (\textquotesingle, \textbf, \%, \textdegree, \\) are stripped cleanly
    leaked = r"มีค่าความจริงเป็น \textquotesingle จริง\textquotesingle{} \textbf{ทั้งหมด} 25\% อุณหภูมิ 30\textdegree{} และ $p \rightarrow q$ โดย $x \neq 0$"
    fixed = sanitize_latex_text(leaked)
    assert r"\textquotesingle" not in fixed
    assert r"\textbf" not in fixed
    assert r"\%" not in fixed
    assert r"\textdegree" not in fixed
    assert "'จริง'" in fixed and "ทั้งหมด" in fixed and "25%" in fixed and "30°" in fixed
    assert r"$p \rightarrow q$" in fixed and r"$x \neq 0$" in fixed


def test_quota_gauge_auto_resets_when_reset_window_expires():
    import time
    from src import llm_router

    key = "gemini:gemini-4-hydrogen"
    with llm_router._QUOTA_LOCK:
        llm_router._load_quota_state_unlocked()
        prev = llm_router._QUOTA_STATE.get(key)
        llm_router._QUOTA_STATE[key] = {
            "rpd_used": 20,
            "rpd_limit": 20,
            "exhausted_kind": "rpd",
            "reset_at": time.time() - 5.0,  # already expired 5s ago
        }
    try:
        st = llm_router.get_quota_status("gemini", "gemini-4-hydrogen")
        assert st["status"] == "ok"
        assert st["rpd_used"] == 0
        assert st["rpd_remaining"] == 20
        assert st["pct"] == 100
        assert st["reset_in_seconds"] == 0
    finally:
        with llm_router._QUOTA_LOCK:
            if prev is None:
                llm_router._QUOTA_STATE.pop(key, None)
            else:
                llm_router._QUOTA_STATE[key] = prev
            llm_router._save_quota_state_unlocked()


def test_exam_style_guide_numeric_bounds_and_mcq_ascending_sort():
    from src.generator import load_exam_style_guide
    from src.verifier import sort_mcq_choices_ascending, verify_generated_question

    guide = load_exam_style_guide()
    assert guide.get("numeric_bounds") == {"min": 0.0, "max": 9999.99}
    assert len(guide.get("mcq_5_rules_th", [])) >= 2
    assert len(guide.get("numeric_rules_th", [])) >= 2

    # MCQ ascending auto-sort remaps answer index cleanly
    choices = ["12", r"$\frac{1}{2}$", "-3", "4", "0"]
    sorted_c, new_ans = sort_mcq_choices_ascending(choices, "2")  # old #2 is 1/2 -> new #3
    assert sorted_c == ["-3", "0", r"$\frac{1}{2}$", "4", "12"]
    assert new_ans == "3"

    # Universal MCQ answer index normalizer ('9' -> '4', 'ข้อ 2' -> '2', '\frac{1}{2}' -> '2')
    from src.verifier import normalize_mcq_answer_index

    assert normalize_mcq_answer_index("9", ["6", "7", "8", "9", "10"]) == "4"
    assert normalize_mcq_answer_index("ข้อ 2", ["6", "7", "8", "9", "10"]) == "2"
    assert normalize_mcq_answer_index(r"$\frac{1}{2}$", ["0", r"$\frac{1}{2}$", "1", "2", "3"]) == "2"

    # A-Level 61 NUMERIC bubble sheet rejects negative and > 9999.99
    ver_neg = verify_generated_question(
        stem_latex="กำหนดสมการ $x + 5 = 1$ จงหาค่า $x$",
        question_format=QuestionFormat.NUMERIC,
        choices_latex=[],
        expected_answer="-4",
        sympy_code="x = sp.Symbol('x')\nANSWER = sp.solve(sp.Eq(x + 5, 1), x)[0]",
    )
    assert not ver_neg.passed and "negative" in (ver_neg.error or "").lower()

    ver_high = verify_generated_question(
        stem_latex="กำหนดสมการ $x = 15000$ จงหาค่า $x$",
        question_format=QuestionFormat.NUMERIC,
        choices_latex=[],
        expected_answer="15000",
        sympy_code="x = sp.Symbol('x')\nANSWER = sp.solve(sp.Eq(x - 15000, 0), x)[0]",
    )
    assert not ver_high.passed and "9999.99" in (ver_high.error or "")

    ver_ok = verify_generated_question(
        stem_latex="กำหนดสมการ $2x - 7 = 0$ จงหาค่า $x$ (ตอบเป็นทศนิยม 2 ตำแหน่ง)",
        question_format=QuestionFormat.NUMERIC,
        choices_latex=[],
        expected_answer="3.50",
        sympy_code="x = sp.Symbol('x')\nANSWER = sp.solve(sp.Eq(2*x - 7, 0), x)[0]",
    )
    assert ver_ok.passed


def test_llm_router_circuit_breaker_and_provider_guards():
    from src.llm_router import _is_daily_quota_exhausted, _parse_retry_after_seconds

    assert recommend_workers("ollama") == 1
    assert recommend_batch_size("ollama") == 1
    assert recommend_workers("gemini") == 2
    assert recommend_batch_size("gemini") == 5
    assert recommend_workers("openrouter") == 4

    assert _parse_retry_after_seconds("Please retry in 22.5s.") == 23.5
    assert _parse_retry_after_seconds("{'retryDelay': '18s'}") == 19.0
    assert _parse_retry_after_seconds("Please retry in 2h40m58.6s.") is None

    from src.pdf_renderer import _auto_wrap_bare_latex

    wrapped_eq = _auto_wrap_bare_latex(
        r"วงรีมีสมการ \frac{(x - 4)^2}{169} + \frac{(y + 1)^2}{144} = 1 จุดใดๆ"
    )
    assert wrapped_eq == r"วงรีมีสมการ $\frac{(x - 4)^2}{169} + \frac{(y + 1)^2}{144} = 1$ จุดใดๆ"
    assert _auto_wrap_bare_latex(r"\infty", is_choice=True) == r"$\infty$"
    assert _auto_wrap_bare_latex(r"ค่าของ $x = \frac{1}{2}$ คือ \infty") == r"ค่าของ $x = \frac{1}{2}$ คือ $\infty$"

    # Bare \text{...} outside $...$ (like Q6-Q10) must be unwrapped cleanly without broken braces
    q6_raw = r"\text{กำหนดให้ } A \text{ และ } B \text{ เป็นเมทริกซ์จัตุรัสขนาด } 3 \times 3 \text{ โดยที่ } \det(A) = -6 \text{ จงหาค่าของ } \det(3A^2B^{-1})"
    q6_clean = _auto_wrap_bare_latex(q6_raw)
    assert r"\text{" not in q6_clean
    assert r"$3 \times 3$" in q6_clean
    assert r"$\det(3A^2B^{-1})$" in q6_clean
    assert q6_clean.count("$") % 2 == 0

    # 3-level difficulty mode contract (1=A-Level, 2=+50%, 3=+125%)
    import pytest
    from pydantic import ValidationError
    from src.generator import DIFFICULTY_LEVEL_PROFILES, get_difficulty_profile
    from src.server import GenerateRequest

    assert set(DIFFICULTY_LEVEL_PROFILES.keys()) == {1, 2, 3}
    assert get_difficulty_profile(2)["thinking_budget"] > get_difficulty_profile(1)["thinking_budget"]
    assert get_difficulty_profile(3)["thinking_budget"] > get_difficulty_profile(2)["thinking_budget"]
    req_lv3 = GenerateRequest(mode="mini_test", difficulty_level=3)
    assert req_lv3.difficulty_level == 3
    with pytest.raises(ValidationError):
        GenerateRequest(mode="mini_test", difficulty_level=4)
    assert _is_daily_quota_exhausted("GenerateRequestsPerDayPerProjectPerModel-FreeTier") is True
    assert _is_daily_quota_exhausted("Generate content requests per day limit exceeded on Free Tier. Please retry in 2h40m58s.") is True
    assert _is_daily_quota_exhausted("GenerateRequestsPerMinutePerProjectPerModel-FreeTier") is False

    clear_cooldowns()
    assert is_model_in_cooldown("gemini:test-model") is False
    mark_model_cooldown("gemini:test-model", 30.0)
    assert is_model_in_cooldown("gemini:test-model") is True
    clear_cooldowns()

    o4_payload = build_openai_payload("o4-mini", "hello", temperature=0.4)
    assert "temperature" not in o4_payload
    gpt_payload = build_openai_payload("gpt-4.1-mini", "hello", temperature=0.4)
    assert gpt_payload["temperature"] == 0.4

    from src.server import _format_user_friendly_error

    msg_rpd = _format_user_friendly_error(
        RuntimeError("429 RESOURCE_EXHAUSTED GenerateRequestsPerDay"), "gemini", "gemini-3.8-flash"
    )
    assert "โควตาฟรีรายวัน" in msg_rpd
    assert "RESOURCE_EXHAUSTED" not in msg_rpd

    msg_rpm = _format_user_friendly_error(
        RuntimeError("429 RESOURCE_EXHAUSTED"), "gemini", "gemini-3.8-flash"
    )
    assert "ถี่เกินโควตาฟรี" in msg_rpm
    assert "RESOURCE_EXHAUSTED" not in msg_rpm

    from src.llm_router import (
        GEMINI_FREE_QUOTA_DEFAULTS,
        _QUOTA_LOCK,
        _QUOTA_STATE,
        _save_quota_state_unlocked,
        get_quota_status,
        record_quota_exhausted,
    )

    assert GEMINI_FREE_QUOTA_DEFAULTS["gemini-3.5-flash-lite"]["rpd"] == 500
    ollama_q = get_quota_status("ollama", "qwen3.5:4b")
    assert ollama_q["unlimited"] is True
    assert ollama_q["pct"] == 100

    record_quota_exhausted(
        "gemini",
        "gemini-test-quota-check",
        "429 limit: 20 Generate content requests per day limit exceeded. Please retry in 2h30m0s.",
        is_daily=True,
    )
    try:
        exhausted_q = get_quota_status("gemini", "gemini-test-quota-check")
        assert exhausted_q["status"] == "exhausted_rpd"
        assert exhausted_q["rpd_remaining"] == 0
        assert exhausted_q["pct"] == 0
        assert exhausted_q["reset_in_seconds"] > 8000
    finally:
        with _QUOTA_LOCK:
            _QUOTA_STATE.pop("gemini:gemini-test-quota-check", None)
            _save_quota_state_unlocked()
