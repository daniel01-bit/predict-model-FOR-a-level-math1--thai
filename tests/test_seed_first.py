"""Plan B step 1: seed-first answer checking. LLM-written code is never executed for a seeded slot.

Also keeps the audit-isolation checks (the auditor sees only the question, choices and stated answer).
"""

from __future__ import annotations

import json
import random

import pytest

from src import generator, run_log, seed_first
from src.frequency_forecaster import ExamSlot
from src.schema import DifficultyLevel, QuestionFormat, QuestionStyle
from src.sympy_seeds import ARCHETYPES, MathSeed, escalate_seed_for_level
from src.verifier import exact_equal, parse_exact, run_sympy_code

SEED = MathSeed(
    chapter_id="complex_numbers",
    params_description_th="กำหนด z = 3 + 4i เป็นคำตอบของ x^2 + ax + b = 0 จงหา b - a (คำตอบแน่นอน = 31)",
    exact_answer="31",
    sympy_code="ANSWER = 25 + 6",
    archetype_id="complex_conjugate_poly",
)
STEM = "กำหนดให้ $z = 3 + 4i$ เป็นคำตอบหนึ่งของสมการ $x^2 + ax + b = 0$ เมื่อ $a, b$ เป็นจำนวนจริง จงหา $b - a$"
CHOICES = ["$29$", "$30$", "$31$", "$32$", "$33$"]


def _slot(n: int = 1, fmt=QuestionFormat.MCQ_5, sub="polar_form_demoivre_roots") -> ExamSlot:
    return ExamSlot(
        slot_number=n,
        strand_id="number_algebra",
        chapter_id="complex_numbers",
        sub_skill_id=sub,
        secondary_chapter=None,
        question_format=fmt,
        predicted_prob=0.02,
        rationale="test",
    )


def _draft(stem=STEM, choices=None, answer="3", code="") -> generator.GeneratedQuestionDraft:
    return generator.GeneratedQuestionDraft(
        stem_latex=stem,
        choices_latex=list(CHOICES if choices is None else choices),
        answer=answer,
        difficulty=list(DifficultyLevel)[0],
        difficulty_stars=3,
        question_style=list(QuestionStyle)[0],
        key_trap="ลืมเครื่องหมาย",
        solution_steps_th="SECRET_SOLUTION_STEPS",
        sympy_code=code,
    )


def _check(seed=SEED, stem=STEM, choices=None, answer="3", fmt=QuestionFormat.MCQ_5, **kw):
    return seed_first.check_seeded_draft(
        seed,
        question_format=fmt,
        stem_latex=stem,
        choices_latex=list(CHOICES if choices is None else choices),
        expected_answer=answer,
        chapter_id=seed.chapter_id,
        **kw,
    )


@pytest.fixture()
def no_exec(monkeypatch, tmp_path):
    """Fail the test if anything tries to run LLM code; fake LLM returns a draft with poisoned code."""
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.delenv("ALLOW_LLM_CODE", raising=False)
    for k in ("AUDIT_PROVIDER", "AUDIT_MODEL", "AUDIT_FAIL_OPEN"):
        monkeypatch.delenv(k, raising=False)
    calls: dict = {"prompts": [], "audit_prompts": [], "draft": _draft(code="raise SystemExit('LLM code ran')")}

    def boom(*a, **k):
        raise AssertionError("LLM-written code must not be executed for a seeded slot")

    def fake_structured(provider, model, prompt, schema_cls, **kwargs):
        if schema_cls is generator.LogicAuditBatch:
            calls["audit_prompts"].append(prompt)
            nums = [int(x.split("]")[0]) for x in prompt.split("[ข้อที่ ")[1:]]
            return generator.LogicAuditBatch(
                audits=[generator.LogicAuditItem(slot_number=n, logically_valid=True, computed_answer="31") for n in nums]
            )
        calls["prompts"].append(prompt)
        if schema_cls is generator.GeneratedQuestionDraft:
            return calls["draft"]
        if schema_cls is generator.GeneratedBatchDraft:
            return generator.GeneratedBatchDraft(items=[calls["draft"]] * prompt.count("| ทักษะ:"))
        raise AssertionError(schema_cls)

    monkeypatch.setattr(generator, "verify_generated_question", boom)
    monkeypatch.setattr("src.verifier.run_sympy_code", boom)
    monkeypatch.setattr(generator, "generate_structured_json", fake_structured)
    monkeypatch.setattr(generator, "_pick_seed_for_slot", lambda *a, **k: SEED)
    monkeypatch.setattr(generator.time, "sleep", lambda *_: None)
    monkeypatch.setattr(generator.GLOBAL_STEM_REGISTRY, "register", lambda *a, **k: None)
    return calls


# ----------------------------------------------------------------------------- generator wiring
def test_seeded_solo_never_runs_llm_code_and_logs_counters(no_exec):
    with run_log.track_run() as stats:
        item = generator.generate_verified_slot(_slot(), [], [], provider="gemini", model_name="m", max_retries=1)
    snap = stats.snapshot()
    assert snap["seed_first_pass"] == 1
    assert snap.get("llm_code_exec", 0) == 0
    assert item["gate_trace"]["answer_source"] == "seed"
    assert item["sympy_computed_answer"] == "31"
    assert item["sympy_code"] == SEED.sympy_code  # the stored code is ours, never the LLM's
    # the seeded prompt no longer asks the LLM for SymPy code
    assert "ไม่ต้องเขียน `sympy_code`" in no_exec["prompts"][0]
    assert "assert len(valid_sols) == 1" not in no_exec["prompts"][0]


def test_seeded_batch_never_runs_llm_code(no_exec):
    with run_log.track_run() as stats:
        items = generator.generate_verified_batch([_slot(1), _slot(2)], {}, [], provider="openai", model_name="m")
    snap = stats.snapshot()
    assert len(items) == 2
    assert snap.get("llm_code_exec", 0) == 0
    assert snap["seed_first_pass"] >= 1
    assert "sympy_code ให้เป็นสตริงว่าง" in no_exec["prompts"][0]


def test_key_mismatch_is_rejected_then_repaired(no_exec):
    no_exec["draft"] = _draft(answer="4")  # choice 4 = 32, seed says 31
    with run_log.track_run() as stats:
        with pytest.raises(RuntimeError):
            generator.generate_verified_slot(
                _slot(), [], [], provider="gemini", model_name="m", max_retries=1, _allow_fallback=False
            )
    snap = stats.snapshot()
    assert snap["seed_first_reject_key"] == 2 and "seed_first_pass" not in snap
    assert "31" in no_exec["prompts"][1]  # the retry tells the LLM the seed answer


def test_unseeded_slot_falls_back_to_seeded_subskill_on_public(monkeypatch, no_exec):
    seen = []

    def pick(chapter_id, fmt, difficulty_level=1, exclude_archetypes=None, sub_skill_id=None):
        seen.append(sub_skill_id)
        return None if sub_skill_id == "polar_form_demoivre_roots" else SEED

    monkeypatch.setattr(generator, "_pick_seed_for_slot", pick)
    with run_log.track_run() as stats:
        item = generator.generate_verified_slot(_slot(), [], [], provider="gemini", model_name="m", max_retries=1)
    assert stats.snapshot()["seed_first_unseeded_fallback"] == 1
    assert item["sub_skill_id"] != "polar_form_demoivre_roots"
    assert item["strand_id"] == "number_algebra"
    assert stats.snapshot().get("llm_code_exec", 0) == 0


def test_no_seed_anywhere_raises_when_llm_code_is_off(monkeypatch, no_exec):
    monkeypatch.setattr(generator, "_pick_seed_for_slot", lambda *a, **k: None)
    with pytest.raises(RuntimeError, match="ALLOW_LLM_CODE"):
        generator.generate_verified_slot(_slot(), [], [], provider="gemini", model_name="m", max_retries=1)
    assert no_exec["prompts"] == []  # no LLM call was spent


def test_allow_llm_code_runs_old_path_locally_only(monkeypatch, tmp_path):
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("ALLOW_LLM_CODE", "1")
    monkeypatch.delenv("STREAMLIT_SHARING_MODE", raising=False)
    monkeypatch.delenv("STREAMLIT_CLOUD", raising=False)
    monkeypatch.setenv("HOSTNAME", "laptop")
    assert seed_first.llm_code_allowed() is True
    ran = []

    def fake_verify(**kw):
        ran.append(kw["sympy_code"])
        from src.verifier import VerificationResult

        return VerificationResult(True, "31", kw["expected_answer"], 0.0)

    monkeypatch.setattr(generator, "verify_generated_question", fake_verify)
    monkeypatch.setattr(generator, "_pick_seed_for_slot", lambda *a, **k: None)
    monkeypatch.setattr(
        generator,
        "generate_structured_json",
        lambda provider, model, prompt, schema_cls, **k: (
            generator.LogicAuditBatch(audits=[generator.LogicAuditItem(slot_number=1, logically_valid=True, computed_answer="31")])
            if schema_cls is generator.LogicAuditBatch
            else _draft(code="ANSWER = sp.Integer(25) + 6")
        ),
    )
    monkeypatch.setattr(generator.GLOBAL_STEM_REGISTRY, "register", lambda *a, **k: None)
    with run_log.track_run() as stats:
        item = generator.generate_verified_slot(_slot(), [], [], provider="gemini", model_name="m", max_retries=0)
    assert ran and stats.snapshot()["llm_code_exec"] == 1
    assert item["gate_trace"]["answer_source"] == "llm_code"
    # never on Streamlit Community Cloud, even with the flag
    monkeypatch.setenv("HOSTNAME", "streamlit")
    assert seed_first.llm_code_allowed() is False


def test_seeded_first_try_is_audited_in_step_2(no_exec):
    item = generator.generate_verified_slot(_slot(), [], [], provider="gemini", model_name="m", max_retries=1)
    assert len(no_exec["audit_prompts"]) == 1
    assert item["gate_trace"]["audit"] == "passed"


# ----------------------------------------------------------------------------- gates
def test_gate_order_numbers_first():
    chk = _check(stem="จงหา $b - a$ เมื่อ $z$ เป็นจำนวนเชิงซ้อน", answer="4")
    assert not chk.passed and chk.gate == "numbers"


def test_gate_key_mismatch_and_equivalence():
    assert _check(answer="4").gate == "key"
    seed = MathSeed("trigonometry", "มุม 45 องศา จงหาค่า cos (คำตอบแน่นอน = sqrt(2)/2)", "sqrt(2)/2", "", archetype_id="t")
    stem = "กำหนดมุม 45 องศา จงหาค่าของ $\\cos 45^\\circ$"
    ok = _check(seed, stem=stem, choices=["$\\frac{1}{2}$", "$\\frac{1}{\\sqrt{2}}$", "$1$", "$\\sqrt{3}$", "$2$"], answer="2")
    assert ok.passed, ok.error
    num = _check(
        MathSeed("statistics", "ค่าเฉลี่ย 12 (คำตอบแน่นอน = 2.5)", "5/2", "", archetype_id="s"),
        stem="ข้อมูลมีค่าเฉลี่ย 12 จงหาค่าที่ต้องการ",
        choices=[],
        answer="2.50",
        fmt=QuestionFormat.NUMERIC,
    )
    assert num.passed, num.error


def test_gate_choices_equal_values_and_exactly_one_true():
    dup = _check(choices=["$0.5$", "$\\frac{1}{2}$", "$31$", "$32$", "$33$"])
    assert dup.gate == "choices" and "equal" in dup.error
    two = _check(choices=["$29$", "$30$", "$31$", "$\\frac{62}{2}$", "$33$"])
    assert two.gate == "choices"


def test_gate_ask_keywords():
    seed = MathSeed(
        "statistics", "ข้อมูล 12, 14, 16 (คำตอบแน่นอน = 8/3)", "8/3", "", archetype_id="v",
        ask_keywords=("ความแปรปรวน", "ประชากร|ทั้งหมด"),
    )
    base = "ข้อมูลประชากร 3 จำนวนคือ 12, 14, 16"
    choices = ["$1$", "$2$", "$\\frac{8}{3}$", "$3$", "$4$"]
    assert _check(seed, stem=base + " จงหาค่าเฉลี่ย", choices=choices).gate == "ask"
    assert _check(seed, stem=base + " จงหาความแปรปรวน", choices=choices).passed
    assert seed_first.ask_keywords_present(("a|b",), "xxb") is None


def test_numeric_range_gate():
    seed = MathSeed("functions", "ค่า 12 (คำตอบแน่นอน = 10001)", "10001", "", archetype_id="r")
    chk = _check(seed, stem="กำหนดค่า 12 จงหาผลลัพธ์", choices=[], answer="10001", fmt=QuestionFormat.NUMERIC)
    assert chk.gate == "range"


def test_parse_exact_refuses_code_and_huge_powers():
    assert parse_exact("__import__('os')") is None
    assert parse_exact("9^{9^{999}}") is None
    assert parse_exact("x + 1") is None
    assert exact_equal(parse_exact("2\\sqrt{3}"), parse_exact("\\sqrt{12}"))
    assert not exact_equal(parse_exact("0.33"), parse_exact("\\frac{1}{3}"))


def test_every_seed_answer_parses_and_matches_its_own_code():
    """Our seeds are the answer source now: their stated answer must equal what their code computes."""
    rng = random.Random(7)
    for aid, arch in sorted(ARCHETYPES.items()):
        seed = arch.build(rng)
        truth = parse_exact(seed.exact_answer)
        assert truth is not None, (aid, seed.exact_answer)
        ok, out = run_sympy_code(seed.sympy_code)
        assert ok, (aid, out)
        assert exact_equal(truth, parse_exact(out)) or abs(float(truth) - float(out)) < 1e-9, (aid, seed.exact_answer, out)


def test_escalated_seed_answers_parse():
    rng = random.Random(11)
    for aid, arch in ARCHETYPES.items():
        for lvl in (2, 3):
            s = escalate_seed_for_level(arch.build(rng), difficulty_level=lvl, rng=rng)
            assert parse_exact(s.exact_answer) is not None, (aid, lvl, s.exact_answer)


# ----------------------------------------------------------------------------- pool
def test_pool_keeps_legacy_llm_code_items_on_disk_but_does_not_serve_them(tmp_path, monkeypatch):
    from src.question_pool import VerifiedQuestionPool

    monkeypatch.delenv("ALLOW_LLM_CODE", raising=False)
    legacy = {
        "sub_skill_id": "s", "question_format": "numeric", "verified_sympy": True,
        "stem_latex": "จงหาค่า 5", "choices_latex": [], "answer": "5", "sympy_code": "ANSWER = sp.Integer(2) + 3",
    }
    seeded = dict(legacy, stem_latex="จงหาค่า 6", answer="6", sympy_computed_answer="6",
                  gate_trace={"answer_source": "seed"})
    bad = dict(seeded, stem_latex="จงหาค่า 7", answer="8", sympy_computed_answer="7")
    path = tmp_path / "pool.jsonl"
    path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in (legacy, seeded, bad)) + "\n", encoding="utf-8")
    pool = VerifiedQuestionPool(pool_path=path)
    assert pool.stats()["total"] == 1  # only the seed-first item with a matching key
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    assert any(x.get("stem_latex") == "จงหาค่า 5" for x in lines)  # legacy line kept as it was
    assert not any(x.get("stem_latex") == "จงหาค่า 7" for x in lines)  # invalid line pruned


# ----------------------------------------------------------------------------- audit isolation (kept)
def test_audit_sees_only_question_choices_and_answer(no_exec):
    generator.audit_math_logic_batch([(_slot(4), _draft(code="ANSWER = sp.Integer(31)"))], provider="gemini", model_name="m")
    prompt = no_exec["audit_prompts"][0]
    assert STEM in prompt and "คำตอบที่ระบุ: 3" in prompt
    assert "SECRET_SOLUTION_STEPS" not in prompt
    assert "sp.Integer(31)" not in prompt


def test_audit_target_default_override_and_missing_key(monkeypatch):
    monkeypatch.delenv("AUDIT_PROVIDER", raising=False)
    monkeypatch.delenv("AUDIT_MODEL", raising=False)
    # Gemini writer: a different free-tier Gemini model by default
    assert generator.audit_target("gemini", "m") == ("gemini", "gemini-3.1-flash-lite")
    assert generator.audit_target("gemini", "gemini-3.1-flash-lite") == ("gemini", "gemini-3.5-flash-lite")
    assert generator.audit_target("openai", "m") == ("openai", "m")

    monkeypatch.setenv("AUDIT_MODEL", "m2")
    assert generator.audit_target("gemini", "m") == ("gemini", "m2")

    monkeypatch.setenv("AUDIT_PROVIDER", "openai")
    monkeypatch.setenv("AUDIT_MODEL", "gpt-x")
    monkeypatch.setattr(generator, "get_api_key", lambda p: "k" if p == "openai" else None)
    assert generator.audit_target("gemini", "m") == ("openai", "gpt-x")

    monkeypatch.setattr(generator, "get_api_key", lambda p: None)
    with run_log.track_run() as stats:
        assert generator.audit_target("gemini", "m") == ("gemini", "m")
    assert stats.snapshot()["audit_model_unavailable"] == 1
