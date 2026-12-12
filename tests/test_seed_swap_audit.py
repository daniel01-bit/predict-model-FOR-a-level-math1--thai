"""Seed-code swap: logged in run logs and never allowed to skip the logic audit.

Also checks the audit target (same model by default, optional AUDIT_PROVIDER/AUDIT_MODEL) and
that the auditor only sees the question, choices and stated answer.
"""

from __future__ import annotations

import pytest

from src import generator, run_log
from src.frequency_forecaster import ExamSlot
from src.schema import DifficultyLevel, QuestionFormat, QuestionStyle
from src.sympy_seeds import MathSeed
from src.verifier import VerificationResult

SEED = MathSeed(
    chapter_id="complex_numbers",
    params_description_th="กำหนด z = 3 + 4i เป็นคำตอบของ x^2 + ax + b = 0 จงหา b - a (คำตอบแน่นอน = 31)",
    exact_answer="31",
    sympy_code="ANSWER = 25 + 6",
    archetype_id="complex_conjugate_poly",
)
STEM = "กำหนดให้ $z = 3 + 4i$ เป็นคำตอบหนึ่งของสมการ $x^2 + ax + b = 0$ เมื่อ $a, b$ เป็นจำนวนจริง จงหา $b - a$"


def _slot(n: int = 1) -> ExamSlot:
    return ExamSlot(
        slot_number=n,
        strand_id="number_algebra",
        chapter_id="complex_numbers",
        sub_skill_id="polar_form_demoivre_roots",
        secondary_chapter=None,
        question_format=QuestionFormat.MCQ_5,
        predicted_prob=0.02,
        rationale="test",
    )


def _draft(code: str) -> generator.GeneratedQuestionDraft:
    return generator.GeneratedQuestionDraft(
        stem_latex=STEM,
        choices_latex=["$29$", "$30$", "$31$", "$32$", "$33$"],
        answer="3",
        difficulty=list(DifficultyLevel)[0],
        difficulty_stars=3,
        question_style=list(QuestionStyle)[0],
        key_trap="ลืมเครื่องหมาย",
        solution_steps_th="SECRET_SOLUTION_STEPS",
        sympy_code=code,
    )


@pytest.fixture()
def fake_llm(monkeypatch, tmp_path):
    """LLM writes a draft whose own code is wrong; the seed code is right. Records audit prompts."""
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.delenv("AUDIT_PROVIDER", raising=False)
    monkeypatch.delenv("AUDIT_MODEL", raising=False)
    monkeypatch.delenv("AUDIT_FAIL_OPEN", raising=False)
    calls: dict = {"audit_prompts": [], "audit_targets": [], "verdict": True, "llm_code": "ANSWER = 99 + 0"}

    def fake_structured(provider, model, prompt, schema_cls, **kwargs):
        if schema_cls is generator.LogicAuditBatch:
            calls["audit_prompts"].append(prompt)
            calls["audit_targets"].append((provider, model))
            nums = [int(x.split("]")[0]) for x in prompt.split("[ข้อที่ ")[1:]]
            return generator.LogicAuditBatch(
                audits=[
                    generator.LogicAuditItem(slot_number=n, logically_valid=calls["verdict"], issue="ไม่ตรง")
                    for n in nums
                ]
            )
        if schema_cls is generator.GeneratedQuestionDraft:
            return _draft(calls["llm_code"])
        if schema_cls is generator.GeneratedBatchDraft:
            n = prompt.count("[ช่อง") or 1
            return generator.GeneratedBatchDraft(items=[_draft(calls["llm_code"])] * n)
        raise AssertionError(schema_cls)

    def fake_verify(**kw):
        ok = kw["sympy_code"] == SEED.sympy_code
        return VerificationResult(
            passed=ok,
            computed_answer="31" if ok else "99",
            expected_answer=kw["expected_answer"],
            max_stem_similarity=0.0,
            error=None if ok else "SymPy answer mismatch",
        )

    monkeypatch.setattr(generator, "generate_structured_json", fake_structured)
    monkeypatch.setattr(generator, "verify_generated_question", fake_verify)
    monkeypatch.setattr(generator, "_pick_seed_for_slot", lambda *a, **k: SEED)
    monkeypatch.setattr(generator, "is_too_similar_to_reference", lambda *a, **k: False)
    monkeypatch.setattr(generator.time, "sleep", lambda *_: None)
    monkeypatch.setattr(generator.GLOBAL_STEM_REGISTRY, "register", lambda *a, **k: None)
    return calls


def test_solo_seed_swap_is_logged_and_audited(fake_llm):
    with run_log.track_run() as stats:
        item = generator.generate_verified_slot(_slot(), [], [], provider="gemini", model_name="m", max_retries=1)
    assert stats.snapshot()["seed_code_swap"] == 1
    assert len(fake_llm["audit_prompts"]) == 1
    assert item["gate_trace"]["seed_swap"] is True
    assert item["gate_trace"]["audit"] == "passed"


def test_solo_seed_swap_rejected_by_audit_is_not_accepted(fake_llm):
    fake_llm["verdict"] = False
    with run_log.track_run() as stats:
        with pytest.raises(Exception):
            generator.generate_verified_slot(
                _slot(), [], [], provider="gemini", model_name="m", max_retries=1, _allow_fallback=False
            )
    snap = stats.snapshot()
    # every attempt swapped in the seed code, and every one was audited and rejected
    assert snap["seed_code_swap"] == snap["audit_reject"] >= 1


def test_solo_seeded_first_try_without_swap_still_skips_audit(fake_llm):
    fake_llm["llm_code"] = SEED.sympy_code
    with run_log.track_run() as stats:
        item = generator.generate_verified_slot(_slot(), [], [], provider="gemini", model_name="m", max_retries=1)
    assert "seed_code_swap" not in stats.snapshot()
    assert fake_llm["audit_prompts"] == []
    assert item["gate_trace"]["audit"] == "skipped_seeded"
    assert item["gate_trace"]["seed_swap"] is False


def test_audit_sees_only_question_choices_and_answer(fake_llm):
    generator.audit_math_logic_batch([(_slot(4), _draft("ANSWER = sp.Integer(31)"))], provider="gemini", model_name="m")
    prompt = fake_llm["audit_prompts"][0]
    assert STEM in prompt and "คำตอบที่ระบุ: 3" in prompt
    assert "SECRET_SOLUTION_STEPS" not in prompt
    assert "sp.Integer(31)" not in prompt


def test_audit_target_default_override_and_missing_key(monkeypatch):
    monkeypatch.delenv("AUDIT_PROVIDER", raising=False)
    monkeypatch.delenv("AUDIT_MODEL", raising=False)
    assert generator.audit_target("gemini", "m") == ("gemini", "m")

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


def test_batch_audits_only_the_swapped_seeded_item(fake_llm, monkeypatch):
    def fake_structured(provider, model, prompt, schema_cls, **kwargs):
        if schema_cls is generator.GeneratedBatchDraft:
            # slot 1: own code wrong -> seed code swapped in; slot 2: own code already right
            return generator.GeneratedBatchDraft(items=[_draft("ANSWER = 99 + 0"), _draft(SEED.sympy_code)])
        nums = [int(x.split("]")[0]) for x in prompt.split("[ข้อที่ ")[1:]]
        fake_llm["audit_prompts"].append(prompt)
        return generator.LogicAuditBatch(
            audits=[generator.LogicAuditItem(slot_number=n, logically_valid=True) for n in nums]
        )

    monkeypatch.setattr(generator, "generate_structured_json", fake_structured)
    with run_log.track_run() as stats:
        items = generator.generate_verified_batch([_slot(1), _slot(2)], {}, [], provider="openai", model_name="m")
    assert stats.snapshot()["seed_code_swap"] == 1
    assert len(fake_llm["audit_prompts"]) == 1
    prompt = fake_llm["audit_prompts"][0]
    assert "[ข้อที่ 1]" in prompt and "[ข้อที่ 2]" not in prompt
    by_slot = {it["slot_number"]: it["gate_trace"] for it in items}
    assert by_slot[1]["seed_swap"] is True and by_slot[1]["audit"] == "passed" and by_slot[1]["seeded"] is True
    assert by_slot[2]["seed_swap"] is False and by_slot[2]["audit"] == "skipped_seeded"
