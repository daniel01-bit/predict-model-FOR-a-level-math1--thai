"""Plan B step 2: every item is audited in batches (AUDIT_BATCH_SIZE), fail-closed, and the auditor's
own computed_answer must equal the seed answer by SymPy equivalence."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src import generator, run_log
from src.frequency_forecaster import ExamSlot
from src.schema import DifficultyLevel, QuestionFormat, QuestionStyle
from src.sympy_seeds import MathSeed


def _slot(n: int) -> ExamSlot:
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


def _draft(stem: str = "กำหนด $z = 3 + 4i$ จงหา $b - a$ เมื่อ $a, b$ เป็นจำนวนจริง") -> generator.GeneratedQuestionDraft:
    return generator.GeneratedQuestionDraft(
        stem_latex=stem,
        choices_latex=["$29$", "$30$", "$31$", "$32$", "$33$"],
        answer="3",
        difficulty=list(DifficultyLevel)[0],
        difficulty_stars=3,
        question_style=list(QuestionStyle)[0],
        key_trap="t",
        solution_steps_th="s",
    )


def _bad_json():
    try:
        generator.LogicAuditBatch.model_validate_json("{broken")
    except ValidationError as exc:
        return exc
    raise AssertionError


class FakeAuditor:
    """Records each audit call; answers with ``answer`` for every item, or raises."""

    def __init__(self, answer="31", valid=True, fail_when=None, error=None):
        self.answer, self.valid, self.fail_when, self.error = answer, valid, fail_when, error
        self.calls: list[tuple[str, str, list[int]]] = []

    def __call__(self, provider, model, prompt, schema_cls, **kw):
        assert schema_cls is generator.LogicAuditBatch
        nums = [int(x.split("]")[0]) for x in prompt.split("[ข้อที่ ")[1:]]
        self.calls.append((provider, model, nums))
        if self.error is not None and self.error(provider, model, nums):
            raise RuntimeError(self.error.msg)
        if self.fail_when is not None and self.fail_when(nums):
            raise _bad_json()
        return generator.LogicAuditBatch(
            audits=[
                generator.LogicAuditItem(slot_number=n, logically_valid=self.valid, computed_answer=self.answer, issue="")
                for n in nums
            ]
        )


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("AUDIT_PROVIDER", "AUDIT_MODEL", "AUDIT_FAIL_OPEN", "AUDIT_BATCH_SIZE", "ALLOW_LLM_CODE"):
        monkeypatch.delenv(k, raising=False)


def _cands(n, expected="31"):
    return [(_slot(i), _draft(), expected) for i in range(1, n + 1)]


def test_thirty_items_are_audited_in_two_calls_of_fifteen(monkeypatch):
    fake = FakeAuditor()
    monkeypatch.setattr(generator, "generate_structured_json", fake)
    res = generator.audit_items(_cands(30), "gemini", "gemini-3.5-flash-lite")
    assert [len(c[2]) for c in fake.calls] == [15, 15]
    assert all(v.ok for v in res.values()) and len(res) == 30
    # Gemini writer -> audit on a different free-tier model
    assert {c[1] for c in fake.calls} == {"gemini-3.1-flash-lite"}


def test_audit_batch_size_env(monkeypatch):
    monkeypatch.setenv("AUDIT_BATCH_SIZE", "4")
    fake = FakeAuditor()
    monkeypatch.setattr(generator, "generate_structured_json", fake)
    generator.audit_items(_cands(10), "openai", "m")
    assert [len(c[2]) for c in fake.calls] == [4, 4, 2]


def test_broken_json_splits_in_half_and_recovers(monkeypatch):
    fake = FakeAuditor(fail_when=lambda nums: len(nums) > 8)
    monkeypatch.setattr(generator, "generate_structured_json", fake)
    with run_log.track_run() as stats:
        res = generator.audit_items(_cands(15), "openai", "m")
    assert [len(c[2]) for c in fake.calls] == [15, 8, 7]
    assert all(v.ok for v in res.values())
    snap = stats.snapshot()
    assert snap["audit_json_invalid"] == 1 and snap["audit_split"] == 1


def test_broken_json_fails_closed_after_depth_limit(monkeypatch):
    fake = FakeAuditor(fail_when=lambda nums: True)
    monkeypatch.setattr(generator, "generate_structured_json", fake)
    res = generator.audit_items(_cands(15), "openai", "m")
    assert len(fake.calls) == 1 + 2 + 4  # 15 -> 8+7 -> 4+4+4+3, then stop
    assert all((not v.ok) and v.kind == "json_invalid" for v in res.values())


def test_transient_error_fails_closed_without_split(monkeypatch):
    err = lambda p, m, nums: True  # noqa: E731
    err.msg = "503 overloaded"
    fake = FakeAuditor(error=err)
    monkeypatch.setattr(generator, "generate_structured_json", fake)
    with run_log.track_run() as stats:
        res = generator.audit_items(_cands(6), "openai", "m")
    assert len(fake.calls) == 1 and stats.snapshot()["audit_error"] == 1
    assert all(not v.ok and v.kind == "error" for v in res.values())


def test_fail_open_flag_still_restores_old_behaviour(monkeypatch):
    monkeypatch.setenv("AUDIT_FAIL_OPEN", "1")
    err = lambda p, m, nums: True  # noqa: E731
    err.msg = "503"
    monkeypatch.setattr(generator, "generate_structured_json", FakeAuditor(error=err))
    assert all(v.ok for v in generator.audit_items(_cands(2), "openai", "m").values())


def test_computed_answer_mismatch_rejects_and_equivalence_passes(monkeypatch):
    monkeypatch.setattr(generator, "generate_structured_json", FakeAuditor(answer="32"))
    with run_log.track_run() as stats:
        res = generator.audit_items(_cands(3), "openai", "m")
    assert all(v.kind == "mismatch" and not v.ok for v in res.values())
    assert stats.snapshot()["audit_mismatch"] == 3
    monkeypatch.setattr(generator, "generate_structured_json", FakeAuditor(answer="$\\frac{1}{\\sqrt{2}}$"))
    res = generator.audit_items(_cands(1, expected="sqrt(2)/2"), "openai", "m")
    assert res[1].ok
    monkeypatch.setattr(generator, "generate_structured_json", FakeAuditor(answer=""))
    assert generator.audit_items(_cands(1), "openai", "m")[1].kind == "mismatch"


def test_invalid_verdict_is_rejected(monkeypatch):
    monkeypatch.setattr(generator, "generate_structured_json", FakeAuditor(valid=False))
    res = generator.audit_items(_cands(2), "openai", "m")
    assert all(v.kind == "invalid" for v in res.values())


def test_audit_model_unavailable_falls_back_to_writer(monkeypatch):
    err = lambda p, m, nums: m == "gemini-3.1-flash-lite"  # noqa: E731
    err.msg = "404 NOT_FOUND model"
    fake = FakeAuditor(error=err)
    monkeypatch.setattr(generator, "generate_structured_json", fake)
    with run_log.track_run() as stats:
        res = generator.audit_items(_cands(3), "gemini", "gemini-3.5-flash-lite")
    assert [c[1] for c in fake.calls] == ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"]
    assert stats.snapshot()["audit_model_unavailable"] == 1
    assert all(v.ok for v in res.values())


SEED = MathSeed("complex_numbers", "กำหนด z = 3 + 4i (คำตอบแน่นอน = 31)", "31", "ANSWER = 25 + 6", archetype_id="c")


def test_mock_exam_30_items_uses_6_generate_and_2_audit_calls(monkeypatch, tmp_path):
    calls = {"generate": 0, "audit": []}

    def fake(provider, model, prompt, schema_cls, **kw):
        if schema_cls is generator.LogicAuditBatch:
            nums = [int(x.split("]")[0]) for x in prompt.split("[ข้อที่ ")[1:]]
            calls["audit"].append(len(nums))
            return generator.LogicAuditBatch(
                audits=[generator.LogicAuditItem(slot_number=n, logically_valid=True, computed_answer="31") for n in nums]
            )
        assert schema_cls is generator.GeneratedBatchDraft, "no solo repair expected"
        calls["generate"] += 1
        return generator.GeneratedBatchDraft(items=[_draft()] * prompt.count("| ทักษะ:"))

    monkeypatch.setattr(generator, "generate_structured_json", fake)
    monkeypatch.setattr(generator, "_pick_seed_for_slot", lambda *a, **k: SEED)
    monkeypatch.setattr(generator.GLOBAL_STEM_REGISTRY, "check_duplicate", lambda *a, **k: None)
    monkeypatch.setattr(generator.GLOBAL_STEM_REGISTRY, "register", lambda *a, **k: None)
    slots = [_slot(i) for i in range(1, 31)]
    items = generator.generate_mock_exam(
        slots, {}, [], tmp_path / "e.json", tmp_path / "e.md", provider="gemini",
        model_name="gemini-3.5-flash-lite", use_pool=False, log_run=False, batch_size=5,
    )
    assert len(items) == 30
    assert calls["generate"] == 6
    assert calls["audit"] == [15, 15]
    assert all(it["gate_trace"]["audit"] == "passed" for it in items)


def test_single_question_mode_audits_one_item(monkeypatch):
    audits = []

    def fake(provider, model, prompt, schema_cls, **kw):
        if schema_cls is generator.LogicAuditBatch:
            audits.append(prompt.count("[ข้อที่ "))
            return generator.LogicAuditBatch(
                audits=[generator.LogicAuditItem(slot_number=1, logically_valid=True, computed_answer="31")]
            )
        return _draft()

    monkeypatch.setattr(generator, "generate_structured_json", fake)
    monkeypatch.setattr(generator, "_pick_seed_for_slot", lambda *a, **k: SEED)
    monkeypatch.setattr(generator.GLOBAL_STEM_REGISTRY, "register", lambda *a, **k: None)
    monkeypatch.setattr(generator.GLOBAL_STEM_REGISTRY, "check_duplicate", lambda *a, **k: None)
    item = generator.generate_verified_slot(_slot(1), [], [], provider="gemini", model_name="gemini-3.5-flash-lite")
    assert audits == [1] and item["gate_trace"]["audit"] == "passed"
