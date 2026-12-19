"""Fix 2026-12-19: a wrong blind audit must not reject a seed-correct item, and one stubborn slot must
not sink a whole mock exam."""

from __future__ import annotations

import random

import pytest

from src import generator, run_log
from src.sympy_seeds import _seed_real_abs_sum_count
from tests.test_audit_batch import _draft, _slot


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("AUDIT_PROVIDER", "AUDIT_MODEL", "AUDIT_FAIL_OPEN", "AUDIT_DISPUTE", "AUDIT_THINKING_BUDGET"):
        monkeypatch.delenv(k, raising=False)


class TwoStepAuditor:
    """First call = blind audit, second call = dispute check."""

    def __init__(self, first, second):
        self.first, self.second, self.prompts, self.budgets = first, second, [], []

    def __call__(self, provider, model, prompt, schema_cls, **kw):
        self.prompts.append(prompt)
        self.budgets.append(kw.get("thinking_budget"))
        nums = [int(x.split("]")[0]) for x in prompt.split("[ข้อที่ ")[1:]]
        valid, ans, issue = self.first if len(self.prompts) == 1 else self.second
        return generator.LogicAuditBatch(audits=[
            generator.LogicAuditItem(slot_number=n, logically_valid=valid, computed_answer=ans, issue=issue) for n in nums
        ])


def test_seed_of_the_reported_case_is_right():
    # |x+3| + |x-1| <= 6 -> -4 <= x <= 2 -> 7 integers (the auditor in the report said 6)
    s = _seed_real_abs_sum_count(random.Random(4))
    assert "|x - (-3)| + |x - (1)| <= 6" in s.params_description_th and s.exact_answer == "7"


def test_wrong_blind_audit_is_overruled_by_second_check(monkeypatch):
    fake = TwoStepAuditor((False, "6", "integers are -4..1"), (True, "7", ""))
    monkeypatch.setattr(generator, "generate_structured_json", fake)
    with run_log.track_run() as stats:
        res = generator.audit_items([(_slot(1), _draft(), "7")], "gemini", "gemini-3.5-flash-lite")
    assert res[1].ok
    assert len(fake.prompts) == 2 and "คำตอบอ้างอิง" in fake.prompts[1] and "7" in fake.prompts[1]
    snap = stats.snapshot()
    assert snap["audit_dispute"] == 1 and snap["audit_dispute_overruled"] == 1
    assert fake.budgets[0] == 512 and fake.budgets[1] >= 1024


def test_second_check_that_still_disagrees_keeps_rejection(monkeypatch):
    fake = TwoStepAuditor((True, "6", ""), (True, "6", "still 6"))
    monkeypatch.setattr(generator, "generate_structured_json", fake)
    res = generator.audit_items([(_slot(1), _draft(), "7")], "gemini", "m")
    assert not res[1].ok and res[1].kind == "mismatch" and "second check" in res[1].issue


def test_wording_objection_with_the_seed_answer_is_not_disputed(monkeypatch):
    fake = TwoStepAuditor((False, "7", "ambiguous wording"), (True, "7", ""))
    monkeypatch.setattr(generator, "generate_structured_json", fake)
    res = generator.audit_items([(_slot(1), _draft(), "7")], "gemini", "m")
    assert not res[1].ok and len(fake.prompts) == 1


def test_dispute_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("AUDIT_DISPUTE", "0")
    fake = TwoStepAuditor((True, "6", ""), (True, "7", ""))
    monkeypatch.setattr(generator, "generate_structured_json", fake)
    assert not generator.audit_items([(_slot(1), _draft(), "7")], "gemini", "m")[1].ok
    assert len(fake.prompts) == 1


def test_stubborn_slot_is_dropped_not_fatal(monkeypatch):
    def boom(slot, *a, **k):
        raise RuntimeError("Slot 3 failed SymPy verification: Logic audit rejected: x")

    monkeypatch.setattr(generator, "generate_verified_slot", boom)
    monkeypatch.setattr(generator.GLOBAL_POOL, "checkout", lambda **k: None)
    with run_log.track_run() as stats:
        assert generator._solo_or_drop(_slot(3)) is None
    assert stats.snapshot()["slot_dropped"] == 1


@pytest.mark.parametrize("msg", ["429 RESOURCE_EXHAUSTED", "GEMINI_API_KEY is not configured."])
def test_quota_and_key_errors_still_stop_the_run(monkeypatch, msg):
    def boom(slot, *a, **k):
        raise RuntimeError(msg)

    monkeypatch.setattr(generator, "generate_verified_slot", boom)
    with pytest.raises(RuntimeError):
        generator._solo_or_drop(_slot(3))


def test_exam_survives_one_dropped_slot_and_renumbers(monkeypatch, tmp_path):
    from tests.test_plan_b_step5 import _slot as s5

    def fake_draft_batch(slots, *a, **k):
        ok = [s for s in slots if s.slot_number != 2]
        return generator._BatchDraft(slots=list(slots), ctxs={}, seed_by_slot={}, passed=[(s, None, None) for s in ok],
                                     seen_stems=[], used_archetypes=set(), failures={2: ("KEY_MISMATCH", "x")})

    monkeypatch.setattr(generator, "_draft_batch", fake_draft_batch)
    monkeypatch.setattr(generator, "_accept_audited",
                        lambda pending, *a, **k: {sl.slot_number: {"slot_number": sl.slot_number} for _, sl, _, _ in pending})
    monkeypatch.setattr(generator, "_solo_or_drop", lambda slot, *a, **k: None)
    monkeypatch.setattr(generator, "render_mock_exam_markdown", lambda r: "")
    res = generator._generate_mock_exam_impl(
        [s5(i) for i in range(1, 11)], {}, [], tmp_path / "e.json", tmp_path / "e.md", None,
        "gemini", "m", 1, 5, None, False, None, None, 1,
    )
    assert [r["slot_number"] for r in res] == list(range(1, 10))
