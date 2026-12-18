"""Plan B step 3: one structured record per rejected draft, and the failure report."""

from __future__ import annotations

import json
import time

import pytest
from pydantic import ValidationError

from src import failure_log, generator, run_log
from src.frequency_forecaster import ExamSlot
from src.pipeline import main as pipeline_main
from src.schema import DifficultyLevel, QuestionFormat, QuestionStyle
from src.sympy_seeds import MathSeed

SEED = MathSeed(
    "complex_numbers", "กำหนด z = 3 + 4i เป็นคำตอบ จงหา b - a (คำตอบแน่นอน = 31)", "31", "ANSWER = 25 + 6",
    archetype_id="complex_conjugate_poly",
)
STEM = "กำหนดให้ $z = 3 + 4i$ เป็นคำตอบหนึ่งของสมการ $x^2 + ax + b = 0$ เมื่อ $a, b$ เป็นจำนวนจริง จงหา $b - a$"
CHOICES = ["$29$", "$30$", "$31$", "$32$", "$33$"]


def _slot() -> ExamSlot:
    return ExamSlot(1, "number_algebra", "complex_numbers", "polar_form_demoivre_roots", None, QuestionFormat.MCQ_5, 0.02, "t")


def _draft(stem=STEM, choices=None, answer="3"):
    return generator.GeneratedQuestionDraft(
        stem_latex=stem, choices_latex=list(choices or CHOICES), answer=answer,
        difficulty=list(DifficultyLevel)[0], difficulty_stars=3, question_style=list(QuestionStyle)[0],
        key_trap="t", solution_steps_th="s",
    )


@pytest.fixture()
def fdir(tmp_path, monkeypatch):
    d = tmp_path / "failures"
    monkeypatch.setenv("FAILURES_DIR", str(d))
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "results"))
    for k in ("AUDIT_PROVIDER", "AUDIT_MODEL", "AUDIT_FAIL_OPEN", "ALLOW_LLM_CODE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(generator, "_pick_seed_for_slot", lambda *a, **k: SEED)
    monkeypatch.setattr(generator.time, "sleep", lambda *_: None)
    monkeypatch.setattr(generator.GLOBAL_STEM_REGISTRY, "register", lambda *a, **k: None)
    monkeypatch.setattr(generator.GLOBAL_STEM_REGISTRY, "check_duplicate", lambda *a, **k: None)
    return d


def _run_solo(monkeypatch, draft_or_exc, audit=("31", True, "")):
    def fake(provider, model, prompt, schema_cls, **kw):
        if schema_cls is generator.LogicAuditBatch:
            ans, ok, issue = audit
            return generator.LogicAuditBatch(
                audits=[generator.LogicAuditItem(slot_number=1, computed_answer=ans, logically_valid=ok, issue=issue)]
            )
        if isinstance(draft_or_exc, Exception):
            raise draft_or_exc
        return draft_or_exc

    monkeypatch.setattr(generator, "generate_structured_json", fake)
    with run_log.track_run(), failure_log.failure_context(mode="question", model="gemini:m", prompt_version="PV", lessons_hash="LH"):
        try:
            generator.generate_verified_slot(_slot(), [], [], provider="gemini", model_name="m", max_retries=0, _allow_fallback=False)
        except RuntimeError:
            pass
    return failure_log.load_failures()


def _bad_json():
    try:
        generator.GeneratedQuestionDraft.model_validate_json("{")
    except ValidationError as exc:
        return exc


@pytest.mark.parametrize(
    "draft, audit, category",
    [
        (lambda: _draft(stem="จงหา $b - a$ เมื่อ $z$ เป็นจำนวนเชิงซ้อนที่กำหนด"), ("31", True, ""), "NUMBERS_CHANGED"),
        (lambda: _draft(answer="4"), ("31", True, ""), "KEY_MISMATCH"),
        (lambda: _draft(choices=["$0.5$", "$\\frac{1}{2}$", "$31$", "$32$", "$33$"]), ("31", True, ""), "DUPLICATE_CHOICES"),
        (lambda: _draft(stem=STEM + " ขออภัย ปรับโจทย์"), ("31", True, ""), "LATEX_BROKEN"),
        (lambda: _draft(), ("30", True, ""), "ASKED_WRONG_QUANTITY"),
        (lambda: _draft(), ("31", False, "โจทย์กำกวม ไม่ระบุว่า a, b เป็นจำนวนจริง"), "AMBIGUOUS_WORDING"),
        (lambda: _draft(), ("31", False, "นอกหลักสูตร 2560"), "OFF_SYLLABUS"),
        (lambda: _bad_json(), ("31", True, ""), "JSON_INVALID"),
    ],
)
def test_each_gate_writes_one_record_with_the_right_category(fdir, monkeypatch, draft, audit, category):
    rows = _run_solo(monkeypatch, draft(), audit)
    assert [r["category"] for r in rows] == [category]
    r = rows[0]
    assert r["sub_skill"] == "polar_form_demoivre_roots" and r["chapter"] == "complex_numbers"
    assert r["seed_archetype"] == "complex_conjugate_poly"
    assert r["mode"] == "question" and r["model"] == "gemini:m" and r["prompt_version"] == "PV" and r["lessons_hash"] == "LH"
    assert r["time"].endswith(":00Z") and len(r["failure_id"]) == 12
    assert len(r["stem"]) <= 160
    assert set(r) >= {"failure_id", "time", "mode", "chapter", "sub_skill", "seed_archetype", "category", "reason",
                      "model", "prompt_version", "lessons_hash", "stem"}


def test_anti_copy_is_copy_too_close(fdir, monkeypatch):
    monkeypatch.setattr("src.past_exam_lookup.is_too_similar_to_reference", lambda *a, **k: True)
    monkeypatch.setattr(
        generator, "get_past_exam_bank",
        lambda: type("B", (), {"format_reference_context": lambda self, **k: ("ref", ["id1"], ["อ้างอิง"])})(),
    )
    rows = _run_solo(monkeypatch, _draft())
    assert [r["category"] for r in rows] == ["COPY_TOO_CLOSE"]


def test_no_record_outside_a_generation_run(fdir):
    assert failure_log.record_failure(category="OTHER", reason="x") is None
    assert failure_log.load_failures() == []


def test_unknown_category_becomes_other(fdir):
    with failure_log.failure_context(mode="m"):
        rec = failure_log.record_failure(category="NOPE", reason="AIza" + "x" * 30)
    assert rec["category"] == "OTHER" and "AIza" not in rec["reason"]


def _write_run(runs_dir, n_items, prompt_version, lessons_hash=""):
    run_log.write_run_log(
        run_id=run_log.new_run_id(), started_at=time.time(), status="ok",
        meta={"prompt_version": prompt_version, "lessons_hash": lessons_hash},
        counters={}, items=[{"slot_number": i, "stem_latex": "x"} for i in range(n_items)], out_dir=runs_dir,
    )


def test_failure_report_sums_top_and_rates(tmp_path):
    rows = (
        [{"category": "KEY_MISMATCH", "sub_skill": "a", "seed_archetype": "s1", "prompt_version": "P1", "lessons_hash": "L1"}] * 5
        + [{"category": "NUMBERS_CHANGED", "sub_skill": "b", "seed_archetype": "s2", "prompt_version": "P1", "lessons_hash": "L1"}] * 3
        + [{"category": "KEY_MISMATCH", "sub_skill": "a", "seed_archetype": "s1", "prompt_version": "P2", "lessons_hash": "L2"}] * 1
    )
    runs = tmp_path / "runs"
    _write_run(runs, 40, "P1", "L1")
    _write_run(runs, 10, "P2", "L2")
    reports = [
        {"category": "เฉลยผิด", "chapter_id": "complex_numbers", "sub_skill_id": "a", "comment": "SECRET COMMENT"},
        {"category": "เฉลยผิด", "chapter_id": "complex_numbers", "sub_skill_id": "a", "comment": "x"},
    ]
    rep = failure_log.failure_report(rows, runs_directory=runs, reports=reports, top=2)
    assert rep["failures"] == 9
    assert rep["by_category"] == {"KEY_MISMATCH": 6, "NUMBERS_CHANGED": 3}
    assert rep["top"][0] == {"category": "KEY_MISMATCH", "sub_skill": "a", "seed_archetype": "s1", "prompt_version": "P1", "count": 5}
    assert len(rep["top"]) == 2
    pv = {r["prompt_version"]: r for r in rep["by_prompt_version"]}
    assert pv["P1"]["failures_per_100_items"] == 20.0 and pv["P2"]["failures_per_100_items"] == 10.0
    lh = {r["lessons_hash"]: r for r in rep["by_lessons_hash"]}
    assert lh["L1"]["by_category"] == {"KEY_MISMATCH": 5, "NUMBERS_CHANGED": 3}
    assert rep["user_reports"] == [{"category": "KEY_MISMATCH", "chapter": "complex_numbers", "sub_skill": "a", "count": 2}]
    text = json.dumps(rep, ensure_ascii=False) + failure_log.render_markdown(rep)
    assert "SECRET COMMENT" not in text


def test_failure_report_cli(tmp_path, capsys):
    d = tmp_path / "f"
    d.mkdir()
    (d / "2026-12-18.jsonl").write_text(json.dumps({"category": "JSON_INVALID", "sub_skill": "x"}) + "\n", encoding="utf-8")
    out = tmp_path / "r.json"
    assert pipeline_main(["failure-report", "--dir", str(d), "--runs-dir", str(tmp_path / "none"),
                          "--reports", str(tmp_path / "none.jsonl"), "--json", str(out)]) == 0
    assert "JSON_INVALID" in capsys.readouterr().out
    assert json.loads(out.read_text(encoding="utf-8"))["failures"] == 1
