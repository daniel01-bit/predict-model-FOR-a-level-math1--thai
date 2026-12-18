"""Plan B step 4: lessons from failed drafts (selection, cap, hash, candidates never edit the file)."""

from __future__ import annotations

import json
import time

import pytest

from src import failure_log, generator, lessons, run_log
from src.frequency_forecaster import ExamSlot
from src.lessons import Lesson
from src.pipeline import main as pipeline_main
from src.schema import DifficultyLevel, QuestionFormat, QuestionStyle
from src.sympy_seeds import MathSeed


def L(id, scope, target="", rule="ต้องระบุให้ชัด", status="active", cat="AMBIGUOUS_WORDING"):
    return Lesson(id=id, scope=scope, target=target, rule=f"{rule} {id}", evidence={"category": cat}, status=status)


LESSONS = [
    L("G1", "global"), L("G2", "global"), L("G3", "global"),
    L("C1", "chapter", "complex_numbers"),
    L("S1", "sub_skill", "polar_form_demoivre_roots"),
    L("A1", "seed_archetype", "complex_demoivre_power"),
    L("R1", "sub_skill", "polar_form_demoivre_roots", status="retired"),
    L("X1", "chapter", "matrices"),
]


def test_selection_by_scope_narrowest_first_and_cap():
    got = lessons.select_lessons(LESSONS, "complex_numbers", "polar_form_demoivre_roots", "complex_demoivre_power")
    assert [l.id for l in got] == ["A1", "S1", "C1"]  # 3 max, narrow first, no global left
    got = lessons.select_lessons(LESSONS, "complex_numbers", "other_skill", "")
    assert [l.id for l in got] == ["C1", "G1", "G2"]  # global capped at 2
    got = lessons.select_lessons(LESSONS, "sets", "x", "")
    assert [l.id for l in got] == ["G1", "G2"]
    assert all(l.id != "R1" for l in lessons.select_lessons(LESSONS, "complex_numbers", "polar_form_demoivre_roots"))


def test_hash_changes_with_lessons_and_ignores_retired():
    h = lessons.lessons_hash(LESSONS)
    assert h != "none" and len(h) == 10
    assert lessons.lessons_hash([]) == "none"
    changed = [*LESSONS[:-1], L("X1", "chapter", "matrices", rule="ห้ามใช้ตัวเลขซ้ำ")]
    assert lessons.lessons_hash(changed) != h
    assert lessons.lessons_hash([*LESSONS, L("R2", "global", status="retired")]) == h


def test_load_validates_and_skips_bad_lessons(tmp_path):
    p = tmp_path / "l.json"
    p.write_text(json.dumps({"lessons": [
        {"id": "OK", "scope": "global", "rule": "ต้องทำ", "status": "active"},
        {"id": "BAD1", "scope": "global", "rule": "please do", "status": "active"},
        {"id": "BAD2", "scope": "chapter", "rule": "ห้ามทำ", "status": "active"},
        {"id": "OK", "scope": "global", "rule": "ต้องซ้ำ", "status": "active"},
    ]}, ensure_ascii=False), encoding="utf-8")
    assert [l.id for l in lessons.load_lessons(p)] == ["OK"]
    p.write_text("{broken", encoding="utf-8")
    assert lessons.load_lessons(p) == []


def test_shipped_lessons_file_is_valid():
    data = json.loads(lessons.DEFAULT_LESSONS_PATH.read_text(encoding="utf-8"))
    for obj in data["lessons"]:
        assert lessons.validate_lesson(obj) is None, obj


SEED = MathSeed("complex_numbers", "กำหนด z = 3 + 4i (คำตอบแน่นอน = 31)", "31", "ANSWER = 25 + 6", archetype_id="complex_demoivre_power")
STEM = "กำหนดให้ $z = 3 + 4i$ เป็นคำตอบหนึ่งของสมการ จงหา $b - a$"


def _draft(answer="3"):
    return generator.GeneratedQuestionDraft(
        stem_latex=STEM, choices_latex=["$29$", "$30$", "$31$", "$32$", "$33$"], answer=answer,
        difficulty=list(DifficultyLevel)[0], difficulty_stars=3, question_style=list(QuestionStyle)[0],
        key_trap="t", solution_steps_th="s",
    )


def test_generator_puts_lessons_in_prompt_and_records_hash(tmp_path, monkeypatch):
    lp = tmp_path / "lessons.json"
    lp.write_text(json.dumps({"lessons": [
        {"id": "S1", "scope": "sub_skill", "target": "polar_form_demoivre_roots", "rule": "ต้องบอกว่าเป็นมุมในหน่วยองศา", "status": "active"},
        {"id": "M1", "scope": "chapter", "target": "matrices", "rule": "ห้ามใช้เมทริกซ์เอกฐาน", "status": "active"},
    ]}, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv("GENERATION_LESSONS_PATH", str(lp))
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setenv("FAILURES_DIR", str(tmp_path / "failures"))
    prompts = []
    answers = iter(["4", "3"])  # first draft fails (key), second passes

    def fake(provider, model, prompt, schema_cls, **kw):
        if schema_cls is generator.LogicAuditBatch:
            nums = [int(x.split("]")[0]) for x in prompt.split("[ข้อที่ ")[1:]]
            return generator.LogicAuditBatch(audits=[generator.LogicAuditItem(slot_number=n, logically_valid=True, computed_answer="31") for n in nums])
        prompts.append(prompt)
        return _draft(next(answers))

    monkeypatch.setattr(generator, "generate_structured_json", fake)
    monkeypatch.setattr(generator, "_pick_seed_for_slot", lambda *a, **k: SEED)
    monkeypatch.setattr(generator.time, "sleep", lambda *_: None)
    monkeypatch.setattr(generator.GLOBAL_STEM_REGISTRY, "register", lambda *a, **k: None)
    monkeypatch.setattr(generator.GLOBAL_STEM_REGISTRY, "check_duplicate", lambda *a, **k: None)
    slot = ExamSlot(1, "number_algebra", "complex_numbers", "polar_form_demoivre_roots", None, QuestionFormat.MCQ_5, 0.02, "t")
    items = generator.generate_mock_exam(
        [slot], {}, [], tmp_path / "e.json", tmp_path / "e.md", provider="gemini", model_name="m",
        use_pool=False, batch_size=1, run_meta={"mode": "question"},
    )
    assert "ต้องบอกว่าเป็นมุมในหน่วยองศา" in prompts[0] and "ห้ามใช้เมทริกซ์เอกฐาน" not in prompts[0]
    assert items[0]["gate_trace"]["lessons"] == ["S1"]
    expected_hash = lessons.lessons_hash(lessons.load_lessons(lp))
    run = json.loads(next((tmp_path / "results" / "runs").glob("*.jsonl")).read_text(encoding="utf-8").splitlines()[0])
    assert run["lessons_hash"] == expected_hash and run["lessons_active"] == 2
    fails = failure_log.load_failures(tmp_path / "failures")
    assert len(fails) == 1 and fails[0]["lessons_hash"] == expected_hash and fails[0]["lessons"] == ["S1"]


def _fail(cat, sub, arch, n, chapter="complex_numbers"):
    return [{"failure_id": f"{cat}{i}", "category": cat, "chapter": chapter, "sub_skill": sub, "seed_archetype": arch,
             "reason": "r"} for i in range(n)]


def test_candidates_choose_the_fix_level():
    fails = (
        _fail("KEY_MISMATCH", "a", "s1", 5)  # code-checkable
        + _fail("AMBIGUOUS_WORDING", "b", "s2", 4)  # concentrated on one seed
        + _fail("AMBIGUOUS_WORDING", "c", "", 1) + _fail("AMBIGUOUS_WORDING", "c", "x", 1) + _fail("AMBIGUOUS_WORDING", "c", "y", 1)
        + _fail("OFF_SYLLABUS", "d", "z", 2)  # below min_count
    )
    by = {(c["category"], c["sub_skill"]): c for c in lessons.lesson_candidates(fails, min_count=3)}
    assert by[("KEY_MISMATCH", "a")]["level"] == "code_check"
    assert by[("AMBIGUOUS_WORDING", "b")]["level"] == "fix_seed"
    c = by[("AMBIGUOUS_WORDING", "c")]
    assert c["level"] == "prompt_lesson" and c["draft_lesson"]["rule"].startswith(("ต้อง", "ห้าม"))
    assert c["evidence"]["count"] == 3 and len(c["evidence"]["failure_ids"]) == 3
    assert ("OFF_SYLLABUS", "d") not in by


def test_retire_suggestion_after_100_items():
    lesson = L("S1", "sub_skill", "a", cat="AMBIGUOUS_WORDING")
    items = [{"chapter_id": "c", "sub_skill_id": "a", "gate_lessons": ["S1"]}] * 100 + [{"chapter_id": "c", "sub_skill_id": "a"}] * 100
    with_l = [{"category": "AMBIGUOUS_WORDING", "sub_skill": "a", "chapter": "c", "lessons": ["S1"]}] * 10
    without = [{"category": "AMBIGUOUS_WORDING", "sub_skill": "a", "chapter": "c", "lessons": []}] * 5
    r = lessons.retire_suggestions([lesson], with_l + without, items)[0]
    assert r["rate_with"] == 10.0 and r["rate_without"] == 5.0 and r["suggest"] == "retire"
    r = lessons.retire_suggestions([lesson], without, items)[0]
    assert r["suggest"] == "keep"
    r = lessons.retire_suggestions([lesson], with_l, items[:50])[0]
    assert r["suggest"] == "wait"


def test_lesson_candidates_cli_never_edits_the_lessons_file(tmp_path, monkeypatch):
    lp = tmp_path / "lessons.json"
    original = json.dumps({"lessons": [{"id": "G1", "scope": "global", "rule": "ต้องชัด", "status": "active",
                                        "evidence": {"category": "AMBIGUOUS_WORDING"}}]}, ensure_ascii=False)
    lp.write_text(original, encoding="utf-8")
    fd = tmp_path / "f"
    fd.mkdir()
    (fd / "x.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in _fail("AMBIGUOUS_WORDING", "c", "", 4)), encoding="utf-8")
    before = lp.stat().st_mtime_ns
    out = tmp_path / "cand.md"
    assert pipeline_main(["lesson-candidates", "--dir", str(fd), "--runs-dir", str(tmp_path / "none"),
                          "--lessons", str(lp), "--out", str(out)]) == 0
    assert lp.read_text(encoding="utf-8") == original and lp.stat().st_mtime_ns == before
    assert "prompt_lesson" in out.read_text(encoding="utf-8")
    assert json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))["retire"][0]["id"] == "G1"
    # the shipped lessons file is untouched too
    assert json.loads(lessons.DEFAULT_LESSONS_PATH.read_text(encoding="utf-8"))["lessons"] == []
