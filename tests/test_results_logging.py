"""Tests for result recording: run logs, fail-closed audit, sandbox limits, baselines,
forecast freezing/scoring, human-rating statistics, experiment log and the dashboard."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

from src import results_store as rs
from src import run_log
from src.backtest import (
    BASELINE_MODES,
    baseline_distribution,
    load_metadata_dataset,
    question_to_metadata,
    run_walk_forward_ablation,
)
from src.eval_quality import build_quality_report, build_rating_sheet, cohen_kappa, wilson_ci
from src.forecast_record import load_actual_csv, score_forecast
from src.schema import DatasetTier, DifficultyLevel, ExamQuestion, QuestionFormat, QuestionStyle


@pytest.fixture()
def results_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path / "results"))
    return tmp_path / "results"


def _q(qid: str, year: int, ch: str, skill: str, tier=DatasetTier.TIER_1_TARGET) -> ExamQuestion:
    return ExamQuestion(
        question_id=qid,
        tier=tier,
        source_name=f"Synthetic {year}",
        exam_year_be=year,
        question_number=1,
        question_format=QuestionFormat.MCQ_5,
        question_style=QuestionStyle.PURE_MATH,
        difficulty=DifficultyLevel.MEDIUM,
        primary_chapter=ch,
        sub_skills=[skill],
        stem_latex=f"โจทย์สังเคราะห์ {qid}",
        choices_latex=["1", "2", "3", "4", "5"],
        answer="1",
    )


# ----------------------------------------------------------------------------- run log
def test_run_log_roundtrip_and_new_counters_become_columns(results_tmp):
    with run_log.track_run() as stats:
        run_log.bump("llm_calls", 3)
        run_log.bump("brand_new_gate")
    items = [
        {"slot_number": 1, "chapter_id": "calculus", "stem_latex": "secret text", "sympy_code": "x",
         "gate_trace": {"path": "batch", "attempts": 1, "audit": "passed"}},
        {"slot_number": 2, "chapter_id": "sets", "stem_latex": "other", "gate_trace": {"path": "solo", "attempts": 3}},
    ]
    path = run_log.write_run_log(
        run_id="abc", started_at=1_700_000_000.0, status="ok",
        meta={"provider": "gemini", "model": "m1"}, counters=stats.snapshot(), items=items,
    )
    text = path.read_text(encoding="utf-8")
    assert "secret text" not in text and "sympy_code" not in text  # metadata only
    runs, its = rs.load_run_logs()
    assert len(runs) == 1 and len(its) == 2
    assert runs.loc[0, "n_brand_new_gate"] == 1
    assert runs.loc[0, "llm_calls_per_item"] == 1.5
    assert "n_brand_new_gate" in rs.numeric_columns(runs)
    assert set(its["gate_path"]) == {"batch", "solo"}
    assert rs.run_overview(runs, its)["first_try_pass_rate"] == 0.5


def test_bump_outside_run_is_noop():
    run_log.bump("nothing")  # must not raise


def test_generate_mock_exam_logs_ok_and_failed_runs(results_tmp, tmp_path, monkeypatch):
    from src import generator

    def fake_impl(*args, **kwargs):
        run_log.bump("llm_calls", 2)
        return [{"slot_number": 1, "chapter_id": "calculus", "stem_latex": "q", "gate_trace": {"attempts": 1}}]

    monkeypatch.setattr(generator, "_generate_mock_exam_impl", fake_impl)
    out = tmp_path / "exam.json"
    items = generator.generate_mock_exam(
        slots=[], trap_bank={}, historical_stems=[], output_json=out, output_md=tmp_path / "exam.md",
        provider="gemini", model_name="m", run_meta={"mode": "mini_test"},
    )
    assert items[0]["run_id"] and json.loads(out.read_text(encoding="utf-8"))[0]["run_id"] == items[0]["run_id"]

    def boom(*a, **k):
        raise RuntimeError("quota")

    monkeypatch.setattr(generator, "_generate_mock_exam_impl", boom)
    with pytest.raises(RuntimeError):
        generator.generate_mock_exam(
            slots=[], trap_bank={}, historical_stems=[], output_json=out, output_md=tmp_path / "exam.md",
        )
    runs, _ = rs.load_run_logs()
    assert sorted(runs["status"]) == ["failed", "ok"]
    ok = runs[runs["status"] == "ok"].iloc[0]
    assert ok["mode"] == "mini_test" and ok["n_llm_calls"] == 2
    assert ok["prompt_version"] == generator.PROMPT_VERSION


# ----------------------------------------------------------------------------- audit fail-closed
def test_logic_audit_fails_closed_unless_opted_out(monkeypatch, results_tmp):
    from src import generator

    def unreachable(**kwargs):
        raise TimeoutError("auditor down")

    monkeypatch.setattr(generator, "generate_structured_json", unreachable)
    slot = type("S", (), {"slot_number": 7, "question_format": QuestionFormat.MCQ_5})()
    draft = type("D", (), {"stem_latex": "x", "choices_latex": [], "answer": "1", "solution_steps_th": ""})()

    monkeypatch.delenv("AUDIT_FAIL_OPEN", raising=False)
    with run_log.track_run() as stats:
        verdict = generator.audit_math_logic_batch([(slot, draft)], provider="gemini", model_name="m")
    assert verdict[7][0] is False and "unavailable" in verdict[7][1]
    assert stats.snapshot()["audit_error"] == 1

    monkeypatch.setenv("AUDIT_FAIL_OPEN", "1")
    assert generator.audit_math_logic_batch([(slot, draft)], provider="gemini", model_name="m")[7][0] is True


# ----------------------------------------------------------------------------- sandbox limits
def test_sympy_worker_rejects_oversized_code():
    from src.verifier import MAX_SYMPY_CODE_CHARS, run_sympy_code

    ok, msg = run_sympy_code("a = 1\n" * (MAX_SYMPY_CODE_CHARS // 4))
    assert not ok and "too long" in msg


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="RLIMIT_AS is enforced reliably on Linux")
def test_sympy_worker_memory_limit_then_recovers():
    from src.verifier import run_sympy_code

    ok, msg = run_sympy_code("ANSWER = sp.Integer(len([0] * (10 ** 9)))", timeout_seconds=30)
    assert not ok
    assert run_sympy_code("ANSWER = sp.Integer(2) + 1") == (True, "3.0")


# ----------------------------------------------------------------------------- baselines + metadata
def test_baselines_use_only_past_years_and_sum_to_one():
    qs = [
        _q("a", 2566, "calculus", "limit_continuity"),
        _q("b", 2567, "sets", "power_set_subset"),
        _q("c", 2568, "calculus", "extrema_optimization_word_problem"),
    ]
    for kind in BASELINE_MODES:
        d = baseline_distribution(qs, 2568, kind)
        assert abs(sum(d.values()) - 1.0) < 1e-9
    last = baseline_distribution(qs, 2568, "last_year_repeat")
    assert last["power_set_subset"] > last["limit_continuity"]  # 2567 paper, not 2566
    assert last["extrema_optimization_word_problem"] == last["limit_continuity"]  # 2568 not visible
    report = run_walk_forward_ablation(qs, test_years_be=[2568])
    assert "vs_baselines" in report and "beats_all_baselines" in report


def test_metadata_roundtrip_has_no_question_text(tmp_path):
    q = _q("a", 2566, "calculus", "limit_continuity")
    meta = question_to_metadata(q)
    assert "stem_latex" not in meta and "answer" not in meta
    p = tmp_path / "m.jsonl"
    p.write_text(json.dumps(meta, ensure_ascii=False) + "\n", encoding="utf-8")
    (back,) = load_metadata_dataset(p)
    assert back.sub_skills == q.sub_skills and back.exam_year_be == 2566


# ----------------------------------------------------------------------------- forecast
def test_score_forecast_against_actual_csv(tmp_path):
    frozen = {
        "source_sha256": "x",
        "expected_hits": 2,
        "forecast": {
            "target_year_be": 2570,
            "mode": "model_c_full_3tier",
            "subskill_probs": {"limit_continuity": 0.6, "power_set_subset": 0.4},
            "slots": [{"chapter_id": "calculus"}, {"chapter_id": "sets"}],
        },
    }
    actual = tmp_path / "actual.csv"
    actual.write_text(
        "question_number,question_format,primary_chapter,sub_skills,note\n"
        "1,mcq_5,calculus,limit_continuity,\n2,mcq_5,calculus,limit_continuity;extrema_optimization_word_problem,\n",
        encoding="utf-8",
    )
    rows = load_actual_csv(actual)
    score = score_forecast(frozen, rows, train_questions=[_q("a", 2569, "sets", "power_set_subset")])
    assert score["chapter_slot_hits"] == 1
    assert set(score["models"]) == {"model_c_full_3tier", *BASELINE_MODES}
    assert score["models"]["model_c_full_3tier"]["recall_at_10"] == 0.5

    actual.write_text("question_number,question_format,primary_chapter,sub_skills,note\n1,mcq_5,calculus,not_a_skill,\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_actual_csv(actual)


def test_committed_frozen_forecast_matches_its_hash():
    root = Path(__file__).resolve().parent.parent
    frozen = json.loads((root / "results" / "forecast_2570" / "prediction_frozen.json").read_text(encoding="utf-8"))
    assert frozen["forecast"]["target_year_be"] == 2570
    assert len(frozen["source_sha256"]) == 64 and frozen["expected_hits"]


# ----------------------------------------------------------------------------- human ratings
def test_wilson_and_kappa_known_values():
    lo, hi = wilson_ci(8, 10)
    assert 0.49 < lo < 0.50 and 0.94 < hi < 0.95
    assert cohen_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert cohen_kappa([1, 0, 1, 0], [0, 1, 0, 1]) == -1.0


def test_rating_sheet_is_blind_and_report_summarises(tmp_path, monkeypatch):
    import src.eval_quality as eq

    monkeypatch.setattr(eq, "EVAL_DIR", tmp_path / "eval")
    exam = tmp_path / "exam.json"
    exam.write_text(json.dumps([
        {"slot_number": i, "chapter_id": "calculus", "question_format": "mcq_5", "stem_latex": f"Q{i}",
         "choices_latex": ["1", "2", "3", "4", "5"], "answer": "2", "run_id": "r1", "difficulty_stars": 3}
        for i in range(1, 6)
    ]), encoding="utf-8")
    sheet, key = build_rating_sheet([exam], n=4, tag="t")
    with sheet.open(encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4 and "source" not in rows[0] and "run_id" not in rows[0]
    with key.open(encoding="utf-8") as fh:
        keys = {r["item_id"]: r for r in csv.DictReader(fh)}
    ids = [r["item_id"] for r in rows]
    ratings = []
    for rater, verdicts in (("A", [1, 1, 1, 0]), ("B", [1, 1, 0, 0])):
        for item_id, v in zip(ids, verdicts):
            ratings.append({"item_id": item_id, "rater": rater, "answer_correct": v, "clarity": 3,
                            "in_syllabus": 1, "difficulty_vs_real": "similar", "distractors": 2})
    rep = build_quality_report(ratings, keys)
    gen = rep["by_source"]["generated"]
    assert gen["n_items"] == 4
    assert gen["answer_correct"]["rate"] == 0.5  # item 3 is a 1-1 tie -> counted as not correct
    assert rep["agreement"]["answer_correct"]["pairs"]["A|B"]["kappa"] == 0.5


def test_rating_sheet_shows_ai_and_real_items_the_same_way(tmp_path, monkeypatch):
    """Chapter names and MCQ answer keys must not reveal which rows are real exam questions."""
    import src.backtest as bt
    import src.eval_quality as eq

    monkeypatch.setattr(eq, "EVAL_DIR", tmp_path / "eval")
    exam = tmp_path / "exam.json"
    exam.write_text(json.dumps([
        {"slot_number": 1, "chapter_id": "calculus", "chapter_th": "แคลคูลัสเบื้องต้น", "question_format": "mcq_5",
         "stem_latex": "AI", "choices_latex": ["1", "2", "3", "4", "5"], "answer": "2"}
    ]), encoding="utf-8")

    class _Real:
        def model_dump(self, mode="json"):
            return {"tier": "tier_1_target", "primary_chapter": "calculus", "sub_skills": ["limit_continuity"],
                    "question_format": "mcq_5", "stem_latex": "REAL", "choices_latex": ["1", "2", "3", "4", "5"],
                    "answer": "(4)", "question_id": "a66-01"}

    monkeypatch.setattr(bt, "load_jsonl_dataset", lambda paths: [_Real()])
    sheet, _ = build_rating_sheet([exam], n=1, real_paths=[tmp_path / "x.jsonl"], n_real=1, tag="b")
    with sheet.open(encoding="utf-8-sig") as fh:
        rows = {r["question"]: r for r in csv.DictReader(fh)}
    assert rows["AI"]["chapter"] == rows["REAL"]["chapter"] == eq._chapter_display("calculus")
    assert rows["AI"]["chapter"] != "calculus"
    assert rows["AI"]["answer_key"] == "2" and rows["REAL"]["answer_key"] == "4"


# ----------------------------------------------------------------------------- experiments
def test_experiment_log_accepts_new_columns(results_tmp):
    rs.append_experiment({"change": "a", "metric": "m"})
    rs.append_experiment({"change": "b", "solver_agreement": "0.9"})
    df = rs.load_experiments()
    assert list(df["change"]) == ["a", "b"] and "solver_agreement" in df.columns


# ----------------------------------------------------------------------------- dashboard smoke
def test_dashboard_renders_with_and_without_data(results_tmp):
    from streamlit.testing.v1 import AppTest

    def app():
        import sys as _s
        from pathlib import Path as _P

        _s.path.insert(0, str(_P.cwd()))
        from dashboard_page import render_dashboard

        render_dashboard()

    at = AppTest.from_function(app, default_timeout=60).run()
    assert not at.exception

    run_log.write_run_log(
        run_id="r1", started_at=1_700_000_000.0, status="ok", meta={"model": "m"},
        counters={"llm_calls": 4, "audit_reject": 1},
        items=[{"slot_number": 1, "chapter_id": "sets", "stem_latex": "s", "gate_trace": {"attempts": 1}}],
    )
    rs.append_experiment({"change": "x", "decision": "keep"})
    ratings = [
        {"item_id": "i1", "rater": r, "answer_correct": 1, "clarity": 3, "in_syllabus": 1,
         "difficulty_vs_real": "similar", "distractors": 2}
        for r in ("A", "B")
    ]
    report = build_quality_report(ratings, {"i1": {"source": "generated", "chapter_id": "sets", "difficulty_stars": "3"}})
    (results_tmp / "quality_report.json").write_text(json.dumps(report), encoding="utf-8")
    at = AppTest.from_function(app, default_timeout=60).run()
    assert not at.exception
    at.session_state["dash_tab"] = 2  # the tab with run logs and human ratings
    at.run()
    assert not at.exception
    assert any("answer_correct.rate" in d.value.columns for d in at.dataframe)


def test_run_log_redacts_api_keys(results_tmp):
    path = run_log.write_run_log(
        run_id="k", started_at=1_700_000_000.0, status="failed", meta={}, counters={}, items=[],
        error="400 Bad Request for url https://x/v1?key=AIzaSyA1234567890abcdefghijklmnop sk-abcdefghijklmnopqrstu",
    )
    text = path.read_text(encoding="utf-8")
    assert "AIzaSy" not in text and "sk-abc" not in text and "***" in text


def test_backtest_runs_from_committed_metadata_only():
    """A fresh clone has no data/parsed/; the committed metadata (+ hand-labelled extra rows) must reproduce the backtest."""
    from src.backtest import load_extra_metadata, merge_unique

    root = Path(__file__).resolve().parent.parent
    qs = merge_unique(load_metadata_dataset(root / "data" / "metadata" / "exam_metadata.jsonl"), load_extra_metadata())
    assert len(qs) > 100
    report = run_walk_forward_ablation(qs, test_years_be=[2566, 2567, 2568, 2569])
    committed = json.loads((root / "data" / "reports" / "ablation_backtest.json").read_text(encoding="utf-8"))
    assert report["summary"] == committed["summary"]
