"""Dashboard data (src/dashboard_data.py) and the Streamlit page that draws it."""

import json

import pandas as pd
import pytest

from src import dashboard_data as dd
from src import results_store as rs
from src import run_log


@pytest.fixture
def results_tmp(tmp_path, monkeypatch):
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path))
    return tmp_path


def _run(i, seconds, attempts, status="ok", counters=None, error=None):
    run_log.write_run_log(
        run_id=f"r{i}", started_at=1_700_000_000.0 + i * 3600, status=status, meta={"model": "m"},
        counters=counters or {}, error=error,
        items=[{"slot_number": n, "chapter_id": "sets", "stem_latex": "s", "gate_trace": {"attempts": a}}
               for n, a in enumerate(attempts, 1)],
    )
    path = next(run_log.runs_dir().glob(f"*_r{i}.jsonl"))
    lines = path.read_text(encoding="utf-8").splitlines()
    rec = json.loads(lines[0]) | ({"seconds_per_item": seconds} if attempts else {})
    path.write_text("\n".join([json.dumps(rec), *lines[1:]]) + "\n", encoding="utf-8")


# ----------------------------------------------------------------------------- committed results
def test_every_chapter_and_skill_has_a_thai_label():
    syllabus = json.loads(dd.SYLLABUS_PATH.read_text(encoding="utf-8"))
    chapters = [c for s in syllabus["strands"] for c in s["chapters"]]
    assert {c["id"] for c in chapters} == set(dd.CHAPTER_TH)
    assert {k for c in chapters for k in c["sub_skills"]} == set(dd.SKILL_TH)


def test_forecast_view_matches_the_frozen_file():
    view = dd.forecast_view()
    frozen = rs.load_forecast_bundle(view["year"])["frozen"]["forecast"]
    chapters = [c for g in view["groups"] for c in g["chapters"]]
    assert sum(len(c["slots"]) for c in chapters) == len(frozen["slots"]) == 30
    assert view["years"] == [2565, 2566, 2567, 2568, 2569]
    assert [sum(c["past"][i] for c in chapters) for i in range(5)] == [30] * 5  # full real papers
    most = max(len(c["slots"]) for c in chapters)
    assert all(c["name"] in view["title"] for c in chapters if len(c["slots"]) == most)
    assert (view["frozen_date"], view["frozen_time"]) == ("2 ธ.ค. 2569", "20:50")  # Bangkok time


def test_scored_forecast_adds_real_counts(results_tmp):
    from src.forecast_record import score_forecast

    src = rs.PROJECT_ROOT / "results" / "forecast_2570" / "prediction_frozen.json"
    d = results_tmp / "forecast_2570"
    d.mkdir()
    (d / src.name).write_bytes(src.read_bytes())
    assert dd.forecast_view()["score"] is None
    actual = [{"primary_chapter": "sets", "sub_skills": ["power_set_subset"]}] * 2
    score = score_forecast(json.loads(src.read_text(encoding="utf-8")), actual)
    (d / "score.json").write_text(json.dumps(score), encoding="utf-8")
    view = dd.forecast_view()
    real = {c["id"]: c["actual"] for g in view["groups"] for c in g["chapters"]}
    assert real["sets"] == 2 and real["calculus"] == 0 and view["score"]["n"] == 2


# ----------------------------------------------------------------------------- headlines follow the data
def _backtest(ours, plain, uniform):
    modes = {"ours": ours, "raw_frequency_tier1": plain, "naive_uniform": uniform}
    years = [2566 + i for i in range(len(ours))]
    return {
        "test_years_be": years, "winner_mode": "ours",
        "folds": [{"mode": m, "test_year_be": y, "brier_score": v} for m, vs in modes.items() for y, v in zip(years, vs)],
        "summary": {m: {"mean_brier_score": sum(v) / len(v), "mean_chapter_slot_hits": 26} for m, v in modes.items()},
    }


def test_backtest_headline_counts_wins_and_admits_losses():
    won = dd.backtest_view(_backtest([0.2, 0.2], [0.21, 0.22], [0.19, 0.3]))
    assert won["wins"] == 2 and "ทุกปี" in won["title"] and won["lost_to_uniform"] == [2566]
    mixed = dd.backtest_view(_backtest([0.2, 0.3], [0.21, 0.22], [0.3, 0.4]))
    assert mixed["wins"] == 1 and "1 จาก 2 ปี" in mixed["title"]
    assert mixed["lo"] <= 0.2 and mixed["hi"] >= 0.4
    assert dd.backtest_view(None) is None


def test_runs_headline_trend_and_metric_discovery(results_tmp):
    assert dd.runs_view(*rs.load_run_logs()) is None
    for i in range(6):
        _run(i, seconds=10 - i, attempts=[1, 1] if i >= 3 else [1, 2], counters={"my_new_gate": i})
    view = dd.runs_view(*rs.load_run_logs())
    assert view["title"] == "สร้างเร็วขึ้น และผ่านรอบแรกมากขึ้น"
    metrics = {m["name"]: m["values"] for m in view["metrics"]}
    assert metrics["my_new_gate"] == [0, 1, 2, 3, 4, 5]
    assert metrics["ผ่านตั้งแต่รอบแรก"] == [50, 50, 50, 100, 100, 100]


def test_runs_headline_says_when_it_got_worse(results_tmp):
    for i in range(6):
        _run(i, seconds=5 + i, attempts=[1, 2] if i >= 3 else [1, 1])
    assert dd.runs_view(*rs.load_run_logs())["title"] == "สร้างช้าลง และผ่านรอบแรกน้อยลง"


def test_funnel_ignores_failed_runs_and_does_not_double_count_copies(results_tmp):
    _run(1, 5, [1, 1, 1], counters={"audit_reject": 2, "sympy_fail": 1, "anti_copy_reject": 1,
                                    "seed_first_reject_anti_copy": 1, "seed_first_reject_key": 1})
    _run(2, 5, [], status="failed", counters={"audit_reject": 9}, error="boom")
    view = dd.runs_view(*rs.load_run_logs())
    assert [n for _, n in view["gates"]] == [8, 5, 3]
    assert view["failed"]["count"] == 1 and view["failed"]["text"] == "boom"
    json.dumps(view, allow_nan=False)  # missing values must be null, not NaN


# ----------------------------------------------------------------------------- user voice and experiments
def test_voice_view_never_carries_comments():
    ratings = [{"stars": 4, "mode": "question", "difficulty_level": 3, "timestamp": "2026-12-04T09:27:37",
                "item_label": "ข้อเดี่ยว • จำนวนจริงและพหุนาม (rational_inequalities)", "comment": "SECRET"}]
    reports = [{"chapter_id": "sets", "category": "เฉลยผิด", "timestamp": "2026-12-05T16:00", "comment": "SECRET"}]
    view = dd.voice_view(ratings, reports, now_year=2026)
    assert view["reviews"][0] | {} == {"mode": "question", "level": 3, "stars": 4, "name": "จำนวนจริง",
                                       "sub": "อสมการเศษส่วน", "when": "4 ธ.ค. 09:27"}
    assert view["reports"]["latest"]["when"] == "5 ธ.ค."
    assert "SECRET" not in json.dumps(view, ensure_ascii=False)


def test_experiments_view_lists_new_columns_and_old_years():
    df = pd.DataFrame([{"date": "2026-12-02", "change": "a", "decision": "", "solver_agreement": "0.9"}])
    row = dd.experiments_view(df, now_year=2027)[0]
    assert row["date"] == "2 ธ.ค. 2569" and row["decision"] == "none"
    assert ["solver_agreement", "0.9"] in row["extra"]


# ----------------------------------------------------------------------------- Streamlit page
def _app():
    import sys as _s
    from pathlib import Path as _P

    _s.path.insert(0, str(_P.cwd()))
    from dashboard_page import render_dashboard

    render_dashboard()


@pytest.mark.parametrize("tab", range(5))
def test_every_tab_renders_with_logs(results_tmp, tab):
    from streamlit.testing.v1 import AppTest

    _run(1, 5, [1, 2], counters={"llm_calls": 3})
    path = next(run_log.runs_dir().glob("*_r1.jsonl"))
    first, rest = path.read_text(encoding="utf-8").split("\n", 1)
    rec = json.loads(first) | {"llm_calls_by_model": {"g:m": {"generate": 3}}, "new_label": "x"}
    path.write_text(json.dumps(rec) + "\n" + rest, encoding="utf-8")
    at = AppTest.from_function(_app, default_timeout=60)
    at.session_state["dash_tab"] = tab
    at.run()
    assert not at.exception
    if tab == 2:
        assert "new_label" in at.selectbox(key="dash_run_group").options  # new text columns can be grouped by
    assert bool(at.expander) == (tab != 0)


def test_unreadable_upload_is_dropped_instead_of_breaking_the_page(results_tmp):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_function(_app, default_timeout=60)
    at.session_state["dash_tab"] = 2
    at.session_state["dash_run_uploads"] = [("bad.jsonl", b'{"type": "run", "no_run_id": 1}\n')]
    at.run()
    assert not at.exception and at.error
    assert "dash_run_uploads" not in at.session_state
