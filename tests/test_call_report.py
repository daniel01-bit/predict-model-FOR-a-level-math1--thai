"""call-report: LLM calls by model and role, gate rates and time per run, from run logs."""

from __future__ import annotations

import json
import time

from src import call_report, llm_router, run_log
from src.pipeline import main as pipeline_main


def _write(out_dir, counters, items, meta, calls_by_model=None):
    return run_log.write_run_log(
        run_id=run_log.new_run_id(),
        started_at=time.time() - 30,
        status="ok",
        meta=meta,
        counters=counters,
        items=items,
        out_dir=out_dir,
        calls_by_model=calls_by_model,
    )


def test_roles_are_recorded_per_model(tmp_path, monkeypatch):
    class FakeModels:
        def generate_content(self, **kw):
            class R:
                text = '{"x": 1}'
            return R()

    class FakeClient:
        models = FakeModels()

    from pydantic import BaseModel

    class S(BaseModel):
        x: int

    monkeypatch.setattr(llm_router, "_get_gemini_client", lambda key, ms: FakeClient())
    monkeypatch.setattr(llm_router, "_pace_dispatch", lambda *_: None)
    with llm_router.scoped_api_keys({"gemini": "AIza-test-key-000000000000"}, allow_ollama=False):
        with run_log.track_run() as stats:
            with run_log.llm_role("generate"):
                llm_router.generate_structured_json("gemini", "gen-model", "p", S)
            with run_log.llm_role("audit"):
                llm_router.generate_structured_json("gemini", "audit-model", "p", S)
                llm_router.generate_structured_json("gemini", "audit-model", "p", S)
            llm_router.generate_structured_json("gemini", "gen-model", "p", S)
    c = stats.snapshot()
    assert c["llm_calls"] == 4
    assert c["llm_calls_generate"] == 1 and c["llm_calls_audit"] == 2 and c["llm_calls_other"] == 1
    assert stats.calls_snapshot() == {
        "gemini:gen-model": {"generate": 1, "other": 1},
        "gemini:audit-model": {"audit": 2},
    }


def test_call_report_sums_models_roles_and_gates(tmp_path):
    d = tmp_path / "runs"
    items = [{"slot_number": i, "stem_latex": "x", "gate_trace": {"attempts": 1 if i < 9 else 2}} for i in range(10)]
    _write(
        d,
        {"llm_calls": 8, "sympy_fail": 2, "audit_reject": 1, "seed_code_swap": 1, "solo_attempts": 3},
        items,
        {"provider": "gemini", "model": "flash", "prompt_version": "A"},
        calls_by_model={"gemini:flash": {"generate": 2, "repair": 3}, "gemini:lite": {"audit": 3}},
    )
    # Old-format log: only a total.
    _write(d, {"llm_calls": 6}, items, {"provider": "gemini", "model": "flash", "prompt_version": "old"}, calls_by_model={})
    rep = call_report.call_report(d, group_by="prompt_version")
    a = rep["groups"]["A"]
    assert a["items"] == 10 and a["llm_calls_per_run"] == 8
    assert a["calls_by_model"]["gemini:flash"]["generate"] == 2
    assert a["calls_by_model"]["gemini:lite"]["audit"] == 3
    assert a["gates"]["sympy_fail"] == {"count": 2, "per_100_items": 20.0}
    assert a["gates"]["seed_code_swap"]["count"] == 1
    assert "solo_attempts" not in a["gates"]
    assert a["first_try_pass_rate"] == 0.9
    old = rep["groups"]["old"]
    assert old["calls_by_model"] == {"gemini:flash": {"total": 6, "per_run": 6.0, "unknown": 6}}
    assert rep["all"]["runs_ok"] == 2 and rep["all"]["items"] == 20
    md = call_report.render_markdown(rep)
    assert "gemini:lite" in md and "sympy_fail" in md


def test_call_report_cli_empty_dir_and_json(tmp_path, capsys):
    out = tmp_path / "rep.json"
    assert pipeline_main(["call-report", "--dir", str(tmp_path / "none"), "--json", str(out)]) == 0
    assert "No successful runs" in capsys.readouterr().out
    assert json.loads(out.read_text(encoding="utf-8"))["all"]["runs"] == 0
