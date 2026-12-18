"""Plan B step 5: client rate limiter, batch repair, audit pipelined with generation, batch-size flag."""

from __future__ import annotations

import threading

import pytest

from src import generator, rate_limiter, run_log
from src.call_report import call_report
from src.frequency_forecaster import ExamSlot
from src.schema import QuestionFormat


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


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in ("LLM_RPM", "LLM_RPM_GEMINI", "LLM_RPM_OPENAI", "BATCH_REPAIR", "PIPELINE_AUDIT",
              "EXPERIMENT_GEN_BATCH", "AUDIT_BATCH_SIZE"):
        monkeypatch.delenv(k, raising=False)


# --- rate limiter ---------------------------------------------------------------------------------

class FakeClock:
    def __init__(self):
        self.t = 1000.0
        self.slept: list[float] = []

    def __call__(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.slept.append(s)
        self.t += s


def test_default_is_12_rpm_and_env_overrides(monkeypatch):
    assert rate_limiter.rpm_for("gemini") == 12
    assert rate_limiter.rpm_for("ollama") == 0
    monkeypatch.setenv("LLM_RPM", "8")
    assert rate_limiter.rpm_for("gemini") == 8
    monkeypatch.setenv("LLM_RPM_GEMINI", "0")
    assert rate_limiter.rpm_for("gemini") == 0 and rate_limiter.rpm_for("openai") == 8


def test_thirteenth_request_waits_for_the_window():
    clk = FakeClock()
    lim = rate_limiter.RateLimiter(clock=clk, sleep=clk.sleep)
    with run_log.track_run() as stats:
        for _ in range(12):
            assert lim.acquire("gemini", "m", "key-a", rpm=12) == 0.0
        waited = lim.acquire("gemini", "m", "key-a", rpm=12)
    assert waited == pytest.approx(60.0)
    snap = stats.snapshot()
    assert snap["rate_limit_waits"] == 1 and snap["rate_limit_wait_ms"] == 60000


def test_buckets_are_per_model_and_per_key():
    clk = FakeClock()
    lim = rate_limiter.RateLimiter(clock=clk, sleep=clk.sleep)
    for _ in range(3):
        lim.acquire("gemini", "writer", "key-a", rpm=3)
    # other model and other visitor's key are not slowed down
    assert lim.acquire("gemini", "auditor", "key-a", rpm=3) == 0.0
    assert lim.acquire("gemini", "writer", "key-b", rpm=3) == 0.0
    assert lim.acquire("gemini", "writer", "key-a", rpm=3) > 0
    assert "key-a" not in str(lim._windows)  # only a hash of the key is kept


def test_limiter_is_thread_safe():
    clk = FakeClock()
    lock = threading.Lock()

    def sleep(s):
        with lock:
            clk.t += s

    lim = rate_limiter.RateLimiter(clock=clk, sleep=sleep)
    threads = [threading.Thread(target=lim.acquire, args=("gemini", "m", "k"), kwargs={"rpm": 5}) for _ in range(5)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(lim._windows[("gemini", "m", rate_limiter.key_fingerprint("k"))]) == 5


def test_limiter_respects_cancel():
    from src.llm_router import JobCancelledError

    lim = rate_limiter.RateLimiter()
    lim.acquire("gemini", "m", "k", rpm=1)
    ev = threading.Event()
    ev.set()
    with pytest.raises(JobCancelledError):
        lim.acquire("gemini", "m", "k", rpm=1, cancel_event=ev)


def test_router_takes_a_slot_before_each_gemini_request(monkeypatch):
    from src import llm_router

    seen = []
    monkeypatch.setattr(llm_router.GLOBAL_LIMITER, "acquire", lambda *a, **k: seen.append(a) or 0.0)
    monkeypatch.setattr(llm_router, "get_api_key", lambda p: "secret")

    class Resp:
        text = '{"audits": []}'

    class Models:
        def generate_content(self, **kw):
            return Resp()

    class Client:
        models = Models()

    monkeypatch.setattr(llm_router, "_get_gemini_client", lambda *a: Client())
    llm_router.generate_structured_json("gemini", "gemini-x", "p", generator.LogicAuditBatch)
    assert seen == [("gemini", "gemini-x", "secret")]


# --- batch repair ---------------------------------------------------------------------------------

def test_failed_items_of_a_chunk_are_repaired_in_one_call(monkeypatch):
    calls = {"batch": [], "solo": []}

    def fake_draft_batch(slots, *a, repair_notes=None, **k):
        calls["batch"].append((tuple(s.slot_number for s in slots), dict(repair_notes or {})))
        return generator._BatchDraft(slots=list(slots), ctxs={}, seed_by_slot={}, passed=[(s, None, None) for s in slots],
                                     seen_stems=[], used_archetypes=set())

    def fake_accept(pending, *a, **k):
        # slot 3 is still rejected after the batch repair
        return {sl.slot_number: {"slot_number": sl.slot_number} for _, sl, _, _ in pending if sl.slot_number != 3}

    def fake_solo(slot, *a, **k):
        assert k.get("call_role") == "repair"
        calls["solo"].append(slot.slot_number)
        return {"slot_number": slot.slot_number, "stem_latex": "x"}

    monkeypatch.setattr(generator, "_draft_batch", fake_draft_batch)
    monkeypatch.setattr(generator, "_accept_audited", fake_accept)
    monkeypatch.setattr(generator, "generate_verified_slot", fake_solo)
    notes = {1: ("KEY_MISMATCH", "answer 5 != seed 6"), 3: ("NUMBERS_CHANGED", "missing 7")}
    with run_log.track_run() as stats:
        out = generator._repair_missing([_slot(1), _slot(2), _slot(3)], {}, [], "gemini", "m", None, set(), 1, [],
                                        notes=notes)
    assert sorted(out) == [1, 2, 3]
    assert len(calls["batch"]) == 1 and calls["batch"][0][0] == (1, 2, 3)
    assert calls["batch"][0][1][1] == ("KEY_MISMATCH", "answer 5 != seed 6")
    assert calls["solo"] == [3]
    snap = stats.snapshot()
    assert snap["batch_repair_calls"] == 1 and snap["batch_repair_fixed"] == 2


def test_batch_repair_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("BATCH_REPAIR", "0")
    monkeypatch.setattr(generator, "_draft_batch", lambda *a, **k: pytest.fail("no batch repair"))
    monkeypatch.setattr(generator, "generate_verified_slot", lambda slot, *a, **k: {"slot_number": slot.slot_number})
    out = generator._repair_missing([_slot(1), _slot(2)], {}, [], "openai", "m", None, set(), 1, [])
    assert sorted(out) == [1, 2]


def test_repair_prompt_carries_category_and_reason_and_is_counted_as_repair(monkeypatch):
    seen = {}

    def fake_llm(provider, model, prompt, schema_cls, **kw):
        seen["prompt"], seen["role"] = prompt, run_log.current_llm_role()
        raise ValueError("stop here")

    monkeypatch.setattr(generator, "generate_structured_json", fake_llm)
    bd = generator._draft_batch([_slot(1), _slot(2)], {}, [], "gemini", "m",
                                repair_notes={1: ("KEY_MISMATCH", "answer 5 != seed 6")})
    assert "รอบก่อนไม่ผ่าน [KEY_MISMATCH]: answer 5 != seed 6" in seen["prompt"]
    assert seen["role"] == "repair"
    assert bd.failures[1][0] == "OTHER" and bd.passed == []


# --- audit pipelined with generation -------------------------------------------------------------

def _run_exam(monkeypatch, tmp_path, n_slots=20, batch=5):
    order: list[str] = []
    audited_early = threading.Event()
    lock = threading.Lock()

    def fake_draft_batch(slots, *a, **k):
        first = slots[0].slot_number
        if first == 11:  # third chunk: give a pipelined audit the chance to start first
            audited_early.wait(3.0)
        with lock:
            order.append(f"gen{first}")
        return generator._BatchDraft(slots=list(slots), ctxs={}, seed_by_slot={}, passed=[(s, None, None) for s in slots],
                                     seen_stems=[], used_archetypes=set())

    def fake_accept(pending, *a, **k):
        with lock:
            order.append(f"audit{len(pending)}")
        audited_early.set()
        return {sl.slot_number: {"slot_number": sl.slot_number} for _, sl, _, _ in pending}

    monkeypatch.setattr(generator, "_draft_batch", fake_draft_batch)
    monkeypatch.setattr(generator, "_accept_audited", fake_accept)
    monkeypatch.setattr(generator, "render_mock_exam_markdown", lambda r: "")
    monkeypatch.setattr(generator, "check_cancelled", lambda ev: None)
    res = generator._generate_mock_exam_impl(
        [_slot(i) for i in range(1, n_slots + 1)], {}, [], tmp_path / "e.json", tmp_path / "e.md", None,
        "gemini", "m", 1, batch, None, False, None, None, 1,
    )
    assert [r["slot_number"] for r in res] == list(range(1, n_slots + 1))
    return order


def test_audit_of_first_chunks_runs_before_later_chunks_finish(monkeypatch, tmp_path):
    monkeypatch.setenv("AUDIT_BATCH_SIZE", "10")
    order = _run_exam(monkeypatch, tmp_path)
    assert order.index("audit10") < order.index("gen11")
    assert [o for o in order if o.startswith("audit")] == ["audit10", "audit10"]  # same number of audit calls


def test_pipeline_off_audits_after_all_generation(monkeypatch, tmp_path):
    monkeypatch.setenv("AUDIT_BATCH_SIZE", "10")
    monkeypatch.setenv("PIPELINE_AUDIT", "0")
    order = _run_exam(monkeypatch, tmp_path)
    assert order[:4] == ["gen1", "gen6", "gen11", "gen16"]
    assert order[4:] == ["audit20"]  # one call; audit_items splits it into 10 + 10 itself


# --- experiment: generation batch 10 ---------------------------------------------------------------

def test_gen_batch_10_is_opt_in_only(monkeypatch):
    assert generator.experiment_gen_batch() is None
    assert generator.effective_batch_size("gemini", None, 1) == 5
    monkeypatch.setenv("EXPERIMENT_GEN_BATCH", "10")
    assert generator.effective_batch_size("gemini", None, 1) == 10
    assert generator.effective_batch_size("gemini", None, 2) == 3  # level 2/3 cap stays
    assert generator.effective_batch_size("ollama", None, 1) == 1
    assert generator.effective_batch_size("gemini", 4, 1) == 4  # explicit wins
    monkeypatch.setenv("EXPERIMENT_GEN_BATCH", "50")
    assert generator.effective_batch_size("gemini", None, 1) == generator.MAX_GEN_BATCH


def test_call_report_groups_by_batch_size_and_shows_rate_limit_wait(tmp_path):
    import json

    runs = [
        {"type": "run", "run_id": "a", "status": "ok", "n_items": 30, "gen_batch_size": 5, "n_llm_calls": 12,
         "n_fail_json_invalid": 1, "n_rate_limit_wait_ms": 4000, "duration_s": 60},
        {"type": "run", "run_id": "b", "status": "ok", "n_items": 30, "gen_batch_size": 10, "n_llm_calls": 9,
         "n_fail_json_invalid": 4, "n_rate_limit_wait_ms": 0, "duration_s": 50},
    ]
    (tmp_path / "r.jsonl").write_text("\n".join(json.dumps(r) for r in runs), encoding="utf-8")
    rep = call_report(tmp_path, group_by="gen_batch_size")
    assert rep["groups"]["10"]["gates"]["fail_json_invalid"]["per_100_items"] == pytest.approx(13.33)
    assert rep["groups"]["5"]["rate_limit_wait_s_per_run"] == 4.0
    assert "rate_limit_wait_ms" not in rep["all"]["gates"]
