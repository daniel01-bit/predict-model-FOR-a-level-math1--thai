"""End-to-end checks of the Streamlit app with a fake generator (no network, no API calls)."""

from __future__ import annotations

from pathlib import Path

import pytest

from src import llm_router
from src.llm_router import get_ai_activity, get_quota_status, scoped_api_keys

testing = pytest.importorskip("streamlit.testing.v1")
APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")
KEY = {"gemini": "AIza-FAKE-KEY-FOR-TESTS-0000"}


@pytest.fixture
def calls(monkeypatch):
    """Replace generation, PDF printing and rating storage; record what the app asked for."""
    log: dict[str, list] = {"slots": [], "ratings": []}
    monkeypatch.setattr(llm_router, "_ENV_LOADED", True)
    for spec in llm_router.PROVIDER_CATALOG.values():
        monkeypatch.delenv(spec["env_var"], raising=False)

    def fake_generate(slots, on_progress, **_kw):
        if log.get("fail"):
            raise RuntimeError("503 UNAVAILABLE")
        log["slots"].append(slots)
        on_progress(0, len(slots), slots[0])
        return [
            {
                "slot_number": s.slot_number, "chapter_id": s.chapter_id, "chapter_th": s.chapter_id,
                "sub_skill_id": s.sub_skill_id, "question_format": "mcq_5", "stem_latex": f"โจทย์ {i} จงหา $x$",
                "choices_latex": ["1", "2", "3", "4", "5"], "answer": "2", "solution_steps_th": "x = 2",
                "key_trap": "", "difficulty_stars": 3, "sympy_computed_answer": "2",
            }
            for i, s in enumerate(slots)
        ]

    def no_browser(**_kw):
        raise RuntimeError("no browser")

    monkeypatch.setattr("src.generator.generate_mock_exam", fake_generate)
    monkeypatch.setattr("src.pdf_renderer.render_exam_bundle", no_browser)
    monkeypatch.setattr("src.ratings.record_rating", lambda **kw: log["ratings"].append(kw))
    return log


def _app(keys=None):
    at = testing.AppTest.from_file(APP, default_timeout=60)
    at.session_state["user_api_keys"] = dict(keys or {})
    return at.run()


def _click(at, label: str):
    btn = next(b for b in at.button if label in b.label)
    return btn.click().run()


def _start_question(at):
    at.button(key="pill_question").click().run()
    return _click(at, "สร้างข้อสอบระดับ")


def test_next_question_starts_blank_and_unrated(calls):
    at = _start_question(_app(KEY))
    at.radio[0].set_value(3).run()
    _click(at, "ตรวจคำตอบ")
    assert any("ยังไม่ถูก" in e.value for e in at.error)
    at.button(key=next(b.key for b in at.button if (b.key or "").startswith("rate_star_off_5"))).click().run()
    first = at.session_state["last_result"]["job_id"]

    at.button(key="next_question").click().run()
    assert not at.exception
    assert at.session_state["last_result"]["job_id"] != first
    assert at.radio[0].value is None  # was: the previous question's choice stayed selected
    assert not at.error  # and no leftover verdict
    assert not [b for b in at.button if b.label == "★"]  # was: same-minute questions shared one rating
    assert calls["ratings"][0]["job_id"] == first
    assert (calls["ratings"][0]["provider"], calls["ratings"][0]["model"]) == ("gemini", "gemini-3.5-flash-lite")


def test_chapter_choice_is_used_and_kept_for_the_next_question(calls):
    at = _app(KEY)
    at.button(key="pill_question").click().run()
    at.selectbox(key="chapter_choice").set_value("matrices").run()
    _click(at, "สร้างข้อสอบระดับ")
    at.button(key="next_question").click().run()
    assert [s[0].chapter_id for s in calls["slots"]] == ["matrices", "matrices"]


def test_failed_next_question_keeps_the_current_one(calls):
    at = _start_question(_app(KEY))
    before = at.session_state["last_result"]["job_id"]
    calls["fail"] = True
    at.button(key="next_question").click().run()
    assert at.error and not at.exception
    at.button(key="gen_back_after_error").click().run()
    assert at.session_state["last_result"]["job_id"] == before and at.radio


def test_adding_a_key_does_not_switch_the_model(calls):
    at = _app({"openai": "sk-test-0000000000000000"})
    at.selectbox(key="model_selector").set_value("openai|o4-mini").run()
    at.session_state["user_api_keys"] = {**KEY, "openai": "sk-test-0000000000000000"}
    at.run()
    assert at.selectbox(key="model_selector").value == "openai|o4-mini"


def test_mini_test_survives_a_trip_home_and_another_question(calls):
    at = _app(KEY)
    at.button(key="pill_mini").click().run()
    _click(at, "สร้างข้อสอบระดับ")
    assert any("PDF ไม่สำเร็จ" in w.value for w in at.warning)  # no browser: the exam still opens
    at.button(key="exam_start").click().run()
    at.radio[0].set_value(2).run()
    at.button(key="ex_next").click().run()
    assert at.radio[0].value is None
    at.button(key="ex_prev").click().run()
    assert at.radio[0].value == 2
    at.button(key="back_from_exam").click().run()
    _start_question(at)
    at.button(key="back_from_question").click().run()
    _click(at, "ทำค้างไว้ 1/15")
    assert at.session_state["view"] == "exam" and at.radio[0].value == 2


def test_sample_exam_works_without_a_key_from_start_to_retry(calls):
    at = _app()
    at.button(key="pill_sample").click().run()
    at.button(key="exam_start").click().run()
    at.radio[0].set_value(3).run()  # correct
    at.button(key="ex_next").click().run()
    at.radio[0].set_value(1).run()  # wrong
    at.button(key="exam_submit").click().run()
    at.button(key="submit_yes").click().run()
    assert not at.exception
    assert any('rp-score">3<small> / 51' in m.value for m in at.markdown)
    assert all(b.disabled for b in at.button if (b.key or "").startswith("practice_"))
    at.button(key="retry_missed").click().run()
    assert at.session_state["view"] == "exam"
    assert at.session_state["last_result"]["attempt"]["slots"] == list(range(2, 16))
    assert at.session_state["last_result"]["history"] == [(3, 51)]
    assert calls["slots"] == []  # not one generation call


def test_time_up_submits_the_exam(calls):
    at = _app()
    at.button(key="pill_sample").click().run()
    at.button(key="exam_start").click().run()
    at.session_state["last_result"]["attempt"]["deadline"] = 1.0
    at.run()
    assert at.session_state["last_result"]["attempt"]["status"] == "submitted"
    assert any("หมดเวลา" in w.value for w in at.warning)


# ------------------------------------------------------------------ per-visitor counters
def test_one_visitors_quota_and_activity_are_invisible_to_another(monkeypatch, tmp_path):
    monkeypatch.setattr(llm_router, "_QUOTA_FILE", tmp_path / "quota.json")
    monkeypatch.setattr(llm_router, "_QUOTA_STATE", {})
    monkeypatch.setattr(llm_router, "_ACTIVITY", {})
    model = "gemini-3.5-flash-lite"
    with scoped_api_keys({"gemini": "ALICE-KEY-123456"}):
        llm_router.record_quota_exhausted("gemini", model, "429 per day", is_daily=True)
        llm_router.set_ai_activity("working", "กำลังทำของอลิซ")
        assert get_quota_status("gemini", model)["status"] == "exhausted_rpd"
    for other in ({"gemini": "BOB-KEY-1234567"}, {}):
        with scoped_api_keys(other):
            assert get_quota_status("gemini", model)["status"] == "ok"
            assert get_ai_activity()["text"] == "พร้อมใช้งาน"
    assert "ALICE" not in (tmp_path / "quota.json").read_text(encoding="utf-8")


def test_claude_request_fits_current_models():
    payload = llm_router.build_anthropic_payload("claude-sonnet-5-6", "hi")
    assert "temperature" not in payload  # current models answer 400 to it
    body = {"content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": '{"a": 1}'}]}
    assert llm_router.anthropic_text(body) == '{"a": 1}'
    with pytest.raises(RuntimeError, match="refusal"):
        llm_router.anthropic_text({"content": [], "stop_reason": "refusal"})


# ------------------------------------------------------------------ home page
def test_pill_opens_in_place_and_keeps_the_level(calls):
    at = _app(KEY)
    assert not [b for b in at.button if (b.key or "").startswith("start_")]
    at.button(key="pill_mock").click().run()
    assert at.session_state["view"] == "home"
    at.segmented_control(key="level_pick").set_value(3).run()
    assert at.button(key="start_mock_test").label == "สร้างข้อสอบระดับ 3"
    at.button(key="pill_mini").click().run()  # another pill: the first one closes, the level stays
    assert [b.label for b in at.button if (b.key or "").startswith("start_")] == ["สร้างข้อสอบระดับ 3"]
    at.button(key="start_mini_test").click().run()
    assert not at.exception
    assert at.session_state["last_result"]["difficulty_level"] == 3 and len(calls["slots"][0]) == 15


def test_failed_generation_from_home_returns_to_the_open_pill(calls):
    at = _app(KEY)
    calls["fail"] = True
    at = _start_question(at)
    assert at.error and not at.exception
    at.button(key="gen_back_after_error").click().run()
    assert at.button(key="start_question")


def test_start_without_a_key_asks_for_one(calls):
    at = _app()
    at.button(key="pill_mock").click().run()
    at.button(key="start_mock_test").click().run()
    assert at.text_input(key="input_key_gemini")
    assert calls["slots"] == []


def test_warm_up_gives_feedback_and_moves_on(calls):
    at = _app()
    at.button(key="warm_1").click().run()
    assert any("ยังไม่ถูก" in m.value for m in at.markdown)
    at.button(key="warm_2").click().run()
    assert any("ถูกต้อง g(3) = 13" in m.value for m in at.markdown)
    at.button(key="warm_next").click().run()
    assert any("ฝนวงที่คิดว่าถูก" in m.value for m in at.markdown)
    assert calls["slots"] == [] and not at.exception


def test_home_data_matches_its_sources():
    import home_page as hp

    for q in hp.warm_up_items():  # the short reason must end at the answer in sample_exam.json
        assert q["question_format"] == "mcq_5" and len(q["choices_latex"]) == 5
        assert q["why"].endswith(q["choices_latex"][int(q["answer"]) - 1].strip("$"))
    fc = hp.top_forecast()
    assert (fc["name"], fc["count"]) == ("แคลคูลัสเบื้องต้น", 3)
    assert fc["years"] == [(2565, 3), (2566, 2), (2567, 3), (2568, 3), (2569, 4)]
    for pool in (hp.GREETINGS, hp.CHALLENGE_GREETINGS):
        assert len(pool) == 21 and all(bool(th) == (lang != "TH") for lang, _text, th in pool)
    assert hp.progress_pill("mini_test", 2, 4, "x").count('class="f"') == 4
