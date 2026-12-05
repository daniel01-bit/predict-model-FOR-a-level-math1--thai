"""Anonymous "รายงานโจทย์ผิด" reports: scrubbing, storage, GitHub backup and the dashboard gate."""

from __future__ import annotations

import base64
import json

import pytest

import src.problem_reports as pr
import src.ratings_sync as rsync
from tests.test_ratings_sync import FakeGitHub, _Resp


# ----------------------------------------------------------------------------- scrubbing
@pytest.mark.parametrize(
    "raw, leaked",
    [
        ("ติดต่อ somchai.k@gmail.com นะ", "somchai.k@gmail.com"),
        ("โทร 081-234-5678 ได้", "081-234-5678"),
        ("เบอร์ 0812345678", "0812345678"),
        ("+66 81 234 5678", "81 234 5678"),
        ("บัตร 1-1037-02345-67-8", "02345"),
        ("ดูที่ https://evil.example/x?a=1", "evil.example"),
        ("แอดไลน์ line id: somchai_55", "somchai_55"),
        ("ig @somchai.kk", "somchai.kk"),
    ],
)
def test_scrub_removes_contact_details(raw, leaked):
    assert leaked not in pr.scrub_comment(raw)


def test_scrub_keeps_math():
    text = "ข้อ 3 เฉลยผิด ควรได้ 0.5 ไม่ใช่ 12 และ x^2+3x-10=0 ได้ x=2, -5 ส่วน 2024 ก็ไม่ใช่เบอร์"
    assert pr.scrub_comment(text) == text


def test_scrub_caps_length_and_control_chars():
    out = pr.scrub_comment("a\x00b" + "ก" * 900)
    assert "\x00" not in out and len(out) == pr.COMMENT_MAX


# ----------------------------------------------------------------------------- storage
def test_record_report_is_anonymous_and_never_pushes_from_custom_path(monkeypatch, tmp_path):
    monkeypatch.setenv("RATINGS_GITHUB_TOKEN", "t")
    monkeypatch.setattr(rsync, "push_report_async", lambda e: (_ for _ in ()).throw(AssertionError("pushed")))
    path = tmp_path / "r.jsonl"
    entry = pr.record_report(
        category="ไม่มีในรายการ",
        comment="เฉลยผิด โทร 0812345678",
        mode="mini_test",
        job_id="job1",
        slot_number=3,
        chapter_id="sets",
        chapter_th="เซต",
        stem_preview="x" * 400,
        reports_path=path,
    )
    assert entry["category"] == pr.CATEGORIES[-1]
    assert "0812345678" not in entry["comment"]
    assert len(entry["stem_preview"]) == 160
    assert entry["timestamp"].endswith(":00")
    for key in ("session", "ip", "email", "name", "api_key", "user"):
        assert not any(key in k for k in entry), key
    rows = pr.load_reports(path)
    assert [r["report_id"] for r in rows] == [entry["report_id"]]


def test_summary_has_counts_but_no_comment_text(tmp_path):
    path = tmp_path / "r.jsonl"
    for ch, cat in [("เซต", "เฉลยผิด"), ("เซต", "เฉลยผิด"), ("แคลคูลัส", "แสดงผลสูตร (LaTeX) ผิด")]:
        pr.record_report(category=cat, comment="SECRET-TEXT", chapter_th=ch, reports_path=path)
    s = pr.summarize_reports(pr.load_reports(path))
    assert s["count"] == 3 and s["by_chapter"]["เซต"] == 2
    assert "SECRET-TEXT" not in json.dumps(s, ensure_ascii=False)


# ----------------------------------------------------------------------------- GitHub backup
@pytest.fixture
def gh(monkeypatch):
    fake = FakeGitHub()
    for kind in ("RATINGS", "REPORTS"):
        for name in ("TOKEN", "REPO", "BRANCH", "PATH"):
            monkeypatch.delenv(f"{kind}_GITHUB_{name}", raising=False)
    monkeypatch.setenv("RATINGS_GITHUB_TOKEN", "t")
    monkeypatch.setenv("RATINGS_GITHUB_REPO", "o/r")
    monkeypatch.setattr(rsync.requests, "get", fake.get)
    monkeypatch.setattr(rsync.requests, "post", fake.post)
    monkeypatch.setattr(rsync.requests, "put", fake.put)
    monkeypatch.setattr(rsync, "_PRIVATE_CACHE", {})
    return fake


def _stored(fake, path="problem_reports.jsonl"):
    text, _ = fake.files[("data", path)]
    return [json.loads(ln) for ln in text.splitlines() if ln.strip()]


def test_public_repo_gets_report_without_comment(gh):
    assert rsync.is_enabled(rsync.REPORTS)  # falls back to the ratings token
    assert rsync.push_report({"report_id": "a1", "chapter_th": "เซต", "comment": "ผิดตรงนี้"})
    (row,) = _stored(gh)
    assert row["comment"] == "" and row["comment_withheld"] is True and row["chapter_th"] == "เซต"
    assert ("data", "user_ratings.jsonl") not in gh.files  # separate file from star ratings


def test_private_repo_gets_comment(gh, monkeypatch):
    monkeypatch.setenv("REPORTS_GITHUB_REPO", "o/private")
    real_get = gh.get

    def get(url, headers=None, params=None, timeout=None):
        if url.endswith("/repos/o/private"):
            return _Resp(200, {"default_branch": "main", "private": True})
        return real_get(url, headers=headers, params=params, timeout=timeout)

    monkeypatch.setattr(rsync.requests, "get", get)
    assert rsync.push_report({"report_id": "b2", "comment": "ผิดตรงนี้"})
    (row,) = _stored(gh)
    assert row["comment"] == "ผิดตรงนี้" and "comment_withheld" not in row


def test_visibility_lookup_failure_counts_as_public(gh, monkeypatch):
    real_get = gh.get

    def get(url, headers=None, params=None, timeout=None):
        if url.endswith("/repos/o/r") and params is None and "contents" not in url:
            raise ConnectionError("offline")
        return real_get(url, headers=headers, params=params, timeout=timeout)

    monkeypatch.setattr(rsync.requests, "get", get)
    assert not rsync.repo_is_private(rsync._settings(rsync.REPORTS))
    assert rsync._PRIVATE_CACHE == {}


def test_restore_reports_dedupes(gh, tmp_path):
    gh.files[("data", "problem_reports.jsonl")] = (
        json.dumps({"report_id": "r1", "chapter_th": "เซต"}) + "\n" + json.dumps({"report_id": "r2"}) + "\n",
        "s1",
    )
    local = tmp_path / "p.jsonl"
    local.write_text(json.dumps({"report_id": "r2"}) + "\n", encoding="utf-8")
    assert rsync.restore_into(local, kind=rsync.REPORTS, id_field="report_id") == 1
    assert [r["report_id"] for r in pr.load_reports(local)] == ["r1", "r2"]
    assert rsync.restore_into(local, kind=rsync.REPORTS, id_field="report_id") == 0


# ----------------------------------------------------------------------------- dashboard gate
def _dash_app():
    import sys as _s
    from pathlib import Path as _P

    _s.path.insert(0, str(_P.cwd()))
    from dashboard_page import _tab_problem_reports

    _tab_problem_reports()


def _page_text(at) -> str:
    parts = [str(e.value) for e in at.markdown] + [str(e.value) for e in at.caption]
    parts += [d.value.to_csv() for d in at.dataframe]
    return "\n".join(parts)


def test_dashboard_hides_comments_until_owner_unlocks(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    for kind in ("RATINGS", "REPORTS"):
        monkeypatch.delenv(f"{kind}_GITHUB_TOKEN", raising=False)
    path = tmp_path / "p.jsonl"
    pr.record_report(category="เฉลยผิด", comment="SECRET-COMMENT", chapter_th="เซต", reports_path=path)
    monkeypatch.setattr(pr, "DEFAULT_REPORTS_PATH", path)

    monkeypatch.delenv("DASHBOARD_ADMIN_PASSWORD", raising=False)
    at = AppTest.from_function(_dash_app, default_timeout=60).run()
    assert not at.exception
    assert "SECRET-COMMENT" not in _page_text(at)
    assert not at.text_input  # no password box when no password is configured

    monkeypatch.setenv("DASHBOARD_ADMIN_PASSWORD", "correct-horse")
    at = AppTest.from_function(_dash_app, default_timeout=60).run()
    at.text_input[0].input("wrong")  # form values are sent together with the submit click
    at.button[0].click().run()
    assert "SECRET-COMMENT" not in _page_text(at)

    at.text_input[0].input("correct-horse")
    at.button[0].click().run()
    assert not at.exception
    assert "SECRET-COMMENT" in _page_text(at)

    fresh = AppTest.from_function(_dash_app, default_timeout=60).run()  # another visitor
    assert "SECRET-COMMENT" not in _page_text(fresh)


# ----------------------------------------------------------------------------- result-page form
def _report_app():
    import sys as _s
    from pathlib import Path as _P

    _s.path.insert(0, str(_P.cwd()))
    from streamlit_app import _render_problem_report

    _render_problem_report(
        {
            "job_id": "job-x",
            "mode": "mini_test",
            "difficulty_level": 2,
            "items": [
                {"slot_number": 1, "chapter_id": "sets", "chapter_th": "เซต", "stem_latex": "A"},
                {"slot_number": 2, "chapter_id": "calculus", "chapter_th": "แคลคูลัส", "stem_latex": "B"},
            ],
        }
    )


def test_report_form_stores_scrubbed_row_and_clears(monkeypatch, tmp_path):
    from streamlit.testing.v1 import AppTest

    path = tmp_path / "p.jsonl"
    monkeypatch.setattr(pr, "DEFAULT_REPORTS_PATH", path)
    monkeypatch.setattr(rsync, "push_report_async", lambda e: None)
    at = AppTest.from_function(_report_app, default_timeout=60).run()
    assert not at.exception
    at.selectbox[0].select(1)
    at.selectbox[1].select(pr.CATEGORIES[0])
    at.text_area[0].input("ข้อ 2 เฉลยผิด ควรได้ 12 ทักไลน์ 0812345678")
    at.button[0].click().run()
    assert not at.exception and at.success
    (row,) = pr.load_reports(path)
    assert row["slot_number"] == 2 and row["chapter_th"] == "แคลคูลัส" and row["category"] == pr.CATEGORIES[0]
    assert "0812345678" not in row["comment"] and "ควรได้ 12" in row["comment"]
    assert at.text_area[0].value == ""  # fresh form: nothing typed stays on screen
    assert "report_comment_job_x_0" not in at.session_state  # old form text is gone from memory

    at.selectbox[0].select(1)
    at.selectbox[1].select(pr.CATEGORIES[0])
    at.button[0].click().run()
    assert len(pr.load_reports(path)) == 1  # same item + category is not sent twice
