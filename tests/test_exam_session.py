"""Exam room logic: grading, attempts, save files, and the built-in sample exam."""

from __future__ import annotations

import json
import math

import pytest
import sympy as sp

from src import exam_session as es
from src.schema import QuestionFormat
from src.seed_first import check_answer_against_seed
from src.verifier import check_latex_and_choice_quality


@pytest.fixture
def sample() -> dict:
    return es.load_sample_exam()


@pytest.mark.parametrize(
    "text,want",
    [("12", 12), (" 1,234.50 ", 1234.5), ("๑๒.๕", 12.5), ("3/4", 0.75), ("−2", -2), (".5", 0.5), ("5.", 5), ("0", 0)],
)
def test_parse_number_accepts_what_students_type(text, want):
    assert es.parse_number(text) == pytest.approx(want)


@pytest.mark.parametrize("text", ["", "abc", "nan", "inf", "1/0", "1e999", "12x", "--3", "1.2.3", "9" * 50, None])
def test_parse_number_rejects_non_numbers(text):
    assert es.parse_number(text) is None


def test_grading_uses_exam_points_and_puts_weak_chapters_first(sample):
    items = sample["items"]
    att = es.new_attempt(items, 45, now=1000.0)
    assert att["deadline"] == 1000.0 + 45 * 60
    att["answers"] = {q["slot_number"]: q["answer"] for q in items}
    att["answers"][1] = "1"  # wrong MCQ (-3)
    del att["answers"][13]  # blank numeric (-5)
    es.submit(att, now=1600.0)
    g = es.grade(items, att)
    assert (g["score"], g["max"]) == (51 - 8, 51)
    assert (g["correct"], g["wrong"], g["blank"], g["seconds"]) == (13, 1, 1, 600)
    assert [c["chapter_id"] for c in g["by_chapter"][:2]] == ["counting", "sets"]


def test_retry_grades_only_the_chosen_questions(sample):
    att = es.new_attempt(sample["items"], None, slots=[2, 14])
    att["answers"] = {2: "5"}
    es.submit(att)
    g = es.grade(sample["items"], att)
    assert (g["score"], g["max"], g["blank"]) == (3, 8, 1)


def test_deadline_is_enforced_and_caps_time_used(sample):
    att = es.new_attempt(sample["items"], 45, now=0.0)
    assert not es.is_expired(att, now=2699) and es.is_expired(att, now=2700)
    es.submit(att, now=9999)
    assert att["submitted_at"] == 2700
    es.submit(att, now=1)  # a second submit changes nothing
    assert att["submitted_at"] == 2700 and not es.is_expired(att, now=9999)
    assert not es.is_expired(es.new_attempt(sample["items"], None, now=0.0), now=1e12)


# ------------------------------------------------------------------ save files
def test_save_file_round_trip_keeps_progress_and_no_secrets(sample):
    att = sample["attempt"] = es.new_attempt(sample["items"], 45, now=1000.0)
    att["answers"], att["flags"], att["idx"] = {1: "3", 13: "156"}, [4], 5
    sample["provider"], sample["user_api_keys"] = "gemini", {"gemini": "AIzaSECRET"}
    blob = es.dump_exam(sample, now=1600.0)
    assert b"AIza" not in blob and b"gemini" not in blob
    back = es.load_exam(blob, now=50_000.0)
    assert [q["stem_latex"] for q in back["items"]] == [q["stem_latex"] for q in sample["items"]]
    got = back["attempt"]
    assert (got["answers"], got["flags"], got["idx"], got["status"]) == ({1: "3", 13: "156"}, [4], 5, "doing")
    assert got["deadline"] == 50_000 + 35 * 60  # the clock resumes with the time that was left
    assert back["job_id"] != sample["job_id"]


def _edit(sample, **changes) -> bytes:
    obj = json.loads(es.dump_exam(sample))
    obj["items"][0].update(changes)
    return json.dumps(obj).encode()


@pytest.mark.parametrize(
    "changes",
    [
        {"stem_latex": "![x](https://evil.example/pixel.png)"},
        {"stem_latex": "[คลิก](//evil.example)"},
        {"solution_steps_th": r"$\href{x}{y}$"},
        {"choices_latex": ["1", "2", "3", "4", "http://evil.example"]},
        {"choices_latex": ["1", "2"]},
        {"choices_latex": "12345"},
        {"stem_latex": ""},
        {"stem_latex": "x" * 5000},
        {"stem_latex": {"a": 1}},
        {"answer": "6"},
        {"chapter_id": "<script>"},
        {"chapter_id": ["sets"]},
        {"question_format": "essay"},
    ],
)
def test_untrusted_file_is_rejected(sample, changes):
    with pytest.raises(es.ExamFileError):
        es.load_exam(_edit(sample, **changes))


@pytest.mark.parametrize("blob", [b"", b"\xff\xfe", b"[]", b"{}", b'{"format":"alevel61-exam","items":[]}', b"[" * 100_000, b" " * 1_000_001])
def test_garbage_file_gives_a_thai_message(blob):
    with pytest.raises(es.ExamFileError):
        es.load_exam(blob)


def test_file_cannot_choose_labels_and_odd_progress_is_dropped(sample):
    obj = json.loads(es.dump_exam(sample))
    obj["items"][0].update(chapter_th="<b>x</b>", slot_number="<b>", difficulty_stars=99, sub_skill_id="<i>")
    obj["attempt"] = {"status": "doing", "slots": ["x", 99, 1], "answers": {"1": "9", "99": "1", "a": "1"}, "idx": 77, "elapsed_s": "x", "remaining_s": -5}
    back = es.load_exam(json.dumps(obj).encode(), now=10.0)
    q = back["items"][0]
    assert (q["chapter_th"], q["slot_number"], q["difficulty_stars"], q["sub_skill_id"]) == ("เซต", 1, 3, "")
    att = back["attempt"]
    assert (att["slots"], att["answers"], att["idx"], att["deadline"]) == ([1], {}, 0, 10.0)


# ------------------------------------------------------------------ sample exam: answers recomputed independently
def _truth() -> dict[int, object]:
    x, th = sp.symbols("x theta", real=True)
    i = sp.I
    p, q_, r, s = True, True, False, False  # the only assignment that makes (p and q) -> (r or s) false
    imp = lambda a, b: (not a) or b  # noqa: E731
    logic = [imp(p, r), (q_ and s) or r, (not p) or imp(q_, s), (r or s) == (p and q_), imp(p, r) == (q_ and s)]
    assert logic.count(True) == 1

    a = sum(v for v in range(-10, 10) if 4**v - 10 * 2**v + 16 == 0)
    b = [v for v in sp.solve(x**2 - 1 - 8, x) if v > 1]
    A, AB = sp.Matrix([[2, 1], [3, 4]]), sp.Matrix([[1, 2], [3, 11]])
    B = A.inv() * AB
    cos = -sp.sqrt(1 - sp.Rational(9, 25))
    chord = sp.solve([3 * x + 4 * th - 8, x**2 + th**2 - 6 * x + 8 * th], [x, th])
    n_even = sum(1 for n in range(1000, 10000, 2) if len(set(str(n))) == 4 and set(str(n)) <= set("012345"))
    prob = sp.Rational(math.comb(5, 2) * 7 + math.comb(5, 3), math.comb(12, 3))
    return {
        1: 100 - (45 + 38 + 35 - 15 - 12 - 10 + 5),
        2: logic.index(True) + 1,
        3: sum(v for v in range(-50, 50) if abs(2 * v - 3) <= 7 and v * v - v - 6 > 0),
        4: sp.solve(2 * x + 1 - 7, x)[0] + (4 * x**2 + 4 * x + 5).subs(x, 1),  # g(3) = (g o f)(1)
        5: a + b[0],
        6: 2 * sp.Rational(3, 5) * cos + 1 - 2 * sp.Rational(9, 25),
        7: sp.simplify(sp.expand((1 + sp.sqrt(3) * i) ** 6) / sp.expand((1 - i) ** 4)),
        8: (2 * A * B.inv()).det(),
        9: sum(3 + 4 * k for k in range(20)),
        10: sp.sqrt(sum((u - v) ** 2 for u, v in zip(*chord, strict=True))),
        11: sp.Matrix([1, 2, 2]).cross(sp.Matrix([2, -1, 2])).norm() / 2,
        12: sp.Rational(10 * (9 + 400) - 15**2 + 25**2, 10) - sp.Rational(200 - 15 + 25, 10) ** 2,
        13: n_even,
        14: prob.p + prob.q,
        15: 3 * sp.integrate(sp.Abs(x**2 - 4 * x + 3), (x, 0, 3)),
    }


def test_sample_exam_answers_match_an_independent_calculation(sample):
    truth = _truth()
    assert len(sample["items"]) == 15 and len({q["chapter_id"] for q in sample["items"]}) == 15
    for q in sample["items"]:
        slot, fmt = q["slot_number"], QuestionFormat(q["question_format"])
        assert q["sub_skill_id"], slot
        assert check_latex_and_choice_quality(q["stem_latex"], fmt, q["choices_latex"], solution_steps_th=q["solution_steps_th"]) is None, slot
        if slot == 2:  # the choices are statements, so the truth is the choice number
            assert int(q["answer"]) == truth[2]
            continue
        value = str(sp.simplify(truth[slot]))
        assert check_answer_against_seed(value, fmt, q["choices_latex"], q["answer"]) is None, (slot, value)
