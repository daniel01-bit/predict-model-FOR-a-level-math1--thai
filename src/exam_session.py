"""Taking an exam on the web: attempt state, grading, and save/open files. No Streamlit, no LLM calls.

An *attempt* is a plain dict kept in the visitor's session (and in the save file):

    status      "doing" | "submitted"
    slots       question numbers in this attempt (all of them, or only the ones being retried)
    answers     {slot_number: "1".."5" or the typed number}
    flags       slot numbers the student wants to come back to
    idx         position in ``slots`` that is on screen
    started_at, deadline (None = untimed), submitted_at   epoch seconds
"""

from __future__ import annotations

import json
import re
import time
import uuid
from fractions import Fraction
from pathlib import Path

from src.schema import load_syllabus

POINTS = {"mcq_5": 3, "numeric": 5}  # config/syllabus_2560.json: 25 x 3 + 5 x 5 = 100
DURATION_MIN = {"mini_test": 45, "mock_test": 90}
SAMPLE_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_exam.json"

_THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙−–", "0123456789--")
_NUMBER_RE = re.compile(r"[+-]?(\d+(\.\d*)?|\.\d+)(/\d+(\.\d+)?)?")


# ------------------------------------------------------------------ answers
def parse_number(text: str) -> float | None:
    """Read what a student typed: "1,234.5", "๑๒", "3/4", "−2". None when it is not a number."""
    clean = re.sub(r"[\s,]", "", str(text or "")).translate(_THAI_DIGITS)
    if not _NUMBER_RE.fullmatch(clean) or len(clean) > 40:
        return None
    try:
        num, _, den = clean.partition("/")
        return float(Fraction(num.rstrip(".")) / Fraction(den or "1"))
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


def is_correct(item: dict, answer: str | int | None) -> bool:
    if answer in (None, ""):
        return False
    if item["question_format"] == "mcq_5":
        return str(answer) == str(item["answer"])
    got, want = parse_number(str(answer)), parse_number(str(item["answer"]))
    return got is not None and want is not None and abs(got - want) <= 1e-3


# ------------------------------------------------------------------ attempts
def new_attempt(items: list[dict], minutes: int | None, slots: list[int] | None = None, now: float | None = None) -> dict:
    now = time.time() if now is None else now
    return {
        "attempt_id": uuid.uuid4().hex[:8],
        "status": "doing",
        "slots": list(slots) if slots else [q["slot_number"] for q in items],
        "answers": {},
        "flags": [],
        "idx": 0,
        "started_at": now,
        "deadline": now + minutes * 60 if minutes else None,
        "submitted_at": None,
    }


def submit(attempt: dict, now: float | None = None) -> None:
    if attempt["status"] == "submitted":
        return
    now = time.time() if now is None else now
    attempt["status"] = "submitted"
    # Closing the tab past the deadline does not add to the time used.
    attempt["submitted_at"] = min(now, attempt["deadline"]) if attempt["deadline"] else now


def is_expired(attempt: dict, now: float | None = None) -> bool:
    now = time.time() if now is None else now
    return attempt["status"] == "doing" and attempt["deadline"] is not None and now >= attempt["deadline"]


def answered_count(attempt: dict) -> int:
    return sum(1 for s in attempt["slots"] if attempt["answers"].get(s) not in (None, ""))


def grade(items: list[dict], attempt: dict) -> dict:
    """Score an attempt with the real paper's points (3 per MCQ, 5 per numeric)."""
    in_attempt = set(attempt["slots"])
    rows = []
    for q in items:
        slot = q["slot_number"]
        if slot not in in_attempt:
            continue
        ans = attempt["answers"].get(slot)
        state = "blank" if ans in (None, "") else "correct" if is_correct(q, ans) else "wrong"
        pts = POINTS[q["question_format"]]
        rows.append({"slot": slot, "item": q, "answer": ans, "state": state, "points": pts, "got": pts * (state == "correct")})

    chapters: dict[str, dict] = {}
    for r in rows:
        q = r["item"]
        ch = chapters.setdefault(
            q["chapter_id"],
            {"chapter_id": q["chapter_id"], "chapter_th": q.get("chapter_th") or q["chapter_id"], "correct": 0, "total": 0, "got": 0, "max": 0},
        )
        ch["correct"] += r["state"] == "correct"
        ch["total"] += 1
        ch["got"] += r["got"]
        ch["max"] += r["points"]
    # Weakest first; among equals the chapter that cost more points comes first.
    by_chapter = sorted(chapters.values(), key=lambda c: (c["got"] / c["max"], c["got"] - c["max"]))
    end = attempt["submitted_at"] or time.time()
    return {
        "score": sum(r["got"] for r in rows),
        "max": sum(r["points"] for r in rows),
        "correct": sum(r["state"] == "correct" for r in rows),
        "wrong": sum(r["state"] == "wrong" for r in rows),
        "blank": sum(r["state"] == "blank" for r in rows),
        "seconds": max(0, int(end - attempt["started_at"])),
        "rows": rows,
        "by_chapter": by_chapter,
    }


# ------------------------------------------------------------------ save / open
SAVE_FORMAT = "alevel61-exam"
MAX_FILE_BYTES = 1_000_000
_MAX_ITEMS = 60
_TEXT_LIMITS = {"stem_latex": 4000, "solution_steps_th": 8000, "key_trap": 2000, "sympy_computed_answer": 300}
# A shared file is untrusted: no remote images or links (they would leak a visitor's IP or phish).
_FORBIDDEN_TEXT = re.compile(r"://|!\[|\]\(\s*(//|www\.|mailto:|javascript:|data:)|\\(href|url|includegraphics)", re.IGNORECASE)


class ExamFileError(ValueError):
    """The uploaded file is not a usable exam file. The message is Thai and safe to show."""


def dump_exam(res: dict, now: float | None = None) -> bytes:
    """Exam + progress as JSON. Contains no API key and nothing about the person."""
    now = time.time() if now is None else now
    out: dict = {
        "format": SAVE_FORMAT,
        "version": 1,
        "mode": res["mode"],
        "difficulty_level": int(res.get("difficulty_level") or 1),
        "stamp": res.get("stamp", ""),
        "items": [
            {
                k: q.get(k)
                for k in (
                    "slot_number", "chapter_id", "sub_skill_id", "question_format", "stem_latex", "choices_latex",
                    "answer", "solution_steps_th", "key_trap", "difficulty_stars", "sympy_computed_answer",
                )
            }
            for q in res["items"]
        ],
    }
    att = res.get("attempt")
    if att:
        saved = {k: att[k] for k in ("status", "slots", "flags", "idx")}
        saved["answers"] = {str(k): v for k, v in att["answers"].items() if v not in (None, "")}
        end = att["submitted_at"] or now
        saved["elapsed_s"] = max(0, int(end - att["started_at"]))
        saved["remaining_s"] = max(0, int(att["deadline"] - now)) if att["deadline"] else None
        out["attempt"] = saved
    return json.dumps(out, ensure_ascii=False, indent=1).encode("utf-8")


def _text(raw: dict, key: str, required: bool = False) -> str:
    val = raw.get(key)
    val = "" if val is None else val
    if not isinstance(val, str) or len(val) > _TEXT_LIMITS[key] or _FORBIDDEN_TEXT.search(val) or (required and not val.strip()):
        raise ExamFileError("ไฟล์นี้มีข้อความที่ระบบไม่รับ (ยาวเกินไป ว่าง หรือมีลิงก์)")
    return val


def _clean_item(raw: object, slot: int, chapters: dict[str, str], skills: set[str]) -> dict:
    if not isinstance(raw, dict):
        raise ExamFileError("รูปแบบข้อสอบในไฟล์ไม่ถูกต้อง")
    fmt, chapter = raw.get("question_format"), raw.get("chapter_id")
    if fmt not in ("mcq_5", "numeric") or not isinstance(chapter, str) or chapter not in chapters:
        raise ExamFileError(f"ข้อ {slot}: ไม่รู้จักบทหรือรูปแบบข้อสอบ")
    answer = str(raw.get("answer") or "").strip()
    choices = raw.get("choices_latex") or []
    if fmt == "mcq_5":
        ok = (
            isinstance(choices, list)
            and len(choices) == 5
            and all(isinstance(c, str) and 0 < len(c) <= 1000 and not _FORBIDDEN_TEXT.search(c) for c in choices)
            and answer in {"1", "2", "3", "4", "5"}
        )
    else:
        choices, ok = [], parse_number(answer) is not None
    if not ok:
        raise ExamFileError(f"ข้อ {slot}: ตัวเลือกหรือเฉลยไม่ถูกต้อง")
    stars = raw.get("difficulty_stars")
    skill = raw.get("sub_skill_id")
    return {
        "slot_number": slot,
        "chapter_id": chapter,
        "chapter_th": chapters[chapter],
        "sub_skill_id": skill if isinstance(skill, str) and skill in skills else "",
        "question_format": fmt,
        "stem_latex": _text(raw, "stem_latex", required=True),
        "choices_latex": list(choices),
        "answer": answer,
        "solution_steps_th": _text(raw, "solution_steps_th"),
        "key_trap": _text(raw, "key_trap"),
        "difficulty_stars": stars if isinstance(stars, int) and 1 <= stars <= 5 else 3,
        "sympy_computed_answer": _text(raw, "sympy_computed_answer"),
    }


def _clean_attempt(raw: object, items: list[dict], now: float) -> dict | None:
    """Rebuild progress from the file; anything odd is dropped rather than trusted."""
    if not isinstance(raw, dict) or raw.get("status") not in ("doing", "submitted"):
        return None
    valid = {q["slot_number"]: q for q in items}

    def slot_list(val: object) -> list[int]:
        return sorted({s for s in val if isinstance(s, int) and s in valid}) if isinstance(val, list) else []

    def seconds(val: object) -> int:
        return min(max(int(val), 0), 24 * 3600) if isinstance(val, (int, float)) and val == val else 0

    slots = slot_list(raw.get("slots")) or sorted(valid)
    att = new_attempt(items, None, slots=slots, now=now)
    answers = raw.get("answers") if isinstance(raw.get("answers"), dict) else {}
    for key, val in answers.items():
        if key.isdecimal() and int(key) in valid and isinstance(val, str) and len(val) <= 40:
            slot = int(key)
            if valid[slot]["question_format"] == "numeric" or val in {"1", "2", "3", "4", "5"}:
                att["answers"][slot] = val
    att["flags"] = slot_list(raw.get("flags"))
    idx = raw.get("idx")
    att["idx"] = idx if isinstance(idx, int) and 0 <= idx < len(slots) else 0
    att["started_at"] = now - seconds(raw.get("elapsed_s"))
    if raw["status"] == "submitted":
        att["status"], att["submitted_at"] = "submitted", now
    elif raw.get("remaining_s") is not None:
        att["deadline"] = now + seconds(raw.get("remaining_s"))
    return att


def load_exam(data: bytes, now: float | None = None) -> dict:
    """Open a saved/shared exam file. Everything is validated because anyone can make such a file."""
    now = time.time() if now is None else now
    if len(data) > MAX_FILE_BYTES:
        raise ExamFileError("ไฟล์ใหญ่เกินไป (สูงสุด 1 MB)")
    try:
        obj = json.loads(data.decode("utf-8-sig"))
    except (ValueError, RecursionError):
        raise ExamFileError("เปิดไฟล์ไม่ได้ ต้องเป็นไฟล์ .json ที่บันทึกจากเว็บนี้") from None
    if not isinstance(obj, dict) or obj.get("format") != SAVE_FORMAT:
        raise ExamFileError("ไฟล์นี้ไม่ใช่ชุดข้อสอบที่บันทึกจากเว็บนี้")
    raw_items = obj.get("items")
    if not isinstance(raw_items, list) or not 1 <= len(raw_items) <= _MAX_ITEMS:
        raise ExamFileError("จำนวนข้อในไฟล์ไม่ถูกต้อง")
    syllabus = load_syllabus()
    chapters = {ch.id: ch.name_th for s in syllabus.strands for ch in s.chapters}
    skills = syllabus.valid_sub_skill_ids()
    items = [_clean_item(q, i, chapters, skills) for i, q in enumerate(raw_items, start=1)]
    level = obj.get("difficulty_level")
    stamp = obj.get("stamp")
    return {
        "job_id": uuid.uuid4().hex[:12],
        "mode": obj.get("mode") if obj.get("mode") in DURATION_MIN else "mini_test",
        "difficulty_level": level if level in (1, 2, 3) else 1,
        "items": items,
        "stamp": stamp if isinstance(stamp, str) and re.fullmatch(r"[\d.\-]{1,20}", stamp) else "file",
        "source": "file",
        "attempt": _clean_attempt(obj.get("attempt"), items, now),
    }


def load_sample_exam() -> dict:
    """The built-in 15-question set that works without an API key."""
    res = load_exam(SAMPLE_PATH.read_bytes())
    return {**res, "job_id": "sample1", "source": "sample", "stamp": "sample"}
