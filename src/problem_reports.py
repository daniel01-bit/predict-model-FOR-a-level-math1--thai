"""Anonymous "report a wrong question" store (รายงานโจทย์ผิด).

Students using the public app are minors, so a report holds only what is needed to find which
chapter / sub-skill produces bad questions:

- which question (mode, slot, chapter, sub-skill, format, first 160 chars of the stem, job id)
- a category from a fixed list, and an optional comment (max 500 chars)

It never stores a session id, IP address, browser data, API key, provider key or name. Comments
are scrubbed of e-mail addresses, phone numbers, Thai ID numbers, URLs and @handles before they
are written, and the timestamp is rounded down to the hour.

Reports are for finding problem chapters, not for measuring quality: who reports is self-selected,
so a "wrong question rate" must come from the blind human rating in ``eval/`` instead.
"""

from __future__ import annotations

import json
import re
import threading
import time
import uuid
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPORTS_PATH = PROJECT_ROOT / "data" / "reports" / "problem_reports.jsonl"

CATEGORIES: tuple[str, ...] = (
    "เฉลยผิด",
    "โจทย์กำกวม / ข้อมูลขัดกัน",
    "ตัวเลือกผิด / ซ้ำ / ไม่มีข้อถูก",
    "วิธีทำผิดหรือข้ามขั้น",
    "นอกหลักสูตร / ยากง่ายไม่ตรงระดับ",
    "แสดงผลสูตร (LaTeX) ผิด",
    "อื่น ๆ",
)
COMMENT_MAX = 500
_LOCK = threading.Lock()

_SCRUBBERS: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"), "[อีเมล]"),
    (re.compile(r"(?i)\b(?:https?://|www\.)\S+"), "[ลิงก์]"),
    (re.compile(r"(?i)\b[a-z0-9-]+\.(?:com|net|org|co|me|io|ly|gg|th|app)(?:/\S*)?\b"), "[ลิงก์]"),
    # Thai national ID: 13 digits, optionally grouped 1-4-5-2-1
    (re.compile(r"(?<![\d.])\d(?:[\s-]?\d){12}(?![\d.])"), "[เลขบัตร]"),
    # phone numbers: 0X..., +66..., 9-10 digits with optional spaces/dashes (math like 0.5 is untouched)
    (re.compile(r"(?<![\d.])(?:\+?66[\s-]?|0)\d(?:[\s-]?\d){7,8}(?![\d.])"), "[เบอร์โทร]"),
    (re.compile(r"(?i)\b(?:line|ไลน์|ig|ไอจี|fb|facebook|tiktok|discord)\s*(?:id)?\s*[:：]?\s*@?[\w.\-]{3,}"), "[ช่องทางติดต่อ]"),
    (re.compile(r"(?<![\w])@[A-Za-z0-9_.]{3,}"), "[ชื่อผู้ใช้]"),
)
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")


def scrub_comment(text: str) -> str:
    """Remove contact details and control characters; collapse whitespace; cap the length."""
    out = _CONTROL.sub(" ", str(text or ""))
    for pattern, repl in _SCRUBBERS:
        out = pattern.sub(repl, out)
    out = re.sub(r"[ \t]+", " ", out)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out[:COMMENT_MAX]


def _clean(value, limit: int) -> str:
    return re.sub(r"\s+", " ", _CONTROL.sub(" ", str(value or ""))).strip()[:limit]


def record_report(
    category: str,
    comment: str = "",
    mode: str = "",
    difficulty_level: int = 1,
    job_id: str = "",
    slot_number: int | None = None,
    chapter_id: str = "",
    chapter_th: str = "",
    sub_skill_id: str = "",
    question_format: str = "",
    stem_preview: str = "",
    provider: str = "",
    model: str = "",
    reports_path: Path | None = None,
) -> dict:
    """Append one anonymous report (JSONL) and return it."""
    is_default = reports_path is None or reports_path == DEFAULT_REPORTS_PATH
    reports_path = reports_path or DEFAULT_REPORTS_PATH
    cat = category if category in CATEGORIES else CATEGORIES[-1]
    entry = {
        "report_id": uuid.uuid4().hex[:12],
        "timestamp": time.strftime("%Y-%m-%dT%H:00"),
        "mode": _clean(mode, 20),
        "difficulty_level": int(difficulty_level or 1),
        "job_id": _clean(job_id, 64),
        "slot_number": int(slot_number) if slot_number not in (None, "") else None,
        "chapter_id": _clean(chapter_id, 60),
        "chapter_th": _clean(chapter_th, 80),
        "sub_skill_id": _clean(sub_skill_id, 80),
        "question_format": _clean(question_format, 20),
        "stem_preview": _clean(stem_preview, 160),
        "provider": _clean(provider, 30),
        "model": _clean(model, 60),
        "category": cat,
        "comment": scrub_comment(comment),
    }
    with _LOCK:
        reports_path.parent.mkdir(parents=True, exist_ok=True)
        with reports_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    if is_default:
        from src.ratings_sync import push_report_async

        push_report_async(entry)
    return entry


def load_reports(reports_path: Path | None = None) -> list[dict]:
    reports_path = reports_path or DEFAULT_REPORTS_PATH
    if not reports_path.exists():
        return []
    rows: list[dict] = []
    seen: set[str] = set()
    with _LOCK:
        text = reports_path.read_text(encoding="utf-8")
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        rid = str(obj.get("report_id") or "")
        if not rid or rid in seen:
            continue
        seen.add(rid)
        rows.append(obj)
    return rows


def summarize_reports(rows: list[dict]) -> dict:
    """Counts only (no comment text): safe to show to every visitor."""
    by_chapter = Counter(str(r.get("chapter_th") or r.get("chapter_id") or "ไม่ระบุบท") for r in rows)
    by_category = Counter(str(r.get("category") or CATEGORIES[-1]) for r in rows)
    by_pair = Counter(
        (str(r.get("chapter_th") or r.get("chapter_id") or "ไม่ระบุบท"), str(r.get("category") or CATEGORIES[-1]))
        for r in rows
    )
    return {
        "count": len(rows),
        "by_chapter": dict(by_chapter.most_common()),
        "by_category": dict(by_category.most_common()),
        "by_chapter_category": [
            {"chapter": ch, "category": cat, "count": n} for (ch, cat), n in by_pair.most_common()
        ],
    }
