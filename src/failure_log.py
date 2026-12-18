"""Structured record of every rejected draft (plan B step 3): ``results/failures/*.jsonl``.

One line per rejection (code gate, audit, broken JSON, anti-copy), with a fixed ``category`` so the
failures can be counted by category × sub-skill × seed archetype × prompt version × lessons hash.

What a record holds: ``failure_id``, ``time`` (rounded down to the hour, UTC), ``mode``, ``chapter``,
``sub_skill``, ``seed_archetype``, ``category``, a short ``reason``, ``model``, ``prompt_version``,
``lessons_hash`` and the first 160 characters of the AI-written stem. Nothing a user typed is stored:
user problem reports are only counted by category and topic (``user_report_counts``), their comments
are never copied here or into lessons (most users are minors).
"""

from __future__ import annotations

import contextvars
import json
import os
import re
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from src.run_log import redact, results_dir

CATEGORIES: tuple[str, ...] = (
    "NUMBERS_CHANGED",
    "KEY_MISMATCH",
    "ASKED_WRONG_QUANTITY",
    "DUPLICATE_CHOICES",
    "LATEX_BROKEN",
    "OFF_SYLLABUS",
    "AMBIGUOUS_WORDING",
    "COPY_TOO_CLOSE",
    "JSON_INVALID",
    "OTHER",
)

# seed-first gate -> category
GATE_CATEGORY: dict[str, str] = {
    "numbers": "NUMBERS_CHANGED",
    "key": "KEY_MISMATCH",
    "choices": "DUPLICATE_CHOICES",
    "quality": "LATEX_BROKEN",
    "anti_copy": "COPY_TOO_CLOSE",
    "dedup": "OTHER",
    "range": "OTHER",
    "ask": "ASKED_WRONG_QUANTITY",
}

# user problem report category (Thai, src/problem_reports.py) -> failure category, for counting only
USER_REPORT_CATEGORY: dict[str, str] = {
    "เฉลยผิด": "KEY_MISMATCH",
    "โจทย์กำกวม / ข้อมูลขัดกัน": "AMBIGUOUS_WORDING",
    "ตัวเลือกผิด / ซ้ำ / ไม่มีข้อถูก": "DUPLICATE_CHOICES",
    "วิธีทำผิดหรือข้ามขั้น": "OTHER",
    "นอกหลักสูตร / ยากง่ายไม่ตรงระดับ": "OFF_SYLLABUS",
    "แสดงผลสูตร (LaTeX) ผิด": "LATEX_BROKEN",
    "อื่น ๆ": "OTHER",
}

STEM_CHARS = 160
REASON_CHARS = 200
_LOCK = threading.Lock()


def failures_dir() -> Path:
    env = os.environ.get("FAILURES_DIR")
    return Path(env) if env else results_dir() / "failures"


# Run-wide context (mode, model, prompt version, lessons hash) set by generate_mock_exam.
_CTX: contextvars.ContextVar[dict | None] = contextvars.ContextVar("failure_ctx", default=None)


@contextmanager
def failure_context(**ctx):
    token = _CTX.set({k: v for k, v in ctx.items() if v is not None})
    try:
        yield
    finally:
        _CTX.reset(token)


def category_from_audit(kind: str, issue: str) -> str:
    """Map an audit verdict to a category; the auditor's free-text issue picks between the wording ones."""
    if kind == "mismatch":
        return "ASKED_WRONG_QUANTITY"
    if kind == "json_invalid":
        return "JSON_INVALID"
    text = (issue or "").lower()
    if any(k in text for k in ("นอกหลักสูตร", "off-syllabus", "off syllabus", "outside the curriculum")):
        return "OFF_SYLLABUS"
    if any(k in text for k in ("กำกวม", "ambiguous", "ภาษาวิบัติ", "unclear", "ไม่ชัดเจน")):
        return "AMBIGUOUS_WORDING"
    if "latex" in text:
        return "LATEX_BROKEN"
    if any(k in text for k in ("ตัวเลือกซ้ำ", "duplicate choice")):
        return "DUPLICATE_CHOICES"
    if any(k in text for k in ("คำตอบไม่ตรง", "เฉลยผิด", "wrong answer", "answer does not match")):
        return "KEY_MISMATCH"
    return "OTHER"


def _hour_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:00Z")


def make_record(
    *,
    category: str,
    reason: str,
    chapter: str = "",
    sub_skill: str = "",
    seed_archetype: str = "",
    stem: str = "",
    stage: str = "",
    lessons: list[str] | None = None,
) -> dict:
    ctx = _CTX.get() or {}
    cat = category if category in CATEGORIES else "OTHER"
    return {
        "failure_id": uuid.uuid4().hex[:12],
        "time": _hour_now(),
        "mode": str(ctx.get("mode", "")),
        "chapter": chapter,
        "sub_skill": sub_skill,
        "seed_archetype": seed_archetype or "",
        "category": cat,
        "stage": stage,
        "reason": redact(re.sub(r"\s+", " ", str(reason or "")))[:REASON_CHARS],
        "model": str(ctx.get("model", "")),
        "prompt_version": str(ctx.get("prompt_version", "")),
        "lessons_hash": str(ctx.get("lessons_hash", "")),
        "lessons": list(lessons or []),
        "stem": re.sub(r"\s+", " ", str(stem or "")).strip()[:STEM_CHARS],
    }


def record_failure(**kw) -> dict | None:
    """Append one record. Only inside a generation run (``failure_context``); never raises."""
    if _CTX.get() is None:
        return None
    rec = make_record(**kw)
    try:
        d = failures_dir()
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"{datetime.now(timezone.utc).strftime('%Y-%m-%d')}.jsonl"
        with _LOCK, path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception as exc:  # pragma: no cover - logging must not break generation
        print(f"[failure-log] warning: could not write ({exc})", flush=True)
    return rec


def load_failures(directory: Path | None = None) -> list[dict]:
    d = directory or failures_dir()
    rows: list[dict] = []
    if not d.exists():
        return rows
    for p in sorted(d.glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def user_report_counts(reports: list[dict]) -> list[dict]:
    """Count user problem reports by (category, chapter, sub-skill) only. Comments are ignored."""
    counts: dict[tuple[str, str, str], int] = {}
    for r in reports:
        cat = USER_REPORT_CATEGORY.get(str(r.get("category", "")), "OTHER")
        key = (cat, str(r.get("chapter_id", "")), str(r.get("sub_skill_id", "")))
        counts[key] = counts.get(key, 0) + 1
    return [
        {"category": c, "chapter": ch, "sub_skill": sk, "count": n}
        for (c, ch, sk), n in sorted(counts.items(), key=lambda kv: -kv[1])
    ]


def _items_by(group_field: str, runs_directory: Path | None) -> dict[str, int]:
    """Accepted items per prompt_version / lessons_hash from the run logs (denominator for rates)."""
    from src.call_report import _read_runs
    from src.run_log import runs_dir

    runs, _ = _read_runs(runs_directory or runs_dir())
    out: dict[str, int] = {}
    for r in runs:
        if r.get("status") != "ok":
            continue
        key = str(r.get(group_field, "") or "")
        out[key] = out.get(key, 0) + int(r.get("n_items") or 0)
    return out


def failure_report(
    failures: list[dict] | None = None,
    *,
    directory: Path | None = None,
    runs_directory: Path | None = None,
    reports: list[dict] | None = None,
    top: int = 10,
) -> dict:
    rows = failures if failures is not None else load_failures(directory)
    table: dict[tuple[str, str, str, str], int] = {}
    by_cat: dict[str, int] = {}
    for r in rows:
        key = (
            str(r.get("category", "OTHER")),
            str(r.get("sub_skill", "")),
            str(r.get("seed_archetype", "")),
            str(r.get("prompt_version", "")),
        )
        table[key] = table.get(key, 0) + 1
        by_cat[key[0]] = by_cat.get(key[0], 0) + 1
    ranked = sorted(table.items(), key=lambda kv: (-kv[1], kv[0]))
    items_pv = _items_by("prompt_version", runs_directory)
    items_lh = _items_by("lessons_hash", runs_directory)

    def rate_block(field: str, items: dict[str, int]) -> list[dict]:
        groups: dict[str, dict[str, int]] = {}
        for r in rows:
            g = str(r.get(field, "") or "")
            per = groups.setdefault(g, {})
            c = str(r.get("category", "OTHER"))
            per[c] = per.get(c, 0) + 1
        out = []
        for g, per in sorted(groups.items()):
            n_fail = sum(per.values())
            n_items = items.get(g, 0)
            out.append(
                {
                    field: g,
                    "failures": n_fail,
                    "items": n_items,
                    "failures_per_100_items": round(100.0 * n_fail / n_items, 2) if n_items else None,
                    "by_category": dict(sorted(per.items())),
                }
            )
        return out

    return {
        "failures": len(rows),
        "by_category": {c: by_cat.get(c, 0) for c in CATEGORIES if by_cat.get(c)},
        "table": [
            {"category": c, "sub_skill": sk, "seed_archetype": a, "prompt_version": pv, "count": n}
            for (c, sk, a, pv), n in ranked
        ],
        "top": [
            {"category": c, "sub_skill": sk, "seed_archetype": a, "prompt_version": pv, "count": n}
            for (c, sk, a, pv), n in ranked[:top]
        ],
        "by_prompt_version": rate_block("prompt_version", items_pv),
        "by_lessons_hash": rate_block("lessons_hash", items_lh),
        "user_reports": user_report_counts(reports or []),
    }


def render_markdown(rep: dict) -> str:
    lines = ["# Failure report", "", f"Rejected drafts: {rep['failures']}", ""]
    if rep["by_category"]:
        lines += ["| category | count |", "| :--- | ---: |"]
        lines += [f"| {c} | {n} |" for c, n in rep["by_category"].items()]
        lines.append("")
    lines += ["## Top places that fail", "", "| # | category | sub_skill | seed_archetype | prompt_version | count |",
              "| ---: | :--- | :--- | :--- | :--- | ---: |"]
    for i, r in enumerate(rep["top"], start=1):
        lines.append(f"| {i} | {r['category']} | {r['sub_skill']} | {r['seed_archetype'] or '-'} | {r['prompt_version'] or '-'} | {r['count']} |")
    for field, title in (("by_prompt_version", "prompt_version"), ("by_lessons_hash", "lessons_hash")):
        lines += ["", f"## Failures per 100 accepted items by {title}", "",
                  f"| {title} | failures | items | per 100 items |", "| :--- | ---: | ---: | ---: |"]
        for r in rep[field]:
            per = "-" if r["failures_per_100_items"] is None else r["failures_per_100_items"]
            lines.append(f"| {r[title] or '-'} | {r['failures']} | {r['items']} | {per} |")
    if rep["user_reports"]:
        lines += ["", "## User problem reports (counts only, no comments)", "",
                  "| category | chapter | sub_skill | count |", "| :--- | :--- | :--- | ---: |"]
        lines += [f"| {r['category']} | {r['chapter']} | {r['sub_skill']} | {r['count']} |" for r in rep["user_reports"]]
    return "\n".join(lines) + "\n"
