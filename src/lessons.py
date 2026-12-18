"""Lessons from rejected drafts (plan B step 4).

``config/generation_lessons.json`` is maintained by a person. Each lesson::

    {
      "id": "L001",
      "scope": "global" | "chapter" | "sub_skill" | "seed_archetype",
      "target": "<chapter_id / sub_skill_id / archetype_id>"  ("" or "*" for global),
      "rule": "ห้าม… / ต้อง…"  (short Thai rule),
      "evidence": {"category": "AMBIGUOUS_WORDING", "count": 7, "failure_ids": ["…"]},
      "added": "2026-12-18",
      "status": "active" | "retired"
    }

Only lessons from **failed** drafts go into the prompt; passed questions are never used as examples
(see docs/DECISIONS.md). The generator adds at most 3 matching lessons per slot, at most 2 of them
global, narrower scopes first, and records ``lessons_hash`` in the run log and in every failure record.

``python -m src.pipeline lesson-candidates`` reads the failure records and writes a *draft* for a
person to read; it never edits ``generation_lessons.json``.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LESSONS_PATH = PROJECT_ROOT / "config" / "generation_lessons.json"

SCOPES = ("seed_archetype", "sub_skill", "chapter", "global")  # narrowest first
MAX_PER_SLOT = 3
MAX_GLOBAL = 2
MIN_ITEMS_FOR_RETIRE = 100

# Categories a code gate can already check. A cluster of these calls for a new/stricter gate or a seed
# fix, not a prompt lesson (code is stronger than a prompt).
CODE_CHECKABLE = {"NUMBERS_CHANGED", "KEY_MISMATCH", "DUPLICATE_CHOICES", "LATEX_BROKEN", "COPY_TOO_CLOSE", "JSON_INVALID"}


@dataclass(frozen=True)
class Lesson:
    id: str
    scope: str
    target: str
    rule: str
    evidence: dict = field(default_factory=dict)
    added: str = ""
    status: str = "active"

    def matches(self, chapter_id: str, sub_skill_id: str, seed_archetype: str) -> bool:
        if self.status != "active":
            return False
        if self.scope == "global":
            return self.target in ("", "*")
        if self.scope == "chapter":
            return self.target == chapter_id
        if self.scope == "sub_skill":
            return self.target == sub_skill_id
        if self.scope == "seed_archetype":
            return bool(seed_archetype) and self.target == seed_archetype
        return False


def lessons_path() -> Path:
    env = os.environ.get("GENERATION_LESSONS_PATH")
    return Path(env) if env else DEFAULT_LESSONS_PATH


def validate_lesson(obj: dict) -> str | None:
    """Return an error string, or None if the lesson is well formed."""
    for k in ("id", "scope", "rule", "status"):
        if not str(obj.get(k, "")).strip():
            return f"missing {k}"
    if obj["scope"] not in SCOPES:
        return f"scope must be one of {SCOPES}"
    if obj["scope"] != "global" and not str(obj.get("target", "")).strip():
        return "target is required unless scope is global"
    if obj["status"] not in ("active", "retired"):
        return "status must be active or retired"
    rule = str(obj["rule"]).strip()
    if not (rule.startswith("ห้าม") or rule.startswith("ต้อง")):
        return "rule must start with ห้าม… or ต้อง…"
    if len(rule) > 200:
        return "rule is longer than 200 characters"
    return None


def load_lessons(path: Path | None = None) -> list[Lesson]:
    """Load lessons; malformed ones are skipped with a warning (a bad edit must not stop generation)."""
    p = path or lessons_path()
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        print(f"[lessons] warning: {p.name} is not valid JSON ({exc}); no lessons used", flush=True)
        return []
    out: list[Lesson] = []
    seen: set[str] = set()
    for obj in data.get("lessons", []) if isinstance(data, dict) else []:
        if not isinstance(obj, dict):
            continue
        err = validate_lesson(obj)
        if err or obj["id"] in seen:
            print(f"[lessons] warning: skipped lesson {obj.get('id')!r}: {err or 'duplicate id'}", flush=True)
            continue
        seen.add(obj["id"])
        out.append(
            Lesson(
                id=str(obj["id"]),
                scope=str(obj["scope"]),
                target=str(obj.get("target", "") or ""),
                rule=str(obj["rule"]).strip(),
                evidence=dict(obj.get("evidence") or {}),
                added=str(obj.get("added", "")),
                status=str(obj["status"]),
            )
        )
    return out


_ACTIVE: contextvars.ContextVar[list | None] = contextvars.ContextVar("generation_lessons", default=None)


@contextmanager
def use_lessons(lessons: list["Lesson"]):
    """Pin the lesson set for one generation run (worker threads started with submit_in_context inherit it)."""
    token = _ACTIVE.set(list(lessons))
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def current_lessons() -> list["Lesson"]:
    pinned = _ACTIVE.get()
    return pinned if pinned is not None else load_lessons()


def lessons_for(chapter_id: str, sub_skill_id: str, seed_archetype: str = "") -> list["Lesson"]:
    return select_lessons(current_lessons(), chapter_id, sub_skill_id, seed_archetype)


def lessons_hash(lessons: list[Lesson]) -> str:
    """Short hash of the active lessons (id, scope, target, rule). "none" when there are none."""
    active = sorted(
        ({"id": l.id, "scope": l.scope, "target": l.target, "rule": l.rule} for l in lessons if l.status == "active"),
        key=lambda d: d["id"],
    )
    if not active:
        return "none"
    raw = json.dumps(active, ensure_ascii=False, sort_keys=True)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]


def select_lessons(
    lessons: list[Lesson], chapter_id: str, sub_skill_id: str, seed_archetype: str = ""
) -> list[Lesson]:
    """Matching active lessons for one slot: narrowest scope first, ≤3 in total, ≤2 global."""
    picked: list[Lesson] = []
    n_global = 0
    for scope in SCOPES:
        for l in sorted((x for x in lessons if x.scope == scope), key=lambda x: x.id):
            if len(picked) >= MAX_PER_SLOT:
                return picked
            if not l.matches(chapter_id, sub_skill_id, seed_archetype):
                continue
            if scope == "global":
                if n_global >= MAX_GLOBAL:
                    continue
                n_global += 1
            picked.append(l)
    return picked


def prompt_block(selected: list[Lesson]) -> str:
    if not selected:
        return ""
    return "\nบทเรียนจากโจทย์ที่เคยไม่ผ่าน (ต้องทำตาม):\n" + "\n".join(f"- {l.rule}" for l in selected) + "\n"


def inline_hint(selected: list[Lesson]) -> str:
    return (" | บทเรียน: " + "; ".join(l.rule for l in selected)) if selected else ""


# ----------------------------------------------------------------------------- candidates (offline)
def _concentration(rows: list[dict]) -> tuple[str, float]:
    counts: dict[str, int] = {}
    for r in rows:
        a = str(r.get("seed_archetype", "") or "")
        counts[a] = counts.get(a, 0) + 1
    if not counts:
        return "", 0.0
    top, n = max(counts.items(), key=lambda kv: kv[1])
    return top, n / len(rows)


_RULE_TEMPLATES = {
    "AMBIGUOUS_WORDING": "ต้องระบุเงื่อนไขและสิ่งที่ถามให้ชัดเจนครบทุกตัวแปร (เช่น ชนิดของจำนวน ช่วงของตัวแปร หน่วย)",
    "OFF_SYLLABUS": "ห้ามใช้เนื้อหานอกหลักสูตร สสวท. 2560 ในหัวข้อนี้",
    "ASKED_WRONG_QUANTITY": "ต้องถามหาปริมาณเดียวกับที่ seed กำหนดไว้ ห้ามเปลี่ยนสิ่งที่ถาม",
    "OTHER": "ต้องตรวจโจทย์ให้ตรงตามสเปกก่อนส่ง",
}


def lesson_candidates(failures: list[dict], min_count: int = 3) -> list[dict]:
    """Group failures by (category, sub_skill) and say which fix level fits, following README's rule:

    1. a code-checkable category -> a new or stricter code gate,
    2. failures concentrated on one seed archetype (≥ 60 %) -> fix that seed + a regression test,
    3. otherwise (wording, syllabus, asked quantity) -> a draft prompt lesson for a person to review.
    """
    groups: dict[tuple[str, str, str], list[dict]] = {}
    for r in failures:
        key = (str(r.get("category", "OTHER")), str(r.get("chapter", "")), str(r.get("sub_skill", "")))
        groups.setdefault(key, []).append(r)
    out: list[dict] = []
    for (cat, chapter, sub_skill), rows in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        if len(rows) < min_count:
            continue
        top_arch, share = _concentration(rows)
        evidence = {
            "category": cat,
            "count": len(rows),
            "failure_ids": [str(r.get("failure_id", "")) for r in rows[:3] if r.get("failure_id")],
        }
        reasons = sorted({str(r.get("reason", ""))[:80] for r in rows if r.get("reason")})[:3]
        if cat in CODE_CHECKABLE:
            level, action = "code_check", f"Make or tighten a code gate for {cat} (already detectable by code)"
        elif top_arch and share >= 0.6:
            level, action = "fix_seed", f"Fix seed '{top_arch}' ({share:.0%} of these failures) and add a regression test"
        else:
            level, action = "prompt_lesson", "Add a prompt lesson (code cannot check this)"
        cand = {
            "level": level,
            "action": action,
            "category": cat,
            "chapter": chapter,
            "sub_skill": sub_skill,
            "top_seed_archetype": top_arch,
            "top_seed_share": round(share, 2),
            "example_reasons": reasons,
            "evidence": evidence,
        }
        if level == "prompt_lesson":
            cand["draft_lesson"] = {
                "id": "L???",
                "scope": "sub_skill" if sub_skill else "global",
                "target": sub_skill,
                "rule": _RULE_TEMPLATES.get(cat, _RULE_TEMPLATES["OTHER"]),
                "evidence": evidence,
                "added": "",
                "status": "active",
            }
        out.append(cand)
    return out


def _in_scope(lesson: Lesson, chapter: str, sub_skill: str, archetype: str) -> bool:
    return Lesson(lesson.id, lesson.scope, lesson.target, lesson.rule, status="active").matches(chapter, sub_skill, archetype)


def retire_suggestions(lessons: list[Lesson], failures: list[dict], items: list[dict]) -> list[dict]:
    """For each active lesson: target-category failures per 100 in-scope items, with vs without the lesson.

    "With" = items/failures whose ``lessons`` list contains the lesson id. A lesson seen on at least
    ``MIN_ITEMS_FOR_RETIRE`` items whose rate did not go down is suggested for ``retired``.
    """
    out: list[dict] = []
    for l in lessons:
        if l.status != "active":
            continue
        cat = str(l.evidence.get("category", ""))
        n_with = n_without = f_with = f_without = 0
        for it in items:
            if not _in_scope(l, str(it.get("chapter_id", "")), str(it.get("sub_skill_id", "")), str(it.get("gate_seed_archetype", ""))):
                continue
            if l.id in (it.get("gate_lessons") or []):
                n_with += 1
            else:
                n_without += 1
        for f in failures:
            if cat and f.get("category") != cat:
                continue
            if not _in_scope(l, str(f.get("chapter", "")), str(f.get("sub_skill", "")), str(f.get("seed_archetype", ""))):
                continue
            if l.id in (f.get("lessons") or []):
                f_with += 1
            else:
                f_without += 1
        rate_with = round(100.0 * f_with / n_with, 2) if n_with else None
        rate_without = round(100.0 * f_without / n_without, 2) if n_without else None
        retire = (
            n_with >= MIN_ITEMS_FOR_RETIRE
            and rate_without is not None
            and rate_with is not None
            and rate_with >= rate_without
        )
        out.append(
            {
                "id": l.id,
                "category": cat,
                "items_with": n_with,
                "items_without": n_without,
                "rate_with": rate_with,
                "rate_without": rate_without,
                "suggest": "retire" if retire else ("keep" if n_with >= MIN_ITEMS_FOR_RETIRE else "wait"),
            }
        )
    return out


def render_candidates_markdown(cands: list[dict], retire: list[dict]) -> str:
    lines = [
        "# Lesson candidates (draft for a person to read)",
        "",
        "Nothing here is applied automatically. To use a prompt lesson, copy it into",
        "`config/generation_lessons.json`, give it a new id, check the rule, and set `added`.",
        "",
        "| level | category | chapter | sub_skill | count | top seed (share) | action |",
        "| :--- | :--- | :--- | :--- | ---: | :--- | :--- |",
    ]
    for c in cands:
        lines.append(
            f"| {c['level']} | {c['category']} | {c['chapter']} | {c['sub_skill']} | {c['evidence']['count']} | "
            f"{c['top_seed_archetype'] or '-'} ({c['top_seed_share']:.0%}) | {c['action']} |"
        )
    drafts = [c["draft_lesson"] for c in cands if "draft_lesson" in c]
    if drafts:
        lines += ["", "## Draft prompt lessons", "", "```json", json.dumps(drafts, ensure_ascii=False, indent=2), "```"]
    if retire:
        lines += ["", f"## Active lessons: keep or retire (needs ≥ {MIN_ITEMS_FOR_RETIRE} items with the lesson)", "",
                  "| id | category | items with | items without | rate with /100 | rate without /100 | suggest |",
                  "| :--- | :--- | ---: | ---: | ---: | ---: | :--- |"]
        for r in retire:
            lines.append(
                f"| {r['id']} | {r['category']} | {r['items_with']} | {r['items_without']} | "
                f"{'-' if r['rate_with'] is None else r['rate_with']} | {'-' if r['rate_without'] is None else r['rate_without']} | {r['suggest']} |"
            )
    return "\n".join(lines) + "\n"
