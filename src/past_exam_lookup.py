"""Past-exam example lookup (metadata index, NOT embedding/vector RAG) for A-Level Math 1.

Indexes parsed historical exams (`data/parsed/tier1.jsonl` + `data/parsed/tier3.jsonl`)
in memory (<1 ms lookup) to provide diverse, difficulty-aligned style examples and
real IPST/TCAS key traps during question generation.
"""

from __future__ import annotations

import json
import random
import re
import threading
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
TIER1_PATH = PROJECT_ROOT / "data" / "parsed" / "tier1.jsonl"
TIER3_PATH = PROJECT_ROOT / "data" / "parsed" / "tier3.jsonl"


def _normalize_for_copy_check(text: str) -> str:
    t = re.sub(r"\d+(?:\.\d+)?", "N", text or "")
    t = re.sub(r"\s+", " ", t).strip().lower()
    return t


def is_too_similar_to_reference(candidate_stem: str, rag_stems: list[str], threshold: float = 0.60) -> bool:
    """Anti-copy guard: return True if generated stem copies a retrieved past-exam reference too closely."""
    if not candidate_stem or not rag_stems:
        return False
    norm_cand = _normalize_for_copy_check(candidate_stem)
    if len(norm_cand) < 20:
        return False
    for ref in rag_stems:
        norm_ref = _normalize_for_copy_check(ref)
        if len(norm_ref) < 20:
            continue
        if SequenceMatcher(None, norm_cand, norm_ref).ratio() >= threshold:
            return True
    return False


class PastExamBank:
    """In-memory metadata index over Tier 1 (A-Level) + Tier 3 (Saman/PAT1) questions."""

    def __init__(self, paths: list[Path] | None = None) -> None:
        self._paths = paths or [TIER1_PATH, TIER3_PATH]
        self._lock = threading.Lock()
        self._mtimes: tuple[float, ...] = ()
        self._records: list[dict] = []
        self._by_chapter: dict[str, list[dict]] = defaultdict(list)
        self._by_skill: dict[str, list[dict]] = defaultdict(list)
        self._reload_if_needed()

    def _current_mtimes(self) -> tuple[float, ...]:
        return tuple(p.stat().st_mtime if p.exists() else 0.0 for p in self._paths)

    def _reload_if_needed(self) -> None:
        mtimes = self._current_mtimes()
        if mtimes == self._mtimes and self._records:
            return
        with self._lock:
            mtimes = self._current_mtimes()
            if mtimes == self._mtimes and self._records:
                return
            records: list[dict] = []
            by_chapter: dict[str, list[dict]] = defaultdict(list)
            by_skill: dict[str, list[dict]] = defaultdict(list)
            seen_ids: set[str] = set()
            for p in self._paths:
                if not p.exists():
                    continue
                for line in p.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    qid = str(obj.get("question_id") or "")
                    stem = str(obj.get("stem_latex") or "").strip()
                    ch = str(obj.get("primary_chapter") or "").strip()
                    if not qid or not stem or not ch or qid in seen_ids:
                        continue
                    seen_ids.add(qid)
                    records.append(obj)
                    by_chapter[ch].append(obj)
                    for sk in obj.get("sub_skills") or []:
                        by_skill[str(sk)].append(obj)
            self._records = records
            self._by_chapter = by_chapter
            self._by_skill = by_skill
            self._mtimes = mtimes

    def stats(self) -> dict:
        self._reload_if_needed()
        years = [int(r["exam_year_be"]) for r in self._records if r.get("exam_year_be")]
        t1 = sum(1 for r in self._records if r.get("tier") == "tier_1_target")
        t3 = sum(1 for r in self._records if r.get("tier") == "tier_3_legacy")
        return {
            "total_questions": len(self._records),
            "tier1_count": t1,
            "tier3_count": t3,
            "chapters_covered": len(self._by_chapter),
            "sub_skills_covered": len(self._by_skill),
            "min_year_be": min(years) if years else None,
            "max_year_be": max(years) if years else None,
        }

    def retrieve_examples(
        self,
        chapter_id: str,
        sub_skill_id: str = "",
        difficulty_level: int = 1,
        k: int = 2,
        exclude_ids: set[str] | None = None,
        rng: random.Random | None = None,
    ) -> list[dict]:
        """Retrieve top-k diverse historical questions matching chapter, sub_skill, and difficulty."""
        self._reload_if_needed()
        pool = list(self._by_chapter.get(chapter_id, []))
        if sub_skill_id:
            skill_hits = self._by_skill.get(sub_skill_id, [])
            seen = {r["question_id"] for r in pool}
            for r in skill_hits:
                if r["question_id"] not in seen:
                    pool.append(r)
                    seen.add(r["question_id"])
        if not pool:
            return []

        excluded = exclude_ids or set()
        rand = rng or random
        scored: list[tuple[float, dict]] = []

        for q in pool:
            score = 0.0
            skills = q.get("sub_skills") or []
            if sub_skill_id and sub_skill_id in skills:
                score += 5.0
            if q.get("primary_chapter") == chapter_id:
                score += 2.0

            diff = str(q.get("difficulty") or "medium").lower()
            tier = str(q.get("tier") or "")
            src = str(q.get("source_name") or "").upper()
            n_sec = len(q.get("secondary_chapters") or [])

            if difficulty_level <= 1:
                if tier == "tier_1_target":
                    score += 2.0
                if diff in ("easy", "medium"):
                    score += 1.5
            elif difficulty_level == 2:
                if diff in ("medium", "hard"):
                    score += 2.0
                if n_sec >= 1:
                    score += 1.0
            else:
                if diff == "hard":
                    score += 2.5
                if "PAT1" in src:
                    score += 1.5
                if n_sec >= 1:
                    score += 1.5

            yr = q.get("exam_year_be")
            if isinstance(yr, int) and yr >= 2564:
                score += 1.2
            if q.get("question_style") == "word_problem":
                score += 0.6
            if q.get("key_trap"):
                score += 0.5
            if q.get("has_diagram"):
                # Avoid visual-only references that rely on missing diagrams
                score -= 2.5
            if q["question_id"] in excluded:
                score -= 10.0

            # Controlled stochasticity for cross-exam variety
            score += rand.uniform(0.0, 1.8)
            scored.append((score, q))

        scored.sort(key=lambda pair: pair[0], reverse=True)

        # Pick top-k while encouraging distinct exam years and styles
        chosen: list[dict] = []
        used_years: set[int | None] = set()
        used_styles: set[str] = set()
        for _, q in scored:
            if len(chosen) >= k:
                break
            yr = q.get("exam_year_be")
            st = str(q.get("question_style") or "")
            if chosen and yr in used_years and st in used_styles and len(scored) > k * 2:
                continue
            chosen.append(q)
            used_years.add(yr)
            used_styles.add(st)

        # Fallback fill if diversity filter skipped too many
        if len(chosen) < k:
            chosen_ids = {c["question_id"] for c in chosen}
            for _, q in scored:
                if len(chosen) >= k:
                    break
                if q["question_id"] not in chosen_ids:
                    chosen.append(q)
                    chosen_ids.add(q["question_id"])
        return chosen

    def format_reference_context(
        self,
        chapter_id: str,
        sub_skill_id: str = "",
        difficulty_level: int = 1,
        k: int = 2,
        exclude_ids: set[str] | None = None,
    ) -> tuple[str, list[str], list[str]]:
        """Build a compact Thai+LaTeX past-exam prompt section + return (prompt_block, used_ids, ref_stems)."""
        examples = self.retrieve_examples(
            chapter_id=chapter_id,
            sub_skill_id=sub_skill_id,
            difficulty_level=difficulty_level,
            k=k,
            exclude_ids=exclude_ids,
        )
        if not examples:
            return "", [], []

        used_ids = [str(e["question_id"]) for e in examples]
        ref_stems = [str(e.get("stem_latex") or "") for e in examples]

        # Collect up to 4 unique real traps for this skill/chapter
        traps: list[str] = []
        for e in examples:
            tr = str(e.get("key_trap") or "").strip()
            if tr and tr not in traps:
                traps.append(tr)
        if len(traps) < 4:
            extra_pool = self._by_skill.get(sub_skill_id) or self._by_chapter.get(chapter_id) or []
            for e in extra_pool[:25]:
                tr = str(e.get("key_trap") or "").strip()
                if tr and tr not in traps:
                    traps.append(tr)
                if len(traps) >= 4:
                    break

        lines = [
            "PAST-EXAM STYLE & TRAP INSPIRATION (จากคลังข้อสอบจริง — ห้ามลอกตัวเลขหรือสถานการณ์เดิม ให้ดัดแปลงโครงสร้างใหม่ทั้งหมด):"
        ]
        for idx, e in enumerate(examples, start=1):
            yr = e.get("exam_year_be") or "ย้อนหลัง"
            style = e.get("question_style") or "pure_math"
            diff = e.get("difficulty") or "medium"
            stem_snip = str(e.get("stem_latex") or "").replace("\n", " ").strip()
            if len(stem_snip) > 260:
                stem_snip = stem_snip[:257] + "..."
            trap_txt = str(e.get("key_trap") or "-").strip()
            lines.append(
                f"  - ตัวอย่างอ้างอิง #{idx} [ปี {yr} | {style} | {diff}]: {stem_snip}\n"
                f"    จุดหลอกเดิม: {trap_txt}"
            )
        if traps:
            lines.append("  - รวมจุดหลอก (Key Traps) ที่ข้อสอบจริงเคยวัดในหัวข้อนี้: " + " ; ".join(traps[:4]))

        return "\n".join(lines), used_ids, ref_stems


_DEFAULT_BANK: PastExamBank | None = None
_BANK_LOCK = threading.Lock()


def get_past_exam_bank() -> PastExamBank:
    global _DEFAULT_BANK
    if _DEFAULT_BANK is None:
        with _BANK_LOCK:
            if _DEFAULT_BANK is None:
                _DEFAULT_BANK = PastExamBank()
    return _DEFAULT_BANK
