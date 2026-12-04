"""Blind human rating of generated questions, and the quality report built from the ratings.

1. ``python -m src.pipeline eval-sheet --exam data/reports/jobs/*/exam.json --n 30``
   writes ``eval/sheets/rating_sheet_<tag>.csv`` (question text + empty rating columns; git-ignored
   because it may hold real exam text) and ``eval/keys/key_<tag>.csv`` (which item is AI or real).
   Raters see only ``item_id``, never the source.
2. Each rater fills the rating columns (Google Sheets is fine) and saves a CSV into
   ``eval/ratings/`` (one file per rater, any name). Only item_id + rating columns are read.
3. ``python -m src.pipeline eval-report`` writes ``results/quality_report.json`` with
   Wilson 95% CIs, Cohen's kappa between raters, and per-chapter / per-difficulty breakdowns.

Rubric: see ``eval/RUBRIC.md``.
"""

from __future__ import annotations

import csv
import json
import math
import random
from collections import defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

from src.run_log import results_dir

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = PROJECT_ROOT / "eval"

RATING_COLUMNS = (
    "rater",
    "answer_correct",  # 1 = key is correct, 0 = wrong
    "clarity",  # 1 = ambiguous ... 3 = only one reading
    "in_syllabus",  # 1 = within IPST 2560, 0 = not
    "difficulty_vs_real",  # easier | similar | harder
    "distractors",  # 1-3, blank for numeric questions
    "note",
)
SHEET_COLUMNS = ("item_id", "chapter", "format", "question", "choices", "answer_key", "solution") + RATING_COLUMNS
KEY_COLUMNS = ("item_id", "source", "run_id", "slot_number", "chapter_id", "sub_skill_id", "question_format", "difficulty_stars", "ref")


# ----------------------------------------------------------------------------- statistics
def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4))


def cohen_kappa(a: list, b: list) -> float | None:
    """Cohen's kappa for two raters' labels on the same items (None when undefined)."""
    if len(a) != len(b) or not a:
        return None
    labels = sorted(set(a) | set(b), key=str)
    n = len(a)
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pe = sum((a.count(lab) / n) * (b.count(lab) / n) for lab in labels)
    if pe >= 1.0:
        return None
    return round((po - pe) / (1 - pe), 4)


def _rate(flags: list[bool]) -> dict:
    n = len(flags)
    k = sum(flags)
    lo, hi = wilson_ci(k, n)
    return {"n": n, "rate": round(k / n, 4) if n else None, "ci95": [lo, hi]}


# ----------------------------------------------------------------------------- rating sheet
_CHAPTER_NAMES: dict[str, str] | None = None


def _chapter_display(chapter_id: str) -> str:
    """Thai chapter name from the curriculum, the same for AI and real items (keeps the sheet blind).

    Generated items carry ``chapter_th`` but real ones only ``primary_chapter``; showing each
    source's own field would reveal which rows are real.
    """
    global _CHAPTER_NAMES
    if _CHAPTER_NAMES is None:
        try:
            from src.frequency_forecaster import load_curriculum

            _CHAPTER_NAMES = {c["chapter_id"]: c["name_th"] for c in load_curriculum().get("chapters", [])}
        except Exception:
            _CHAPTER_NAMES = {}
    return _CHAPTER_NAMES.get(chapter_id, chapter_id)


def _answer_display(answer, question_format: str) -> str:
    """Same answer-key format for both sources: MCQ keys as a bare choice number."""
    text = str(answer if answer is not None else "").strip()
    if question_format == "mcq_5":
        digits = text.strip("()（）. ").removeprefix("ข้อ").strip("()（）. ")
        if digits in {"1", "2", "3", "4", "5"}:
            return digits
    return text

def _load_exam_items(paths: list[Path]) -> list[dict]:
    items: list[dict] = []
    for p in paths:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("items", [])
        for it in data:
            it = dict(it)
            it["_file"] = str(p)
            items.append(it)
    return items


def build_rating_sheet(
    exam_paths: list[Path],
    n: int = 30,
    real_paths: list[Path] | None = None,
    n_real: int = 0,
    tag: str | None = None,
    seed: int = 2570,
) -> tuple[Path, Path]:
    """Sample generated (and optionally real) questions into a shuffled, blind rating sheet."""
    rng = random.Random(seed)
    tag = tag or datetime.now().strftime("%Y%m%d")
    generated = _load_exam_items(exam_paths)
    rng.shuffle(generated)
    picked: list[tuple[str, dict]] = [("generated", it) for it in generated[:n]]

    if real_paths and n_real > 0:
        from src.backtest import load_jsonl_dataset

        real = [q.model_dump(mode="json") for q in load_jsonl_dataset(real_paths)]
        real = [q for q in real if q.get("tier") == "tier_1_target"] or real
        rng.shuffle(real)
        for q in real[:n_real]:
            picked.append(
                (
                    "real",
                    {
                        "chapter_id": q["primary_chapter"],
                        "sub_skill_id": (q.get("sub_skills") or [""])[0],
                        "question_format": q["question_format"],
                        "stem_latex": q["stem_latex"],
                        "choices_latex": q.get("choices_latex", []),
                        "answer": q["answer"],
                        "solution_steps_th": "",
                        "ref": q["question_id"],
                    },
                )
            )
    rng.shuffle(picked)

    sheets = EVAL_DIR / "sheets"
    keys = EVAL_DIR / "keys"
    sheets.mkdir(parents=True, exist_ok=True)
    keys.mkdir(parents=True, exist_ok=True)
    sheet_path = sheets / f"rating_sheet_{tag}.csv"
    key_path = keys / f"key_{tag}.csv"
    with sheet_path.open("w", encoding="utf-8-sig", newline="") as fs, key_path.open("w", encoding="utf-8", newline="") as fk:
        ws = csv.DictWriter(fs, fieldnames=SHEET_COLUMNS)
        wk = csv.DictWriter(fk, fieldnames=KEY_COLUMNS)
        ws.writeheader()
        wk.writeheader()
        for i, (source, it) in enumerate(picked, start=1):
            item_id = f"{tag}-{i:03d}"
            choices = it.get("choices_latex") or []
            ws.writerow(
                {
                    "item_id": item_id,
                    "chapter": _chapter_display(it.get("chapter_id", "")),
                    "format": it.get("question_format", ""),
                    "question": it.get("stem_latex", ""),
                    "choices": " | ".join(f"({j}) {c}" for j, c in enumerate(choices, start=1)),
                    "answer_key": _answer_display(it.get("answer", ""), it.get("question_format", "")),
                    # Real questions have no stored solution; show none for either source to keep it blind.
                    "solution": "",
                }
            )
            wk.writerow(
                {
                    "item_id": item_id,
                    "source": source,
                    "run_id": it.get("run_id", ""),
                    "slot_number": it.get("slot_number", ""),
                    "chapter_id": it.get("chapter_id", ""),
                    "sub_skill_id": it.get("sub_skill_id", ""),
                    "question_format": it.get("question_format", ""),
                    "difficulty_stars": it.get("difficulty_stars", ""),
                    "ref": it.get("ref", it.get("_file", "")),
                }
            )
    return sheet_path, key_path


# ----------------------------------------------------------------------------- report
def _to_int(v: str | None) -> int | None:
    try:
        return int(float(str(v).strip()))
    except (TypeError, ValueError):
        return None


def load_ratings(ratings_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for p in sorted(ratings_dir.glob("*.csv")):
        with p.open(encoding="utf-8-sig", newline="") as fh:
            for row in csv.DictReader(fh):
                if not (row.get("item_id") or "").strip():
                    continue
                if (row.get("answer_correct") or "").strip() == "":
                    continue  # not rated yet
                rows.append(
                    {
                        "item_id": row["item_id"].strip(),
                        "rater": (row.get("rater") or p.stem).strip() or p.stem,
                        "answer_correct": _to_int(row.get("answer_correct")),
                        "clarity": _to_int(row.get("clarity")),
                        "in_syllabus": _to_int(row.get("in_syllabus")),
                        "difficulty_vs_real": (row.get("difficulty_vs_real") or "").strip().lower(),
                        "distractors": _to_int(row.get("distractors")),
                    }
                )
    return rows


def load_keys(keys_dir: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for p in sorted(keys_dir.glob("*.csv")):
        with p.open(encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                out[row["item_id"]] = row
    return out


def _mean(xs: list[float]) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def build_quality_report(ratings: list[dict], keys: dict[str, dict]) -> dict:
    by_item: dict[str, list[dict]] = defaultdict(list)
    for r in ratings:
        by_item[r["item_id"]].append(r)

    items: list[dict] = []
    for item_id, rs in by_item.items():
        key = keys.get(item_id, {})
        votes = [r["answer_correct"] for r in rs if r["answer_correct"] is not None]
        clar = [r["clarity"] for r in rs if r["clarity"] is not None]
        syl = [r["in_syllabus"] for r in rs if r["in_syllabus"] is not None]
        diffs = [r["difficulty_vs_real"] for r in rs if r["difficulty_vs_real"]]
        items.append(
            {
                "item_id": item_id,
                "source": key.get("source", "unknown"),
                "chapter_id": key.get("chapter_id", ""),
                "difficulty_stars": key.get("difficulty_stars", ""),
                # Majority vote; a tie counts as NOT correct (conservative).
                "answer_correct": sum(votes) * 2 > len(votes) if votes else None,
                "clear": (_mean(clar) or 0) >= 2.5 if clar else None,
                "in_syllabus": sum(syl) * 2 > len(syl) if syl else None,
                "difficulty_vs_real": max(set(diffs), key=diffs.count) if diffs else "",
                "distractors_mean": _mean([r["distractors"] for r in rs]),
                "n_raters": len(rs),
            }
        )

    def summarise(group: list[dict]) -> dict:
        diff_counts: dict[str, int] = defaultdict(int)
        for it in group:
            if it["difficulty_vs_real"]:
                diff_counts[it["difficulty_vs_real"]] += 1
        return {
            "n_items": len(group),
            "answer_correct": _rate([bool(it["answer_correct"]) for it in group if it["answer_correct"] is not None]),
            "clear": _rate([bool(it["clear"]) for it in group if it["clear"] is not None]),
            "in_syllabus": _rate([bool(it["in_syllabus"]) for it in group if it["in_syllabus"] is not None]),
            "difficulty_vs_real": dict(diff_counts),
            "distractors_mean": _mean([it["distractors_mean"] for it in group]),
        }

    report: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_ratings": len(ratings),
        "raters": sorted({r["rater"] for r in ratings}),
        "by_source": {},
        "by_chapter": {},
        "by_difficulty_stars": {},
        "agreement": {},
    }
    for src in sorted({it["source"] for it in items}):
        report["by_source"][src] = summarise([it for it in items if it["source"] == src])
    gen = [it for it in items if it["source"] == "generated"]
    for ch in sorted({it["chapter_id"] for it in gen}):
        report["by_chapter"][ch] = summarise([it for it in gen if it["chapter_id"] == ch])
    for st in sorted({str(it["difficulty_stars"]) for it in gen}):
        report["by_difficulty_stars"][st] = summarise([it for it in gen if str(it["difficulty_stars"]) == st])

    # Pairwise Cohen's kappa on items both raters scored.
    per_rater: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in ratings:
        per_rater[r["rater"]][r["item_id"]] = r
    for field in ("answer_correct", "clarity", "in_syllabus"):
        pairs = {}
        for a, b in combinations(sorted(per_rater), 2):
            common = sorted(set(per_rater[a]) & set(per_rater[b]))
            xa = [per_rater[a][i][field] for i in common]
            xb = [per_rater[b][i][field] for i in common]
            keep = [(x, y) for x, y in zip(xa, xb) if x is not None and y is not None]
            if keep:
                pairs[f"{a}|{b}"] = {"n": len(keep), "kappa": cohen_kappa([x for x, _ in keep], [y for _, y in keep])}
        if pairs:
            ks = [v["kappa"] for v in pairs.values() if v["kappa"] is not None]
            report["agreement"][field] = {"pairs": pairs, "mean_kappa": _mean(ks)}
    report["items"] = items
    return report


def write_quality_report(
    ratings_dir: Path = EVAL_DIR / "ratings",
    keys_dir: Path = EVAL_DIR / "keys",
    out_path: Path | None = None,
) -> Path:
    report = build_quality_report(load_ratings(ratings_dir), load_keys(keys_dir))
    out = out_path or (results_dir() / "quality_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out
