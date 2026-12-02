"""Freeze a forecast before the real exam, then score it once the real paper is out.

Workflow for year 2570:
1. ``python -m src.pipeline freeze-forecast --target-year 2570`` (done once, before the exam)
   copies the blueprint to ``results/forecast_2570/prediction_frozen.json`` with its SHA-256,
   the git commit and the date. Never edit that file afterwards.
2. After the exam, fill ``results/forecast_2570/actual.csv`` (one row per question).
3. ``python -m src.pipeline score-forecast --target-year 2570`` writes ``score.json``
   comparing the frozen forecast with three parameter-free baselines.
"""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from src.backtest import BASELINE_MODES, baseline_distribution, evaluate_skill_sets
from src.run_log import git_commit, results_dir
from src.schema import ExamQuestion, load_syllabus

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = PROJECT_ROOT / "data" / "reports"

ACTUAL_COLUMNS = ("question_number", "question_format", "primary_chapter", "sub_skills", "note")


def forecast_dir(target_year_be: int) -> Path:
    return results_dir() / f"forecast_{target_year_be}"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expected_hits_from_backtest(backtest_path: Path = REPORTS_DIR / "ablation_backtest.json") -> float | None:
    """Mean number of distinct sub-skills per past paper, taken from the backtest's test folds."""
    if not backtest_path.exists():
        return None
    data = json.loads(backtest_path.read_text(encoding="utf-8"))
    per_year: dict[int, int] = {}
    for f in data.get("folds", []):
        per_year[int(f["test_year_be"])] = int(f["actual_unique_skills"])
    if not per_year:
        return None
    return round(sum(per_year.values()) / len(per_year), 3)


def freeze_forecast(target_year_be: int, force: bool = False) -> Path:
    src = REPORTS_DIR / f"topic_blueprint_{target_year_be}.json"
    if not src.exists():
        raise FileNotFoundError(f"{src} not found; run `python -m src.pipeline forecast` first")
    out_dir = forecast_dir(target_year_be)
    out = out_dir / "prediction_frozen.json"
    if out.exists() and not force:
        raise FileExistsError(f"{out} already exists. A frozen forecast must not be overwritten.")
    blueprint = json.loads(src.read_text(encoding="utf-8"))
    payload = {
        "frozen_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source_file": str(src.relative_to(PROJECT_ROOT)),
        "source_sha256": _sha256(src),
        "source_commit": git_commit(),
        "expected_hits": expected_hits_from_backtest(),
        "note": "Do not edit. Compare with actual.csv after the exam using `score-forecast`.",
        "forecast": blueprint,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    template = out_dir / "actual.csv"
    if not template.exists():
        with template.open("w", encoding="utf-8", newline="") as fh:
            csv.writer(fh).writerow(ACTUAL_COLUMNS)
    return out


def load_actual_csv(path: Path) -> list[dict]:
    """Read the real paper's labels. `sub_skills` may list several ids separated by `;`."""
    syllabus = load_syllabus()
    chapters = syllabus.valid_chapter_ids()
    skills = syllabus.valid_sub_skill_ids()
    rows: list[dict] = []
    with path.open(encoding="utf-8", newline="") as fh:
        for i, row in enumerate(csv.DictReader(fh), start=2):
            if not any((v or "").strip() for v in row.values()):
                continue
            ch = (row.get("primary_chapter") or "").strip()
            sks = [s.strip() for s in (row.get("sub_skills") or "").split(";") if s.strip()]
            if ch not in chapters:
                raise ValueError(f"{path.name} line {i}: unknown primary_chapter {ch!r}")
            bad = [s for s in sks if s not in skills]
            if bad or not sks:
                raise ValueError(f"{path.name} line {i}: unknown or missing sub_skills {bad or sks!r}")
            rows.append(
                {
                    "question_number": int(row.get("question_number") or 0),
                    "question_format": (row.get("question_format") or "").strip(),
                    "primary_chapter": ch,
                    "sub_skills": sks,
                }
            )
    return rows


def _metrics(probs: dict[str, float], actual_skills: set[str], expected_hits: float) -> dict:
    r10, r15, brier, ll, n_act = evaluate_skill_sets(probs, actual_skills, expected_hits=expected_hits)
    return {
        "recall_at_10": r10,
        "recall_at_15": r15,
        "brier_score": brier,
        "log_loss": ll,
        "actual_unique_skills": n_act,
    }


def score_forecast(
    frozen: dict,
    actual_rows: list[dict],
    train_questions: list[ExamQuestion] | None = None,
) -> dict:
    fc = frozen["forecast"]
    target = int(fc["target_year_be"])
    expected_hits = float(frozen.get("expected_hits") or 30.0)
    actual_skills = {s for r in actual_rows for s in r["sub_skills"]}

    result: dict = {
        "target_year_be": target,
        "scored_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "frozen_sha256": frozen.get("source_sha256"),
        "n_actual_questions": len(actual_rows),
        "expected_hits_used": expected_hits,
        "models": {},
    }
    result["models"][fc.get("mode", "forecast")] = _metrics(fc["subskill_probs"], actual_skills, expected_hits)

    train = train_questions or []
    for base in BASELINE_MODES:
        if base != "naive_uniform" and not train:
            result["models"][base] = {"skipped": "needs past exam data (data/parsed or data/metadata)"}
            continue
        probs = baseline_distribution(train, target_year_be=target, kind=base)
        result["models"][base] = _metrics(probs, actual_skills, expected_hits)

    pred_ch = Counter(s["chapter_id"] for s in fc.get("slots", []))
    act_ch = Counter(r["primary_chapter"] for r in actual_rows)
    all_chs = set(pred_ch) | set(act_ch)
    result["chapter_slot_hits"] = sum(min(pred_ch[c], act_ch[c]) for c in all_chs)
    result["chapter_mae"] = round(sum(abs(pred_ch[c] - act_ch[c]) for c in all_chs) / max(1, len(all_chs)), 4)
    result["chapters"] = {c: {"predicted": pred_ch[c], "actual": act_ch[c]} for c in sorted(all_chs)}
    return result


def score_and_save(target_year_be: int, train_questions: list[ExamQuestion] | None = None) -> Path:
    d = forecast_dir(target_year_be)
    frozen_path = d / "prediction_frozen.json"
    frozen = json.loads(frozen_path.read_text(encoding="utf-8"))
    actual = load_actual_csv(d / "actual.csv")
    if not actual:
        raise ValueError(f"{d / 'actual.csv'} has no rows yet; fill it in after the exam")
    score = score_forecast(frozen, actual, train_questions)
    out = d / "score.json"
    out.write_text(json.dumps(score, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out
