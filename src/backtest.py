"""Walk-Forward Ablation Backtester (Zero Leakage) for A-Level Math 1."""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from src.frequency_forecaster import (
    ModelHyperparams,
    ModelMode,
    allocate_blueprint_slots,
    compute_cross_topic_pairs,
    predict_subskill_distribution,
)
from src.schema import DatasetTier, ExamQuestion, load_syllabus


@dataclass(frozen=True)
class FoldMetrics:
    test_year_be: int
    mode: str
    recall_at_10: float
    recall_at_15: float
    brier_score: float
    log_loss: float
    actual_unique_skills: int
    chapter_slot_hits: int = 0
    chapter_mae: float = 0.0


def evaluate_prediction(
    predicted_probs: dict[str, float],
    actual_questions: list[ExamQuestion],
    expected_hits: float = 25.0,
) -> tuple[float, float, float, float, int]:
    """Compute Recall@10, Recall@15, Brier Score, and Log-Loss against a test year's exam.

    `expected_hits` MUST come strictly from training folds (or a fixed prior), never from the test set.
    """
    actual_skills = {sk for q in actual_questions for sk in q.sub_skills}
    return evaluate_skill_sets(predicted_probs, actual_skills, expected_hits=expected_hits)


def evaluate_skill_sets(
    predicted_probs: dict[str, float],
    actual_skills: set[str],
    expected_hits: float = 25.0,
) -> tuple[float, float, float, float, int]:
    """Same metrics as `evaluate_prediction`, from a plain set of sub-skill ids that appeared."""
    syllabus = load_syllabus()
    all_skills = sorted(syllabus.valid_sub_skill_ids())
    if not actual_skills:
        raise ValueError("actual_questions must contain at least one sub-skill")

    ranked = sorted(all_skills, key=lambda sk: predicted_probs.get(sk, 0.0), reverse=True)
    top10 = set(ranked[:10])
    top15 = set(ranked[:15])

    recall_10 = len(top10 & actual_skills) / min(10, len(actual_skills))
    recall_15 = len(top15 & actual_skills) / min(15, len(actual_skills))

    # Convert probability distribution to marginal presence probability using training-only expected_hits
    brier_sum = 0.0
    logloss_sum = 0.0
    eps = 1e-9
    for sk in all_skills:
        y = 1.0 if sk in actual_skills else 0.0
        p = min(1.0 - eps, max(eps, predicted_probs.get(sk, 0.0) * expected_hits))
        brier_sum += (p - y) ** 2
        logloss_sum += -(y * math.log(p) + (1.0 - y) * math.log(1.0 - p))

    n = len(all_skills)
    return (
        round(recall_10, 4),
        round(recall_15, 4),
        round(brier_sum / n, 5),
        round(logloss_sum / n, 5),
        len(actual_skills),
    )


# Simple baselines with no tuned parameters. The weighted model has to beat these to be worth it.
BASELINE_MODES: tuple[str, ...] = ("naive_uniform", "last_year_repeat", "raw_frequency_tier1")


def baseline_distribution(
    questions: list[ExamQuestion],
    target_year_be: int,
    kind: str,
) -> dict[str, float]:
    """Sub-skill distribution from a parameter-free baseline, using only years before `target_year_be`.

    - ``last_year_repeat``: skills from the most recent past A-Level paper share the mass equally
      (other skills get a small floor so log-loss stays finite).
    - ``raw_frequency_tier1``: unweighted count over all past A-Level papers, +1 smoothing.
    """
    skills = sorted(load_syllabus().valid_sub_skill_ids())
    past = [
        q
        for q in questions
        if q.tier == DatasetTier.TIER_1_TARGET
        and q.exam_year_be is not None
        and q.exam_year_be < target_year_be
    ]
    if kind == "naive_uniform" or not past:
        return {sk: 1.0 / len(skills) for sk in skills}
    if kind == "last_year_repeat":
        last = max(q.exam_year_be for q in past)
        hit = {sk for q in past if q.exam_year_be == last for sk in q.sub_skills}
        raw = {sk: (1.0 if sk in hit else 0.02) for sk in skills}
    elif kind == "raw_frequency_tier1":
        cnt = Counter(sk for q in past for sk in q.sub_skills)
        raw = {sk: cnt.get(sk, 0) + 1.0 for sk in skills}
    else:
        raise ValueError(f"Unknown baseline: {kind}")
    total = sum(raw.values())
    return {sk: v / total for sk, v in raw.items()}


def run_walk_forward_ablation(
    questions: list[ExamQuestion],
    test_years_be: list[int] | None = None,
    params: ModelHyperparams = ModelHyperparams(),
) -> dict:
    """Compare Naive Baseline vs Model A vs Model B vs Model C chronologically."""
    tier1_years = sorted(
        {
            q.exam_year_be
            for q in questions
            if q.tier == DatasetTier.TIER_1_TARGET and q.exam_year_be is not None
        }
    )
    if test_years_be is None:
        # Default: evaluate on the last 2 Tier 1 years (e.g. 2568, 2569)
        test_years_be = tier1_years[-2:] if len(tier1_years) >= 3 else tier1_years[-1:]

    modes: list[str] = [
        "naive_uniform",
        "last_year_repeat",
        "raw_frequency_tier1",
        "model_a_tier1",
        "model_b_tier1_tier2",
        "model_c_full_3tier",
    ]

    folds: list[FoldMetrics] = []
    for yr in test_years_be:
        actual_qs = [
            q for q in questions if q.tier == DatasetTier.TIER_1_TARGET and q.exam_year_be == yr
        ]
        if not actual_qs:
            continue
        # Estimate expected active sub-skills strictly from past Tier 1 years (zero evaluation leakage)
        past_t1_years = sorted(
            {
                q.exam_year_be
                for q in questions
                if q.tier == DatasetTier.TIER_1_TARGET
                and q.exam_year_be is not None
                and q.exam_year_be < yr
            }
        )
        if past_t1_years:
            past_counts = [
                len(
                    {
                        sk
                        for q in questions
                        if q.tier == DatasetTier.TIER_1_TARGET and q.exam_year_be == py
                        for sk in q.sub_skills
                    }
                )
                for py in past_t1_years
            ]
            train_expected_hits = sum(past_counts) / len(past_counts)
        else:
            train_expected_hits = 25.0

        for mode in modes:
            if mode in BASELINE_MODES:
                probs = baseline_distribution(questions, target_year_be=yr, kind=mode)
            else:
                probs = predict_subskill_distribution(
                    questions=questions,
                    target_year_be=yr,
                    mode=mode,  # type: ignore[arg-type]
                    params=params,
                )
            r10, r15, brier, ll, n_act = evaluate_prediction(
                probs, actual_qs, expected_hits=train_expected_hits
            )
            # Evaluate 30-slot chapter allocation accuracy against actual A-Level paper
            pairs = compute_cross_topic_pairs(questions, target_year_be=yr)
            pred_slots = allocate_blueprint_slots(probs, cross_topic_pairs=pairs)
            pred_ch = Counter(s.chapter_id for s in pred_slots)
            act_ch = Counter(q.primary_chapter for q in actual_qs)
            all_chs = set(pred_ch.keys()) | set(act_ch.keys())
            ch_hits = sum(min(pred_ch[c], act_ch[c]) for c in all_chs)
            ch_mae = round(sum(abs(pred_ch[c] - act_ch[c]) for c in all_chs) / max(1, len(all_chs)), 4)

            folds.append(
                FoldMetrics(
                    test_year_be=yr,
                    mode=mode,
                    recall_at_10=r10,
                    recall_at_15=r15,
                    brier_score=brier,
                    log_loss=ll,
                    actual_unique_skills=n_act,
                    chapter_slot_hits=ch_hits,
                    chapter_mae=ch_mae,
                )
            )

    summary: dict[str, dict[str, float]] = {}
    for mode in modes:
        m_folds = [f for f in folds if f.mode == mode]
        if not m_folds:
            continue
        summary[mode] = {
            "mean_recall_at_10": round(sum(f.recall_at_10 for f in m_folds) / len(m_folds), 4),
            "mean_recall_at_15": round(sum(f.recall_at_15 for f in m_folds) / len(m_folds), 4),
            "mean_brier_score": round(sum(f.brier_score for f in m_folds) / len(m_folds), 5),
            "mean_log_loss": round(sum(f.log_loss for f in m_folds) / len(m_folds), 5),
            "mean_chapter_slot_hits": round(sum(f.chapter_slot_hits for f in m_folds) / len(m_folds), 2),
            "mean_chapter_mae": round(sum(f.chapter_mae for f in m_folds) / len(m_folds), 4),
        }

    # Winner selection among the forecasting modes the app can actually use
    # (the extra baselines are only for comparison): lowest Brier Score, tie-break by Recall@15.
    usable = [m for m in summary if m not in ("last_year_repeat", "raw_frequency_tier1")]
    winner = min(
        usable,
        key=lambda m: (summary[m]["mean_brier_score"], -summary[m]["mean_recall_at_15"]),
    ) if usable else "model_b_tier1_tier2"

    beats_baseline = (
        winner != "naive_uniform"
        and "naive_uniform" in summary
        and summary[winner]["mean_brier_score"] < summary["naive_uniform"]["mean_brier_score"]
    )

    # Per-fold comparison of every weighted model against every baseline (lower Brier = better).
    vs_baselines: dict[str, dict[str, dict]] = {}
    for mode in modes:
        if mode in BASELINE_MODES:
            continue
        vs_baselines[mode] = {}
        for base in BASELINE_MODES:
            deltas = []
            for yr in test_years_be:
                fm = next((f for f in folds if f.mode == mode and f.test_year_be == yr), None)
                fb = next((f for f in folds if f.mode == base and f.test_year_be == yr), None)
                if fm and fb:
                    deltas.append(round(fb.brier_score - fm.brier_score, 5))
            if deltas:
                vs_baselines[mode][base] = {
                    "brier_improvement_per_fold": deltas,
                    "mean_brier_improvement": round(sum(deltas) / len(deltas), 5),
                    "folds_won": sum(1 for d in deltas if d > 0),
                    "folds": len(deltas),
                }
    beats_all = bool(vs_baselines.get(winner)) and all(
        v["mean_brier_improvement"] > 0 for v in vs_baselines.get(winner, {}).values()
    )

    return {
        "test_years_be": test_years_be,
        "winner_mode": winner,
        "beats_naive_baseline": beats_baseline,
        "beats_all_baselines": beats_all,
        "vs_baselines": vs_baselines,
        "summary": summary,
        "folds": [asdict(f) for f in folds],
    }


def load_jsonl_dataset(paths: list[Path]) -> list[ExamQuestion]:
    questions: list[ExamQuestion] = []
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                q = ExamQuestion.model_validate_json(line)
                fixed = repair_thai_mojibake(q.source_name)
                questions.append(q if fixed == q.source_name else q.model_copy(update={"source_name": fixed}))
    return questions


def repair_thai_mojibake(text: str) -> str:
    """Undo UTF-8 text that was decoded as cp1252/latin-1 (e.g. "à¸„à¸“..." -> "คณ...").

    Some ingested source names were saved this way, which hides the Thai words that `source_kind_of` looks for.
    Text that is not mojibake is returned unchanged.
    """
    if not text or not any(m in text for m in ("à¸", "à¹")):
        return text
    raw = bytearray()
    for ch in text:
        try:
            raw += ch.encode("cp1252")
        except UnicodeEncodeError:
            if ord(ch) < 256:
                raw.append(ord(ch))
            else:
                return text
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return text


# ---- Metadata-only dataset (committed to the repo so a fresh clone can run the backtest) ----
METADATA_FIELDS = (
    "question_id",
    "tier",
    "source_name",
    "exam_year_be",
    "question_number",
    "question_format",
    "question_style",
    "difficulty",
    "primary_chapter",
    "secondary_chapters",
    "sub_skills",
)
_PLACEHOLDER_STEM = "[metadata only: question text is not stored in the repository]"


def question_to_metadata(q: ExamQuestion) -> dict:
    data = q.model_dump(mode="json")
    return {k: data[k] for k in METADATA_FIELDS}


def load_metadata_dataset(path: Path) -> list[ExamQuestion]:
    """Load metadata rows (no question text) as ExamQuestion objects with placeholder text fields."""
    out: list[ExamQuestion] = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        row["source_name"] = repair_thai_mojibake(row.get("source_name", ""))
        is_mcq = row.get("question_format") == "mcq_5"
        out.append(
            ExamQuestion(
                **row,
                stem_latex=_PLACEHOLDER_STEM,
                choices_latex=["1", "2", "3", "4", "5"] if is_mcq else [],
                answer="1",
            )
        )
    return out


# ---- Extra labelled items (added by hand from public exams; metadata only, never question text) ----
EXTRA_METADATA_DIR = Path(__file__).resolve().parent.parent / "data" / "metadata" / "extra"


def load_extra_metadata(extra_dir: Path = EXTRA_METADATA_DIR) -> list[ExamQuestion]:
    """Load every `data/metadata/extra/*.jsonl`. These rows survive `export-metadata`, which only rewrites
    `exam_metadata.jsonl` from `data/parsed/`."""
    out: list[ExamQuestion] = []
    if not extra_dir.is_dir():
        return out
    for p in sorted(extra_dir.glob("*.jsonl")):
        out.extend(load_metadata_dataset(p))
    return out


def merge_unique(*groups: list[ExamQuestion]) -> list[ExamQuestion]:
    """Concatenate question lists, keeping the first item for each question_id."""
    seen: set[str] = set()
    merged: list[ExamQuestion] = []
    for group in groups:
        for q in group:
            if q.question_id in seen:
                continue
            seen.add(q.question_id)
            merged.append(q)
    return merged


DEFAULT_METADATA_PATH = Path(__file__).resolve().parent.parent / "data" / "metadata" / "exam_metadata.jsonl"


def load_forecast_questions(
    parsed_paths: list[Path],
    metadata_path: Path = DEFAULT_METADATA_PATH,
    extra_dir: Path = EXTRA_METADATA_DIR,
) -> tuple[list[ExamQuestion], list[ExamQuestion]]:
    """Return (questions to count for the forecast, questions that have real text).

    The forecast counts parsed items when they exist, else the committed metadata, plus the hand-labelled extra
    rows, so the public app (which has no data/parsed/) still forecasts from past papers. The second list only holds
    parsed items, because metadata rows carry a placeholder instead of question text (used for dedup / trap bank).
    """
    parsed = load_jsonl_dataset(parsed_paths) if parsed_paths else []
    base = parsed or load_metadata_dataset(metadata_path)
    return merge_unique(base, load_extra_metadata(extra_dir)), parsed
