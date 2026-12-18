"""Unified CLI entrypoint for Predict A-Level Math 1 (Backtest, Forecast, and v3.0 Mock Generation)."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from src.backtest import (
    load_extra_metadata,
    load_jsonl_dataset,
    load_metadata_dataset,
    merge_unique,
    question_to_metadata,
    run_walk_forward_ablation,
)
from src.generator import generate_mock_exam
from src.frequency_forecaster import (
    ModelMode,
    allocate_blueprint_slots,
    build_trap_bank,
    compute_cross_topic_pairs,
    predict_subskill_distribution,
)
from src.schema import DatasetTier


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PARSED_DIR = PROJECT_ROOT / "data" / "parsed"
REPORTS_DIR = PROJECT_ROOT / "data" / "reports"
METADATA_PATH = PROJECT_ROOT / "data" / "metadata" / "exam_metadata.jsonl"


def _default_dataset_paths() -> list[Path]:
    return sorted(PARSED_DIR.glob("*.jsonl"))


def _load_questions_for_stats():
    """Full parsed data when available, otherwise the committed metadata (enough for backtest/forecast).

    Hand-labelled rows in data/metadata/extra/*.jsonl are always added on top.
    """
    extra = load_extra_metadata()
    questions = load_jsonl_dataset(_default_dataset_paths())
    if questions:
        return merge_unique(questions, extra), ("data/parsed+extra" if extra else "data/parsed")
    meta = load_metadata_dataset(METADATA_PATH)
    merged = merge_unique(meta, extra)
    if not merged:
        return merged, "none"
    return merged, ("data/metadata+extra" if extra else "data/metadata")


def render_forecast_markdown(
    target_year_be: int,
    mode: ModelMode,
    probs: dict[str, float],
    slots: list,
    cross_pairs: dict[str, list[tuple[str, int]]],
    n_questions: int,
) -> str:
    lines = [
        f"# A-Level Math 1 (ปี {target_year_be}) Topic Blueprint — weighted frequency of past exams, not a proven prediction",
        f"- **Model Mode:** `{mode}`",
        f"- **Training Questions Loaded:** `{n_questions}`",
        "",
        "## Top 15 High-Probability Sub-Skills",
        "| Rank | Sub-Skill ID | Predicted Prob |",
        "| :--- | :--- | :--- |",
    ]
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:15]
    for idx, (sk, p) in enumerate(ranked, start=1):
        lines.append(f"| {idx} | `{sk}` | `{p:.4f}` |")

    lines.extend(
        [
            "",
            "## Predicted 30-Slot Blueprint Allocation (MyTCAS-Compliant)",
            "| ข้อ | สาระ | บทหลัก | ทักษะย่อย | บทบูรณาการ | รูปแบบ | Prob |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for s in slots:
        lines.append(
            f"| {s.slot_number} | `{s.strand_id}` | `{s.chapter_id}` | `{s.sub_skill_id}` | `{s.secondary_chapter or '-'}` | `{s.question_format.value}` | `{s.predicted_prob:.4f}` |"
        )

    if cross_pairs:
        lines.extend(["", "## Top Cross-Topic Fusion Pairs"])
        for ch, pairs in sorted(cross_pairs.items()):
            pair_str = ", ".join(f"`{sec}` ({w})" for sec, w in pairs)
            lines.append(f"- **`{ch}`** + {pair_str}")

    return "\n".join(lines) + "\n"


def cmd_backtest(args: argparse.Namespace) -> int:
    questions, source = _load_questions_for_stats()
    if not questions:
        print("No data in data/parsed/ or data/metadata/. Ingest Tier 1 PDFs first.")
        return 1
    print(f"Loaded {len(questions)} questions from {source}")
    report = run_walk_forward_ablation(questions, test_years_be=args.test_years or None)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / "ablation_backtest.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"Winner: {report['winner_mode']} | Beats Baseline: {report['beats_naive_baseline']}")
    print(f"Beats all baselines (uniform, last-year, raw frequency): {report['beats_all_baselines']}")
    return 0


def cmd_export_metadata(args: argparse.Namespace) -> int:
    questions = load_jsonl_dataset(_default_dataset_paths())
    if not questions:
        print("No parsed JSONL data found in data/parsed/ (run this on the machine that has it).")
        return 1
    METADATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(question_to_metadata(q), ensure_ascii=False) for q in questions]
    METADATA_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {len(lines)} metadata rows (no question text) -> {METADATA_PATH}")
    return 0


def cmd_freeze_forecast(args: argparse.Namespace) -> int:
    from src.forecast_record import freeze_forecast

    out = freeze_forecast(args.target_year, force=args.force)
    print(f"Frozen forecast -> {out}")
    return 0


def cmd_score_forecast(args: argparse.Namespace) -> int:
    from src.forecast_record import score_and_save

    questions, source = _load_questions_for_stats()
    out = score_and_save(args.target_year, train_questions=questions or None)
    print(f"Scored forecast against actual paper (baselines from {source}) -> {out}")
    print(out.read_text(encoding="utf-8"))
    return 0


def cmd_eval_sheet(args: argparse.Namespace) -> int:
    from src.eval_quality import build_rating_sheet

    exam_paths = [Path(p) for p in args.exam]
    real_paths = [Path(p) for p in args.real] if args.real else _default_dataset_paths()
    sheet, key = build_rating_sheet(
        exam_paths, n=args.n, real_paths=real_paths, n_real=args.n_real, tag=args.tag, seed=args.seed
    )
    print(f"Rating sheet (give to raters): {sheet}\nAnswer key (keep hidden until rating is done): {key}")
    import csv as _csv

    with key.open(encoding="utf-8") as fh:
        sources = [r["source"] for r in _csv.DictReader(fh)]
    n_gen, n_real = sources.count("generated"), sources.count("real")
    print(f"Items: {n_gen} generated + {n_real} real")
    problems = []
    if n_gen < args.n:
        problems.append(f"only {n_gen} generated questions found (asked for {args.n}); pass more --exam files")
    if n_real < args.n_real:
        problems.append(
            f"only {n_real} real questions found (asked for {args.n_real}); check data/parsed/*.jsonl or --real"
        )
    if problems:
        print("WARNING: " + "; ".join(problems))
        return 1
    return 0


def cmd_eval_report(args: argparse.Namespace) -> int:
    from src.eval_quality import write_quality_report

    out = write_quality_report()
    data = json.loads(out.read_text(encoding="utf-8"))
    print(json.dumps(data.get("by_source", {}), ensure_ascii=False, indent=2))
    print(f"Saved -> {out}")
    return 0


def cmd_log_experiment(args: argparse.Namespace) -> int:
    from src.results_store import append_experiment
    from src.run_log import git_commit

    row = {
        "change": args.change,
        "commit": args.commit or git_commit()[:10],
        "metric": args.metric,
        "before": args.before,
        "after": args.after,
        "decision": args.decision,
        "note": args.note,
    }
    print(f"Appended to {append_experiment(row)}")
    return 0


def cmd_call_report(args: argparse.Namespace) -> int:
    from src.call_report import call_report, render_markdown

    report = call_report(Path(args.dir) if args.dir else None, group_by=args.group_by or None)
    print(render_markdown(report))
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved {out}")
    return 0


def cmd_failure_report(args: argparse.Namespace) -> int:
    from src.failure_log import failure_report, render_markdown
    from src.problem_reports import DEFAULT_REPORTS_PATH, load_reports

    reports_path = Path(args.reports) if args.reports else DEFAULT_REPORTS_PATH
    reports = load_reports(reports_path) if reports_path.exists() else []
    rep = failure_report(
        directory=Path(args.dir) if args.dir else None,
        runs_directory=Path(args.runs_dir) if args.runs_dir else None,
        reports=reports,
        top=args.top,
    )
    print(render_markdown(rep))
    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved {out}")
    return 0


def cmd_lesson_candidates(args: argparse.Namespace) -> int:
    """Draft lesson suggestions for a person to read; never edits config/generation_lessons.json."""
    from src.call_report import _read_runs
    from src.failure_log import load_failures
    from src.lessons import lesson_candidates, load_lessons, render_candidates_markdown, retire_suggestions
    from src.run_log import results_dir, runs_dir

    failures = load_failures(Path(args.dir) if args.dir else None)
    _, items = _read_runs(Path(args.runs_dir) if args.runs_dir else runs_dir())
    cands = lesson_candidates(failures, min_count=args.min_count)
    retire = retire_suggestions(load_lessons(Path(args.lessons) if args.lessons else None), failures, items)
    md = render_candidates_markdown(cands, retire)
    out = Path(args.out) if args.out else results_dir() / "lesson_candidates.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md, encoding="utf-8")
    out.with_suffix(".json").write_text(
        json.dumps({"candidates": cands, "retire": retire}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(md)
    print(f"Draft written to {out} (config/generation_lessons.json was not changed)")
    return 0


def cmd_diversity_report(args: argparse.Namespace) -> int:
    from src.diversity_report import diversity_report

    bp_path = REPORTS_DIR / f"topic_blueprint_{args.target_year}.json"
    probs = json.loads(bp_path.read_text(encoding="utf-8")).get("subskill_probs", {}) if bp_path.exists() else {}
    rep = diversity_report(probs, n_exams=args.exams, seed=args.seed)
    keys = [k for k in rep["current_default"]]
    print(f"Offline diversity check over {args.exams} consecutive mock tests (no LLM calls)")
    print("| metric | fixed sub-skills, no memory | current default |\n|---|---|---|")
    for k in keys:
        print(f"| {k} | {rep['fixed_subskills_no_memory'][k]} | {rep['current_default'][k]} |")
    return 0


def cmd_seed_coverage(args: argparse.Namespace) -> int:
    from src.sympy_seeds import ARCHETYPES, seed_coverage

    bp_path = REPORTS_DIR / f"topic_blueprint_{args.target_year}.json"
    probs = json.loads(bp_path.read_text(encoding="utf-8")).get("subskill_probs", {}) if bp_path.exists() else {}
    rows = seed_coverage(probs)
    covered = [r for r in rows if r["n_archetypes"] > 0]
    mass = sum(r["blueprint_weight"] for r in covered)
    print(f"Seed archetypes: {len(ARCHETYPES)} | sub-skills with a seed: {len(covered)}/{len(rows)} "
          f"| blueprint weight covered: {mass:.1%}")
    print("| sub_skill_id | chapter | weight | n | archetypes |\n|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['sub_skill_id']} | {r['chapter_id']} | {r['blueprint_weight']:.4f} | {r['n_archetypes']} | {r['archetypes'] or '-'} |")
    return 0 if args.allow_gaps or len(covered) == len(rows) else 1


def cmd_forecast(args: argparse.Namespace) -> int:
    questions, _source = _load_questions_for_stats()
    mode: ModelMode = args.mode
    if mode == "auto":
        tier1_years = {
            q.exam_year_be
            for q in questions
            if q.tier == DatasetTier.TIER_1_TARGET and q.exam_year_be is not None
        }
        if len(tier1_years) >= 2:
            ablation = run_walk_forward_ablation(questions)
            mode = ablation["winner_mode"]
        else:
            mode = "model_b_tier1_tier2"

    probs = predict_subskill_distribution(questions, target_year_be=args.target_year, mode=mode)
    cross_pairs = compute_cross_topic_pairs(questions, target_year_be=args.target_year)
    slots = allocate_blueprint_slots(probs, cross_topic_pairs=cross_pairs)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = REPORTS_DIR / f"topic_blueprint_{args.target_year}.json"
    out_md = REPORTS_DIR / f"topic_blueprint_{args.target_year}.md"

    payload = {
        "target_year_be": args.target_year,
        "mode": mode,
        "training_questions_count": len(questions),
        "subskill_probs": probs,
        "cross_topic_pairs": cross_pairs,
        "slots": [asdict(s) for s in slots],
    }
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    out_md.write_text(
        render_forecast_markdown(args.target_year, mode, probs, slots, cross_pairs, len(questions)),
        encoding="utf-8",
    )
    print(f"Saved topic blueprint ({mode}) -> {out_json} and {out_md}")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    questions = load_jsonl_dataset(_default_dataset_paths())
    mode: ModelMode = args.mode if args.mode != "auto" else "model_b_tier1_tier2"
    probs = predict_subskill_distribution(questions, target_year_be=args.target_year, mode=mode)
    cross_pairs = compute_cross_topic_pairs(questions, target_year_be=args.target_year)
    slots = allocate_blueprint_slots(probs, cross_topic_pairs=cross_pairs)
    traps = build_trap_bank(questions, target_year_be=args.target_year)
    historical_stems = [q.stem_latex for q in questions]

    out_json = REPORTS_DIR / f"alevel_{args.target_year}_mock.json"
    out_md = REPORTS_DIR / f"alevel_{args.target_year}_mock.md"
    items = generate_mock_exam(
        slots=slots,
        trap_bank=traps,
        historical_stems=historical_stems,
        output_json=out_json,
        output_md=out_md,
        limit=args.limit,
        model_name=args.model,
        run_meta={"mode": "cli_generate", "source": "cli"},
    )
    print(f"Generated & SymPy-verified {len(items)} questions -> {out_md}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Predict A-Level Math 1 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bt = sub.add_parser("backtest", help="Run walk-forward ablation backtest")
    p_bt.add_argument("--test-years", type=int, nargs="*", help="Years to test, e.g. 2566 2567 2568 2569 (default: last 2)")
    p_bt.set_defaults(func=cmd_backtest)

    p_fc = sub.add_parser("forecast", help="Generate A-Level forecast & 30-slot Blueprint plan")
    p_fc.add_argument("--target-year", type=int, default=2570)
    p_fc.add_argument(
        "--mode",
        choices=["auto", "naive_uniform", "model_a_tier1", "model_b_tier1_tier2", "model_c_full_3tier"],
        default="auto",
    )
    p_fc.set_defaults(func=cmd_forecast)

    p_gen = sub.add_parser("generate", help="Generate v3.0 SymPy-verified mock exam")
    p_gen.add_argument("--target-year", type=int, default=2570)
    p_gen.add_argument("--limit", type=int, default=30, help="Number of questions to generate (default 30)")
    p_gen.add_argument("--model", type=str, default="gemini-3.5-flash-lite", help="Primary Gemini model")
    p_gen.add_argument(
        "--mode",
        choices=["auto", "model_a_tier1", "model_b_tier1_tier2", "model_c_full_3tier"],
        default="auto",
    )
    p_gen.set_defaults(func=cmd_generate)

    p_meta = sub.add_parser("export-metadata", help="Write data/metadata/exam_metadata.jsonl (no question text)")
    p_meta.set_defaults(func=cmd_export_metadata)

    p_frz = sub.add_parser("freeze-forecast", help="Freeze the topic blueprint before the real exam")
    p_frz.add_argument("--target-year", type=int, default=2570)
    p_frz.add_argument("--force", action="store_true", help="Overwrite an existing frozen forecast (avoid!)")
    p_frz.set_defaults(func=cmd_freeze_forecast)

    p_sc = sub.add_parser("score-forecast", help="Score the frozen forecast against results/forecast_<year>/actual.csv")
    p_sc.add_argument("--target-year", type=int, default=2570)
    p_sc.set_defaults(func=cmd_score_forecast)

    p_es = sub.add_parser("eval-sheet", help="Build a blind rating sheet from generated exam JSON files")
    p_es.add_argument("--exam", nargs="+", required=True, help="exam.json files from generation runs")
    p_es.add_argument("--n", type=int, default=30, help="Generated questions to sample")
    p_es.add_argument("--n-real", type=int, default=0, help="Real exam questions to mix in as a control")
    p_es.add_argument("--real", nargs="*", help="Parsed real-exam JSONL files (default: data/parsed/*.jsonl)")
    p_es.add_argument("--tag", type=str, default=None)
    p_es.add_argument("--seed", type=int, default=2570)
    p_es.set_defaults(func=cmd_eval_sheet)

    p_er = sub.add_parser("eval-report", help="Summarise eval/ratings/*.csv into results/quality_report.json")
    p_er.set_defaults(func=cmd_eval_report)

    p_cov = sub.add_parser("seed-coverage", help="Show which SymPy seed archetypes fit each sub-skill")
    p_cov.add_argument("--target-year", type=int, default=2570)
    p_cov.add_argument("--allow-gaps", action="store_true", help="Exit 0 even if some sub-skill has no seed")
    p_cov.set_defaults(func=cmd_seed_coverage)

    p_dv = sub.add_parser("diversity-report", help="Offline check of how often consecutive mock tests repeat seeds")
    p_dv.add_argument("--target-year", type=int, default=2570)
    p_dv.add_argument("--exams", type=int, default=10)
    p_dv.add_argument("--seed", type=int, default=2570)
    p_dv.set_defaults(func=cmd_diversity_report)

    p_cr = sub.add_parser("call-report", help="LLM calls per run by model/role, gate failure rates, time per run")
    p_cr.add_argument("--dir", default="", help="Folder of run logs (default: results/runs)")
    p_cr.add_argument("--group-by", default="prompt_version", help="Run field to split by ('' for none)")
    p_cr.add_argument("--json", default="", help="Also write the numbers to this JSON file")
    p_cr.set_defaults(func=cmd_call_report)

    p_fr = sub.add_parser("failure-report", help="Rejected drafts by category x sub-skill x seed archetype x prompt version")
    p_fr.add_argument("--dir", default="", help="Folder of failure records (default: results/failures)")
    p_fr.add_argument("--runs-dir", default="", help="Run logs for the per-100-items rate (default: results/runs)")
    p_fr.add_argument("--reports", default="", help="User problem reports JSONL (counted by category/topic only)")
    p_fr.add_argument("--top", type=int, default=10)
    p_fr.add_argument("--json", default="", help="Also write the numbers to this JSON file")
    p_fr.set_defaults(func=cmd_failure_report)

    p_lc = sub.add_parser("lesson-candidates", help="Draft lessons from failure records (never edits the lessons file)")
    p_lc.add_argument("--dir", default="", help="Folder of failure records (default: results/failures)")
    p_lc.add_argument("--runs-dir", default="", help="Run logs, for the keep/retire check (default: results/runs)")
    p_lc.add_argument("--lessons", default="", help="Lessons file (default: config/generation_lessons.json)")
    p_lc.add_argument("--min-count", type=int, default=3)
    p_lc.add_argument("--out", default="", help="Draft file (default: results/lesson_candidates.md, plus .json)")
    p_lc.set_defaults(func=cmd_lesson_candidates)

    p_ex = sub.add_parser("log-experiment", help="Append one row to results/experiments.csv")
    p_ex.add_argument("--change", required=True)
    p_ex.add_argument("--metric", default="")
    p_ex.add_argument("--before", default="")
    p_ex.add_argument("--after", default="")
    p_ex.add_argument("--decision", default="", help="keep | revert | undecided")
    p_ex.add_argument("--note", default="")
    p_ex.add_argument("--commit", default="")
    p_ex.set_defaults(func=cmd_log_experiment)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
