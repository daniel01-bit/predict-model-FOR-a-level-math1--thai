"""Read recorded results for the dashboard, and append to the experiment log.

Everything here is plain Python + pandas (no Streamlit), so it is unit-tested and reusable.
The loaders keep every column they find, so a new counter in a run log, a new metric in a
report or a new column in ``experiments.csv`` appears in the dashboard without code changes.
"""

from __future__ import annotations

import csv
import io
import json
from datetime import date
from pathlib import Path

import pandas as pd

from src.run_log import results_dir, runs_dir

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKTEST_PATH = PROJECT_ROOT / "data" / "reports" / "ablation_backtest.json"
EXPERIMENT_COLUMNS = ("date", "change", "commit", "metric", "before", "after", "decision", "note")


def experiments_path() -> Path:
    return results_dir() / "experiments.csv"


# ----------------------------------------------------------------------------- run logs
def parse_run_lines(lines: list[str]) -> tuple[list[dict], list[dict]]:
    runs: list[dict] = []
    items: list[dict] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = rec.pop("type", None)
        if kind == "run":
            runs.append(rec)
        elif kind == "item":
            items.append(rec)
    return runs, items


def load_run_logs(
    directory: Path | None = None,
    extra_files: list[tuple[str, bytes]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All run logs on disk plus any uploaded ones, as (runs, items) DataFrames (deduplicated by run_id)."""
    runs: list[dict] = []
    items: list[dict] = []
    d = directory or runs_dir()
    if d.exists():
        for p in sorted(d.glob("*.jsonl")):
            r, i = parse_run_lines(p.read_text(encoding="utf-8").splitlines())
            runs += r
            items += i
    for _name, data in extra_files or []:
        r, i = parse_run_lines(data.decode("utf-8", errors="replace").splitlines())
        runs += r
        items += i
    runs_df = pd.DataFrame(runs)
    items_df = pd.DataFrame(items)
    if not runs_df.empty:
        runs_df = runs_df.drop_duplicates(subset=["run_id"], keep="last")
        runs_df["started_at"] = pd.to_datetime(runs_df["started_at"], errors="coerce", utc=True)
        runs_df = runs_df.sort_values("started_at").reset_index(drop=True)
        counter_cols = [c for c in runs_df.columns if c.startswith("n_")]
        runs_df[counter_cols] = runs_df[counter_cols].fillna(0)
    if not items_df.empty:
        items_df = items_df.drop_duplicates(subset=["run_id", "slot_number"], keep="last").reset_index(drop=True)
    return runs_df, items_df


def numeric_columns(df: pd.DataFrame, exclude: tuple[str, ...] = ()) -> list[str]:
    return [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]


def run_overview(runs: pd.DataFrame, items: pd.DataFrame) -> dict:
    if runs.empty:
        return {"runs": 0}
    ok = runs[runs["status"] == "ok"] if "status" in runs.columns else runs
    out = {
        "runs": int(len(runs)),
        "runs_ok": int(len(ok)),
        "runs_failed": int((runs["status"] == "failed").sum()) if "status" in runs else 0,
        "questions": int(len(items)),
    }
    if "seconds_per_item" in ok and len(ok):
        out["seconds_per_item"] = round(float(ok["seconds_per_item"].mean()), 2)
    if "llm_calls_per_item" in ok and len(ok):
        out["llm_calls_per_item"] = round(float(ok["llm_calls_per_item"].mean()), 2)
    if not items.empty and "gate_attempts" in items:
        out["first_try_pass_rate"] = round(float((items["gate_attempts"] == 1).mean()), 4)
    return out


# ----------------------------------------------------------------------------- reports
def load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def load_quality_report(path: Path | None = None) -> dict | None:
    return load_json(path or (results_dir() / "quality_report.json"))


def load_backtest(path: Path = BACKTEST_PATH) -> dict | None:
    return load_json(path)


def list_forecasts() -> list[int]:
    years = []
    root = results_dir()
    if root.exists():
        for p in root.glob("forecast_*"):
            try:
                years.append(int(p.name.split("_", 1)[1]))
            except ValueError:
                pass
    return sorted(years)


def load_forecast_bundle(year: int) -> dict:
    d = results_dir() / f"forecast_{year}"
    actual_rows = 0
    actual = d / "actual.csv"
    if actual.exists():
        with actual.open(encoding="utf-8", newline="") as fh:
            actual_rows = sum(1 for r in csv.DictReader(fh) if any((v or "").strip() for v in r.values()))
    return {
        "frozen": load_json(d / "prediction_frozen.json"),
        "score": load_json(d / "score.json"),
        "actual_rows": actual_rows,
    }


# ----------------------------------------------------------------------------- experiments
def load_experiments(path: Path | None = None) -> pd.DataFrame:
    p = path or experiments_path()
    if not p.exists():
        return pd.DataFrame(columns=list(EXPERIMENT_COLUMNS))
    return pd.read_csv(p, dtype=str, keep_default_na=False)


def append_experiment(row: dict, path: Path | None = None) -> Path:
    """Append one row; unknown keys become new columns (the file is rewritten to keep it rectangular)."""
    p = path or experiments_path()
    df = load_experiments(p)
    row = {k: ("" if v is None else str(v)) for k, v in row.items()}
    row.setdefault("date", date.today().isoformat())
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True).fillna("")
    cols = list(EXPERIMENT_COLUMNS) + [c for c in df.columns if c not in EXPERIMENT_COLUMNS]
    p.parent.mkdir(parents=True, exist_ok=True)
    df[cols].to_csv(p, index=False)
    return p


def runs_to_jsonl_bytes(directory: Path | None = None) -> bytes:
    """Concatenate all run logs into one JSONL download (for ephemeral hosts like Streamlit Cloud)."""
    d = directory or runs_dir()
    buf = io.StringIO()
    if d.exists():
        for p in sorted(d.glob("*.jsonl")):
            buf.write(p.read_text(encoding="utf-8"))
    return buf.getvalue().encode("utf-8")
