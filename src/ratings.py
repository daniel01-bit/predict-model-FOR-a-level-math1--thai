"""Thread-safe persistent star rating store for generated exams across FastAPI & Streamlit."""

from __future__ import annotations

import json
import threading
import time
import uuid
from collections import Counter
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RATINGS_PATH = PROJECT_ROOT / "data" / "reports" / "user_ratings.jsonl"

_LOCK = threading.Lock()


def record_rating(
    stars: int,
    mode: str = "mock_test",
    difficulty_level: int = 1,
    job_id: str = "",
    provider: str = "",
    model: str = "",
    question_count: int = 0,
    comment: str = "",
    item_label: str = "",
    stem_preview: str = "",
    ratings_path: Path = DEFAULT_RATINGS_PATH,
) -> dict:
    """Persist a 1-5 star rating (append-only JSONL) and return updated summary stats."""
    stars_int = int(stars)
    if not (1 <= stars_int <= 5):
        raise ValueError(f"stars must be between 1 and 5, got {stars!r}")

    entry = {
        "rating_id": uuid.uuid4().hex[:12],
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "job_id": str(job_id or "").strip(),
        "mode": str(mode or "mock_test").strip(),
        "difficulty_level": int(difficulty_level or 1),
        "provider": str(provider or "").strip(),
        "model": str(model or "").strip(),
        "question_count": int(question_count or 0),
        "item_label": str(item_label or "").strip()[:160],
        "stem_preview": str(stem_preview or "").strip()[:160],
        "stars": stars_int,
        "comment": str(comment or "").strip()[:300],
    }

    with _LOCK:
        ratings_path.parent.mkdir(parents=True, exist_ok=True)
        with ratings_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    if ratings_path == DEFAULT_RATINGS_PATH:
        # Off unless RATINGS_GITHUB_TOKEN is set; runs in the background so the click stays fast.
        from src.ratings_sync import push_rating_async

        push_rating_async(entry)

    summary = get_rating_summary(ratings_path=ratings_path)
    return {"ok": True, "entry": entry, "summary": summary}


def _read_raw_rows(ratings_path: Path = DEFAULT_RATINGS_PATH) -> list[dict]:
    if not ratings_path.exists():
        return []
    rows: list[dict] = []
    with _LOCK:
        for line in ratings_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if 1 <= int(obj.get("stars", 0)) <= 5:
                    rows.append(obj)
            except Exception:
                continue
    return rows


def _dedupe_latest_per_job(rows: list[dict]) -> list[dict]:
    """Keep latest rating per job_id so updating stars on the same exam/question doesn't double-count."""
    effective: list[dict] = []
    seen_jobs: dict[str, int] = {}
    for r in rows:
        jid = str(r.get("job_id") or "").strip()
        if jid:
            if jid in seen_jobs:
                effective[seen_jobs[jid]] = r
            else:
                seen_jobs[jid] = len(effective)
                effective.append(r)
        else:
            effective.append(r)
    return effective


def load_effective_ratings(
    ratings_path: Path = DEFAULT_RATINGS_PATH,
    extra_jsonl_bytes: list[bytes] | None = None,
) -> list[dict]:
    """Return all deduplicated ratings (latest per job_id), newest first, for Dashboard display."""
    rows = _read_raw_rows(ratings_path)
    for blob in extra_jsonl_bytes or []:
        for line in blob.decode("utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if 1 <= int(obj.get("stars", 0)) <= 5:
                    rows.append(obj)
            except Exception:
                continue
    return _dedupe_latest_per_job(rows)[::-1]


def ratings_to_jsonl_bytes(ratings_path: Path = DEFAULT_RATINGS_PATH) -> bytes:
    """Export raw persistent ratings JSONL for archival/download."""
    if not ratings_path.exists():
        return b""
    with _LOCK:
        return ratings_path.read_bytes()


def get_rating_summary(
    ratings_path: Path = DEFAULT_RATINGS_PATH,
    extra_jsonl_bytes: list[bytes] | None = None,
) -> dict:
    """Return aggregate rating statistics (deduping repeat clicks on the same job_id by latest)."""
    rows = _read_raw_rows(ratings_path)
    for blob in extra_jsonl_bytes or []:
        for line in blob.decode("utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if 1 <= int(obj.get("stars", 0)) <= 5:
                    rows.append(obj)
            except Exception:
                continue

    if not rows:
        return {
            "count": 0,
            "total_events": 0,
            "average": 0.0,
            "distribution": {"1": 0, "2": 0, "3": 0, "4": 0, "5": 0},
            "by_mode": {},
            "by_level": {},
            "recent": [],
        }

    effective = _dedupe_latest_per_job(rows)
    dist = Counter(str(int(r["stars"])) for r in effective)
    avg = round(sum(int(r["stars"]) for r in effective) / len(effective), 2)

    by_mode: dict[str, dict] = {}
    by_level: dict[str, dict] = {}
    for r in effective:
        m = str(r.get("mode") or "mock_test")
        bm = by_mode.setdefault(m, {"count": 0, "sum": 0})
        bm["count"] += 1
        bm["sum"] += int(r["stars"])

        lv = str(int(r.get("difficulty_level") or 1))
        bl = by_level.setdefault(lv, {"count": 0, "sum": 0})
        bl["count"] += 1
        bl["sum"] += int(r["stars"])

    by_mode_out = {
        m: {"count": b["count"], "average": round(b["sum"] / b["count"], 2)}
        for m, b in by_mode.items()
    }
    by_level_out = {
        lv: {"count": b["count"], "average": round(b["sum"] / b["count"], 2)}
        for lv, b in sorted(by_level.items())
    }

    return {
        "count": len(effective),
        "total_events": len(rows),
        "average": avg,
        "distribution": {str(i): dist.get(str(i), 0) for i in range(1, 6)},
        "by_mode": by_mode_out,
        "by_level": by_level_out,
        "recent": effective[-10:][::-1],
    }
