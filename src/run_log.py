"""Run log for question generation: one JSONL file per run, metadata only.

Each file in ``results/runs/`` has one ``{"type": "run", ...}`` line followed by one
``{"type": "item", ...}`` line per generated question. Question text, SymPy code and API keys
are never written here; ``stem_sha1`` lets you match an item to the exam JSON it came from.

Counters are collected with :func:`bump` from anywhere inside a :func:`track_run` block,
including worker threads started with ``submit_in_context`` (the context is copied, so they
share the same :class:`RunStats`). Any new counter name you ``bump`` shows up in the dashboard
automatically.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import os
import re
import subprocess
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOG_SCHEMA_VERSION = 1


def results_dir() -> Path:
    """Root folder for recorded results (override with the RESULTS_DIR environment variable)."""
    return Path(os.environ.get("RESULTS_DIR") or (PROJECT_ROOT / "results"))


def runs_dir() -> Path:
    return results_dir() / "runs"


@lru_cache(maxsize=1)
def git_commit() -> str:
    env = os.environ.get("GIT_COMMIT")
    if env:
        return env.strip()[:40]
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=3,
        )
        if out.returncode == 0:
            return out.stdout.strip()[:40]
    except Exception:
        pass
    return "unknown"


class RunStats:
    """Thread-safe named counters for one generation run."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.counters: dict[str, int] = {}
        # "provider:model" -> {role: n}; written as ``llm_calls_by_model`` in the run record.
        self.calls_by_model: dict[str, dict[str, int]] = {}

    def bump(self, name: str, n: int = 1) -> None:
        with self._lock:
            self.counters[name] = self.counters.get(name, 0) + n

    def record_call(self, model_key: str, role: str) -> None:
        with self._lock:
            per = self.calls_by_model.setdefault(model_key, {})
            per[role] = per.get(role, 0) + 1

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(self.counters)

    def calls_snapshot(self) -> dict[str, dict[str, int]]:
        with self._lock:
            return {k: dict(v) for k, v in self.calls_by_model.items()}


_CURRENT: contextvars.ContextVar[RunStats | None] = contextvars.ContextVar("run_stats", default=None)

# What an LLM call is for. Set by the caller with :func:`llm_role`; read by :func:`record_llm_call`.
LLM_ROLES = ("generate", "audit", "repair", "other")
_ROLE: contextvars.ContextVar[str] = contextvars.ContextVar("llm_role", default="other")


@contextmanager
def llm_role(role: str):
    """Tag every LLM call made inside this block (and in workers started from it) with ``role``."""
    token = _ROLE.set(role if role in LLM_ROLES else "other")
    try:
        yield
    finally:
        _ROLE.reset(token)


def current_llm_role() -> str:
    return _ROLE.get()


def record_llm_call(provider: str, model: str) -> None:
    """Count one LLM request: ``llm_calls``, ``llm_calls_<role>`` and the per-model breakdown."""
    stats = _CURRENT.get()
    if stats is None:
        return
    role = _ROLE.get()
    stats.bump("llm_calls")
    stats.bump(f"llm_calls_{role}")
    stats.record_call(f"{provider}:{model}", role)


def bump(name: str, n: int = 1) -> None:
    """Increment a counter on the active run, if any (no-op outside :func:`track_run`)."""
    stats = _CURRENT.get()
    if stats is not None:
        stats.bump(name, n)


@contextmanager
def track_run():
    stats = RunStats()
    token = _CURRENT.set(stats)
    try:
        yield stats
    finally:
        _CURRENT.reset(token)


def stem_sha1(stem: str) -> str:
    return hashlib.sha1((stem or "").strip().encode("utf-8")).hexdigest()[:12]


_ITEM_FIELDS = (
    "slot_number",
    "strand_id",
    "chapter_id",
    "sub_skill_id",
    "secondary_chapter",
    "question_format",
    "difficulty_stars",
    "predicted_prob",
    "max_stem_similarity",
    "from_pool",
)


def item_record(run_id: str, item: dict) -> dict:
    rec: dict = {"type": "item", "run_id": run_id}
    for key in _ITEM_FIELDS:
        if key in item:
            rec[key] = item[key]
    rec["stem_sha1"] = stem_sha1(str(item.get("stem_latex", "")))
    trace = item.get("gate_trace") or {}
    for key, val in trace.items():
        rec[f"gate_{key}"] = val
    return rec


def write_run_log(
    *,
    run_id: str,
    started_at: float,
    status: str,
    meta: dict,
    counters: dict[str, int],
    items: list[dict],
    error: str | None = None,
    out_dir: Path | None = None,
    calls_by_model: dict[str, dict[str, int]] | None = None,
) -> Path | None:
    """Write one run as JSONL. Never raises: logging must not break exam generation."""
    try:
        target = out_dir or runs_dir()
        target.mkdir(parents=True, exist_ok=True)
        finished = time.time()
        run_rec: dict = {
            "type": "run",
            "log_schema": LOG_SCHEMA_VERSION,
            "run_id": run_id,
            "started_at": datetime.fromtimestamp(started_at, timezone.utc).isoformat(timespec="seconds"),
            "finished_at": datetime.fromtimestamp(finished, timezone.utc).isoformat(timespec="seconds"),
            "duration_s": round(finished - started_at, 2),
            "status": status,
            "git_commit": git_commit(),
            "n_items": len(items),
            **{k: v for k, v in meta.items() if v is not None},
            **{f"n_{k}": v for k, v in sorted(counters.items())},
        }
        if items:
            run_rec["seconds_per_item"] = round(run_rec["duration_s"] / len(items), 2)
            if "llm_calls" in counters:
                run_rec["llm_calls_per_item"] = round(counters["llm_calls"] / len(items), 2)
        if calls_by_model is None and _CURRENT.get() is not None:
            calls_by_model = _CURRENT.get().calls_snapshot()
        if calls_by_model:
            run_rec["llm_calls_by_model"] = calls_by_model
        if error:
            run_rec["error"] = redact(error)[:500]
        stamp = datetime.fromtimestamp(started_at, timezone.utc).strftime("%Y-%m-%d_%H%M%S")
        path = target / f"{stamp}_{run_id}.jsonl"
        lines = [json.dumps(run_rec, ensure_ascii=False)]
        lines += [json.dumps(item_record(run_id, it), ensure_ascii=False) for it in items]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path
    except Exception as exc:  # pragma: no cover - defensive
        print(f"[run-log] warning: could not write run log ({exc})", flush=True)
        return None


_SECRET_RE = re.compile(r"AIza[0-9A-Za-z_\-]{20,}|sk-[0-9A-Za-z_\-]{16,}|(?i:key=)[^&\s]+")


def redact(text: str) -> str:
    """Mask anything that looks like an API key (logs may be downloaded and shared)."""
    return _SECRET_RE.sub("***", text or "")


def new_run_id() -> str:
    return uuid.uuid4().hex[:10]
