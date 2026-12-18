"""Summarise LLM calls, gate failure rates and time per run from ``results/runs/*.jsonl``.

Offline, no API calls. ``python -m src.pipeline call-report`` prints the tables; ``--json`` writes the
numbers so two versions of the pipeline (e.g. "plan A" vs "plan B") can be compared.

Run logs written before 2026-12-18 have only a total ``n_llm_calls``; those calls are reported under
role ``unknown`` for the run's own provider:model.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.run_log import LLM_ROLES, runs_dir

# Counters that are not gate outcomes (they are reported elsewhere or are bookkeeping).
_NON_GATE_PREFIXES = ("llm_calls", "solo_attempts", "pool_hits", "seed_matched", "rate_limit")


def _read_runs(directory: Path) -> tuple[list[dict], list[dict]]:
    runs: list[dict] = []
    items: list[dict] = []
    if not directory.exists():
        return runs, items
    for p in sorted(directory.glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("type") == "run":
                runs.append(rec)
            elif rec.get("type") == "item":
                items.append(rec)
    seen: dict[str, dict] = {}
    for r in runs:
        seen[str(r.get("run_id"))] = r
    return list(seen.values()), items


def _group_key(run: dict, group_by: str | None) -> str:
    if not group_by:
        return "all"
    return str(run.get(group_by, "") or "-")


def _summarise(runs: list[dict], items: list[dict]) -> dict:
    ok = [r for r in runs if r.get("status") == "ok"]
    run_ids = {str(r.get("run_id")) for r in ok}
    ok_items = [i for i in items if str(i.get("run_id")) in run_ids]
    n_items = sum(int(r.get("n_items") or 0) for r in ok)
    out: dict = {
        "runs": len(runs),
        "runs_ok": len(ok),
        "runs_failed": sum(1 for r in runs if r.get("status") == "failed"),
        "runs_cancelled": sum(1 for r in runs if r.get("status") == "cancelled"),
        "items": n_items,
    }
    if ok:
        out["seconds_per_run"] = round(sum(float(r.get("duration_s") or 0) for r in ok) / len(ok), 2)
        if n_items:
            out["seconds_per_item"] = round(sum(float(r.get("duration_s") or 0) for r in ok) / n_items, 2)
        total_calls = sum(int(r.get("n_llm_calls") or 0) for r in ok)
        out["llm_calls_per_run"] = round(total_calls / len(ok), 2)
        wait_ms = sum(int(r.get("n_rate_limit_wait_ms") or 0) for r in ok)
        out["rate_limit_wait_s_per_run"] = round(wait_ms / 1000.0 / len(ok), 2)
        if n_items:
            out["llm_calls_per_item"] = round(total_calls / n_items, 3)

    # Calls by provider:model and role.
    by_model: dict[str, dict[str, int]] = {}
    for r in ok:
        breakdown = r.get("llm_calls_by_model")
        if isinstance(breakdown, dict) and breakdown:
            for mk, roles in breakdown.items():
                per = by_model.setdefault(mk, {})
                for role, n in (roles or {}).items():
                    per[role] = per.get(role, 0) + int(n)
        elif int(r.get("n_llm_calls") or 0):
            mk = f"{r.get('provider', '?')}:{r.get('model', '?')}"
            per = by_model.setdefault(mk, {})
            per["unknown"] = per.get("unknown", 0) + int(r.get("n_llm_calls") or 0)
    out["calls_by_model"] = {
        mk: {
            "total": sum(roles.values()),
            "per_run": round(sum(roles.values()) / len(ok), 2) if ok else 0.0,
            **{role: n for role, n in sorted(roles.items())},
        }
        for mk, roles in sorted(by_model.items())
    }
    role_totals: dict[str, int] = {}
    for roles in by_model.values():
        for role, n in roles.items():
            role_totals[role] = role_totals.get(role, 0) + n
    out["calls_by_role_per_run"] = {
        role: round(n / len(ok), 2) for role, n in sorted(role_totals.items())
    } if ok else {}

    # Gate outcomes per 100 accepted items (every counter that is not bookkeeping).
    gates: dict[str, int] = {}
    for r in ok:
        for k, v in r.items():
            if not k.startswith("n_") or k in ("n_items", "n_slots"):
                continue
            name = k[2:]
            if name.startswith(_NON_GATE_PREFIXES):
                continue
            try:
                gates[name] = gates.get(name, 0) + int(v or 0)
            except (TypeError, ValueError):
                continue
    out["gates"] = {
        name: {"count": n, "per_100_items": round(100.0 * n / n_items, 2) if n_items else None}
        for name, n in sorted(gates.items())
    }
    if ok_items:
        attempts = [i.get("gate_attempts") for i in ok_items if i.get("gate_attempts") is not None]
        if attempts:
            out["first_try_pass_rate"] = round(sum(1 for a in attempts if a == 1) / len(attempts), 4)
    return out


def call_report(directory: Path | None = None, group_by: str | None = None) -> dict:
    """Return ``{"all": summary, "groups": {value: summary}}`` for the run logs in ``directory``."""
    runs, items = _read_runs(directory or runs_dir())
    report: dict = {"source": str(directory or runs_dir()), "all": _summarise(runs, items), "groups": {}}
    if group_by:
        keys = sorted({_group_key(r, group_by) for r in runs})
        for key in keys:
            sub = [r for r in runs if _group_key(r, group_by) == key]
            report["groups"][key] = _summarise(sub, items)
        report["group_by"] = group_by
    return report


def _fmt(v) -> str:
    return "-" if v is None else str(v)


def render_markdown(report: dict) -> str:
    lines: list[str] = []

    def section(title: str, s: dict) -> None:
        lines.append(f"## {title}")
        lines.append("")
        lines.append(
            f"runs={s['runs']} (ok {s['runs_ok']}, failed {s['runs_failed']}, cancelled {s['runs_cancelled']}), "
            f"items={s['items']}"
        )
        if not s["runs_ok"]:
            lines.append("")
            lines.append("No successful runs.")
            lines.append("")
            return
        lines.append(
            f"seconds/run={_fmt(s.get('seconds_per_run'))}, seconds/item={_fmt(s.get('seconds_per_item'))}, "
            f"LLM calls/run={_fmt(s.get('llm_calls_per_run'))}, LLM calls/item={_fmt(s.get('llm_calls_per_item'))}, "
            f"first-try pass={_fmt(s.get('first_try_pass_rate'))}, "
            f"rate-limit wait s/run={_fmt(s.get('rate_limit_wait_s_per_run'))}"
        )
        lines.append("")
        roles = [r for r in (*LLM_ROLES, "unknown") if any(r in v for v in s["calls_by_model"].values())]
        lines.append("| provider:model | calls/run | total | " + " | ".join(roles) + " |")
        lines.append("| :--- | ---: | ---: | " + " | ".join("---:" for _ in roles) + " |")
        for mk, v in s["calls_by_model"].items():
            lines.append(
                f"| {mk} | {v['per_run']} | {v['total']} | " + " | ".join(str(v.get(r, 0)) for r in roles) + " |"
            )
        lines.append("")
        if s["gates"]:
            lines.append("| counter | count | per 100 items |")
            lines.append("| :--- | ---: | ---: |")
            for name, g in sorted(s["gates"].items(), key=lambda kv: -kv[1]["count"]):
                lines.append(f"| {name} | {g['count']} | {_fmt(g['per_100_items'])} |")
            lines.append("")

    lines.append("# LLM call report")
    lines.append("")
    lines.append(f"Source: `{report['source']}`")
    lines.append("")
    section("All runs", report["all"])
    for key, s in report.get("groups", {}).items():
        section(f"{report.get('group_by')} = {key}", s)
    return "\n".join(lines) + "\n"
