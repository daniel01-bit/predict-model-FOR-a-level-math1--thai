"""Turn the recorded results into the plain JSON the dashboard page draws (web/dashboard.js).

No Streamlit here, so every headline and number on the page can be unit-tested. Rules:

- Headlines are computed from the data; nothing about "who wins" or "what is most likely" is typed in.
- Missing data stays missing (``None`` / an empty list), so the page can say so instead of showing 0.
- Every numeric column of the run log becomes a metric card, so a new ``run_log.bump("x")`` shows up alone.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

import pandas as pd

from src import results_store as rs

PROJECT_ROOT = Path(__file__).resolve().parent.parent
METADATA_PATH = PROJECT_ROOT / "data" / "metadata" / "exam_metadata.jsonl"
SYLLABUS_PATH = PROJECT_ROOT / "config" / "syllabus_2560.json"
BANGKOK = timezone(timedelta(hours=7))
MAX_RUNS_SHOWN = 60
FEW_REVIEWS = 30

STRAND_TH = {
    "number_algebra": "จำนวนและพีชคณิต",
    "measurement_geometry": "เรขาคณิต",
    "statistics_probability": "สถิติและความน่าจะเป็น",
    "calculus": "แคลคูลัส",
}
CHAPTER_TH = {
    "sets": "เซต",
    "logic": "ตรรกศาสตร์",
    "real_numbers": "จำนวนจริง",
    "functions": "ฟังก์ชัน",
    "expo_log": "เอกซ์โพ–ล็อก",
    "trigonometry": "ตรีโกณมิติ",
    "complex_numbers": "จำนวนเชิงซ้อน",
    "matrices": "เมทริกซ์",
    "sequences_series": "ลำดับ–อนุกรม",
    "analytic_geometry": "เรขาวิเคราะห์",
    "vectors_3d": "เวกเตอร์ 3 มิติ",
    "statistics": "สถิติ",
    "prob_distributions": "การแจกแจง",
    "counting": "การนับ",
    "probability": "ความน่าจะเป็น",
    "calculus": "แคลคูลัส",
}
SKILL_TH = {
    "set_operations_venn": "การดำเนินการของเซต",
    "power_set_subset": "สับเซตและเพาเวอร์เซต",
    "cardinality_word_problem": "โจทย์จำนวนสมาชิก",
    "truth_table_equivalence": "ค่าความจริงและการสมมูล",
    "tautology_validity": "สัจนิรันดร์และการอ้างเหตุผล",
    "quantifiers_negation": "ตัวบ่งปริมาณและนิเสธ",
    "polynomial_remainder_factor": "เศษเหลือและตัวประกอบพหุนาม",
    "rational_inequalities": "อสมการเศษส่วน",
    "absolute_value_equations_inequalities": "สมการและอสมการค่าสัมบูรณ์",
    "domain_range_graph": "โดเมน เรนจ์ และกราฟ",
    "composite_inverse_function": "ฟังก์ชันประกอบและผกผัน",
    "piecewise_applied_function": "ฟังก์ชันเป็นช่วงและการประยุกต์",
    "expo_equations_inequalities": "สมการเอกซ์โพเนนเชียล",
    "log_equations_inequalities": "สมการลอการิทึม",
    "expo_log_growth_decay_model": "แบบจำลองเติบโตและเสื่อมสลาย",
    "trig_identities_equations": "เอกลักษณ์และสมการตรีโกณ",
    "inverse_trig_functions": "ตรีโกณมิติผกผัน",
    "law_of_sines_cosines_applied": "กฎของไซน์และโคไซน์",
    "complex_algebra_conjugate_modulus": "สังยุคและค่าสัมบูรณ์",
    "polar_form_demoivre_roots": "รูปเชิงขั้วและเดอมัวร์",
    "complex_polynomial_roots": "รากพหุนามเชิงซ้อน",
    "matrix_operations_transpose": "การดำเนินการของเมทริกซ์",
    "determinant_inverse_adjoint": "ดีเทอร์มิแนนต์และอินเวอร์ส",
    "linear_systems_cramer_row_ops": "ระบบสมการเชิงเส้น",
    "arithmetic_geometric_sequences": "ลำดับเลขคณิตและเรขาคณิต",
    "infinite_series_limit_convergence": "อนุกรมอนันต์",
    "sigma_telescoping_series": "ซิกมาและอนุกรมย่อ",
    "financial_math_compound_annuity": "ดอกเบี้ยทบต้นและค่างวด",
    "line_distance_slope": "เส้นตรงและระยะทาง",
    "circle_equations": "วงกลม",
    "parabola_ellipse_hyperbola": "พาราโบลา วงรี ไฮเพอร์โบลา",
    "vector_addition_scalar_3d": "การบวกเวกเตอร์",
    "dot_product_angle_projection": "ผลคูณเชิงสเกลาร์และมุม",
    "cross_product_area_volume": "ผลคูณเชิงเวกเตอร์ พื้นที่ ปริมาตร",
    "central_tendency_mean_median_mode": "ค่ากลางของข้อมูล",
    "dispersion_sd_variance_iqr": "การกระจายของข้อมูล",
    "position_percentile_quartile_boxplot": "เปอร์เซ็นไทล์และแผนภาพกล่อง",
    "data_transformation_linear_scaling": "การแปลงข้อมูลเชิงเส้น",
    "discrete_random_variable_expected_value": "ค่าคาดหมายของตัวแปรสุ่ม",
    "binomial_distribution": "การแจกแจงทวินาม",
    "normal_distribution_z_score": "การแจกแจงปกติ",
    "fundamental_counting_principle": "หลักการนับเบื้องต้น",
    "permutations_linear_circular": "การเรียงสับเปลี่ยน",
    "combinations_binomial_theorem": "การจัดหมู่และทวินาม",
    "classical_probability_sample_space": "ความน่าจะเป็นพื้นฐาน",
    "conditional_probability_independence": "ความน่าจะเป็นแบบมีเงื่อนไข",
    "complementary_addition_rules": "กฎการบวกและส่วนเติมเต็ม",
    "limit_continuity": "ลิมิตและความต่อเนื่อง",
    "differentiation_tangent_rate": "อนุพันธ์และเส้นสัมผัส",
    "extrema_optimization_word_problem": "โจทย์ค่าสูงสุดต่ำสุด",
    "integration_area_under_curve": "ปริพันธ์และพื้นที่ใต้กราฟ",
}
_MONTHS_TH = ("ม.ค.", "ก.พ.", "มี.ค.", "เม.ย.", "พ.ค.", "มิ.ย.", "ก.ค.", "ส.ค.", "ก.ย.", "ต.ค.", "พ.ย.", "ธ.ค.")


# ----------------------------------------------------------------------------- small helpers
def thai_date(value: datetime, year: bool = False) -> str:
    out = f"{value.day} {_MONTHS_TH[value.month - 1]}"
    return f"{out} {value.year + 543}" if year else out


def _parse_dt(text) -> datetime | None:
    try:
        return datetime.fromisoformat(str(text or "").strip().replace("Z", "+00:00"))
    except ValueError:
        return None


def _day_label(text, now_year: int, with_time: bool = False) -> str:
    """'5 ธ.ค.' (+ time); the year is added only when it is not the current one. Unreadable text stays as is."""
    dt = _parse_dt(text)
    if dt is None:
        return str(text or "")
    out = thai_date(dt, year=dt.year != now_year)
    return f"{out} {dt:%H:%M}" if with_time else out


def _join_th(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " และ" + parts[-1] if parts else ""


def _num(value) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


@lru_cache(maxsize=1)
def _syllabus() -> dict:
    return json.loads(SYLLABUS_PATH.read_text(encoding="utf-8"))


def _chapter_names() -> dict[str, str]:
    return {c["id"]: CHAPTER_TH.get(c["id"], c["name_th"]) for s in _syllabus()["strands"] for c in s["chapters"]}


@lru_cache(maxsize=2)
def _past_counts(path: str, mtime: float) -> dict[str, dict[int, int]]:
    counts: dict[str, Counter] = defaultdict(Counter)
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if rec.get("tier") == "tier_1_target":
            counts[rec["primary_chapter"]][int(rec["exam_year_be"])] += 1
    return {k: dict(v) for k, v in counts.items()}


def past_chapter_counts(path: Path = METADATA_PATH) -> dict[str, dict[int, int]]:
    """{chapter_id: {exam year: number of questions}} for real A-Level Math 1 papers only."""
    return _past_counts(str(path), path.stat().st_mtime) if path.exists() else {}


# ----------------------------------------------------------------------------- forecast (overview tab)
def forecast_view() -> dict:
    """The newest frozen forecast next to the five real papers before it."""
    years_frozen = rs.list_forecasts()
    year = years_frozen[-1] if years_frozen else None
    bundle = rs.load_forecast_bundle(year) if year else {"frozen": None, "score": None, "actual_rows": 0}
    frozen = bundle["frozen"]
    forecast = (frozen or {}).get("forecast", {})
    probs: dict[str, float] = forecast.get("subskill_probs", {})
    slots = forecast.get("slots", [])
    past = past_chapter_counts()
    seen = sorted({y for c in past.values() for y in c if year is None or y < year})[-5:]
    score = bundle["score"] or {}

    groups = []
    for strand in _syllabus()["strands"]:
        chapters = []
        for ch in strand["chapters"]:
            cid = ch["id"]
            chapters.append(
                {
                    "id": cid,
                    "name": CHAPTER_TH.get(cid, ch["name_th"]),
                    "past": [past.get(cid, {}).get(y, 0) for y in seen],
                    "slots": [
                        {
                            "no": s["slot_number"],
                            "skill": SKILL_TH.get(s["sub_skill_id"], s["sub_skill_id"]),
                            "numeric": s["question_format"] == "numeric",
                        }
                        for s in slots
                        if s["chapter_id"] == cid
                    ],
                    "skills": sorted(
                        ([SKILL_TH.get(k, k), round(probs[k] * 100, 1)] for k in ch["sub_skills"] if k in probs),
                        key=lambda t: -t[1],
                    ),
                    "actual": (score.get("chapters", {}).get(cid) or {"actual": 0})["actual"] if score else None,
                }
            )
        groups.append({"name": STRAND_TH.get(strand["id"], strand["name_th"]), "chapters": chapters})

    flat = [c for g in groups for c in g["chapters"]]
    top_n = max((len(c["slots"]) for c in flat), default=0)
    leaders = [c for c in flat if top_n and len(c["slots"]) == top_n]
    if leaders:
        title = f"{_join_th([c['name'] for c in leaders])}น่าจะออกมากที่สุดในปี {year}"
    else:
        title = "ยังไม่ได้ล็อกคำทำนาย"
    frozen_at = _parse_dt((frozen or {}).get("frozen_at"))
    local = frozen_at.astimezone(BANGKOK) if frozen_at else None
    return {
        "year": year,
        "title": title,
        "years": seen,
        "groups": groups,
        "first": (leaders or flat)[0]["id"],
        "n_slots": len(slots),
        "n_skills": len(probs),
        "top": [
            [SKILL_TH.get(k, k), round(v * 100, 1)] for k, v in sorted(probs.items(), key=lambda t: -t[1])[:15]
        ],
        "frozen_date": thai_date(local, year=True) if local else None,
        "frozen_time": f"{local:%H:%M}" if local else None,
        "sha": str((frozen or {}).get("source_sha256") or "")[:16],
        "score": {"hits": score.get("chapter_slot_hits"), "mae": score.get("chapter_mae"),
                  "n": score.get("n_actual_questions")} if score else None,
    }


# ----------------------------------------------------------------------------- backtest (forecast tab)
_METHODS = (
    ("raw_frequency_tier1", "นับความถี่ตรงๆ", "นับความถี่"),
    ("naive_uniform", "เดาเท่ากันหมด", "เดาเท่ากัน"),
    ("last_year_repeat", "เหมือนปีที่แล้ว", "ปีที่แล้ว"),
)


def backtest_view(backtest: dict | None, model: str | None = None) -> dict | None:
    """Per-year error of our model and the three simple methods, with the headline worked out from it."""
    if not backtest or not backtest.get("folds"):
        return None
    summary = backtest.get("summary") or {}
    ours = model if model in summary else backtest.get("winner_mode")
    if ours not in summary:
        return None
    methods = [(ours, "โมเดลเรา", "โมเดลเรา")] + [m for m in _METHODS if m[0] in summary and m[0] != ours]
    brier = {(f["mode"], f["test_year_be"]): f["brier_score"] for f in backtest["folds"]}
    years = [y for y in backtest["test_years_be"] if all((m[0], y) in brier for m in methods)]
    if not years:
        return None
    rows = [{"year": y, "values": [brier[(m[0], y)] for m in methods]} for y in years]
    everything = [v for r in rows for v in r["values"]]
    lo = math.floor(min(everything) * 20) / 20
    hi = max(math.ceil(max(everything) * 20) / 20, lo + 0.05)

    ids = [m[0] for m in methods]
    out = {
        "methods": [{"name": m[1], "short": m[2]} for m in methods],
        "rows": rows,
        "lo": lo,
        "hi": hi,
        "ticks": [f"{lo + i * 0.05:.2f}" for i in range(round((hi - lo) / 0.05) + 1)],
        "summary": [
            {
                "name": m[1],
                "brier": summary[m[0]].get("mean_brier_score"),
                "recall10": summary[m[0]].get("mean_recall_at_10"),
                "hits": summary[m[0]].get("mean_chapter_slot_hits"),
            }
            for m in methods
        ],
        "wins": None,
        "folds": len(years),
        "title": "ผลย้อนหลังของโมเดลเรา",
        "lost_to_uniform": [],
    }
    if "raw_frequency_tier1" in ids:
        j = ids.index("raw_frequency_tier1")
        gains = [r["values"][j] - r["values"][0] for r in rows]
        wins = sum(g > 0 for g in gains)
        out |= {"wins": wins, "won": [g > 0 for g in gains], "gain": sum(gains) / len(gains)}
        out["title"] = (
            "โมเดลเราพลาดน้อยกว่าการนับความถี่ทุกปีที่ลอง"
            if wins == len(years)
            else f"โมเดลเราพลาดน้อยกว่าการนับความถี่ {wins} จาก {len(years)} ปีที่ลอง"
        )
    if "naive_uniform" in ids:
        j = ids.index("naive_uniform")
        out["lost_to_uniform"] = [r["year"] for r in rows if r["values"][j] < r["values"][0]]
    hits = [s["hits"] for s in out["summary"] if s["hits"] is not None]
    out["chapters_close"] = bool(hits) and max(hits) - min(hits) <= 1.0
    return out


# ----------------------------------------------------------------------------- run logs
_METRIC_TH = {
    "seconds_per_item": ("วินาทีต่อข้อ", "วินาที"),
    "llm_calls_per_item": ("เรียก AI ต่อข้อ", "ครั้ง"),
    "first_try_pass_rate": ("ผ่านตั้งแต่รอบแรก", "%"),
    "n_items": ("ข้อที่ได้", "ข้อ"),
    "duration_s": ("เวลาทั้งรอบ", "วินาที"),
}


def _first_try_by_run(items: pd.DataFrame) -> pd.Series | None:
    if items.empty or "gate_attempts" not in items.columns:
        return None
    known = items[items["gate_attempts"].notna()]
    return (known["gate_attempts"] == 1).groupby(known["run_id"]).mean() * 100 if len(known) else None


def _trend(values: list[float | None]) -> float | None:
    """Relative change of the later half of the runs against the earlier half (needs 6 readings)."""
    vals = [v for v in values if v is not None]
    if len(vals) < 6:
        return None
    half = len(vals) // 2
    before, after = sum(vals[:half]) / half, sum(vals[-half:]) / half
    return (after - before) / before if before else None


def _runs_title(metrics: dict[str, list], n_runs: int, n_items: int) -> str:
    speed, first = _trend(metrics.get("seconds_per_item", [])), _trend(metrics.get("first_try_pass_rate", []))
    says = []
    if speed is not None and abs(speed) >= 0.05:
        says.append("สร้างเร็วขึ้น" if speed < 0 else "สร้างช้าลง")
    if first is not None and abs(first) >= 0.03:
        says.append("ผ่านรอบแรกมากขึ้น" if first > 0 else "ผ่านรอบแรกน้อยลง")
    if len(says) == 2:
        good = (speed < 0) == (first > 0)
        return f"{says[0]} {'และ' if good else 'แต่'}{says[1]}"
    return says[0] if says else f"สร้างโจทย์ไปแล้ว {n_items} ข้อ ใน {n_runs} รอบ"


def _funnel(runs: pd.DataFrame, items: pd.DataFrame) -> list[list]:
    """Drafts left after each gate, in finished runs only (a failed run does not record what it accepted)."""
    ok = runs[runs["status"] == "ok"] if "status" in runs.columns else runs
    if ok.empty or items.empty:
        return []
    fresh = items[items["run_id"].isin(ok["run_id"])]
    if "from_pool" in fresh.columns:
        fresh = fresh[~fresh["from_pool"].map(lambda v: v is True)]

    def total(cols: list[str]) -> int:
        return int(sum(ok[c].fillna(0).sum() for c in cols if c in ok.columns))

    # A seed-first copy rejection bumps both counters, so only n_anti_copy_reject is added.
    code = ["n_sympy_fail", "n_anti_copy_reject"] + [
        c for c in ok.columns if c.startswith("n_seed_first_reject_") and c != "n_seed_first_reject_anti_copy"
    ]
    by_code, by_audit, kept = total(code), total(["n_audit_reject"]), len(fresh)
    return [
        ["ร่างที่ AI เขียน", kept + by_audit + by_code],
        ["เฉลยตรงกับ SymPy", kept + by_audit],
        ["ผ่านผู้ตรวจ AI และได้ใช้ในข้อสอบ", kept],
    ]


def runs_view(runs: pd.DataFrame, items: pd.DataFrame) -> dict | None:
    if runs.empty:
        return None
    table = runs.copy()
    first_try = _first_try_by_run(items)
    if first_try is not None:
        table["first_try_pass_rate"] = table["run_id"].map(first_try).astype(float)
    cols = rs.numeric_columns(table, exclude=("log_schema", "difficulty_level"))
    cols = [c for c in _METRIC_TH if c in cols] + [c for c in cols if c not in _METRIC_TH]
    series = {c: [_num(v) for v in table[c]] for c in cols}
    metrics = []
    for c in cols:
        name, unit = _METRIC_TH.get(c, (c.removeprefix("n_"), ""))
        metrics.append(
            {"id": c, "name": name, "unit": unit,
             "values": [None if v is None else round(v, 2) for v in series[c][-MAX_RUNS_SHOWN:]]}
        )
    failed = table[table["status"] == "failed"] if "status" in table.columns else table.iloc[:0]
    error = None
    if len(failed):
        last = failed.iloc[-1]
        when = last.get("started_at")
        when = when.tz_convert(BANGKOK) if isinstance(when, pd.Timestamp) else None
        text = last.get("error")
        error = {
            "count": int(len(failed)),
            "when": f"{thai_date(when)} {when:%H:%M}" if when is not None else "",
            "text": text if isinstance(text, str) else "ไม่ได้บันทึกสาเหตุ",
        }
    return {
        "title": _runs_title(series, len(table), len(items)),
        "n": len(table),
        "offset": max(0, len(table) - MAX_RUNS_SHOWN),
        "metrics": metrics,
        "gates": _funnel(runs, items),
        "failed": error,
    }


_QUALITY_TH = {
    "answer_correct": "เฉลยถูก",
    "clear": "โจทย์ชัด",
    "in_syllabus": "อยู่ในหลักสูตร",
}


def quality_view(quality: dict | None) -> dict | None:
    """Every rate measured on generated questions by human raters (new rates appear by themselves)."""
    gen = ((quality or {}).get("by_source") or {}).get("generated")
    if not gen:
        return None
    rates = [
        [_QUALITY_TH.get(k, k), round(v["rate"] * 100, 1)]
        for k, v in gen.items()
        if isinstance(v, dict) and _num(v.get("rate")) is not None
    ]
    kappa = (quality.get("agreement", {}).get("answer_correct") or {}).get("mean_kappa")
    return {"rates": rates, "kappa": _num(kappa), "raters": len(quality.get("raters", [])),
            "n": quality.get("n_ratings", 0)}


# ----------------------------------------------------------------------------- user voice
_MODE_ITEM = {"question": "ข้อเดี่ยว", "mini_test": "Mini-test", "mock_test": "Mock-test"}
_ITEM_RE = re.compile(r"^ข้อเดี่ยว • (?P<chapter>.*?)(?: \((?P<skill>[a-z0-9_]+)\))?$")


def _review_row(r: dict, long_to_short: dict[str, str], now_year: int) -> dict:
    mode = str(r.get("mode") or "mock_test")
    name, sub = _MODE_ITEM.get(mode, mode), ""
    m = _ITEM_RE.match(str(r.get("item_label") or "").strip())
    if mode == "question" and m:
        name = long_to_short.get(m["chapter"], m["chapter"])
        sub = SKILL_TH.get(m["skill"] or "", m["skill"] or "")
    elif mode != "question" and r.get("question_count"):
        name += f" {int(r['question_count'])} ข้อ"
    return {
        "mode": mode,
        "level": int(r.get("difficulty_level") or 1),
        "stars": int(r["stars"]),
        "name": name,
        "sub": sub,
        "when": _day_label(r.get("timestamp"), now_year, with_time=True),
    }


def voice_view(ratings: list[dict], reports: list[dict], now_year: int) -> dict:
    """Star reviews (newest first) and report counts. Comment text is never included here."""
    long_to_short = {c["name_th"]: CHAPTER_TH.get(c["id"], c["name_th"])
                     for s in _syllabus()["strands"] for c in s["chapters"]}
    names = _chapter_names()
    latest = None
    if reports:
        r = max(reports, key=lambda x: str(x.get("timestamp") or ""))
        chapter = str(r.get("chapter_id") or "")
        latest = {
            "chapter": names.get(chapter) or str(r.get("chapter_th") or chapter or "ไม่ระบุบท"),
            "skill": SKILL_TH.get(str(r.get("sub_skill_id") or ""), ""),
            "category": str(r.get("category") or "อื่น ๆ"),
            "level": int(r.get("difficulty_level") or 1),
            "when": _day_label(r.get("timestamp"), now_year),
        }
    by_chapter = Counter(
        names.get(str(r.get("chapter_id") or "")) or str(r.get("chapter_th") or "ไม่ระบุบท") for r in reports
    )
    return {
        "reviews": [_review_row(r, long_to_short, now_year) for r in ratings],
        "reports": {"count": len(reports), "latest": latest,
                    "chapters": [[k, n] for k, n in by_chapter.most_common(5)]},
    }


# ----------------------------------------------------------------------------- experiments
def experiments_view(df: pd.DataFrame, now_year: int) -> list[dict]:
    """Newest first. Columns added to the CSV later are listed under ``extra``."""
    rows = []
    for rec in df.iloc[::-1].to_dict("records"):
        rows.append(
            {
                "date": _day_label(rec.get("date"), now_year),
                "change": rec.get("change", ""),
                "metric": rec.get("metric", ""),
                "before": rec.get("before", ""),
                "after": rec.get("after", ""),
                "decision": rec.get("decision", "") or "none",
                "note": rec.get("note", ""),
                "extra": [[k, str(v)] for k, v in rec.items()
                          if (k not in rs.EXPERIMENT_COLUMNS or k == "commit") and str(v).strip()],
            }
        )
    return rows


# ----------------------------------------------------------------------------- whole page
def build_dashboard_data(
    runs: pd.DataFrame,
    items: pd.DataFrame,
    quality: dict | None,
    backtest: dict | None,
    ratings: list[dict],
    reports: list[dict],
    experiments: pd.DataFrame,
    now_year: int | None = None,
) -> dict:
    now_year = now_year or datetime.now(BANGKOK).year
    fc = forecast_view()
    frozen_mode = None
    if fc["year"]:
        frozen = rs.load_forecast_bundle(fc["year"])["frozen"] or {}
        frozen_mode = frozen.get("forecast", {}).get("mode")
    waiting = []
    if not fc["score"]:
        waiting.append(f"ผลสอบจริงปี {fc['year']}" if fc["year"] else "คำทำนายที่ล็อกไว้")
    if not quality_view(quality):
        waiting.append("คะแนนจากคนตรวจโจทย์")
    if runs.empty:
        waiting.append("บันทึกการสร้างโจทย์บนเซิร์ฟเวอร์นี้")
    return {
        "forecast": fc,
        "backtest": backtest_view(backtest, frozen_mode),
        "runs": runs_view(runs, items),
        "quality": quality_view(quality),
        "voice": voice_view(ratings, reports, now_year),
        "experiments": experiments_view(experiments, now_year),
        "waiting": {"count": len(waiting), "text": _join_th(waiting)},
        "few_reviews": FEW_REVIEWS,
    }
