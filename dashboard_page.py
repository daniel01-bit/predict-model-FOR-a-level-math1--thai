"""Results dashboard (Streamlit view).

The visible page is one Streamlit component (`web/dashboard.js` + `web/dashboard.css`) that draws the
JSON built by `src/dashboard_data.py`. Below it, each tab has Streamlit's own widgets for what a drawing
cannot do: uploads, downloads, forms and full tables (`_tools_*`). Loading lives in `src/results_store.py`.

Every table and chart here is built from whatever columns the recorded files contain, so a new
counter (`run_log.bump("my_new_gate")`), a new metric in a report, or a new column in
`results/experiments.csv` shows up without editing this file.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src import results_store as rs
from src.dashboard_data import build_dashboard_data
from src.eval_quality import build_quality_report, load_keys, load_ratings
from src.ratings import get_rating_summary, load_effective_ratings, ratings_to_jsonl_bytes
from src.run_log import runs_dir

_WEB = Path(__file__).resolve().parent / "web"
_ACCENT = "#84a94d"

_RUN_GROUP_CANDIDATES = ("model", "provider", "prompt_version", "audit_mode", "mode", "difficulty_level", "source", "status", "git_commit")
_ITEM_GROUP_CANDIDATES = ("chapter_id", "question_format", "gate_path", "gate_audit", "gate_seeded", "gate_answer_source", "gate_seed_swap", "difficulty_stars", "strand_id")


def _flatten(d: dict, prefix: str = "") -> dict:
    out: dict = {}
    for k, v in (d or {}).items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        elif isinstance(v, list) and len(v) == 2 and all(isinstance(x, (int, float)) for x in v):
            out[key] = f"{v[0]:.3f}–{v[1]:.3f}"
        else:
            out[key] = v
    return out


def _table_from_mapping(mapping: dict) -> pd.DataFrame:
    """{row_name: {metric: value, ...}} -> DataFrame with one row per name and every metric as a column."""
    return pd.DataFrame({k: _flatten(v) for k, v in (mapping or {}).items()}).T


# ----------------------------------------------------------------------------- uploads kept for this session
def _keep_upload(widget: str, store: str) -> None:
    """Copy uploaded files out of the widget: Streamlit forgets a widget's files once its tab is not drawn."""
    st.session_state[store] = [(f.name, f.getvalue()) for f in st.session_state.get(widget) or []]


def _uploader(label: str, types: list[str], widget: str, store: str) -> None:
    st.file_uploader(label, type=types, accept_multiple_files=True, key=widget, on_change=_keep_upload, args=(widget, store))
    kept = st.session_state.get(store) or []
    if kept and not st.session_state.get(widget):
        st.caption(f"กำลังใช้ไฟล์ที่อัปโหลดไว้ {len(kept)} ไฟล์: {', '.join(n for n, _ in kept)}")
        if st.button("เลิกใช้ไฟล์ที่อัปโหลด", key=f"{widget}_clear"):
            st.session_state.pop(store, None)
            st.rerun()


def _text_groups(df: pd.DataFrame, first: tuple[str, ...], skip: tuple[str, ...] = ()) -> list[str]:
    """Columns worth grouping by: the known ones, then any other text column with few distinct values."""
    out = [c for c in first if c in df.columns]
    for c in df.columns:
        if c in out or c in skip or pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_datetime64_any_dtype(df[c]):
            continue
        values = df[c].dropna()
        if len(values) and values.map(lambda v: isinstance(v, str)).all() and values.nunique() <= 20:
            out.append(c)
    return out


# ----------------------------------------------------------------------------- run log tools
def _runs_tables(runs: pd.DataFrame, items: pd.DataFrame) -> None:
    metric_cols = rs.numeric_columns(runs, exclude=("log_schema",))
    default = "seconds_per_item" if "seconds_per_item" in metric_cols else (metric_cols[0] if metric_cols else None)
    if metric_cols:
        st.markdown("**ตัวชี้วัดต่อรอบ** (คอลัมน์ตัวเลขทุกตัวใน log เลือกได้ที่นี่)")
        metric = st.selectbox("ตัวชี้วัด", metric_cols, index=metric_cols.index(default), key="dash_run_metric")
        chart = runs.set_index("started_at")[[metric]]
        st.line_chart(chart, color=_ACCENT)
        groups = _text_groups(runs, _RUN_GROUP_CANDIDATES, skip=("run_id", "error", "finished_at"))
        if groups:
            g = st.selectbox("เทียบตาม", groups, key="dash_run_group")
            st.bar_chart(runs.groupby(g)[metric].mean(), color=_ACCENT)

    st.markdown("**ทุกรอบ**")
    st.dataframe(runs, width="stretch", hide_index=True)

    if not items.empty:
        st.markdown("**รายข้อ**")
        groups = [c for c in _ITEM_GROUP_CANDIDATES if c in items.columns]
        groups += [c for c in items.columns if c.startswith("gate_") and c not in groups]
        if groups:
            g = st.selectbox("นับจำนวนข้อตาม", groups, key="dash_item_group")
            st.bar_chart(items[g].astype(str).value_counts().sort_index(), color=_ACCENT)
        item_metrics = rs.numeric_columns(items, exclude=("slot_number",))
        if item_metrics and groups:
            m = st.selectbox("ค่าเฉลี่ยของ", item_metrics, key="dash_item_metric")
            st.bar_chart(items.groupby(items[groups[0]].astype(str))[m].mean(), color=_ACCENT)
        st.dataframe(items, width="stretch", hide_index=True)


def _seed_coverage_section(items: pd.DataFrame) -> None:
    """Which SymPy seed archetypes fit each sub-skill, and how often generated items actually got a seed."""
    from src.sympy_seeds import seed_coverage

    bp = rs.load_json(rs.PROJECT_ROOT / "data" / "reports" / "topic_blueprint_2570.json") or {}
    cov = pd.DataFrame(seed_coverage(bp.get("subskill_probs")))
    if not items.empty and "sub_skill_id" in items.columns and "gate_seeded" in items.columns:
        seeded = items.assign(_s=items["gate_seeded"].astype(str).str.lower() == "true")
        rate = seeded.groupby("sub_skill_id")["_s"].agg(["count", "mean"]).rename(
            columns={"count": "items_logged", "mean": "seeded_rate"}
        )
        cov = cov.merge(rate, left_on="sub_skill_id", right_index=True, how="left")
    with st.expander(f"ความครอบคลุม seed ต่อหัวข้อย่อย ({int((cov['n_archetypes'] > 0).sum())}/{len(cov)} หัวข้อย่อยมี seed)"):
        st.dataframe(cov, width="stretch", hide_index=True)


def _uploaded_quality() -> dict | None:
    """Report computed from the rating CSVs uploaded in this session (nothing is written to the server)."""
    ups = st.session_state.get("dash_quality_files") or []
    if not ups:
        return None
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        rdir, kdir = Path(tmp, "r"), Path(tmp, "k")
        rdir.mkdir()
        kdir.mkdir()
        for name, data in ups:
            head = data[:300].decode("utf-8-sig", errors="ignore").splitlines()[0] if data else ""
            target = kdir if head.startswith("item_id,source") else rdir
            (target / Path(name).name).write_bytes(data)
        return build_quality_report(load_ratings(rdir), load_keys(kdir))


def _quality_tables(quality: dict) -> None:
    st.caption(f"ผู้ประเมิน: {', '.join(quality.get('raters', []))} · คะแนนทั้งหมด {quality.get('n_ratings', 0)} รายการ")
    st.markdown("**AI สร้าง เทียบ ข้อสอบจริง**")
    st.dataframe(_table_from_mapping(quality.get("by_source")), width="stretch")
    if quality.get("agreement"):
        st.markdown("**ความเห็นตรงกันของผู้ประเมิน (Cohen's κ)**")
        st.dataframe(_table_from_mapping(quality["agreement"]), width="stretch")
    by_ch = quality.get("by_chapter") or {}
    if by_ch:
        st.markdown("**แยกตามบท (เฉพาะที่ AI สร้าง)**")
        df = _table_from_mapping(by_ch)
        if "answer_correct.rate" in df:
            st.bar_chart(pd.to_numeric(df["answer_correct.rate"], errors="coerce"), color=_ACCENT)
        st.dataframe(df, width="stretch")
    if quality.get("by_difficulty_stars"):
        st.markdown("**แยกตามระดับดาว**")
        st.dataframe(_table_from_mapping(quality["by_difficulty_stars"]), width="stretch")


def _tools_forecast(backtest: dict | None) -> None:
    for y in rs.list_forecasts():
        b = rs.load_forecast_bundle(y)
        fr = b["frozen"]
        if not fr:
            continue
        with st.expander(f"คำทำนายปี {y} แบบเต็ม"):
            st.caption(
                f"ล็อกเมื่อ {fr['frozen_at']} · commit `{fr.get('source_commit', '')[:10]}` · "
                f"SHA-256 `{fr.get('source_sha256', '')[:16]}…` · กรอกผลจริงแล้ว {b['actual_rows']} ข้อ"
            )
            if b["score"]:
                sc = b["score"]
                st.markdown("**ผลเทียบข้อสอบจริง** (Brier ต่ำ = ดี, Recall สูง = ดี)")
                st.dataframe(_table_from_mapping(sc.get("models")), width="stretch")
                if sc.get("chapters"):
                    st.dataframe(pd.DataFrame(sc["chapters"]).T, width="stretch")
            probs = fr["forecast"].get("subskill_probs", {})
            ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
            st.dataframe(pd.DataFrame(ranked, columns=["sub_skill", "prob"]), width="stretch", hide_index=True)
    if not backtest:
        return
    with st.expander("ผลย้อนหลังของทุกวิธี ทุกตัวชี้วัด"):
        st.caption(
            f"ปีที่ทดสอบ: {backtest.get('test_years_be')} · โมเดลที่ดีที่สุด `{backtest.get('winner_mode')}` · "
            "ตัวอย่างน้อย อ่านเป็นแนวโน้ม ไม่ใช่ข้อสรุป"
        )
        st.dataframe(_table_from_mapping(backtest.get("summary")), width="stretch")
        if backtest.get("vs_baselines"):
            st.markdown("**Brier ดีขึ้นกว่าวิธีเทียบเท่าไร (บวก = ดีกว่า)**")
            rows = {f"{m} vs {b}": v for m, bases in backtest["vs_baselines"].items() for b, v in bases.items()}
            st.dataframe(_table_from_mapping(rows), width="stretch")
        else:
            st.caption("รัน `python -m src.pipeline backtest` ใหม่เพื่อเทียบกับวิธี \"ออกเหมือนปีที่แล้ว\" และ \"นับความถี่ตรงๆ\"")


def _tools_experiments(df: pd.DataFrame) -> None:
    if not df.empty:
        with st.expander("ตารางการทดลองทั้งหมด"):
            st.dataframe(df.iloc[::-1], width="stretch", hide_index=True)
            st.download_button(
                "ดาวน์โหลด experiments.csv",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="experiments.csv",
                mime="text/csv",
            )
    with st.expander("เพิ่มบันทึก (ใช้ตอนรันบนเครื่องตัวเอง บนเว็บไฟล์จะหายเมื่อแอปรีสตาร์ท)"):
        with st.form("dash_exp_form", clear_on_submit=True):
            change = st.text_input("แก้อะไร")
            metric = st.text_input("ตัวชี้วัดที่ดู")
            c1, c2 = st.columns(2)
            before = c1.text_input("ก่อนแก้")
            after = c2.text_input("หลังแก้")
            decision = st.selectbox("ตัดสินใจ", ["keep", "revert", "undecided"])
            note = st.text_input("หมายเหตุ")
            if st.form_submit_button("บันทึก") and change.strip():
                from src.run_log import git_commit

                rs.append_experiment(
                    {
                        "change": change,
                        "commit": git_commit()[:10],
                        "metric": metric,
                        "before": before,
                        "after": after,
                        "decision": decision,
                        "note": note,
                    }
                )
                st.success("บันทึกแล้ว")
                st.rerun()


_MODE_DISPLAY = {
    "question": "QUESTION (1 ข้อ)",
    "mini_test": "MINI-TEST (15 ข้อ)",
    "mock_test": "MOCK-TEST (30 ข้อ)",
}

_LEVEL_DISPLAY = {
    1: "Level 1 (A-Level)",
    2: "Level 2 (+50%)",
    3: "Level 3 (+125%)",
}


def _review_blobs() -> list[bytes]:
    return [data for _name, data in st.session_state.get("dash_review_files") or []]


def _reviews_tables(rows: list[dict], summary: dict) -> None:
    st.caption(f"รีวิว {summary['count']} ข้อ / ฉบับ จากการกดบันทึกทั้งหมด {summary.get('total_events', summary['count'])} ครั้ง")
    col_mode, col_level = st.columns(2)
    with col_mode:
        st.markdown("**ค่าเฉลี่ยแยกตามโหมด**")
        mode_rows = [
            {
                "โหมด": _MODE_DISPLAY.get(m, m),
                "จำนวนที่รีวิว": info["count"],
                "ดาวเฉลี่ย": f"★ {info['average']:.2f}",
            }
            for m, info in summary.get("by_mode", {}).items()
        ]
        if mode_rows:
            st.dataframe(pd.DataFrame(mode_rows), width="stretch", hide_index=True)

    with col_level:
        st.markdown("**ค่าเฉลี่ยแยกตามระดับความยาก**")
        lv_rows = [
            {
                "ระดับความยาก": _LEVEL_DISPLAY.get(int(lv), f"Level {lv}"),
                "จำนวนที่รีวิว": info["count"],
                "ดาวเฉลี่ย": f"★ {info['average']:.2f}",
            }
            for lv, info in summary.get("by_level", {}).items()
        ]
        if lv_rows:
            st.dataframe(pd.DataFrame(lv_rows), width="stretch", hide_index=True)

    st.markdown("**รายการข้อสอบ / ฉบับที่รีวิวทั้งหมด (บันทึกถาวร)**")
    f1, f2 = st.columns(2)
    mode_opts = ["ทั้งหมด"] + sorted({_MODE_DISPLAY.get(str(r.get("mode", "")), str(r.get("mode", ""))) for r in rows})
    lv_opts = ["ทั้งหมด"] + sorted({_LEVEL_DISPLAY.get(int(r.get("difficulty_level") or 1), f"Level {r.get('difficulty_level')}") for r in rows})
    sel_mode = f1.selectbox("กรองตามโหมด", mode_opts, key="dash_rev_mode")
    sel_lv = f2.selectbox("กรองตามระดับความยาก", lv_opts, key="dash_rev_lv")

    table_rows = []
    for r in rows:
        m_raw = str(r.get("mode") or "mock_test")
        m_lbl = _MODE_DISPLAY.get(m_raw, m_raw)
        lv_int = int(r.get("difficulty_level") or 1)
        lv_lbl = _LEVEL_DISPLAY.get(lv_int, f"Level {lv_int}")
        if sel_mode != "ทั้งหมด" and m_lbl != sel_mode:
            continue
        if sel_lv != "ทั้งหมด" and lv_lbl != sel_lv:
            continue
        stars_n = int(r.get("stars") or 0)
        q_cnt = int(r.get("question_count") or 0)
        default_lbl = f"{m_lbl}" + (f" ({q_cnt} ข้อ)" if q_cnt and m_raw != "question" else "")
        item_lbl = str(r.get("item_label") or "").strip() or default_lbl
        preview = str(r.get("stem_preview") or "").strip()
        table_rows.append(
            {
                "เวลา": str(r.get("timestamp") or "").replace("T", " "),
                "โหมด": m_lbl,
                "ข้อ / ฉบับที่รีวิว": item_lbl,
                "ตัวอย่างโจทย์": preview or "—",
                "ระดับความยาก": lv_lbl,
                "ดาว": f"{'★' * stars_n}{'☆' * (5 - stars_n)} ({stars_n}/5)",
                "คะแนน": stars_n,
                "โมเดล": str(r.get("model") or r.get("provider") or "—"),
                "รหัสชุด": str(r.get("job_id") or r.get("rating_id") or "—"),
            }
        )

    df_rev = pd.DataFrame(table_rows)
    if not df_rev.empty:
        filt_avg = df_rev["คะแนน"].mean()
        st.caption(f"แสดง {len(df_rev)} รายการ · ค่าเฉลี่ยตามตัวกรอง: ★ {filt_avg:.2f} / 5.00")
        st.dataframe(df_rev.drop(columns=["คะแนน"]), width="stretch", hide_index=True)
    else:
        st.caption("ไม่พบรายการที่ตรงกับตัวกรอง")


def _review_files(rows: list[dict]) -> None:
    from src.ratings_sync import is_enabled as _backup_on

    if _backup_on():
        st.caption("สำรองอัตโนมัติ: เปิดอยู่ ทุกรีวิวถูกบันทึกลง GitHub (บรานช์ `data`) และโหลดกลับเองเมื่อแอปรีสตาร์ท")
    else:
        st.caption("สำรองอัตโนมัติ: ปิดอยู่ (ยังไม่ได้ตั้ง `RATINGS_GITHUB_TOKEN`) รีวิวจะหายเมื่อแอปบน Streamlit Cloud รีสตาร์ท")
    d1, d2, d3 = st.columns(3)
    raw_bytes = ratings_to_jsonl_bytes()
    with d1:
        if rows:
            csv_bytes = pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig")
            st.download_button(
                "ดาวน์โหลดรีวิวทั้งหมด (CSV)",
                data=csv_bytes,
                file_name="exam_reviews.csv",
                mime="text/csv",
                width="stretch",
            )
    with d2:
        st.download_button(
            "ดาวน์โหลด user_ratings.jsonl",
            data=raw_bytes,
            file_name="user_ratings.jsonl",
            mime="application/json",
            disabled=not raw_bytes,
            width="stretch",
            help="ไฟล์บันทึกถาวรที่ data/reports/user_ratings.jsonl (บน Streamlit Cloud ควรดาวน์โหลดสำรองไว้)",
        )
    with d3:
        _uploader("นำเข้า user_ratings.jsonl เพิ่มเติม", ["jsonl"], "dash_rev_up", "dash_review_files")


def _admin_password() -> str:
    import os

    return (os.getenv("DASHBOARD_ADMIN_PASSWORD") or "").strip()


def _tab_problem_reports() -> None:
    """Public part shows counts only. Comment text needs the owner password (per-session unlock)."""
    import hmac
    import importlib

    from src import ratings_sync
    from src.problem_reports import load_reports, summarize_reports

    if not hasattr(ratings_sync, "REPORTS"):
        ratings_sync = importlib.reload(ratings_sync)
    REPORTS = ratings_sync.REPORTS
    is_enabled = ratings_sync.is_enabled

    rows = load_reports()
    summary = summarize_reports(rows)
    st.markdown("**รายงานโจทย์ผิดจากผู้ใช้**")
    st.caption(
        "ใช้หาว่าบทไหนมีปัญหาบ่อย ไม่ใช่ตัววัดอัตราโจทย์ผิด (คนที่กดรายงานเลือกตัวเอง) "
        "ตัวเลขคุณภาพก่อน/หลังต้องมาจากการให้คะแนนแบบ blind ในแท็บสร้างโจทย์"
    )
    if not rows:
        st.info("ยังไม่มีรายงาน ผู้ใช้กด \"🚩 รายงานโจทย์ผิด\" ใต้ข้อสอบเพื่อส่งได้")
    else:
        c1, c2 = st.columns(2)
        c1.metric("รายงานทั้งหมด", summary["count"])
        top = next(iter(summary["by_chapter"].items()), ("—", 0))
        c2.metric("บทที่ถูกรายงานมากสุด", f"{top[0]} ({top[1]})")
        a, b = st.columns(2)
        with a:
            st.markdown("ตามบท")
            st.bar_chart(pd.Series(summary["by_chapter"], name="รายงาน"), horizontal=True, color=_ACCENT)
        with b:
            st.markdown("ตามประเภทปัญหา")
            st.bar_chart(pd.Series(summary["by_category"], name="รายงาน"), horizontal=True, color=_ACCENT)
        pivot = pd.DataFrame(summary["by_chapter_category"])
        if not pivot.empty:
            table = pivot.pivot_table(index="chapter", columns="category", values="count", fill_value=0, aggfunc="sum")
            st.dataframe(table, width="stretch")

    st.markdown("---")
    if is_enabled(REPORTS):
        st.caption(
            "สำรองอัตโนมัติ: เปิดอยู่ คอมเมนต์จะถูกส่งขึ้น GitHub เฉพาะเมื่อ repo ปลายทางเป็น private "
            "(ตั้ง `REPORTS_GITHUB_REPO`) ถ้าเป็น public จะส่งเฉพาะข้อมูลข้อที่รายงาน ไม่ส่งข้อความ"
        )
    else:
        st.caption("สำรองอัตโนมัติ: ปิดอยู่ รายงานจะหายเมื่อแอปบน Streamlit Cloud รีสตาร์ท")

    password = _admin_password()
    if not password:
        st.caption("ข้อความคอมเมนต์ไม่แสดงบนหน้านี้ (ยังไม่ได้ตั้ง `DASHBOARD_ADMIN_PASSWORD` ใน Secrets)")
        return
    if not st.session_state.get("dash_admin_ok"):
        with st.form("dash_admin_form", clear_on_submit=True, border=False):
            typed = st.text_input("รหัสเจ้าของ (เพื่อดูข้อความคอมเมนต์)", type="password")
            ok = st.form_submit_button("ปลดล็อก")
        if ok:
            if hmac.compare_digest(typed.encode("utf-8"), password.encode("utf-8")):
                st.session_state.dash_admin_ok = True
                st.rerun()
            else:
                st.error("รหัสไม่ถูกต้อง")
        return

    if st.button("ล็อกคอมเมนต์", key="dash_admin_lock"):
        st.session_state.pop("dash_admin_ok", None)
        st.rerun()
    if rows:
        cols = ["timestamp", "chapter_th", "sub_skill_id", "slot_number", "mode", "difficulty_level", "category", "comment", "stem_preview", "model", "job_id"]
        df = pd.DataFrame(rows)
        df = df[[c for c in cols if c in df.columns]].sort_values("timestamp", ascending=False)
        st.dataframe(df, width="stretch", hide_index=True)
        st.download_button(
            "ดาวน์โหลดรายงาน (CSV)",
            data=df.to_csv(index=False).encode("utf-8-sig"),
            file_name="problem_reports.csv",
            mime="text/csv",
        )


# ----------------------------------------------------------------------------- page
_PAGE_CSS = """
<style>
  @import url('https://fonts.googleapis.com/css2?family=Anuphan:wght@400;500;600;700&display=swap');
  .stApp { --ac: #84a94d; --br: #b7d67f; }
  .stApp:has([data-dash-level="2"]) { --ac: #a855f7; --br: #d3a6fb; }
  .stApp:has([data-dash-level="3"]) { --ac: #ef4444; --br: #fca5a5; }
  /* The component draws its own glow, which fades when the level changes. */
  .stApp::before { display: none !important; }
  /* The page has its own navigation. The bar stays mounted, so the chosen model is not lost. */
  .stApp .st-key-topbar, [data-testid="stElementContainer"]:has(.quota-hud-fixed),
  [data-testid="stLayoutWrapper"]:has(> .st-key-topbar) { display: none !important; }
  /* Containers that only carry CSS must not push the page down. */
  .stApp [data-testid="stElementContainer"]:has(> [data-testid="stMarkdown"] style) { display: none !important; }
  .stApp .block-container {
    box-sizing: border-box;
    max-width: 1240px !important;
    padding: 20px 24px 96px !important;
  }
  .stApp .block-container :is(p, label, summary, button, input, h1, h2, h3, li, [data-testid="stMarkdownContainer"]) {
    font-family: Anuphan, 'Noto Sans Thai', system-ui, sans-serif !important;
  }
  .st-key-dash_tools { margin-top: 64px; gap: 12px !important; }
  .dash-tools-title { font-size: 23px; line-height: 1.3; font-weight: 600; color: #f3f4f0; margin: 0 0 24px; }
  .st-key-dash_tools details {
    background: #111310 !important;
    border: 1px solid #262922 !important;
    border-radius: 20px !important;
  }
  .st-key-dash_tools details > summary { min-height: 52px; padding: 12px 20px; }
  .st-key-dash_tools details > summary:hover { color: var(--br) !important; }
  .st-key-dash_tools details > summary:focus-visible { outline: 2px solid var(--br); border-radius: 20px; }
  .st-key-dash_tools [data-testid="stFileUploaderDropzone"] {
    background: #111310 !important;
    border: 1px dashed #5d6356 !important;
    border-radius: 20px !important;
  }
  .st-key-dash_tools .stButton button:hover, .st-key-dash_tools .stDownloadButton button:hover {
    border-color: var(--ac) !important;
  }
  .st-key-dash_tools button { min-height: 44px; }
  @media (max-width: 620px) {
    .stApp .block-container { padding: 12px 16px 72px !important; }
  }
</style>
"""


def _go_home() -> None:
    st.session_state.view = "home"
    st.session_state.pop("dash_tab", None)


def _sync_tab() -> None:
    st.session_state.dash_tab = int(st.session_state.dash_view.get("tab") or 0)


def _draw_page(page: dict, tab: int) -> None:
    component = st.components.v2.component(
        "alevel_dashboard",
        html='<div id="dash"></div>',
        css=(_WEB / "dashboard.css").read_text(encoding="utf-8"),
        js=(_WEB / "dashboard.js").read_text(encoding="utf-8"),
    )
    component(
        key="dash_view",
        data={"page": page, "tab": tab},
        on_tab_change=_sync_tab,
        on_home_change=_go_home,
    )


def _tools_runs(runs: pd.DataFrame, items: pd.DataFrame, quality: dict | None) -> None:
    c1, c2 = st.columns(2)
    with c1:
        _uploader("อัปโหลดไฟล์บันทึก (.jsonl)", ["jsonl"], "dash_run_up", "dash_run_uploads")
    with c2:
        data = rs.runs_to_jsonl_bytes()
        st.download_button(
            "ดาวน์โหลดไฟล์บันทึกทั้งหมด",
            data=data,
            file_name="run_logs.jsonl",
            mime="application/json",
            disabled=not data,
            help=f"ไฟล์ใน {runs_dir()}",
        )
        st.caption("บน Streamlit Cloud ไฟล์จะหายเมื่อแอปรีสตาร์ท ควรดาวน์โหลดเก็บไว้")
    if not runs.empty:
        with st.expander("เทียบตามกลุ่ม และตารางทุกรอบ"):
            _runs_tables(runs, items)
    with st.expander("ผลจากคนตรวจ และอัปโหลดไฟล์ให้คะแนน (CSV)"):
        st.caption("ใส่ไฟล์ของผู้ประเมินทุกคน และไฟล์ key ที่ได้จาก `eval-sheet` (ไม่ได้บันทึกลงเซิร์ฟเวอร์)")
        _uploader("ไฟล์ให้คะแนน และ key", ["csv"], "dash_rating_upload", "dash_quality_files")
        if quality:
            _quality_tables(quality)
    _seed_coverage_section(items)


def _tools_voice(ratings: list[dict]) -> None:
    if ratings:
        with st.expander("ตารางรีวิวทั้งหมด และค่าเฉลี่ยแยกโหมดกับระดับ"):
            _reviews_tables(ratings, get_rating_summary(extra_jsonl_bytes=_review_blobs()))
    with st.expander("ดาวน์โหลดและนำเข้ารีวิว"):
        _review_files(ratings)
    with st.expander("รายงานโจทย์ผิดแบบละเอียด"):
        _tab_problem_reports()


_UPLOAD_STORES = ("dash_run_uploads", "dash_quality_files", "dash_review_files")


def _load_page() -> tuple:
    from src.problem_reports import load_reports

    runs, items = rs.load_run_logs(extra_files=st.session_state.get("dash_run_uploads") or [])
    quality = _uploaded_quality() or rs.load_quality_report()
    backtest = rs.load_backtest()
    ratings = load_effective_ratings(extra_jsonl_bytes=_review_blobs())
    experiments = rs.load_experiments()
    page = build_dashboard_data(runs, items, quality, backtest, ratings, load_reports(), experiments)
    return page, runs, items, quality, backtest, ratings, experiments


def render_dashboard() -> None:
    st.markdown(_PAGE_CSS, unsafe_allow_html=True)
    tab = int(st.session_state.get("dash_tab") or 0)
    try:
        loaded = _load_page()
    except Exception:
        # Uploads are kept for the session, so an unreadable one would break every later visit.
        if not any([st.session_state.pop(k, None) for k in _UPLOAD_STORES]):
            raise
        st.error("อ่านไฟล์ที่อัปโหลดไม่ได้ จึงเลิกใช้ไฟล์นั้นแล้ว ตรวจรูปแบบไฟล์แล้วอัปโหลดใหม่")
        loaded = _load_page()
    page, runs, items, quality, backtest, ratings, experiments = loaded

    _draw_page(page, tab)
    if tab == 0:
        return
    with st.container(key="dash_tools"):
        st.markdown('<div class="dash-tools-title">ไฟล์และตารางเต็ม</div>', unsafe_allow_html=True)
        if tab == 1:
            _tools_forecast(backtest)
        elif tab == 2:
            _tools_runs(runs, items, quality)
        elif tab == 3:
            _tools_voice(ratings)
        else:
            _tools_experiments(experiments)
