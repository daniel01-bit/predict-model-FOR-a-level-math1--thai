"""Results dashboard (Streamlit view). Data loading lives in src/results_store.py.

Every table and chart here is built from whatever columns the recorded files contain, so a new
counter (`run_log.bump("my_new_gate")`), a new metric in a report, or a new column in
`results/experiments.csv` shows up without editing this file.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src import results_store as rs
from src.eval_quality import build_quality_report, load_keys, load_ratings
from src.run_log import runs_dir

_RUN_GROUP_CANDIDATES = ("model", "provider", "prompt_version", "audit_mode", "mode", "difficulty_level", "source", "status", "git_commit")
_ITEM_GROUP_CANDIDATES = ("chapter_id", "question_format", "gate_path", "gate_audit", "gate_seeded", "difficulty_stars", "strand_id")


def _pct(x) -> str:
    return "—" if x is None else f"{x * 100:.1f}%"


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


# ----------------------------------------------------------------------------- tabs
def _tab_overview(runs: pd.DataFrame, items: pd.DataFrame, quality: dict | None, backtest: dict | None) -> None:
    ov = rs.run_overview(runs, items)
    c1, c2, c3 = st.columns(3)
    c1.metric("รอบที่สร้างโจทย์", ov.get("runs", 0), help="จำนวน run ทั้งหมดที่บันทึกไว้ (รวมที่ล้มเหลว)")
    c2.metric("โจทย์ที่ผ่านทุกด่าน", ov.get("questions", 0))
    c3.metric("ผ่านตั้งแต่รอบแรก", _pct(ov.get("first_try_pass_rate")))
    c4, c5, c6 = st.columns(3)
    c4.metric("วินาที / ข้อ", ov.get("seconds_per_item", "—"))
    c5.metric("เรียก LLM / ข้อ", ov.get("llm_calls_per_item", "—"))
    c6.metric("รอบที่ล้มเหลว", ov.get("runs_failed", 0))

    if not runs.empty and "status" in runs.columns and "error" in runs.columns:
        failed = runs[runs["status"] == "failed"]
        if not failed.empty:
            last = failed.iloc[-1]
            st.warning(f"error ล่าสุด ({str(last.get('started_at'))[:16]}): {last.get('error', '')}")

    st.markdown("**คุณภาพโจทย์ (คนตรวจ)**")
    gen = (quality or {}).get("by_source", {}).get("generated")
    if gen:
        q1, q2, q3 = st.columns(3)
        ac = gen["answer_correct"]
        q1.metric("เฉลยถูก", _pct(ac["rate"]), help=f"95% CI {ac['ci95'][0]:.2f}–{ac['ci95'][1]:.2f}, n={ac['n']}")
        q2.metric("โจทย์ชัด", _pct(gen["clear"]["rate"]))
        kappa = (quality.get("agreement", {}).get("answer_correct") or {}).get("mean_kappa")
        q3.metric("κ ผู้ประเมิน", "—" if kappa is None else f"{kappa:.2f}")
    else:
        st.caption("ยังไม่มีผลการให้คะแนน ดูวิธีทำในแท็บ \"คุณภาพโจทย์\"")

    st.markdown("**การทำนายบท**")
    years = rs.list_forecasts()
    for y in years:
        b = rs.load_forecast_bundle(y)
        if b["score"]:
            st.success(f"ปี {y}: ให้คะแนนเทียบข้อสอบจริงแล้ว ดูแท็บ \"ทำนาย vs จริง\"")
        elif b["frozen"]:
            st.info(f"ปี {y}: ล็อกคำทำนายไว้แล้วเมื่อ {b['frozen']['frozen_at'][:10]} รอผลสอบจริง")
    if backtest:
        st.caption(
            f"Backtest: โมเดลที่ดีที่สุด `{backtest.get('winner_mode')}` · "
            f"ชนะ baseline สุ่ม: {backtest.get('beats_naive_baseline')} · "
            f"ชนะทุก baseline: {backtest.get('beats_all_baselines', 'ยังไม่ได้รันเวอร์ชันใหม่')}"
        )


def _tab_runs(runs: pd.DataFrame, items: pd.DataFrame) -> None:
    if runs.empty:
        st.info("ยังไม่มี run log ทุกครั้งที่สร้างข้อสอบ ระบบจะบันทึกลง `results/runs/` เอง หรืออัปโหลดไฟล์ .jsonl ด้านล่าง")
        return

    metric_cols = rs.numeric_columns(runs, exclude=("log_schema",))
    default = "seconds_per_item" if "seconds_per_item" in metric_cols else (metric_cols[0] if metric_cols else None)
    if metric_cols:
        st.markdown("**ตัวชี้วัดต่อรอบ** (คอลัมน์ตัวเลขทุกตัวใน log เลือกได้ที่นี่)")
        metric = st.selectbox("ตัวชี้วัด", metric_cols, index=metric_cols.index(default), key="dash_run_metric")
        chart = runs.set_index("started_at")[[metric]]
        st.line_chart(chart)
        groups = [c for c in _RUN_GROUP_CANDIDATES if c in runs.columns]
        groups += [c for c in runs.columns if c not in groups and runs[c].dtype == object and runs[c].nunique() <= 20 and c not in ("run_id", "error", "finished_at")]
        if groups:
            g = st.selectbox("เทียบตาม", groups, key="dash_run_group")
            st.bar_chart(runs.groupby(g)[metric].mean())

    st.markdown("**ทุกรอบ**")
    st.dataframe(runs, use_container_width=True, hide_index=True)

    if not items.empty:
        st.markdown("**รายข้อ**")
        groups = [c for c in _ITEM_GROUP_CANDIDATES if c in items.columns]
        groups += [c for c in items.columns if c.startswith("gate_") and c not in groups]
        if groups:
            g = st.selectbox("นับจำนวนข้อตาม", groups, key="dash_item_group")
            st.bar_chart(items[g].astype(str).value_counts().sort_index())
        item_metrics = rs.numeric_columns(items, exclude=("slot_number",))
        if item_metrics and groups:
            m = st.selectbox("ค่าเฉลี่ยของ", item_metrics, key="dash_item_metric")
            st.bar_chart(items.groupby(items[groups[0]].astype(str))[m].mean())
        with st.expander("ตารางรายข้อ"):
            st.dataframe(items, use_container_width=True, hide_index=True)


def _tab_quality(quality: dict | None) -> None:
    with st.expander("อัปโหลดไฟล์ให้คะแนน (CSV) เพื่อดูผลทันที"):
        st.caption("ใส่ไฟล์ของผู้ประเมินทุกคน และไฟล์ key ที่ได้จาก `eval-sheet` (ไม่ได้บันทึกลงเซิร์ฟเวอร์)")
        ups = st.file_uploader("ratings + key", type=["csv"], accept_multiple_files=True, key="dash_rating_upload")
        if ups:
            import tempfile
            from pathlib import Path

            with tempfile.TemporaryDirectory() as tmp:
                rdir, kdir = Path(tmp, "r"), Path(tmp, "k")
                rdir.mkdir()
                kdir.mkdir()
                for f in ups:
                    data = f.getvalue()
                    head = data[:300].decode("utf-8-sig", errors="ignore").splitlines()[0] if data else ""
                    target = kdir if head.startswith("item_id,source") else rdir
                    (target / f.name).write_bytes(data)
                quality = build_quality_report(load_ratings(rdir), load_keys(kdir))

    if not quality:
        st.info(
            "ยังไม่มีผล ขั้นตอน: `python -m src.pipeline eval-sheet --exam <exam.json>` → ให้คนตรวจกรอกตาม "
            "`eval/RUBRIC.md` → วางไฟล์ไว้ที่ `eval/ratings/` → `python -m src.pipeline eval-report`"
        )
        return

    st.caption(f"ผู้ประเมิน: {', '.join(quality.get('raters', []))} · คะแนนทั้งหมด {quality.get('n_ratings', 0)} รายการ")
    st.markdown("**AI สร้าง เทียบ ข้อสอบจริง**")
    st.dataframe(_table_from_mapping(quality.get("by_source")), use_container_width=True)
    if quality.get("agreement"):
        st.markdown("**ความเห็นตรงกันของผู้ประเมิน (Cohen's κ)**")
        st.dataframe(_table_from_mapping(quality["agreement"]), use_container_width=True)
    by_ch = quality.get("by_chapter") or {}
    if by_ch:
        st.markdown("**แยกตามบท (เฉพาะที่ AI สร้าง)**")
        df = _table_from_mapping(by_ch)
        if "answer_correct.rate" in df:
            st.bar_chart(pd.to_numeric(df["answer_correct.rate"], errors="coerce"))
        st.dataframe(df, use_container_width=True)
    if quality.get("by_difficulty_stars"):
        st.markdown("**แยกตามระดับดาว**")
        st.dataframe(_table_from_mapping(quality["by_difficulty_stars"]), use_container_width=True)


def _tab_forecast(backtest: dict | None) -> None:
    years = rs.list_forecasts()
    if not years:
        st.info("ยังไม่ได้ล็อกคำทำนาย รัน `python -m src.pipeline freeze-forecast --target-year 2570`")
    for y in years:
        b = rs.load_forecast_bundle(y)
        fr = b["frozen"]
        st.markdown(f"### ปี {y}")
        if fr:
            st.caption(
                f"ล็อกเมื่อ {fr['frozen_at']} · commit `{fr.get('source_commit', '')[:10]}` · "
                f"SHA-256 `{fr.get('source_sha256', '')[:16]}…`"
            )
        if b["score"]:
            sc = b["score"]
            st.markdown("**ผลเทียบข้อสอบจริง** (Brier ต่ำ = ดี, Recall สูง = ดี)")
            st.dataframe(_table_from_mapping(sc.get("models")), use_container_width=True)
            c1, c2 = st.columns(2)
            c1.metric("จำนวนข้อที่บททายตรง", sc.get("chapter_slot_hits"))
            c2.metric("คลาดเคลื่อนเฉลี่ยต่อบท (ข้อ)", sc.get("chapter_mae"))
            if sc.get("chapters"):
                st.bar_chart(pd.DataFrame(sc["chapters"]).T)
        else:
            st.info(f"รอผลสอบจริง: กรอก `results/forecast_{y}/actual.csv` (ตอนนี้ {b['actual_rows']} แถว) แล้วรัน `score-forecast`")
        if fr:
            probs = fr["forecast"].get("subskill_probs", {})
            top = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:15]
            with st.expander("15 ทักษะที่ทำนายว่าจะออก"):
                st.dataframe(pd.DataFrame(top, columns=["sub_skill", "prob"]), use_container_width=True, hide_index=True)

    if backtest:
        st.markdown("### Backtest ย้อนหลัง")
        st.caption(f"ปีที่ทดสอบ: {backtest.get('test_years_be')} · ตัวอย่างน้อย อ่านเป็นแนวโน้ม ไม่ใช่ข้อสรุป")
        st.dataframe(_table_from_mapping(backtest.get("summary")), use_container_width=True)
        if backtest.get("vs_baselines"):
            st.markdown("**Brier ดีขึ้นกว่า baseline เท่าไร (บวก = ดีกว่า)**")
            rows = {
                f"{m} vs {b}": v for m, bases in backtest["vs_baselines"].items() for b, v in bases.items()
            }
            st.dataframe(_table_from_mapping(rows), use_container_width=True)
        else:
            st.caption("รัน `python -m src.pipeline backtest` ใหม่เพื่อเทียบกับ baseline \"ออกเหมือนปีที่แล้ว\" และ \"นับความถี่ตรงๆ\"")


def _tab_experiments() -> None:
    df = rs.load_experiments()
    if df.empty:
        st.info("ยังไม่มีบันทึก ใช้ `python -m src.pipeline log-experiment --change ...` หรือฟอร์มด้านล่าง")
    else:
        if "decision" in df:
            st.bar_chart(df["decision"].replace("", "ไม่ระบุ").value_counts())
        st.dataframe(df.iloc[::-1], use_container_width=True, hide_index=True)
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


def render_dashboard() -> None:
    st.markdown("## Dashboard ผลที่บันทึกไว้")
    uploads = st.session_state.get("dash_run_uploads") or []
    runs, items = rs.load_run_logs(extra_files=uploads)
    quality = rs.load_quality_report()
    backtest = rs.load_backtest()

    t0, t1, t2, t3, t4 = st.tabs(["ภาพรวม", "การสร้างโจทย์", "คุณภาพโจทย์", "ทำนาย vs จริง", "สมุดการทดลอง"])
    with t0:
        _tab_overview(runs, items, quality, backtest)
    with t1:
        _tab_runs(runs, items)
        c1, c2 = st.columns(2)
        with c1:
            files = st.file_uploader("อัปโหลด run log (.jsonl)", type=["jsonl"], accept_multiple_files=True, key="dash_run_up")
            if files:
                new = [(f.name, f.getvalue()) for f in files]
                if new != uploads:
                    st.session_state.dash_run_uploads = new
                    st.rerun()
        with c2:
            data = rs.runs_to_jsonl_bytes()
            st.download_button(
                "ดาวน์โหลด run log ทั้งหมด",
                data=data,
                file_name="run_logs.jsonl",
                mime="application/json",
                disabled=not data,
                help=f"ไฟล์ใน {runs_dir()} · บน Streamlit Cloud ไฟล์จะหายเมื่อแอปรีสตาร์ท ควรดาวน์โหลดเก็บไว้",
            )
    with t2:
        _tab_quality(quality)
    with t3:
        _tab_forecast(backtest)
    with t4:
        _tab_experiments()
