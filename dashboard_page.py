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
from src.ratings import DEFAULT_RATINGS_PATH, get_rating_summary, load_effective_ratings, ratings_to_jsonl_bytes
from src.run_log import runs_dir

_RUN_GROUP_CANDIDATES = ("model", "provider", "prompt_version", "audit_mode", "mode", "difficulty_level", "source", "status", "git_commit")
_ITEM_GROUP_CANDIDATES = ("chapter_id", "question_format", "gate_path", "gate_audit", "gate_seeded", "gate_answer_source", "gate_seed_swap", "difficulty_stars", "strand_id")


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
    if runs.empty:
        st.markdown(
            '<div class="dash-empty"><div class="dash-empty-title">ยังไม่มีการสร้างโจทย์บนเซิร์ฟเวอร์นี้</div>'
            "ตัวเลขสถิติจะขึ้นที่นี่หลังสร้างข้อสอบครั้งแรก "
            "หรืออัปโหลดไฟล์ run log (.jsonl) ในแท็บ \"การสร้างโจทย์\"</div>",
            unsafe_allow_html=True,
        )
        if st.button("ไปสร้างข้อสอบ", type="primary", key="dash_empty_go"):
            st.session_state.view = "home"
            st.rerun()
    else:
        _overview_metrics(runs, ov)
    _overview_sections(quality, backtest)


def _yes_no(val) -> str:
    if val is True:
        return "✓ ใช่"
    if val is False:
        return "✗ ไม่"
    return str(val)


def _overview_metrics(runs: pd.DataFrame, ov: dict) -> None:
    c1, c2, c3 = st.columns(3)
    c1.metric("รอบที่สร้างโจทย์", ov.get("runs", 0), help="จำนวน run ทั้งหมดที่บันทึกไว้ (รวมที่ล้มเหลว)")
    c2.metric("โจทย์ที่ผ่านทุกด่าน", ov.get("questions", 0))
    c3.metric("ผ่านตั้งแต่รอบแรก", _pct(ov.get("first_try_pass_rate")))
    c4, c5, c6 = st.columns(3)
    c4.metric("วินาที / ข้อ", ov.get("seconds_per_item", "—"))
    c5.metric("เรียก AI / ข้อ", ov.get("llm_calls_per_item", "—"))
    c6.metric("รอบที่ล้มเหลว", ov.get("runs_failed", 0))

    if not runs.empty and "status" in runs.columns and "error" in runs.columns:
        failed = runs[runs["status"] == "failed"]
        if not failed.empty:
            last = failed.iloc[-1]
            st.warning(f"error ล่าสุด ({str(last.get('started_at'))[:16]}): {last.get('error', '')}")


def _overview_sections(quality: dict | None, backtest: dict | None) -> None:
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

    st.markdown("**รีวิวข้อสอบ (ดาวจากผู้ใช้)**")
    rsumm = get_rating_summary()
    if rsumm.get("count", 0) > 0:
        r1, r2, r3 = st.columns(3)
        r1.metric("ดาวเฉลี่ยรวม", f"★ {rsumm['average']:.2f} / 5.00")
        r2.metric("จำนวนข้อ / ฉบับที่รีวิว", rsumm["count"])
        five_cnt = int(rsumm.get("distribution", {}).get("5", 0))
        r3.metric("ได้ 5 ดาว", f"{five_cnt} ({five_cnt / rsumm['count'] * 100:.0f}%)")
    else:
        st.caption("ยังไม่มีรีวิวดาว — เมื่อให้ดาวหลังสร้างข้อสอบ ระบบจะบันทึกไว้ตลอดและสรุปในแท็บ \"รีวิวข้อสอบ\"")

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
            f"ทดสอบย้อนหลัง (backtest): โมเดลที่ดีที่สุด `{backtest.get('winner_mode')}` · "
            f"ทายแม่นกว่าการสุ่ม: {_yes_no(backtest.get('beats_naive_baseline'))} · "
            f"แม่นกว่าทุกวิธีเทียบ: {_yes_no(backtest.get('beats_all_baselines', 'ยังไม่ได้รันเวอร์ชันใหม่'))}"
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

    _seed_coverage_section(items)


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
        st.dataframe(cov, use_container_width=True, hide_index=True)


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


def _tab_reviews() -> None:
    extra_blobs: list[bytes] = st.session_state.get("dash_review_uploads") or []
    summary = get_rating_summary(extra_jsonl_bytes=extra_blobs)
    rows = load_effective_ratings(extra_jsonl_bytes=extra_blobs)

    if not rows:
        st.info(
            "ยังไม่มีประวัติรีวิวข้อสอบ — กดให้ดาว 1–5 ดาวหลังทำข้อเดี่ยว, Mini-Test หรือ Mock-Test "
            f"ระบบจะบันทึกถาวรลง `{DEFAULT_RATINGS_PATH.name}` และคำนวณค่าเฉลี่ยให้อัตโนมัติ"
        )
    else:
        count = summary["count"]
        avg = summary["average"]
        dist = summary["distribution"]
        five_cnt = int(dist.get("5", 0))

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("ดาวเฉลี่ยทั้งหมด", f"★ {avg:.2f} / 5.00")
        c2.metric("จำนวนข้อ / ฉบับที่รีวิว", count)
        c3.metric("ได้ 5 ดาว", f"{five_cnt} ({five_cnt / count * 100:.0f}%)")
        c4.metric("จำนวนครั้งที่บันทึกทั้งหมด", summary.get("total_events", count))

        col_chart, col_break = st.columns([1.15, 1])
        with col_chart:
            st.markdown("**การกระจายคะแนนดาว (1–5 ดาว)**")
            dist_df = pd.DataFrame(
                [{"ดาว": f"{s} ดาว", "จำนวน": int(dist.get(str(s), 0))} for s in range(1, 6)]
            ).set_index("ดาว")
            st.bar_chart(dist_df)

        with col_break:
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
                st.dataframe(pd.DataFrame(mode_rows), use_container_width=True, hide_index=True)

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
                st.dataframe(pd.DataFrame(lv_rows), use_container_width=True, hide_index=True)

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
            st.dataframe(df_rev.drop(columns=["คะแนน"]), use_container_width=True, hide_index=True)
        else:
            st.caption("ไม่พบรายการที่ตรงกับตัวกรอง")

    st.markdown("---")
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
                use_container_width=True,
            )
    with d2:
        st.download_button(
            "ดาวน์โหลด user_ratings.jsonl",
            data=raw_bytes,
            file_name="user_ratings.jsonl",
            mime="application/json",
            disabled=not raw_bytes,
            use_container_width=True,
            help="ไฟล์บันทึกถาวรที่ data/reports/user_ratings.jsonl (บน Streamlit Cloud ควรดาวน์โหลดสำรองไว้)",
        )
    with d3:
        up = st.file_uploader("นำเข้า user_ratings.jsonl เพิ่มเติม", type=["jsonl"], accept_multiple_files=True, key="dash_rev_up")
        if up:
            blobs = [f.getvalue() for f in up]
            if blobs != extra_blobs:
                st.session_state.dash_review_uploads = blobs
                st.rerun()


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
        "ตัวเลขคุณภาพก่อน/หลังต้องมาจากการให้คะแนนแบบ blind ในแท็บคุณภาพโจทย์"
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
            st.bar_chart(pd.Series(summary["by_chapter"], name="รายงาน"), horizontal=True)
        with b:
            st.markdown("ตามประเภทปัญหา")
            st.bar_chart(pd.Series(summary["by_category"], name="รายงาน"), horizontal=True)
        pivot = pd.DataFrame(summary["by_chapter_category"])
        if not pivot.empty:
            table = pivot.pivot_table(index="chapter", columns="category", values="count", fill_value=0, aggfunc="sum")
            st.dataframe(table, use_container_width=True)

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
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button(
            "ดาวน์โหลดรายงาน (CSV)",
            data=df.to_csv(index=False).encode("utf-8-sig"),
            file_name="problem_reports.csv",
            mime="text/csv",
        )


def render_dashboard() -> None:
    st.markdown(
        """
<style>
  .dash-empty {
    background: rgba(20, 21, 26, 0.94);
    border: 1px dashed rgba(255, 255, 255, 0.16);
    border-radius: 20px;
    padding: 20px 22px;
    margin: 8px 0 12px;
    color: #9ca3af;
    font-size: 13.5px;
    line-height: 1.6;
  }
  .dash-empty-title { color: #f3f4f6; font-size: 15px; font-weight: 600; margin-bottom: 4px; }
  div[data-testid="stTabs"] [role="tablist"] { gap: 4px; }
  [data-testid="stHeading"] h2 { font-size: clamp(22px, 6vw, 30px) !important; }
</style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("## Dashboard ผลที่บันทึกไว้")
    uploads = st.session_state.get("dash_run_uploads") or []
    runs, items = rs.load_run_logs(extra_files=uploads)
    quality = rs.load_quality_report()
    backtest = rs.load_backtest()

    t0, t1, t2, t_rev, t_rep, t3, t4 = st.tabs(
        ["ภาพรวม", "การสร้างโจทย์", "คุณภาพโจทย์", "รีวิวข้อสอบ", "รายงานโจทย์ผิด", "ทำนาย vs จริง", "สมุดการทดลอง"]
    )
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
    with t_rev:
        _tab_reviews()
    with t_rep:
        _tab_problem_reports()
    with t3:
        _tab_forecast(backtest)
    with t4:
        _tab_experiments()
