"""Streamlit Cloud / Local Web Studio for Predict A-Level Math 1 (v3.5).

Preserves the full feature set & 3-theme Olive/Purple/Crimson Dark UI of web/index.html:
- Multi-Provider AI Selector (Gemini, OpenAI, Anthropic, OpenRouter, Local Ollama) + API Keys manager
- Auto-loads API keys from Streamlit Secrets (st.secrets) or .env
- 3 Modes: QUESTION (interactive KaTeX quiz), MINI-TEST (15 Qs -> A4 PDF), MOCK-TEST (30 Qs -> A4 PDF)
- 3 Difficulty Levels: Level 1 (A-Level • Olive), Level 2 (+50% • Purple), Level 3 (+125% PAT1-Elite • Crimson)
- Real-Time Quota Gauge & Live AI Activity Status
- Official A-Level 61 A4 Exam Paper PDF & Answer Key PDF export + inline HTML preview
"""

from __future__ import annotations

import os
import random
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

from src.backtest import load_jsonl_dataset
from src.generator import (
    DIFFICULTY_LEVEL_PROFILES,
    build_slots_for_mode,
    generate_mock_exam,
)
from src.llm_router import (
    PROVIDER_CATALOG,
    get_quota_status,
    list_provider_status,
    set_runtime_api_key,
)
from src.model import (
    build_trap_bank,
    compute_cross_topic_pairs,
    predict_subskill_distribution,
)
from src.pdf_renderer import _auto_wrap_bare_latex, render_exam_bundle
from src.server import _format_user_friendly_error


PROJECT_ROOT = Path(__file__).resolve().parent
PARSED_DIR = PROJECT_ROOT / "data" / "parsed"
JOBS_DIR = PROJECT_ROOT / "data" / "reports" / "jobs"

LEVEL_THEMES = {
    1: {
        "name": "LEVEL 1 • A-LEVEL",
        "title": "Level 1 — มาตรฐาน A-Level 61 (สสวท.)",
        "desc": "ระดับความยากตรงตามข้อสอบจริง สสวท. (3–4 ดาว) เหมาะสำหรับฝึกจับเวลาและวัดคะแนนจริง",
        "accent": "#84a94d",
        "bright": "#a3c668",
        "aura": "rgba(74, 134, 52, 0.42)",
    },
    2: {
        "name": "LEVEL 2 • +50%",
        "title": "Level 2 — ยากขึ้น +50% (บูรณาการหลายขั้นตอน)",
        "desc": "เพิ่มความซับซ้อนของการคำนวณและการประยุกต์ คิดต่อเนื่อง 2–3 ขั้นตอน (4 ดาว)",
        "accent": "#a855f7",
        "bright": "#c084fc",
        "aura": "rgba(139, 92, 246, 0.42)",
    },
    3: {
        "name": "LEVEL 3 • +125%",
        "title": "Level 3 — PAT1-Elite โหด +125%",
        "desc": "บูรณาการข้ามบทซ้อนเงื่อนไขลึก 3–4 ขั้นตอน แฝงกับดักโดเมนและเครื่องหมาย (4–5 ดาว)",
        "accent": "#ef4444",
        "bright": "#f87171",
        "aura": "rgba(220, 38, 38, 0.42)",
    },
}

GREETINGS = [
    ("TH", "เราจะเริ่มจากตรงไหนก่อนดี"),
    ("TH", "พร้อมลุยข้อสอบ A-Level คณิต 1 วันนี้ไหม"),
    ("EN", "Where should we start?"),
    ("EN", "Ready to tackle A-Level Math today?"),
    ("DE", "Bereit für die nächste Mathe-Challenge?"),
    ("FR", "Prêt pour un défi de mathématiques ?"),
    ("JA", "今日の数学模試に挑戦しますか？"),
    ("ZH", "准备好挑战今天的数学模拟题了吗？"),
]


def _sync_streamlit_secrets() -> None:
    """Load any API keys configured in Streamlit Cloud Secrets into runtime env/router."""
    try:
        for pid, spec in PROVIDER_CATALOG.items():
            env_var = spec["env_var"]
            if env_var in st.secrets and str(st.secrets[env_var]).strip():
                val = str(st.secrets[env_var]).strip()
                os.environ.setdefault(env_var, val)
                set_runtime_api_key(pid, val)
    except Exception:
        pass


@st.cache_resource(show_spinner=False)
def _load_forecast_context(target_year_be: int = 2570):
    parsed_paths = sorted(PARSED_DIR.glob("*.jsonl"))
    questions = load_jsonl_dataset(parsed_paths) if parsed_paths else []
    probs = predict_subskill_distribution(
        questions, target_year_be=target_year_be, mode="model_c_full_3tier"
    )
    cross_pairs = compute_cross_topic_pairs(questions, target_year_be=target_year_be)
    traps = build_trap_bank(questions, target_year_be=target_year_be)
    historical_stems = [q.stem_latex for q in questions]
    return probs, cross_pairs, traps, historical_stems


def _inject_studio_css(level: int) -> None:
    theme = LEVEL_THEMES.get(level, LEVEL_THEMES[1])
    st.markdown(
        f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Noto+Sans+Thai:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

  .stApp {{
    background: radial-gradient(ellipse 75% 42% at 50% 108%, {theme['aura']} 0%, rgba(0,0,0,0) 76%), #000000 !important;
    color: #f3f4f6 !important;
    font-family: 'Inter', 'Noto Sans Thai', system-ui, sans-serif !important;
  }}

  header[data-testid="stHeader"] {{ background: transparent !important; }}
  .block-container {{ max-width: 780px !important; padding-top: 2rem !important; padding-bottom: 4rem !important; }}

  .studio-greeting {{
    text-align: center;
    margin: 12px 0 26px;
  }}
  .studio-greeting h1 {{
    font-size: clamp(26px, 4vw, 36px);
    font-weight: 500;
    color: #f8fafc;
    margin-bottom: 4px;
    letter-spacing: -0.02em;
  }}
  .studio-lang {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.12em;
    color: #9ca3af;
  }}

  .quota-card {{
    background: rgba(20, 21, 26, 0.92);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 14px;
    padding: 10px 14px;
    margin-bottom: 14px;
  }}
  .quota-bar-bg {{
    width: 100%;
    height: 6px;
    background: rgba(255,255,255,0.08);
    border-radius: 999px;
    overflow: hidden;
    margin-top: 6px;
  }}
  .quota-bar-fill {{
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, {theme['accent']}, {theme['bright']});
  }}

  .mode-card {{
    background: rgba(20, 21, 26, 0.90);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 18px;
    padding: 16px 20px;
    margin-bottom: 12px;
  }}
  .level-badge {{
    display: inline-block;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11.5px;
    font-weight: 600;
    color: {theme['bright']};
    border: 1px solid {theme['accent']};
    background: rgba(255,255,255,0.04);
    border-radius: 999px;
    padding: 3px 11px;
  }}
  .stButton > button {{
    border-radius: 999px !important;
    border: 1px solid rgba(255,255,255,0.16) !important;
    background: rgba(24, 25, 32, 0.92) !important;
    color: #f3f4f6 !important;
    font-weight: 500 !important;
    padding: 0.55rem 1.2rem !important;
    transition: all 0.18s ease !important;
  }}
  .stButton > button:hover {{
    border-color: {theme['accent']} !important;
    background: rgba(34, 36, 46, 0.96) !important;
  }}
  .stButton > button[kind="primary"] {{
    border-color: {theme['accent']} !important;
    background: {theme['accent']}33 !important;
    color: #ffffff !important;
  }}
  .q-box {{
    background: rgba(20, 21, 26, 0.94);
    border: 1px solid rgba(255,255,255,0.13);
    border-radius: 20px;
    padding: 22px 24px;
    margin-top: 12px;
  }}
</style>
        """,
        unsafe_allow_html=True,
    )


def _render_stars(n: int) -> str:
    k = max(1, min(5, int(n or 3)))
    return "★" * k + "☆" * (5 - k)


def main() -> None:
    st.set_page_config(
        page_title="A-Level Math 1 — AI Exam Studio",
        page_icon="📐",
        layout="centered",
    )
    _sync_streamlit_secrets()

    if "difficulty_level" not in st.session_state:
        st.session_state.difficulty_level = 1
    if "greeting" not in st.session_state:
        st.session_state.greeting = random.choice(GREETINGS)
    if "last_result" not in st.session_state:
        st.session_state.last_result = None
    if "checked_single" not in st.session_state:
        st.session_state.checked_single = None

    level = int(st.session_state.difficulty_level)
    theme = LEVEL_THEMES[level]
    _inject_studio_css(level)

    # Top bar: Model Switcher + API Keys Popover + Live Quota HUD
    providers = list_provider_status()
    ready = [p for p in providers if p["configured"]]
    model_options: list[tuple[str, str, str]] = []
    for p in ready:
        for m in p["models"]:
            model_options.append((f"{p['label']} — {m}", p["id"], m))

    col_model, col_keys = st.columns([3.2, 1.0])
    with col_model:
        if model_options:
            labels = [x[0] for x in model_options]
            sel_idx = st.selectbox(
                "เลือกโมเดล AI",
                range(len(labels)),
                format_func=lambda i: labels[i],
                label_visibility="collapsed",
                key="model_selector_idx",
            )
            selected_provider, selected_model = model_options[sel_idx][1], model_options[sel_idx][2]
        else:
            selected_provider, selected_model = "", ""
            st.warning("ยังไม่ได้ตั้งค่า API Key — กดปุ่ม 'API Keys' ด้านขวาเพื่อเชื่อมต่อ")

    with col_keys:
        with st.popover("🔑 API Keys", use_container_width=True):
            st.caption("ตั้งค่า API Key สำหรับเซสชันนี้ (ไม่บันทึกลงโค้ด)")
            for p in providers:
                val = st.text_input(
                    f"{p['label']} ({p['env_var']})",
                    type="default" if p["id"] == "ollama" else "password",
                    placeholder="http://localhost:11434" if p["id"] == "ollama" else "วาง API Key...",
                    key=f"input_key_{p['id']}",
                )
                if st.button(f"บันทึก {p['label']}", key=f"save_key_{p['id']}", use_container_width=True):
                    set_runtime_api_key(p["id"], val)
                    st.success(f"บันทึก {p['label']} แล้ว")
                    st.rerun()

    # Real-Time Quota & Activity HUD
    if selected_provider and selected_model:
        q_stat = get_quota_status(selected_provider, selected_model)
        pct = max(0, min(100, int(q_stat.get("pct", 100))))
        bar_color = (
            "#ef4444"
            if q_stat["status"] in ("exhausted_rpd", "limited_rpm")
            else "#f59e0b"
            if q_stat["status"] == "low"
            else theme["accent"]
        )
        right_txt = (
            "Max ∞"
            if q_stat.get("unlimited")
            else f"{q_stat.get('rpd_remaining', 0)}/{q_stat.get('rpd_limit', 0)} วันนี้ • RPM {q_stat.get('rpm_used', 0)}/{q_stat.get('rpm_limit', 0)}"
        )
        act = q_stat.get("activity") or {}
        st.markdown(
            f"""
<div class="quota-card">
  <div style="display:flex; justify-content:space-between; align-items:center; font-size:12.5px;">
    <span><strong>{selected_provider.upper()}</strong> • <code>{selected_model}</code></span>
    <span style="font-family:'JetBrains Mono',monospace; color:#9ca3af;">{right_txt}</span>
  </div>
  <div class="quota-bar-bg">
    <div class="quota-bar-fill" style="width:{pct}%; background:{bar_color};"></div>
  </div>
  <div style="font-size:11.5px; color:#9ca3af; margin-top:6px;">
    สถานะ: <span style="color:{theme['bright']};">{act.get('text', 'พร้อมใช้งาน')}</span>
  </div>
</div>
            """,
            unsafe_allow_html=True,
        )

    # Greeting Header
    lang_code, greet_text = st.session_state.greeting
    st.markdown(
        f"""
<div class="studio-greeting">
  <h1>{greet_text}</h1>
  <div class="studio-lang">{lang_code} • PREDICT A-LEVEL MATH 1 (CODE 61)</div>
</div>
        """,
        unsafe_allow_html=True,
    )

    # Difficulty Level Selector (Level 1 Olive / Level 2 Purple / Level 3 Crimson)
    st.markdown(
        f'<div style="text-align:center; margin-bottom:10px;"><span class="level-badge">{theme["name"]}</span></div>',
        unsafe_allow_html=True,
    )
    lv_cols = st.columns(3)
    for idx, (lv_num, lbl) in enumerate(
        [(1, "LEVEL 1 • A-Level"), (2, "LEVEL 2 • ยาก +50%"), (3, "LEVEL 3 • โหด +125%")]
    ):
        with lv_cols[idx]:
            if st.button(
                lbl,
                key=f"lv_btn_{lv_num}",
                type="primary" if level == lv_num else "secondary",
                use_container_width=True,
            ):
                st.session_state.difficulty_level = lv_num
                st.rerun()
    st.caption(f"{theme['title']} — {theme['desc']}")

    st.divider()

    # 3 Mode Launch Buttons
    m_cols = st.columns(3)
    clicked_mode = None
    with m_cols[0]:
        if st.button("QUESTION\n1 ข้อ • Interactive", use_container_width=True, key="btn_q"):
            clicked_mode = "question"
    with m_cols[1]:
        if st.button("MINI-TEST\n15 ข้อ • คละบท → PDF", use_container_width=True, key="btn_mini"):
            clicked_mode = "mini_test"
    with m_cols[2]:
        if st.button("MOCK-TEST\n30 ข้อ • A-Level 70 → PDF", type="primary", use_container_width=True, key="btn_mock"):
            clicked_mode = "mock_test"

    # Run Generation Pipeline
    if clicked_mode:
        if not selected_provider or not selected_model:
            st.error("กรุณาใส่ API Key ที่ปุ่ม 'API Keys' ด้านบนก่อนเริ่มสร้างข้อสอบครับ")
        else:
            st.session_state.checked_single = None
            prog_bar = st.progress(0.05, text=f"เชื่อมต่อ {selected_provider} ({selected_model}) • {theme['name']}...")
            try:
                probs, cross_pairs, traps, historical_stems = _load_forecast_context(2570)
                slots = build_slots_for_mode(
                    mode=clicked_mode,
                    subskill_probs=probs,
                    cross_topic_pairs=cross_pairs,
                )
                job_id = uuid.uuid4().hex[:12]
                out_dir = JOBS_DIR / job_id

                def on_progress(done: int, total: int, slot) -> None:
                    frac = max(0.08, min(0.95, done / max(1, total)))
                    prog_bar.progress(
                        frac,
                        text=f"สร้าง+ตรวจ SymPy ข้อ {done}/{total} • {slot.chapter_id} ({slot.sub_skill_id})",
                    )

                items = generate_mock_exam(
                    slots=slots,
                    trap_bank=traps,
                    historical_stems=historical_stems,
                    output_json=out_dir / "exam.json",
                    output_md=out_dir / "exam.md",
                    provider=selected_provider,
                    model_name=selected_model,
                    on_progress=on_progress,
                    use_pool=False,
                    difficulty_level=level,
                )

                now = datetime.now()
                be_yy = (now.year + 543) % 100
                stamp = f"{now:%H.%M-%d-%m}-{be_yy:02d}"
                res_payload: dict = {
                    "mode": clicked_mode,
                    "difficulty_level": level,
                    "items": items,
                    "stamp": stamp,
                    "exam_pdf_bytes": None,
                    "solutions_pdf_bytes": None,
                    "exam_html": None,
                    "solutions_html": None,
                    "pdf_warning": None,
                }

                if clicked_mode in ("mini_test", "mock_test"):
                    prog_bar.progress(0.96, text="กำลังจัดหน้า A4 PDF มาตรฐาน A-Level รหัสวิชา 61...")
                    try:
                        bundle = render_exam_bundle(
                            items=items,
                            mode=clicked_mode,
                            target_year_be=2570,
                            out_dir=out_dir,
                        )
                        res_payload["exam_pdf_bytes"] = bundle["exam_pdf"].read_bytes()
                        res_payload["solutions_pdf_bytes"] = bundle["solutions_pdf"].read_bytes()
                        res_payload["exam_html"] = bundle["exam_html"].read_text(encoding="utf-8")
                        res_payload["solutions_html"] = bundle["solutions_html"].read_text(encoding="utf-8")
                    except Exception as pdf_exc:
                        from src.pdf_renderer import render_exam_html, render_solutions_html

                        res_payload["exam_html"] = render_exam_html(items, mode=clicked_mode, target_year_be=2570)
                        res_payload["solutions_html"] = render_solutions_html(items, mode=clicked_mode, target_year_be=2570)
                        res_payload["pdf_warning"] = f"ไม่พบ Chromium สำหรับแปลง PDF ({pdf_exc}) — สามารถดูและสั่งพิมพ์จากแท็บ HTML Preview ได้ทันที"

                prog_bar.progress(1.0, text="สร้างและตรวจ SymPy ครบ 100% เรียบร้อยแล้ว!")
                st.session_state.last_result = res_payload
                st.rerun()
            except Exception as exc:
                prog_bar.empty()
                st.error(_format_user_friendly_error(exc, selected_provider, selected_model))

    # Render Result
    res = st.session_state.last_result
    if not res:
        return

    res_lv = int(res.get("difficulty_level", 1))
    res_theme = LEVEL_THEMES.get(res_lv, LEVEL_THEMES[1])

    if res["mode"] == "question" and res["items"]:
        q = res["items"][0]
        st.markdown(
            f'<div class="q-box"><div style="display:flex; justify-content:space-between; margin-bottom:10px;">'
            f'<span><strong>{q.get("chapter_th", q["chapter_id"])}</strong> • {"ปรนัย 5 ตัวเลือก" if q["question_format"]=="mcq_5" else "อัตนัยเติมคำ (Part 2)"}</span>'
            f'<span class="level-badge">{res_theme["name"]} • {_render_stars(q.get("difficulty_stars", 3))}</span>'
            f'</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(_auto_wrap_bare_latex(q["stem_latex"]))

        if q["question_format"] == "mcq_5":
            choices = [_auto_wrap_bare_latex(c, is_choice=True) for c in q.get("choices_latex", [])]
            user_choice = st.radio(
                "เลือกคำตอบที่ถูกต้อง:",
                options=list(range(1, len(choices) + 1)),
                format_func=lambda idx: f"{idx}.  {choices[idx - 1]}",
                index=None,
                key="sq_radio_choice",
            )
        else:
            user_choice = st.text_input("พิมพ์คำตอบตัวเลข (0 – 9999.99):", key="sq_num_input")

        act_c1, act_c2 = st.columns(2)
        with act_c1:
            if st.button("ตรวจคำตอบ", type="primary", use_container_width=True):
                if q["question_format"] == "mcq_5":
                    if user_choice is None:
                        st.warning("กรุณาเลือกตัวเลือก 1–5 ก่อนกดตรวจคำตอบ")
                    else:
                        ok = str(user_choice) == str(q["answer"])
                        st.session_state.checked_single = ("ok" if ok else "bad", f"ตัวเลือกที่ {q['answer']}")
                else:
                    raw = str(user_choice or "").strip().replace(",", "")
                    if not raw:
                        st.warning("กรุณาพิมพ์คำตอบตัวเลขก่อนกดตรวจ")
                    else:
                        try:
                            ok = abs(float(raw) - float(str(q["answer"]).replace(",", ""))) <= 1e-3
                        except ValueError:
                            ok = False
                        st.session_state.checked_single = ("ok" if ok else "bad", str(q["answer"]))
        with act_c2:
            if st.button("ดูเฉลยเลย", use_container_width=True):
                lbl = f"ตัวเลือกที่ {q['answer']}" if q["question_format"] == "mcq_5" else str(q["answer"])
                st.session_state.checked_single = ("info", lbl)

        if st.session_state.checked_single:
            verdict, ans_lbl = st.session_state.checked_single
            if verdict == "ok":
                st.success(f"ถูกต้อง! คำตอบคือ {ans_lbl}")
            elif verdict == "bad":
                st.error(f"ยังไม่ถูก — คำตอบที่ถูกคือ {ans_lbl}")
            else:
                st.info(f"เฉลย: {ans_lbl}")
            st.markdown(f"**วิธีทำ:** {_auto_wrap_bare_latex(q.get('solution_steps_th', '-'))}")
            st.caption(f"จุดหลอกที่ต้องระวัง: {q.get('key_trap', '-')} (SymPy verified: {q.get('sympy_computed_answer')})")
        return

    # MINI-TEST / MOCK-TEST Result Panel
    st.markdown(
        f'<div style="display:flex; justify-content:space-between; align-items:center; margin:14px 0 8px;">'
        f'<strong>{res["mode"].upper().replace("_", "-")} • {len(res["items"])} ข้อ (SymPy-Verified 100%)</strong>'
        f'<span class="level-badge">{res_theme["name"]}</span></div>',
        unsafe_allow_html=True,
    )

    if res.get("pdf_warning"):
        st.warning(res["pdf_warning"])

    dl_c1, dl_c2 = st.columns(2)
    stamp = res["stamp"]
    if res.get("exam_pdf_bytes"):
        with dl_c1:
            st.download_button(
                "📄 ดาวน์โหลดตัวข้อสอบ (Exam PDF)",
                data=res["exam_pdf_bytes"],
                file_name=f"ALevel61_{res['mode']}_{stamp}_exam.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True,
            )
    if res.get("solutions_pdf_bytes"):
        with dl_c2:
            st.download_button(
                "✅ ดาวน์โหลดเฉลยละเอียด (Solutions PDF)",
                data=res["solutions_pdf_bytes"],
                file_name=f"ALevel61_{res['mode']}_{stamp}_solutions.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

    tab_sum, tab_exam, tab_sol = st.tabs(["สรุปรายข้อ", "ตัวอย่างตัวข้อสอบ", "ตัวอย่างเฉลยละเอียด"])
    with tab_sum:
        for q in res["items"]:
            fmt_th = "ปรนัย" if q["question_format"] == "mcq_5" else "อัตนัย Part 2"
            st.markdown(
                f"- **ข้อ {q['slot_number']}** • {q.get('chapter_th', q['chapter_id'])} ({fmt_th}) — `{_render_stars(q.get('difficulty_stars', 3))}`"
            )
    with tab_exam:
        if res.get("exam_html"):
            components.html(res["exam_html"], height=680, scrolling=True)
    with tab_sol:
        if res.get("solutions_html"):
            components.html(res["solutions_html"], height=680, scrolling=True)


if __name__ == "__main__":
    main()
