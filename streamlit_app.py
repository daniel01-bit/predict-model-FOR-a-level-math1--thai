"""Streamlit Cloud edition of Predict A-Level Math 1 — matching web/index.html pixel-for-pixel.

Layout & Flow parity with web/index.html:
- Hidden Streamlit chrome (#MainMenu, header, footer) + true-black background + Olive/Purple/Crimson bottom ambient aura
- Centered compact Top Bar (Model selector pill + API Keys popover)
- Pinned Top-Right Real-Time Quota & Live AI Activity HUD
- Pure centered multilingual greeting (swaps to exact spinning π-digit SVG donut while generating)
- Step 1: 3 vertically stacked floating oval pills (QUESTION, MINI-TEST, MOCK-TEST)
- Step 2: Post-mode 3-Level Difficulty Slider (Level 1 Olive, Level 2 Purple, Level 3 Crimson)
- Interactive QUESTION quiz + A4 PDF download & HTML preview for MINI-TEST / MOCK-TEST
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
from src.generator import build_slots_for_mode, generate_mock_exam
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
        "badge": "LEVEL 1 • A-LEVEL",
        "title": "Level 1 — มาตรฐาน A-Level 61 (สสวท.)",
        "desc": "ระดับความยากตรงตามข้อสอบจริง สสวท. (3–4 ดาว) เหมาะสำหรับฝึกจับเวลาและวัดคะแนนจริง",
        "accent": "#84a94d",
        "bright": "#a3c668",
        "aura": "rgba(74, 134, 52, 0.46)",
        "aura_mid": "rgba(38, 72, 28, 0.25)",
    },
    2: {
        "badge": "LEVEL 2 • +50%",
        "title": "Level 2 — ยากขึ้น +50% (บูรณาการหลายขั้นตอน)",
        "desc": "เพิ่มความซับซ้อนของการคำนวณและการประยุกต์ คิดต่อเนื่อง 2–3 ขั้นตอน (4 ดาว)",
        "accent": "#a855f7",
        "bright": "#c084fc",
        "aura": "rgba(139, 92, 246, 0.46)",
        "aura_mid": "rgba(88, 28, 135, 0.25)",
    },
    3: {
        "badge": "LEVEL 3 • +125%",
        "title": "Level 3 — PAT1-Elite โหด +125%",
        "desc": "บูรณาการข้ามบทซ้อนเงื่อนไขลึก 3–4 ขั้นตอน แฝงกับดักโดเมนและเครื่องหมาย (4–5 ดาว)",
        "accent": "#ef4444",
        "bright": "#f87171",
        "aura": "rgba(220, 38, 38, 0.46)",
        "aura_mid": "rgba(127, 29, 29, 0.25)",
    },
}

MODE_LABELS = {
    "question": ("QUESTION", "1 ข้อ • Interactive"),
    "mini_test": ("MINI-TEST", "15 ข้อ"),
    "mock_test": ("MOCK-TEST", "30 ข้อ • A-Level 70"),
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


def _render_stars(n: int) -> str:
    k = max(1, min(5, int(n or 3)))
    return "★" * k + "☆" * (5 - k)


def _inject_original_css(level: int) -> None:
    t = LEVEL_THEMES.get(level, LEVEL_THEMES[1])
    st.markdown(
        f"""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Noto+Sans+Thai:wght@400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

  /* Hide default Streamlit chrome so it looks like our standalone web/index.html */
  #MainMenu, footer, header[data-testid="stHeader"], div[data-testid="stToolbar"], div[data-testid="stDecoration"] {{
    display: none !important;
    visibility: hidden !important;
  }}

  html, body, .stApp {{
    background: #000000 !important;
    color: #f3f4f6 !important;
    font-family: 'Inter', 'Noto Sans Thai', system-ui, sans-serif !important;
  }}

  /* Exact bottom ambient aura matching web/index.html */
  .stApp::before {{
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    background: radial-gradient(
      ellipse 72% 42% at 50% 106%,
      {t['aura']} 0%,
      {t['aura_mid']} 45%,
      rgba(0, 0, 0, 0) 78%
    );
    z-index: 0;
  }}

  .block-container {{
    position: relative;
    z-index: 1;
    max-width: 640px !important;
    padding-top: 1.4rem !important;
    padding-bottom: 4rem !important;
  }}

  /* Top-bar compact pills */
  div[data-testid="stSelectbox"] > div > div {{
    background: rgba(24, 25, 32, 0.90) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 999px !important;
    color: #f3f4f6 !important;
    font-size: 13.5px !important;
    min-height: 38px !important;
  }}

  /* Pinned Top-Right Real-Time Quota HUD (exact match to web/index.html) */
  .quota-hud-fixed {{
    position: fixed;
    top: 18px;
    right: 22px;
    z-index: 999;
    min-width: 245px;
    max-width: 300px;
    background: rgba(20, 21, 26, 0.94);
    backdrop-filter: blur(14px);
    border: 1px solid rgba(255, 255, 255, 0.12);
    border-radius: 16px;
    padding: 11px 14px;
    box-shadow: 0 10px 28px rgba(0, 0, 0, 0.48);
  }}
  .qh-model {{
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 11.5px;
    color: #9ca3af;
    margin-bottom: 5px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .qh-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    flex-shrink: 0;
  }}
  .qh-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 12px;
    color: #f3f4f6;
  }}
  .qh-num {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    color: #9ca3af;
  }}
  .qh-track {{
    width: 100%;
    height: 6px;
    background: rgba(255, 255, 255, 0.09);
    border-radius: 999px;
    overflow: hidden;
    margin: 6px 0;
  }}
  .qh-fill {{
    height: 100%;
    border-radius: 999px;
    transition: width 0.35s ease;
  }}
  .qh-act {{
    font-size: 11px;
    color: {t['bright']};
    border-top: 1px solid rgba(255, 255, 255, 0.07);
    padding-top: 5px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  @media (max-width: 1040px) {{
    .quota-hud-fixed {{
      position: static;
      max-width: 100%;
      margin: 0 auto 14px;
    }}
  }}

  /* Centered Greeting */
  .greeting-wrap {{
    text-align: center;
    margin: 54px 0 38px;
  }}
  .greeting-text {{
    font-size: clamp(26px, 4.2vw, 38px);
    font-weight: 500;
    letter-spacing: -0.02em;
    color: #f8fafc;
    margin-bottom: 8px;
  }}
  .lang-tag {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    letter-spacing: 0.12em;
    color: #9ca3af;
    opacity: 0.72;
  }}

  /* Spinning π-Digit Donut Loader (exact SVG animation from web/index.html) */
  .donut-wrap {{
    position: relative;
    width: 170px;
    height: 170px;
    margin: 26px auto 18px;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .donut-svg {{
    width: 170px;
    height: 170px;
    animation: piSpin 14s linear infinite;
  }}
  @keyframes piSpin {{
    from {{ transform: rotate(0deg); }}
    to {{ transform: rotate(360deg); }}
  }}
  .donut-center {{
    position: absolute;
    font-size: 26px;
    color: {t['bright']};
    font-family: 'JetBrains Mono', serif;
  }}

  /* Floating Stacked Oval Mode Pills — matching web/index.html .mode-pill */
  .mode-stack-wrap .stButton > button {{
    width: 100% !important;
    min-height: 76px !important;
    border-radius: 999px !important;
    background: rgba(20, 21, 26, 0.92) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    color: #f3f4f6 !important;
    text-align: left !important;
    padding: 16px 28px !important;
    margin-bottom: 6px !important;
    transition: all 0.2s ease !important;
    white-space: pre-line !important;
    line-height: 1.45 !important;
    font-size: 14.5px !important;
  }}
  .mode-stack-wrap .stButton > button:hover {{
    background: rgba(30, 32, 42, 0.96) !important;
    border-color: {t['accent']} !important;
    transform: translateY(-1px);
  }}
  .mode-stack-wrap .stButton > button[kind="primary"] {{
    border-color: {t['accent']}99 !important;
    background: rgba(24, 28, 22, 0.94) !important;
  }}

  /* General pill buttons (Difficulty panel, quiz actions, popover) */
  .stButton > button, div[data-testid="stPopover"] > button {{
    border-radius: 999px !important;
    background: rgba(24, 25, 32, 0.90) !important;
    border: 1px solid rgba(255, 255, 255, 0.13) !important;
    color: #f3f4f6 !important;
    font-family: inherit !important;
    font-weight: 500 !important;
    transition: all 0.18s ease !important;
  }}
  .stButton > button:hover, div[data-testid="stPopover"] > button:hover {{
    border-color: {t['accent']} !important;
    background: rgba(34, 36, 46, 0.96) !important;
  }}
  .stButton > button[kind="primary"] {{
    border-color: {t['accent']} !important;
    background: {t['accent']}38 !important;
    color: #ffffff !important;
  }}

  /* Step 2 Difficulty Panel card */
  .diff-card {{
    background: rgba(20, 21, 26, 0.94);
    border: 1px solid {t['accent']}66;
    border-radius: 24px;
    padding: 22px 24px;
    margin-bottom: 14px;
  }}
  .diff-meta-row {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 12px;
  }}
  .diff-chip {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 11.5px;
    color: #9ca3af;
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 999px;
    padding: 3px 10px;
  }}
  .diff-badge {{
    font-family: 'JetBrains Mono', monospace;
    font-size: 11.5px;
    font-weight: 600;
    color: {t['bright']};
    border: 1px solid {t['accent']};
    background: {t['accent']}22;
    border-radius: 999px;
    padding: 3px 11px;
  }}
  .diff-desc {{
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 14px;
    padding: 12px 14px;
    margin-top: 10px;
    font-size: 13px;
    color: #d1d5db;
    line-height: 1.55;
  }}

  /* Quiz & Result Surface */
  .studio-card {{
    background: rgba(20, 21, 26, 0.94);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 22px;
    padding: 20px 24px;
    margin-bottom: 14px;
  }}
</style>
        """,
        unsafe_allow_html=True,
    )


def _render_pi_donut_html(accent: str, bright: str) -> str:
    return f"""
<div class="donut-wrap">
  <svg class="donut-svg" viewBox="0 0 220 220" aria-hidden="true">
    <defs>
      <path id="piPath" d="M 110,110 m -78,0 a 78,78 0 1,1 156,0 a 78,78 0 1,1 -156,0" />
    </defs>
    <circle cx="110" cy="110" r="102" fill="none" stroke="{accent}" stroke-opacity="0.28" stroke-width="1.2" />
    <circle cx="110" cy="110" r="52" fill="none" stroke="{accent}" stroke-opacity="0.22" stroke-width="1" />
    <text fill="{bright}" font-family="JetBrains Mono, monospace" font-size="11.5" letter-spacing="2.2">
      <textPath href="#piPath" startOffset="0%" textLength="480" lengthAdjust="spacing">3.1415926535897932384626433832795028</textPath>
    </text>
  </svg>
  <span class="donut-center">&pi;</span>
</div>
"""


def main() -> None:
    st.set_page_config(
        page_title="A-Level Math 1 — AI Exam Studio",
        page_icon="📐",
        layout="centered",
    )
    _sync_streamlit_secrets()

    # Session state machine matching web/index.html: home | difficulty | result
    if "view" not in st.session_state:
        st.session_state.view = "home"
    if "pending_mode" not in st.session_state:
        st.session_state.pending_mode = None
    if "difficulty_level" not in st.session_state:
        st.session_state.difficulty_level = 1
    if "greeting" not in st.session_state:
        st.session_state.greeting = random.choice(GREETINGS)
    if "last_result" not in st.session_state:
        st.session_state.last_result = None
    if "checked_single" not in st.session_state:
        st.session_state.checked_single = None

    level = int(st.session_state.difficulty_level) if st.session_state.view != "home" else 1
    theme = LEVEL_THEMES[level]
    _inject_original_css(level)

    # Top Bar: Model Selector Pill + API Keys Popover
    providers = list_provider_status()
    ready = [p for p in providers if p["configured"]]
    model_options: list[tuple[str, str, str]] = []
    for p in ready:
        for m in p["models"]:
            model_options.append((f"{p['label']} — {m}", p["id"], m))

    top_l, top_r = st.columns([3.2, 1.05])
    with top_l:
        if model_options:
            labels = [x[0] for x in model_options]
            sel_idx = st.selectbox(
                "โมเดล AI",
                range(len(labels)),
                format_func=lambda i: labels[i],
                label_visibility="collapsed",
                key="model_selector_idx",
            )
            selected_provider, selected_model = model_options[sel_idx][1], model_options[sel_idx][2]
        else:
            selected_provider, selected_model = "", ""
            st.warning("ยังไม่ได้เชื่อมต่อ API Key — กดปุ่ม 'API Keys' ด้านขวา")

    with top_r:
        with st.popover("API Keys", use_container_width=True):
            st.caption("ตั้งค่า API Key (เก็บในเซสชันนี้เท่านั้น)")
            for p in providers:
                val = st.text_input(
                    f"{p['label']} ({p['env_var']})",
                    type="default" if p["id"] == "ollama" else "password",
                    placeholder="http://localhost:11434" if p["id"] == "ollama" else "วาง API Key ที่นี่...",
                    key=f"input_key_{p['id']}",
                )
                if st.button(f"บันทึก {p['label']}", key=f"save_key_{p['id']}", use_container_width=True):
                    set_runtime_api_key(p["id"], val)
                    st.success(f"บันทึก {p['label']} แล้ว")
                    st.rerun()

    # Pinned Top-Right Real-Time Quota HUD
    if selected_provider and selected_model:
        q_stat = get_quota_status(selected_provider, selected_model)
        pct = max(0, min(100, int(q_stat.get("pct", 100))))
        dot_color = (
            "#f87171"
            if q_stat["status"] in ("exhausted_rpd", "limited_rpm")
            else "#fbbf24"
            if q_stat["status"] == "low"
            else "#34d399"
        )
        bar_grad = (
            "linear-gradient(90deg, #ef4444, #f87171)"
            if q_stat["status"] in ("exhausted_rpd", "limited_rpm")
            else "linear-gradient(90deg, #f59e0b, #fbbf24)"
            if q_stat["status"] == "low"
            else f"linear-gradient(90deg, {theme['accent']}, {theme['bright']})"
        )
        left_txt = (
            "ฟรีไม่จำกัด"
            if q_stat.get("unlimited")
            else f"เหลือ {q_stat.get('rpd_remaining', 0)}/{q_stat.get('rpd_limit', 0)}"
        )
        right_txt = (
            "Max ∞"
            if q_stat.get("unlimited")
            else f"RPM {q_stat.get('rpm_used', 0)}/{q_stat.get('rpm_limit', 0)}"
        )
        act_txt = (q_stat.get("activity") or {}).get("text", "พร้อมใช้งาน")
        st.markdown(
            f"""
<div class="quota-hud-fixed">
  <div class="qh-model">
    <span class="qh-dot" style="background:{dot_color};"></span>
    <span>{selected_provider.capitalize()}</span>
    <span style="opacity:0.4;">•</span>
    <strong style="color:#f3f4f6; font-family:'JetBrains Mono',monospace;">{selected_model}</strong>
  </div>
  <div class="qh-row">
    <span>{left_txt}</span>
    <span class="qh-num">{right_txt}</span>
  </div>
  <div class="qh-track"><div class="qh-fill" style="width:{pct}%; background:{bar_grad};"></div></div>
  <div class="qh-act">{act_txt}</div>
</div>
            """,
            unsafe_allow_html=True,
        )

    def _run_generation(mode: str, chosen_level: int) -> None:
        if not selected_provider or not selected_model:
            st.error("กรุณาใส่ API Key ที่ปุ่ม 'API Keys' ด้านบนก่อนเริ่มสร้างข้อสอบครับ")
            return
        st.session_state.checked_single = None
        t_run = LEVEL_THEMES[chosen_level]
        donut_slot = st.empty()
        donut_slot.markdown(_render_pi_donut_html(t_run["accent"], t_run["bright"]), unsafe_allow_html=True)
        prog_bar = st.progress(0.06, text=f"เชื่อมต่อ {selected_provider} ({selected_model}) • {t_run['badge']}...")
        try:
            probs, cross_pairs, traps, historical_stems = _load_forecast_context(2570)
            slots = build_slots_for_mode(
                mode=mode,
                subskill_probs=probs,
                cross_topic_pairs=cross_pairs,
            )
            job_id = uuid.uuid4().hex[:12]
            out_dir = JOBS_DIR / job_id

            def on_progress(done: int, total: int, slot) -> None:
                frac = max(0.08, min(0.95, done / max(1, total)))
                prog_bar.progress(
                    frac,
                    text=f"ข้อ {done}/{total} • {slot.chapter_id} ({slot.sub_skill_id})",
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
                difficulty_level=chosen_level,
            )

            now = datetime.now()
            be_yy = (now.year + 543) % 100
            stamp = f"{now:%H.%M-%d-%m}-{be_yy:02d}"
            payload: dict = {
                "mode": mode,
                "difficulty_level": chosen_level,
                "items": items,
                "stamp": stamp,
                "exam_pdf_bytes": None,
                "solutions_pdf_bytes": None,
                "exam_html": None,
                "solutions_html": None,
                "pdf_warning": None,
            }

            if mode in ("mini_test", "mock_test"):
                prog_bar.progress(0.96, text="กำลังจัดหน้า PDF มาตรฐาน A-Level รหัสวิชา 61...")
                try:
                    bundle = render_exam_bundle(
                        items=items,
                        mode=mode,
                        target_year_be=2570,
                        out_dir=out_dir,
                        difficulty_level=chosen_level,
                    )
                    payload["exam_pdf_bytes"] = bundle["exam_pdf"].read_bytes()
                    payload["solutions_pdf_bytes"] = bundle["solutions_pdf"].read_bytes()
                    payload["exam_html"] = bundle["exam_html"].read_text(encoding="utf-8")
                    payload["solutions_html"] = bundle["solutions_html"].read_text(encoding="utf-8")
                except Exception as pdf_exc:
                    from src.pdf_renderer import render_exam_html, render_solutions_html

                    payload["exam_html"] = render_exam_html(items, mode=mode, target_year_be=2570, difficulty_level=chosen_level)
                    payload["solutions_html"] = render_solutions_html(items, mode=mode, target_year_be=2570, difficulty_level=chosen_level)
                    payload["pdf_warning"] = f"ใช้โหมด HTML Preview ชั่วคราว ({pdf_exc})"

            donut_slot.empty()
            prog_bar.empty()
            st.session_state.last_result = payload
            st.session_state.view = "result"
            st.rerun()
        except Exception as exc:
            donut_slot.empty()
            prog_bar.empty()
            st.error(_format_user_friendly_error(exc, selected_provider, selected_model))

    # ================= VIEW 1: HOME (Exact 3 Stacked Floating Oval Pills) =================
    if st.session_state.view == "home":
        lang_code, greet_text = st.session_state.greeting
        st.markdown(
            f"""
<div class="greeting-wrap">
  <div class="greeting-text">{greet_text}</div>
  <div class="lang-tag">{lang_code}</div>
</div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown('<div class="mode-stack-wrap">', unsafe_allow_html=True)
        if st.button(
            "QUESTION   •   1 ข้อ Interactive\nสุ่มโจทย์ 1 ข้อ ทำและตรวจคำตอบบนหน้าเว็บทันที",
            key="pill_question",
            use_container_width=True,
        ):
            st.session_state.pending_mode = "question"
            st.session_state.view = "difficulty"
            st.rerun()

        if st.button(
            "MINI-TEST   •   15 ข้อ\nแบบทดสอบ 15 ข้อ สุ่มกระจายให้หลากหลายบทที่สุด",
            key="pill_mini",
            use_container_width=True,
        ):
            st.session_state.pending_mode = "mini_test"
            st.session_state.view = "difficulty"
            st.rerun()

        if st.button(
            "MOCK-TEST   •   30 ข้อ A-Level 70\nข้อสอบจำลอง A-Level 70 จริงจากโมเดลทำนาย (Blueprint ครบ 30 ข้อ)",
            key="pill_mock",
            type="primary",
            use_container_width=True,
        ):
            st.session_state.pending_mode = "mock_test"
            st.session_state.view = "difficulty"
            st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)
        return

    # ================= VIEW 2: STEP 2 DIFFICULTY SLIDER (Olive / Purple / Crimson) =================
    if st.session_state.view == "difficulty":
        mode = st.session_state.pending_mode or "mock_test"
        mode_title, mode_badge = MODE_LABELS[mode]
        st.markdown(
            f"""
<div class="greeting-wrap" style="margin:26px 0 22px;">
  <div class="greeting-text" style="font-size:clamp(22px,3.6vw,30px);">เลือกระดับความยากที่ต้องการท้าทาย</div>
  <div class="lang-tag">{theme['badge']}</div>
</div>
<div class="diff-card">
  <div class="diff-meta-row">
    <span class="diff-chip">{mode_title} • {mode_badge}</span>
    <span class="diff-badge">{theme['badge']}</span>
  </div>
  <div class="diff-desc">
    <strong style="color:#f8fafc;">{theme['title']}</strong><br/>{theme['desc']}
  </div>
</div>
            """,
            unsafe_allow_html=True,
        )

        new_lv = st.select_slider(
            "ระดับความยาก",
            options=[1, 2, 3],
            value=level,
            format_func=lambda x: {1: "LEVEL 1 • A-Level จริง", 2: "LEVEL 2 • ยาก +50%", 3: "LEVEL 3 • โหด +125%"}[x],
            label_visibility="collapsed",
        )
        if new_lv != level:
            st.session_state.difficulty_level = new_lv
            st.rerun()

        b1, b2 = st.columns([1, 2])
        with b1:
            if st.button("ย้อนกลับ", use_container_width=True):
                st.session_state.view = "home"
                st.session_state.difficulty_level = 1
                st.rerun()
        with b2:
            if st.button("เริ่มสร้างข้อสอบ", type="primary", use_container_width=True):
                _run_generation(mode, new_lv)
        return

    # ================= VIEW 3: RESULT (Interactive QUESTION or PDF Panel) =================
    res = st.session_state.last_result
    if not res:
        st.session_state.view = "home"
        st.rerun()

    res_lv = int(res.get("difficulty_level", 1))
    res_theme = LEVEL_THEMES.get(res_lv, LEVEL_THEMES[1])

    if res["mode"] == "question" and res["items"]:
        q = res["items"][0]
        st.markdown(
            f"""
<div class="studio-card">
  <div class="diff-meta-row" style="margin-bottom:0;">
    <span><strong>{q.get('chapter_th', q['chapter_id'])}</strong> • {"ปรนัย 5 ตัวเลือก" if q['question_format']=='mcq_5' else "เติมคำตอบตัวเลข (Part 2)"}</span>
    <span class="diff-badge">{res_theme['badge']} • {_render_stars(q.get('difficulty_stars', 3))}</span>
  </div>
</div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(_auto_wrap_bare_latex(q["stem_latex"]))

        if q["question_format"] == "mcq_5":
            choices = [_auto_wrap_bare_latex(c, is_choice=True) for c in q.get("choices_latex", [])]
            user_choice = st.radio(
                "เลือกคำตอบ:",
                options=list(range(1, len(choices) + 1)),
                format_func=lambda idx: f"{idx}.  {choices[idx - 1]}",
                index=None,
                key="sq_radio_choice",
            )
        else:
            user_choice = st.text_input("พิมพ์คำตอบตัวเลข (0 – 9999.99):", key="sq_num_input")

        c1, c2, c3, c4 = st.columns([1.4, 1.2, 1.2, 1.1])
        with c1:
            if st.button("ตรวจคำตอบ", type="primary", use_container_width=True):
                if q["question_format"] == "mcq_5":
                    if user_choice is None:
                        st.warning("กรุณาเลือกตัวเลือก 1–5 ก่อน")
                    else:
                        ok = str(user_choice) == str(q["answer"])
                        st.session_state.checked_single = ("ok" if ok else "bad", f"ตัวเลือกที่ {q['answer']}")
                else:
                    raw = str(user_choice or "").strip().replace(",", "")
                    if not raw:
                        st.warning("กรุณาพิมพ์คำตอบตัวเลขก่อน")
                    else:
                        try:
                            ok = abs(float(raw) - float(str(q["answer"]).replace(",", ""))) <= 1e-3
                        except ValueError:
                            ok = False
                        st.session_state.checked_single = ("ok" if ok else "bad", str(q["answer"]))
        with c2:
            if st.button("ดูเฉลยเลย", use_container_width=True):
                lbl = f"ตัวเลือกที่ {q['answer']}" if q["question_format"] == "mcq_5" else str(q["answer"])
                st.session_state.checked_single = ("info", lbl)
        with c3:
            if st.button("สุ่มข้อถัดไป", use_container_width=True):
                _run_generation("question", res_lv)
        with c4:
            if st.button("หน้าหลัก", use_container_width=True):
                st.session_state.view = "home"
                st.session_state.difficulty_level = 1
                st.rerun()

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
        f"""
<div class="studio-card">
  <div class="diff-meta-row" style="margin-bottom:0;">
    <strong>{res['mode'].upper().replace('_', '-')} • {len(res['items'])} ข้อ (SymPy-Verified 100%)</strong>
    <span class="diff-badge">{res_theme['badge']}</span>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )
    if res.get("pdf_warning"):
        st.warning(res["pdf_warning"])

    stamp = res["stamp"]
    d1, d2 = st.columns(2)
    if res.get("exam_pdf_bytes"):
        with d1:
            st.download_button(
                "ตัวข้อสอบ (Exam Paper PDF)",
                data=res["exam_pdf_bytes"],
                file_name=f"ALevel61_{res['mode']}_{stamp}_exam.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True,
            )
    if res.get("solutions_pdf_bytes"):
        with d2:
            st.download_button(
                "เฉลยละเอียด (Answer Key PDF)",
                data=res["solutions_pdf_bytes"],
                file_name=f"ALevel61_{res['mode']}_{stamp}_solutions.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

    t1, t2, t3 = st.tabs(["สรุปรายข้อ", "Preview ตัวข้อสอบ", "Preview เฉลยละเอียด"])
    with t1:
        for q in res["items"]:
            fmt_th = "ปรนัย" if q["question_format"] == "mcq_5" else "เติมคำ Part 2"
            st.markdown(f"- **ข้อ {q['slot_number']}** • {q.get('chapter_th', q['chapter_id'])} ({fmt_th}) — `{_render_stars(q.get('difficulty_stars', 3))}`")
    with t2:
        if res.get("exam_html"):
            components.html(res["exam_html"], height=680, scrolling=True)
    with t3:
        if res.get("solutions_html"):
            components.html(res["solutions_html"], height=680, scrolling=True)

    if st.button("สร้างข้อสอบชุดใหม่", use_container_width=True):
        st.session_state.view = "home"
        st.session_state.difficulty_level = 1
        st.rerun()


if __name__ == "__main__":
    main()
