"""Streamlit Cloud edition of Predict A-Level Math 1.

Layout & flow:
- Hidden Streamlit chrome (#MainMenu, header, footer) + true-black background + Olive/Purple/Crimson bottom ambient aura
- Home page in home_page.py: rotating multilingual greeting, mode pills that open in place to pick a level
  (1 Olive, 2 Purple, 3 Crimson), a warm-up question, exams of this session, forecast teaser
- Other views: centered compact Top Bar (Model selector pill + API Keys popover) + pinned Quota & AI Activity HUD
- While generating: spinning π-digit SVG donut + one answer bubble filled per finished question
- Interactive QUESTION quiz + A4 PDF download & HTML preview for MINI-TEST / MOCK-TEST
"""

from __future__ import annotations

import html
import os
import random
import re
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st

import home_page as hp
from exam_page import exam_status, exam_title, render_exam_room, render_report, start_attempt
from src import exam_session as es
from src import run_log
from src.backtest import load_forecast_questions
from src.generator import build_slots_for_mode, generate_mock_exam
from src.llm_router import (
    PROVIDER_CATALOG,
    get_quota_status,
    list_provider_status,
    scoped_api_keys,
    set_ai_activity,
)
from src.frequency_forecaster import (
    build_trap_bank,
    compute_cross_topic_pairs,
    predict_subskill_distribution,
)
from src.pdf_renderer import (
    THAI_TZ,
    _auto_wrap_bare_latex,
    render_exam_bundle,
    render_exam_html,
    render_solutions_html,
)
from src.ratings import get_rating_summary, record_rating
from src.schema import load_syllabus
from src.server import _format_user_friendly_error


PROJECT_ROOT = Path(__file__).resolve().parent
PARSED_DIR = PROJECT_ROOT / "data" / "parsed"
JOBS_DIR = PROJECT_ROOT / "data" / "reports" / "jobs"

LEVEL_THEMES = {
    1: {
        "badge": "LEVEL 1 • A-LEVEL",
        "title": "Level 1 — เท่าข้อสอบจริง A-Level คณิต 1 (รหัสวิชา 61)",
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

PI_DIGITS = (
    "3.14159265358979323846264338327950288419716939937510"
    "58209749445923078164062862089986280348253421170679"
    "82148086513282306647093844609550582231725359408128"
    "48111745028410270193852110555964462294895493038196"
)


def _sync_streamlit_secrets() -> None:
    """Expose the app owner's Streamlit secrets as environment variables (owner-level fallback).

    Never writes to the router's process-wide RUNTIME_API_KEYS.
    """
    try:
        for pid, spec in PROVIDER_CATALOG.items():
            env_var = spec["env_var"]
            if pid == "ollama":
                continue
            if env_var in st.secrets and str(st.secrets[env_var]).strip():
                os.environ.setdefault(env_var, str(st.secrets[env_var]).strip())
    except Exception:
        pass
    try:
        backup_vars = [f"{kind}_GITHUB_{name}" for kind in ("RATINGS", "REPORTS") for name in ("TOKEN", "REPO", "BRANCH", "PATH")]
        for env_var in (*backup_vars, "DASHBOARD_ADMIN_PASSWORD"):
            if env_var in st.secrets and str(st.secrets[env_var]).strip():
                os.environ.setdefault(env_var, str(st.secrets[env_var]).strip())
    except Exception:
        pass


@st.cache_resource(show_spinner=False)
def _restore_ratings_backup_once() -> int:
    """Pull star ratings and problem reports saved on GitHub back after a restart (once per process)."""
    import importlib

    from src import ratings_sync
    from src.problem_reports import DEFAULT_REPORTS_PATH
    from src.ratings import DEFAULT_RATINGS_PATH

    # Streamlit Cloud hot-reloads streamlit_app.py inside the same Python process without
    # reloading already-imported submodules; refresh ratings_sync if stale in sys.modules.
    if not hasattr(ratings_sync, "REPORTS") or not hasattr(ratings_sync, "push_report_async"):
        ratings_sync = importlib.reload(ratings_sync)

    try:
        added = ratings_sync.restore_into(DEFAULT_RATINGS_PATH)
        added += ratings_sync.restore_into(
            DEFAULT_REPORTS_PATH, kind=ratings_sync.REPORTS, id_field="report_id"
        )
        return added
    except Exception:
        return 0


def _ollama_enabled() -> bool:
    """Ollama runs LLM-written code fetched from an arbitrary URL; allow it only on a private, local run.

    Off unless the operator sets ENABLE_OLLAMA=1 in the environment (not in Streamlit secrets,
    so it cannot be switched on by accident on Streamlit Community Cloud).
    """
    return os.getenv("ENABLE_OLLAMA", "").strip() == "1"


def _session_api_keys() -> dict[str, str]:
    """API keys typed by THIS browser session only (st.session_state is per session)."""
    if "user_api_keys" not in st.session_state:
        st.session_state.user_api_keys = {}
    return st.session_state.user_api_keys


@st.cache_resource(show_spinner=False)
def _load_forecast_context(target_year_be: int = 2570):
    parsed_paths = sorted(PARSED_DIR.glob("*.jsonl"))
    questions, with_text = load_forecast_questions(parsed_paths)
    probs = predict_subskill_distribution(
        questions, target_year_be=target_year_be, mode="model_c_full_3tier"
    )
    cross_pairs = compute_cross_topic_pairs(questions, target_year_be=target_year_be)
    traps = build_trap_bank(with_text, target_year_be=target_year_be)
    historical_stems = [q.stem_latex for q in with_text]
    return probs, cross_pairs, traps, historical_stems


_KEY_PATTERNS = (
    re.compile(r"AIza[0-9A-Za-z_\-]{20,}"),
    re.compile(r"sk-[0-9A-Za-z_\-]{16,}"),
    re.compile(r"(?i)(key=)[^&\s]+"),
)


def _redact_secrets(text: str) -> str:
    """Hide API keys before an error message is shown on screen or written to a log."""
    for val in list(_session_api_keys().values()) + [os.environ.get(v, "") for v in os.environ if v.endswith("_API_KEY")]:
        if val and len(val) >= 8:
            text = text.replace(val, "***")
    for pat in _KEY_PATTERNS:
        text = pat.sub(lambda m: (m.group(1) if m.groups() else "") + "***", text)
    return text


def _iframe(content: str, height: int) -> None:
    """Show our own HTML in a frame (st.iframe replaces the removed st.components.v1.html).

    The frame can run scripts, so `content` must be built by our code with all question text escaped.
    """
    st.iframe(content, height=height)


@st.cache_data(show_spinner=False)
def _chapter_names() -> dict[str, str]:
    return {ch.id: ch.name_th for strand in load_syllabus().strands for ch in strand.chapters}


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

  /* Pinned Top-Left User Guide Button (exact match to web/index.html .guide-fab) */
  .st-key-open_guide_btn {{
    position: fixed !important;
    width: auto !important;
    top: 18px !important;
    left: 20px !important;
    z-index: 999 !important;
    width: auto !important;
  }}
  .st-key-open_guide_btn button {{
    background: rgba(20, 21, 26, 0.92) !important;
    backdrop-filter: blur(12px) !important;
    border: 1px solid rgba(255, 255, 255, 0.12) !important;
    border-radius: 999px !important;
    padding: 7px 16px !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    color: #f3f4f6 !important;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.38) !important;
    min-height: 36px !important;
  }}
  .st-key-open_guide_btn button:hover {{
    border-color: {t['accent']} !important;
    background: rgba(28, 30, 38, 0.96) !important;
    transform: translateY(-1px);
  }}
  @media (max-width: 1040px) {{
    .st-key-open_guide_btn {{
      position: static !important;
    }}
    .st-key-open_guide_btn button {{
      padding: 7px 14px !important;
      white-space: nowrap !important;
    }}
  }}

  /* Dead-Center Spinning π-Digit Donut Loader (matching web/index.html) */
  .donut-stage {{
    width: 100%;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    margin: 28px 0 24px;
  }}
  .donut-wrap {{
    position: relative;
    width: 260px;
    height: 260px;
    margin: 0 auto;
    display: flex;
    align-items: center;
    justify-content: center;
  }}
  .donut-svg {{
    width: 260px;
    height: 260px;
    overflow: visible;
    animation: piSpin 14s linear infinite;
    filter: drop-shadow(0 0 26px {t['aura']});
  }}
  @keyframes piSpin {{
    from {{ transform: rotate(0deg); }}
    to {{ transform: rotate(360deg); }}
  }}
  .donut-center {{
    position: absolute;
    font-size: 34px;
    font-weight: 600;
    color: {t['bright']};
    font-family: 'Times New Roman', Georgia, serif;
    text-shadow: 0 0 18px {t['aura']};
    user-select: none;
  }}

  /* General pill buttons (Difficulty panel, quiz actions, popover) */
  .stButton button, .stDownloadButton button, div[data-testid="stPopover"] button {{
    border-radius: 999px !important;
    background: rgba(24, 25, 32, 0.90) !important;
    border: 1px solid rgba(255, 255, 255, 0.13) !important;
    color: #f3f4f6 !important;
    font-family: inherit !important;
    font-weight: 500 !important;
    transition: all 0.18s ease !important;
  }}
  .stButton button:hover, .stDownloadButton button:hover, div[data-testid="stPopover"] button:hover {{
    border-color: {t['accent']} !important;
    background: rgba(34, 36, 46, 0.96) !important;
  }}
  .stButton button[kind="primary"], .stDownloadButton button[kind="primary"] {{
    border-color: {t['accent']} !important;
    background: {t['accent']}38 !important;
    color: #ffffff !important;
  }}

  /* Card header row and level badge */
  .diff-meta-row {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 12px;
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
  /* Quiz & Result Surface */
  .studio-card {{
    background: rgba(20, 21, 26, 0.94);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 22px;
    padding: 20px 24px;
    margin-bottom: 14px;
  }}

  /* ---------- Top bar (guide + model + API keys) ---------- */
  .st-key-topbar [data-testid="stHorizontalBlock"] {{
    gap: 10px !important;
    align-items: center !important;
  }}
  .st-key-topbar div[data-testid="stPopover"] button {{
    min-height: 40px !important;
  }}
  @media (min-width: 1041px) {{
    /* Desktop: the guide button floats top-left, so its column takes no room. */
    .st-key-topbar [data-testid="stColumn"]:has(.st-key-open_guide_btn) {{
      flex: 0 0 0 !important;
      width: 0 !important;
      min-width: 0 !important;
      margin-right: -10px !important;
    }}
  }}
  @media (max-width: 1040px) {{
    .st-key-topbar [data-testid="stHorizontalBlock"] {{
      flex-wrap: wrap !important;
      flex-direction: row !important;
    }}
    .st-key-topbar [data-testid="stColumn"] {{
      min-width: 0 !important;
    }}
    .st-key-topbar [data-testid="stColumn"]:nth-child(1) {{
      order: 1; flex: 0 0 auto !important; width: auto !important;
    }}
    .st-key-topbar [data-testid="stColumn"]:nth-child(3) {{
      order: 2; flex: 1 1 0 !important; width: auto !important;
    }}
    .st-key-topbar [data-testid="stColumn"]:nth-child(2) {{
      order: 3; flex: 1 1 100% !important; width: 100% !important;
    }}
    .st-key-open_guide_btn button {{
      min-height: 40px !important;
    }}
  }}
  .nokey-pill {{
    margin-bottom: 16px;
    display: flex;
    align-items: center;
    gap: 9px;
    min-height: 40px;
    padding: 8px 16px;
    border-radius: 999px;
    background: rgba(251, 191, 36, 0.08);
    border: 1px solid rgba(251, 191, 36, 0.32);
    color: #fde68a;
    font-size: 13.5px;
    line-height: 1.35;
  }}
  .nokey-dot {{
    width: 8px; height: 8px; border-radius: 50%;
    background: #fbbf24; flex-shrink: 0;
    box-shadow: 0 0 10px rgba(251, 191, 36, 0.7);
  }}
  /* ---------- Compact quota HUD on narrow screens ---------- */
  @media (max-width: 1040px) {{
    .quota-hud-fixed {{
      min-width: 0;
      padding: 8px 14px 7px;
      border-radius: 14px;
      backdrop-filter: none;
    }}
    .quota-hud-fixed .qh-model {{ display: none; }}
    .quota-hud-fixed .qh-track {{ height: 4px; margin: 5px 0 4px; }}
    .quota-hud-fixed .qh-act {{ border-top: none; padding-top: 0; }}
  }}

  /* ---------- Alerts follow the rounded card language ---------- */
  div[data-testid="stAlert"] > div {{
    border-radius: 16px !important;
  }}

  /* ---------- Ghost "← หน้าหลัก" buttons ---------- */
  div[class*="st-key-back_from_"] button {{
    background: transparent !important;
    border: 1px solid rgba(255, 255, 255, 0.10) !important;
    color: #d1d5db !important;
    min-height: 36px !important;
    padding: 4px 16px !important;
    font-size: 13.5px !important;
  }}

  .stButton button:disabled, div[data-testid="stPopover"] button:disabled {{
    opacity: 0.45 !important;
    cursor: not-allowed !important;
  }}

  /* ---------- Single question card ---------- */
  .st-key-qcard {{
    background: rgba(20, 21, 26, 0.94);
    border: 1px solid rgba(255, 255, 255, 0.11);
    border-radius: 24px;
    padding: 20px 22px 18px !important;
    box-shadow: 0 14px 40px rgba(0, 0, 0, 0.40);
  }}
  .st-key-qcard .katex {{ font-size: 1.14em; }}
  .st-key-qcard [data-testid="stMarkdownContainer"] p {{
    font-size: 15.5px;
    line-height: 1.75;
  }}
  .q-meta {{
    flex-wrap: wrap;
    gap: 8px 10px;
    margin-bottom: 4px !important;
    padding-bottom: 12px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.07);
  }}
  .q-chapter {{
    display: inline-flex;
    flex-wrap: wrap;
    align-items: baseline;
    gap: 4px 10px;
    color: #f3f4f6;
    font-size: 14.5px;
  }}
  .q-format {{
    font-size: 12.5px;
    color: #9ca3af;
  }}
  .diff-badge {{ white-space: nowrap; }}
  .q-stars {{ opacity: 0.85; letter-spacing: 0.05em; }}

  /* Answer choices as roomy, tappable rows (>= 44px) */
  .st-key-qcard div[role="radiogroup"] {{
    gap: 8px !important;
    width: 100%;
    align-items: stretch !important;
    flex-direction: column !important;
  }}
  .st-key-qcard [data-testid="stElementContainer"]:has([data-testid="stRadio"]),
  .st-key-qcard div[data-testid="stRadio"],
  .st-key-qcard div[role="radiogroup"] > div {{
    width: 100% !important;
  }}
  .st-key-qcard div[role="radiogroup"] label {{
    display: flex !important;
  }}
  .st-key-qcard div[role="radiogroup"] label {{
    width: 100%;
    min-height: 46px;
    margin: 0 !important;
    padding: 9px 14px !important;
    border-radius: 14px;
    background: rgba(255, 255, 255, 0.03);
    border: 1px solid rgba(255, 255, 255, 0.09);
    align-items: center !important;
    transition: border-color 0.15s ease, background 0.15s ease;
  }}
  .st-key-qcard div[role="radiogroup"] label:hover {{
    border-color: {t['accent']}99;
  }}
  .st-key-qcard div[role="radiogroup"] label:has(input:checked) {{
    border-color: {t['accent']};
    background: {t['accent']}1f;
  }}
  .st-key-qcard div[role="radiogroup"] label:has(input:focus-visible) {{
    outline: 2px solid {t['bright']};
    outline-offset: 2px;
  }}
  .st-key-qcard [data-testid="stWidgetLabel"] p {{
    color: #9ca3af !important;
    font-size: 13px !important;
  }}

  /* Check / reveal stay side by side on phones too */
  .st-key-qactions [data-testid="stHorizontalBlock"] {{
    flex-wrap: nowrap !important;
    flex-direction: row !important;
    gap: 10px !important;
  }}
  .st-key-qactions [data-testid="stColumn"] {{
    min-width: 0 !important;
    width: auto !important;
    flex: 1 1 0 !important;
  }}
  .st-key-qactions button, .st-key-next_question button {{
    min-height: 44px !important;
  }}
  .st-key-qsolution {{
    background: rgba(255, 255, 255, 0.025);
    border: 1px solid rgba(255, 255, 255, 0.07);
    border-radius: 16px;
    padding: 14px 16px 10px !important;
  }}

  /* Seamless transparent iframe for auto-rotating multilingual greeting */
  div[data-testid="stIFrame"] iframe,
  div[data-testid="stCustomComponentV1"] iframe,
  iframe[title*="streamlit"] {{
    background: transparent !important;
    border: none !important;
    color-scheme: dark;
  }}
</style>
        """,
        unsafe_allow_html=True,
    )


def _render_pi_donut_html(accent: str, bright: str) -> str:
    start = 0 if random.random() < 0.4 else random.randint(0, len(PI_DIGITS) - 36)
    ring_digits = PI_DIGITS[start : start + 35]
    return f"""
<div class="donut-stage">
  <div class="donut-wrap">
    <svg class="donut-svg" viewBox="0 0 220 220" aria-hidden="true">
      <defs>
        <path id="piPath" d="M 110,110 m -78,0 a 78,78 0 1,1 156,0 a 78,78 0 1,1 -156,0" />
      </defs>
      <circle cx="110" cy="110" r="102" fill="{accent}" fill-opacity="0.06" stroke="{accent}" stroke-opacity="0.34" stroke-width="1.2" stroke-dasharray="4 5" />
      <circle cx="110" cy="110" r="52" fill="none" stroke="{accent}" stroke-opacity="0.22" stroke-width="1" />
      <text fill="#edf7db" font-family="JetBrains Mono, monospace" font-size="21" font-weight="600" letter-spacing="0.05em">
        <textPath href="#piPath" startOffset="0%" textLength="480" lengthAdjust="spacing">{ring_digits}</textPath>
      </text>
    </svg>
    <span class="donut-center">&pi;</span>
  </div>
</div>
"""


@st.dialog("คู่มือการใช้งาน & วิธีตั้งค่า API Key", width="large")
def _show_user_guide_dialog() -> None:
    tab_use, tab_api = st.tabs(["คู่มือการใช้งาน", "วิธีขอ & ใส่ API Key"])
    with tab_use:
        st.markdown(
            """
**1. ใส่ API Key แล้วเลือกโมเดล AI ที่ด้านบน**
- กดปุ่ม **ใส่ API Key** ที่มุมขวาบน ใส่แล้วปุ่มนี้จะเปลี่ยนเป็นชื่อโมเดลกับโควตาที่เหลือ กดเพื่อเปลี่ยนโมเดลหรือเพิ่มคีย์ได้
- ยังไม่มีคีย์ก็กด **ลองทำเลย** เพื่อทำชุดตัวอย่าง 15 ข้อ หรือทำข้ออุ่นเครื่องในหน้าแรกได้

**2. กดรูปแบบข้อสอบที่ต้องการสร้าง แถบจะเปิดให้เลือกระดับ**
- **QUESTION (1 ข้อ):** สุ่มโจทย์ 1 ข้อ เลือกบทที่อยากฝึกได้ ตรวจคำตอบบนหน้าเว็บทันทีพร้อมเฉลยและจุดหลอก
- **MINI-TEST (15 ข้อ):** คละ 15 บท (ปรนัย 12 + อัตนัย 3) ทำบนเว็บแบบจับเวลา หรือโหลดเป็น **A4 PDF ตัวข้อสอบ + เฉลยละเอียด**
- **MOCK-TEST (30 ข้อ):** ข้อสอบจำลอง A-Level คณิต 1 ครบ 30 ข้อตาม Blueprint จริงจากโมเดลทำนาย (ปรนัย 25 + อัตนัย 5)

**ทำข้อสอบบนเว็บ (ไม่ใช้โควตา AI)**
- เปิดชุด MINI-TEST, MOCK-TEST หรือชุดตัวอย่าง แล้วกด **เริ่มทำบนเว็บ** จับเวลา 45 / 90 นาที ปักธงข้อที่ไม่แน่ใจได้ ส่งแล้วเห็นคะแนน บทที่ควรทบทวน และทำซ้ำเฉพาะข้อที่พลาดได้
- ปิดหรือรีเฟรชแท็บแล้วชุดข้อสอบจะหาย กด **บันทึกชุดนี้** เก็บเป็นไฟล์ไว้เปิดทำต่อ หรือส่งให้เพื่อนที่ไม่มี API Key ทำได้

**3. เลือกระดับความยาก (Level 1 – 3)**
- **Level 1 (สีเขียวมะกอก):** เท่าข้อสอบจริง A-Level คณิต 1 (รหัสวิชา 61)
- **Level 2 (สีม่วง):** ยากขึ้น +50% เน้นบูรณาการข้ามบทและตัวหลอกหลายชั้น
- **Level 3 (สีแดงเข้ม):** โหดสุด +125% แนวข้อสอบคัดแยกคะแนนระดับท็อป

**4. การตรวจคำตอบด้วยโปรแกรมคำนวณ (SymPy)**
- ตัวเลขและคำตอบของทุกข้อมาจากโค้ด **SymPy** ของระบบเอง AI แค่เขียนโจทย์ภาษาไทย แล้วระบบเทียบเฉลยของ AI กับคำตอบนั้นทางคณิตศาสตร์ก่อนแสดงผล (ยังไม่ได้รับประกันว่าภาษาไม่กำกวม)
- ดูโควตาที่เหลือได้ที่มุมขวาบน ปุ่ม **สุ่มข้อถัดไป** และ **สร้างข้อสอบ** จะใช้โควตา AI
            """
        )
    with tab_api:
        st.markdown(
            """
**Google Gemini (แนะนำ • มีโควตาฟรีทุกวัน)**
1. เข้าไปที่ [aistudio.google.com/apikey](https://aistudio.google.com/apikey) แล้วล็อกอินด้วยบัญชี Google
2. กดปุ่ม **Create API Key** แล้วคัดลอกคีย์ที่ได้ (ขึ้นต้นด้วย `AIza...`)
3. กดปุ่ม **ใส่ API Key** ด้านบนของเว็บ วางลงช่อง Google Gemini แล้วกด **บันทึก**

**OpenAI / Anthropic Claude / OpenRouter (แบบเติมเงิน)**
- **OpenAI:** ขอคีย์ที่ [platform.openai.com/api-keys](https://platform.openai.com/api-keys) → ใส่ช่อง `OPENAI_API_KEY`
- **Anthropic Claude:** ขอคีย์ที่ [console.anthropic.com/settings/keys](https://console.anthropic.com/settings/keys) → ใส่ช่อง `ANTHROPIC_API_KEY`
- **OpenRouter:** ขอคีย์ที่ [openrouter.ai/keys](https://openrouter.ai/keys) → ใส่ช่อง `OPENROUTER_API_KEY`

**Local Ollama (เฉพาะตอนรันบนเครื่องตัวเอง — ปิดไว้บนเว็บสาธารณะ)**
1. ติดตั้งจาก [ollama.com](https://ollama.com) แล้วรัน `ollama pull qwen3.5:4b`
2. รันแอปด้วย `ENABLE_OLLAMA=1 streamlit run streamlit_app.py` (ถ้า Ollama ไม่ได้อยู่ที่ `http://localhost:11434` ให้ตั้ง `OLLAMA_BASE_URL` ใน `.env`)
            """
        )


_KEY_PREFIXES = {
    "gemini": ("AIza",),
    "openai": ("sk-",),
    "anthropic": ("sk-ant-",),
    "openrouter": ("sk-or-",),
}


def _key_format_hint(provider_id: str, key: str) -> str | None:
    """Offline sanity check of a pasted key (no API call, so it costs no quota).
    Returns a Thai hint when the key does not look like this provider's key, else None.
    """
    prefixes = _KEY_PREFIXES.get(provider_id)
    if not prefixes or not key:
        return None
    if " " in key or len(key) < 20:
        return "คีย์สั้นหรือมีช่องว่างปนอยู่ ลองคัดลอกใหม่ให้ครบทั้งบรรทัด"
    if not key.startswith(prefixes):
        return f"คีย์ของผู้ให้บริการนี้ปกติขึ้นต้นด้วย `{prefixes[0]}` ตรวจว่าวางถูกช่องหรือคัดลอกครบไหม"
    return None


def _render_api_key_form(providers: list[dict]) -> None:
    st.caption("คีย์เก็บไว้ในแท็บนี้เท่านั้น ผู้ใช้คนอื่นมองไม่เห็นและใช้ไม่ได้ ปิดแท็บแล้วหายไป · ดูวิธีขอคีย์ฟรีในคู่มือใช้งาน")
    saved = _session_api_keys()
    for p in providers:
        if p["id"] == "ollama":
            # Never accept a URL from the browser: the server would run code returned by it.
            continue
        has_key = bool(saved.get(p["id"]))
        val = st.text_input(
            f"{p['label']}" + (" ✓ ใส่แล้ว" if has_key else ""),
            type="password",
            placeholder="วาง API Key ที่นี่...",
            key=f"input_key_{p['id']}",
        )
        if st.button(f"บันทึก {p['label']}", key=f"save_key_{p['id']}", width="stretch"):
            keys = _session_api_keys()
            clean = val.strip()
            if clean:
                keys[p["id"]] = clean
                hint = _key_format_hint(p["id"], clean)
                st.session_state.key_flash = (
                    ("warn", f"บันทึก {p['label']} แล้ว แต่ {hint}")
                    if hint
                    else ("ok", f"บันทึก {p['label']} แล้ว เลือกโหมดด้านล่างได้เลย")
                )
            else:
                keys.pop(p["id"], None)
                st.session_state.key_flash = ("ok", f"ลบคีย์ {p['label']} ออกแล้ว")
            st.rerun()


@st.dialog("ใส่ API Key")
def _show_key_dialog() -> None:
    _render_api_key_form(list_provider_status())


def _quota_view(provider: str, model: str, theme: dict) -> dict:
    """What the quota box shows: percent left, bar colours and short Thai texts."""
    q_stat = get_quota_status(provider, model)
    out_of_quota = q_stat["status"] in ("exhausted_rpd", "limited_rpm")
    low = q_stat["status"] == "low"
    return {
        "pct": max(0, min(100, int(q_stat.get("pct", 100)))),
        "dot": "#f87171" if out_of_quota else "#fbbf24" if low else "#34d399",
        "bar": (
            "linear-gradient(90deg, #ef4444, #f87171)"
            if out_of_quota
            else "linear-gradient(90deg, #f59e0b, #fbbf24)"
            if low
            else f"linear-gradient(90deg, {theme['accent']}, {theme['bright']})"
        ),
        "left": (
            "ฟรีไม่จำกัด"
            if provider == "ollama"
            else f"ใช้ไปวันนี้ {q_stat.get('rpd_used', 0)} ครั้ง"
            if q_stat.get("unlimited")
            else f"เหลือ {q_stat.get('rpd_remaining', 0)}/{q_stat.get('rpd_limit', 0)}"
        ),
        "right": (
            "Max ∞"
            if provider == "ollama"
            else "คิดเงินตามใช้จริง"
            if q_stat.get("unlimited")
            else f"RPM {q_stat.get('rpm_used', 0)}/{q_stat.get('rpm_limit', 0)}"
        ),
        "activity": str((q_stat.get("activity") or {}).get("text", "พร้อมใช้งาน")),
    }


def _model_picker(model_options: list[tuple[str, str, str]], busy: bool) -> str:
    # The option is the model itself, not its position: adding or removing a key changes
    # the positions and used to switch the student to another model silently.
    labels = {f"{pid}|{m}": label for label, pid, m in model_options}
    return st.selectbox(
        "โมเดล AI",
        list(labels),
        format_func=lambda o: labels.get(o, o),
        label_visibility="collapsed",
        key="model_selector",
        disabled=busy,
    )


def _home_top_bar(model_options: list[tuple[str, str, str]], busy: bool, theme: dict) -> tuple[str, str]:
    if not model_options:
        hp.render_top_bar(
            model_label=None, quota_text="", quota_pct=0, busy=busy,
            show_guide=_show_user_guide_dialog, ask_key=_show_key_dialog, model_panel=lambda: None,
        )
        return "", ""
    # The button that opens the picker is drawn before the picker, so read its value from the session.
    known = [f"{pid}|{m}" for _label, pid, m in model_options]
    current = st.session_state.get("model_selector")
    provider, model = (current if current in known else known[0]).split("|", 1)
    quota = _quota_view(provider, model, theme)

    def panel() -> None:
        _model_picker(model_options, busy)
        st.caption(f"{quota['left']} · {quota['right']} · {quota['activity']}")

    hp.render_top_bar(
        model_label=model, quota_text=quota["left"], quota_pct=quota["pct"], busy=busy,
        show_guide=_show_user_guide_dialog, ask_key=_show_key_dialog, model_panel=panel,
    )
    return provider, model


def main() -> None:
    st.set_page_config(
        page_title="A-Level Math 1 — AI Exam Studio",
        page_icon="📐",
        layout="centered",
    )
    _sync_streamlit_secrets()
    _restore_ratings_backup_once()
    # Every LLM call in this script run uses only this session's keys (plus the owner's secrets).
    with scoped_api_keys(_session_api_keys(), allow_ollama=_ollama_enabled()):
        _render_app()


def _render_app() -> None:

    # Session state machine home (pending_mode = the pill that is open) | dashboard | exam | result
    if "view" not in st.session_state:
        st.session_state.view = "home"
    if "pending_mode" not in st.session_state:
        st.session_state.pending_mode = None
    if "difficulty_level" not in st.session_state:
        st.session_state.difficulty_level = 1
    if "greeting" not in st.session_state:
        hp.pick_greetings()
    if "last_result" not in st.session_state:
        st.session_state.last_result = None
    if "checked_single" not in st.session_state:
        st.session_state.checked_single = None
    if "exams" not in st.session_state:
        st.session_state.exams = []  # MINI/MOCK/sample/opened exams of this session, newest first

    # A generation request is made by a button and run at the start of the NEXT script run, so the
    # screen shows only the loader and the controls above it are locked while the AI works.
    gen_request = st.session_state.pop("gen_request", None)
    busy = gen_request is not None

    on_home = st.session_state.view == "home"
    level = int(st.session_state.difficulty_level) if not on_home or st.session_state.pending_mode else 1
    theme = LEVEL_THEMES[level]
    _inject_original_css(level)
    if on_home:
        hp.inject_css(level)

    if st.session_state.view == "exam" and not busy:
        res = st.session_state.last_result
        attempt = (res or {}).get("attempt")
        if attempt and es.is_expired(attempt):
            es.submit(attempt)
            st.session_state.exam_timeup = True
        if attempt and attempt["status"] == "doing":
            # Exam room: no top bar, no quota box, nothing to distract.
            render_exam_room(res, theme, _iframe)
            return
        st.session_state.view = "result" if res else "home"
        st.rerun()

    # Top bar: guide (fixed top-left on desktop) + model selector + API Keys popover.
    # One keyed container so CSS can keep it compact on phones (see .st-key-topbar).
    providers = list_provider_status()
    ready = [p for p in providers if p["configured"]]
    model_options: list[tuple[str, str, str]] = []
    for p in ready:
        for m in p["models"]:
            model_options.append((f"{p['label']} — {m}", p["id"], m))

    if on_home:
        selected_provider, selected_model = _home_top_bar(model_options, busy, theme)
    else:
        with st.container(key="topbar"):
            col_guide, top_l, top_r = st.columns([1.15, 3.2, 1.05], vertical_alignment="center")
            with col_guide:
                if st.button("📖 คู่มือใช้งาน", key="open_guide_btn", disabled=busy):
                    _show_user_guide_dialog()
            with top_l:
                if model_options:
                    selected_provider, selected_model = _model_picker(model_options, busy).split("|", 1)
                else:
                    selected_provider, selected_model = "", ""
                    st.markdown(
                        '<div class="nokey-pill"><span class="nokey-dot"></span>'
                        "ยังไม่ได้ใส่ API Key · กดปุ่ม 🔑 เพื่อเริ่มใช้งาน</div>",
                        unsafe_allow_html=True,
                    )

            with top_r:
                keys_label = "🔑 API Keys" if model_options else "🔑 ใส่ API Key"
                with st.popover(keys_label, width="stretch", disabled=busy):
                    _render_api_key_form(providers)

    key_flash = st.session_state.pop("key_flash", None)
    if key_flash:
        ok = key_flash[0] == "ok"
        st.toast(key_flash[1], icon="✅" if ok else "⚠️", duration="short" if ok else "long")

    # Pinned Top-Right Real-Time Quota HUD
    if selected_provider and selected_model and not on_home:
        quota = _quota_view(selected_provider, selected_model, theme)
        st.markdown(
            f"""
<div class="quota-hud-fixed">
  <div class="qh-model">
    <span class="qh-dot" style="background:{quota['dot']};"></span>
    <span>{selected_provider.capitalize()}</span>
    <span style="opacity:0.4;">•</span>
    <strong style="color:#f3f4f6; font-family:'JetBrains Mono',monospace;">{selected_model}</strong>
  </div>
  <div class="qh-row">
    <span>{quota['left']}</span>
    <span class="qh-num">{quota['right']}</span>
  </div>
  <div class="qh-track"><div class="qh-fill" style="width:{quota['pct']}%; background:{quota['bar']};"></div></div>
  <div class="qh-act">{html.escape(quota['activity'])}</div>
</div>
            """,
            unsafe_allow_html=True,
        )

    def _request_generation(mode: str, chosen_level: int, chapter_id: str | None = None) -> None:
        st.session_state.gen_request = (mode, chosen_level, chapter_id)
        st.rerun()

    def _run_generation(mode: str, chosen_level: int, chapter_id: str | None) -> None:
        if not selected_provider or not selected_model:
            st.error("ยังไม่ได้ใส่ API Key กดปุ่ม ใส่ API Key ที่แถบด้านบนก่อนครับ")
            st.button("← กลับไปเลือกใหม่", key="gen_back_nokey")
            return
        t_run = LEVEL_THEMES[chosen_level]
        donut_slot = st.empty()
        donut_slot.markdown(_render_pi_donut_html(t_run["accent"], t_run["bright"]), unsafe_allow_html=True)
        progress_slot = st.empty()

        def show_progress(done: int, note: str) -> None:
            progress_slot.markdown(hp.progress_pill(mode, chosen_level, done, note), unsafe_allow_html=True)

        show_progress(0, f"กำลังเชื่อมต่อ {selected_model}")
        gen_started = False
        t_start = time.time()
        try:
            probs, cross_pairs, traps, historical_stems = _load_forecast_context(2570)
            slots = build_slots_for_mode(
                mode=mode,
                subskill_probs=probs,
                cross_topic_pairs=cross_pairs,
                chapter_id=chapter_id,
            )
            job_id = uuid.uuid4().hex[:12]
            out_dir = JOBS_DIR / job_id

            def on_progress(done: int, total: int, slot) -> None:
                chapter = _chapter_names().get(slot.chapter_id, slot.chapter_id)
                show_progress(done, f"เสร็จแล้ว {done} จาก {total} ข้อ กำลังทำบท{chapter}" if done < total else "ครบแล้ว กำลังตรวจทาน")

            gen_started = True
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
                run_meta={"mode": mode, "source": "streamlit"},
            )

            now = datetime.now(THAI_TZ)
            be_yy = (now.year + 543) % 100
            stamp = f"{now:%H.%M-%d-%m}-{be_yy:02d}"
            payload: dict = {
                "job_id": job_id,
                "source": "ai",
                "provider": selected_provider,
                "model": selected_model,
                "chapter_filter": chapter_id,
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
                show_progress(len(items), "กำลังจัดหน้า PDF ข้อสอบและเฉลย")
                _attach_pdf(payload)

            donut_slot.empty()
            progress_slot.empty()
            if mode == "question":
                st.session_state.checked_single = None
                st.session_state.last_result = payload
                st.session_state.view = "result"
            else:
                _open_exam(payload)
            st.rerun()
        except Exception as exc:
            donut_slot.empty()
            progress_slot.empty()
            traceback.print_exc()
            detail = _redact_secrets(f"{type(exc).__name__}: {exc}")[:800]
            if not gen_started:
                # generate_mock_exam logs its own failures; record the ones that happen before it.
                run_log.write_run_log(
                    run_id=run_log.new_run_id(),
                    started_at=t_start,
                    status="failed",
                    meta={
                        "stage": "prepare",
                        "provider": selected_provider,
                        "model": selected_model,
                        "mode": mode,
                        "difficulty_level": chosen_level,
                        "source": "streamlit",
                    },
                    counters={},
                    items=[],
                    error=detail,
                )
            st.error(_format_user_friendly_error(exc, selected_provider, selected_model))
            with st.expander("รายละเอียดทางเทคนิค (ส่งให้ผู้พัฒนาเมื่อแจ้งปัญหา)"):
                st.code(detail, language=None)
            # Any click reruns the script with the same view, which redraws the previous screen.
            st.button("← กลับไปหน้าก่อนหน้า", key="gen_back_after_error", type="primary")
        finally:
            set_ai_activity("idle", "พร้อมใช้งาน")  # otherwise the quota box says "working" for 2 minutes

    if gen_request:
        _run_generation(*gen_request)
        return

    # ================= VIEW: HOME =================
    if on_home:
        hp.render_home(
            level=level,
            can_generate=bool(selected_provider),
            chapter_names=_chapter_names(),
            iframe=_iframe,
            ask_key=_show_key_dialog,
            open_exam=_open_exam,
            request_generation=_request_generation,
        )
        return

    # ================= VIEW: RESULTS DASHBOARD =================
    if st.session_state.view == "dashboard":
        from dashboard_page import render_dashboard

        if st.button("← หน้าหลัก", key="back_from_dash"):
            st.session_state.view = "home"
            st.rerun()
        render_dashboard()
        return

    # ================= VIEW: RESULT (Interactive QUESTION or PDF Panel) =================
    res = st.session_state.last_result
    if not res:
        st.session_state.view = "home"
        st.rerun()

    res_lv = int(res.get("difficulty_level", 1))
    res_theme = LEVEL_THEMES.get(res_lv, LEVEL_THEMES[1])

    if res["mode"] == "question" and res["items"]:
        q = res["items"][0]
        if st.button("← หน้าหลัก", key="back_from_question"):
            _go_home()

        fmt_label = "ปรนัย 5 ตัวเลือก" if q["question_format"] == "mcq_5" else "เติมคำตอบตัวเลข"
        with st.container(key="qcard"):
            st.markdown(
                f"""
<div class="diff-meta-row q-meta">
  <span class="q-chapter"><strong>{html.escape(str(q.get('chapter_th', q['chapter_id'])))}</strong><span class="q-format">{fmt_label}</span></span>
  <span class="diff-badge">{res_theme['badge']} <span class="q-stars">{_render_stars(q.get('difficulty_stars', 3))}</span></span>
</div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(_auto_wrap_bare_latex(q["stem_latex"]))

            if q["question_format"] == "mcq_5":
                choices = [_auto_wrap_bare_latex(c, is_choice=True) for c in q.get("choices_latex", [])]
                user_choice = st.radio(
                    "เลือกคำตอบ",
                    options=list(range(1, len(choices) + 1)),
                    format_func=lambda idx: f"{idx}.  {choices[idx - 1]}",
                    index=None,
                    key=f"sq_radio_{res['job_id']}",
                )
            else:
                user_choice = st.text_input("พิมพ์คำตอบเป็นตัวเลข (0 – 9999.99)", key=f"sq_num_{res['job_id']}")

        # Feedback sits right under the answer, above the buttons that produce it.
        feedback = st.container()
        need_input_msg = None
        with st.container(key="qactions"):
            c1, c2 = st.columns([1.3, 1])
            with c1:
                if st.button("ตรวจคำตอบ", type="primary", width="stretch"):
                    if q["question_format"] == "mcq_5":
                        if user_choice is None:
                            need_input_msg = "เลือกคำตอบ 1 ใน 5 ตัวเลือกก่อน แล้วกดตรวจอีกครั้ง"
                        else:
                            ok = es.is_correct(q, user_choice)
                            st.session_state.checked_single = ("ok" if ok else "bad", f"ตัวเลือกที่ {q['answer']}")
                    else:
                        if not str(user_choice or "").strip():
                            need_input_msg = "พิมพ์คำตอบเป็นตัวเลขก่อน แล้วกดตรวจอีกครั้ง"
                        elif es.parse_number(user_choice) is None:
                            need_input_msg = "คำตอบนี้ไม่ใช่ตัวเลข ใส่เฉพาะตัวเลข เช่น 12.5 หรือ 3/4"
                        else:
                            ok = es.is_correct(q, user_choice)
                            st.session_state.checked_single = ("ok" if ok else "bad", str(q["answer"]))
            with c2:
                if st.button("ดูเฉลย", width="stretch"):
                    lbl = f"ตัวเลือกที่ {q['answer']}" if q["question_format"] == "mcq_5" else str(q["answer"])
                    st.session_state.checked_single = ("info", lbl)

        # First verdict per question counts; looking at the key first is not a win.
        tally: dict = st.session_state.setdefault("question_tally", {})
        if st.session_state.checked_single:
            tally.setdefault(res["job_id"], st.session_state.checked_single[0])

        with feedback:
            if need_input_msg:
                st.warning(need_input_msg)
            if st.session_state.checked_single:
                verdict, ans_lbl = st.session_state.checked_single
                if verdict == "ok":
                    st.success(f"ถูกต้อง! คำตอบคือ {ans_lbl}")
                elif verdict == "bad":
                    st.error(f"ยังไม่ถูก — คำตอบที่ถูกคือ {ans_lbl}")
                else:
                    st.info(f"เฉลย: {ans_lbl}")
                with st.container(key="qsolution"):
                    st.markdown(f"**วิธีทำ:** {_auto_wrap_bare_latex(q.get('solution_steps_th', '-'))}")
                    trap = q.get("key_trap")
                    notes = []
                    if trap:
                        notes.append(f"จุดหลอกที่ต้องระวัง: {_auto_wrap_bare_latex(trap)}")
                    if q.get("sympy_computed_answer") not in (None, ""):
                        notes.append("✓ คำตอบผ่านการคำนวณซ้ำด้วยโปรแกรมแล้ว")
                    if notes:
                        st.caption(" · ".join(notes))

        if st.button(
            ("ข้อถัดไปในบทนี้" if res.get("chapter_filter") else "สุ่มข้อถัดไป") + "  ·  ใช้โควตา AI",
            key="next_question",
            width="stretch",
            help="สร้างโจทย์ข้อใหม่ด้วย AI ระดับเดิม ใช้โควตาของคีย์ที่เลือก",
        ):
            _request_generation("question", res_lv, res.get("chapter_filter"))
        if len(tally) > 1:
            st.caption(f"รอบนี้ทำไป {len(tally)} ข้อ ตอบถูกตั้งแต่ครั้งแรก {sum(v == 'ok' for v in tally.values())} ข้อ")
        _render_optional_rating_bar(res, label="ให้คะแนนข้อนี้")
        _render_problem_report(res)
        return

    # MINI-TEST / MOCK-TEST Result Panel
    if st.button("← หน้าหลัก", key="back_from_result"):
        _go_home()
    attempt = res.get("attempt")
    submitted = bool(attempt and attempt["status"] == "submitted")
    if submitted:
        render_report(
            res, res_theme, can_generate=bool(selected_provider),
            on_practice=lambda ch: _request_generation("question", res_lv, ch),
        )
    else:
        minutes = es.DURATION_MIN[res["mode"]]
        full = sum(es.POINTS[q["question_format"]] for q in res["items"])
        st.markdown(
            f"""
<div class="studio-card">
  <div class="diff-meta-row" style="margin-bottom:0;">
    <strong>{exam_title(res)} • {len(res['items'])} ข้อ • เต็ม {full} คะแนน</strong>
    <span class="diff-badge">{res_theme['badge']}</span>
  </div>
</div>
            """,
            unsafe_allow_html=True,
        )
        if attempt:
            if st.button(f"ทำต่อ ({exam_status(res)})", type="primary", width="stretch", key="exam_resume"):
                st.session_state.view = "exam"
                st.rerun()
        else:
            s1, s2 = st.columns([1.5, 1])
            timed = s1.button(f"เริ่มทำบนเว็บ จับเวลา {minutes} นาที", type="primary", width="stretch", key="exam_start")
            untimed = s2.button("ทำแบบไม่จับเวลา", width="stretch", key="exam_start_untimed")
            if timed or untimed:
                start_attempt(res, minutes if timed else None)
            st.caption("ตรวจคะแนนให้ทันทีพร้อมสรุปบทที่ควรทบทวน ไม่ใช้โควตา AI")
        if res.get("source") == "sample":
            st.caption("โจทย์ชุดนี้ Claude แต่งขึ้นใหม่ ไม่ใช่ข้อสอบจริง คำตอบทุกข้อคำนวณซ้ำด้วยโปรแกรมแล้ว")

    st.markdown("#### ไฟล์ข้อสอบ" if submitted else "**ไฟล์ข้อสอบ**")
    if res.get("pdf_warning"):
        st.warning(res["pdf_warning"])
    stamp = res["stamp"]
    d1, d2 = st.columns(2)
    if res.get("exam_pdf_bytes"):
        d1.download_button(
            "ตัวข้อสอบ PDF",
            data=res["exam_pdf_bytes"],
            file_name=f"ALevel61_{res['mode']}_{stamp}_exam.pdf",
            mime="application/pdf",
            on_click="ignore",
            width="stretch",
        )
        d2.download_button(
            "เฉลยละเอียด PDF",
            data=res["solutions_pdf_bytes"],
            file_name=f"ALevel61_{res['mode']}_{stamp}_solutions.pdf",
            mime="application/pdf",
            on_click="ignore",
            width="stretch",
        )
    elif d1.button("สร้างไฟล์ PDF", width="stretch", key="make_pdf"):
        with st.spinner("กำลังจัดหน้า PDF..."):
            _attach_pdf(res)
        st.rerun()
    (st if res.get("exam_pdf_bytes") else d2).download_button(
        "บันทึกชุดนี้ไว้ทำต่อหรือส่งให้เพื่อน (.json)",
        data=es.dump_exam(res),
        file_name=f"ALevel61_{res['mode']}_{stamp}.json",
        mime="application/json",
        on_click="ignore",
        width="stretch",
        help="มีโจทย์ เฉลย และคำตอบที่ทำไว้ ไม่มี API Key เปิดได้จากหน้าแรก โดยไม่ใช้โควตา AI",
    )

    _attach_html(res)
    t1, t2, t3 = st.tabs(["สรุปรายข้อ", "ตัวอย่างข้อสอบ", "ตัวอย่างเฉลย"])
    with t1:
        for q in res["items"]:
            fmt_th = "ปรนัย" if q["question_format"] == "mcq_5" else "เติมคำตอบ"
            st.markdown(f"- **ข้อ {q['slot_number']}** • {q.get('chapter_th', q['chapter_id'])} ({fmt_th}) — {_render_stars(q.get('difficulty_stars', 3))}")
    with t2:
        _iframe(res["exam_html"], 680)
    with t3:
        _iframe(res["solutions_html"], 680)

    if res.get("source") == "ai":
        # Opened files are not rated or reported: their text comes from outside, and the ratings
        # backup can be a public branch.
        _render_optional_rating_bar(res, label="ให้คะแนนชุดนี้")
        _render_problem_report(res)

    if st.button("สร้างข้อสอบชุดใหม่", width="stretch"):
        _go_home()


_MAX_EXAMS_PER_SESSION = 5


def _go_home() -> None:
    st.session_state.view = "home"
    st.session_state.pending_mode = None
    st.session_state.difficulty_level = 1
    st.rerun()


def _open_exam(res: dict) -> None:
    """Put an exam on this session's shelf (so a QUESTION run or a trip home never loses it) and show it."""
    others = [e for e in st.session_state.exams if e["job_id"] != res["job_id"]]
    st.session_state.exams = [res, *others][:_MAX_EXAMS_PER_SESSION]
    st.session_state.last_result = res
    st.session_state.difficulty_level = int(res["difficulty_level"])
    st.session_state.pending_mode = None
    st.session_state.view = "result"


def _attach_html(res: dict) -> None:
    """Printable HTML built from the (escaped) questions; never taken from an uploaded file."""
    if not res.get("exam_html"):
        args = {"mode": res["mode"], "target_year_be": 2570, "difficulty_level": res["difficulty_level"]}
        res["exam_html"] = render_exam_html(res["items"], **args)
        res["solutions_html"] = render_solutions_html(res["items"], **args)


def _attach_pdf(res: dict) -> None:
    """Render both PDFs. On failure keep the exam usable and say so; the button lets the student retry."""
    try:
        bundle = render_exam_bundle(
            items=res["items"],
            mode=res["mode"],
            target_year_be=2570,
            out_dir=JOBS_DIR / uuid.uuid4().hex[:12],
            difficulty_level=res["difficulty_level"],
        )
        res["exam_pdf_bytes"] = bundle["exam_pdf"].read_bytes()
        res["solutions_pdf_bytes"] = bundle["solutions_pdf"].read_bytes()
        res["exam_html"] = bundle["exam_html"].read_text(encoding="utf-8")
        res["solutions_html"] = bundle["solutions_html"].read_text(encoding="utf-8")
        res["pdf_warning"] = None
    except Exception:
        traceback.print_exc()
        res["pdf_warning"] = "สร้างไฟล์ PDF ไม่สำเร็จ ทำบนเว็บหรือดูตัวอย่างด้านล่างได้ตามปกติ และกดสร้าง PDF ใหม่ได้"


_MAX_REPORTS_PER_SESSION = 30


def _render_problem_report(res: dict) -> None:
    """"รายงานโจทย์ผิด": pick the item, a category and an optional comment. Stored anonymously.

    Everything typed lives only in this browser session's widget state and the form clears on
    submit, so nothing a student typed is shown to anyone else or kept in shared memory.
    """
    from src.problem_reports import CATEGORIES, COMMENT_MAX, record_report

    items = res.get("items") or []
    if not items:
        return
    job_key = str(res.get("job_id") or res.get("stamp") or "exam")
    safe_job = re.sub(r"[^a-zA-Z0-9_]+", "_", job_key)
    mode_val = str(res.get("mode") or "mock_test")
    diff_lv = int(res.get("difficulty_level") or st.session_state.get("difficulty_level") or 1)
    sent: dict = st.session_state.setdefault("reported_items", {})
    # A new nonce after each submit gives the form fresh widgets, so the old text is dropped
    # from session state instead of lingering on screen.
    nonce = int(st.session_state.setdefault("report_form_nonce", 0))
    flash = st.session_state.pop("report_flash", None)

    st.markdown(
        """
        <style>
        /* Pill-rounded "รายงานโจทย์ผิด" expander with soft crimson red glow */
        div[class*="st-key-report_box_"] {
          margin: 10px 0 12px 0 !important;
        }
        div[class*="st-key-report_box_"] [data-testid="stExpander"] {
          border: none !important;
          background: transparent !important;
        }
        div[class*="st-key-report_box_"] [data-testid="stExpander"] details {
          border-radius: 999px !important;
          background: linear-gradient(135deg, rgba(44, 18, 22, 0.88), rgba(22, 15, 19, 0.92)) !important;
          border: 1px solid rgba(248, 113, 113, 0.36) !important;
          box-shadow: 0 0 20px rgba(239, 68, 68, 0.20), 0 4px 14px rgba(0, 0, 0, 0.36), inset 0 1px 0 rgba(255, 255, 255, 0.05) !important;
          transition: transform 0.18s ease, border-color 0.2s ease, box-shadow 0.22s ease, background 0.2s ease, border-radius 0.2s ease !important;
          overflow: hidden !important;
        }
        div[class*="st-key-report_box_"] [data-testid="stExpander"] details:not([open]):hover {
          transform: translateY(-1px) !important;
          border-color: rgba(248, 113, 113, 0.68) !important;
          background: linear-gradient(135deg, rgba(60, 20, 27, 0.94), rgba(30, 16, 22, 0.96)) !important;
          box-shadow: 0 0 28px rgba(239, 68, 68, 0.34), 0 8px 22px rgba(0, 0, 0, 0.44) !important;
        }
        div[class*="st-key-report_box_"] [data-testid="stExpander"] details[open] {
          border-radius: 26px !important;
          background: rgba(24, 16, 20, 0.94) !important;
          border: 1px solid rgba(248, 113, 113, 0.44) !important;
          box-shadow: 0 0 26px rgba(239, 68, 68, 0.20), 0 12px 32px rgba(0, 0, 0, 0.48) !important;
        }
        div[class*="st-key-report_box_"] [data-testid="stExpander"] summary {
          border-radius: 999px !important;
          padding: 11px 22px !important;
          color: #fecaca !important;
          font-weight: 500 !important;
          letter-spacing: 0.01em !important;
        }
        div[class*="st-key-report_box_"] [data-testid="stExpander"] summary p {
          color: #fecaca !important;
          font-size: 14px !important;
          font-weight: 500 !important;
        }
        div[class*="st-key-report_box_"] [data-testid="stExpander"] summary svg {
          color: #f87171 !important;
        }
        div[class*="st-key-report_box_"] [data-testid="stFormSubmitButton"] button {
          border-radius: 999px !important;
          background: rgba(239, 68, 68, 0.22) !important;
          border: 1px solid rgba(248, 113, 113, 0.52) !important;
          color: #fee2e2 !important;
          padding: 8px 24px !important;
          font-weight: 500 !important;
          box-shadow: 0 0 16px rgba(239, 68, 68, 0.18) !important;
          transition: all 0.18s ease !important;
        }
        div[class*="st-key-report_box_"] [data-testid="stFormSubmitButton"] button:hover {
          background: rgba(239, 68, 68, 0.34) !important;
          border-color: rgba(252, 165, 165, 0.80) !important;
          box-shadow: 0 0 24px rgba(239, 68, 68, 0.34) !important;
          transform: translateY(-1px) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.container(key=f"report_box_{safe_job}"):
      with st.expander("🚩 รายงานโจทย์ผิด", expanded=bool(flash)):
        if flash:
            (st.success if flash[0] == "ok" else st.info)(flash[1])
        st.caption(
            "เจอโจทย์หรือเฉลยผิด บอกเราได้ ระบบไม่เก็บชื่อ อีเมล หรือข้อมูลที่ระบุตัวตน "
            "กรุณาอย่าพิมพ์ข้อมูลส่วนตัว (ชื่อ เบอร์โทร ไลน์ โรงเรียน) ลงในช่องรายละเอียด"
        )
        if len(sent) >= _MAX_REPORTS_PER_SESSION:
            st.info("ขอบคุณที่ช่วยรายงาน รอบนี้ส่งครบจำนวนสูงสุดแล้ว")
            return
        fkey = f"{safe_job}_{nonce}"
        with st.form(key=f"report_form_{fkey}", clear_on_submit=True, border=False):
            if mode_val == "question" or len(items) == 1:
                idx = 0
            else:
                labels = [
                    f"ข้อ {q.get('slot_number', i + 1)} • {q.get('chapter_th') or q.get('chapter_id') or ''}"
                    for i, q in enumerate(items)
                ]
                idx = st.selectbox(
                    "ข้อที่มีปัญหา", range(len(items)), format_func=lambda i: labels[i], key=f"report_item_{fkey}"
                )
            category = st.selectbox("ปัญหาที่พบ", CATEGORIES, key=f"report_cat_{fkey}")
            comment = st.text_area(
                "ผิดตรงไหน (ไม่บังคับ)",
                max_chars=COMMENT_MAX,
                placeholder="เช่น บรรทัดที่ 3 ของวิธีทำ คูณ 2 หายไป คำตอบที่ถูกควรเป็น 12",
                key=f"report_comment_{fkey}",
            )
            submitted = st.form_submit_button("ส่งรายงาน")

        if submitted:
            q = items[int(idx)]
            slot = q.get("slot_number", int(idx) + 1)
            item_key = f"{job_key}#{slot}#{category}"
            if item_key in sent:
                st.session_state.report_flash = ("info", "รายงานข้อนี้ในหัวข้อนี้ไปแล้ว ขอบคุณครับ")
                st.session_state.report_form_nonce = nonce + 1
                st.rerun()
            try:
                record_report(
                    category=category,
                    comment=comment,
                    mode=mode_val,
                    difficulty_level=diff_lv,
                    job_id=job_key,
                    slot_number=slot,
                    chapter_id=str(q.get("chapter_id") or ""),
                    chapter_th=str(q.get("chapter_th") or ""),
                    sub_skill_id=str(q.get("sub_skill_id") or ""),
                    question_format=str(q.get("question_format") or ""),
                    stem_preview=str(q.get("stem_latex") or ""),
                    provider=str(res.get("provider") or ""),
                    model=str(res.get("model") or ""),
                )
            except Exception:
                st.error("บันทึกรายงานไม่สำเร็จ ลองใหม่อีกครั้ง")
                return
            sent[item_key] = True
            st.session_state.report_flash = ("ok", f"ส่งรายงานข้อ {slot} แล้ว ขอบคุณที่ช่วยให้โจทย์ดีขึ้น")
            st.session_state.report_form_nonce = nonce + 1
            st.rerun()


_STAR_MEANING_TH = {
    1: "ต้องปรับปรุง",
    2: "พอใช้",
    3: "ดี",
    4: "ดีมาก",
    5: "ยอดเยี่ยมมาก",
}


def _render_optional_rating_bar(res: dict, label: str = "ให้คะแนนชุดนี้") -> None:
    """Centered, pro-styled optional 1-5 borderless star rating card colored by difficulty level."""
    job_key = str(res.get("job_id") or res.get("stamp") or "exam")
    safe_job = re.sub(r"[^a-zA-Z0-9_]+", "_", job_key)
    diff_lv = int(res.get("difficulty_level") or st.session_state.get("difficulty_level") or 1)
    lv_theme = LEVEL_THEMES.get(diff_lv, LEVEL_THEMES[1])
    star_color = lv_theme["bright"]
    star_accent = lv_theme["accent"]
    star_glow = lv_theme["aura"]
    star_tint = lv_theme["aura_mid"]

    rated_map = st.session_state.setdefault("rated_jobs", {})
    chosen = int(rated_map.get(job_key, 0))
    summary = get_rating_summary()

    avg_pill = (
        f'<span class="rc-avg-pill"><span class="rc-avg-star">★</span> {summary["average"]:.1f} · {summary["count"]} รีวิว</span>'
        if summary.get("count", 0) > 0
        else ""
    )
    footer_html = (
        f'<div class="rc-foot rc-foot-done">✓ บันทึกแล้ว {chosen}/5 ★ · {_STAR_MEANING_TH.get(chosen, "")}</div>'
        if chosen
        else '<div class="rc-foot">แตะดาวเพื่อให้คะแนนคุณภาพโจทย์</div>'
    )

    st.markdown(
        f"""
        <style>
        div[class*="st-key-rating_card_"] {{
          background: radial-gradient(circle at 50% 0%, {star_tint}, rgba(19, 20, 26, 0.92) 74%) !important;
          border: 1px solid rgba(255, 255, 255, 0.09) !important;
          border-radius: 28px !important;
          padding: 18px 20px 18px 20px !important;
          margin: 14px 0 12px 0 !important;
          box-shadow: 0 10px 28px rgba(0, 0, 0, 0.36), inset 0 1px 0 rgba(255, 255, 255, 0.05) !important;
        }}
        .rc-head {{
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: center;
          gap: 8px 10px;
          text-align: center;
          padding: 2px 0 6px 0;
          line-height: 1.65;
        }}
        .rc-title {{
          font-size: 14px;
          font-weight: 500;
          color: #e5e7eb;
          letter-spacing: 0.01em;
        }}
        .rc-opt {{
          font-size: 12px;
          color: #6b7280;
          font-weight: 400;
          margin-left: 4px;
        }}
        .rc-avg-pill {{
          display: inline-flex;
          align-items: center;
          gap: 4px;
          font-family: 'JetBrains Mono', 'Noto Sans Thai', monospace;
          font-size: 11.5px;
          color: #d1d5db;
          background: rgba(255, 255, 255, 0.045);
          border: 1px solid {star_accent}4d;
          border-radius: 999px;
          padding: 2px 11px;
          line-height: 1.5;
        }}
        .rc-avg-star {{
          color: {star_color};
          font-size: 12.5px;
        }}
        .rc-foot {{
          text-align: center;
          font-size: 12px;
          color: #6b7280;
          line-height: 1.6;
          margin: 2px 0 4px;
        }}
        .rc-foot-done {{
          color: {star_color};
          font-weight: 500;
        }}
        div[class*="st-key-rate_star_"] {{
          display: flex !important;
          justify-content: center !important;
          align-items: center !important;
        }}
        div[class*="st-key-rate_star_"] button {{
          background: transparent !important;
          border: none !important;
          box-shadow: none !important;
          padding: 2px 4px !important;
          min-height: 0 !important;
          height: auto !important;
          width: auto !important;
          line-height: 1.1 !important;
          transition: transform 0.16s cubic-bezier(0.22, 1, 0.36, 1), color 0.15s ease, text-shadow 0.16s ease !important;
        }}
        div[class*="st-key-rate_star_"] button p {{
          font-size: 32px !important;
          line-height: 1.15 !important;
          margin: 0 !important;
        }}
        div[class*="st-key-rate_star_off_"] button,
        div[class*="st-key-rate_star_off_"] button p {{
          color: rgba(255, 255, 255, 0.30) !important;
        }}
        div[class*="st-key-rate_star_on_"] button,
        div[class*="st-key-rate_star_on_"] button p {{
          color: {star_color} !important;
          text-shadow: 0 0 14px {star_glow}, 0 0 4px {star_accent}99 !important;
        }}
        div[class*="st-key-rate_star_"] button:hover,
        div[class*="st-key-rate_star_"] button:hover p {{
          background: transparent !important;
          border: none !important;
          color: {star_color} !important;
          text-shadow: 0 0 18px {star_glow}, 0 0 6px {star_accent}aa !important;
          transform: scale(1.20) !important;
        }}
        div[class*="st-key-rate_star_"] button:focus {{
          box-shadow: none !important;
          outline: none !important;
        }}
        div[class*="st-key-rate_star_"] button:focus-visible {{
          outline: 2px solid {star_color} !important;
          outline-offset: 2px !important;
          border-radius: 10px !important;
        }}
        /* Keep the five stars on one row on phones (Streamlit stacks columns under 640px). */
        div[class*="st-key-rating_card_"] [data-testid="stHorizontalBlock"] {{
          flex-wrap: nowrap !important;
          flex-direction: row !important;
          justify-content: center !important;
          gap: 4px !important;
        }}
        div[class*="st-key-rating_card_"] [data-testid="stColumn"] {{
          min-width: 0 !important;
          width: auto !important;
          flex: 0 0 auto !important;
        }}
        div[class*="st-key-rating_card_"] [data-testid="stColumn"]:first-child,
        div[class*="st-key-rating_card_"] [data-testid="stColumn"]:last-child {{
          display: none !important;
        }}
        div[class*="st-key-rate_star_"] button {{
          min-width: 44px !important;
          min-height: 44px !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )

    items = res.get("items") or []
    mode_val = str(res.get("mode") or "mock_test")
    stamp_val = str(res.get("stamp") or "")
    if mode_val == "question" and items:
        q0 = items[0]
        ch = str(q0.get("chapter_th") or q0.get("chapter_id") or "ข้อเดี่ยว")
        sk = str(q0.get("sub_skill_id") or "")
        item_label = f"ข้อเดี่ยว • {ch}" + (f" ({sk})" if sk else "")
        stem_preview = re.sub(r"\s+", " ", str(q0.get("stem_latex") or "")).strip()[:120]
    else:
        mode_title = hp.MODES[mode_val][1] if mode_val in hp.MODES else mode_val.upper()
        item_label = f"{mode_title} ({len(items)} ข้อ) • Level {diff_lv}" + (f" • {stamp_val}" if stamp_val else "")
        stem_preview = ""

    with st.container(key=f"rating_card_{safe_job}"):
        st.markdown(
            f'<div class="rc-head">'
            f'<span class="rc-title">{html.escape(label)}<span class="rc-opt">(ไม่บังคับ)</span></span>'
            f'{avg_pill}'
            f'</div>',
            unsafe_allow_html=True,
        )
        cols = st.columns([2.2, 0.85, 0.85, 0.85, 0.85, 0.85, 2.2], gap="small")
        for star in range(1, 6):
            is_on = star <= chosen
            glyph = "★" if is_on else "☆"
            state_tag = "on" if is_on else "off"
            with cols[star]:
                if st.button(glyph, key=f"rate_star_{state_tag}_{star}_{safe_job}"):
                    record_rating(
                        stars=star,
                        mode=mode_val,
                        difficulty_level=diff_lv,
                        job_id=job_key,
                        provider=str(res.get("provider") or ""),
                        model=str(res.get("model") or ""),
                        question_count=len(items),
                        item_label=item_label,
                        stem_preview=stem_preview,
                    )
                    rated_map[job_key] = star
                    st.rerun()
        st.markdown(footer_html, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
