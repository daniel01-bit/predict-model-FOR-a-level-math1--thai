"""Exam room and score report (Streamlit views). Logic and grading live in src/exam_session.py.

Nothing here calls an LLM, so taking, grading, reviewing and retrying an exam costs no quota.
"""

from __future__ import annotations

import html
import json
import time
from typing import Callable

import streamlit as st

from src import exam_session as es
from src.pdf_renderer import _auto_wrap_bare_latex

MODE_TITLES = {"question": "QUESTION", "mini_test": "MINI-TEST", "mock_test": "MOCK-TEST"}


def exam_title(res: dict) -> str:
    return "ชุดตัวอย่าง" if res.get("source") == "sample" else MODE_TITLES.get(res["mode"], res["mode"])


def _clock(seconds: int) -> str:
    h, rest = divmod(max(0, int(seconds)), 3600)
    m, s = divmod(rest, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _css(theme: dict) -> None:
    accent, bright = theme["accent"], theme["bright"]
    st.markdown(
        f"""
<style>
  [data-testid="stLayoutWrapper"]:has(> .st-key-exambar) {{ position: sticky; top: 8px; z-index: 50; }}
  .st-key-exambar {{
    background: rgba(12, 13, 17, 0.96);
    border: 1px solid rgba(255,255,255,0.12); border-radius: 20px;
    padding: 8px 10px 8px 16px !important;
  }}
  .st-key-exambar [data-testid="stIFrame"] {{ display: block; }}
  .st-key-exambar [data-testid="stMarkdownContainer"] {{ margin-bottom: 0 !important; }}
  .ex-progress {{ font-size: 13.5px; color: #d1d5db; white-space: nowrap; }}
  .ex-progress b {{ color: #fff; font-weight: 600; }}
  /* Question grid: green-ish = answered, dashed = blank, amber = flagged */
  .st-key-exgrid {{ gap: 8px !important; }}
  .st-key-exgrid button {{
    width: 44px !important; min-width: 44px !important; min-height: 44px !important; padding: 0 !important;
    border-radius: 12px !important; background: transparent !important;
    border: 1px dashed rgba(255,255,255,0.26) !important; color: #d1d5db !important;
  }}
  .st-key-exgrid [class*="st-key-nav_done"] button {{
    background: {accent}40 !important; border: 1px solid {accent} !important; color: #fff !important;
  }}
  .st-key-exgrid [class*="_flag_"] button {{
    border: 1px solid #fbbf24 !important; box-shadow: inset 0 -4px 0 #fbbf24 !important;
  }}
  .st-key-exgrid [class*="_here_"] button {{ outline: 2px solid #f8fafc !important; outline-offset: 2px; }}
  .st-key-exnav [data-testid="stHorizontalBlock"] {{ flex-wrap: nowrap !important; gap: 8px !important; }}
  .st-key-exnav [data-testid="stColumn"] {{ min-width: 0 !important; flex: 1 1 0 !important; width: auto !important; }}
  .st-key-exnav button {{ min-height: 46px !important; }}

  .rp-card {{
    background: radial-gradient(circle at 50% 0%, {theme['aura_mid']}, rgba(19,20,26,0.94) 72%);
    border: 1px solid rgba(255,255,255,0.11); border-radius: 26px; padding: 24px 22px 20px; text-align: center; margin-bottom: 16px;
  }}
  .rp-label {{ font-size: 13.5px; color: #9ca3af; }}
  .rp-score {{ font-size: 60px; line-height: 1.15; font-weight: 600; color: {bright}; letter-spacing: -0.03em; }}
  .rp-score small {{ font-size: 24px; color: #9ca3af; font-weight: 500; letter-spacing: 0; }}
  .rp-tiles {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-top: 16px; }}
  .rp-tile {{ background: rgba(255,255,255,0.04); border-radius: 14px; padding: 10px 4px; }}
  .rp-tile b {{ display: block; font-size: 19px; font-weight: 600; color: #f3f4f6; }}
  .rp-tile span {{ font-size: 12px; color: #9ca3af; }}
  .rp-note {{ margin-top: 12px; font-size: 12.5px; color: #9ca3af; }}
  .rp-ch {{ display: grid; grid-template-columns: minmax(0, 1fr) 110px 64px; gap: 12px; align-items: center;
    padding: 9px 0; border-bottom: 1px solid rgba(255,255,255,0.06); font-size: 14px; }}
  .rp-track {{ height: 8px; border-radius: 99px; background: rgba(255,255,255,0.10); overflow: hidden; }}
  .rp-fill {{ height: 100%; border-radius: 99px; background: {accent}; }}
  .rp-num {{ text-align: right; color: #d1d5db; font-variant-numeric: tabular-nums; }}
</style>
        """,
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------ exam room
def _timer_html(deadline: float) -> str:
    """Countdown drawn by the browser. The HTML depends only on the deadline, so reruns do not reload it."""
    return f"""<!DOCTYPE html><html lang="th"><head><meta charset="utf-8"><style>
html,body{{margin:0;height:100%;background:transparent}}
#t{{font:600 21px/36px ui-monospace,'JetBrains Mono',Consolas,monospace;color:#f3f4f6;font-variant-numeric:tabular-nums}}
#t.low{{color:#fbbf24}}#t.end{{color:#f87171}}</style></head><body><div id="t" role="timer" aria-label="เวลาที่เหลือ"></div>
<script>
const end={json.dumps(int(deadline * 1000))},el=document.getElementById("t");
function draw(){{const s=Math.max(0,Math.round((end-Date.now())/1000)),h=Math.floor(s/3600),m=Math.floor(s%3600/60),p=n=>String(n).padStart(2,"0");
el.textContent=(h?h+":"+p(m):m)+":"+p(s%60);el.className=s<=60?"end":s<=300?"low":""}}
draw();setInterval(draw,500);
</script></body></html>"""


@st.fragment(run_every=3)
def _deadline_watch(attempt: dict) -> None:
    """The server, not the browser clock, decides when time is up."""
    if es.is_expired(attempt):
        es.submit(attempt)
        st.session_state.exam_timeup = True
        st.rerun()


def _save_answer(attempt: dict, slot: int, key: str) -> None:
    val = st.session_state.get(key)
    if val in (None, "") or not str(val).strip():
        attempt["answers"].pop(slot, None)
    else:
        attempt["answers"][slot] = str(val).strip()


def _clear_answer(attempt: dict, slot: int, key: str) -> None:
    attempt["answers"].pop(slot, None)
    st.session_state[key] = None


def _go(attempt: dict, idx: int) -> None:
    attempt["idx"] = max(0, min(len(attempt["slots"]) - 1, idx))


def _toggle_flag(attempt: dict, slot: int) -> None:
    (attempt["flags"].remove if slot in attempt["flags"] else attempt["flags"].append)(slot)


@st.dialog("ส่งคำตอบ")
def _confirm_submit(attempt: dict) -> None:
    left = len(attempt["slots"]) - es.answered_count(attempt)
    if left:
        st.markdown(f"ยังไม่ได้ตอบ **{left} ข้อ** ส่งตอนนี้ข้อที่เว้นไว้จะได้ 0 คะแนน")
    else:
        st.markdown("ตอบครบทุกข้อแล้ว ส่งแล้วจะกลับมาแก้คำตอบไม่ได้")
    if attempt["flags"]:
        st.caption("ข้อที่ปักธงไว้: " + ", ".join(str(s) for s in sorted(attempt["flags"])))
    c1, c2 = st.columns(2)
    if c1.button("ทำต่อ", width="stretch", key="submit_no"):
        st.rerun()
    if c2.button("ส่งและดูคะแนน", type="primary", width="stretch", key="submit_yes"):
        es.submit(attempt)
        st.rerun()


def render_exam_room(res: dict, theme: dict, iframe: Callable[[str, int], None]) -> None:
    """One question at a time, with a countdown, flags and a question grid."""
    attempt = res["attempt"]
    items = {q["slot_number"]: q for q in res["items"]}
    slots = attempt["slots"]
    idx = max(0, min(len(slots) - 1, attempt["idx"]))
    slot = slots[idx]
    q = items[slot]
    _css(theme)

    with st.container(key="exambar", horizontal=True, vertical_alignment="center", horizontal_alignment="distribute", wrap=False):
        if attempt["deadline"]:
            with st.container(width=100):
                iframe(_timer_html(attempt["deadline"]), 38)
        st.markdown(
            f'<div class="ex-progress">ตอบแล้ว <b>{es.answered_count(attempt)}</b>/{len(slots)}</div>', unsafe_allow_html=True
        )
        if st.button("ส่งคำตอบ", key="exam_submit", type="primary"):
            _confirm_submit(attempt)
    if attempt["deadline"]:
        _deadline_watch(attempt)

    mcq = q["question_format"] == "mcq_5"
    with st.container(key="qcard"):
        st.markdown(
            f"""
<div class="diff-meta-row q-meta">
  <span class="q-chapter"><strong>ข้อ {slot}</strong><span class="q-format">{html.escape(str(q.get('chapter_th') or q['chapter_id']))}</span></span>
  <span class="diff-chip">{es.POINTS[q['question_format']]} คะแนน</span>
</div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(_auto_wrap_bare_latex(q["stem_latex"]))
        key = f"ans_{attempt['attempt_id']}_{slot}"
        saved = attempt["answers"].get(slot)
        if key not in st.session_state and saved is not None:
            st.session_state[key] = int(saved) if mcq else saved
        if mcq:
            choices = [_auto_wrap_bare_latex(c, is_choice=True) for c in q["choices_latex"]]
            st.radio(
                "เลือกคำตอบ",
                options=list(range(1, len(choices) + 1)),
                format_func=lambda i: f"{i}.  {choices[i - 1]}",
                index=None,
                key=key,
                on_change=_save_answer,
                args=(attempt, slot, key),
            )
        else:
            st.text_input(
                "พิมพ์คำตอบเป็นตัวเลข (0 – 9999.99)", key=key, on_change=_save_answer, args=(attempt, slot, key)
            )
            if saved and es.parse_number(saved) is None:
                st.warning("คำตอบนี้ไม่ใช่ตัวเลข ใส่เฉพาะตัวเลข เช่น 12.5")

    with st.container(key="exnav"):
        c1, c2, c3 = st.columns(3)
        c1.button("← ก่อนหน้า", width="stretch", key="ex_prev", disabled=idx == 0, on_click=_go, args=(attempt, idx - 1))
        flagged = slot in attempt["flags"]
        c2.button(
            "เอาธงออก" if flagged else "🚩 ปักธง", width="stretch", key="ex_flag",
            help="ทำเครื่องหมายไว้กลับมาดูทีหลัง", on_click=_toggle_flag, args=(attempt, slot),
        )
        c3.button("ถัดไป →", width="stretch", key="ex_next", disabled=idx == len(slots) - 1, on_click=_go, args=(attempt, idx + 1))

    with st.container(key="exgrid", horizontal=True):
        for i, s in enumerate(slots):
            tags = "done" if attempt["answers"].get(s) else "blank"
            tags += "_flag" if s in attempt["flags"] else ""
            tags += "_here" if i == idx else ""
            st.button(str(s), key=f"nav_{tags}_{s}", on_click=_go, args=(attempt, i))

    with st.container(horizontal=True):
        if mcq and saved:
            st.button("ล้างคำตอบข้อนี้", key="ex_clear", on_click=_clear_answer, args=(attempt, slot, key))
        if st.button("← พักไว้ก่อน", key="back_from_exam"):
            st.session_state.view = "home"
            st.session_state.difficulty_level = 1
            st.rerun()
    if attempt["deadline"]:
        st.caption("เวลาเดินต่อแม้ออกจากหน้านี้ เหมือนห้องสอบจริง คำตอบถูกเก็บทุกครั้งที่กด แต่จะหายถ้าปิดหรือรีเฟรชแท็บ")
    else:
        st.caption("คำตอบถูกเก็บทุกครั้งที่กด แต่จะหายถ้าปิดหรือรีเฟรชแท็บ")


# ------------------------------------------------------------------ score report
def _answer_text(q: dict, ans: str | None) -> str:
    if ans in (None, ""):
        return "ไม่ได้ตอบ"
    if q["question_format"] == "mcq_5":
        return f"ข้อ {ans})  {_auto_wrap_bare_latex(q['choices_latex'][int(ans) - 1], is_choice=True)}"
    return str(ans).replace("$", "")


def start_attempt(res: dict, minutes: int | None, slots: list[int] | None = None) -> None:
    old = res.get("attempt")
    if old and old["status"] == "submitted":
        g = es.grade(res["items"], old)
        res.setdefault("history", []).append((g["score"], g["max"]))
    res["attempt"] = es.new_attempt(res["items"], minutes, slots=slots)
    st.session_state.view = "exam"
    st.rerun()


def render_report(res: dict, theme: dict, can_generate: bool, on_practice: Callable[[str], None]) -> None:
    """Score, per-chapter breakdown (weakest first) and a review of each question."""
    attempt = res["attempt"]
    g = es.grade(res["items"], attempt)
    _css(theme)
    if st.session_state.pop("exam_timeup", False):
        st.warning("หมดเวลา ระบบส่งคำตอบให้แล้ว")
    past = res.get("history") or []
    history = f'<div class="rp-note">รอบก่อนหน้า: {" · ".join(f"{s}/{m}" for s, m in past[-5:])}</div>' if past else ""
    st.markdown(
        f"""
<div class="rp-card">
  <div class="rp-label">{html.escape(exam_title(res))} · {len(g['rows'])} ข้อ</div>
  <div class="rp-score">{g['score']}<small> / {g['max']} คะแนน</small></div>
  <div class="rp-tiles">
    <div class="rp-tile"><b>{g['correct']}</b><span>ถูก</span></div>
    <div class="rp-tile"><b>{g['wrong']}</b><span>ผิด</span></div>
    <div class="rp-tile"><b>{g['blank']}</b><span>ไม่ได้ตอบ</span></div>
    <div class="rp-tile"><b>{_clock(g['seconds'])}</b><span>เวลาที่ใช้</span></div>
  </div>{history}
</div>
        """,
        unsafe_allow_html=True,
    )

    missed = [r["slot"] for r in g["rows"] if r["state"] != "correct"]
    c1, c2 = st.columns(2)
    if missed and c1.button(f"ทำซ้ำเฉพาะ {len(missed)} ข้อที่พลาด", type="primary", width="stretch", key="retry_missed"):
        start_attempt(res, None, slots=missed)
    if c2.button("ทำใหม่ทั้งชุด (จับเวลา)", width="stretch", key="retry_all"):
        start_attempt(res, es.DURATION_MIN[res["mode"]])

    st.markdown("#### คะแนนแยกตามบท")
    st.markdown(
        '<div style="margin-bottom:20px">'
        + "".join(
            f'<div class="rp-ch"><span>{html.escape(c["chapter_th"])}</span>'
            f'<div class="rp-track"><div class="rp-fill" style="width:{c["got"] / c["max"] * 100:.0f}%"></div></div>'
            f'<span class="rp-num">{c["correct"]}/{c["total"]} ข้อ</span></div>'
            for c in g["by_chapter"]
        )
        + "</div>",
        unsafe_allow_html=True,
    )
    weak = [c for c in g["by_chapter"] if c["got"] < c["max"]][:3]
    if weak:
        st.markdown("**ฝึกบทที่พลาดด้วยโจทย์ใหม่**")
        for c in weak:
            if st.button(
                f"{c['chapter_th']} · 1 ข้อ ใช้โควตา AI", key=f"practice_{c['chapter_id']}", width="stretch",
                disabled=not can_generate, help=None if can_generate else "ใส่ API Key ก่อน",
            ):
                on_practice(c["chapter_id"])
        if not can_generate:
            st.caption("ต้องใส่ API Key ก่อนจึงจะสร้างโจทย์ใหม่ได้ (Gemini ขอฟรีได้)")

    st.markdown("#### ดูเฉลยรายข้อ")
    show = st.segmented_control(
        "แสดง", ["ข้อที่พลาด", "ทุกข้อ"], default="ข้อที่พลาด" if missed else "ทุกข้อ",
        key=f"review_{attempt['attempt_id']}", label_visibility="collapsed",
    )
    marks = {"correct": "✅", "wrong": "❌", "blank": "⬜"}
    words = {"correct": "ถูก", "wrong": "ผิด", "blank": "ไม่ได้ตอบ"}
    for r in g["rows"]:
        if show != "ทุกข้อ" and r["state"] == "correct":
            continue
        q = r["item"]
        with st.expander(f"{marks[r['state']]} ข้อ {r['slot']} · {q.get('chapter_th') or q['chapter_id']} · {words[r['state']]}"):
            st.markdown(_auto_wrap_bare_latex(q["stem_latex"]))
            st.markdown(f"**คำตอบของคุณ:** {_answer_text(q, r['answer'])}")
            st.markdown(f"**เฉลย:** {_answer_text(q, q['answer'])}")
            st.markdown(f"**วิธีทำ:** {_auto_wrap_bare_latex(q.get('solution_steps_th') or '-')}")
            if q.get("key_trap"):
                st.caption(f"จุดหลอกที่ต้องระวัง: {_auto_wrap_bare_latex(q['key_trap'])}")


def exam_status(res: dict) -> str:
    """One short line for the home screen."""
    att = res.get("attempt")
    if not att:
        return "ยังไม่ได้ทำ"
    if att["status"] == "doing" and not es.is_expired(att):
        left = f" · เหลือ {max(1, int((att['deadline'] - time.time()) // 60))} นาที" if att["deadline"] else ""
        return f"ทำค้างไว้ {es.answered_count(att)}/{len(att['slots'])}{left}"
    g = es.grade(res["items"], att)
    return f"{g['score']}/{g['max']} คะแนน"
