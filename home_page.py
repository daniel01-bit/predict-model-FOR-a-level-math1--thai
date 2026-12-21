"""Home page of the Streamlit app: greeting, mode pills that open in place, a warm-up question, and the lower strip.

Everything on this page works without an LLM call; only the "สร้างข้อสอบ" button starts one, through
the `request_generation` callback given by streamlit_app.py.
"""

from __future__ import annotations

import html
import json
import random
from collections import Counter
from pathlib import Path
from typing import Callable
from urllib.parse import quote

import streamlit as st

from exam_page import exam_status, exam_title
from src import exam_session as es
from src.pdf_renderer import _auto_wrap_bare_latex
from src.schema import load_syllabus

ROOT = Path(__file__).resolve().parent
FROZEN_FORECAST = ROOT / "results" / "forecast_2570" / "prediction_frozen.json"
EXAM_METADATA = ROOT / "data" / "metadata" / "exam_metadata.jsonl"

LANG_TH = {
    "TH": "ไทย", "DE": "เยอรมัน", "EN": "อังกฤษ", "FR": "ฝรั่งเศส", "RU": "รัสเซีย", "ZH": "จีน", "JA": "ญี่ปุ่น",
}

# (language, greeting, Thai meaning). 7 languages x 3, shown while no mode is open.
GREETINGS = [
    ("TH", "เราจะเริ่มจากตรงไหนก่อนดี", ""),
    ("TH", "พร้อมลุยข้อสอบ A-Level คณิต 1 วันนี้ไหม", ""),
    ("TH", "เลือกโหมดด้านล่าง แล้วมาวัดฝีมือกันเลย", ""),
    ("DE", "Wo sollen wir anfangen?", "เราจะเริ่มจากตรงไหนดี"),
    ("DE", "Bereit für die nächste Mathe-Challenge?", "พร้อมสำหรับโจทย์ท้าทายข้อต่อไปหรือยัง"),
    ("DE", "Lass uns heute eine neue Prüfung simulieren", "วันนี้มาลองข้อสอบจำลองชุดใหม่กัน"),
    ("EN", "Where should we start?", "เราจะเริ่มจากตรงไหนดี"),
    ("EN", "Ready to tackle A-Level Math today?", "วันนี้พร้อมลุยคณิต A-Level หรือยัง"),
    ("EN", "Pick a test mode and let's begin", "เลือกโหมดแล้วเริ่มกันเลย"),
    ("FR", "Par où commençons-nous ?", "เราจะเริ่มจากตรงไหนดี"),
    ("FR", "Prêt pour un défi de mathématiques ?", "พร้อมรับคำท้าคณิตศาสตร์หรือยัง"),
    ("FR", "Choisis un mode d'examen pour démarrer", "เลือกโหมดข้อสอบเพื่อเริ่ม"),
    ("RU", "С чего начнём сегодня?", "วันนี้เริ่มจากอะไรดี"),
    ("RU", "Готовы решить новый тест по математике?", "พร้อมทำข้อสอบคณิตชุดใหม่หรือยัง"),
    ("RU", "Выберите режим и приступим к задаче", "เลือกโหมดแล้วลงมือทำโจทย์กัน"),
    ("ZH", "我们从哪里开始？", "เราจะเริ่มจากตรงไหนดี"),
    ("ZH", "准备好挑战今天的数学模拟题了吗？", "พร้อมท้าข้อสอบจำลองคณิตของวันนี้หรือยัง"),
    ("ZH", "选一种模式，马上开始演练", "เลือกโหมดแล้วเริ่มฝึกได้ทันที"),
    ("JA", "どこから始めましょうか？", "เราจะเริ่มจากตรงไหนดี"),
    ("JA", "今日の数学模試に挑戦しますか？", "วันนี้จะลองข้อสอบจำลองคณิตไหม"),
    ("JA", "モードを選んで始めましょう", "เลือกโหมดแล้วเริ่มกันเลย"),
]

# Shown once a mode is open and the student is choosing a level.
CHALLENGE_GREETINGS = [
    ("TH", "แน่จริงก็เลื่อนไป Level 3 สิ", ""),
    ("TH", "ไหวแค่ไหน... ลองเลือกระดับความโหดดูเลย", ""),
    ("TH", "กล้าท้าชนโจทย์คัดแยกคะแนนไหมล่ะ", ""),
    ("DE", "Traust du dich an Level 3 heran?", "กล้าลองระดับ 3 ไหม"),
    ("DE", "Wie hart darf die Prüfung heute sein?", "วันนี้อยากได้ข้อสอบโหดแค่ไหน"),
    ("DE", "Zeig mir, was du wirklich draufhast", "แสดงให้เห็นหน่อยว่าทำได้แค่ไหน"),
    ("EN", "Dare to slide it all the way to Level 3?", "กล้าเลื่อนไปจนถึงระดับ 3 ไหม"),
    ("EN", "How tough do you think you are?", "คิดว่าตัวเองแกร่งแค่ไหน"),
    ("EN", "Pick your pain. Prove your math.", "เลือกความโหด แล้วพิสูจน์ฝีมือคณิต"),
    ("FR", "Oses-tu tenter le niveau 3 ?", "กล้าลองระดับ 3 ไหม"),
    ("FR", "Jusqu'où iras-tu dans la difficulté ?", "จะไปได้ไกลแค่ไหนบนความยากนี้"),
    ("FR", "Montre-moi ce que tu vaux vraiment", "แสดงฝีมือที่แท้จริงให้ดูหน่อย"),
    ("RU", "Рискнёшь выбрать 3-й уровень?", "กล้าเสี่ยงเลือกระดับ 3 ไหม"),
    ("RU", "Насколько сложные задачи ты потянешь?", "รับโจทย์ยากได้แค่ไหน"),
    ("RU", "Докажи, что тебе это по зубам", "พิสูจน์สิว่าคุณเอาอยู่"),
    ("ZH", "敢直接拉到 Level 3 挑战吗？", "กล้าข้ามไปท้าระดับ 3 เลยไหม"),
    ("ZH", "你的数学极限到底在哪里？", "ขีดจำกัดคณิตของคุณอยู่ตรงไหน"),
    ("ZH", "选个难度，看看你有多强", "เลือกระดับ แล้วดูว่าคุณเก่งแค่ไหน"),
    ("JA", "レベル3に挑む覚悟はあるか？", "กล้าท้าระดับ 3 ไหม"),
    ("JA", "どこまで本気を出せるかな？", "จะเอาจริงได้แค่ไหน"),
    ("JA", "難易度を選んで、実力を証明しろ", "เลือกระดับ แล้วพิสูจน์ฝีมือ"),
]

# mode id -> (button key, name, description, number of questions)
MODES = {
    "question": ("pill_question", "QUESTION", "ฝึกทีละข้อ เลือกบทเองหรือสุ่ม", 1),
    "mini_test": ("pill_mini", "MINI-TEST", "15 ข้อ กระจายหลายบท", 15),
    "mock_test": ("pill_mock", "MOCK-TEST", "30 ข้อ เต็มชุดตามแนวที่ทำนายปี 2570", 30),
}

LEVELS = {1: "ยากเท่าข้อสอบจริง", 2: "ยากขึ้น 50% คิดหลายขั้น", 3: "ยากขึ้น 125% มีกับดัก"}

# Per level: accent, bright text accent, tint of the open pill.
COLORS = {1: ("#84a94d", "#b7d67f", "#151812"), 2: ("#a855f7", "#d3a6fb", "#17121d"), 3: ("#ef4444", "#fca5a5", "#1c1111")}
AURAS = {
    1: ("rgba(74,134,52,.46)", "rgba(38,72,28,.25)"),
    2: ("rgba(139,92,246,.46)", "rgba(88,28,135,.25)"),
    3: ("rgba(220,38,38,.46)", "rgba(127,29,29,.25)"),
}
DIM = "#5d6356"
INK = "#0b0d08"

# Warm-up questions: slot number in data/sample_exam.json -> one-line reason. The question, choices and
# answer come from that file.
WARM_UPS = {
    4: "g(3) = 13 และ f⁻¹(7) = 3 รวมได้ 16",
    9: "พจน์แรกคือ 3 ผลต่างร่วมคือ 4 ผลบวกจึงได้ 820",
    3: "เหลือแค่ 4 กับ 5 รวมได้ 9",
}


# ------------------------------------------------------------------ answer bubbles
def bubbles(total: int, filled: int, color: str, ring: str) -> tuple[str, int, int]:
    """Answer-sheet bubbles, 15 a row, as a CSS image. Returns (url(...), width, height)."""
    cols, rows = min(total, 15), (total + 14) // 15
    dots = "".join(
        f'<circle cx="{6 + 17 * (i % 15)}" cy="{6 + 19 * (i // 15)}" r="5.25" '
        f'fill="{color if i < filled else "none"}" stroke="{color if i < filled else ring}" stroke-width="1.5"/>'
        for i in range(total)
    )
    w, h = 17 * cols - 5, 19 * rows - 7
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}">{dots}</svg>'
    return f'url("data:image/svg+xml,{quote(svg)}")', w, h


def _bubble_css(selector: str, total: int, filled: int, color: str, ring: str) -> str:
    image, w, h = bubbles(total, filled, color, ring)
    return (
        f'{selector}{{content:"";flex:none;width:{w}px;height:{h}px;'
        f"background:{image} no-repeat;padding:0;border:0;border-radius:0}}"
    )


# ------------------------------------------------------------------ styles
def _inject_css(level: int, open_mode: str | None) -> None:
    ac, br, tint = COLORS[level]
    pills = []
    for mode, (key, _name, _desc, n) in MODES.items():
        btn = f".stApp .st-key-{key} button"
        is_open = mode == open_mode
        pills.append(_bubble_css(f"{btn}::after", n, n if is_open else 0, ac, DIM))
        if is_open:
            pills.append(f".stApp .st-key-box_{mode}{{border-color:{ac};background:{tint}}}")
        else:
            pills.append(_bubble_css(f"{btn}:hover::after", n, 0, ac, ac))
    go = ".stApp .st-key-pill_sample button"
    pills.append(_bubble_css(f"{go}::after", 15, 0, INK, INK) + _bubble_css(f"{go}:hover::after", 15, 15, INK, INK))
    st.html(
        """<style>
@import url('https://fonts.googleapis.com/css2?family=Anuphan:wght@400;500;600;700&family=Inter:wght@400;500;600&display=swap');
.stApp{--ac:%s;--br:%s;--ink:#f3f4f0;--mu:#a6ab9e;--ln:#2b2f27;--sf:#111310;--dim:%s}
"""
        % (ac, br, DIM)
        + _CSS
        + "".join(pills)
        + "</style>"
    )
    st.markdown(
        "".join(
            f'<div class="aura{" on" if lv == level else ""}" style="background:radial-gradient(ellipse 72% 42% at 50% 106%,'
            f'{a} 0%,{b} 45%,rgba(0,0,0,0) 78%)"></div>'
            for lv, (a, b) in AURAS.items()
        ),
        unsafe_allow_html=True,
    )


_CSS = """
.stApp::before{content:none!important}
.stApp .block-container{max-width:1180px!important;padding:18px 24px 80px!important}
.stApp .block-container,.stApp .block-container :is(p,h1,h2,label,button,input){font-family:Anuphan,Inter,'Noto Sans Thai',system-ui,sans-serif!important}
.stApp .block-container .katex *{font-family:inherit}
.aura{position:fixed;inset:0;z-index:-1;pointer-events:none;opacity:0;transition:opacity .7s}.aura.on{opacity:1}
[data-testid="stElementContainer"]:has(.aura){position:absolute;width:0!important;height:0}
.stApp .block-container [data-testid="stMarkdownContainer"]{margin-bottom:0}
.stApp .hm h2{font-size:22px!important;line-height:1.3!important;font-weight:600!important;padding:0!important;margin:0!important;color:var(--ink)}
.stApp .hm p{margin:0;font-size:16px;line-height:1.55;color:var(--mu)}
.stApp .block-container button:focus-visible{outline:2px solid var(--br)!important;outline-offset:3px!important}

/* top bar */
.stApp .st-key-hbar{gap:10px;align-items:center}
.stApp .st-key-hbar .st-key-open_guide_btn{position:static!important}
.stApp .st-key-hbar button,.stApp .st-key-home_more button,.stApp .st-key-open_saved button{min-height:44px!important;padding:0 20px!important;border-radius:99px!important;border:1px solid var(--ln)!important;background:var(--sf)!important;color:var(--ink)!important;font-size:16px!important;font-weight:400!important;box-shadow:none!important;white-space:nowrap;transform:none!important}
.stApp .st-key-hbar button p,.stApp .st-key-home_more button p,.stApp .st-key-open_saved button p{font-size:16px;color:inherit}
.stApp .st-key-hbar button:hover,.stApp .st-key-home_more button:hover,.stApp .st-key-open_saved button:hover{border-color:var(--ac)!important;background:var(--sf)!important}
.stApp .st-key-hbar>:last-child{margin-left:auto}

/* columns */
.stApp .st-key-home_main>[data-testid="stLayoutWrapper"]>[data-testid="stHorizontalBlock"],.stApp .st-key-home_main>[data-testid="stHorizontalBlock"]{gap:32px}
.stApp .st-key-modes{gap:14px}

/* mode pills */
.stApp [class*="st-key-box_"]{border:1px solid var(--ln);background:var(--sf);border-radius:48px;gap:0;transition:border-color .2s,background .2s}
.stApp [class*="st-key-box_"]:hover{border-color:var(--dim)}
.stApp .st-key-modes [class*="st-key-pill_"]{max-width:none!important;margin:0!important;width:100%}
.stApp .st-key-modes [class*="st-key-pill_"] button{min-height:96px!important;padding:18px 32px!important;border:0!important;border-radius:48px!important;background:none!important;box-shadow:none!important;transform:none!important;display:flex!important;gap:20px!important;align-items:center!important;justify-content:space-between!important}
.stApp .st-key-modes [class*="st-key-pill_"] button>div{flex:1 1 auto!important;min-width:0;justify-content:flex-start}
.stApp .st-key-modes [class*="st-key-pill_"] button p{font-size:16px!important;line-height:1.55!important;color:var(--mu)!important;white-space:pre-line!important;text-align:left!important}
.stApp .st-key-modes [class*="st-key-pill_"] button p::first-line{font-size:19px!important;font-weight:600!important;letter-spacing:.03em!important;color:var(--ink)!important}
.stApp .st-key-box_sample,.stApp .st-key-box_sample:hover{background:#84a94d;border-color:#84a94d}
.stApp .st-key-box_sample:hover{background:#94ba5b}
.stApp .st-key-modes .st-key-pill_sample button p{color:#1d260f!important}
.stApp .st-key-modes .st-key-pill_sample button p::first-line{color:#0b0d08!important}
.stApp [class*="st-key-in_"]{padding:4px 32px 28px;gap:16px}
.stApp .st-key-level_pick [data-testid="stButtonGroup"]>div{display:grid!important;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px!important;width:100%}
.stApp .st-key-level_pick button{width:100%!important;height:auto!important;min-height:72px!important;margin:0!important;padding:12px 18px!important;border:1px solid var(--ln)!important;border-radius:26px!important;background:#000!important;justify-content:flex-start!important;text-align:left!important}
.stApp .st-key-level_pick button>div{width:100%;justify-content:flex-start!important}
.stApp .st-key-level_pick button:hover{border-color:var(--dim)!important}
.stApp .st-key-level_pick button p{white-space:pre-line!important;text-align:left;font-size:14px!important;line-height:1.55;color:var(--mu)!important}
.stApp .st-key-level_pick button p strong{font-size:16px;font-weight:600;color:var(--ink)}
.stApp .st-key-level_pick button:is([aria-checked="true"],[data-testid$="Active"]){border-color:var(--ac)!important;box-shadow:inset 0 0 0 1px var(--ac)!important}
.stApp .st-key-chapter_choice label p{font-size:14px;color:var(--mu)}
.stApp .st-key-chapter_choice [data-testid="stSelectbox"]>div>div{min-height:48px!important;background:#000!important;border-color:var(--ln)!important;font-size:16px!important}
.stApp [class*="st-key-start_"] button{min-height:54px!important;border:0!important;background:var(--ac)!important;color:#0b0d08!important}
.stApp [class*="st-key-start_"] button p{font-size:17px!important;font-weight:600!important;color:#0b0d08!important}
.stApp [class*="st-key-start_"] button:hover{background:var(--br)!important}

/* warm-up card */
.stApp .st-key-warm{border:1px solid var(--ln);background:var(--sf);border-radius:36px;padding:26px 28px;gap:16px}
.stApp .st-key-warm_head{gap:8px;align-items:center;justify-content:space-between}
.stApp .st-key-warm_next button{min-height:44px!important;padding:0!important;border:0!important;background:none!important}
.stApp .st-key-warm_next button p{font-size:16px;color:var(--br)}
.stApp .st-key-warm_stem{min-height:82px}
.stApp .st-key-warm_stem p{font-size:16px;line-height:1.7}
.stApp .st-key-warm_ops{gap:4px}
.stApp .st-key-warm_ops button{min-height:46px!important;padding:0 14px 0 6px!important;border:0!important;border-radius:99px!important;background:none!important;display:flex!important;gap:12px!important;justify-content:flex-start!important}
.stApp .st-key-warm_ops button:hover{background:#1b1f17!important}
.stApp .st-key-warm_ops button>div{flex:1 1 auto!important;justify-content:flex-start}
.stApp .st-key-warm_ops button p{font-size:16px;text-align:left}
.stApp .st-key-warm_ops button::before{box-sizing:border-box;width:34px;height:34px;flex:none;border-radius:50%;border:1.5px solid var(--dim);display:grid;place-items:center;font-size:15px;font-weight:500}
.stApp .st-key-warm_ops button::after{font-size:14px;white-space:nowrap;flex:none}

/* lower strip */
.stApp .st-key-home_low{margin-top:36px;border-top:1px solid var(--ln)}
.stApp .st-key-home_low [data-testid="stHorizontalBlock"]{gap:0}
.stApp .st-key-low_left{padding:26px 32px 10px 0;gap:12px}
.stApp .st-key-low_right{position:relative;padding:26px 0 10px 32px;gap:12px}
.stApp .st-key-home_low [data-testid="stColumn"]+[data-testid="stColumn"]{border-left:1px solid var(--ln)}
.stApp .st-key-low_left [class*="st-key-shelf_"] button{min-height:44px!important;padding:6px 0!important;border:0!important;background:none!important;border-radius:12px!important;display:flex!important;flex-wrap:wrap;gap:8px 16px!important;justify-content:flex-start!important;text-align:left}
.stApp .st-key-low_left [class*="st-key-shelf_"] button>div{flex:0 1 auto!important;width:auto!important;justify-content:flex-start!important}
.stApp .st-key-low_left [class*="st-key-shelf_"] button p{font-size:16px;color:var(--mu);text-align:left}
.stApp .st-key-low_left [class*="st-key-shelf_"] button:hover p{color:var(--br)}
.stApp .st-key-pill_dash{position:static;max-width:none!important;margin:0!important}
.stApp .st-key-pill_dash :is(.stButton,button){position:static!important}
.stApp .st-key-pill_dash button{min-height:28px!important;padding:0!important;border:0!important;background:none!important;box-shadow:none!important;transform:none!important}
.stApp .st-key-pill_dash button>div{justify-content:flex-start}
.stApp .st-key-pill_dash button p{font-size:16px!important;color:var(--mu)!important;text-align:left}
.stApp .st-key-pill_dash button::after{content:"";position:absolute;inset:0;z-index:1;background:none;border:0;border-radius:0;padding:0}
.stApp .st-key-low_right:hover :is(h2,.st-key-pill_dash button p){color:var(--br)!important}
.yr{display:grid;grid-template-columns:repeat(6,auto);justify-content:start;gap:6px 22px;font-size:14px;color:var(--mu)}
.yr b{color:var(--br);font-weight:600}
.yr .d{display:flex;gap:4px;align-items:center;height:16px}.yr .d i{width:11px;height:11px;border-radius:50%;background:var(--dim)}.yr .d.f i{width:15px;height:15px;background:var(--ac)}
.stApp .st-key-home_more{gap:10px;margin-top:12px}

@media(max-width:900px){
.stApp .st-key-home_main [data-testid="stHorizontalBlock"]:has(>[data-testid="stColumn"]){flex-wrap:wrap}
.stApp .st-key-home_main [data-testid="stColumn"]{flex:1 1 100%!important;width:100%!important;min-width:100%!important}
}
@media(max-width:640px){
.stApp .block-container{padding:12px 16px 60px!important}
.stApp .st-key-hbar button{padding:0 16px!important}
.stApp [class*="st-key-box_"]{border-radius:38px}
.stApp .st-key-modes [class*="st-key-pill_"] button{flex-direction:column!important;align-items:flex-start!important;gap:14px!important;padding:20px 26px!important;border-radius:38px!important}
.stApp .st-key-modes [class*="st-key-pill_"] button>div{flex:none!important}
.stApp [class*="st-key-in_"]{padding:0 20px 22px}
.stApp .st-key-level_pick [data-testid="stButtonGroup"]>div{grid-template-columns:minmax(0,1fr)}
.stApp .st-key-warm{padding:22px 20px;border-radius:32px}
.stApp .st-key-home_low{margin-top:20px}
.stApp .st-key-low_left,.stApp .st-key-low_right{padding:24px 0}
.stApp .st-key-home_low [data-testid="stColumn"]+[data-testid="stColumn"]{border-left:0;border-top:1px solid var(--ln)}
.yr{gap:6px 14px}
}
@media(prefers-reduced-motion:reduce){.stApp .block-container *{animation:none!important;transition:none!important}}
"""


# ------------------------------------------------------------------ greeting
def pick_greetings() -> None:
    st.session_state.greeting = random.choice(GREETINGS)
    st.session_state.challenge_greeting = random.choice(CHALLENGE_GREETINGS)


def _greeting(
    pool: list[tuple[str, str, str]],
    initial: tuple[str, str, str],
    iframe: Callable[[str, int], None],
    interval_ms: int = 5500,
) -> None:
    """Greeting that changes language in the browser by itself (no server reruns)."""
    items = [
        {"l": lang.lower(), "t": text, "m": f"ภาษา{LANG_TH[lang]} แปลว่า {th}" if th else "ภาษาไทย"}
        for lang, text, th in pool
    ]
    start = pool.index(initial) if initial in pool else 0
    first = items[start]
    iframe(
        f"""<!DOCTYPE html>
<html lang="th"><head><meta charset="UTF-8">
<link href="https://fonts.googleapis.com/css2?family=Anuphan:wght@400;500&family=Inter:wght@500&family=Noto+Sans+JP:wght@500&family=Noto+Sans+SC:wght@500&display=swap" rel="stylesheet">
<style>
*{{box-sizing:border-box;margin:0}}
html,body{{height:100%;background:transparent;overflow:hidden;color:#f3f4f0;font-family:Anuphan,Inter,'Noto Sans Thai',system-ui,sans-serif}}
.hi{{height:100%;display:grid;align-content:center;justify-items:center;text-align:center;gap:12px}}
h1{{font-size:clamp(32px,5vw,60px);line-height:1.2;font-weight:500;text-wrap:balance;max-width:18em}}
h1:lang(ja){{font-family:Anuphan,'Noto Sans JP',sans-serif}}h1:lang(zh){{font-family:Anuphan,'Noto Sans SC',sans-serif}}
p{{font-size:16px;line-height:1.55;color:#a6ab9e}}
.in{{animation:in .5s ease both}}@keyframes in{{from{{opacity:0;transform:translateY(8px)}}}}
@media(prefers-reduced-motion:reduce){{.in{{animation:none}}}}
</style></head><body>
<div class="hi"><h1 id="t" class="in" lang="{first['l']}">{html.escape(first['t'])}</h1><p id="m" class="in">{html.escape(first['m'])}</p></div>
<script>
const P={json.dumps(items, ensure_ascii=False).replace("</", "<" + chr(92) + "/")};let i={start};
const t=document.getElementById("t"),m=document.getElementById("m");
if(!matchMedia("(prefers-reduced-motion: reduce)").matches)setInterval(()=>{{
  i=(i+1+Math.floor(Math.random()*(P.length-1)))%P.length;
  t.lang=P[i].l;t.textContent=P[i].t;m.textContent=P[i].m;
  for(const e of [t,m]){{e.classList.remove("in");void e.offsetWidth;e.classList.add("in")}}
}},{int(interval_ms)});
</script></body></html>""",
        230,
    )


# ------------------------------------------------------------------ top bar
def render_top_bar(
    *,
    model_label: str | None,
    quota_text: str,
    quota_pct: int,
    busy: bool,
    show_guide: Callable[[], None],
    ask_key: Callable[[], None],
    model_panel: Callable[[], None],
) -> None:
    """คู่มือ + แดชบอร์ด on the left; on the right the key button, or the model with what is left of its quota."""
    with st.container(key="hbar", horizontal=True):
        if st.button("คู่มือใช้งาน", key="open_guide_btn", disabled=busy):
            show_guide()
        st.button("แดชบอร์ด", key="open_dash", disabled=busy, on_click=_go_dashboard)
        with st.container(key="hbar_right", width="content"):
            if model_label is None:
                if st.button("ใส่ API Key", key="open_keys", disabled=busy):
                    ask_key()
            else:
                st.html(
                    "<style>.stApp .st-key-hbar_right [data-testid='stPopover'] button p::after{content:'';display:inline-block;"
                    "width:120px;height:6px;border-radius:9px;margin-left:12px;vertical-align:middle;"
                    f"background:linear-gradient(90deg,var(--ac) {quota_pct}%,#262a22 {quota_pct}%)}}"
                    "@media(max-width:640px){.stApp .st-key-hbar_right [data-testid='stPopover'] button p::after{display:none}}</style>"
                )
                with st.popover(f"{model_label} · {quota_text}", disabled=busy):
                    model_panel()
                    if st.button("เพิ่มหรือเปลี่ยน API Key", key="open_keys", width="stretch", disabled=busy):
                        ask_key()


def _go_dashboard() -> None:
    st.session_state.view = "dashboard"


# ------------------------------------------------------------------ mode pills
def _toggle_mode(mode: str) -> None:
    st.session_state.pending_mode = None if st.session_state.pending_mode == mode else mode
    if st.session_state.pending_mode:
        st.session_state.challenge_greeting = random.choice(CHALLENGE_GREETINGS)


def _set_level() -> None:
    # Clicking the chosen level again clears the control; keep the level instead.
    if st.session_state.level_pick is None:
        st.session_state.level_pick = st.session_state.difficulty_level
    st.session_state.difficulty_level = int(st.session_state.level_pick)


def _mode_panel(
    mode: str,
    level: int,
    can_generate: bool,
    chapter_names: dict[str, str],
    ask_key: Callable[[], None],
    request_generation: Callable[[str, int, str | None], None],
) -> None:
    with st.container(key=f"in_{mode}"):
        st.session_state.level_pick = level
        st.segmented_control(
            "ระดับความยาก",
            list(LEVELS),
            format_func=lambda lv: f"**ระดับ {lv}**\n{LEVELS[lv]}",
            key="level_pick",
            on_change=_set_level,
            label_visibility="collapsed",
            width="stretch",
        )
        chapter = None
        if mode == "question":
            chapter = st.selectbox(
                "บทที่อยากฝึก",
                [None, *chapter_names],
                format_func=lambda c: chapter_names[c] if c else "สุ่มทุกบท",
                key="chapter_choice",
            )
        label = f"สร้างข้อสอบระดับ {level}" if can_generate else "ใส่ API Key เพื่อสร้างข้อสอบ"
        if st.button(label, key=f"start_{mode}", width="stretch"):
            if can_generate:
                request_generation(mode, level, chapter)
            else:
                ask_key()


# ------------------------------------------------------------------ generation progress
def progress_pill(mode: str, level: int, done: int, note: str) -> str:
    """The chosen mode's pill while the AI works: one bubble is filled for each finished question."""
    ac, _br, tint = COLORS[level]
    _key, name, _desc, total = MODES[mode]
    dots = "".join(f'<i class="{"f" if i < done else ""}"></i>' for i in range(total))
    # The home page below is still on screen (stale) while the AI works; a click there would stop the run.
    return f"""<style>
.st-key-home_main,.st-key-home_low,.st-key-home_more{{display:none!important}}
.run-pill{{max-width:660px;margin:0 auto;border:1px solid {ac};background:{tint};border-radius:48px;min-height:96px;padding:18px 32px;display:flex;flex-wrap:wrap;gap:14px 20px;align-items:center;justify-content:space-between;font-family:Anuphan,Inter,'Noto Sans Thai',sans-serif}}
.run-pill>div:first-child{{flex:1 1 240px;min-width:0}}
.run-pill b{{display:block;font-size:19px;font-weight:600;letter-spacing:.03em;color:#f3f4f0}}.run-pill span{{font-size:16px;color:#a6ab9e}}
.run-dots{{display:grid;grid-template-columns:repeat({min(total, 15)},12px);gap:7px 5px}}
.run-dots i{{width:12px;height:12px;border-radius:50%;border:1.5px solid {ac};transition:background .3s}}.run-dots i.f{{background:{ac}}}
</style><div class="run-pill" role="status"><div><b>{name}</b><span>{html.escape(note)}</span></div><div class="run-dots" aria-hidden="true">{dots}</div></div>"""


# ------------------------------------------------------------------ warm-up question
@st.cache_data(show_spinner=False)
def warm_up_items() -> list[dict]:
    by_slot = {q["slot_number"]: q for q in es.load_sample_exam()["items"]}
    return [{**by_slot[slot], "why": why} for slot, why in WARM_UPS.items()]


def _pick_warm(i: int) -> None:
    st.session_state.warm_pick = i


def _next_warm() -> None:
    st.session_state.warm_q = st.session_state.get("warm_q", 0) + 1
    st.session_state.warm_pick = None


@st.fragment
def _warm_up() -> None:
    items = warm_up_items()
    q = items[st.session_state.get("warm_q", 0) % len(items)]
    pick, right = st.session_state.get("warm_pick"), int(q["answer"])
    css = []
    for i in range(1, 6):
        sel, look, tail = f".stApp .st-key-warm_{i} button", "", ""
        if pick and i == right:
            tail = "ข้อถูก"
            look = (
                f"background:var(--ac);border-color:var(--ac);color:{INK};font-weight:700"
                if pick == right
                else "border-color:var(--ac);color:var(--br);box-shadow:inset 0 0 0 2px var(--ac)"
            )
        elif pick == i:
            tail, look = "ที่เลือก", "background:#f3f4f0;border-color:#f3f4f0;color:#000;font-weight:700"
        css.append(f'{sel}::before{{content:"{i}";{look}}}{sel}::after{{content:"{tail}"}}')
    with st.container(key="warm"):
        st.html("<style>" + "".join(css) + "</style>")
        with st.container(key="warm_head", horizontal=True):
            st.markdown('<div class="hm"><h2>อุ่นเครื่องหนึ่งข้อ</h2></div>', unsafe_allow_html=True, width="content")
            st.button("เปลี่ยนข้อ", key="warm_next", on_click=_next_warm)
        with st.container(key="warm_stem"):
            st.markdown(_auto_wrap_bare_latex(q["stem_latex"]))
        with st.container(key="warm_ops"):
            for i, choice in enumerate(q["choices_latex"], start=1):
                st.button(
                    _auto_wrap_bare_latex(choice, is_choice=True), key=f"warm_{i}", width="stretch", on_click=_pick_warm, args=(i,)
                )
        said = "ฝนวงที่คิดว่าถูก แล้วรู้ผลทันที" if not pick else ("ถูกต้อง " if pick == right else "ยังไม่ถูก ") + q["why"]
        st.markdown(f'<div class="hm" aria-live="polite"><p>{html.escape(said)}</p></div>', unsafe_allow_html=True)


# ------------------------------------------------------------------ lower strip
@st.cache_data(show_spinner=False)
def top_forecast() -> dict | None:
    """The chapter with the most questions in the frozen 2570 forecast, with its count in each real A-Level year."""
    try:
        forecast = json.loads(FROZEN_FORECAST.read_text(encoding="utf-8"))["forecast"]
        chapters = [ch for strand in load_syllabus().strands for ch in strand.chapters]
        slots = Counter(s["chapter_id"] for s in forecast["slots"])
        probs = forecast["subskill_probs"]
        weight = {ch.id: sum(probs.get(s, 0) for s in ch.sub_skills) for ch in chapters}
        best = max(chapters, key=lambda ch: (slots[ch.id], weight[ch.id]))
        years: Counter = Counter()
        for line in EXAM_METADATA.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row["tier"] == "tier_1_target":
                years[row["exam_year_be"]] += row["primary_chapter"] == best.id
        return {
            "name": best.name_th,
            "years": sorted(years.items())[-5:],
            "target": forecast["target_year_be"],
            "count": slots[best.id],
            "chapters": len(chapters),
        }
    except (OSError, KeyError, ValueError):
        return None  # the teaser is optional; the dashboard button still shows


def _forecast_teaser() -> None:
    fc = top_forecast()
    with st.container(key="low_right"):
        if fc:
            heads = "".join(f"<span>{y % 100}</span>" for y, _ in fc["years"]) + f"<b>{fc['target']}</b>"
            dots = "".join(f'<span class="d">{"<i></i>" * n}</span>' for _, n in fc["years"])
            dots += f'<span class="d f">{"<i></i>" * fc["count"]}</span>'
            said = ", ".join(f"ปี {y} ออก {n} ข้อ" for y, n in fc["years"]) + f", ปี {fc['target']} ทำนาย {fc['count']} ข้อ"
            st.markdown(
                f'<div class="hm"><h2>ปี {fc["target"]} {html.escape(fc["name"])}น่าจะออกมากที่สุด</h2></div>', unsafe_allow_html=True
            )
            st.markdown(
                f'<div class="yr" role="img" aria-label="{html.escape(said)}" '
                f'style="grid-template-columns:repeat({len(fc["years"]) + 1},auto)">{heads}{dots}</div>',
                unsafe_allow_html=True,
            )
        label = f"ดูคำทำนายครบทั้ง {fc['chapters']} บทในแดชบอร์ด" if fc else "ดูแดชบอร์ด"
        st.button(label, key="pill_dash", on_click=_go_dashboard)


def _open_saved(open_exam: Callable[[dict], None]) -> None:
    with st.container(key="open_saved", width="content"), st.popover("เปิดชุดข้อสอบที่บันทึกไว้"):
        up = st.file_uploader(
            "ไฟล์ .json ที่บันทึกจากเว็บนี้ หรือที่เพื่อนส่งมา", type=["json"], key="exam_file", max_upload_size=1
        )
        if up is not None and st.button("เปิดชุดนี้", type="primary", key="open_file", width="stretch"):
            try:
                res = es.load_exam(up.getvalue())
            except es.ExamFileError as exc:
                st.error(str(exc))
            else:
                open_exam(res)
                st.rerun()


def _is_doing(res: dict) -> bool:
    att = res.get("attempt")
    return bool(att) and att["status"] == "doing" and not es.is_expired(att)


def _resume(res: dict) -> None:
    st.session_state.last_result = res
    st.session_state.difficulty_level = int(res["difficulty_level"])
    st.session_state.view = "exam" if (res.get("attempt") or {}).get("status") == "doing" else "result"


def _shelf(exams: list[dict]) -> None:
    title = "ทำต่อจากที่ค้างไว้" if any(_is_doing(e) for e in exams) else "ชุดข้อสอบที่เปิดไว้"
    st.markdown(f'<div class="hm"><h2>{title}</h2></div>', unsafe_allow_html=True)
    css = []
    for res in exams:
        key, lv = f"shelf_{res['job_id']}", int(res["difficulty_level"])
        if _is_doing(res):
            att = res["attempt"]
            css.append(
                _bubble_css(f".stApp .st-key-{key} button::after", len(att["slots"]), es.answered_count(att), COLORS[lv][0], DIM)
            )
        st.button(
            f"{exam_title(res)} ระดับ {lv} · {len(res['items'])} ข้อ · {exam_status(res)}",
            key=key,
            width="stretch",
            on_click=_resume,
            args=(res,),
        )
    if css:
        st.html("<style>" + "".join(css) + "</style>")


# ------------------------------------------------------------------ page
def render_home(
    *,
    level: int,
    can_generate: bool,
    chapter_names: dict[str, str],
    iframe: Callable[[str, int], None],
    ask_key: Callable[[], None],
    open_exam: Callable[[dict], None],
    request_generation: Callable[[str, int, str | None], None],
) -> None:
    open_mode = st.session_state.pending_mode
    if open_mode:
        _greeting(CHALLENGE_GREETINGS, st.session_state.challenge_greeting, iframe)
    else:
        _greeting(GREETINGS, st.session_state.greeting, iframe)

    with st.container(key="home_main"):
        left, right = st.columns([1.55, 1], gap="medium")
        with left, st.container(key="modes"):
            if not can_generate:
                with st.container(key="box_sample"):
                    if st.button("ลองทำเลย\n15 ข้อ จับเวลาและตรวจให้ ไม่ต้องใช้คีย์", key="pill_sample", width="stretch"):
                        open_exam(es.load_sample_exam())
                        st.rerun()
            for mode, (key, name, desc, _n) in MODES.items():
                with st.container(key=f"box_{mode}"):
                    st.button(f"{name}\n{desc}", key=key, width="stretch", on_click=_toggle_mode, args=(mode,))
                    if mode == open_mode:
                        _mode_panel(mode, level, can_generate, chapter_names, ask_key, request_generation)
        with right:
            _warm_up()

    exams = st.session_state.exams
    with st.container(key="home_low"):
        low_left, low_right = st.columns(2)
        with low_left, st.container(key="low_left"):
            if exams:
                _shelf(exams)
            else:
                st.markdown(
                    '<div class="hm"><h2>มีชุดข้อสอบอยู่แล้ว</h2><p style="margin-top:12px">เลือกไฟล์ .json ที่บันทึกจากเว็บนี้ '
                    "หรือที่เพื่อนส่งมา ทำต่อได้โดยไม่ต้องใช้คีย์</p></div>",
                    unsafe_allow_html=True,
                )
                _open_saved(open_exam)
        with low_right:
            _forecast_teaser()
    if exams or can_generate:
        with st.container(key="home_more", horizontal=True):
            if exams:
                _open_saved(open_exam)
            if can_generate and st.button("ทำชุดตัวอย่าง 15 ข้อ ไม่ใช้โควตา", key="open_sample"):
                open_exam(es.load_sample_exam())
                st.rerun()


def inject_css(level: int) -> None:
    _inject_css(level, st.session_state.pending_mode)
