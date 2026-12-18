"""Seed-first answer checking (plan B): the answer comes from our own SymPy seed, never from LLM code.

For a slot with a seed, the LLM only writes the Thai wording, the choices and the key. The key is
compared with the seed's exact answer by SymPy equivalence (``1/sqrt(2)`` equals ``sqrt(2)/2``);
no code written by the LLM is executed.

Gates run cheapest first and stop at the first failure:

1. ``numbers``  – every seed number is still in the stem (``verify_seed_numbers_in_stem``)
2. ``key``      – the LLM's key equals the seed answer (SymPy equivalence, never a text compare)
3. ``choices``  – MCQ only: exactly one choice equals the seed answer and no two choices are equal
4. ``quality`` / ``anti_copy`` / ``dedup`` / ``range`` – the existing LaTeX, past-exam anti-copy,
   duplicate and answer-range rules
5. ``ask``      – if the seed lists ``ask_keywords``, the stem must contain them

The old path (run the LLM's own ``sympy_code`` in the sandbox) is only for slots without a seed and only
when ``ALLOW_LLM_CODE=1`` on a local machine; it can never be switched on on Streamlit Community Cloud.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from src.schema import QuestionFormat

SEED_FIRST_GATES = ("numbers", "key", "choices", "quality", "anti_copy", "dedup", "range", "ask")


def on_streamlit_cloud() -> bool:
    """Best-effort check for Streamlit Community Cloud (apps run from /mount/src there)."""
    if os.environ.get("STREAMLIT_CLOUD", "").strip() == "1":
        return True
    if os.environ.get("STREAMLIT_SHARING_MODE", "").strip():
        return True
    if os.environ.get("HOSTNAME", "").strip().lower() == "streamlit":
        return True
    try:
        here = Path(__file__).resolve()
    except Exception:  # pragma: no cover
        return False
    return str(here).startswith("/mount/src/")


def llm_code_allowed() -> bool:
    """Run LLM-written SymPy code only for unseeded slots, only locally, only with ALLOW_LLM_CODE=1."""
    if os.environ.get("ALLOW_LLM_CODE", "").strip() != "1":
        return False
    return not on_streamlit_cloud()


@dataclass
class SeedCheck:
    passed: bool
    gate: str | None = None  # first gate that failed
    error: str | None = None
    computed_answer: str | None = None
    max_stem_similarity: float = 0.0


def _fail(gate: str, error: str, sim: float = 0.0) -> SeedCheck:
    return SeedCheck(passed=False, gate=gate, error=f"[{gate}] {error}", max_stem_similarity=sim)


def ask_keywords_present(keywords, stem: str) -> str | None:
    """Every entry must appear in the stem; an entry ``"a|b"`` accepts either word. Returns the missing one."""
    for kw in keywords or ():
        options = [k.strip() for k in str(kw).split("|") if k.strip()]
        if options and not any(k in stem for k in options):
            return str(kw)
    return None


def check_answer_against_seed(
    seed_answer: str,
    question_format: QuestionFormat,
    choices_latex: list[str],
    expected_answer: str,
) -> SeedCheck | None:
    """Gates 2 and 3 only (no stem checks). None = passed."""
    from src.verifier import exact_equal, parse_exact

    truth = parse_exact(seed_answer)
    if truth is None:
        return _fail("key", f"seed answer {seed_answer!r} is not an exact real number")
    if question_format == QuestionFormat.MCQ_5:
        if str(expected_answer).strip() not in {"1", "2", "3", "4", "5"} or len(choices_latex) != 5:
            return _fail("key", f"MCQ key must be 1-5 with 5 choices, got {expected_answer!r}")
        key_text = choices_latex[int(str(expected_answer).strip()) - 1]
    else:
        key_text = str(expected_answer)
    key_val = parse_exact(key_text)
    if key_val is None:
        return _fail("key", f"key {key_text!r} is not an exact number")
    if not exact_equal(key_val, truth):
        return _fail("key", f"key {key_text!r} != seed answer {seed_answer!r}")
    if question_format == QuestionFormat.MCQ_5:
        vals = [parse_exact(c) for c in choices_latex]
        if any(v is None for v in vals):
            bad = next(i + 1 for i, v in enumerate(vals) if v is None)
            return _fail("choices", f"choice #{bad} ({choices_latex[bad - 1]!r}) is not an exact number")
        for i in range(5):
            for j in range(i + 1, 5):
                if exact_equal(vals[i], vals[j]):
                    return _fail("choices", f"choices #{i + 1} and #{j + 1} are equal ({choices_latex[i]!r} = {choices_latex[j]!r})")
        n_true = sum(1 for v in vals if exact_equal(v, truth))
        if n_true != 1:
            return _fail("choices", f"{n_true} choices equal the seed answer (need exactly 1)")
    return None


def _range_error(question_format: QuestionFormat, chapter_id: str | None, stem: str, expected_answer: str, truth) -> str | None:
    import sympy as sp

    try:
        val = float(sp.N(truth))
    except Exception:
        return f"answer {truth!r} is not a number"
    if chapter_id in ("counting", "sets") and (val < -1e-9 or abs(val - round(val)) > 1e-9):
        return f"chapter '{chapter_id}' needs a non-negative integer answer, got {val}"
    if chapter_id == "probability" and val < -1e-9:
        return f"probability cannot be negative: {val}"
    if val < -1e-9 and any(k in stem for k in ("พื้นที่", "ปริมาตร", "ระยะห่าง", "ความยาว", "ส่วนเบี่ยงเบนมาตรฐาน", "ความแปรปรวน")):
        return f"physical quantity cannot be negative: {val}"
    if question_format == QuestionFormat.NUMERIC:
        if "/" in str(expected_answer) or r"\frac" in str(expected_answer):
            return f"Part 2 answer cannot be a fraction ({expected_answer!r})"
        if val < -1e-9:
            return f"Part 2 answer cannot be negative: {val}"
        if val > 9999.99 + 1e-6:
            return f"Part 2 answer exceeds 9999.99: {val}"
        if abs(val * 100.0 - round(val * 100.0)) > 1e-6:
            return f"Part 2 answer must have at most 2 decimals: {val}"
    return None


def check_seeded_draft(
    seed,
    *,
    question_format: QuestionFormat,
    stem_latex: str,
    choices_latex: list[str],
    expected_answer: str,
    solution_steps_th: str = "",
    chapter_id: str | None = None,
    historical_stems: list[str] | None = None,
    session_stems: list[str] | None = None,
    reference_stems: list[str] | None = None,
    max_allowed_similarity: float = 0.65,
) -> SeedCheck:
    """Run all seed-first gates on one draft. Never executes code."""
    from src.dedup import GLOBAL_STEM_REGISTRY
    from src.past_exam_lookup import is_too_similar_to_reference
    from src.sympy_seeds import verify_seed_numbers_in_stem
    from src.verifier import check_latex_and_choice_quality, parse_exact, stem_jaccard_similarity

    # 1) seed numbers kept in the stem
    ok, err = verify_seed_numbers_in_stem(seed, stem_latex)
    if not ok:
        return _fail("numbers", err or "stem changed the seed numbers")
    # 2) + 3) key and choices against the seed answer
    bad = check_answer_against_seed(seed.exact_answer, question_format, choices_latex, expected_answer)
    if bad is not None:
        return bad
    # 4) existing rules
    q_err = check_latex_and_choice_quality(stem_latex, question_format, choices_latex, solution_steps_th=solution_steps_th)
    if q_err:
        return _fail("quality", q_err)
    if reference_stems and is_too_similar_to_reference(stem_latex, reference_stems, threshold=0.60):
        return _fail("anti_copy", "stem is too close to the past-exam reference")
    max_sim = max((stem_jaccard_similarity(stem_latex, old) for old in (historical_stems or [])), default=0.0)
    if max_sim >= max_allowed_similarity:
        return _fail("dedup", f"stem too similar to a historical exam (Jaccard={max_sim:.2f})", round(max_sim, 4))
    dup = GLOBAL_STEM_REGISTRY.check_duplicate(stem_latex=stem_latex, session_stems=session_stems)
    if dup:
        return _fail("dedup", f"duplicate: {dup}", round(max_sim, 4))
    r_err = _range_error(question_format, chapter_id, stem_latex, expected_answer, parse_exact(seed.exact_answer))
    if r_err:
        return _fail("range", r_err, round(max_sim, 4))
    # 5) the stem asks for the seed's quantity
    missing = ask_keywords_present(getattr(seed, "ask_keywords", ()), stem_latex)
    if missing:
        return _fail("ask", f"stem does not contain {missing!r} (asks for a different quantity?)", round(max_sim, 4))
    return SeedCheck(passed=True, computed_answer=str(seed.exact_answer), max_stem_similarity=round(max_sim, 4))
