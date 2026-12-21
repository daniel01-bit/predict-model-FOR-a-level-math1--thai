"""v3.0 A-Level 70 Exam Generator (QUESTION / MINI-TEST / MOCK-TEST) with SymPy Gate & 1-5 Star Difficulty."""

from __future__ import annotations

import dataclasses
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Literal

from pydantic import BaseModel, Field, ValidationError

from src import failure_log, run_log
from src import lessons as lessons_mod
from src.dedup import GLOBAL_STEM_REGISTRY
from src.diversity import format_few_shot_block, sample_diversity_directive
from src.past_exam_lookup import get_past_exam_bank, is_too_similar_to_reference
from src.seed_first import check_seeded_draft, llm_code_allowed
from src.llm_router import (
    JobCancelledError,
    check_cancelled,
    generate_structured_json,
    get_api_key,
    recommend_batch_size,
    recommend_workers,
    set_ai_activity,
    submit_in_context,
)
from src.frequency_forecaster import (
    ExamSlot,
    allocate_blueprint_slots,
    load_curriculum,
)
from src.question_pool import GLOBAL_POOL, VerifiedQuestionPool
from src.schema import DifficultyLevel, QuestionFormat, QuestionStyle, load_syllabus
from src.sympy_seeds import (
    archetypes_for,
    build_deterministic_mcq_choices,
    generate_verified_seed,
)
from src.verifier import (
    VerificationResult,
    normalize_mcq_answer_index,
    sanitize_choice_text,
    sanitize_latex_text,
    sort_mcq_choices_ascending,
    verify_generated_question,
)


GenerationMode = Literal["question", "mini_test", "mock_test"]
DifficultyLevelTier = Literal[1, 2, 3]

DIFFICULTY_LEVEL_PROFILES: dict[int, dict] = {
    1: {
        "label": "Level 1 • A-Level",
        "target_stars": "3–4 ดาว",
        "min_stars": 3,
        "thinking_budget": 128,
        "directive": (
            "ระดับความยาก Level 1 (มาตรฐาน A-Level สสวท. จริง — 3–4 ดาว): "
            "เชื่อมโยง 2 แนวคิด คิด 2 ขั้นตอน งดโจทย์ 1 ดาวที่แทนสูตรบรรทัดเดียว"
        ),
    },
    2: {
        "label": "Level 2 • Hard (+50%)",
        "target_stars": "4 ดาว",
        "min_stars": 4,
        "thinking_budget": 256,
        "directive": (
            "ระดับความยาก Level 2 (ยากขึ้นกว่า A-Level ปกติ +50% — เป้าหมาย 4 ดาว): "
            "ต้องเพิ่มความซับซ้อนของการคำนวณและการประยุกต์อย่างชัดเจน ใช้การคิดต่อเนื่องอย่างน้อย 3 ขั้นตอน "
            "(เช่น แก้เงื่อนไขแรกหาพารามิเตอร์ → แทนในฟังก์ชัน/สมการขั้นที่สอง → เชื่อมโยงเงื่อนไขประยุกต์หรือเช็กโดเมนซ้อน) "
            "ใช้เวลาคิดและคำนวณนานขึ้นกว่าข้อสอบ A-Level ปกติ แต่ยังต้องอยู่ในหลักสูตร สสวท. 2560 และคิดเลขลงตัว 100%"
        ),
    },
    3: {
        "label": "Level 3 • Extreme (+125%)",
        "target_stars": "4–5 ดาว",
        "min_stars": 4,
        "thinking_budget": 384,
        "directive": (
            "ระดับความยาก Level 3 (ยากขึ้นจาก Level 2 อีก +50% / ระดับ PAT1-Elite — เป้าหมาย 4–5 ดาว): "
            "บูรณาการข้ามบทหรือซ้อนเงื่อนไขลึกอย่างน้อย 3–4 ขั้นตอนต่อเนื่อง ต้องจัดรูปพีชคณิต/แคลคูลัส/เรขาคณิตหลายชั้น "
            "แฝงกับดักโดเมน-ขอบเขต-เครื่องหมายที่ต้องวิเคราะห์อย่างละเอียด ใช้เวลาคำนวณนานที่สุดใน 3 ระดับ "
            "(แต่ยังคงอยู่ในหลักสูตร สสวท. 2560, คำตอบเดียวแน่นอน, และผ่าน SymPy Verification 100%)"
        ),
    },
}


# Bump this whenever a generation/audit prompt changes, so run logs can compare prompt versions.
PROMPT_VERSION = "2026-12-18.2"  # plan B step 2: audit prompt asks for computed_answer (lessons are tracked by lessons_hash)


def audit_fail_open() -> bool:
    """Old behaviour (treat an unreachable auditor as a pass) only when AUDIT_FAIL_OPEN=1."""
    return os.environ.get("AUDIT_FAIL_OPEN", "").strip() == "1"


# Default audit model when the writer is Gemini and AUDIT_MODEL is not set: a different free-tier
# Flash-Lite model, so the audit spends another model's quota (AI Studio limits are per project AND per
# model) and the writer and the auditor are not the same model. See README "Logic audit".
DEFAULT_GEMINI_AUDIT_MODELS = ("gemini-3.1-flash-lite", "gemini-3.5-flash-lite")


def default_gemini_audit_model(writer_model: str) -> str:
    for m in DEFAULT_GEMINI_AUDIT_MODELS:
        if m != writer_model:
            return m
    return writer_model


def audit_batch_size() -> int:
    """Items per audit call (AUDIT_BATCH_SIZE, default 15)."""
    try:
        return max(1, min(30, int(os.environ.get("AUDIT_BATCH_SIZE", "15"))))
    except ValueError:
        return 15


AUDIT_SPLIT_DEPTH = 2  # 15 -> 8 -> 4 items per call before a broken-JSON chunk fails closed


def audit_thinking_budget() -> int:
    """Thinking tokens for the auditor (AUDIT_THINKING_BUDGET, default 512). Tokens, not requests: no RPM cost."""
    try:
        return max(0, min(4096, int(os.environ.get("AUDIT_THINKING_BUDGET", "512"))))
    except ValueError:
        return 512


def audit_dispute_enabled() -> bool:
    """Second look when the blind audit disagrees with the seed's exact answer (AUDIT_DISPUTE=0 = off)."""
    return os.environ.get("AUDIT_DISPUTE", "1").strip() not in ("0", "false", "no")


def batch_repair_enabled() -> bool:
    """Repair the failed items of a chunk in ONE generation call first (BATCH_REPAIR=0 = solo only)."""
    return os.environ.get("BATCH_REPAIR", "1").strip() not in ("0", "false", "no")


def pipeline_audit_enabled() -> bool:
    """Audit finished chunks while later chunks are still generating (PIPELINE_AUDIT=0 = audit after all)."""
    return os.environ.get("PIPELINE_AUDIT", "1").strip() not in ("0", "false", "no")


MAX_GEN_BATCH = 10


def experiment_gen_batch() -> int | None:
    """EXPERIMENT_GEN_BATCH (e.g. 10): experimental generation batch size. Off (None) by default."""
    raw = os.environ.get("EXPERIMENT_GEN_BATCH", "").strip()
    if not raw:
        return None
    try:
        n = int(raw)
    except ValueError:
        return None
    return max(1, min(MAX_GEN_BATCH, n)) if n > 0 else None


def effective_batch_size(provider: str, batch_size: int | None, difficulty_level: int) -> int:
    """Questions per generation call: explicit > EXPERIMENT_GEN_BATCH > provider default (5; Ollama 1)."""
    if batch_size is not None:
        return batch_size
    base_batch = recommend_batch_size(provider)
    exp = experiment_gen_batch()
    if exp is not None and base_batch > 1:
        base_batch = exp
    # Level 2 & 3 questions have longer multi-step solutions -> 3 Qs/batch to prevent timeouts
    return min(base_batch, 3) if (difficulty_level >= 2 and base_batch > 1) else base_batch


def audit_target(provider: str, model_name: str) -> tuple[str, str]:
    """Provider/model for the logic audit.

    Gemini writer, no override: a different free-tier Gemini model (``DEFAULT_GEMINI_AUDIT_MODELS``).
    Other providers: the writer's model in a fresh call. ``AUDIT_PROVIDER`` / ``AUDIT_MODEL`` override
    both; if that provider has no API key in this session, the writer's model is used instead.
    The auditor sees only the question, the choices and the stated answer.
    """
    alt_provider = os.environ.get("AUDIT_PROVIDER", "").strip()
    alt_model = os.environ.get("AUDIT_MODEL", "").strip()
    if not alt_provider and not alt_model:
        if provider == "gemini":
            return provider, default_gemini_audit_model(model_name)
        return provider, model_name
    alt_provider = alt_provider or provider
    if alt_provider != provider and alt_provider != "ollama" and not get_api_key(alt_provider):
        run_log.bump("audit_model_unavailable")
        return provider, model_name
    if alt_provider != provider and not alt_model:
        return provider, model_name
    return alt_provider, (alt_model or model_name)


def get_difficulty_profile(level: int) -> dict:
    return DIFFICULTY_LEVEL_PROFILES.get(int(level), DIFFICULTY_LEVEL_PROFILES[1])
_STYLE_GUIDE_PATH = Path(__file__).resolve().parent.parent / "config" / "exam_style_guide.json"
_STYLE_GUIDE_CACHE: dict | None = None


def load_exam_style_guide() -> dict:
    """Load the compact IPST A-Level 61 exam style guide JSON (cached in-process)."""
    global _STYLE_GUIDE_CACHE
    if _STYLE_GUIDE_CACHE is None:
        if _STYLE_GUIDE_PATH.exists():
            _STYLE_GUIDE_CACHE = json.loads(_STYLE_GUIDE_PATH.read_text(encoding="utf-8"))
        else:
            _STYLE_GUIDE_CACHE = {}
    return _STYLE_GUIDE_CACHE


def _style_guide_prompt_block(question_format: QuestionFormat) -> str:
    guide = load_exam_style_guide()
    if not guide:
        return ""
    rules = list(guide.get("common_rules_th", []))
    if question_format == QuestionFormat.MCQ_5:
        rules.extend(guide.get("mcq_5_rules_th", []))
    else:
        rules.extend(guide.get("numeric_rules_th", []))
    if not rules:
        return ""
    return "\nมาตรฐาน Format ข้อสอบ สสวท. (Exam Style Guide):\n" + "\n".join(
        f"- {r}" for r in rules
    )


def _pick_seed_for_slot(
    chapter_id: str,
    question_format: QuestionFormat,
    difficulty_level: int = 1,
    exclude_archetypes: set[str] | None = None,
    sub_skill_id: str | None = None,
):
    """Pick a SymPy-First seed for the slot's sub-skill, respecting difficulty_level, non-repeating archetypes,
    and Part 2 bounds. Returns None when no archetype fits the sub-skill (no mismatched seed is forced)."""
    s = _pick_seed_inner(chapter_id, question_format, difficulty_level, exclude_archetypes, sub_skill_id)
    run_log.bump("seed_matched" if s is not None else "seed_none_for_subskill")
    return s


def _pick_seed_inner(
    chapter_id: str,
    question_format: QuestionFormat,
    difficulty_level: int,
    exclude_archetypes: set[str] | None,
    sub_skill_id: str | None,
):
    import sympy as sp

    from src.seed_memory import GLOBAL_SEED_MEMORY, SeedUsageMemory

    memory = GLOBAL_SEED_MEMORY if SeedUsageMemory.enabled() else None
    for _ in range(10):
        s = generate_verified_seed(
            chapter_id,
            difficulty_level=difficulty_level,
            exclude_archetypes=exclude_archetypes,
            sub_skill_id=sub_skill_id,
            memory=memory,
        )
        if s is None or question_format == QuestionFormat.MCQ_5:
            if s is not None and s.archetype_id and exclude_archetypes is not None:
                exclude_archetypes.add(s.archetype_id)
            return s
        try:
            val = float(sp.N(sp.sympify(s.exact_answer)))
            if 0.0 <= val <= 9999.99 and abs(val * 100.0 - round(val * 100.0)) <= 1e-4:
                if s.archetype_id and exclude_archetypes is not None:
                    exclude_archetypes.add(s.archetype_id)
                return s
        except Exception:
            continue
    return None


def _resolve_seed(
    slot: ExamSlot,
    difficulty_level: int,
    used_archetypes: set[str] | None,
) -> tuple[ExamSlot, object | None]:
    """Seed for the slot; without one (and ALLOW_LLM_CODE off) move to a seeded sub-skill of the same strand.

    Returns ``(slot, None)`` only when nothing in the strand has a seed, or when LLM code is allowed.
    """
    seed = _pick_seed_for_slot(
        slot.chapter_id,
        slot.question_format,
        difficulty_level=difficulty_level,
        exclude_archetypes=used_archetypes,
        sub_skill_id=slot.sub_skill_id,
    )
    if seed is not None or llm_code_allowed():
        return slot, seed
    run_log.bump("seed_first_no_seed")
    candidates = [
        (ch.id, sk)
        for strand in load_syllabus().strands
        if strand.id == slot.strand_id
        for ch in strand.chapters
        for sk in ch.sub_skills
        if sk != slot.sub_skill_id and archetypes_for(ch.id, sk)
    ]
    random.shuffle(candidates)
    for ch_id, sk in candidates[:8]:
        alt = dataclasses.replace(
            slot,
            chapter_id=ch_id,
            sub_skill_id=sk,
            secondary_chapter=None,
            rationale=f"Seed-first fallback from '{slot.sub_skill_id}' (no seed) in strand '{slot.strand_id}'",
        )
        seed = _pick_seed_for_slot(
            ch_id,
            slot.question_format,
            difficulty_level=difficulty_level,
            exclude_archetypes=used_archetypes,
            sub_skill_id=sk,
        )
        if seed is not None:
            run_log.bump("seed_first_unseeded_fallback")
            print(f"[gen] slot={slot.slot_number} no seed for '{slot.sub_skill_id}' -> '{sk}' (seed-first)", flush=True)
            return alt, seed
    return slot, None


def _no_seed_error(slot: ExamSlot) -> RuntimeError:
    return RuntimeError(
        f"Slot {slot.slot_number} ({slot.sub_skill_id}): no SymPy seed in strand '{slot.strand_id}', and running "
        "LLM-written code is off (ALLOW_LLM_CODE=1 enables it on a local machine only)"
    )


def _seed_check_to_result(chk, draft: "GeneratedQuestionDraft") -> VerificationResult:
    return VerificationResult(
        passed=chk.passed,
        computed_answer=chk.computed_answer,
        expected_answer=draft.answer,
        max_stem_similarity=chk.max_stem_similarity,
        error=chk.error,
    )


def _bump_seed_check(chk, slot: ExamSlot | None = None, draft=None, seed=None) -> None:
    if chk.passed:
        run_log.bump("seed_first_pass")
    else:
        run_log.bump(f"seed_first_reject_{chk.gate}")
        if chk.gate == "anti_copy":
            run_log.bump("anti_copy_reject")
        if slot is not None:
            _record_failure(slot, failure_log.GATE_CATEGORY.get(chk.gate or "", "OTHER"), chk.error or "", draft, seed,
                            stage=f"code:{chk.gate}")


def _record_failure(slot: ExamSlot, category: str, reason: str, draft=None, seed=None, stage: str = "") -> None:
    arch = getattr(seed, "archetype_id", "") or ""
    applied = [l.id for l in lessons_mod.lessons_for(slot.chapter_id, slot.sub_skill_id, arch)]
    run_log.bump(f"fail_{category.lower()}")
    failure_log.record_failure(
        lessons=applied,
        category=category,
        reason=reason,
        chapter=slot.chapter_id,
        sub_skill=slot.sub_skill_id,
        seed_archetype=getattr(seed, "archetype_id", "") or "",
        stem=getattr(draft, "stem_latex", "") or "",
        stage=stage,
    )


def _legacy_failure_category(error: str) -> str:
    e = error or ""
    if "Mismatch" in e or "does not match" in e:
        return "KEY_MISMATCH"
    if "Quality gate" in e:
        return "LATEX_BROKEN"
    if "mathematically equal" in e or "distinct choices" in e:
        return "DUPLICATE_CHOICES"
    return "OTHER"


class LogicAuditItem(BaseModel):
    slot_number: int
    computed_answer: str = Field(
        default="",
        description="Your own final answer, solved from the stem alone: a number or LaTeX value (not a choice index).",
    )
    logically_valid: bool = Field(
        ...,
        description="True ONLY if all mathematical conditions are non-contradictory, solvable, realistic, and choices match what the stem asks.",
    )
    issue: str = Field(default="", description="Short reason if logically_valid is False, or any wording problem")


class LogicAuditBatch(BaseModel):
    audits: list[LogicAuditItem] = Field(default_factory=list)


@dataclasses.dataclass
class AuditVerdict:
    ok: bool
    issue: str = ""
    kind: str = "ok"  # ok | invalid | mismatch | no_verdict | json_invalid | error
    computed_answer: str = ""


def _sanitize_draft(draft: "GeneratedQuestionDraft") -> "GeneratedQuestionDraft":
    cleaned_choices = [sanitize_choice_text(c) for c in draft.choices_latex]
    cleaned_answer = (
        normalize_mcq_answer_index(draft.answer, cleaned_choices)
        if len(cleaned_choices) == 5
        else draft.answer.strip()
    )
    return draft.model_copy(
        update={
            "stem_latex": sanitize_latex_text(draft.stem_latex),
            "choices_latex": cleaned_choices,
            "answer": cleaned_answer,
            "solution_steps_th": sanitize_latex_text(draft.solution_steps_th),
            "key_trap": sanitize_latex_text(draft.key_trap),
        }
    )


_MODEL_UNAVAILABLE_TOKENS = ("404", "NOT_FOUND", "not found", "PERMISSION_DENIED", "unavailable", "โควตารายวัน", "is not supported")


def _audit_prompt(candidates: list[tuple[ExamSlot, "GeneratedQuestionDraft"]]) -> str:
    blocks = []
    for slot, d in candidates:
        blocks.append(
            f"[ข้อที่ {slot.slot_number}] รูปแบบ={slot.question_format.value}\n"
            f"โจทย์: {d.stem_latex}\n"
            f"ตัวเลือก: {d.choices_latex}\n"
            f"คำตอบที่ระบุ: {d.answer}"
        )
    return (
        "คุณคือกรรมการตรวจความถูกต้องทางคณิตศาสตร์ระดับ สสวท. (เข้มงวดสูงสุด)\n"
        "ตรวจสอบโจทย์ทุกข้อด้านล่างว่ามีข้อบกพร่องเหล่านี้หรือไม่:\n"
        "0. แก้โจทย์เองจากตัวโจทย์ก่อน โดยยังไม่ดูคำตอบที่ระบุ แล้วใส่คำตอบสุดท้ายของคุณใน `computed_answer` "
        "เป็นค่าตัวเลขหรือ LaTeX (เช่น `12`, `\\frac{3}{4}`, `2\\sqrt{3}`) ห้ามใส่หมายเลขตัวเลือก "
        "แล้วจึงเทียบ ถ้าคำตอบของคุณไม่ตรงกับคำตอบที่ระบุ ให้ตั้ง logically_valid=false\n"
        "1. เงื่อนไขขัดแย้งกันเองหรือเป็นไปไม่ได้ทางคณิตศาสตร์ (เช่น กำหนด x!=0 แต่สมการบังคับ x=0, กำหนดค่าเฉลี่ยและมัธยฐานที่ขัดแย้งกัน, กำหนดลิมิตไม่เท่ากับค่าฟังก์ชันแต่ให้หาความต่อเนื่อง, จุดบนไฮเพอร์โบลาตัดเส้นกำกับ)\n"
        "2. หาคำตอบไม่ได้ หรือมีหลายคำตอบที่ขัดกับโจทย์ หรือเงื่อนไขไม่ครบ (เช่น ขาดชื่อรูป/สามเหลี่ยม)\n"
        "3. ตัวเลือกไม่สอดคล้องกับสิ่งที่โจทย์ถาม (เช่น โจทย์ถามประพจน์ใดสมมูล แต่ตัวเลือกเป็นตัวเลข 1,2,3,4,5)\n"
        "4. มีภาษาวิบัติ ภาษากำกวม หรือโค้ด LaTeX แตกอ่านไม่รู้เรื่อง (ให้บอกใน `issue`)\n"
        "5. อยู่นอกหลักสูตร สสวท. 2560 (ให้บอกใน `issue` ว่า นอกหลักสูตร)\n"
        "ให้คืนผลตรวจครบทุกข้อในฟิลด์ `audits` โดยตั้ง `logically_valid=false` ทันทีถ้าพบข้อบกพร่องแม้แต่ข้อเดียว\n\n"
        + "\n---\n".join(blocks)
    )


def _dispute_prompt(items: list[tuple[ExamSlot, "GeneratedQuestionDraft", str, str]]) -> str:
    blocks = []
    for slot, d, ref, first in items:
        blocks.append(
            f"[ข้อที่ {slot.slot_number}] รูปแบบ={slot.question_format.value}\n"
            f"โจทย์: {d.stem_latex}\n"
            f"ตัวเลือก: {d.choices_latex}\n"
            f"คำตอบอ้างอิง (คำนวณด้วย SymPy จากตัวเลขในโจทย์): {ref}\n"
            f"ผลตรวจรอบแรก: {first}"
        )
    return (
        "คุณคือกรรมการตรวจทานรอบสอง ผู้ตรวจรอบแรกได้คำตอบไม่ตรงกับคำตอบอ้างอิงที่คำนวณด้วย SymPy\n"
        "ผู้ตรวจรอบแรกอาจคำนวณผิดเอง (เช่น นับจำนวนเต็มในช่วงขาดตัวปลาย ลืมเครื่องหมาย หรือทอนเศษส่วนผิด)\n"
        "ให้แก้โจทย์ใหม่ทีละขั้นอย่างระมัดระวัง ตรวจขอบเขตของช่วงและกรณีปลายให้ครบ แล้วใส่คำตอบสุดท้ายใน `computed_answer`\n"
        "ตั้ง `logically_valid=true` เมื่อ (1) คำตอบที่คุณคำนวณได้เท่ากับคำตอบอ้างอิง และ (2) โจทย์ถามปริมาณนั้นจริง "
        "ไม่กำกวม และมีตัวเลือกที่ถูกเพียงข้อเดียว; ถ้าโจทย์ถามคนละปริมาณกับคำตอบอ้างอิงหรือกำกวม ให้ตั้ง false และบอกใน `issue`\n\n"
        + "\n---\n".join(blocks)
    )


def _dispute_items(
    items: list[tuple[ExamSlot, "GeneratedQuestionDraft", str, str]],
    provider: str,
    model_name: str,
    cancel_event: threading.Event | None,
) -> dict[int, LogicAuditItem]:
    """One extra call, only for items whose blind audit disagreed with the seed answer. Errors -> {} (stay rejected)."""
    try:
        with run_log.llm_role("audit"):
            res = generate_structured_json(
                provider=provider,
                model=model_name,
                prompt=_dispute_prompt(items),
                schema_cls=LogicAuditBatch,
                temperature=0.0,
                timeout_seconds=40.0 + 8.0 * len(items),
                thinking_budget=max(1024, audit_thinking_budget()),
                cancel_event=cancel_event,
            )
        return {a.slot_number: a for a in res.audits}
    except JobCancelledError:
        raise
    except Exception as exc:
        run_log.bump("audit_dispute_error")
        print(f"[audit] dispute call failed ({exc}) -> items stay rejected", flush=True)
        return {}


def _audit_fail_all(candidates, kind: str, issue: str) -> dict[int, AuditVerdict]:
    if audit_fail_open():
        print(f"[audit] warning: {issue}; AUDIT_FAIL_OPEN=1 so items pass", flush=True)
        return {slot.slot_number: AuditVerdict(True, "", "ok") for slot, _ in candidates}
    return {slot.slot_number: AuditVerdict(False, issue, kind) for slot, _ in candidates}


def _audit_chunk(
    candidates: list[tuple[ExamSlot, "GeneratedQuestionDraft"]],
    provider: str,
    model_name: str,
    writer: tuple[str, str],
    cancel_event: threading.Event | None,
    depth: int = 0,
) -> dict[int, LogicAuditItem | AuditVerdict]:
    """One audit call; broken JSON -> split in half and resend (up to AUDIT_SPLIT_DEPTH), then fail closed."""
    check_cancelled(cancel_event)
    try:
        set_ai_activity(
            "working",
            f"กำลังตรวจตรรกะภาษาไทย ({len(candidates)} ข้อ)",
            f"ให้ {model_name} แก้โจทย์เองแล้วเทียบคำตอบ",
        )
        with run_log.llm_role("audit"):
            res = generate_structured_json(
                provider=provider,
                model=model_name,
                prompt=_audit_prompt(candidates),
                schema_cls=LogicAuditBatch,
                temperature=0.0,
                timeout_seconds=25.0 + 5.0 * len(candidates),
                thinking_budget=audit_thinking_budget(),
                cancel_event=cancel_event,
            )
        return {a.slot_number: a for a in res.audits}
    except JobCancelledError:
        raise
    except (ValidationError, json.JSONDecodeError) as exc:
        run_log.bump("audit_json_invalid")
        if depth < AUDIT_SPLIT_DEPTH and len(candidates) > 1:
            run_log.bump("audit_split")
            mid = (len(candidates) + 1) // 2
            print(f"[audit] broken JSON for {len(candidates)} items -> split {mid}+{len(candidates) - mid}", flush=True)
            out = _audit_chunk(candidates[:mid], provider, model_name, writer, cancel_event, depth + 1)
            out.update(_audit_chunk(candidates[mid:], provider, model_name, writer, cancel_event, depth + 1))
            return out
        return _audit_fail_all(candidates, "json_invalid", f"logic audit returned invalid JSON ({type(exc).__name__})")
    except Exception as exc:
        msg = str(exc)
        if (provider, model_name) != writer and any(t in msg for t in _MODEL_UNAVAILABLE_TOKENS):
            run_log.bump("audit_model_unavailable")
            print(f"[audit] audit model {provider}:{model_name} unavailable -> using {writer[0]}:{writer[1]}", flush=True)
            return _audit_chunk(candidates, writer[0], writer[1], writer, cancel_event, depth)
        run_log.bump("audit_error")
        print(f"[audit] auditor unavailable -> items NOT accepted ({exc})", flush=True)
        return _audit_fail_all(candidates, "error", f"logic audit unavailable ({type(exc).__name__})")


def audit_items(
    candidates: list[tuple[ExamSlot, "GeneratedQuestionDraft", str | None]],
    provider: str,
    model_name: str,
    cancel_event: threading.Event | None = None,
) -> dict[int, AuditVerdict]:
    """Audit every item (fail-closed), AUDIT_BATCH_SIZE per call.

    Each candidate is ``(slot, draft, expected_answer)``; ``expected_answer`` is the seed's exact answer
    (or the computed answer of an unseeded item). The auditor's own ``computed_answer`` must equal it by
    SymPy equivalence, otherwise the verdict is ``mismatch`` (counter ``audit_mismatch``).
    """
    from src.verifier import exact_equal, parse_exact

    check_cancelled(cancel_event)
    if not candidates:
        return {}
    a_provider, a_model = audit_target(provider, model_name)
    size = audit_batch_size()
    expected = {slot.slot_number: exp for slot, _, exp in candidates}
    pairs = [(slot, d) for slot, d, _ in candidates]
    raw: dict[int, LogicAuditItem | AuditVerdict] = {}
    for i in range(0, len(pairs), size):
        raw.update(_audit_chunk(pairs[i : i + size], a_provider, a_model, (provider, model_name), cancel_event))
    out: dict[int, AuditVerdict] = {}
    for slot, _ in pairs:
        n = slot.slot_number
        got = raw.get(n)
        if isinstance(got, AuditVerdict):
            out[n] = got
            continue
        if got is None:
            out[n] = AuditVerdict(audit_fail_open(), "auditor returned no verdict for this item", "no_verdict")
            continue
        if not got.logically_valid:
            out[n] = AuditVerdict(False, got.issue or "auditor marked the item invalid", "invalid", got.computed_answer)
            continue
        exp = expected.get(n)
        if exp:
            if not exact_equal(parse_exact(got.computed_answer), parse_exact(exp)):
                run_log.bump("audit_mismatch")
                out[n] = AuditVerdict(
                    False,
                    f"audit_mismatch: auditor computed {got.computed_answer!r}, seed answer is {exp!r}",
                    "mismatch",
                    got.computed_answer,
                )
                continue
        out[n] = AuditVerdict(True, got.issue or "", "ok", got.computed_answer)

    # Second look: the seed answer is exact (computed by our code), the blind auditor is a small model that can
    # slip on arithmetic (e.g. drop an end point of an interval). When its own answer disagrees with the seed's,
    # ask once more with the reference answer shown; accept only if that check reproduces the seed answer and
    # confirms the wording asks for it. Wording-only rejections (auditor's answer equals the seed) stay rejected.
    if audit_dispute_enabled():
        drafts = {slot.slot_number: d for slot, d in pairs}
        slots = {slot.slot_number: slot for slot, _ in pairs}
        disputed = []
        for n, v in out.items():
            exp = expected.get(n)
            if v.ok or not exp or v.kind not in ("mismatch", "invalid"):
                continue
            if v.kind == "invalid":
                ca = parse_exact(v.computed_answer or "")
                if ca is None or exact_equal(ca, parse_exact(exp)):
                    continue  # no answer given, or same answer: the objection is about wording -> keep the rejection
            disputed.append((slots[n], drafts[n], exp, v.issue[:200]))
        if disputed:
            run_log.bump("audit_dispute", len(disputed))
            second = _dispute_items(disputed, a_provider, a_model, cancel_event)
            for slot, _, exp, _ in disputed:
                got = second.get(slot.slot_number)
                if got is not None and got.logically_valid and exact_equal(parse_exact(got.computed_answer), parse_exact(exp)):
                    run_log.bump("audit_dispute_overruled")
                    out[slot.slot_number] = AuditVerdict(True, "", "ok", got.computed_answer)
                elif got is not None:
                    out[slot.slot_number] = AuditVerdict(
                        False, f"{out[slot.slot_number].issue} | second check: {got.issue or got.computed_answer}"[:300],
                        out[slot.slot_number].kind, out[slot.slot_number].computed_answer,
                    )
    return out


def audit_math_logic_batch(
    candidates: list[tuple[ExamSlot, "GeneratedQuestionDraft"]],
    provider: str,
    model_name: str,
    cancel_event: threading.Event | None = None,
    expected_answers: dict[int, str] | None = None,
) -> dict[int, tuple[bool, str]]:
    """Back-compatible wrapper around :func:`audit_items`: ``{slot: (ok, issue)}``."""
    exp = expected_answers or {}
    res = audit_items(
        [(s, d, exp.get(s.slot_number)) for s, d in candidates], provider, model_name, cancel_event=cancel_event
    )
    return {k: (v.ok, v.issue) for k, v in res.items()}


class GeneratedQuestionDraft(BaseModel):
    math_scratchpad: str = Field(
        default="",
        description="Private brief math setup/verification scratchpad BEFORE writing stem_latex (never shown to students).",
    )
    stem_latex: str = Field(..., min_length=15)
    choices_latex: list[str] = Field(default_factory=list)
    answer: str = Field(..., min_length=1)
    difficulty: DifficultyLevel
    difficulty_stars: int = Field(..., ge=1, le=5, description="Difficulty rating 1 (easiest) to 5 (hardest)")
    question_style: QuestionStyle
    key_trap: str
    solution_steps_th: str
    sympy_code: str = Field(
        default="",
        description=(
            "Leave empty when the question has a SymPy seed (the answer comes from the seed). Only for a question "
            "without a seed: self-contained Python code using sympy (imported as sp) that assigns the exact answer to ANSWER."
        ),
    )


CHAPTER_LOGIC_INVARIANTS: dict[str, str] = {
    "sets": "จำนวนสมาชิกในทุกบริเวณของแผนภาพเวนน์ต้องเป็นจำนวนเต็ม >= 0 และ n(A∩B) <= min(n(A), n(B)), n(A∪B) <= n(U)",
    "logic": "ห้ามใช้ sp.satisfiability หรือ equivalent ใน SymPy — ให้ใช้ itertools.product([True, False], repeat=n) ตรวจตารางค่าความจริง และตั้งคำถามหาจำนวนข้อที่ถูก/จำนวนกรณี; ต้องใช้สัญลักษณ์ตรรกศาสตร์ LaTeX ที่ถูกต้องครบทุกตัว ($\\land$, $\\lor$, $\\rightarrow$, $\\leftrightarrow$, $\\sim$ หรือ $\\neg$, $\\equiv$, $\\forall x$, $\\exists x$) ห้ามใช้สัญลักษณ์ ASCII แบบ ->, <->, ^, v, ~",
    "real_numbers": "อสมการต้องถามหาค่าตัวเลขเดี่ยว (เช่น ผลบวกจำนวนเต็มที่เป็นคำตอบ หรือ a+b) และต้องหักค่าที่ทำให้ตัวส่วนเป็น 0 ออกเสมอ",
    "functions": "ใช้ Reverse-Engineering Construction: ถ้าหาเรนจ์ของพาราโบลา f(x)=ax^2+bx+c บนช่วงปิด [x1,x2] ต้องคำนวณจุดยอด x_v=-b/(2a) และเช็ก {f(x1),f(x2),f(x_v)} เมื่อ x1<=x_v<=x2; ฟังก์ชันประกอบ f(g(x)) ต้องให้เรนจ์ของ g อยู่ในโดเมนของ f (ไม่หาร 0, รากคู่ >= 0, หลัง log > 0); ฟังก์ชันแยกช่วงต้องให้ lim ซ้าย == f(c) == lim ขวา",
    "expo_log": "ลอการิทึมต้อง assert หลัง log > 0 และฐาน > 0, != 1 ทุกคำตอบที่ได้",
    "trigonometry": "ต้อง assert |sin| <= 1, |cos| <= 1, อสมการสามเหลี่ยม a+b>c และเรนจ์หลักของ arcsin/arccos/arctan",
    "complex_numbers": "ใน SymPy ใช้ sp.I เท่านั้น (ห้ามใช้ i ตัวเล็ก) และทฤษฎีรากสังยุคใช้ได้เฉพาะพหุนามสัมประสิทธิ์จำนวนจริง",
    "matrices": "ถ้าใช้ A^{-1} ต้อง assert det(A) != 0 และห้ามกำหนดเงื่อนไข x != 0 ที่ขัดกับสมการ det = 0",
    "sequences_series": "ใช้ Reverse-Engineering Construction: กำหนดค่าจำนวนเต็มบวกของ a1,d,b1,r และ n เป้าหมายก่อนแล้วค่อยคำนวณ K=a_n+b_n; อนุกรมเรขาคณิตอนันต์ต้อง assert |r| < 1 และระบุพจน์แรกตามดัชนีเริ่ม (n=1 vs n=0) ชัดเจน; อนุกรมเทเลสโคปิก 1/((n+a)(n+b)) ต้องคูณตัวประกอบ 1/(b-a) เสมอ; คณิตศาสตร์การเงินระบุงวดทบต้นและต้นงวด/ปลายงวดชัดเจน",
    "analytic_geometry": "ใช้ Reverse-Engineering Construction ด้วยสามจำนวนพีทาโกรัส (3,4,5)/(5,12,13)/(8,15,17): วงกลม r^2>0; วงรี a^2=b^2+c^2 (a>b>0, a>c>0); ไฮเพอร์โบลา c^2=a^2+b^2 (c>a>0, c>b>0) และห้ามวางจุด P บนทั้งไฮเพอร์โบลาและเส้นกำกับ (ไม่มีวันตัดกัน!); เส้นขนาน Ax+By+C=0 ให้เลือก (A,B) ที่ sqrt(A^2+B^2) เป็นจำนวนเต็มแล้วคำนวณ C2=C1±d*sqrt(A^2+B^2)",
    "vectors_3d": "ใช้ Reverse-Engineering Construction: กำหนดองค์ประกอบจำนวนเต็มของ u,v,w ก่อนแล้วคำนวณพื้นที่ |u×v| หรือปริมาตร |u·(v×w)| ด้วย SymPy ก่อนเขียนโจทย์; ห้ามสุ่มเวกเตอร์ขนานกัน (|u×v|>0) หรืออยู่ระนาบเดียวกัน (|u·(v×w)|>0); ห้ามแก้ตัวเลขเวกเตอร์ใน solution_steps_th; ถ้ามีมุมให้ใช้มุมมาตรฐาน 30,45,60,90,120,135,150 องศาและ assert -1 <= (u·v)/(|u||v|) <= 1",
    "statistics": "ข้อมูลที่เรียงลำดับต้องคงลำดับจริงหลังแก้หาตัวแปร x; ค่าเฉลี่ย มัธยฐาน ฐานนิยม ห้ามขัดแย้งกัน; ระบุชัดว่าเป็นประชากร (หาร N) หรือตัวอย่าง (หาร n-1)",
    "prob_distributions": "ต้อง assert 0 <= p <= 1 และผลรวมความน่าจะเป็น = 1; ถ้าใช้โค้งปกติ (Z-score) ต้องให้ค่าตาราง P(Z<=z) ที่จำเป็นครบในโจทย์",
    "counting": "คำตอบต้องเป็นจำนวนเต็ม >= 0; ใน SymPy ใช้ sp.binomial(n, r) และ sp.factorial(n) (ห้ามใช้ sp.comb)",
    "probability": "ต้อง assert 0 <= P <= 1 และเงื่อนไขการหยิบของต้องเป็นไปได้จริงตามจำนวนของที่มี",
    "calculus": "ความต่อเนื่องที่ x=c ต้อง assert limit ซ้าย == limit ขวา == f(c); พื้นที่ใต้กราฟต้องแบ่งช่วงเมื่อฟังก์ชันเปลี่ยนเครื่องหมาย",
}


def _chapter_guard_hint(chapter_id: str) -> str:
    return CHAPTER_LOGIC_INVARIANTS.get(chapter_id, "ตรวจสอบเงื่อนไขโดเมนทุกข้อให้สอดคล้องกันและมีคำตอบเดียว")


def _lookup_curriculum_context(chapter_id: str, sub_skill_id: str) -> dict:
    curr = load_curriculum()
    for ch in curr.get("chapters", []):
        if ch["chapter_id"] == chapter_id:
            for sd in ch.get("sub_skill_details", []):
                if sd["sub_skill_id"] == sub_skill_id:
                    return {
                        "chapter_th": ch["name_th"],
                        "topics_th": sd.get("topics_th", []),
                        "ipst_applied_contexts": sd.get("ipst_applied_contexts", []),
                        "classic_traps": sd.get("classic_traps", []),
                    }
    return {"chapter_th": chapter_id, "topics_th": [], "ipst_applied_contexts": [], "classic_traps": []}


def build_slots_for_mode(
    mode: GenerationMode,
    subskill_probs: dict[str, float],
    cross_topic_pairs: dict[str, list[tuple[str, int]]] | None = None,
    seed: int | None = None,
    sample_subskills: bool | None = None,
    chapter_id: str | None = None,
) -> list[ExamSlot]:
    """Build target exam slots for QUESTION (1), MINI-TEST (15 diverse), or MOCK-TEST (30 predicted).

    ``chapter_id`` limits QUESTION mode to one chapter (targeted practice); None = any chapter.

    MOCK-TEST draws its sub-skills weighted by predicted probability (``sample_subskills``, default on; set the
    env var ``MOCK_SAMPLE_SUBSKILLS=0`` for the fixed top-ranked forecast set).
    """
    if mode == "mock_test":
        if sample_subskills is None:
            sample_subskills = os.environ.get("MOCK_SAMPLE_SUBSKILLS", "1").strip() not in ("0", "false", "no")
        return allocate_blueprint_slots(
            subskill_probs,
            cross_topic_pairs=cross_topic_pairs,
            rng=random.Random(seed) if sample_subskills else None,
        )

    rng = random.Random(seed)
    syllabus = load_syllabus()
    cross_topic_pairs = cross_topic_pairs or {}

    chapter_pool: list[tuple[str, str, list[str]]] = [
        (strand.id, ch.id, list(ch.sub_skills))
        for strand in syllabus.strands
        for ch in strand.chapters
    ]

    if mode == "question":
        pool = [c for c in chapter_pool if c[1] == chapter_id] if chapter_id else chapter_pool
        if not pool:
            raise ValueError(f"Unknown chapter: {chapter_id!r}")
        strand_id, ch_id, skills = rng.choice(pool)
        sk = rng.choice(skills)
        fmt = rng.choices([QuestionFormat.MCQ_5, QuestionFormat.NUMERIC], weights=[5, 1])[0]
        sec_list = cross_topic_pairs.get(ch_id, [])
        return [
            ExamSlot(
                slot_number=1,
                strand_id=strand_id,
                chapter_id=ch_id,
                sub_skill_id=sk,
                secondary_chapter=sec_list[0][0] if sec_list else None,
                question_format=fmt,
                predicted_prob=round(subskill_probs.get(sk, 0.02), 5),
                rationale=f"Random single question from chapter '{ch_id}'",
            )
        ]

    # MINI-TEST: 15 questions spanning 15 distinct chapters (maximal diversity across all 16 chapters)
    # 12 MCQ (slots 1-12) + 3 Numeric (slots 13-15)
    rng.shuffle(chapter_pool)
    chosen_chapters = chapter_pool[:15]
    slots: list[ExamSlot] = []
    for idx, (strand_id, ch_id, skills) in enumerate(chosen_chapters, start=1):
        sk = rng.choice(skills)
        fmt = QuestionFormat.MCQ_5 if idx <= 12 else QuestionFormat.NUMERIC
        sec_list = cross_topic_pairs.get(ch_id, [])
        slots.append(
            ExamSlot(
                slot_number=idx,
                strand_id=strand_id,
                chapter_id=ch_id,
                sub_skill_id=sk,
                secondary_chapter=sec_list[0][0] if sec_list else None,
                question_format=fmt,
                predicted_prob=round(subskill_probs.get(sk, 0.02), 5),
                rationale=f"Diverse mini-test slot from chapter '{ch_id}'",
            )
        )
    return slots


def generate_verified_slot(
    slot: ExamSlot,
    traps: list[str],
    historical_stems: list[str],
    provider: str = "gemini",
    model_name: str = "gemini-3.5-flash-lite",
    max_retries: int = 5,
    _allow_fallback: bool = True,
    cancel_event: threading.Event | None = None,
    used_archetypes: set[str] | None = None,
    difficulty_level: int = 1,
    session_stems: list[str] | None = None,
    used_rag_ids: set[str] | None = None,
    call_role: str = "generate",
) -> dict:
    """Generate a single original IPST-style A-Level 70 question and verify it with SymPy."""
    check_cancelled(cancel_event)
    diff_prof = get_difficulty_profile(difficulty_level)
    effective_retries = min(max_retries, 2) if provider == "ollama" else max_retries
    slot, seed_obj = _resolve_seed(slot, difficulty_level, used_archetypes)
    if seed_obj is None and not llm_code_allowed():
        raise _no_seed_error(slot)
    ctx = _lookup_curriculum_context(slot.chapter_id, slot.sub_skill_id)
    slot_lessons = lessons_mod.lessons_for(
        slot.chapter_id, slot.sub_skill_id, getattr(seed_obj, "archetype_id", "") or ""
    )
    _, diversity_hint = sample_diversity_directive(
        slot.chapter_id, used_archetypes=used_archetypes, seeded=seed_obj is not None
    )
    few_shot_block = format_few_shot_block(slot.chapter_id, k=1)
    rag_block, rag_ids, rag_stems = get_past_exam_bank().format_reference_context(
        chapter_id=slot.chapter_id,
        sub_skill_id=slot.sub_skill_id,
        difficulty_level=difficulty_level,
        k=2,
        exclude_ids=used_rag_ids,
    )
    if used_rag_ids is not None:
        used_rag_ids.update(rag_ids)
    rag_section = f"\n{rag_block}" if rag_block else ""
    locked_choices: list[str] | None = None
    locked_answer: str | None = None
    if seed_obj and provider == "ollama":
        if slot.question_format == QuestionFormat.MCQ_5:
            locked_choices, locked_answer = build_deterministic_mcq_choices(
                seed_obj.exact_answer, slot.chapter_id
            )
            choice_hint = (
                f"  • ตัวเลือก 5 ข้อที่ล็อกไว้แล้ว: {locked_choices} | หมายเลขคำตอบที่ถูก = '{locked_answer}' (ค่า = `{seed_obj.exact_answer}`)\n"
            )
        else:
            locked_choices = []
            locked_answer = seed_obj.exact_answer
            choice_hint = f"  • คำตอบอัตนัยที่ล็อกไว้แล้ว = `{locked_answer}`\n"
        seed_block = (
            f"\n- **[บังคับ 100% สำหรับ Local Model] นำเงื่อนไขและตัวเลขทุกตัวจาก SymPy-First Seed ด้านล่างไปแต่งเป็นโจทย์ภาษาไทย ห้ามเปลี่ยนตัวเลขแม้แต่ตัวเดียว:**\n"
            f"  {seed_obj.params_description_th}\n"
            f"{choice_hint}"
            f"  • ไม่ต้องเขียน `sympy_code` (ให้เป็นสตริงว่าง)\n"
        )
    elif seed_obj:
        seed_block = (
            f"\n- **ตัวเลขแกนกลางที่ผ่าน SymPy แล้ว (บังคับใช้ตัวเลขทุกตัวในโจทย์ ห้ามเปลี่ยน แล้วแต่งเป็นโจทย์ประยุกต์ภาษาไทย):**\n"
            f"  {seed_obj.params_description_th}\n"
            f"  • คำตอบที่ถูกต้อง = `{seed_obj.exact_answer}` — `answer` (และตัวเลือกที่ถูก) ต้องเท่ากับค่านี้ทางคณิตศาสตร์\n"
            f"  • ไม่ต้องเขียน `sympy_code` (ให้เป็นสตริงว่าง) ระบบคำนวณคำตอบจาก seed นี้เอง\n"
        )
    else:
        seed_block = ""
    target_pos = random.randint(1, 5)
    fmt_instruction = (
        f"ปรนัย 5 ตัวเลือก (choices_latex ต้องมี 5 ตัวเลือกที่เป็นตัวเลข/ค่าไม่ซ้ำกัน เรียงจากน้อยไปมาก และวางคำตอบที่ถูกไว้ที่ตัวเลือกที่ '{target_pos}' เพื่อกระจายตำแหน่งคำตอบไม่ให้กองอยู่ข้อ 3)"
        if slot.question_format == QuestionFormat.MCQ_5
        else (
            "อัตนัยระบายคำตอบตัวเลข Part 2 (choices_latex=[]): กฎเหล็กกระดาษคำตอบ สสวท. — "
            "คำตอบสุดท้ายต้องเป็นจำนวนไม่ติดลบ `0 <= answer <= 9999.99` และทศนิยมไม่เกิน 2 ตำแหน่งเท่านั้น "
            "(ห้ามติดลบ ห้ามมีเครื่องหมาย `-` และห้ามตอบเศษส่วน `/` เช่น `3/16` — ถ้าคิดได้ติดลบหรือเศษส่วน "
            "ให้ปรับคำถามเป็นค่าสัมบูรณ์ `|ans|` หรือคูณสเกลเช่น `16P` เพื่อให้ฝนคำตอบบวกที่ลงตัวได้จริง!)"
        )
    )

    if seed_obj is not None:
        rule_5 = (
            "5. ใช้ตัวเลขจาก SymPy-First Seed ให้ครบทุกตัว และให้ `answer`, `choices_latex` และ `solution_steps_th` ตรงกับคำตอบของ seed "
            "— **ห้ามแอบแก้ไขตัวเลขโจทย์หรือเขียนว่า \"ปรับโจทย์/ปรับเวกเตอร์/ขออภัย\" ใน `solution_steps_th` เด็ดขาด!** "
            "และตัวเลือกห้ามเท่ากันทางคณิตศาสตร์ (เช่น 0.5 กับ 1/2)"
        )
        rule_7 = "7. ไม่ต้องเขียน `sympy_code` (ส่งเป็นสตริงว่าง) ระบบคำนวณคำตอบจาก seed เอง"
    else:
        rule_5 = '5. เลือกใช้ตัวเลขในโจทย์ที่ **คิดเลขลงตัวและไม่ซับซ้อนเกินไป** เพื่อให้คำตอบของ `sympy_code`, `choices_latex`, และ `solution_steps_th` ตรงกันเป๊ะ 100% — **ห้ามแอบแก้ไขตัวเลขโจทย์หรือเขียนว่า "ปรับโจทย์/ปรับเวกเตอร์/ขออภัย" ใน `solution_steps_th` เด็ดขาด!**'
        rule_7 = '7. ในฟิลด์ `sympy_code` ต้องเขียนโค้ด Python ที่ใช้ `sp` (sympy) คำนวณหาคำตอบจริงจากเงื่อนไขโจทย์ + ใส่ `assert` ครบ 4 ด้าน: (ก) กรองโดเมนแล้ว `assert len(valid_sols) == 1` (ข) แก้ทุกเงื่อนไขเป็นระบบสมการเดียวกันแล้ว `assert` ว่าไม่ขัดแย้งกัน (ค) `assert` นิยามคณิตศาสตร์ (เช่น ลิมิตซ้าย=ขวา=f(c), det!=0) (ง) `assert len(ANSWER.free_symbols) == 0` ห้ามติดตัวแปรอิสระ (ห้าม hardcode `ANSWER = ...` และห้ามใส่หมายเลขตัวเลือก 1–5 ลงใน `ANSWER`)'
    prompt = f"""คุณคือผู้ออกข้อสอบ A-Level คณิตศาสตร์ประยุกต์ 1 รหัสวิชา 61 (สสวท. หลักสูตร 2560) สำหรับปี 2570
จงสร้างโจทย์ใหม่ 100% ข้อที่ {slot.slot_number} ตามโหมดความยาก: {diff_prof['directive']}
สเปกรายละเอียด:
- บทหลัก: {ctx['chapter_th']} ({slot.chapter_id})
- ทักษะย่อยเป้าหมาย: {slot.sub_skill_id}
- หัวข้อในหลักสูตร สสวท.: {', '.join(ctx['topics_th'])}
- บทบูรณาการเสริม (ถ้าเหมาะสม): {slot.secondary_chapter or 'ไม่มี'}
- รูปแบบข้อสอบ: {fmt_instruction}
- บริบทประยุกต์สไตล์ สสวท.: {', '.join(ctx['ipst_applied_contexts'])}
- ความหลากหลายรอบนี้ (ห้ามซ้ำแม่แบบเดิม): {diversity_hint}
- จุดหลอกที่ควรแฝงในตัวเลือกหลอก: {', '.join(traps[:3] or ctx['classic_traps'])}
- กฎลอจิกเฉพาะบทนี้ (ห้ามละเมิด): {_chapter_guard_hint(slot.chapter_id)}{seed_block}{few_shot_block}{rag_section}

กฎเหล็ก:
1. ห้ามใช้เนื้อหานอกหลักสูตร 2560 (ห้ามใช้โลปิตาล, กำหนดการเชิงเส้น, ทฤษฎีจำนวนแบบเก่า)
2. **ห้ามสร้างเงื่อนไขขัดแย้งกันเองเด็ดขาด!** ตรวจสอบก่อนเสมอว่าทุกสมการ เงื่อนไขโดเมน (เช่น $x \neq 0$, ข้อมูลเรียงจากน้อยไปมาก, ลิมิตซ้าย=ขวา=$f(c)$, สมบัติภาคตัดกรวยจริง) เป็นจริงพร้อมกันและมีคำตอบเดียวที่หาได้เสมอ
3. คำตอบต้องเป็น **ค่าตัวเลขเดี่ยวที่แน่นอน** เท่านั้น (เช่น `12`, `-3.5`, `$\\frac{5}{2}$`, `$\\sqrt{3}$`) — **ห้ามใช้ช่วงคำตอบ `(a, b)`, `[a, b]`, `\\infty` หรือเซต `{...}` เป็นตัวเลือก!** สำหรับโจทย์อสมการให้ถามหา *"ผลบวกของจำนวนเต็มที่เป็นคำตอบ"*, *"จำนวนเต็มน้อยที่สุดที่สอดคล้อง"*, หรือ *"ค่าของ $a+b$ เมื่อเซตคำตอบคือ $(a, b)$"* และสำหรับบทตรรกศาสตร์/เซต ให้ถามเป็น **จำนวนข้อที่ถูกต้อง / จำนวนสมาชิก** (ห้ามใส่ข้อความภาษาไทยใน `choices_latex`)
4. ใช้ LaTeX มาตรฐาน KaTeX ที่ถูกต้อง 100% ครบทุกสัญลักษณ์พิเศษทางคณิตศาสตร์ (ใส่เครื่องหมาย `$` เปิด-ปิดให้ครบคู่ และ escape backslash ใน JSON ให้ถูก เช่น `\\neq`, `\\leq`, `\\geq`, `\\times`, `\\cdot`, `\\frac`, `\\sqrt`, `\\land`, `\\lor`, `\\rightarrow`, `\\leftrightarrow`, `\\sim`, `\\neg`, `\\equiv`, `\\forall`, `\\exists`, `\\in`, `\\notin`, `\\subset`, `\\cup`, `\\cap`, `\\emptyset`, `\\vec{{u}}`, `\\sum`, `\\int`, `\\lim`, `\\begin{{bmatrix}}...\\end{{bmatrix}}`)
{rule_5}
6. ประเมินระดับความยากเป็น `difficulty_stars` ตั้งแต่ 1 ถึง 5 ดาว (1=พื้นฐานมาก, 2=ค่อนข้างง่าย, 3=มาตรฐาน A-Level, 4=ยาก/บูรณาการ, 5=ยากมาก/คัดแยกคะแนน)
{rule_7}
{_style_guide_prompt_block(slot.question_format)}{lessons_mod.prompt_block(slot_lessons)}
"""

    last_error = ""
    last_computed: str | None = None
    last_draft_summary = ""
    for attempt in range(effective_retries + 1):
        check_cancelled(cancel_event)
        run_log.bump("solo_attempts")
        set_ai_activity(
            "working",
            f"แต่งโจทย์ข้อ {slot.slot_number} • {ctx['chapter_th']}",
            f"โมเดล {model_name} (รอบที่ {attempt + 1}/{effective_retries + 1})"
            + (" • ใช้ SymPy-First Seed" if seed_obj else ""),
        )
        print(
            f"[gen] slot={slot.slot_number} ({slot.sub_skill_id}) provider={provider}:{model_name} attempt={attempt + 1}/{effective_retries + 1}...",
            flush=True,
        )
        if last_error and seed_obj is not None:
            locked_hint = ""
            if slot.question_format == QuestionFormat.MCQ_5 and attempt <= 2:
                det_ch, det_ans = build_deterministic_mcq_choices(seed_obj.exact_answer, slot.chapter_id)
                locked_hint = f"\nแนะนำให้ใช้ตัวเลือกที่ตรงกับคำตอบนี้: choices_latex={det_ch}, answer='{det_ans}'"
            retry_hint = (
                f"\n\nรอบก่อนไม่ผ่านการตรวจเพราะ: {last_error}\n"
                f"ใช้ตัวเลขของ SymPy-First Seed ให้ครบทุกตัว และคำตอบที่ถูกต้องของโจทย์นี้คือ `{seed_obj.exact_answer}` "
                f"จงแก้ `stem_latex`, `choices_latex`, `answer` และ `solution_steps_th` ให้ตรงกับค่านี้{locked_hint}"
            )
        elif last_error:
            if last_computed and attempt <= 2:
                locked_hint = ""
                if slot.question_format == QuestionFormat.MCQ_5:
                    det_ch, det_ans = build_deterministic_mcq_choices(last_computed, slot.chapter_id)
                    locked_hint = f"\nแนะนำให้ใช้ตัวเลือกที่ตรงกับค่าจริงนี้เลย: choices_latex={det_ch}, answer='{det_ans}'"
                retry_hint = (
                    f"\n\nรอบก่อนไม่ผ่านการตรวจ SymPy เพราะ: {last_error}\n"
                    f"โจทย์และโค้ดเดิมของคุณคำนวณด้วย SymPy ได้ค่าจริงคือ `{last_computed}`:\n"
                    f"{last_draft_summary}\n"
                    f"จงแก้ `choices_latex`, `answer`, และ `solution_steps_th` ให้ตรงกับค่าจริง `{last_computed}` "
                    f"(หรือปรับตัวเลขในโจทย์ให้คิดลงตัวง่ายๆ แล้วให้ `ANSWER` ใน `sympy_code` ตรงกับตัวเลือกที่ถูกเป๊ะ 100%){locked_hint}"
                )
            else:
                retry_hint = (
                    f"\n\nรอบก่อนไม่ผ่านการตรวจ SymPy เพราะ: {last_error}\n"
                    f"จงสร้างโจทย์ใหม่ที่ใช้ตัวเลขจำนวนเต็มขนาดเล็ก คิดเลขลงตัวง่ายๆ "
                    f"และตรวจให้แน่ใจว่า `ANSWER` จาก `sympy_code` ตรงกับคำตอบและตัวเลือกที่ถูกต้อง 100%"
                )
        else:
            retry_hint = ""
        try:
            with run_log.llm_role(call_role if attempt == 0 else "repair"):
                raw = generate_structured_json(
                    provider=provider,
                    model=model_name,
                    prompt=prompt + retry_hint,
                    schema_cls=GeneratedQuestionDraft,
                    temperature=0.45 if attempt == 0 else 0.15,
                    thinking_budget=diff_prof["thinking_budget"] if attempt == 0 else min(384, max(256, diff_prof["thinking_budget"])),
                    cancel_event=cancel_event,
                )
            draft = _sanitize_draft(raw)
        except JobCancelledError:
            raise
        except ValidationError as val_exc:
            check_cancelled(cancel_event)
            last_error = f"Invalid/truncated JSON output: {str(val_exc)[:180]}"
            run_log.bump("json_invalid")
            _record_failure(slot, "JSON_INVALID", last_error, None, seed_obj, stage="generate")
            set_ai_activity(
                "working",
                f"ข้อ {slot.slot_number} JSON ไม่ครบ • กำลังให้แก้ใหม่",
                f"รอบที่ {attempt + 1}/{effective_retries + 1} • {ctx['chapter_th']}",
            )
            print(f"[gen] slot={slot.slot_number} RETRY (JSON): {last_error}", flush=True)
            time.sleep(0.1)
            continue
        check_cancelled(cancel_event)
        # Local Ollama with a seed: Python owns the choices and the key; the LLM only writes the wording.
        if provider == "ollama" and seed_obj is not None and locked_answer is not None and locked_choices is not None:
            draft = draft.model_copy(update={"choices_latex": list(locked_choices), "answer": locked_answer})
        set_ai_activity(
            "working",
            f"ตรวจคำตอบข้อ {slot.slot_number}",
            f"เทียบกับคำตอบของ seed + LaTeX + ตัวเลือก ({ctx['chapter_th']})",
        )
        if seed_obj is not None:
            # Seed-first: the answer comes from our seed; the LLM's code (if any) is never executed.
            chk = check_seeded_draft(
                seed_obj,
                question_format=slot.question_format,
                stem_latex=draft.stem_latex,
                choices_latex=draft.choices_latex,
                expected_answer=draft.answer,
                solution_steps_th=draft.solution_steps_th,
                chapter_id=slot.chapter_id,
                historical_stems=historical_stems,
                session_stems=session_stems,
                reference_stems=rag_stems,
            )
            _bump_seed_check(chk, slot, draft, seed_obj)
            if not chk.passed:
                last_error = chk.error or "seed-first check failed"
                print(f"[gen] slot={slot.slot_number} RETRY (seed-first {chk.gate}): {last_error}", flush=True)
                time.sleep(0.1)
                continue
            draft = draft.model_copy(update={"sympy_code": seed_obj.sympy_code})
            ver = _seed_check_to_result(chk, draft)
        else:
            # Only reachable with ALLOW_LLM_CODE=1 on a local machine (see src/seed_first.py).
            if rag_stems and is_too_similar_to_reference(draft.stem_latex, rag_stems, threshold=0.60):
                last_error = "โจทย์คล้ายกับตัวอย่างอ้างอิงในคลังข้อสอบเก่ามากเกินไป กรุณาเปลี่ยนสถานการณ์และโครงสร้างสมการใหม่ทั้งหมด"
                run_log.bump("anti_copy_reject")
                _record_failure(slot, "COPY_TOO_CLOSE", "stem too close to past-exam reference", draft, None, stage="code:anti_copy")
                print(f"[gen] slot={slot.slot_number} RETRY (Past-Exam Anti-Copy Guard)", flush=True)
                time.sleep(0.1)
                continue
            run_log.bump("llm_code_exec")
            ver = verify_generated_question(
                stem_latex=draft.stem_latex,
                question_format=slot.question_format,
                choices_latex=draft.choices_latex,
                expected_answer=draft.answer,
                sympy_code=draft.sympy_code,
                historical_stems=historical_stems,
                solution_steps_th=draft.solution_steps_th,
                chapter_id=slot.chapter_id,
                session_stems=session_stems,
                check_generated_history=True,
            )
        if ver.passed:
            # Plan B step 2: every item that passed the code gates is audited (fail-closed), seeded or not.
            # Local Ollama is the only exception (private use, small local models make a weak auditor).
            needs_llm_audit = provider != "ollama"
            if needs_llm_audit:
                verdicts = audit_items(
                    [(slot, draft, seed_obj.exact_answer if seed_obj is not None else ver.computed_answer)],
                    provider=provider,
                    model_name=model_name,
                    cancel_event=cancel_event,
                )
                v = verdicts.get(slot.slot_number) or AuditVerdict(audit_fail_open(), "auditor returned no verdict", "no_verdict")
                is_logical, logic_issue = v.ok, v.issue
                if not v.ok:
                    _record_failure(slot, failure_log.category_from_audit(v.kind, v.issue), v.issue, draft, seed_obj,
                                    stage=f"audit:{v.kind}")
            else:
                is_logical, logic_issue = True, ""
            if is_logical:
                GLOBAL_STEM_REGISTRY.register(draft.stem_latex, slot.chapter_id, slot.sub_skill_id)
                print(
                    f"[gen] slot={slot.slot_number} PASSED SymPy{' + Logic Audit' if needs_llm_audit else ' (SymPy-First Fast Gate)'} (ans={ver.computed_answer}, stars={draft.difficulty_stars})",
                    flush=True,
                )
                audit_state = "passed" if needs_llm_audit else "skipped_local"
                return _format_verified_item(
                    slot,
                    ctx,
                    draft,
                    ver,
                    trace={
                        "path": "solo" if _allow_fallback else "skill_fallback",
                        "attempts": attempt + 1,
                        "audit": audit_state,
                        "seeded": seed_obj is not None,
                        "seed_archetype": seed_obj.archetype_id if seed_obj is not None else "",
                        "answer_source": "seed" if seed_obj is not None else "llm_code",
                        "lessons": [l.id for l in slot_lessons],
                    },
                )
            run_log.bump("audit_reject")
            last_error = f"Logic audit rejected: {logic_issue}"
            print(f"[gen] slot={slot.slot_number} RETRY (Logic): {logic_issue}", flush=True)
            time.sleep(0.1)
            continue
        last_error = ver.error or "Unknown verification failure"
        run_log.bump("sympy_fail")
        _record_failure(slot, _legacy_failure_category(last_error), last_error, draft, seed_obj, stage="code:llm_sympy")
        set_ai_activity(
            "working",
            f"ข้อ {slot.slot_number} ไม่ผ่าน SymPy • ส่งแก้ใหม่",
            f"สาเหตุ: {last_error[:70]}",
        )
        last_computed = ver.computed_answer
        last_draft_summary = (
            f"- stem_latex: {draft.stem_latex[:300]}\n"
            f"- choices_latex: {draft.choices_latex}\n"
            f"- answer: {draft.answer}"
        )
        print(f"[gen] slot={slot.slot_number} RETRY: {last_error}", flush=True)
        time.sleep(0.1)

    # Fallback: if a stubborn sub-skill still failed, try an alternate sub-skill in the SAME strand so the exam never crashes
    check_cancelled(cancel_event)
    if _allow_fallback:
        syllabus = load_syllabus()
        for strand in syllabus.strands:
            if strand.id == slot.strand_id:
                alt_candidates = [
                    (ch.id, sk)
                    for ch in strand.chapters
                    for sk in ch.sub_skills
                    if sk != slot.sub_skill_id
                ]
                if alt_candidates:
                    run_log.bump("skill_fallback")
                    alt_ch, alt_sk = random.choice(alt_candidates)
                    print(
                        f"[gen] slot={slot.slot_number} switching stubborn skill '{slot.sub_skill_id}' -> '{alt_sk}' (same strand '{slot.strand_id}')",
                        flush=True,
                    )
                    alt_slot = ExamSlot(
                        slot_number=slot.slot_number,
                        strand_id=slot.strand_id,
                        chapter_id=alt_ch,
                        sub_skill_id=alt_sk,
                        secondary_chapter=None,
                        question_format=slot.question_format,
                        predicted_prob=slot.predicted_prob,
                        rationale=f"Fallback verified skill in strand '{slot.strand_id}'",
                    )
                    return generate_verified_slot(
                        slot=alt_slot,
                        traps=[],
                        historical_stems=historical_stems,
                        provider=provider,
                        model_name=model_name,
                        max_retries=2,
                        _allow_fallback=False,
                        cancel_event=cancel_event,
                        call_role="repair",
                    )

    raise RuntimeError(
        f"Slot {slot.slot_number} ({ctx['chapter_th']} / {slot.sub_skill_id}) failed SymPy verification: {last_error}"
    )


def render_mock_exam_markdown(
    exam_items: list[dict],
    title: str = "A-Level Math 1 (ปี 70) Predicted Mock Exam",
) -> str:
    lines = [f"# {title}\n", f"จำนวนข้อที่ผ่าน SymPy Verification: **{len(exam_items)} ข้อ**\n", "---\n"]
    for item in exam_items:
        stars = "★" * int(item.get("difficulty_stars", 3)) + "☆" * (5 - int(item.get("difficulty_stars", 3)))
        lines.append(
            f"### ข้อที่ {item['slot_number']} {stars} (`{item['chapter_id']}` / `{item['sub_skill_id']}` — {item['question_format']})"
        )
        lines.append(item["stem_latex"])
        if item["choices_latex"]:
            for idx, ch in enumerate(item["choices_latex"], start=1):
                lines.append(f"{idx}. {ch}")
        lines.append("")

    lines.extend(["---", "## เฉลยและแนวคิด (SymPy-Verified)\n"])
    for item in exam_items:
        stars = "★" * int(item.get("difficulty_stars", 3)) + "☆" * (5 - int(item.get("difficulty_stars", 3)))
        lines.append(
            f"- **ข้อ {item['slot_number']}** ({stars}): คำตอบ `{item['answer']}` (SymPy=`{item['sympy_computed_answer']}`) | จุดหลอก: {item['key_trap']}"
        )
        lines.append(f"  - แนวคิด: {item['solution_steps_th']}")
    return "\n".join(lines) + "\n"


class GeneratedBatchDraft(BaseModel):
    """Batch of up to 5 questions generated in a single LLM call for 3x-5x higher throughput."""

    items: list[GeneratedQuestionDraft] = Field(..., min_length=1)


def _format_verified_item(
    slot: ExamSlot,
    ctx: dict,
    draft: GeneratedQuestionDraft,
    ver,
    trace: dict | None = None,
) -> dict:
    payload = draft.model_dump()
    if slot.question_format == QuestionFormat.MCQ_5 and payload.get("choices_latex"):
        sorted_choices, remapped_ans = sort_mcq_choices_ascending(
            payload["choices_latex"], str(payload["answer"])
        )
        payload["choices_latex"] = sorted_choices
        payload["answer"] = remapped_ans
    return {
        "slot_number": slot.slot_number,
        "strand_id": slot.strand_id,
        "chapter_id": slot.chapter_id,
        "chapter_th": ctx["chapter_th"],
        "sub_skill_id": slot.sub_skill_id,
        "secondary_chapter": slot.secondary_chapter,
        "question_format": slot.question_format.value,
        "predicted_prob": slot.predicted_prob,
        "verified_sympy": True,
        "sympy_computed_answer": ver.computed_answer,
        "max_stem_similarity": ver.max_stem_similarity,
        "gate_trace": dict(trace or {}),
        **payload,
    }


def _draft_batch(
    batch_slots: list[ExamSlot],
    trap_bank: dict[str, list[str]],
    historical_stems: list[str],
    provider: str = "gemini",
    model_name: str = "gemini-3.5-flash-lite",
    cancel_event: threading.Event | None = None,
    used_archetypes: set[str] | None = None,
    difficulty_level: int = 1,
    exam_seen_stems: list[str] | None = None,
    repair_notes: dict[int, tuple[str, str]] | None = None,
) -> "_BatchDraft":
    """One generation call for a chunk of slots, then the code gates (no audit, no repair).

    With ``repair_notes`` ({slot_number: (category, reason)}) this is a batch *repair* call: each spec line
    says why the slot's previous draft was rejected, and the call is counted under role ``repair``.
    """
    check_cancelled(cancel_event)
    diff_prof = get_difficulty_profile(difficulty_level)
    spec_blocks = []
    ctxs = {}
    seeded_slots: set[int] = set()
    seed_by_slot: dict[int, object] = {}
    batch_used = used_archetypes if used_archetypes is not None else set()
    batch_rag_ids: set[str] = set()
    rag_stems_by_slot: dict[int, list[str]] = {}
    resolved_slots: list[ExamSlot] = []
    lessons_by_slot: dict[int, list[str]] = {}
    failures: dict[int, tuple[str, str]] = {}
    for idx, slot in enumerate(batch_slots, start=1):
        slot, seed_obj = _resolve_seed(slot, difficulty_level, batch_used)
        if seed_obj is None and not llm_code_allowed():
            raise _no_seed_error(slot)
        resolved_slots.append(slot)
        ctx = _lookup_curriculum_context(slot.chapter_id, slot.sub_skill_id)
        ctxs[slot.slot_number] = ctx
        traps = trap_bank.get(slot.sub_skill_id, []) or ctx["classic_traps"]
        target_pos = random.randint(1, 5)
        fmt_desc = (
            f"mcq_5 (5 ตัวเลือกเรียงจากน้อยไปมาก ห้ามมีคำภาษาไทยในตัวเลือก, วางคำตอบที่ถูกไว้ที่ตัวเลือกที่ '{target_pos}')"
            if slot.question_format == QuestionFormat.MCQ_5
            else "numeric Part 2 (choices_latex=[], คำตอบต้องเป็นจำนวนไม่ติดลบ 0<=ans<=9999.99 ทศนิยม<=2ตำแหน่ง ห้ามติดลบ ห้ามเศษส่วน /)"
        )
        if seed_obj is not None:
            seeded_slots.add(slot.slot_number)
            seed_by_slot[slot.slot_number] = seed_obj
        _, div_hint = sample_diversity_directive(slot.chapter_id, used_archetypes=batch_used, seeded=seed_obj is not None)
        rag_exs = get_past_exam_bank().retrieve_examples(
            chapter_id=slot.chapter_id,
            sub_skill_id=slot.sub_skill_id,
            difficulty_level=difficulty_level,
            k=1,
            exclude_ids=batch_rag_ids,
        )
        rag_hint = ""
        if rag_exs:
            ex = rag_exs[0]
            batch_rag_ids.add(str(ex["question_id"]))
            rag_stems_by_slot[slot.slot_number] = [str(ex.get("stem_latex") or "")]
            snip = str(ex.get("stem_latex") or "").replace("\n", " ").strip()[:160]
            yr = ex.get("exam_year_be") or "เก่า"
            trap_s = str(ex.get("key_trap") or "").strip()
            rag_hint = f" | ข้อสอบเก่าอ้างอิง [ปี {yr}] (ห้ามลอก ให้ดัดแปลงใหม่): {snip}" + (f" (จุดหลอก: {trap_s})" if trap_s else "")
        seed_hint = (
            f" | SymPy-Seed (บังคับใช้ตัวเลขทุกตัว ห้ามเปลี่ยน): {seed_obj.params_description_th} "
            f"| คำตอบที่ถูก = {seed_obj.exact_answer} (sympy_code ให้เป็นสตริงว่าง)"
            if seed_obj
            else " | ไม่มี SymPy-Seed: ต้องเขียน sympy_code เอง"
        )
        slot_lessons = lessons_mod.lessons_for(slot.chapter_id, slot.sub_skill_id, getattr(seed_obj, "archetype_id", "") or "")
        lessons_by_slot[slot.slot_number] = [l.id for l in slot_lessons]
        note = (repair_notes or {}).get(slot.slot_number)
        repair_hint = (
            f" | รอบก่อนไม่ผ่าน [{note[0]}]: {str(note[1])[:160]} (แก้จุดนี้ให้ถูก)" if note else ""
        )
        spec_blocks.append(
            f"{idx}) ข้อที่ {slot.slot_number} | บท: {ctx['chapter_th']} ({slot.chapter_id}) | ทักษะ: {slot.sub_skill_id} "
            f"| บทเสริม: {slot.secondary_chapter or '-'} | รูปแบบ: {fmt_desc} | จุดหลอก: {', '.join(traps[:2])} "
            f"| {div_hint} | กฎลอจิกบทนี้: {_chapter_guard_hint(slot.chapter_id)}{seed_hint}{rag_hint}{lessons_mod.inline_hint(slot_lessons)}{repair_hint}"
        )

    batch_slots = resolved_slots
    if len(seeded_slots) == len(batch_slots):
        rule_4 = (
            "4. ทุกข้อมี SymPy-Seed: ใช้ตัวเลขของ seed ให้ครบทุกตัว ให้ `answer` (และตัวเลือกที่ถูก) เท่ากับคำตอบของ seed "
            "ตัวเลือกห้ามเท่ากันทางคณิตศาสตร์ (เช่น 0.5 กับ 1/2) ไม่ต้องเขียน `sympy_code` (ส่งเป็นสตริงว่าง) "
            'และ **ห้ามแก้ตัวเลขโจทย์หรือเขียน "ขออภัย/ปรับโจทย์" ใน `solution_steps_th` เด็ดขาด!**'
        )
    else:
        rule_4 = (
            "4. ข้อที่มี SymPy-Seed: ใช้ตัวเลขของ seed ครบทุกตัว ให้ `answer` เท่ากับคำตอบของ seed และส่ง `sympy_code` เป็นสตริงว่าง; "
            "ข้อที่ไม่มี seed: `sympy_code` ต้องใช้ `sp` (sympy) คำนวณค่าคำตอบจริงแล้วกำหนดลงตัวแปร `ANSWER` "
            '(ห้ามใส่หมายเลขตัวเลือก 1–5 ลงใน `ANSWER`) และ **ห้ามแก้ตัวเลขโจทย์หรือเขียน "ขออภัย/ปรับโจทย์" ใน `solution_steps_th` เด็ดขาด!**'
        )
    prompt = rf"""คุณคือผู้ออกข้อสอบ A-Level คณิตศาสตร์ประยุกต์ 1 รหัสวิชา 61 (สสวท. หลักสูตร 2560) สำหรับปี 2570
จงสร้างโจทย์ใหม่ 100% จำนวน {len(batch_slots)} ข้อ ตามโหมดความยาก: {diff_prof['directive']}
เรียงตามลำดับสเปกด้านล่างในฟิลด์ `items` (ต้องครบ {len(batch_slots)} ข้อ):
{chr(10).join(spec_blocks)}

กฎเหล็กทุกข้อ:
1. ห้ามใช้เนื้อหานอกหลักสูตร 2560 (ห้ามใช้โลปิตาล, กำหนดการเชิงเส้น, ทฤษฎีจำนวนแบบเก่า)
2. คำตอบต้องเป็นค่าตัวเลขเดี่ยวที่แน่นอน ห้ามใช้ช่วง `(a, b)` / `\\infty` หรือข้อความภาษาไทยในตัวเลือก; และสำหรับข้อ `numeric` (Part 2 ระบายตัวเลข) คำตอบต้องอยู่ในช่วง `0 <= ans <= 9999.99` ทศนิยมไม่เกิน 2 ตำแหน่ง ห้ามติดลบและห้ามเป็นเศษส่วน `/` เด็ดขาด
3. ประเมิน `difficulty_stars` 1–5 ดาวให้ตรงความยากจริง (เป้าหมาย {diff_prof['target_stars']})
{rule_4}
"""

    batch_seen_stems = exam_seen_stems if exam_seen_stems is not None else []
    sympy_passed: list[tuple[ExamSlot, GeneratedQuestionDraft, object]] = []
    try:
        set_ai_activity(
            "working",
            f"สร้างชุดย่อย {len(batch_slots)} ข้อพร้อมกัน (ข้อ {batch_slots[0].slot_number}–{batch_slots[-1].slot_number})",
            f"ส่งคำสั่ง Batch ไปยัง {model_name}...",
        )
        print(
            f"[gen-batch] slots={[s.slot_number for s in batch_slots]} provider={provider}:{model_name} (1 call for {len(batch_slots)} Qs)...",
            flush=True,
        )
        with run_log.llm_role("repair" if repair_notes else "generate"):
            batch_draft = generate_structured_json(
                provider=provider,
                model=model_name,
                prompt=prompt,
                schema_cls=GeneratedBatchDraft,
                temperature=0.4,
                timeout_seconds=90.0 if difficulty_level == 1 else 115.0,
                thinking_budget=diff_prof["thinking_budget"],
                cancel_event=cancel_event,
            )
        check_cancelled(cancel_event)
        set_ai_activity(
            "working",
            f"กำลังตรวจ SymPy ทั้ง {len(batch_slots)} ข้อ",
            "เช็กคำตอบจริง + โดเมน + 5 ตัวเลือกไม่ซ้ำ + LaTeX",
        )
        for slot, raw_draft in zip(batch_slots, batch_draft.items):
            draft = _sanitize_draft(raw_draft)
            slot_rag_stems = rag_stems_by_slot.get(slot.slot_number, [])
            seed_ref = seed_by_slot.get(slot.slot_number)
            if seed_ref is not None:
                # Seed-first: compare with the seed's answer; never run the LLM's code.
                chk = check_seeded_draft(
                    seed_ref,
                    question_format=slot.question_format,
                    stem_latex=draft.stem_latex,
                    choices_latex=draft.choices_latex,
                    expected_answer=draft.answer,
                    solution_steps_th=draft.solution_steps_th,
                    chapter_id=slot.chapter_id,
                    historical_stems=historical_stems,
                    session_stems=list(batch_seen_stems),
                    reference_stems=slot_rag_stems,
                )
                _bump_seed_check(chk, slot, draft, seed_ref)
                if not chk.passed:
                    failures[slot.slot_number] = (failure_log.GATE_CATEGORY.get(chk.gate or "", "OTHER"), chk.error or "")
                if chk.passed:
                    draft = draft.model_copy(update={"sympy_code": seed_ref.sympy_code})
                ver = _seed_check_to_result(chk, draft)
            else:
                if slot_rag_stems and is_too_similar_to_reference(draft.stem_latex, slot_rag_stems, threshold=0.60):
                    run_log.bump("anti_copy_reject")
                    _record_failure(slot, "COPY_TOO_CLOSE", "stem too close to past-exam reference", draft, None, stage="code:anti_copy")
                    failures[slot.slot_number] = ("COPY_TOO_CLOSE", "stem too close to past-exam reference")
                    print(f"[gen-batch] slot={slot.slot_number} SKIP (Past-Exam Anti-Copy Guard) -> will repair", flush=True)
                    continue
                run_log.bump("llm_code_exec")
                ver = verify_generated_question(
                    stem_latex=draft.stem_latex,
                    question_format=slot.question_format,
                    choices_latex=draft.choices_latex,
                    expected_answer=draft.answer,
                    sympy_code=draft.sympy_code,
                    historical_stems=historical_stems,
                    solution_steps_th=draft.solution_steps_th,
                    chapter_id=slot.chapter_id,
                    session_stems=list(batch_seen_stems),
                    check_generated_history=True,
                )
                if not ver.passed:
                    run_log.bump("sympy_fail")
                    _record_failure(slot, _legacy_failure_category(ver.error or ""), ver.error or "", draft, None, stage="code:llm_sympy")
                    failures[slot.slot_number] = (_legacy_failure_category(ver.error or ""), ver.error or "")
            if ver.passed:
                batch_seen_stems.append(draft.stem_latex)
                sympy_passed.append((slot, draft, ver))
            else:
                print(
                    f"[gen-batch] slot={slot.slot_number} failed checks ({ver.error}) -> repairing solo",
                    flush=True,
                )
        for sl in batch_slots[len(batch_draft.items):]:
            run_log.bump("batch_items_missing")
            _record_failure(sl, "JSON_INVALID", f"batch returned {len(batch_draft.items)} of {len(batch_slots)} items",
                            None, seed_by_slot.get(sl.slot_number), stage="generate")
            failures[sl.slot_number] = ("JSON_INVALID", "item missing from the batch answer")

    except JobCancelledError:
        raise
    except Exception as exc:
        err_str = str(exc)
        if any(tok in err_str for tok in ("429", "RESOURCE_EXHAUSTED", "โควตารายวัน", "unavailable")):
            raise
        run_log.bump("batch_call_failed")
        cat = "JSON_INVALID" if isinstance(exc, (ValidationError, json.JSONDecodeError)) else "OTHER"
        for sl in batch_slots:
            _record_failure(sl, cat, f"batch call failed: {type(exc).__name__}", None, seed_by_slot.get(sl.slot_number),
                            stage="generate")
            failures[sl.slot_number] = (cat, f"batch call failed: {type(exc).__name__}")
        print(f"[gen-batch] batch call failed ({exc}) -> falling back to solo slots", flush=True)


    check_cancelled(cancel_event)
    return _BatchDraft(
        slots=list(batch_slots),
        ctxs=ctxs,
        seed_by_slot=seed_by_slot,
        passed=sympy_passed,
        seen_stems=batch_seen_stems,
        used_archetypes=batch_used,
        lessons_by_slot=lessons_by_slot,
        failures=failures,
    )


@dataclasses.dataclass
class _BatchDraft:
    slots: list
    ctxs: dict
    seed_by_slot: dict
    passed: list  # (slot, draft, VerificationResult) that passed the code gates, not audited yet
    seen_stems: list
    used_archetypes: set
    lessons_by_slot: dict = dataclasses.field(default_factory=dict)
    failures: dict = dataclasses.field(default_factory=dict)  # slot_number -> (category, reason)


def _expected_answer(bd: _BatchDraft, slot: ExamSlot, ver) -> str | None:
    seed = bd.seed_by_slot.get(slot.slot_number)
    return seed.exact_answer if seed is not None else ver.computed_answer


def _accept_audited(
    pending: list[tuple["_BatchDraft", ExamSlot, GeneratedQuestionDraft, object]],
    provider: str,
    model_name: str,
    cancel_event: threading.Event | None,
) -> dict[int, dict]:
    """Audit every pending item (AUDIT_BATCH_SIZE per call, fail-closed) and format the accepted ones."""
    if not pending:
        return {}
    verdicts = audit_items(
        [(slot, draft, _expected_answer(bd, slot, ver)) for bd, slot, draft, ver in pending],
        provider=provider,
        model_name=model_name,
        cancel_event=cancel_event,
    )
    accepted: dict[int, dict] = {}
    for bd, slot, draft, ver in pending:
        v = verdicts.get(slot.slot_number)
        if v is not None and v.ok:
            seed = bd.seed_by_slot.get(slot.slot_number)
            GLOBAL_STEM_REGISTRY.register(draft.stem_latex, slot.chapter_id, slot.sub_skill_id)
            accepted[slot.slot_number] = _format_verified_item(
                slot,
                bd.ctxs[slot.slot_number],
                draft,
                ver,
                trace={
                    "path": "batch",
                    "attempts": 1,
                    "audit": "passed",
                    "seeded": seed is not None,
                    "seed_archetype": getattr(seed, "archetype_id", ""),
                    "answer_source": "seed" if seed is not None else "llm_code",
                    "lessons": bd.lessons_by_slot.get(slot.slot_number, []),
                },
            )
        else:
            run_log.bump("audit_reject")
            issue = v.issue if v is not None else "no verdict"
            bd.failures[slot.slot_number] = (
                failure_log.category_from_audit(v.kind if v is not None else "no_verdict", issue), issue
            )
            _record_failure(
                slot,
                failure_log.category_from_audit(v.kind if v is not None else "no_verdict", issue),
                issue,
                draft,
                bd.seed_by_slot.get(slot.slot_number),
                stage=f"audit:{v.kind if v is not None else 'no_verdict'}",
            )
            print(f"[gen-batch] slot={slot.slot_number} rejected by logic audit ({issue}) -> repairing solo", flush=True)
    return accepted


_FATAL_TOKENS = ("429", "RESOURCE_EXHAUSTED", "โควตารายวัน", "is not configured", "disabled on this deployment")


def _solo_or_drop(slot: ExamSlot, *args, **kwargs) -> dict | None:
    """Solo repair; if the slot still fails every retry and fallback, take a verified pool item or drop the slot.

    One stubborn slot must not throw away the other 29 questions (and the quota already spent on them).
    Quota, missing-key and cancel errors still stop the run.
    """
    try:
        return generate_verified_slot(slot, *args, **kwargs)
    except JobCancelledError:
        raise
    except RuntimeError as exc:
        if any(t in str(exc) for t in _FATAL_TOKENS):
            raise
        cached = GLOBAL_POOL.checkout(
            sub_skill_id=slot.sub_skill_id,
            question_format=slot.question_format.value,
            slot_number=slot.slot_number,
        )
        if cached is not None:
            run_log.bump("slot_from_pool_after_fail")
            return cached
        run_log.bump("slot_dropped")
        print(f"[gen] slot={slot.slot_number} dropped after all retries: {exc}", flush=True)
        return None


def _repair_missing(
    missing_slots: list[ExamSlot],
    trap_bank: dict[str, list[str]],
    historical_stems: list[str],
    provider: str,
    model_name: str,
    cancel_event: threading.Event | None,
    batch_used: set[str],
    difficulty_level: int,
    batch_seen_stems: list[str],
    notes: dict[int, tuple[str, str]] | None = None,
) -> dict[int, dict]:
    verified_by_slot: dict[int, dict] = {}
    check_cancelled(cancel_event)
    if batch_repair_enabled() and len(missing_slots) >= 2 and provider != "ollama":
        # Plan B step 5: one generation call for every failed item of the chunk, each told its
        # failure category + reason, then one audit call. Only what still fails goes to solo repair.
        run_log.bump("batch_repair_calls")
        rbd = _draft_batch(
            missing_slots, trap_bank, historical_stems, provider, model_name, cancel_event,
            batch_used, difficulty_level, batch_seen_stems,
            repair_notes={s.slot_number: (notes or {}).get(s.slot_number, ("OTHER", "rejected")) for s in missing_slots},
        )
        fixed = _accept_audited([(rbd, s, d, v) for s, d, v in rbd.passed], provider, model_name, cancel_event)
        if fixed:
            run_log.bump("batch_repair_fixed", len(fixed))
        verified_by_slot.update(fixed)
        missing_slots = [s for s in missing_slots if s.slot_number not in fixed]
    if not missing_slots:
        return verified_by_slot
    if len(missing_slots) == 1 or provider in ("ollama", "gemini"):
        for slot in missing_slots:
            check_cancelled(cancel_event)
            rep_item = _solo_or_drop(
                slot,
                traps=trap_bank.get(slot.sub_skill_id, []),
                historical_stems=historical_stems,
                provider=provider,
                model_name=model_name,
                cancel_event=cancel_event,
                used_archetypes=batch_used,
                difficulty_level=difficulty_level,
                session_stems=batch_seen_stems,
                call_role="repair",
            )
            if rep_item is None:
                continue
            verified_by_slot[slot.slot_number] = rep_item
            batch_seen_stems.append(rep_item.get("stem_latex", ""))
    elif missing_slots:
        with ThreadPoolExecutor(max_workers=min(4, len(missing_slots))) as repair_pool:
            repair_futs = {
                submit_in_context(
                    repair_pool,
                    _solo_or_drop,
                    slot,
                    trap_bank.get(slot.sub_skill_id, []),
                    historical_stems,
                    provider,
                    model_name,
                    5,
                    True,
                    cancel_event,
                    batch_used,
                    difficulty_level,
                    batch_seen_stems,
                    call_role="repair",
                ): slot
                for slot in missing_slots
            }
            for fut in as_completed(repair_futs):
                check_cancelled(cancel_event)
                slot = repair_futs[fut]
                rep_item = fut.result()
                if rep_item is None:
                    continue
                verified_by_slot[slot.slot_number] = rep_item
                batch_seen_stems.append(rep_item.get("stem_latex", ""))

    return verified_by_slot


def generate_verified_batch(
    batch_slots: list[ExamSlot],
    trap_bank: dict[str, list[str]],
    historical_stems: list[str],
    provider: str = "gemini",
    model_name: str = "gemini-3.5-flash-lite",
    cancel_event: threading.Event | None = None,
    used_archetypes: set[str] | None = None,
    difficulty_level: int = 1,
    exam_seen_stems: list[str] | None = None,
) -> list[dict]:
    """Generate up to 5 questions in ONE call, run the code gates, audit every passed item, repair the rest."""
    bd = _draft_batch(
        batch_slots, trap_bank, historical_stems, provider, model_name, cancel_event,
        used_archetypes, difficulty_level, exam_seen_stems,
    )
    accepted = _accept_audited([(bd, s, d, v) for s, d, v in bd.passed], provider, model_name, cancel_event)
    missing = [s for s in bd.slots if s.slot_number not in accepted]
    accepted.update(
        _repair_missing(
            missing, trap_bank, historical_stems, provider, model_name, cancel_event,
            bd.used_archetypes, difficulty_level, bd.seen_stems, notes=bd.failures,
        )
    )
    return [accepted[s.slot_number] for s in bd.slots if s.slot_number in accepted]


def generate_mock_exam(
    slots: list[ExamSlot],
    trap_bank: dict[str, list[str]],
    historical_stems: list[str],
    output_json: Path,
    output_md: Path,
    limit: int | None = None,
    provider: str = "gemini",
    model_name: str = "gemini-3.5-flash-lite",
    max_workers: int | None = None,
    batch_size: int | None = None,
    on_progress: Callable[[int, int, ExamSlot], None] | None = None,
    use_pool: bool = True,
    pool: VerifiedQuestionPool | None = None,
    cancel_event: threading.Event | None = None,
    difficulty_level: int = 1,
    run_meta: dict | None = None,
    log_run: bool = True,
) -> list[dict]:
    """Generate and verify a mock exam, and record the run in ``results/runs/`` (see src/run_log.py)."""
    run_id = run_log.new_run_id()
    started = time.time()
    active_lessons = [l for l in lessons_mod.load_lessons() if l.status == "active"]
    meta = {
        "lessons_hash": lessons_mod.lessons_hash(active_lessons),
        "lessons_active": len(active_lessons),
        "provider": provider,
        "model": model_name,
        "difficulty_level": difficulty_level,
        "n_slots": len(slots[:limit] if limit else slots),
        "prompt_version": PROMPT_VERSION,
        "audit_mode": "fail_open" if audit_fail_open() else "fail_closed",
        "use_pool": use_pool,
        "gen_batch_size": effective_batch_size(provider, batch_size, difficulty_level),
        "experiment_gen_batch": experiment_gen_batch() is not None and batch_size is None,
        "pipeline_audit": pipeline_audit_enabled(),
        "batch_repair": batch_repair_enabled(),
        **(run_meta or {}),
    }
    with run_log.track_run() as stats, lessons_mod.use_lessons(active_lessons), failure_log.failure_context(
        mode=meta.get("mode", ""), model=f"{provider}:{model_name}", prompt_version=PROMPT_VERSION,
        lessons_hash=meta.get("lessons_hash", ""),
    ):
        try:
            results = _generate_mock_exam_impl(
                slots, trap_bank, historical_stems, output_json, output_md, limit, provider,
                model_name, max_workers, batch_size, on_progress, use_pool, pool, cancel_event,
                difficulty_level,
            )
        except JobCancelledError:
            if log_run:
                run_log.write_run_log(
                    run_id=run_id, started_at=started, status="cancelled", meta=meta,
                    counters=stats.snapshot(), items=[],
                )
            raise
        except Exception as exc:
            if log_run:
                run_log.write_run_log(
                    run_id=run_id, started_at=started, status="failed", meta=meta,
                    counters=stats.snapshot(), items=[], error=f"{type(exc).__name__}: {exc}",
                )
            raise
        if log_run:
            for it in results:
                it["run_id"] = run_id
            # Re-save so the exam JSON carries run_id (links each question to its run log line).
            output_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
            path = run_log.write_run_log(
                run_id=run_id, started_at=started, status="ok", meta=meta,
                counters=stats.snapshot(), items=results,
            )
            if path is not None:
                print(f"[run-log] saved {path}", flush=True)
    return results


def _generate_mock_exam_impl(
    slots: list[ExamSlot],
    trap_bank: dict[str, list[str]],
    historical_stems: list[str],
    output_json: Path,
    output_md: Path,
    limit: int | None,
    provider: str,
    model_name: str,
    max_workers: int | None,
    batch_size: int | None,
    on_progress: Callable[[int, int, ExamSlot], None] | None,
    use_pool: bool,
    pool: VerifiedQuestionPool | None,
    cancel_event: threading.Event | None,
    difficulty_level: int,
) -> list[dict]:
    check_cancelled(cancel_event)
    target_slots = slots[:limit] if limit else slots
    total = len(target_slots)
    eff_workers = max_workers if max_workers is not None else recommend_workers(provider)
    eff_batch = effective_batch_size(provider, batch_size, difficulty_level)
    active_pool = pool if pool is not None else GLOBAL_POOL
    results: list[dict] = []
    remaining_slots: list[ExamSlot] = []
    shared_used_archetypes: set[str] = set()
    shared_exam_stems: list[str] = []

    if use_pool:
        used_pool_ids: set[str] = set()
        for slot in target_slots:
            cached = active_pool.checkout(
                sub_skill_id=slot.sub_skill_id,
                question_format=slot.question_format.value,
                slot_number=slot.slot_number,
                exclude_ids=used_pool_ids,
                exam_seen_stems=shared_exam_stems,
                exclude_archetypes=shared_used_archetypes,
            )
            if cached is not None:
                used_pool_ids.add(cached["pool_id"])
                if cached.get("stem_latex"):
                    shared_exam_stems.append(str(cached["stem_latex"]))
                if cached.get("archetype_id"):
                    shared_used_archetypes.add(str(cached["archetype_id"]))
                run_log.bump("pool_hits")
                results.append(cached)
            else:
                remaining_slots.append(slot)
        if results and on_progress:
            on_progress(len(results), total, target_slots[min(len(results) - 1, total - 1)])
    else:
        remaining_slots = list(target_slots)

    rem_total = len(remaining_slots)
    if rem_total == 0:
        pass
    elif rem_total <= 1 or eff_batch <= 1:
        completed = len(results)
        for slot in remaining_slots:
            check_cancelled(cancel_event)
            if on_progress:
                on_progress(completed, total, slot)
            # One question asked for: show its real error. Several: a stubborn slot must not sink the rest.
            solo_fn = generate_verified_slot if total == 1 else _solo_or_drop
            item = solo_fn(
                slot=slot,
                traps=trap_bank.get(slot.sub_skill_id, []),
                historical_stems=historical_stems,
                provider=provider,
                model_name=model_name,
                cancel_event=cancel_event,
                used_archetypes=shared_used_archetypes,
                difficulty_level=difficulty_level,
                session_stems=shared_exam_stems,
            )
            check_cancelled(cancel_event)
            if item is None:
                continue
            if item.get("stem_latex"):
                shared_exam_stems.append(str(item["stem_latex"]))
            if use_pool:
                active_pool.add(item)
            results.append(item)
            completed += 1
            if on_progress:
                on_progress(completed, total, slot)
    else:
        chunks = [remaining_slots[i : i + eff_batch] for i in range(0, rem_total, eff_batch)]
        completed = len(results)
        workers = min(eff_workers, len(chunks))
        if on_progress:
            on_progress(completed, total, remaining_slots[0])
        # Phase 1+2: one generation call per chunk + code gates. With PIPELINE_AUDIT (default on), passed
        # items are audited as soon as AUDIT_BATCH_SIZE of them are ready, on a separate worker, while the
        # next chunks are still generating (the rate limiter paces both). Same number of audit calls.
        drafts: list[_BatchDraft] = []
        accepted: dict[int, dict] = {}
        pending: list = []
        audit_futs: list = []
        audit_size = audit_batch_size()
        pipelined = pipeline_audit_enabled()

        def _collect(fut) -> None:
            nonlocal completed
            got = fut.result()
            accepted.update(got)
            if use_pool and got:
                active_pool.add_many(list(got.values()))
            completed += len(got)
            if on_progress and got:
                on_progress(completed, total, remaining_slots[-1])

        with ThreadPoolExecutor(max_workers=workers) as pool_exec, ThreadPoolExecutor(max_workers=1) as audit_exec:
            future_map = {
                submit_in_context(
                    pool_exec,
                    _draft_batch,
                    chunk,
                    trap_bank,
                    historical_stems,
                    provider,
                    model_name,
                    cancel_event,
                    shared_used_archetypes,
                    difficulty_level,
                    shared_exam_stems,
                ): chunk
                for chunk in chunks
            }
            try:
                for fut in as_completed(future_map):
                    check_cancelled(cancel_event)
                    bd = fut.result()
                    drafts.append(bd)
                    pending.extend((bd, sl, d, v) for sl, d, v in bd.passed)
                    while pipelined and len(pending) >= audit_size:
                        part, pending = pending[:audit_size], pending[audit_size:]
                        run_log.bump("pipelined_audit_calls")
                        audit_futs.append(
                            submit_in_context(audit_exec, _accept_audited, part, provider, model_name, cancel_event)
                        )
                if pending:
                    audit_futs.append(
                        submit_in_context(audit_exec, _accept_audited, pending, provider, model_name, cancel_event)
                    )
                    pending = []
                for af in audit_futs:
                    check_cancelled(cancel_event)
                    _collect(af)
            except JobCancelledError:
                for f in (*future_map, *audit_futs):
                    f.cancel()
                raise
        drafts.sort(key=lambda bd: bd.slots[0].slot_number)
        # Phase 3: repair what failed, per chunk: one batch-repair call (with each item's failure category +
        # reason), then solo repair (generation + 1-item audit) for what still fails.
        for bd in drafts:
            missing = [sl for sl in bd.slots if sl.slot_number not in accepted]
            if not missing:
                continue
            repaired = _repair_missing(
                missing, trap_bank, historical_stems, provider, model_name, cancel_event,
                shared_used_archetypes, difficulty_level, shared_exam_stems, notes=bd.failures,
            )
            items = [repaired[sl.slot_number] for sl in missing if sl.slot_number in repaired]
            if use_pool:
                active_pool.add_many(items)
            results.extend(items)
            completed += len(items)
            if on_progress:
                on_progress(completed, total, missing[-1])
        results.extend(accepted[k] for k in sorted(accepted))

    check_cancelled(cancel_event)
    results.sort(key=lambda x: x["slot_number"])
    if 0 < len(results) < total:
        # A slot was dropped after every retry: number the remaining questions 1..n so the exam has no gap.
        for i, it in enumerate(results, start=1):
            it["slot_number"] = i
    elif not results and total:
        raise RuntimeError("No question passed the checks; please try again")

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    output_md.write_text(render_mock_exam_markdown(results), encoding="utf-8")
    return results
