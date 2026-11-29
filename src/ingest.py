"""Multimodal PDF/Image -> Structured ExamQuestion JSONL ingestion pipeline (google-genai)."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Iterable

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, ValidationError
from pypdf import PdfReader, PdfWriter

from src.schema import DatasetTier, ExamQuestion, load_syllabus


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
FALLBACK_MODELS = ["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-4-hydrogen"]
CHUNK_CHECKPOINT_PATH = PROJECT_ROOT / "data" / "parsed" / ".ingest_chunks.json"


class RejectedItem(BaseModel):
    question_ref: str = Field(..., description="Question number or short reference")
    reason: str = Field(..., description="Deprecated Syllabus 2551 topic reason")


class RawExtractedQuestion(BaseModel):
    """Flat, Gemini-Developer-API-compatible extraction item before strict ExamQuestion validation."""

    question_id: str
    exam_year_be: int | None = None
    question_number: int | None = None
    question_format: str = Field(..., description="'mcq_5' or 'numeric'")
    question_style: str = Field(..., description="'pure_math', 'word_problem', or 'visual_graph'")
    difficulty: str = Field(..., description="'easy', 'medium', or 'hard'")
    primary_chapter: str
    secondary_chapters: list[str] = Field(default_factory=list)
    sub_skills: list[str]
    stem_latex: str
    choices_latex: list[str] = Field(default_factory=list)
    answer: str
    key_trap: str = ""
    has_diagram: bool = False


class ExtractedBatch(BaseModel):
    """Wrapper schema for structured LLM extraction of multiple questions per PDF/chunk."""

    questions: list[RawExtractedQuestion] = Field(default_factory=list)
    rejected_out_of_syllabus: list[RejectedItem] = Field(default_factory=list)


def resolve_gemini_api_key() -> str:
    """Load GEMINI_API_KEY from environment or local .env without printing secrets."""
    load_dotenv(PROJECT_ROOT / ".env")
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY not found. Set it in your environment or local .env file (see .env.example)."
        )
    return key


def _normalize_year_be(yr: int | None, fallback: int | None = None) -> int | None:
    """Normalize 2-digit Thai BE (e.g. 60 -> 2560) or AD year (e.g. 2023 -> 2566)."""
    val = yr if yr is not None else fallback
    if val is None:
        return None
    if 35 <= val <= 80:
        return 2500 + val
    if 1990 <= val <= 2035:
        return val + 543
    if 2535 <= val <= 2580:
        return val
    return fallback


def _stem_fingerprint(stem: str) -> str:
    norm = re.sub(r"\s+", "", stem or "").lower()
    return hashlib.sha1(norm[:220].encode("utf-8")).hexdigest()


def _load_chunk_checkpoints() -> set[str]:
    if not CHUNK_CHECKPOINT_PATH.exists():
        return set()
    try:
        data = json.loads(CHUNK_CHECKPOINT_PATH.read_text(encoding="utf-8"))
        return set(data) if isinstance(data, list) else set()
    except Exception:
        return set()


def _mark_chunk_done(chunk_key: str) -> None:
    done = _load_chunk_checkpoints()
    done.add(chunk_key)
    CHUNK_CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    CHUNK_CHECKPOINT_PATH.write_text(json.dumps(sorted(done), ensure_ascii=False, indent=2), encoding="utf-8")


def _split_pdf_chunks(pdf_path: Path, chunk_pages: int = 3) -> list[tuple[int, int, bytes]]:
    """Split a PDF into (start_page_1based, end_page_1based, bytes) chunks."""
    reader = PdfReader(str(pdf_path))
    total = len(reader.pages)
    if total <= chunk_pages:
        return [(1, total, pdf_path.read_bytes())]
    chunks: list[tuple[int, int, bytes]] = []
    for start in range(0, total, chunk_pages):
        end = min(total, start + chunk_pages)
        writer = PdfWriter()
        for p_idx in range(start, end):
            writer.add_page(reader.pages[p_idx])
        buf = io.BytesIO()
        writer.write(buf)
        chunks.append((start + 1, end, buf.getvalue()))
    return chunks


def build_extraction_prompt(
    tier: DatasetTier,
    source_name: str,
    exam_year_be: int | None,
) -> str:
    syllabus = load_syllabus()
    taxonomy_lines = []
    for strand in syllabus.strands:
        for ch in strand.chapters:
            taxonomy_lines.append(f"- {ch.id}: {', '.join(ch.sub_skills)}")
    deprecated_str = ", ".join(syllabus.deprecated_topics_hard_filter)

    return f"""คุณคือผู้เชี่ยวชาญคณิตศาสตร์ ม.ปลาย หลักสูตร สสวท. 2560 (A-Level คณิตศาสตร์ประยุกต์ 1)
งานของคุณ: สกัดข้อสอบ **ทุกข้อที่ปรากฏในหน้าเหล่านี้** ให้เป็น JSON ที่ตรงตาม Schema อย่างเคร่งครัด (ห้ามข้ามข้อ)

ข้อมูลเมตาดาต้าของไฟล์นี้:
- tier: "{tier.value}"
- source_name: "{source_name}"
- default_exam_year_be: {exam_year_be if exam_year_be is not None else "null"}

กฎเหล็ก (ห้ามละเมิด):
1. เขียนโจทย์ (stem_latex) และตัวเลือก (choices_latex) เป็นภาษาไทย + LaTeX ที่ถูกต้อง 100%
2. primary_chapter และ secondary_chapters ต้องเลือกจากรายการ Chapter ID ด้านล่างเท่านั้น
3. sub_skills ต้องเลือกจาก Closed Taxonomy ด้านล่างเท่านั้น (ห้ามแต่งชื่อใหม่เอง)
4. ถ้าข้อใดเป็นเนื้อหาที่ถูกถอดออกจากหลักสูตร สสวท. 2560 ({deprecated_str}) ห้ามใส่ใน questions ให้แยกไปใส่ใน rejected_out_of_syllabus พร้อมระบุเหตุผล
5. สำหรับ mcq_5 ต้องมี choices_latex ครบ 5 ตัวเลือก และ answer เป็น '1' ถึง '5'
6. สำหรับ numeric ต้องให้ choices_latex เป็น [] และ answer เป็นตัวเลขที่ parse เป็น float ได้ (ถ้าเอกสารไม่มีเฉลยกำกับ ให้คำนวณคำตอบที่ถูกต้องแล้วใส่ลงไป)
7. ระบุ key_trap (จุดหลอกสำคัญที่ข้อสอบวัด) ให้กระชับใน 1 ประโยค
8. **สำคัญมากเรื่อง exam_year_be:** หากในหัวข้อโจทย์ระบุปีสอบของข้อนั้น (เช่น "9 สามัญ 60", "PAT1 มี.ค. 58", "A-Level 66", "ปี 2562") ให้แปลงเป็น พ.ศ. 4 หลักที่แท้จริงของข้อนั้น (เช่น 2560, 2558, 2566, 2562) ถ้าไม่ระบุจึงค่อยใช้ default_exam_year_be

Closed Taxonomy (chapter_id: sub_skills):
{chr(10).join(taxonomy_lines)}
"""


def load_existing_ids_and_stems(output_jsonl: Path) -> tuple[set[str], set[str]]:
    if not output_jsonl.exists():
        return set(), set()
    ids: set[str] = set()
    stems: set[str] = set()
    for line in output_jsonl.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if "question_id" in obj:
                ids.add(str(obj["question_id"]))
            if obj.get("stem_latex"):
                stems.add(_stem_fingerprint(str(obj["stem_latex"])))
        except json.JSONDecodeError:
            continue
    return ids, stems


def load_existing_ids(output_jsonl: Path) -> set[str]:
    ids, _ = load_existing_ids_and_stems(output_jsonl)
    return ids


def append_questions_jsonl(output_jsonl: Path, questions: Iterable[ExamQuestion]) -> int:
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    existing_ids, existing_stems = load_existing_ids_and_stems(output_jsonl)
    written = 0
    with output_jsonl.open("a", encoding="utf-8") as fh:
        for q in questions:
            fp = _stem_fingerprint(q.stem_latex)
            if q.question_id in existing_ids or fp in existing_stems:
                continue
            fh.write(q.model_dump_json() + "\n")
            existing_ids.add(q.question_id)
            existing_stems.add(fp)
            written += 1
    return written


def _extract_pdf_bytes(
    client: genai.Client,
    pdf_bytes: bytes,
    prompt: str,
    tier: DatasetTier,
    source_name: str,
    exam_year_be: int | None,
    chunk_label: str,
    model_name: str = DEFAULT_MODEL,
    max_retries: int = 3,
) -> tuple[list[ExamQuestion], int, int, int]:
    """Send one PDF chunk to Gemini and return (valid_questions, raw_count, dropped_invalid, rejected_deprecated)."""
    pdf_part = types.Part.from_bytes(data=pdf_bytes, mime_type="application/pdf")
    candidates = [model_name] + [m for m in FALLBACK_MODELS if m != model_name]
    last_err: Exception | None = None

    for attempt in range(max_retries + 1):
        m = candidates[attempt % len(candidates)]
        try:
            response = client.models.generate_content(
                model=m,
                contents=[pdf_part, prompt],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ExtractedBatch,
                    temperature=0.0,
                    max_output_tokens=16384,
                ),
            )
            batch = ExtractedBatch.model_validate_json(response.text)
            valid_questions: list[ExamQuestion] = []
            dropped_invalid = 0
            file_tag = hashlib.md5(source_name.encode("utf-8")).hexdigest()[:6]

            for idx, raw_q in enumerate(batch.questions, start=1):
                try:
                    q_year = _normalize_year_be(raw_q.exam_year_be, fallback=exam_year_be)
                    if tier == DatasetTier.TIER_1_TARGET and exam_year_be:
                        q_year = exam_year_be
                    q_num = raw_q.question_number or idx
                    stable_qid = f"{tier.value}_{q_year or 'na'}_{file_tag}_{chunk_label}_q{q_num:02d}_{idx:02d}"
                    eq = ExamQuestion(
                        question_id=stable_qid,
                        tier=tier,
                        source_name=source_name,
                        exam_year_be=q_year,
                        question_number=raw_q.question_number,
                        question_format=raw_q.question_format,
                        question_style=raw_q.question_style,
                        difficulty=raw_q.difficulty,
                        primary_chapter=raw_q.primary_chapter,
                        secondary_chapters=raw_q.secondary_chapters,
                        sub_skills=raw_q.sub_skills,
                        stem_latex=raw_q.stem_latex,
                        choices_latex=raw_q.choices_latex if raw_q.question_format == "mcq_5" else [],
                        answer=raw_q.answer,
                        key_trap=raw_q.key_trap or None,
                        has_diagram=raw_q.has_diagram,
                    )
                    valid_questions.append(eq)
                except ValidationError:
                    dropped_invalid += 1

            return valid_questions, len(batch.questions), dropped_invalid, len(batch.rejected_out_of_syllabus)
        except Exception as exc:
            last_err = exc
            err_s = str(exc)
            print(f"[ingest] RETRY {source_name} [{chunk_label}] model={m} ({type(exc).__name__}): {err_s[:160]}", flush=True)
            if attempt < max_retries:
                wait_s = 8.0 if "429" in err_s or "RESOURCE_EXHAUSTED" in err_s else 2.5 * (attempt + 1)
                time.sleep(wait_s)
    raise RuntimeError(f"Failed chunk {source_name}[{chunk_label}] after {max_retries + 1} attempts: {last_err}")


def ingest_pdf_file(
    pdf_path: Path,
    tier: DatasetTier,
    source_name: str,
    exam_year_be: int | None,
    output_jsonl: Path,
    model_name: str = DEFAULT_MODEL,
    max_retries: int = 3,
    chunk_pages: int = 3,
    sleep_between_chunks: float = 2.0,
) -> dict:
    """Split PDF into small page chunks, extract structured ExamQuestions via Gemini, validate, and append."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    api_key = resolve_gemini_api_key()
    client = genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(timeout=90000),
    )
    prompt = build_extraction_prompt(tier=tier, source_name=source_name, exam_year_be=exam_year_be)
    chunks = _split_pdf_chunks(pdf_path, chunk_pages=chunk_pages)
    done_chunks = _load_chunk_checkpoints()

    tot_extracted = 0
    tot_valid = 0
    tot_written = 0
    tot_dropped = 0
    tot_rejected = 0
    skipped_chunks = 0

    for c_idx, (p_start, p_end, chunk_bytes) in enumerate(chunks, start=1):
        chunk_label = f"p{p_start}-{p_end}"
        chunk_key = f"{tier.value}::{source_name}::{chunk_label}"
        if chunk_key in done_chunks:
            skipped_chunks += 1
            continue
        print(
            f"[ingest] {pdf_path.name} chunk {c_idx}/{len(chunks)} ({chunk_label}, yr={exam_year_be}, tier={tier.value})...",
            flush=True,
        )
        valid_qs, n_ext, n_drop, n_rej = _extract_pdf_bytes(
            client=client,
            pdf_bytes=chunk_bytes,
            prompt=prompt,
            tier=tier,
            source_name=source_name,
            exam_year_be=exam_year_be,
            chunk_label=chunk_label,
            model_name=model_name,
            max_retries=max_retries,
        )
        written = append_questions_jsonl(output_jsonl, valid_qs)
        _mark_chunk_done(chunk_key)
        tot_extracted += n_ext
        tot_valid += len(valid_qs)
        tot_written += written
        tot_dropped += n_drop
        tot_rejected += n_rej
        print(
            f"[ingest]   OK {chunk_label}: extracted={n_ext}, valid={len(valid_qs)}, new={written}, dropped={n_drop}, deprecated={n_rej}",
            flush=True,
        )
        if sleep_between_chunks > 0 and c_idx < len(chunks):
            time.sleep(sleep_between_chunks)

    return {
        "pdf": str(pdf_path),
        "chunks": len(chunks),
        "skipped_chunks": skipped_chunks,
        "extracted": tot_extracted,
        "valid": tot_valid,
        "written_new": tot_written,
        "dropped_invalid": tot_dropped,
        "rejected_out_of_syllabus": tot_rejected,
    }


def _detect_single_year_be(filename: str) -> int | None:
    """Return year_be only if filename represents a single exam year (not a range like 2555-2567)."""
    if re.search(r"25\d{2}\s*[-–]\s*25\d{2}", filename):
        return None
    m4 = re.search(r"(25[3-6][0-9])", filename)
    if m4:
        return int(m4.group(1))
    m2 = re.search(r"(?:^|[^0-9])(6[4-9]|5[5-9]|6[0-3]|4[1-9]|5[0-4])(?:[^0-9]|$)", filename)
    return (2500 + int(m2.group(1))) if m2 else None


def batch_ingest_directory(
    raw_dir: Path,
    tier: DatasetTier,
    output_jsonl: Path,
    model_name: str = DEFAULT_MODEL,
    chunk_pages: int = 3,
    reingest: bool = False,
    max_total: int | None = None,
    sleep_between_chunks: float = 2.0,
) -> list[dict]:
    """Ingest all PDFs in a directory with chunk-level resume and optional target cap."""
    existing_sources: set[str] = set()
    if output_jsonl.exists() and not reingest:
        for line in output_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                existing_sources.add(json.loads(line).get("source_name", ""))
            except json.JSONDecodeError:
                continue

    pdfs = sorted(raw_dir.glob("*.pdf"))
    reports: list[dict] = []
    for pdf in pdfs:
        if max_total is not None:
            cur_count = len(load_existing_ids(output_jsonl))
            if cur_count >= max_total:
                print(f"[ingest] Reached max_total={max_total} (current={cur_count}). Stopping.", flush=True)
                break
        source_name = pdf.stem
        if not reingest and source_name in existing_sources:
            print(f"[ingest] SKIP already ingested: {pdf.name}", flush=True)
            continue
        yr = _detect_single_year_be(pdf.name)
        try:
            rep = ingest_pdf_file(
                pdf_path=pdf,
                tier=tier,
                source_name=source_name,
                exam_year_be=yr,
                output_jsonl=output_jsonl,
                model_name=model_name,
                chunk_pages=chunk_pages,
                sleep_between_chunks=sleep_between_chunks,
            )
            reports.append(rep)
        except Exception as exc:
            print(f"[ingest] FAILED {pdf.name}: {exc}", flush=True)
            reports.append({"pdf": str(pdf), "error": str(exc)})
    return reports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ingest Thai Math PDF into validated JSONL.")
    parser.add_argument("--pdf", type=Path, default=None, help="Path to single input PDF")
    parser.add_argument("--batch-dir", type=Path, default=None, help="Directory of PDFs to batch ingest")
    parser.add_argument("--tier", required=True, choices=[t.value for t in DatasetTier])
    parser.add_argument("--source-name", type=str, default=None)
    parser.add_argument("--year-be", type=int, default=None, help="Buddhist Era year e.g. 2568")
    parser.add_argument("--out", required=True, type=Path, help="Output JSONL path")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--chunk-pages", type=int, default=3, help="Pages per Gemini extraction chunk")
    parser.add_argument("--reingest", action="store_true", help="Re-scan PDFs using chunk checkpoints + stem dedup")
    parser.add_argument("--max-total", type=int, default=None, help="Stop once output JSONL reaches this many items")
    parser.add_argument("--sleep", type=float, default=2.0, help="Seconds to pause between chunks")
    args = parser.parse_args(argv)

    if args.batch_dir:
        results = batch_ingest_directory(
            raw_dir=args.batch_dir,
            tier=DatasetTier(args.tier),
            output_jsonl=args.out,
            model_name=args.model,
            chunk_pages=args.chunk_pages,
            reingest=args.reingest,
            max_total=args.max_total,
            sleep_between_chunks=args.sleep,
        )
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0

    if not args.pdf or not args.source_name:
        parser.error("Provide either --batch-dir or both --pdf and --source-name")

    result = ingest_pdf_file(
        pdf_path=args.pdf,
        tier=DatasetTier(args.tier),
        source_name=args.source_name,
        exam_year_be=args.year_be,
        output_jsonl=args.out,
        model_name=args.model,
        chunk_pages=args.chunk_pages,
        sleep_between_chunks=args.sleep,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
