"""Unit tests for PastExamBank, the anti-copy guard, and ingest normalization helpers."""

from __future__ import annotations

import json
from pathlib import Path

from src.ingest import _detect_single_year_be, _normalize_year_be
from src.past_exam_lookup import PastExamBank, is_too_similar_to_reference


def test_past_exam_bank_retrieval_and_diversity(tmp_path: Path) -> None:
    p1 = tmp_path / "t1.jsonl"
    p3 = tmp_path / "t3.jsonl"
    rows = [
        {
            "question_id": "t1_2568_01",
            "tier": "tier_1_target",
            "source_name": "A-level 2568",
            "exam_year_be": 2568,
            "primary_chapter": "calculus",
            "secondary_chapters": [],
            "sub_skills": ["calc_limit_continuity"],
            "difficulty": "medium",
            "question_style": "pure_math",
            "stem_latex": "กำหนดฟังก์ชันต่อเนื่อง $f(x)$ จงหาค่า $k$ ที่ทำให้ลิมิตมีค่า",
            "key_trap": "ลืมตรวจลิมิตซ้ายเท่ากับลิมิตขวา",
            "has_diagram": False,
        },
        {
            "question_id": "t3_2565_pat1_02",
            "tier": "tier_3_legacy",
            "source_name": "PAT1 2565",
            "exam_year_be": 2565,
            "primary_chapter": "calculus",
            "secondary_chapters": ["functions"],
            "sub_skills": ["calc_limit_continuity"],
            "difficulty": "hard",
            "question_style": "word_problem",
            "stem_latex": "โรงงานผลิตสินค้ามีต้นทุน $C(x)$ ต่อเนื่องที่ $x=10$ จงหาค่าพารามิเตอร์ $a$",
            "key_trap": "ลืมตรวจค่าฟังก์ชันที่จุดรอยต่อ",
            "has_diagram": False,
        },
    ]
    p1.write_text(json.dumps(rows[0], ensure_ascii=False) + "\n", encoding="utf-8")
    p3.write_text(json.dumps(rows[1], ensure_ascii=False) + "\n", encoding="utf-8")

    bank = PastExamBank(paths=[p1, p3])
    st = bank.stats()
    assert st["total_questions"] == 2
    assert st["tier1_count"] == 1
    assert st["tier3_count"] == 1

    block, ids, stems = bank.format_reference_context("calculus", "calc_limit_continuity", difficulty_level=3, k=2)
    assert len(ids) == 2
    assert len(stems) == 2
    assert "PAST-EXAM STYLE" in block
    assert "ลืมตรวจ" in block


def test_past_exam_anti_copy_guard() -> None:
    ref = ["กำหนดให้ลำดับเลขคณิตมี $a_1 = 5$ และ $a_{10} = 32$ จงหาผลบวก 20 พจน์แรกของลำดับนี้"]
    copied = "กำหนดให้ลำดับเลขคณิตมี $a_1 = 7$ และ $a_{12} = 40$ จงหาผลบวก 15 พจน์แรกของลำดับนี้"
    original = "บริษัทแห่งหนึ่งจ่ายโบนัสพนักงานเพิ่มขึ้นปีละ 12% แบบทบต้น หากปีแรกจ่าย 20,000 บาท จงหาโบนัสรวม 5 ปี"
    assert is_too_similar_to_reference(copied, ref, threshold=0.60) is True
    assert is_too_similar_to_reference(original, ref, threshold=0.60) is False


def test_ingest_year_helpers() -> None:
    assert _normalize_year_be(60) == 2560
    assert _normalize_year_be(2023) == 2566
    assert _normalize_year_be(2568) == 2568
    assert _detect_single_year_be("แคลคูลัสเบื้องต้น 2552 - 2567.pdf") is None
    assert _detect_single_year_be("คณิตศาสตร์ 1 วิชาสามัญ มีนาคม 2565.pdf") == 2565
