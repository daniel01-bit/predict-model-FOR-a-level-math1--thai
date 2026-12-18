"""Year weighting, source kinds, mojibake repair and extra hand-labelled metadata."""

from __future__ import annotations

import json
from pathlib import Path

from src.backtest import (
    load_extra_metadata,
    load_forecast_questions,
    load_metadata_dataset,
    repair_thai_mojibake,
)
from src.frequency_forecaster import (
    ModelHyperparams,
    predict_subskill_distribution,
    source_kind_of,
    year_weight,
    year_weight_table,
)
from src.schema import DatasetTier, load_syllabus

ROOT = Path(__file__).resolve().parent.parent


def _row(qid: str, tier: str, source: str, year: int | None, skills: list[str], chapter: str) -> dict:
    return {
        "question_id": qid,
        "tier": tier,
        "source_name": source,
        "exam_year_be": year,
        "question_number": 1,
        "question_format": "mcq_5",
        "question_style": "pure_math",
        "difficulty": "medium",
        "primary_chapter": chapter,
        "secondary_chapters": [],
        "sub_skills": skills,
    }


def test_newer_years_weigh_more_for_every_tier():
    for tier, kind in (
        (DatasetTier.TIER_1_TARGET, "alevel"),
        (DatasetTier.TIER_3_LEGACY, "pat1"),
        (DatasetTier.TIER_3_LEGACY, "onet"),
    ):
        ws = [year_weight(tier, y, 2570, kind=kind) for y in range(2569, 2549, -1)]
        assert all(a > b for a, b in zip(ws, ws[1:])), (tier, kind)
    # last year's real paper counts fully
    assert year_weight(DatasetTier.TIER_1_TARGET, 2569, 2570) == 1.0


def test_real_alevel_outweighs_older_and_related_exams():
    p = ModelHyperparams()
    a = year_weight(DatasetTier.TIER_1_TARGET, 2565, 2570, p)
    pat1 = year_weight(DatasetTier.TIER_3_LEGACY, 2565, 2570, p, "pat1")
    onet = year_weight(DatasetTier.TIER_3_LEGACY, 2565, 2570, p, "onet")
    assert a > pat1 > onet > 0


def test_year_weight_table_tapers():
    rows = year_weight_table(2570, years_back=5)
    assert [r["year_be"] for r in rows] == [2569, 2568, 2567, 2566, 2565]
    assert rows[0]["tier1"] > rows[-1]["tier1"]


def test_source_kind_detection():
    def kind(name: str) -> str:
        q = load_metadata_dataset_row(_row("x", "tier_3_legacy", name, 2560, ["set_operations_venn"], "sets"))
        return source_kind_of(q)

    assert kind("คณิตศาสตร์ประยุกต์ 1 A-level (มีนาคม 2567)") == "alevel"
    assert kind("PAT1 มีนาคม 2565") == "pat1"
    assert kind("คณิตศาสตร์ 1 วิชาสามัญ มีนาคม 2565") == "saman"
    assert kind("O-NET คณิตศาสตร์ ม.6 ปีการศึกษา 2566") == "onet"
    assert kind("ข้อสอบโควตา มช. คณิตศาสตร์ 2560") == "other_exam"
    assert kind("ตะลุยโจทย์ เซต ฉบับลายน้ำ") == "compilation"


def load_metadata_dataset_row(row: dict):
    import tempfile

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "m.jsonl"
        p.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
        (q,) = load_metadata_dataset(p)
        return q


def test_repair_thai_mojibake():
    thai = "คณิตศาสตร์ประยุกต์ 1 A-level (มีนาคม 2566)"
    # UTF-8 bytes read back as cp1252, with latin-1 for the bytes cp1252 leaves undefined (how the ingest saved them)
    mixed = "".join(
        bytes([b]).decode("cp1252") if bytes([b]).decode("cp1252", errors="ignore") else chr(b)
        for b in thai.encode("utf-8")
    )
    assert repair_thai_mojibake(mixed) == thai
    assert repair_thai_mojibake(thai) == thai
    assert repair_thai_mojibake("PAT1 2565") == "PAT1 2565"
    assert mixed != thai


def test_committed_metadata_source_names_are_readable_thai():
    qs = load_metadata_dataset(ROOT / "data" / "metadata" / "exam_metadata.jsonl")
    assert qs
    assert not any("à¸" in q.source_name for q in qs)
    kinds = {source_kind_of(q) for q in qs if q.tier == DatasetTier.TIER_1_TARGET}
    assert kinds <= {"alevel", "saman"}


def test_onet_item_moves_forecast_less_than_alevel_item(tmp_path):
    base = [_row("t1", "tier_1_target", "A-level 2569", 2569, ["set_operations_venn"], "sets")]
    skill = "cardinality_word_problem"
    assert skill in load_syllabus().valid_sub_skill_ids()

    def prob(extra_row: dict) -> float:
        p = tmp_path / f"{extra_row['question_id']}.jsonl"
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in base + [extra_row]) + "\n", encoding="utf-8")
        return predict_subskill_distribution(load_metadata_dataset(p), 2570)[skill]

    p_onet = prob(_row("o", "tier_3_legacy", "O-NET ม.6 2566", 2566, [skill], "sets"))
    p_pat1 = prob(_row("p", "tier_3_legacy", "PAT1 2566", 2566, [skill], "sets"))
    assert p_pat1 > p_onet


def test_extra_metadata_rows_are_valid_and_merged(tmp_path):
    for q in load_extra_metadata():
        valid = load_syllabus().valid_sub_skill_ids()
        assert q.exam_year_be is not None, q.question_id
        assert set(q.sub_skills) <= valid, q.question_id
        assert source_kind_of(q) != "compilation", q.question_id

    meta = tmp_path / "meta.jsonl"
    meta.write_text(json.dumps(_row("a", "tier_1_target", "A-level 2569", 2569, ["set_operations_venn"], "sets")) + "\n", encoding="utf-8")
    extra_dir = tmp_path / "extra"
    extra_dir.mkdir()
    (extra_dir / "onet.jsonl").write_text(
        json.dumps(_row("b", "tier_3_legacy", "O-NET 2566", 2566, ["set_operations_venn"], "sets")) + "\n"
        + json.dumps(_row("a", "tier_3_legacy", "dup id", 2566, ["set_operations_venn"], "sets")) + "\n",
        encoding="utf-8",
    )
    counted, with_text = load_forecast_questions([], metadata_path=meta, extra_dir=extra_dir)
    assert [q.question_id for q in counted] == ["a", "b"]
    assert with_text == []


def test_exam_sources_manifest_kinds_are_known():
    from src.fetch_exams import SOURCES_PATH, manifest_seed_pages

    data = json.loads(SOURCES_PATH.read_text(encoding="utf-8"))
    known = {"alevel", "pat1", "saman", "onet", "ipst", "other_exam"}
    tiers = {t.value for t in DatasetTier}
    for src in data["sources"]:
        assert src["kind"] in known
        assert src["tier"] in tiers
    assert all(u.startswith("https://") for u in manifest_seed_pages())
