# Hand-labelled extra items

One JSON object per line in `*.jsonl`, same fields as `../exam_metadata.jsonl` (no question text, no answers):
`question_id, tier, source_name, exam_year_be, question_number, question_format, question_style, difficulty,
primary_chapter, secondary_chapters, sub_skills`.

- `source_name` must contain the kind word that `source_kind_of()` looks for (`O-NET`, `วิชาสามัญ`, `PAT1`, `โควตา`, ...)
  and the BE year, e.g. `O-NET คณิตศาสตร์ ม.6 ปีการศึกษา 2566`.
- `sub_skills` must be ids from `config/syllabus_2560.json`.
- These rows are always added to the forecast and survive `python -m src.pipeline export-metadata`.
- `tests/test_year_weighting.py` checks every row.

## Current files (2026-12-18)

- `saman_rathcenter.jsonl`: วิชาสามัญ คณิตศาสตร์ 1, 2561–2564, 115 items.
- `onet_rathcenter.jsonl`: O-NET คณิตศาสตร์ ม.6, 2563–2565, 91 items.

Source: Rath Center's education copies (rathcenter.com, `asset/pdf/alevel1/Ctms1YYMM.pdf`, `asset/pdf/onet/ONETYYMM.pdf`).
Labelled by Claude from the PDF text, with no LLM API calls and no human check yet. Items on deprecated topics
(GCD/LCM, divisibility) and data-presentation items with no matching sub-skill were left out.
