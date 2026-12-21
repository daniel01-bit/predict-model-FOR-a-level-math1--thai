# DEV_NOTES.md — Predict A-Level Math 1 (development notes)

> Renamed from `PROJECT_MEMORY.md`. Earlier versions of this file used labels such as
> "Release-Ready", "Trained" and "Neuro-Symbolic". They overstated the status: nothing is
> trained, generated-question quality has never been measured, and the forecast is a weighted
> frequency count tested on only 4 exams. See `README.md` (Current Status) and `ROADMAP.md`.

**Project Name:** `Predict A-Level Math 1`
**Status:** working prototype; question quality not yet evaluated
**Last Updated:** `2026-11-30`

---

## 1. Core Objective
- Weighted sub-skill frequency model (`src/frequency_forecaster.py`) that lays out a 30-question blueprint from past exams, checked with a walk-forward backtest (`src/backtest.py`).
- LLM-written mock questions whose answer keys are checked by SymPy code (`src/sympy_seeds.py`, `src/verifier.py`), with an optional LLM logic audit, exported to a web quiz or an A4 PDF.

---

## 2. Non-Goals
- ❌ No LLM fine-tuning (Small-N exam banks risk verbatim memorization instead of synthesis).
- ❌ No naive equal-weight pooling across curriculum regimes (IPST 2560 vs legacy Saman/Ent).
- ❌ No unverified LLM math answers shipped to users (every item must pass the SymPy and rule checks; the LLM logic audit fails closed since 2026-12-02; since 2026-12-18 (plan B step 1) a seeded item's answer comes only from the seed's own SymPy code, the LLM's key is compared with it by SymPy equivalence, and LLM-written code is never executed unless `ALLOW_LLM_CODE=1` on a local machine for a slot without a seed).

---

## 3. Tech Stack & Hard Constraints
- **Core Stack:** Python 3.15, FastAPI, Uvicorn, Pydantic v2, SymPy, `google-genai`, Multi-Provider HTTP Router (Gemini/OpenAI/Anthropic/OpenRouter/Ollama), Headless Chromium/Edge PDF Rendering, `pytest`
- **Blueprint Constraint (MyTCAS A-Level 61):** 30 questions (25 MCQ × 3 pts + 5 Numeric × 5 pts = 100 pts) across 4 strands (`15-17`, `3-5`, `6-8`, `2-4`).
- **Zero-Leakage Constraint:** Both model fitting (`exam_year_be < target_year_be`) and `expected_hits` probability scaling in `backtest.py` use strictly historical training folds.

---

## 4. Build Phases (code written; quality evaluation not started)
- `[x]` **Phase 1 (v1.0):** Closed Syllabus 2560 Taxonomy (`config/syllabus_2560.json`), IPST 2560 Curriculum DB (`data/curriculum/ipst_2560_curriculum.json`), Pydantic Contracts (`src/schema.py`), Multimodal PDF Ingestion (`src/ingest.py`), Tier 1 ingested (**115 real A-Level 2566–2569 questions**).
- `[x]` **Phase 2 (v1.5):** Tier 3 ingested (**109 real legacy Saman/chapter questions**, total **224 parsed questions** in `287.4 KB` JSONL).
- `[x]` **Phase 3 (v2.0):** Zero-Leakage Walk-Forward Ablation Backtest (`src/backtest.py`) — **`model_c_full_3tier` beats a uniform baseline** on `Recall@15` and `Brier Score` (log-loss is worse; hyperparameters were tuned on the same test years) -> topic blueprint for 2570 (`data/reports/topic_blueprint_2570.md`).
- `[x]` **Phase 4 (v3.0):** SymPy-First Seeders (`src/sympy_seeds.py`), Sandboxed Persistent SymPy Worker (`src/verifier.py`), Multi-Provider Circuit-Breaker Router (`src/llm_router.py`), A-Level 61 Parallel PDF Renderer (`src/pdf_renderer.py`), and Gemini-Dark Interactive Dashboard (`src/server.py`, `web/index.html`).
- `[x]` **Seeds keyed by sub-skill (2026-12-12):** `ARCHETYPES` in `src/sympy_seeds.py` lists 77 seed archetypes (59 until 2026-12-13), each with the sub-skill(s) it fits; `generate_verified_seed(..., sub_skill_id=...)` only picks from those and returns None rather than borrow a same-chapter archetype for another sub-skill. All 51 sub-skills have a seed. When adding an archetype, register it in `_SINGLE_ARCHETYPES` (or the chapter's map) and `tests/test_seed_subskills.py` runs it in the sandbox at levels 1–3 and requires the stated answer to be exact (no rounding).
- `[x]` **Question diversity (2026-12-13):** wider seed number ranges, 18 more archetypes, cross-run seed memory (`src/seed_memory.py`: least-recently-used archetype, unused number set; `SEED_MEMORY=0` / `SEED_MEMORY_PATH`), weighted sub-skill sampling for mock tests (`allocate_blueprint_slots(..., rng=...)`, `MOCK_SAMPLE_SUBSKILLS=0`; backtests and the frozen forecast call it without `rng`), contexts/phrasing styles rotated per exam (`src/diversity.py`). `python -m src.pipeline diversity-report` measures repetition offline. `tests/test_question_diversity.py` requires every archetype to yield ≥ 15 distinct number sets and the 18 highest-weight sub-skills to have ≥ 2 archetypes; `tests/conftest.py` points the seed memory at a temp file.
- `[x]` **Dashboard redesign (2026-12-22):** `dashboard_page.py` mounts one Streamlit v2 component (shadow root) from `web/dashboard.js` + `web/dashboard.css`; `src/dashboard_data.py` builds its JSON and has no Streamlit import. Clicks inside a tab stay in the browser; changing tab reruns the script so the widgets under the page match (`st.session_state.dash_tab`). The JS builds HTML strings, so every value must go through `esc()`. The top bar is hidden with CSS, not skipped, so the chosen model survives.
- `[x]` **Plan B step 5 (2026-12-18):** `src/rate_limiter.py` (sliding 60 s window per provider + model + key hash, `LLM_RPM` default 12, Ollama unlimited) is called before every Gemini attempt and inside `_post_with_retry`; `tests/conftest.py` sets `LLM_RPM=0` so tests never sleep. `_BatchDraft.failures` keeps (category, reason) per failed slot; `_repair_missing` makes one batch-repair call (`_draft_batch(..., repair_notes=...)`, role `repair`) before solo repair (`BATCH_REPAIR=0` off). `_generate_mock_exam_impl` audits `AUDIT_BATCH_SIZE` passed items on a 1-worker executor while later chunks generate (`PIPELINE_AUDIT=0` off). `effective_batch_size()` honours `EXPERIMENT_GEN_BATCH` (max 10, off by default); runs record `gen_batch_size`.

---

## 5. Next Immediate Action
- Follow `ROADMAP.md` Phase 1: measure generated-question quality before adding features.
