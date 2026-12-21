# Predict A-Level Math 1 — Topic Blueprint & SymPy-Checked Mock Exams

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://daniel01-bit-predict-model-for-a-level-mat-streamlit-app-sbut40.streamlit.app/)
[![tests](https://github.com/daniel01-bit/predict-model-FOR-a-level-math1--thai/actions/workflows/ci.yml/badge.svg)](https://github.com/daniel01-bit/predict-model-FOR-a-level-math1--thai/actions/workflows/ci.yml)

<p align="center"><a href="#english">English</a> • <a href="#ภาษาไทย">ภาษาไทย</a></p>

> A personal project that (1) weights how often each sub-skill appeared in past Thai **TCAS A-Level Applied Math 1 (code 61)** exams to lay out a 30-question practice blueprint, and (2) uses an external LLM to write mock questions whose answers are **checked by SymPy code** before they are shown or exported to an A4 PDF.
>
> **What this is not:** it does not train or fine-tune any model, the topic weighting does not use an LLM, and it cannot predict the actual questions on a future exam. The repository name says "predict model"; read it as "topic blueprint".

---

<a id="english"></a>
## English

### Current Status (read first)

| Area | Status |
| :--- | :--- |
| Authorship | Code written almost entirely by an AI coding assistant; the author defined the problem, the modeling approach, the verification rule, and the UX, and reviewed generated exams manually |
| Size | ~22,000 lines of Python (including tests) |
| Tests | 343 `pytest` tests, run by GitHub Actions on every push — exam room (grading, deadline, save files, sample answers recomputed independently), end-to-end Streamlit flows with a fake generator, per-visitor quota, schema, verifier rules, sandbox limits, retriever, PDF/server, result logging, dashboard, problem reports, seed-first answer checks (LLM code is never executed for a seeded slot, SymPy equivalence, duplicate-value choices, fallback when a slot has no seed), batch logic audit (15 per call, split on broken JSON, fail-closed, auditor answer vs seed answer), structured failure records and the failure report, lessons from failed drafts (scope selection, cap, hash, candidates never edit the file), client rate limiter (12 RPM per provider + model + key, thread-safe, cancel), batch repair, audit pipelined with generation, the batch-size experiment flag, second-look audit when the blind audit disagrees with the seed, a stubborn slot no longer stops the whole exam, sub-skill seed matching (every seed archetype run in the SymPy sandbox at all 3 levels), question diversity (seed number ranges, cross-run seed memory, sub-skill sampling), year weighting and source kinds, LLM call report; no test measures question quality |
| Question quality | **Not measured yet.** The rating tools are ready (`eval/RUBRIC.md`, `eval-sheet`, `eval-report`), but no human ratings have been collected, so no figure exists for how many generated questions are correct, clear, or on-level |
| Quality pilot | **Planned, not rated yet.** First step: 20 generated questions (+5 real past-exam questions mixed in blind) rated by the author alone ([ROADMAP.md](ROADMAP.md), Phase 1 step 0). Any figure from it will be labeled **"pilot, 1 rater, n=20, 95% CI"**: the CI is wide and one rater gives no Cohen's κ. The 120-item, 2–3-rater study remains the goal. Star ratings from the public Streamlit site are not used as quality evidence |
| Demo | Streamlit Community Cloud (link above). A built-in 15-question sample exam works without any key; generating new questions needs your own LLM API key |
| Topic-weighting evidence | **Weak.** Only 4 test years (2566–2569), hyperparameters tuned on those same years, and only a small Brier gain over a plain unweighted count. See the backtest section |
| Data | Past-exam question text is **not committed** (copyright). `data/metadata/exam_metadata.jsonl` holds year / chapter / sub-skill labels only for the 892 parsed questions (150 A-Level/Saman + 742 older), plus 206 hand-labelled items in `data/metadata/extra/` (วิชาสามัญ 2561–2564 and O-NET ม.6 2563–2565), which is enough to re-run `python -m src.pipeline backtest --test-years 2566 2567 2568 2569` from a fresh clone |

### Why

General LLMs often write math questions with contradictory premises, wrong answer keys, topics outside the IPST 2560 curriculum, or broken LaTeX. The idea here is: **let the LLM write, but let deterministic SymPy code decide whether the answer is correct.**

### How It Works

```mermaid
flowchart LR
    A["Past exam PDFs"] --> B["LLM PDF extraction -> JSONL<br/>(tagged to 51 sub-skills)"]
    B --> D["Weighted frequency count<br/>(no LLM)"]
    D --> E["30-slot blueprint<br/>(25 MCQ + 5 numeric)"]
    E --> F["SymPy seeds pick numbers<br/>and compute the answer"]
    F --> G["LLM writes Thai question,<br/>choices and key (no code)"]
    G --> H{"key == seed answer<br/>(SymPy equivalence) + rule checks"}
    H -- "fail: feedback" --> G
    H -- "pass" --> I["Web quiz / A4 PDF"]
```

- **Frequency forecaster (`src/frequency_forecaster.py`, was `src/model.py`):** weighted sub-skill counts from recent A-Level exams, the curriculum list, and older exams with time decay. No machine-learning training and no LLM.
- **Year weighting and source kinds (since 2026-12-18):** every past item is counted with one weight from `year_weight()`: newer years count more and older years taper off smoothly. Tier 1 (real A-Level / Saman papers) uses `exp(-0.15 × (age − 1))`; Tier 3 uses `0.25 × kind weight × exp(-0.05 × age)`; Tier 2 (IPST textbook exercises) has no year decay. The kind comes from the source name (`source_kind_of()`): `pat1`, `saman` and topic `compilation`s keep weight 1.0 (so the backtest is unchanged), while `onet` and `other_exam` (e.g. quota exams) start at 0.5 because they are further from A-Level. Target 2570:

  | Exam year | 2569 | 2568 | 2567 | 2566 | 2565 | 2563 | 2560 | 2555 |
  | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | Tier 1 A-Level / Saman | 1.00 | 0.86 | 0.74 | 0.64 | 0.55 | 0.41 | 0.26 | 0.12 |
  | Tier 3 PAT1 / Saman / compilation | 0.24 | 0.23 | 0.22 | 0.21 | 0.20 | 0.18 | 0.15 | 0.12 |
  | Tier 3 O-NET / other exam | 0.12 | 0.11 | 0.11 | 0.10 | 0.10 | 0.09 | 0.08 | 0.06 |

  A grid search over the decays (Tier 1 0.10–0.35, Tier 3 0–0.20, Tier 3 base 0.25–0.5) on the current data found no setting clearly better than these (best Brier 0.2036 vs 0.2036 now), so they were kept. On 2026-12-18, 206 items were labelled by hand (no API calls) from the Rath Center education copies of วิชาสามัญ คณิตศาสตร์ 1 2561–2564 (115 items) and O-NET ม.6 2563–2565 (91 items); items on deprecated topics (GCD/LCM, divisibility) and on data presentation with no matching sub-skill were left out. The labels were made by Claude from the PDF text and have not been checked by a person yet. Trying kind weights O-NET 0–1 × Saman 0.5–2: O-NET helped Brier slightly and more Saman weight hurt it; the differences are ≤ 0.003 on 4 folds, so the planned weights (O-NET 0.5, Saman 1.0) were kept rather than tuned on the test years. New public sources to add are listed in `config/exam_sources.json` (O-NET ม.6 2561–2568, วิชาสามัญ 2556–2564, IPST exercises); `python -m src.fetch_exams --discover` now also visits those pages. Hand-labelled items (metadata only, never question text) go in `data/metadata/extra/*.jsonl`; they are always added to the forecast and are not overwritten by `export-metadata`. Ingested source names that had been saved as garbled Thai (UTF-8 read as cp1252) are repaired on load, so the kind detection works on the existing 892 rows.
- **Public app uses past papers (fixed 2026-12-18):** the Streamlit app and the FastAPI server used to build the forecast only from `data/parsed/`, which does not exist on Streamlit Cloud, so the public app's mock tests drew sub-skills almost uniformly. They now fall back to the committed metadata plus `data/metadata/extra/` (question text for dedup and the trap bank still comes from `data/parsed/` only).
- **Seed-first checks (`src/seed_first.py`, since 2026-12-18):** for a slot with a seed, the answer comes only from the seed's own SymPy code. Gates, cheapest first: (1) every seed number is in the stem; (2) the LLM's key equals the seed answer by SymPy equivalence, not by text (`1/√2` = `√2/2`); (3) MCQ: exactly one choice equals the seed answer and no two choices are mathematically equal (`0.5` vs `1/2`); (4) LaTeX, past-exam anti-copy, duplicates, answer range; (5) optional `ask_keywords` on a seed: the stem must contain them. Counters: `seed_first_pass`, `seed_first_reject_<gate>`, `llm_code_exec` (0 unless `ALLOW_LLM_CODE=1`). A slot without a seed is moved to another seeded sub-skill of the same strand (`seed_first_unseeded_fallback`); the old path that runs LLM-written code is only for such slots, only on a local machine with `ALLOW_LLM_CODE=1`, and is refused on Streamlit Community Cloud even with the flag. Cached pool items whose answer came from LLM code are kept on disk but not served while the flag is off.
- **Verifier (`src/verifier.py`):** runs SymPy code (now only our seeds', or LLM code under `ALLOW_LLM_CODE=1`) in a separate long-lived subprocess with a restricted builtins/module whitelist and timeouts; rejects empty/ambiguous/non-real answers, out-of-range numeric answers, duplicate choices, and common LaTeX corruption.
- **Generator (`src/generator.py`):** numbers are chosen by SymPy first and the LLM only writes the wording. Since 2026-12-12 seeds are keyed by **sub-skill**: each of the 77 seed archetypes in `src/sympy_seeds.py` declares the sub-skill(s) it fits, a slot only gets a seed for its own sub-skill (never a same-chapter seed for a different sub-skill), and all 51 sub-skills have at least one seed (`python -m src.pipeline seed-coverage` prints the table; the run log records `gate_seed_archetype` per item and `seed_matched` / `seed_none_for_subskill` per run); failed items get one repair attempt, then the slot may fall back to another sub-skill in the same strand. Seeded prompts no longer ask for `sympy_code` (shorter output; `PROMPT_VERSION` 2026-12-18.1). Since plan B step 2 every item that passes the seed-first gates is logic-audited, seeded or not (only local Ollama skips it). The old seed-code swap is gone because the LLM's code is no longer run.
- **Question diversity (since 2026-12-13, no extra LLM calls):** users reported that questions felt repetitive. Measured cause: the 30-question mock test always used the same 30 sub-skills, 24 of those had only one seed archetype, and 22 archetypes could produce 30 or fewer number sets. Changes: (1) wider number ranges and "ask a different quantity" variants in the seeds (archetypes with ≤ 30 number sets: 22 → 3; median 80 → 335); (2) 18 new archetypes for high-weight sub-skills (59 → 77; every one of the 18 highest-weight sub-skills now has ≥ 2); (3) a cross-run seed memory (`src/seed_memory.py`, file `data/reports/seed_usage.json`) that prefers the archetype used longest ago and a number set not used before (`SEED_MEMORY=0` turns it off); (4) mock tests draw sub-skills inside each strand weighted by predicted probability instead of always the top-ranked ones (`MOCK_SAMPLE_SUBSKILLS=0` restores the fixed set; the backtest and the frozen 2570 forecast still use the fixed ranking); (5) 20 contexts (was 8) and 6 phrasing styles that are not repeated inside one exam, and a seeded slot no longer gets a structure hint that could contradict its seed. `python -m src.pipeline diversity-report` simulates consecutive mock tests offline: the share of questions with the same sub-skill and archetype as the previous exam fell from 89.3% to 23.9% and exact repeated number sets from 4.1% to 0.0% (10 exams, seed 2570). On Streamlit Cloud the memory file lasts only as long as the container. This measures the seeds, not the final Thai wording.
- **Past-exam lookup (`src/past_exam_lookup.py`, was `src/rag_retriever.py`):** an in-memory index of the parsed past questions, looked up by chapter / sub-skill / difficulty, that feeds 1–2 real examples into the prompt as style references. It is **metadata lookup, not embedding/vector search**. An anti-copy check (`difflib` similarity ≥ 0.60 after masking numbers) rejects questions that copy a reference too closely.
- **Deduplication (`src/dedup.py`):** Thai character 5-gram Jaccard + SHA-1 to block near-identical questions.
- **LLM router (`src/llm_router.py`):** Gemini / OpenAI / Anthropic / OpenRouter / Ollama with retry, cooldown on 429/503, and quota counters.
- **Output:** FastAPI web UI or Streamlit app; A4 PDF via headless Chromium + KaTeX.

> **What "SymPy-checked" means (since 2026-12-18, plan B):** for a slot with a seed, our own seed code computes the answer before the LLM writes anything, and the LLM's key must equal it by SymPy equivalence; the LLM does not write or run code for that slot. Every slot of a mock test has a seed (51/51 sub-skills); a slot that does not is moved to a seeded sub-skill of the same strand. This removes the old blind spot where the same LLM wrote both the question and the code that checked it. What it does **not** guarantee: that the Thai wording asks for the seed's quantity (the optional `ask_keywords` gate is filled for only a few seeds so far), that the wording is unambiguous, or that the difficulty matches the real exam. The solution steps (`solution_steps_th`) are still checked only for LaTeX and a narrow contradiction rule. The LLM logic audit **fails closed** (since 2026-12-02; `AUDIT_FAIL_OPEN=1` restores the old behaviour); since plan B step 2 it runs on **every** item that passed the code gates (local Ollama excepted). The auditor sees only the question, the choices and the stated answer, solves it itself and returns `computed_answer` + `issue`; the system compares `computed_answer` with the seed answer by SymPy equivalence and rejects a mismatch (`audit_mismatch`). Items are audited `AUDIT_BATCH_SIZE` per call (default 15, so a 30-question mock test costs 6 generation calls + 2 audit calls when nothing fails); if the JSON comes back broken the chunk is split in half and resent (15 → 8 → 4), and a chunk that is still broken fails closed (`audit_json_invalid`, `audit_split`). **Audit model:** with a Gemini writer and no `AUDIT_MODEL`, the audit uses a different free-tier Flash-Lite model (`gemini-3.1-flash-lite`, or `gemini-3.5-flash-lite` when the writer is 3.1). Reasons: AI Studio free-tier limits apply per project *and per model*, so the audit spends a second model's quota instead of the writer's (~500 RPD / 15 RPM each), and a second model reduces blind spots shared with the writer (it is still the same model family, so this is a partial cross-check, not an independent solver). If that model is not available to the key (404 / permission / daily quota), the writer's model is used and `audit_model_unavailable` is counted. `AUDIT_PROVIDER` / `AUDIT_MODEL` override the choice; other providers audit with the writer's model in a fresh call. Before 2026-12-18 the key was compared with the LLM's own SymPy code, and seeded items whose code had to be swapped for the seed's were counted as `seed_code_swap`.

> **Lessons from failed questions (since 2026-12-18, plan B step 4).** `config/generation_lessons.json` is kept by a person. Each lesson has `id`, `scope` (`global` | `chapter` | `sub_skill` | `seed_archetype`), `target`, a short Thai `rule` that starts with "ห้าม…" or "ต้อง…", `evidence` (category, count, example `failure_id`s), `added` and `status` (`active` | `retired`). The generator adds the matching active lessons to the prompt, **at most 3 per slot and at most 2 global, narrower scopes first**, and records `lessons_hash` in the run log and in every failure record (`lessons` lists the ids used for that slot). Only failed drafts become lessons; passed questions are never put into a prompt as examples, because that would make questions repeat and copy any error the gates missed (reasons in [docs/DECISIONS.md](docs/DECISIONS.md)). `python -m src.pipeline lesson-candidates` reads `results/failures/` and writes a **draft** (`results/lesson_candidates.md` + `.json`) for a person to read; it never edits `generation_lessons.json`. **Which fix to use:** (1) if code can check the category (`NUMBERS_CHANGED`, `KEY_MISMATCH`, `DUPLICATE_CHOICES`, `LATEX_BROKEN`, `COPY_TOO_CLOSE`, `JSON_INVALID`), make or tighten a code gate, which is stronger than a prompt; (2) if the failures are concentrated on one seed (≥ 60 %), fix that seed and add a regression test; (3) write a prompt lesson only for what code cannot check, such as ambiguous wording. **Measuring a lesson:** `failure-report` splits failures by `lessons_hash`, and `lesson-candidates` compares the target category per 100 in-scope items with and without each lesson; a lesson that has not lowered its category after at least 100 items is marked `retire` in the draft, and the person sets `status: retired` so the prompt does not keep growing. The file ships with no lessons: there are no failure records from live runs yet.

> **Free-tier pacing and fewer calls (since 2026-12-18, plan B step 5).** Every request first takes a slot from a client-side limiter (`src/rate_limiter.py`): a sliding 60-second window per **(provider, model, API key)**, default **12 requests per minute** (`LLM_RPM`, or `LLM_RPM_<PROVIDER>`; `0` turns it off; local Ollama is never limited). The Gemini free tier counts about 15 RPM per project and per model, so 12 leaves a margin; the writer and the audit model have separate windows, and each visitor's own key has its own window (only a hash of the key is kept). Waiting is counted (`rate_limit_waits`, `rate_limit_wait_ms`; `call-report` shows wait seconds per run). The 429 / cooldown handling is unchanged. **Batch repair:** when two or more items of a chunk fail, they are repaired together in **one** generation call, each line telling the model its failure category and reason from the failure record, then audited in one call; only items that still fail go to solo repair (`batch_repair_calls`, `batch_repair_fixed`; `BATCH_REPAIR=0` = solo only). **Pipelined audit:** as soon as `AUDIT_BATCH_SIZE` items have passed the code gates, they are audited on a separate worker while later chunks are still generating (same number of audit calls; `PIPELINE_AUDIT=0` = audit after all generation). **Experiment, off by default:** `EXPERIMENT_GEN_BATCH=10` asks for 10 questions per generation call instead of 5 (levels 2–3 stay capped at 3). Runs record `gen_batch_size`, so `python -m src.pipeline call-report --group-by gen_batch_size` and `failure-report` compare `fail_json_invalid` and the fail rate of 10 vs 5. In a fake-LLM simulation of a 30-question exam (200 exams per row), batch repair lowered LLM calls per exam from 20.1 to 17.5 at a 20 % item fail rate (13.9 → 13.1 at 10 %, 26.0 → 21.9 at 30 %); this was not measured with a real API.

> **Fix 2026-12-19 (after plan B): false audit rejections.** Users saw 30-question exams stop with "Logic audit rejected". Cause: since plan B every seeded item is audited, and the small auditor model sometimes miscounts (reported case: |x+3|+|x−1| ≤ 6 has 7 integers, −4…2; the auditor said 6). The retry keeps the same seed, so the auditor repeated its mistake until the slot gave up, and one failed slot stopped the whole exam. Now: (1) the auditor gets 512 thinking tokens (`AUDIT_THINKING_BUDGET`; tokens, not requests); (2) when the blind audit's own answer differs from the seed's exact answer, **one** second-look call shows the reference answer and asks for a careful re-solve; the item passes only if that check reproduces the seed answer and confirms the wording (`audit_dispute`, `audit_dispute_overruled`; `AUDIT_DISPUTE=0` = off). Wording objections where the auditor's answer equals the seed stay rejected. (3) If a slot still fails every retry and fallback, a verified pool item is used, otherwise the slot is dropped and the exam is renumbered (`slot_from_pool_after_fail`, `slot_dropped`); quota, missing-key and cancel errors still stop the run, and single-question mode still shows the real error.

### Walk-Forward Backtest (small sample)

Train on years before the test year, test on 2566–2569 (4 folds, 51 sub-skills). Mean over folds:

| Model | Recall@10 | Recall@15 | Brier ↓ | Log-loss ↓ | Chapter MAE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Baseline:* `naive_uniform` (equal probabilities) | 0.75 | 0.60 | 0.241 | **0.676** | 0.56 |
| *Baseline:* `last_year_repeat` (same skills as last paper) | 0.75 | 0.77 | 0.358 | 2.909 | 0.50 |
| *Baseline:* `raw_frequency_tier1` (unweighted counts of past A-Level papers) | 0.83 | 0.80 | 0.212 | 1.055 | 0.47 |
| `model_a_tier1` | 0.80 | 0.83 | 0.240 | 1.489 | 0.53 |
| `model_b_tier1_tier2` | 0.80 | 0.83 | 0.222 | 1.073 | 0.50 |
| `model_c_full_3tier` (used by the app) | **0.88** | **0.85** | **0.202** | 1.025 | 0.50 |

`model_c_full_3tier` vs the strongest baseline (`raw_frequency_tier1`): Brier better by 0.010 on average, better in 4 of 4 folds (before the 206 hand-labelled items of 2026-12-18 it was 0.009; Recall@10 0.83 → 0.88, Brier 0.2036 → 0.2021, log-loss 1.114 → 1.025, but chapter MAE 0.44 → 0.50 and chapter hits 26.5 → 26.0). Reproduce with `python -m src.pipeline backtest --test-years 2566 2567 2568 2569` (writes `data/reports/ablation_backtest.json`, including per-fold `vs_baselines`).

**How to read this honestly:**

- **Base rate:** 27–36 of the 51 sub-skills appear every year, so picking 15 at random already gives Recall@15 of about 0.6. The model adds roughly 4 correct sub-skills out of 15.
- **Against stronger baselines the gain is small:** "same as last year" is clearly worse, but a plain unweighted count of past A-Level papers comes within 0.010 Brier of the full model. Most of the value comes from counting past papers at all; the time decay and extra tiers add a little on top.
- **Tuned on the test years:** the hyperparameters in `ModelHyperparams` were chosen using the same 4 test years, so these numbers are optimistic.
- **Log-loss is worse than uniform** (1.03 vs 0.68): the probabilities are not well calibrated.
- **Chapter hits are mostly constraints:** the official per-strand limits and the one-slot-per-chapter rule already give the uniform baseline about 25.5/30 (the model gets 26.0).
- **4 test exams, no confidence interval.**

Treat the output as a reasonable practice blueprint built from past frequencies, not a prediction. Output files are named `data/reports/topic_blueprint_<year>.*` (previously `forecast_<year>.*`).

### Quickstart

```bash
python -m pip install -r requirements.txt
cp .env.example .env        # add GEMINI_API_KEY or another provider key
python -m src.server        # http://127.0.0.1:8000  (or run_dashboard.bat)
streamlit run streamlit_app.py
python -m pytest -q         # 343 tests
python -m src.pipeline diversity-report   # offline repetition check, no API calls
```

### Security Note

The SymPy subprocess sandbox is fine for local use but is **not** safe for untrusted multi-user hosting; Python `exec()` restrictions can be escaped. For public deployment, run the worker in a container with no network, read-only filesystem, and CPU/memory limits.

Public Streamlit app hardening (2026-12-01):

- **API keys are per browser session.** Keys typed into the Streamlit app are kept in `st.session_state` and passed to the router through `scoped_api_keys()`; they are never written to the process-wide `RUNTIME_API_KEYS`, so other visitors cannot use them. (`RUNTIME_API_KEYS` remains only for the single-user local FastAPI server.)
- **Ollama is off by default** in the Streamlit app, and the app never accepts an Ollama URL from the browser, because the server would run SymPy code returned by that URL. To use Ollama on your own machine: `ENABLE_OLLAMA=1 streamlit run streamlit_app.py`, with `OLLAMA_BASE_URL` in `.env` if it is not on `localhost:11434`.
- **LLM-written code is no longer executed by default (2026-12-18):** answers come from our own seed code, and `ALLOW_LLM_CODE=1` (local only, refused on Streamlit Community Cloud) is the only way to run LLM code for a slot without a seed. The `exec()` sandbox still runs our seed code and stays hardened, and the container isolation above is still needed if `ALLOW_LLM_CODE` is ever used on a shared machine.
- **OS limits on the SymPy worker (2026-12-02, Linux/macOS):** 1 GB address space (`SYMPY_WORKER_MAX_MB`), 10 CPU-seconds per request (`SYMPY_WORKER_CPU_S`), no file writes, 64 open files, and code over 20,000 characters is rejected. These reduce the damage of an escape; they do not replace a container.
- **The LLM logic audit now fails closed:** if the auditor cannot be reached, the item is not accepted. `AUDIT_FAIL_OPEN=1` restores the old behaviour.
- **Seed-first answers (2026-12-18):** see "What SymPy-checked means" above.

### Taking an Exam on the Web (since 2026-12-22, no LLM calls)

- **Home page (`home_page.py`):** QUESTION / MINI-TEST / MOCK-TEST open in place to pick level 1–3 (and a chapter for QUESTION); one answer bubble per question, filled one by one while the AI works. Without a key, the 15-question sample exam comes first. A warm-up question from `data/sample_exam.json` gives instant feedback, unfinished exams show their progress, and the forecast teaser is read from the frozen 2570 forecast. Only the "สร้างข้อสอบ" button calls an LLM.
- **Exam room (`exam_page.py`, logic in `src/exam_session.py`):** every MINI-TEST / MOCK-TEST can be taken in the browser with a 45 / 90-minute countdown (or untimed), one question at a time, with flags and a question grid. The server enforces the deadline and submits when time is up.
- **Score report:** 3 points per MCQ and 5 per numeric question like the real paper, chapters sorted weakest first, worked solutions, "retry only what I missed", and a one-question practice button for the three weakest chapters (that button does use AI quota). The score is not a prediction of a real A-Level score: question quality and difficulty are still unmeasured.
- **Sample exam (`data/sample_exam.json`):** 15 original questions from 15 chapters written by Claude, usable without an API key. A test recomputes every answer with separate code. No person has reviewed the wording yet.
- **Save / open file:** an exam and its progress can be saved as `.json`, continued later, or sent to a friend who has no key. The file holds no API key or personal data. Opened files are treated as untrusted: everything is validated, links and images are refused, and the preview HTML is rebuilt from escaped text.
- **Chapter choice:** QUESTION mode can be limited to one chapter, and "next question" stays in it.
- **Limit:** exams live in the browser session. Refreshing or closing the tab loses them unless they were saved to a file.

### Recording Results

Everything is written under `results/` and shown in the app's **DASHBOARD** page. Full Thai guide below.

The dashboard has five tabs: ภาพรวม (an answer-sheet view of the last five real papers next to the 30 forecast questions; click a chapter for its details), ทำนาย (backtest against three simple methods, year by year), สร้างโจทย์ (run logs: one card per logged number, drafts lost at each gate, human ratings), เสียงผู้ใช้ (stars and problem reports; the page colour follows the chosen level) and สมุดทดลอง (experiments, before and after). Uploads, downloads, forms and full tables sit under "ไฟล์และตารางเต็ม" at the bottom of a tab. Headlines are computed from the data, and a tab without data says so. Code: `src/dashboard_data.py` (numbers), `web/dashboard.js` + `web/dashboard.css` (drawing), `dashboard_page.py` (Streamlit).

| What | Where | How |
| :--- | :--- | :--- |
| Each generation run (model, prompt version, gates passed, repair rounds, LLM calls, time) | `results/runs/*.jsonl` | Automatic. Metadata only: no question text, no API keys |
| Human ratings of question quality | `eval/ratings/*.csv` → `results/quality_report.json` | `eval-sheet`, rate with `eval/RUBRIC.md`, then `eval-report` |
| Forecast vs the real exam | `results/forecast_2570/` | Frozen now (`prediction_frozen.json`); after the exam fill `actual.csv` and run `score-forecast` |
| LLM calls per run by model and role (generate / audit / repair), how often each gate rejects (per 100 accepted items), seed-code swaps, time per run | `python -m src.pipeline call-report` | Reads `results/runs/*.jsonl`, split by `prompt_version` (`--group-by`), `--json out.json` saves the numbers. Logs from before 2026-12-18 only have a total, shown as role `unknown` |
| Every rejected draft (code gate, audit, broken JSON, anti-copy): one record with a fixed category (`NUMBERS_CHANGED`, `KEY_MISMATCH`, `ASKED_WRONG_QUANTITY`, `DUPLICATE_CHOICES`, `LATEX_BROKEN`, `OFF_SYLLABUS`, `AMBIGUOUS_WORDING`, `COPY_TOO_CLOSE`, `JSON_INVALID`, `OTHER`), chapter, sub-skill, seed archetype, short reason, model, prompt version, lessons hash and the first 160 characters of the AI-written stem; time rounded to the hour | `results/failures/*.jsonl` | Automatic. `python -m src.pipeline failure-report` prints category × sub-skill × seed archetype × prompt version, the top 10 failing spots and failures per 100 accepted items (by prompt version and by lessons hash). User problem reports are only **counted** by category and topic; their comments are never copied into failures or lessons |
| What changed and whether it helped | `results/experiments.csv` | `python -m src.pipeline log-experiment --change ...` or the dashboard form |

Streamlit Cloud wipes its disk on restart: download the run logs from the dashboard, or run evaluations locally.

**Automatic backup of star ratings (optional).** Set `RATINGS_GITHUB_TOKEN` in the app's Streamlit secrets and every rating is also appended to `user_ratings.jsonl` on the `data` branch (created automatically); when the app restarts it pulls that file back. Without the token nothing changes. Setup:

1. GitHub → Settings → Developer settings → Fine-grained tokens → Generate. Repository access: only this repo (or a separate private repo). Permissions: **Contents: Read and write**. Nothing else.
2. Streamlit Cloud → the app → Settings → Secrets: `RATINGS_GITHUB_TOKEN = "github_pat_..."`. Optional: `RATINGS_GITHUB_REPO = "owner/name"`, `RATINGS_GITHUB_BRANCH`, `RATINGS_GITHUB_PATH`.
3. Reboot the app. DASHBOARD → เสียงผู้ใช้ → "ดาวน์โหลดและนำเข้ารีวิว" says whether backup is on.

This repo is public, so the `data` branch (stars, a 160-character question preview and any comment) is public too. To keep it private, point `RATINGS_GITHUB_REPO` at a private repo and give the token access to that repo only. Each rating is one commit on `data`; `main` is untouched.

**Report a wrong question (รายงานโจทย์ผิด).** Under every result (single question, Mini-Test, Mock-Test) there is a "🚩 รายงานโจทย์ผิด" box: pick the item, a problem type (wrong key, ambiguous, bad choices, wrong working, off-syllabus or wrong level, broken LaTeX, other) and an optional comment of up to 500 characters. Users are mostly minors, so reports are anonymous by design:

- Stored: the question's mode, slot, chapter, sub-skill, format, first 160 characters of the stem, job id, model, the category and the comment. Not stored: name, e-mail, session id, IP, API keys. The time is rounded to the hour.
- E-mail addresses, phone numbers, Thai ID numbers, links, LINE/IG ids and @handles are removed from the comment before it is saved.
- The form keeps its text only in that visitor's session and gets fresh, empty fields after each submit; one report per item and problem type per session, at most 30 per session.
- DASHBOARD → เสียงผู้ใช้ → "รายงานโจทย์ผิดแบบละเอียด" shows counts by chapter and problem type to everyone. Comment text appears only after entering `DASHBOARD_ADMIN_PASSWORD` (a Streamlit secret; if unset, comments are never shown in the app). The unlock lasts for that browser session only.
- Backup uses the same token as the ratings and goes to `problem_reports.jsonl` on the `data` branch. Comments are pushed **only to a repo GitHub reports as private**: set `REPORTS_GITHUB_REPO = "owner/private-repo"` (and give the token access to it, or set a separate `REPORTS_GITHUB_TOKEN`). With a public repo the report is backed up without its comment. `data/reports/problem_reports.jsonl` is git-ignored.
- Use reports to find which chapters need work. Do not compute a before/after error rate from them: who reports is self-selected. Quality numbers come from the blind rating in `eval/`.

### Human vs. AI Roles

| Human (author) | AI coding assistant |
| :--- | :--- |
| Identified the problem, proposed the multi-source weighting and the no-leakage backtest rule, decided against fine-tuning (too few exams), required SymPy verification, chose FastAPI + headless PDF, directed the UI, generated and read full mock exams, and reported bugs | Wrote nearly all modules, the web UI, and tests; diagnosed and fixed bugs found during live runs |

### Roadmap

Development now focuses on **evaluation, quality checking, and separating the LLM roles**. Full plan with completion criteria: [ROADMAP.md](ROADMAP.md).

1. **Measure question quality:** a fixed 120-item evaluation set, blind-rated by 2–3 people, with real exam questions mixed in as a control; report % correct and % clear with confidence intervals.
2. **Separate the LLM:** split writer / independent solver / auditor / labeler roles (configurable provider per role), route all LLM calls through one `src/llm/` interface, and let the non-LLM core run without an API key (record/replay cache for reproducible evaluation).
3. **Measure each quality gate:** make the logic audit fail closed, then measure how many bad items each gate catches and how many good ones it rejects.
4. **Honest topic-weighting numbers:** stronger baselines, tuning separated from testing, lift over base rate with bootstrap CI, a human check of the LLM's sub-skill labels, and metadata-only data so the backtest runs from a fresh clone.
5. **Difficulty against real students**, then cleanup (one UI, Docker sandbox).

### Changelog

| Date | Change |
| :--- | :--- |
| 2026-12-22 | New home page (`home_page.py`): mode pills open in place instead of a separate difficulty screen, answer bubbles show question counts and generation progress, warm-up question, model + remaining quota in one button, Thai meaning under each foreign greeting |
| 2026-12-22 | New DASHBOARD design: answer-sheet overview, 7 tabs merged into 5, full-width layout, page colour follows the level, one card per logged metric, headlines computed from the data. Drawn by a Streamlit v2 component; every upload, download, form and table is kept. Fixed: grouping run logs by a text column failed or skipped columns when a log contained `llm_calls_by_model`; an unreadable upload no longer breaks the page |
| 2026-12-22 | Exam room with timer and score report, key-free sample exam, save/open exam file, chapter choice in QUESTION mode. Fixes: quota counter, activity text and 429 slow-down were shared by all visitors of the public app (now per API key); the previous question's answer stayed selected on the next one; items created in the same minute shared one star rating and report id; ratings and reports were stored without the model; a mini/mock test was lost after going home; adding a key could switch the selected model; retired Claude models replaced and the Claude request format updated (not tested with a real key); paid providers were shown as "free, unlimited"; times shown in UTC; `st.components.v1.html` (being removed from Streamlit) replaced by `st.iframe`, `streamlit>=1.62,<2` |
| 2026-12-19 | Fix: second-look audit call when the blind audit disagrees with the seed answer (`AUDIT_DISPUTE`), auditor thinking budget 512 (`AUDIT_THINKING_BUDGET`), a slot that fails every retry no longer stops the exam (pool item or dropped + renumbered) |
| 2026-12-18 | Plan B step 5: client rate limiter per (provider, model, key), default 12 RPM (`LLM_RPM`, 429/cooldown kept); batch repair of a chunk's failed items in one call with each item's failure category + reason (`BATCH_REPAIR`); audit of finished chunks runs while later chunks generate (`PIPELINE_AUDIT`); experiment flag `EXPERIMENT_GEN_BATCH=10` (off by default), runs record `gen_batch_size`; per-category counters `fail_<category>` |
| 2026-12-18 | Plan B step 4: lessons from failed drafts (`config/generation_lessons.json`, person-maintained; ≤ 3 per slot, ≤ 2 global, narrow scope first; `lessons_hash` in run logs and failure records), `lesson-candidates` draft command (never edits the lessons file; fix-level rule; keep/retire check after ≥ 100 items), decision log `docs/DECISIONS.md` |
| 2026-12-18 | Plan B step 3: one structured record per rejected draft in `results/failures/*.jsonl` (fixed categories, no user data, time rounded to the hour) and `python -m src.pipeline failure-report` (category × sub-skill × seed archetype × prompt version, top 10, failures per 100 items, user reports counted by category/topic only) |
| 2026-12-18 | Plan B step 2: every item is logic-audited (no seeded skip), fail-closed; the auditor returns `computed_answer` + `issue` and a mismatch with the seed answer is rejected (`audit_mismatch`); `AUDIT_BATCH_SIZE` (default 15) across chunks, broken JSON split in half up to 2 times; Gemini audits with a different free-tier model by default (`gemini-3.1-flash-lite`), falling back to the writer (`audit_model_unavailable`); single-question mode audits 1 item; `PROMPT_VERSION` 2026-12-18.2 |
| 2026-12-18 | Plan B step 1, seed-first: a seeded slot's answer comes only from our seed code and the LLM's code is never executed; key vs seed answer by SymPy equivalence; MCQ needs exactly one true choice and no mathematically equal choices; optional seed `ask_keywords`; seeded prompts no longer ask for `sympy_code` (`PROMPT_VERSION` 2026-12-18.1); unseeded slots fall back to a seeded sub-skill; `ALLOW_LLM_CODE=1` (local only, never on Streamlit Cloud) keeps the old path for unseeded slots; counters `seed_first_pass`, `seed_first_reject_<gate>`, `llm_code_exec`; `seed_code_swap` retired |
| 2026-12-18 | Plan B step 0 (no behaviour change): every LLM call is tagged with its role (generate / audit / repair) and model, the run log gets `llm_calls_by_model`, and `python -m src.pipeline call-report` summarises calls per run, gate failure rates and time per run |
| 2026-12-18 | 206 hand-labelled real items (วิชาสามัญ 2561–2564, O-NET 2563–2565) in `data/metadata/extra/`; one `year_weight()` for all tiers (newer years weigh more), Tier 3 source-kind weights (O-NET / other exams 0.5), `config/exam_sources.json` for new public sources, `data/metadata/extra/` for hand-labelled items, garbled Thai source names repaired on load, public app forecast now uses the committed metadata |
| 2026-12-14 | Streamlit UI polish: no dead end without an API key (start button disabled with a note, a back button after any error), compact top bar and quota box on phones, star rating stays on one row on phones, answer feedback right under the choices, roomy tappable answer rows, level picker as 3 visible buttons, offline API-key format hint (no API call), plainer wording (year 2570 vs subject code 61, no "SymPy-Verified 100%" claim), dashboard empty state. The multilingual greeting stays as the app's signature |
| 2026-12-13 | Question diversity: wider seed number ranges and question variants, 18 new seed archetypes (59 → 77), cross-run seed memory (`SEED_MEMORY`), weighted sub-skill sampling for mock tests (`MOCK_SAMPLE_SUBSKILLS`), 20 contexts + 6 phrasing styles rotated per exam, no structure hint on seeded slots, `diversity-report` command (same shape as previous exam 89.3% → 23.9%) |
| 2026-12-12 | SymPy seeds keyed by sub-skill: 59 archetypes (27 new, 32 existing) each declare the sub-skill(s) they fit; slots only get a matching seed (the reported De Moivre slot used to get a conjugate-root seed); all 51 sub-skills covered; `seed-coverage` command, seed-coverage table on the dashboard, `gate_seed_archetype` in run logs; two existing seeds no longer round their stated answer |
| 2026-12-12 | Seed-code swaps logged (`seed_code_swap`, item column `gate_seed_swap`) and always sent to the fail-closed logic audit; the auditor no longer sees the solution steps and solves the question itself first; optional `AUDIT_PROVIDER` / `AUDIT_MODEL` |
| 2026-12-05 | "Report a wrong question" box under every result: anonymous, comment scrubbed of contact details, counts public on the dashboard, comment text only behind `DASHBOARD_ADMIN_PASSWORD`, backed up to GitHub (comments only to a private repo) |
| 2026-12-04 | Optional automatic backup of star ratings to a GitHub `data` branch (`RATINGS_GITHUB_TOKEN`), restored on app start-up |
| 2026-12-04 | Pilot rating sheet kept blind: chapter names and MCQ answer keys are shown the same way for AI and real items (real items used to show an English chapter id); `eval-sheet` warns when it finds fewer AI or real questions than asked |
| 2026-12-02 | Backtest re-run against 3 baselines; exam metadata committed so the backtest runs from a fresh clone; GitHub Actions CI; README contradictions fixed |
| 2026-12-02 | Result logging (`results/`), DASHBOARD page, frozen 2570 forecast, blind rating tools, fail-closed audit, SymPy worker OS limits; error details shown in the app |
| 2026-12-01 | Per-session API keys on the public app, Ollama off by default |
| 2026-11-30 | Removed overstated claims, renamed files (below), added ROADMAP |

### Renamed Files (2026-11-30)

| Old | New | Why |
| :--- | :--- | :--- |
| `src/model.py` | `src/frequency_forecaster.py` | It is a weighted frequency count, not a trained model |
| `src/rag_retriever.py` | `src/past_exam_lookup.py` | Metadata lookup, not embedding/vector RAG (`HistoricalRAGBank` → `PastExamBank`) |
| `data/reports/forecast_2570.*` | `data/reports/topic_blueprint_2570.*` | A practice blueprint, not a proven forecast |
| `PROJECT_MEMORY.md` | `docs/DEV_NOTES.md` | Removed "Release-Ready" / "Trained" labels that overstated the status |

---

<a id="ภาษาไทย"></a>
## ภาษาไทย

### สถานะจริง (อ่านก่อน)

| ด้าน | สถานะ |
| :--- | :--- |
| ผู้เขียนโค้ด | AI coding assistant เขียนเกือบทั้งหมด ผู้จัดทำกำหนดโจทย์ วิธีสร้างโมเดล กติกาการตรวจ และ UX และตรวจข้อสอบที่สร้างด้วยตาตัวเอง |
| ขนาด | ~22,000 บรรทัด (รวมเทสต์) |
| เทสต์ | 343 tests ผ่านทั้งหมด และ GitHub Actions รันให้ทุกครั้งที่ push (ห้องสอบบนเว็บ (ตรวจคะแนน หมดเวลา ไฟล์บันทึก คำนวณเฉลยชุดตัวอย่างซ้ำแยกต่างหาก), ทดสอบแอป Streamlit ทั้งเส้นทางด้วยตัวสร้างโจทย์จำลอง, โควตาแยกรายผู้ใช้, schema, กฎตรวจคำตอบ, sandbox, retriever, PDF/server, การบันทึกผล, dashboard, รายงานโจทย์ผิด, การตรวจแบบ seed-first (ข้อที่มี seed ไม่รันโค้ด LLM, เทียบด้วย SymPy equivalence, ตัวเลือกค่าซ้ำ, fallback เมื่อไม่มี seed), audit แบบ batch (15 ข้อต่อ call, แบ่งครึ่งเมื่อ JSON พัง, fail-closed, เทียบคำตอบของ auditor กับ seed), บันทึกความล้มเหลวแบบมีโครงสร้างและ failure-report, บทเรียนจากข้อที่ตก (เลือกตาม scope, จำกัดจำนวน, hash, lesson-candidates ไม่แก้ไฟล์จริง), rate limiter ฝั่ง client (12 RPM ต่อ provider + รุ่น + key, ปลอดภัยเมื่อหลาย thread, ยกเลิกได้), repair แบบ batch, audit ไปพร้อมกับการเจน, flag ทดลองขนาด batch, การตรวจรอบสองเมื่อ auditor ไม่ตรงกับ seed, ข้อที่ตกซ้ำไม่ทำให้ทั้งชุดพัง, การจับคู่ seed กับหัวข้อย่อย ซึ่งรัน seed ทุกแบบใน sandbox ครบ 3 ระดับ, ความหลากหลายของโจทย์, น้ำหนักตามปีและชนิดแหล่งข้อสอบ, รายงานจำนวนเรียก LLM) ยังไม่มีเทสต์ที่วัดคุณภาพโจทย์ |
| คุณภาพโจทย์ | **ยังไม่เคยวัด** เครื่องมือให้คะแนนพร้อมแล้ว (`eval/RUBRIC.md`) แต่ยังไม่มีคนตรวจ จึงยังไม่รู้ว่าเฉลยถูกกี่ % โจทย์ชัดกี่ % |
| Pilot คุณภาพ | **วางแผนแล้ว ยังไม่ได้ให้คะแนน** ขั้นแรก: โจทย์ AI 20 ข้อ (+ข้อสอบจริง 5 ข้อผสมแบบ blind) ผู้จัดทำตรวจคนเดียว ([ROADMAP.md](ROADMAP.md)) ตัวเลขที่ได้ต้องติดป้าย **"pilot, 1 rater, n=20, 95% CI"** เสมอ เพราะช่วงความเชื่อมั่นกว้างและคนเดียวคำนวณ κ ไม่ได้ เป้าหมายจริงยังเป็นชุด 120 ข้อ ผู้ประเมิน 2–3 คน ดาวที่ผู้ใช้ให้บนเว็บ Streamlit สาธารณะไม่นับเป็นหลักฐานคุณภาพ |
| หลักฐานการจัดผังบท | **ยังอ่อน** ทดสอบได้ 4 ปี (2566–2569) จูนพารามิเตอร์บนปีเดียวกับที่ทดสอบ และชนะการ "นับความถี่ตรงๆ" แค่นิดเดียว |
| ข้อมูล | ตัวโจทย์ข้อสอบจริง **ไม่ได้อัปขึ้น repo** (ลิขสิทธิ์) แต่ `data/metadata/` เก็บปี/บท/ทักษะของ 892 ข้อไว้ บวกโจทย์ที่ติดป้ายเอง 206 ข้อใน `data/metadata/extra/` (วิชาสามัญ 2561–2564 และ O-NET ม.6 2563–2565) จึงรัน backtest ซ้ำจาก clone เปล่าได้ |

### ระบบทำอะไร

> ระบบนี้**ไม่ได้เทรนหรือ fine-tune โมเดล** ส่วนจัดผังบท**ไม่ได้ใช้ LLM** และ**ทำนายตัวโจทย์จริงไม่ได้** ชื่อ repo ที่มีคำว่า "predict model" ให้อ่านว่า "ผังบทสำหรับฝึก"

1. ใช้ LLM แกะ PDF ข้อสอบเก่าเป็น JSON และติดป้าย 51 ทักษะย่อยตามหลักสูตร สสวท. 2560
2. ถ่วงน้ำหนักความถี่ของทักษะย่อย (ข้อสอบใหม่ให้น้ำหนักมาก ข้อสอบเก่าลดทอนตามเวลา) เพื่อจัดผังข้อสอบ 30 ข้อ (`src/frequency_forecaster.py`)
   - **น้ำหนักตามปีและชนิดแหล่งข้อสอบ (ตั้งแต่ 2026-12-18):** ทุกข้อนับด้วยน้ำหนักเดียวจาก `year_weight()` ปีใหม่ได้น้ำหนักมาก ปีเก่าลดหลั่นลงไปเรื่อยๆ Tier 1 (A-Level/วิชาสามัญจริง) ใช้ `exp(-0.15 × (อายุ − 1))` Tier 3 ใช้ `0.25 × น้ำหนักชนิดแหล่ง × exp(-0.05 × อายุ)` Tier 2 (แบบฝึกหัดหนังสือ สสวท.) ไม่ลดตามปี ชนิดแหล่งดูจากชื่อไฟล์ (`source_kind_of()`): PAT1, วิชาสามัญ และชุดรวมโจทย์รายบท ได้ 1.0 (ผล backtest เท่าเดิม) ส่วน O-NET และข้อสอบอื่นในหลักสูตร (เช่น โควตา) เริ่มที่ 0.5 เพราะห่างจาก A-Level มากกว่า ตัวอย่างเมื่อทำนายปี 2570:

     | ปีข้อสอบ | 2569 | 2568 | 2567 | 2566 | 2565 | 2563 | 2560 | 2555 |
     | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
     | Tier 1 A-Level / วิชาสามัญ | 1.00 | 0.86 | 0.74 | 0.64 | 0.55 | 0.41 | 0.26 | 0.12 |
     | Tier 3 PAT1 / วิชาสามัญ / ชุดรวมโจทย์ | 0.24 | 0.23 | 0.22 | 0.21 | 0.20 | 0.18 | 0.15 | 0.12 |
     | Tier 3 O-NET / ข้อสอบอื่น | 0.12 | 0.11 | 0.11 | 0.10 | 0.10 | 0.09 | 0.08 | 0.06 |

     ลองค่าลดทอนหลายชุดกับข้อมูลตอนนี้แล้วไม่มีชุดไหนดีกว่าค่าเดิมชัดเจน (Brier ดีสุด 0.2036 เท่าเดิม) จึงคงค่าเดิมไว้ วันที่ 2026-12-18 ติดป้ายโจทย์เองเพิ่ม 206 ข้อ (ไม่ใช้ API) จากฉบับเผยแพร่เพื่อการศึกษาของ Rath Center: วิชาสามัญ คณิตศาสตร์ 1 ปี 2561–2564 (115 ข้อ) และ O-NET ม.6 ปี 2563–2565 (91 ข้อ) ข้อที่เป็นเรื่องตัดออกจากหลักสูตร (ห.ร.ม./ค.ร.น., การหารลงตัว) หรือการนำเสนอข้อมูลที่ไม่มีทักษะย่อยตรงกันไม่ได้ใส่ ป้ายทั้งหมด Claude ติดจากข้อความใน PDF และยังไม่มีคนตรวจ ลองน้ำหนัก O-NET 0–1 × วิชาสามัญ 0.5–2 แล้ว O-NET ช่วย Brier เล็กน้อย ส่วนวิชาสามัญยิ่งน้ำหนักมากยิ่งแย่ แต่ต่างกันไม่เกิน 0.003 บน 4 ปี จึงใช้ค่าที่วางไว้ (O-NET 0.5, วิชาสามัญ 1.0) ไม่จูนตามปีที่ทดสอบ แหล่งข้อสอบจริงที่จะเพิ่มอยู่ใน `config/exam_sources.json` (O-NET ม.6 2561–2568, วิชาสามัญ 2556–2564, แบบฝึกหัด สสวท.) และ `python -m src.fetch_exams --discover` จะเข้าไปหาหน้าเหล่านี้ด้วย ข้อที่ติดป้ายเอง (เก็บแค่ปี/บท/ทักษะ ไม่มีตัวโจทย์) ใส่ใน `data/metadata/extra/*.jsonl` ซึ่งถูกนับในผังบททุกครั้งและ `export-metadata` จะไม่เขียนทับ ชื่อแหล่งข้อสอบที่เคยบันทึกเป็นภาษาไทยเพี้ยน (UTF-8 ถูกอ่านเป็น cp1252) จะถูกแก้ตอนโหลด ทำให้แยกชนิดแหล่งของ 892 ข้อเดิมได้ถูก
   - **แอปสาธารณะใช้ข้อสอบเก่าแล้ว (แก้ 2026-12-18):** เดิม Streamlit และ FastAPI server สร้างผังบทจาก `data/parsed/` เท่านั้น ซึ่งไม่มีบน Streamlit Cloud ชุดข้อสอบบนแอปสาธารณะจึงสุ่มหัวข้อย่อยแทบเท่ากันหมด ตอนนี้ถ้าไม่มี `data/parsed/` จะใช้ metadata ที่ commit ไว้ + `data/metadata/extra/` แทน (ตัวโจทย์สำหรับกันซ้ำและคลังกับดักยังมาจาก `data/parsed/` เท่านั้น)
3. ให้ SymPy สุ่มตัวเลขและคำนวณคำตอบก่อน แล้วให้ LLM เขียนโจทย์ภาษาไทย ตัวเลือก และเฉลย (ไม่ต้องเขียนโค้ดแล้ว ตั้งแต่ 2026-12-18) ตั้งแต่ 2026-12-12 seed ผูกกับ**หัวข้อย่อย** ไม่ใช่แค่บท: seed 77 แบบใน `src/sympy_seeds.py` แต่ละแบบระบุว่าใช้กับหัวข้อย่อยไหน ข้อสอบแต่ละข้อจะได้ seed ที่ตรงหัวข้อย่อยของตัวเองเท่านั้น และหัวข้อย่อยครบทั้ง 51 หัวข้อมี seed อย่างน้อย 1 แบบ ดูตารางได้ด้วย `python -m src.pipeline seed-coverage` หรือใน DASHBOARD → การสร้างโจทย์ ส่วน run log บันทึก `gate_seed_archetype` รายข้อ และ `seed_matched` / `seed_none_for_subskill` รายรอบ
   - **ลดโจทย์ซ้ำ (ตั้งแต่ 2026-12-13 ไม่เพิ่มการเรียก LLM):** มีคนบอกว่าโจทย์ออกแนวซ้ำ สาเหตุที่วัดได้คือชุด 30 ข้อใช้ 30 หัวข้อย่อยเดิมทุกรอบ 24 หัวข้อในนั้นมี seed แค่แบบเดียว และ seed 22 แบบสุ่มตัวเลขได้ไม่เกิน 30 ชุด สิ่งที่แก้: (1) ขยายช่วงตัวเลขและเพิ่ม "ถามคนละอย่าง" ใน seed (แบบที่สุ่มได้ ≤ 30 ชุดเหลือ 3 จาก 22 ค่ากลางจาก 80 เป็น 335 ชุด) (2) เพิ่ม seed ใหม่ 18 แบบให้หัวข้อย่อยที่ออกบ่อย (59 → 77 แบบ หัวข้อย่อย 18 อันดับแรกมีอย่างน้อย 2 แบบทุกหัวข้อ) (3) จำข้ามรอบว่าใช้ seed แบบไหนและตัวเลขชุดไหนไปแล้ว (`src/seed_memory.py` ไฟล์ `data/reports/seed_usage.json`) แล้วเลือกแบบที่ไม่ได้ใช้นานสุดและตัวเลขที่ยังไม่เคยใช้ (ปิดได้ด้วย `SEED_MEMORY=0`) (4) ชุด 30 ข้อสุ่มหัวข้อย่อยในแต่ละ strand ตามน้ำหนักความน่าจะออก แทนการเลือกอันดับต้นตายตัว (`MOCK_SAMPLE_SUBSKILLS=0` กลับไปใช้ชุดตายตัว ส่วน backtest และผลทำนาย 2570 ที่ freeze ไว้ยังใช้อันดับตายตัวเหมือนเดิม) (5) บริบท 20 แบบ (เดิม 8) และสำนวน 6 แบบ ไม่ซ้ำกันในชุดเดียว และข้อที่มี seed จะไม่ได้คำใบ้โครงโจทย์ที่อาจขัดกับ seed อีก วัดได้ด้วย `python -m src.pipeline diversity-report` (จำลองชุดข้อสอบต่อกันโดยไม่เรียก LLM): ข้อที่หัวข้อย่อยและแบบ seed ซ้ำกับชุดก่อนหน้าลดจาก 89.3% เหลือ 23.9% และตัวเลขซ้ำเป๊ะลดจาก 4.1% เหลือ 0.0% (10 ชุด seed 2570) บน Streamlit Cloud ไฟล์ความจำอยู่ได้เท่าอายุ container ตัวเลขนี้วัดที่ seed ไม่ได้วัดสำนวนภาษาไทยสุดท้าย
4. ตรวจแบบ seed-first (`src/seed_first.py`) เรียงด่านที่ถูกที่สุดก่อน: (1) ตัวเลขของ seed อยู่ในโจทย์ครบ (2) เฉลยของ LLM เท่ากับคำตอบของ seed โดยเทียบด้วย SymPy equivalence ไม่เทียบเป็นข้อความ (`1/√2` = `√2/2`) (3) ปรนัย: มีตัวเลือกที่เท่ากับคำตอบของ seed 1 ตัวพอดี และไม่มีตัวเลือกที่เท่ากันทางคณิตศาสตร์ (`0.5` กับ `1/2`) (4) ด่านเดิม: LaTeX, กันลอกข้อสอบเก่า, กันซ้ำ, ช่วงคำตอบ (5) ถ้า seed มี `ask_keywords` โจทย์ต้องมีคำนั้น ถ้าไม่ผ่านให้ LLM แก้ ตัวนับใน run log: `seed_first_pass`, `seed_first_reject_<ด่าน>`, `llm_code_exec` (เป็น 0 เสมอถ้าไม่เปิด `ALLOW_LLM_CODE=1`) ข้อที่ไม่มี seed จะย้ายไปหัวข้อย่อยอื่นใน strand เดียวกันที่มี seed (`seed_first_unseeded_fallback`) ทางเดิมที่รันโค้ดของ LLM ใน sandbox เปิดได้เฉพาะข้อที่ไม่มี seed บนเครื่องตัวเองด้วย `ALLOW_LLM_CODE=1` และบน Streamlit Cloud เปิดไม่ได้แม้ตั้ง flag ข้อในคลังเก่าที่เฉลยมาจากโค้ดของ LLM ยังเก็บไว้ในไฟล์แต่ไม่ถูกนำมาใช้
5. ส่งออกเป็นแบบฝึกบนเว็บ หรือ PDF A4

> **"ตรวจด้วย SymPy" หมายถึง (ตั้งแต่ 2026-12-18 แผน B):** ข้อที่มี seed ได้คำตอบจากโค้ด seed ของระบบเองก่อนที่ LLM จะเขียนอะไร และเฉลยของ LLM ต้องเท่ากับคำตอบนั้นเมื่อเทียบด้วย SymPy equivalence LLM ไม่ได้เขียนหรือรันโค้ดของข้อนั้น ทุกช่องของชุดข้อสอบมี seed (51/51 หัวข้อย่อย) ถ้าช่องไหนไม่มี จะย้ายไปหัวข้อย่อยที่มี seed ใน strand เดียวกัน จุดบอดเดิมที่ LLM ตัวเดียวเขียนทั้งโจทย์และโค้ดที่ใช้ตรวจโจทย์ตัวเองจึงหายไป สิ่งที่**ยังไม่ได้รับประกัน:** โจทย์ภาษาไทยถามปริมาณเดียวกับ seed หรือไม่ (ด่าน `ask_keywords` เพิ่งเติมให้ seed ไม่กี่แบบ) ภาษากำกวมหรือไม่ และความยากตรงข้อสอบจริงหรือไม่ ส่วนวิธีทำภาษาไทย (`solution_steps_th`) ยังตรวจแค่ LaTeX และกฎจับค่าขัดกันแบบแคบ ๆ
>
> logic audit เป็นแบบ **fail-closed** (ถ้าเรียก audit ไม่สำเร็จ ข้อนั้นไม่ผ่าน `AUDIT_FAIL_OPEN=1` กลับไปแบบเดิม) ตั้งแต่แผน B ขั้น 2 audit **ทุกข้อ**ที่ผ่านด่านโค้ด ทั้งข้อที่มี seed และไม่มี (ยกเว้น Ollama บนเครื่องตัวเอง) auditor เห็นแค่โจทย์ ตัวเลือก และคำตอบที่ระบุ ต้องแก้โจทย์เองแล้วคืน `computed_answer` + `issue` แล้วระบบเทียบ `computed_answer` กับคำตอบของ seed ด้วย SymPy ถ้าไม่ตรงถือว่าตก (`audit_mismatch`) ตรวจครั้งละ `AUDIT_BATCH_SIZE` ข้อ (ค่าเริ่มต้น 15 ข้อสอบ 30 ข้อจึงใช้ 6 call เจน + 2 call audit ถ้าไม่มีข้อตก) ถ้า JSON พังจะแบ่งครึ่งแล้วส่งใหม่ (15 → 8 → 4) ถ้ายังพังข้อในก้อนนั้นตกแบบ fail-closed (`audit_json_invalid`, `audit_split`) **รุ่นที่ใช้ audit:** ถ้าเจนด้วย Gemini และไม่ได้ตั้ง `AUDIT_MODEL` จะใช้ Flash-Lite รุ่นอื่นที่ใช้ free tier ได้ (`gemini-3.1-flash-lite` หรือ `gemini-3.5-flash-lite` ถ้าตัวเจนเป็น 3.1) เหตุผล: rate limit ของ AI Studio free tier แยกตาม project และตามรุ่น audit จึงใช้ quota ของอีกรุ่น (~500 RPD / 15 RPM ต่อรุ่น) ไม่กินโควตาของรุ่นที่เจน และใช้คนละรุ่นช่วยลดจุดบอดที่ซ้อนกัน (ยังเป็นตระกูลเดียวกัน จึงเป็นการตรวจไขว้บางส่วน ไม่ใช่ผู้แก้โจทย์อิสระ) ถ้า key ใช้รุ่นนั้นไม่ได้ (404 / ไม่มีสิทธิ์ / โควตารายวันหมด) จะกลับไปใช้รุ่นที่เจนและนับ `audit_model_unavailable` ตั้ง `AUDIT_PROVIDER` / `AUDIT_MODEL` เพื่อเลือกเองได้ ส่วน provider อื่นใช้รุ่นเดียวกับที่เจนในการเรียกใหม่ ก่อน 2026-12-18 เฉลยถูกเทียบกับโค้ด SymPy ที่ LLM เขียนเอง และข้อที่ต้องสลับเอาโค้ด seed มาใช้ถูกนับเป็น `seed_code_swap`

> **บทเรียนจากข้อที่ตก (ตั้งแต่ 2026-12-18 แผน B ขั้น 4):** ไฟล์ `config/generation_lessons.json` ให้คนเป็นผู้ดูแล แต่ละ lesson มี `id`, `scope` (`global` | `chapter` | `sub_skill` | `seed_archetype`), `target`, `rule` ภาษาไทยสั้นๆ ขึ้นต้นด้วย "ห้าม…" หรือ "ต้อง…", `evidence` (category + จำนวนครั้ง + `failure_id` ตัวอย่าง), `added` และ `status` (`active` | `retired`) generator ใส่ lesson ที่ scope ตรงกับข้อนั้นลงใน prompt **ไม่เกิน 3 ข้อต่อข้อสอบ 1 ข้อ และ global ไม่เกิน 2 ข้อ โดยให้ scope ที่แคบกว่ามาก่อน** และบันทึก `lessons_hash` ใน run log และใน failure record ทุกตัว (`lessons` คือ id ที่ใช้กับข้อนั้น) เอาเฉพาะข้อที่ตกมาเป็นบทเรียน ห้ามเอาข้อที่ผ่านไปเป็นตัวอย่างใน prompt เพราะจะทำให้โจทย์ซ้ำและขยายข้อผิดพลาดที่ด่านตรวจไม่เจอ (เหตุผลอยู่ใน [docs/DECISIONS.md](docs/DECISIONS.md)) คำสั่ง `python -m src.pipeline lesson-candidates` อ่าน `results/failures/` แล้วเขียน**ไฟล์ร่าง** (`results/lesson_candidates.md` + `.json`) ให้คนอ่านเท่านั้น ไม่แก้ `generation_lessons.json` เอง **กติกาเลือกระดับการแก้:** (1) ถ้า category นั้นตรวจด้วยโค้ดได้ (`NUMBERS_CHANGED`, `KEY_MISMATCH`, `DUPLICATE_CHOICES`, `LATEX_BROKEN`, `COPY_TOO_CLOSE`, `JSON_INVALID`) ให้ทำเป็นด่านใหม่หรือด่านที่เข้มขึ้น (แข็งแรงกว่า prompt) (2) ถ้าตกกระจุกอยู่ที่ seed ตัวเดียว (≥ 60%) ให้แก้ seed + เพิ่ม regression test (3) ทำเป็น prompt lesson เฉพาะเรื่องที่โค้ดตรวจไม่ได้ เช่น ภาษากำกวม **วัดผล lesson:** `failure-report` แยกตาม `lessons_hash` และ `lesson-candidates` เทียบอัตรา category เป้าหมายต่อ 100 ข้อในขอบเขตของ lesson ระหว่างมีกับไม่มี lesson ถ้าผ่านไปอย่างน้อย 100 ข้อแล้ว category ไม่ลดลง ไฟล์ร่างจะเสนอ `retire` แล้วให้คนตั้ง `status: retired` เพื่อไม่ให้ prompt ยาวขึ้นเรื่อยๆ ตอนนี้ไฟล์ยังไม่มี lesson เพราะยังไม่มี failure record จากการรันจริง

> **คุมจังหวะ free tier และลดจำนวน call (ตั้งแต่ 2026-12-18 แผน B ขั้น 5):** ทุก request ต้องขอช่องจาก rate limiter ฝั่ง client ก่อน (`src/rate_limiter.py`) เป็นหน้าต่าง 60 วินาทีแยกตาม **(provider, รุ่น, API key)** ค่าเริ่มต้น **12 ครั้งต่อนาที** (`LLM_RPM` หรือ `LLM_RPM_<PROVIDER>` ตั้ง `0` เพื่อปิด Ollama บนเครื่องไม่ถูกจำกัด) Gemini free tier นับประมาณ 15 RPM ต่อ project และต่อรุ่น 12 จึงเผื่อไว้ รุ่นที่เจนกับรุ่นที่ audit แยกหน้าต่างกัน และ key ของผู้ใช้แต่ละคนแยกกัน (เก็บแค่ hash ของ key) เวลาที่ต้องรอถูกนับ (`rate_limit_waits`, `rate_limit_wait_ms` และ `call-report` แสดงวินาทีที่รอต่อรอบ) ส่วนการจัดการ 429 / cooldown เดิมยังอยู่ **repair แบบ batch:** ถ้าในชุดย่อยเดียวกันมีข้อตกตั้งแต่ 2 ข้อ จะซ่อมรวมกันใน call เจน **เดียว** โดยบอก category และเหตุผลที่ตกจาก failure record ทีละข้อ แล้ว audit ใน call เดียว ข้อที่ยังตกจึงไปซ่อมทีละข้อ (`batch_repair_calls`, `batch_repair_fixed` ตั้ง `BATCH_REPAIR=0` เพื่อซ่อมทีละข้ออย่างเดียว) **audit ไปพร้อมกับเจน:** เมื่อมีข้อผ่านด่านโค้ดครบ `AUDIT_BATCH_SIZE` ข้อ จะส่ง audit ทันทีใน worker แยก ระหว่างที่ชุดย่อยถัดไปยังเจนอยู่ (จำนวน call audit เท่าเดิม ตั้ง `PIPELINE_AUDIT=0` เพื่อ audit หลังเจนครบ) **ทดลอง ปิดไว้เป็นค่าเริ่มต้น:** `EXPERIMENT_GEN_BATCH=10` ให้เจน 10 ข้อต่อ call แทน 5 (ระดับ 2–3 ยังจำกัดที่ 3) run log บันทึก `gen_batch_size` จึงใช้ `python -m src.pipeline call-report --group-by gen_batch_size` และ `failure-report` เทียบ `fail_json_invalid` และอัตราตกของ 10 กับ 5 ได้ ผลจำลองด้วย LLM ปลอม (ข้อสอบ 30 ข้อ 200 ชุดต่อแถว) repair แบบ batch ลด call ต่อข้อสอบจาก 20.1 เหลือ 17.5 เมื่อข้อตก 20% (13.9 → 13.1 ที่ 10%, 26.0 → 21.9 ที่ 30%) ยังไม่ได้วัดกับ API จริง

> **แก้ 2026-12-19 (หลังแผน B): audit ตีตกผิด** ผู้ใช้เจอข้อสอบ 30 ข้อหยุดกลางทางด้วย "Logic audit rejected" สาเหตุ: ตั้งแต่แผน B ข้อที่มี seed ทุกข้อต้องผ่าน audit และ auditor รุ่นเล็กบางครั้งนับผิด (เคสที่แจ้ง: |x+3|+|x−1| ≤ 6 มีจำนวนเต็ม 7 ตัวคือ −4…2 แต่ auditor ตอบ 6) รอบที่ลองใหม่ยังใช้ seed เดิม auditor จึงผิดซ้ำจนข้อนั้นยอมแพ้ และข้อเดียวที่ตกทำให้ทั้งชุดหยุด ตอนนี้: (1) ให้ auditor คิดได้ 512 token (`AUDIT_THINKING_BUDGET` เป็น token ไม่ใช่จำนวน request) (2) ถ้าคำตอบที่ auditor แก้เองไม่ตรงกับคำตอบแน่นอนของ seed จะเรียกตรวจรอบสอง **1 ครั้ง** โดยแสดงคำตอบอ้างอิงและให้แก้ใหม่อย่างละเอียด ข้อนั้นผ่านเฉพาะเมื่อรอบสองได้คำตอบตรงกับ seed และยืนยันว่าโจทย์ถามสิ่งนั้นจริง (`audit_dispute`, `audit_dispute_overruled` ตั้ง `AUDIT_DISPUTE=0` เพื่อปิด) ข้อที่ตกเพราะภาษาโดยที่คำตอบตรงกับ seed ยังตกเหมือนเดิม (3) ถ้าข้อหนึ่งยังตกทุกรอบรวม fallback จะใช้ข้อที่ผ่านแล้วจากคลัง ถ้าไม่มีจะตัดข้อนั้นออกแล้วเรียงเลขข้อใหม่ (`slot_from_pool_after_fail`, `slot_dropped`) ส่วนโควตาหมด ไม่มี key และการกดยกเลิกยังหยุดการรันเหมือนเดิม และโหมดข้อเดียวยังแสดง error จริง

### ผล backtest (ตัวอย่างน้อย)

ผลอยู่ในตารางภาษาอังกฤษด้านบน **สรุปตรงๆ:**

- ทักษะ 27–36 จาก 51 ออกทุกปี สุ่มเลือก 15 ทักษะก็ได้ Recall@15 ราว 0.6 อยู่แล้ว โมเดลเพิ่มมาราว 4 ทักษะจาก 15
- รันซ้ำได้ด้วย `python -m src.pipeline backtest --test-years 2566 2567 2568 2569`
- เทียบกับ baseline ที่แข็งขึ้นแล้ว: "ออกเหมือนปีที่แล้ว" แย่กว่าชัดเจน แต่ "นับความถี่ตรงๆ" ตามหลังโมเดลแค่ 0.010 Brier (โมเดลชนะครบ 4/4 ปี แต่ห่างน้อย) แปลว่าประโยชน์ส่วนใหญ่มาจากการนับข้อสอบเก่า ส่วนการถ่วงน้ำหนักช่วยเพิ่มได้เล็กน้อย
- พารามิเตอร์จูนบน 4 ปีเดียวกับที่ทดสอบ ตัวเลขจึงดีเกินจริง
- log-loss แย่กว่า uniform (1.03 vs 0.68) แปลว่าค่าความน่าจะเป็นเชื่อไม่ได้
- หลังเพิ่มโจทย์ติดป้ายเอง 206 ข้อ (2026-12-18): Recall@10 0.83 → 0.88, Brier 0.2036 → 0.2021, log-loss 1.114 → 1.025 แต่บทตรงกันลดจาก 26.5 เป็น 26.0 และ chapter MAE 0.44 → 0.50
- "บทตรงกัน 26.0/30" ส่วนใหญ่มาจากกติกาจำนวนข้อต่อสาระ baseline ที่ไม่รู้อะไรก็ได้ราว 25.5/30

ควรมองเป็น "ผังบทสำหรับฝึกที่ถ่วงน้ำหนักจากความถี่" ไม่ใช่การทำนาย ไฟล์ผลลัพธ์จึงเปลี่ยนชื่อเป็น `data/reports/topic_blueprint_<ปี>.*`

**ตัวค้นข้อสอบเก่า (`src/past_exam_lookup.py` เดิมชื่อ `src/rag_retriever.py`):** ค้นตามบท/ทักษะ/ความยาก แล้วใส่ตัวอย่างจริง 1–2 ข้อใน prompt เป็นแค่การค้นตาม metadata **ไม่ใช่ vector search** และมีตัวกันลอกโจทย์ (ความคล้าย ≥ 0.60)

### วิธีรัน

```bash
python -m pip install -r requirements.txt
cp .env.example .env
python -m src.server        # หรือ run_dashboard.bat
python -m pytest -q         # 343 tests
python -m src.pipeline diversity-report   # วัดความซ้ำของโจทย์แบบไม่ใช้ API
```

### แนวทางพัฒนาต่อ

เน้น **การวัดผล การตรวจคุณภาพ และการแยกบทบาท LLM** แผนเต็มพร้อมเกณฑ์ว่าเสร็จเมื่อไรอยู่ที่ [ROADMAP.md](ROADMAP.md)

1. **วัดคุณภาพโจทย์:** ชุดประเมิน 120 ข้อแบบคงที่ ให้คน 2–3 คนให้คะแนนแบบ blind โดยผสมข้อสอบจริงเป็นกลุ่มควบคุม รายงาน % เฉลยถูก % โจทย์ชัด พร้อมช่วงความเชื่อมั่น
2. **แยก LLM:** แยกบทบาท writer / solver อิสระ / auditor / labeler ตั้ง provider แยกได้ ให้ทุกการเรียก LLM ผ่าน `src/llm/` จุดเดียว และให้ส่วนที่ไม่ใช้ LLM รันได้โดยไม่มี API key
3. **วัดว่าด่านตรวจแต่ละด่านช่วยได้แค่ไหน:** แก้ audit ให้ fail-closed แล้ววัดว่าแต่ละด่านจับข้อผิดได้กี่ % และทิ้งข้อดีผิดไปกี่ %
4. **ทำให้ตัวเลขผังบทซื่อตรง:** baseline ที่แข็งขึ้น แยกการจูนออกจากการทดสอบ รายงานส่วนที่ดีกว่าการสุ่มพร้อม CI ตรวจป้ายทักษะที่ LLM ติด และ commit เฉพาะ metadata ให้รัน backtest ได้จาก clone เปล่า
5. **เทียบความยากกับนักเรียนจริง** แล้วค่อยเก็บกวาด (เหลือ UI เดียว, Docker sandbox)

### ทำข้อสอบบนเว็บ (ตั้งแต่ 2026-12-22 ไม่เรียก LLM)

- **หน้าแรก (`home_page.py`):** กด QUESTION / MINI-TEST / MOCK-TEST แล้วแถบเปิดให้เลือกระดับ 1–3 ในที่เดิม (QUESTION เลือกบทได้) วงคำตอบหนึ่งวงคือหนึ่งข้อ และถูกฝนทีละวงตามข้อที่ AI ทำเสร็จ ถ้ายังไม่ใส่คีย์ ชุดตัวอย่าง 15 ข้อจะขึ้นก่อน มีข้ออุ่นเครื่องจาก `data/sample_exam.json` รู้ผลทันที ชุดที่ทำค้างแสดงความคืบหน้า และคำทำนายสั้นๆ อ่านจากคำทำนายปี 2570 ที่ล็อกไว้ มีแค่ปุ่ม "สร้างข้อสอบ" ที่เรียก LLM
- **ห้องสอบ (`exam_page.py`, ส่วนคำนวณอยู่ใน `src/exam_session.py`):** ทำ MINI-TEST / MOCK-TEST บนเว็บได้ จับเวลา 45 / 90 นาทีหรือไม่จับเวลา ทีละข้อ ปักธงได้ มีตารางข้อ เซิร์ฟเวอร์เป็นคนคุมเวลาและส่งคำตอบให้เมื่อหมดเวลา
- **ผลคะแนน:** ปรนัยข้อละ 3 เติมคำตอบข้อละ 5 เหมือนข้อสอบจริง เรียงบทที่อ่อนก่อน ดูวิธีทำได้ ทำซ้ำเฉพาะข้อที่พลาดได้ และมีปุ่มฝึกบทที่อ่อนสุด 3 บท (ปุ่มนี้ใช้โควตา AI) คะแนนนี้ไม่ใช่คำทำนายคะแนน A-Level จริง เพราะยังไม่เคยวัดคุณภาพและความยากของโจทย์
- **ชุดตัวอย่าง (`data/sample_exam.json`):** 15 ข้อจาก 15 บท Claude แต่งใหม่ ทำได้โดยไม่ต้องมี API Key มีเทสต์คำนวณเฉลยทุกข้อซ้ำด้วยโค้ดแยก แต่ยังไม่มีคนตรวจภาษาโจทย์
- **บันทึก / เปิดไฟล์:** เก็บชุดข้อสอบพร้อมคำตอบเป็น `.json` ไว้ทำต่อ หรือส่งให้เพื่อนที่ไม่มีคีย์ ในไฟล์ไม่มี API Key หรือข้อมูลส่วนตัว ไฟล์ที่เปิดถือว่าไว้ใจไม่ได้ จึงตรวจทุกช่อง ไม่รับลิงก์และรูป และสร้างหน้าตัวอย่างใหม่จากข้อความที่ escape แล้ว
- **เลือกบท:** โหมด QUESTION เลือกบทที่จะฝึกได้ และข้อถัดไปจะอยู่ในบทเดิม
- **ข้อจำกัด:** ชุดข้อสอบอยู่ในแท็บเท่านั้น รีเฟรชหรือปิดแท็บแล้วหาย ถ้าไม่ได้บันทึกเป็นไฟล์

### การบันทึกผล

ทุกอย่างอยู่ในโฟลเดอร์ `results/` และดูได้ในหน้า **DASHBOARD** ของแอป (เข้าจากปุ่มแดชบอร์ดในหน้าแรก) มี 5 แท็บ:

- **ภาพรวม:** กระดาษคำตอบแบบฝนวงกลม เทียบข้อสอบจริง 5 ปีล่าสุดกับ 30 ข้อที่ทำนาย กดที่บทเพื่อดูรายละเอียด
- **ทำนาย:** ผลย้อนหลังรายปีเทียบกับวิธีง่ายๆ 3 แบบ และผลเทียบข้อสอบจริงเมื่อรัน `score-forecast` แล้ว
- **สร้างโจทย์:** ตัวเลขทุกตัวใน run log ได้การ์ดของตัวเอง, โจทย์หายไปที่ด่านไหน, คุณภาพจากคนตรวจ
- **เสียงผู้ใช้:** ดาวและรายงานโจทย์ผิด สีทั้งหน้าเปลี่ยนตามระดับที่เลือก
- **สมุดทดลอง:** แต่ละการทดลองพร้อมผลก่อนและหลัง

การอัปโหลด ดาวน์โหลด ฟอร์ม และตารางเต็มอยู่ใต้หัวข้อ "ไฟล์และตารางเต็ม" ท้ายแต่ละแท็บ พาดหัวทุกอันคำนวณจากข้อมูล และแท็บที่ยังไม่มีข้อมูลจะบอกตรงๆ โค้ดอยู่ที่ `src/dashboard_data.py` (ตัวเลข), `web/dashboard.js` กับ `web/dashboard.css` (หน้าตา) และ `dashboard_page.py` (Streamlit)

| บันทึกอะไร | ไฟล์ | ทำอย่างไร |
| :--- | :--- | :--- |
| **การสร้างโจทย์แต่ละรอบ** | `results/runs/<วันเวลา>_<run_id>.jsonl` | บันทึกเองอัตโนมัติทุกครั้งที่สร้างข้อสอบ: commit, เวอร์ชัน prompt, provider/model, จำนวนครั้งที่ไม่ผ่านแต่ละด่าน (`seed_first_reject_<ด่าน>`), audit ปฏิเสธ/เรียกไม่ได้, `llm_code_exec` (ต้องเป็น 0 ถ้าไม่เปิด flag), ข้อที่สลับโค้ด seed (`seed_code_swap` เฉพาะ log ก่อน 2026-12-18), จำนวนเรียก LLM, เวลาต่อข้อ, และรายข้อว่าผ่านทางไหนกี่รอบ **ไม่เก็บตัวโจทย์และ API key** |
| **คุณภาพโจทย์ (คนตรวจ)** | `eval/ratings/*.csv` → `results/quality_report.json` | `python -m src.pipeline eval-sheet --exam <exam.json> --n 30 --n-real 10` → ให้คนตรวจกรอกตาม [`eval/RUBRIC.md`](eval/RUBRIC.md) → `python -m src.pipeline eval-report` |
| **คำทำนายเทียบข้อสอบจริง** | `results/forecast_2570/` | ล็อกไว้แล้วใน `prediction_frozen.json` (มี SHA-256 และ commit) หลังสอบกรอก `actual.csv` แล้วรัน `python -m src.pipeline score-forecast --target-year 2570` |
| **จำนวนเรียก LLM ต่อรอบ** | `python -m src.pipeline call-report` | อ่าน `results/runs/*.jsonl` แล้วสรุปจำนวน call ต่อรอบแยกตาม model และหน้าที่ (generate / audit / repair), อัตราตกแต่ละด่านต่อ 100 ข้อที่ผ่าน, `seed_code_swap`, `audit_reject`, เวลาต่อชุด แยกตาม `prompt_version` (`--group-by`) และบันทึกเป็น JSON ได้ด้วย `--json` log ก่อน 2026-12-18 มีแค่ยอดรวม จะแสดงเป็นหน้าที่ `unknown` |
| **ข้อที่ตก (ทุกครั้ง)** | `results/failures/*.jsonl` | บันทึกเองอัตโนมัติทุกครั้งที่ข้อหนึ่งตก (ด่านโค้ด / audit / JSON / กันลอก) 1 record: `failure_id`, เวลาปัดเป็นชั่วโมง, mode, บท, หัวข้อย่อย, seed archetype, category (ชุดคงที่ `NUMBERS_CHANGED`, `KEY_MISMATCH`, `ASKED_WRONG_QUANTITY`, `DUPLICATE_CHOICES`, `LATEX_BROKEN`, `OFF_SYLLABUS`, `AMBIGUOUS_WORDING`, `COPY_TOO_CLOSE`, `JSON_INVALID`, `OTHER`), เหตุผลสั้นๆ, model, prompt_version, lessons_hash และโจทย์ที่ AI สร้าง 160 ตัวอักษรแรก (ไม่มีข้อมูลผู้ใช้) สรุปด้วย `python -m src.pipeline failure-report` เป็นตาราง category × หัวข้อย่อย × seed archetype × prompt_version, 10 จุดที่ตกบ่อยที่สุด และอัตราตกต่อ 100 ข้อ (แยกตาม prompt_version และ lessons_hash) รายงานโจทย์ผิดจากผู้ใช้นำมา**นับ**ได้เฉพาะ category และหัวข้อ ไม่คัดลอกข้อความ comment ลง failures หรือ lessons (ผู้ใช้ส่วนใหญ่ยังเป็นเด็ก) |
| **สมุดการทดลอง** | `results/experiments.csv` | ทุกครั้งที่แก้อะไร: `python -m src.pipeline log-experiment --change "..." --metric "..." --before ... --after ... --decision keep` |

- ถ้าเพิ่มตัวนับใหม่ในโค้ดด้วย `run_log.bump("ชื่อ")` หรือเพิ่มคอลัมน์ใหม่ใน `experiments.csv` ตัวเลขนั้นจะขึ้นใน dashboard เองโดยไม่ต้องแก้หน้า dashboard
- **Backtest:** `python -m src.pipeline backtest` ตอนนี้เทียบกับ baseline 3 แบบ (สุ่มเท่ากัน, ออกเหมือนปีที่แล้ว, นับความถี่ตรงๆ) ถ้าเครื่องไหนมี `data/parsed/` ให้รัน `python -m src.pipeline export-metadata` แล้ว commit `data/metadata/` เพื่อให้รัน backtest จาก clone เปล่าได้ (เก็บแค่ปี/บท/ทักษะ ไม่มีตัวโจทย์)
- บน Streamlit Cloud ไฟล์จะหายเมื่อแอปรีสตาร์ท ให้กดดาวน์โหลด run log จาก dashboard เก็บไว้ หรือรันวัดผลบนเครื่องตัวเอง
- **สำรองรีวิวดาวอัตโนมัติ (ไม่บังคับ):** ใส่ `RATINGS_GITHUB_TOKEN` ใน Streamlit secrets แล้วทุกรีวิวจะถูกต่อท้ายไฟล์ `user_ratings.jsonl` ในบรานช์ `data` (สร้างให้เอง) และโหลดกลับมาเองเมื่อแอปรีสตาร์ท ถ้าไม่ใส่ token ระบบทำงานเหมือนเดิม วิธีตั้งค่า:
  1. GitHub → Settings → Developer settings → Fine-grained tokens → Generate ให้สิทธิ์เฉพาะ repo นี้ (หรือ repo private แยก) สิทธิ์ **Contents: Read and write** อย่างเดียว
  2. Streamlit Cloud → แอป → Settings → Secrets ใส่ `RATINGS_GITHUB_TOKEN = "github_pat_..."` (ถ้าจะเก็บที่อื่นใส่ `RATINGS_GITHUB_REPO = "owner/name"` เพิ่ม)
  3. กด Reboot app แล้วดูที่ DASHBOARD → เสียงผู้ใช้ → "ดาวน์โหลดและนำเข้ารีวิว" จะขึ้นว่าสำรองอัตโนมัติเปิดอยู่หรือไม่
  - repo นี้เป็น public บรานช์ `data` (ดาว, ตัวอย่างโจทย์ 160 ตัวอักษร, คอมเมนต์) จึงเป็น public ด้วย ถ้าอยากเก็บเป็นส่วนตัวให้ตั้ง `RATINGS_GITHUB_REPO` เป็น repo private แยก ทุกรีวิวเป็น 1 commit ในบรานช์ `data` ไม่แตะ `main`
- **รายงานโจทย์ผิด:** ใต้ผลทุกแบบ (ข้อเดี่ยว, Mini-Test, Mock-Test) มีกล่อง "🚩 รายงานโจทย์ผิด" ให้เลือกข้อ เลือกประเภทปัญหา (เฉลยผิด, โจทย์กำกวม, ตัวเลือกผิด, วิธีทำผิด, นอกหลักสูตร/ระดับไม่ตรง, LaTeX เพี้ยน, อื่น ๆ) และพิมพ์รายละเอียดได้ไม่เกิน 500 ตัวอักษร ผู้ใช้ส่วนใหญ่เป็นผู้เยาว์ จึงออกแบบให้ไม่ระบุตัวตน:
  - เก็บ: โหมด, ข้อที่, บท, ทักษะย่อย, รูปแบบ, ต้นโจทย์ 160 ตัวอักษร, job id, โมเดล, ประเภทปัญหา, คอมเมนต์ ไม่เก็บ: ชื่อ อีเมล session id IP และ API key เวลาปัดเป็นรายชั่วโมง
  - ลบอีเมล เบอร์โทร เลขบัตรประชาชน ลิงก์ ไลน์/ไอจี และ @ชื่อผู้ใช้ ออกจากคอมเมนต์ก่อนบันทึก
  - ข้อความในฟอร์มอยู่แค่ใน session ของคนนั้น และฟอร์มเปลี่ยนเป็นช่องว่างใหม่ทุกครั้งที่ส่ง ส่งได้ 1 ครั้งต่อข้อต่อประเภทปัญหา และไม่เกิน 30 ครั้งต่อ session
  - DASHBOARD → เสียงผู้ใช้ → "รายงานโจทย์ผิดแบบละเอียด" แสดงจำนวนตามบทและประเภทให้ทุกคนดู ส่วนข้อความคอมเมนต์จะเห็นได้หลังใส่รหัส `DASHBOARD_ADMIN_PASSWORD` (ตั้งใน Streamlit Secrets ถ้าไม่ตั้งจะไม่แสดงคอมเมนต์ในแอปเลย) ปลดล็อกได้เฉพาะ browser session นั้น
  - สำรองด้วย token เดียวกับรีวิวดาว ไปที่ไฟล์ `problem_reports.jsonl` ในบรานช์ `data` คอมเมนต์จะถูกส่ง **เฉพาะ repo ที่ GitHub ยืนยันว่าเป็น private** ให้ตั้ง `REPORTS_GITHUB_REPO = "owner/private-repo"` (และให้ token เข้าถึง repo นั้น หรือตั้ง `REPORTS_GITHUB_TOKEN` แยก) ถ้าเป็น repo public จะสำรองรายงานโดยไม่มีคอมเมนต์ ไฟล์ `data/reports/problem_reports.jsonl` ถูก git-ignore
  - ใช้รายงานเพื่อหาว่าบทไหนมีปัญหา ห้ามคิดอัตราโจทย์ผิดก่อน/หลังจากรายงาน เพราะคนที่กดรายงานเลือกตัวเอง ตัวเลขคุณภาพต้องมาจากการให้คะแนนแบบ blind ใน `eval/`

### บันทึกการเปลี่ยนแปลง

| วันที่ | เปลี่ยนอะไร |
| :--- | :--- |
| 2026-12-22 | หน้าแรกใหม่ (`home_page.py`): เลือกระดับในแถบโหมดได้เลย ไม่ต้องไปอีกหน้า, วงคำตอบบอกจำนวนข้อและความคืบหน้าตอนสร้าง, ข้ออุ่นเครื่อง, รวมโมเดลกับโควตาที่เหลือไว้ปุ่มเดียว, คำแปลไทยใต้คำทักทายภาษาอื่น |
| 2026-12-22 | หน้า DASHBOARD โฉมใหม่: ภาพรวมแบบกระดาษคำตอบ, รวม 7 แท็บเหลือ 5, กว้างเต็มจอ, สีทั้งหน้าเปลี่ยนตามระดับ, ตัวชี้วัดทุกตัวได้การ์ดของตัวเอง, พาดหัวคำนวณจากข้อมูล วาดด้วย Streamlit component v2 โดยยังมีการอัปโหลด ดาวน์โหลด ฟอร์ม และตารางเดิมครบ แก้บั๊ก: จัดกลุ่ม run log ตามคอลัมน์ข้อความไม่ได้หรือขาดบางคอลัมน์เมื่อ log มี `llm_calls_by_model` และไฟล์อัปโหลดที่อ่านไม่ได้ไม่ทำให้หน้าพังอีก |
| 2026-12-22 | ห้องสอบบนเว็บพร้อมจับเวลาและผลคะแนน, ชุดตัวอย่างไม่ต้องใช้คีย์, บันทึก/เปิดไฟล์ชุดข้อสอบ, เลือกบทในโหมด QUESTION แก้บั๊ก: ตัวนับโควตา ข้อความสถานะ และการหน่วงหลัง 429 ใช้ร่วมกันทุกคนบนแอปสาธารณะ (ตอนนี้แยกตาม API Key), คำตอบข้อก่อนค้างในข้อใหม่, ข้อที่สร้างในนาทีเดียวกันใช้ดาวและรหัสรายงานร่วมกัน, ดาวและรายงานไม่บันทึกชื่อโมเดล, ชุด mini/mock หายเมื่อกลับหน้าหลัก, เพิ่มคีย์แล้วโมเดลที่เลือกเปลี่ยนเอง, เปลี่ยนรุ่น Claude ที่เลิกให้บริการและแก้รูปแบบคำขอ (ยังไม่ได้ทดสอบกับคีย์จริง), ผู้ให้บริการแบบเสียเงินแสดงว่า "ฟรีไม่จำกัด", เวลาแสดงเป็น UTC, เปลี่ยน `st.components.v1.html` ที่ Streamlit กำลังถอดออกเป็น `st.iframe` และตั้ง `streamlit>=1.62,<2` |
| 2026-12-19 | แก้: ตรวจรอบสองเมื่อ audit ไม่ตรงกับคำตอบ seed (`AUDIT_DISPUTE`), ให้ auditor คิดได้ 512 token (`AUDIT_THINKING_BUDGET`), ข้อที่ตกทุกรอบไม่ทำให้ทั้งชุดหยุด (ใช้ข้อจากคลังหรือตัดออกแล้วเรียงเลขใหม่) |
| 2026-12-18 | แผน B ขั้น 5: rate limiter ฝั่ง client แยกตาม (provider, รุ่น, key) ค่าเริ่มต้น 12 RPM (`LLM_RPM` และยังมี 429/cooldown เดิม), repair แบบ batch รวมข้อที่ตกในชุดย่อยเป็น call เดียวพร้อม category + เหตุผล (`BATCH_REPAIR`), audit ชุดที่เสร็จแล้วไปพร้อมกับการเจนชุดถัดไป (`PIPELINE_AUDIT`), flag ทดลอง `EXPERIMENT_GEN_BATCH=10` (ปิดเป็นค่าเริ่มต้น) และ run log บันทึก `gen_batch_size`, ตัวนับแยก category `fail_<category>` |
| 2026-12-18 | แผน B ขั้น 4: บทเรียนจากข้อที่ตก (`config/generation_lessons.json` คนดูแล, ไม่เกิน 3 ข้อต่อข้อ global ไม่เกิน 2, scope แคบก่อน, `lessons_hash` ใน run log และ failure record), คำสั่ง `lesson-candidates` เขียนไฟล์ร่าง (ไม่แก้ไฟล์ lessons, กติกาเลือกระดับการแก้, เช็ก keep/retire หลัง ≥ 100 ข้อ), decision log `docs/DECISIONS.md` |
| 2026-12-18 | แผน B ขั้น 3: บันทึก 1 record ต่อข้อที่ตกใน `results/failures/*.jsonl` (category ชุดคงที่ ไม่มีข้อมูลผู้ใช้ เวลาปัดเป็นชั่วโมง) และคำสั่ง `python -m src.pipeline failure-report` (category × หัวข้อย่อย × seed archetype × prompt_version, 10 อันดับ, อัตราตกต่อ 100 ข้อ, รายงานจากผู้ใช้นับแค่ category/หัวข้อ) |
| 2026-12-18 | แผน B ขั้น 2: audit ทุกข้อ (เลิกข้ามข้อที่มี seed) แบบ fail-closed, auditor คืน `computed_answer` + `issue` ถ้าไม่ตรงกับคำตอบ seed ถือว่าตก (`audit_mismatch`), `AUDIT_BATCH_SIZE` (ค่าเริ่มต้น 15) รวมข้ามชุดย่อย, JSON พังแบ่งครึ่งได้ 2 ชั้น, Gemini ใช้รุ่น free tier อีกรุ่นเป็นค่าเริ่มต้น (`gemini-3.1-flash-lite`) ถ้าใช้ไม่ได้กลับไปใช้รุ่นที่เจน (`audit_model_unavailable`), โหมดข้อเดียว audit 1 ข้อ, `PROMPT_VERSION` 2026-12-18.2 |
| 2026-12-18 | แผน B ขั้น 1 seed-first: ข้อที่มี seed ใช้คำตอบจากโค้ด seed เท่านั้นและไม่รันโค้ดของ LLM, เทียบเฉลยกับคำตอบ seed ด้วย SymPy equivalence, ปรนัยต้องมีตัวเลือกที่ถูก 1 ตัวพอดีและไม่มีตัวเลือกที่เท่ากันทางคณิตศาสตร์, `ask_keywords` ของ seed (ไม่บังคับ), prompt ข้อที่มี seed ไม่ขอ `sympy_code` แล้ว (`PROMPT_VERSION` 2026-12-18.1), ข้อที่ไม่มี seed ย้ายไปหัวข้อย่อยที่มี seed, `ALLOW_LLM_CODE=1` เปิดทางเดิมได้เฉพาะเครื่องตัวเอง (บน Streamlit Cloud เปิดไม่ได้), ตัวนับ `seed_first_pass` / `seed_first_reject_<ด่าน>` / `llm_code_exec`, เลิกใช้ `seed_code_swap` |
| 2026-12-18 | แผน B ขั้น 0 (ไม่เปลี่ยนพฤติกรรมระบบ): ทุก LLM call ถูกติดป้ายหน้าที่ (generate / audit / repair) และ model, run log มี `llm_calls_by_model`, เพิ่มคำสั่ง `python -m src.pipeline call-report` สรุปจำนวน call ต่อรอบ อัตราตกแต่ละด่าน และเวลาต่อชุด |
| 2026-12-18 | เพิ่มโจทย์จริงติดป้ายเอง 206 ข้อ (วิชาสามัญ 2561–2564, O-NET 2563–2565) ใน `data/metadata/extra/`, รวมน้ำหนักตามปีเป็น `year_weight()` เดียวทุก tier (ปีใหม่น้ำหนักมาก), น้ำหนักตามชนิดแหล่งใน Tier 3 (O-NET/ข้อสอบอื่น 0.5), `config/exam_sources.json` รายการแหล่งข้อสอบจริงที่จะเพิ่ม, `data/metadata/extra/` สำหรับข้อที่ติดป้ายเอง, แก้ชื่อแหล่งภาษาไทยเพี้ยนตอนโหลด, แอปสาธารณะใช้ metadata ข้อสอบเก่าในการจัดผังบทแล้ว |
| 2026-12-14 | ปรับ UI บน Streamlit: ไม่มีทางตันตอนยังไม่ใส่ API Key (ปุ่มเริ่มกดไม่ได้พร้อมคำอธิบาย และมีปุ่มย้อนกลับหลัง error), แถบบนและกล่องโควตากระชับบนมือถือ, ดาวให้คะแนนอยู่แถวเดียวบนมือถือ, ผลตรวจคำตอบขึ้นใต้ตัวเลือกทันที, ตัวเลือกคำตอบเป็นแถวใหญ่กดง่าย, เลือกระดับเป็นปุ่ม 3 ปุ่มเห็นครบ, เตือนรูปแบบ API Key ผิดโดยไม่เรียก API, ข้อความชัดขึ้น (ปี 2570 กับรหัสวิชา 61, เลิกเขียน "SymPy-Verified 100%"), Dashboard มีหน้าว่างพร้อมปุ่มไปสร้างข้อสอบ ส่วนคำทักทายหลายภาษายังคงไว้เป็นซิกเนเจอร์ |
| 2026-12-13 | ลดโจทย์ซ้ำ: ขยายช่วงตัวเลขและคำถามแบบอื่นใน seed, seed ใหม่ 18 แบบ (59 → 77), จำ seed ข้ามรอบ (`SEED_MEMORY`), สุ่มหัวข้อย่อยตามน้ำหนักในชุด 30 ข้อ (`MOCK_SAMPLE_SUBSKILLS`), บริบท 20 แบบ + สำนวน 6 แบบหมุนในชุด, ไม่ใส่คำใบ้โครงโจทย์ในข้อที่มี seed, คำสั่ง `diversity-report` (ซ้ำกับชุดก่อนหน้า 89.3% → 23.9%) |
| 2026-12-12 | ผูก seed กับหัวข้อย่อย: seed 59 แบบ (ใหม่ 27 แบบ เดิม 32 แบบ) ระบุหัวข้อย่อยที่ใช้ได้ ข้อสอบได้เฉพาะ seed ที่ตรงหัวข้อย่อย (ข้อเดอมัวร์ที่ถูกรายงานเคยได้ seed รากสังยุค) ครบทั้ง 51 หัวข้อย่อย มีคำสั่ง `seed-coverage` ตารางความครอบคลุมใน dashboard และ `gate_seed_archetype` ใน run log, seed เดิม 2 แบบเลิกปัดเศษคำตอบ |
| 2026-12-12 | บันทึกทุกครั้งที่สลับโค้ด seed (`seed_code_swap`, คอลัมน์รายข้อ `gate_seed_swap`) และบังคับให้ข้อนั้นผ่าน logic audit แบบ fail-closed, audit ไม่เห็นวิธีทำและต้องแก้โจทย์เองก่อน, ตั้ง `AUDIT_PROVIDER` / `AUDIT_MODEL` ได้ (ไม่บังคับ) |
| 2026-12-05 | กล่อง "รายงานโจทย์ผิด" ใต้ผลทุกแบบ: ไม่ระบุตัวตน ลบข้อมูลติดต่อออกจากคอมเมนต์ Dashboard แสดงแค่จำนวน คอมเมนต์ดูได้เมื่อใส่ `DASHBOARD_ADMIN_PASSWORD` สำรองขึ้น GitHub (คอมเมนต์ไปเฉพาะ repo private) |
| 2026-12-04 | สำรองรีวิวดาวอัตโนมัติไปบรานช์ `data` บน GitHub (ตั้ง `RATINGS_GITHUB_TOKEN`) และโหลดกลับเมื่อแอปเริ่ม |
| 2026-12-04 | ใบประเมิน pilot blind จริง: ชื่อบทและเฉลยปรนัยแสดงแบบเดียวกันทั้งโจทย์ AI และข้อสอบจริง (เดิมข้อสอบจริงแสดงชื่อบทภาษาอังกฤษ ทำให้รู้ว่าข้อไหนของจริง) และ `eval-sheet` เตือนถ้าได้โจทย์ AI หรือข้อสอบจริงน้อยกว่าที่ขอ |
| 2026-12-02 | รัน backtest ใหม่เทียบ 3 baseline, commit metadata ให้รัน backtest จาก clone เปล่าได้, เพิ่ม CI บน GitHub, แก้ README ที่ขัดกันเอง |
| 2026-12-02 | ระบบบันทึกผล (`results/`), หน้า DASHBOARD, ล็อกคำทำนายปี 2570, เครื่องมือให้คะแนนแบบ blind, audit แบบ fail-closed, จำกัดทรัพยากร SymPy worker, แสดงรายละเอียด error ในแอป |
| 2026-12-01 | API key แยกต่อผู้ใช้บนเว็บ, ปิด Ollama เป็นค่าเริ่มต้น |
| 2026-11-30 | ตัดคำอ้างที่เกินจริง, เปลี่ยนชื่อไฟล์ (ตารางด้านล่าง), เพิ่ม ROADMAP |

### ไฟล์ที่เปลี่ยนชื่อ (2026-11-30)

| เดิม | ใหม่ | เหตุผล |
| :--- | :--- | :--- |
| `src/model.py` | `src/frequency_forecaster.py` | เป็นการนับความถี่ถ่วงน้ำหนัก ไม่ใช่โมเดลที่เทรน |
| `src/rag_retriever.py` | `src/past_exam_lookup.py` | ค้นตาม metadata ไม่ใช่ RAG แบบ vector |
| `data/reports/forecast_2570.*` | `data/reports/topic_blueprint_2570.*` | เป็นผังสำหรับฝึก ไม่ใช่การทำนายที่พิสูจน์แล้ว |
| `PROJECT_MEMORY.md` | `docs/DEV_NOTES.md` | ตัดคำว่า "Release-Ready" / "Trained" ที่เกินจริงออก |
