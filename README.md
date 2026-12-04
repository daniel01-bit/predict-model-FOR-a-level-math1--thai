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
| Size | ~11,700 lines of Python (including tests) |
| Tests | 69 `pytest` tests, run by GitHub Actions on every push — schema, verifier rules, sandbox limits, retriever, PDF/server, result logging, dashboard; no test measures question quality |
| Question quality | **Not measured yet.** The rating tools are ready (`eval/RUBRIC.md`, `eval-sheet`, `eval-report`), but no human ratings have been collected, so no figure exists for how many generated questions are correct, clear, or on-level |
| Quality pilot | **Planned, not rated yet.** First step: 20 generated questions (+5 real past-exam questions mixed in blind) rated by the author alone ([ROADMAP.md](ROADMAP.md), Phase 1 step 0). Any figure from it will be labeled **"pilot, 1 rater, n=20, 95% CI"**: the CI is wide and one rater gives no Cohen's κ. The 120-item, 2–3-rater study remains the goal. Star ratings from the public Streamlit site are not used as quality evidence |
| Demo | Streamlit Community Cloud (link above); needs your own LLM API key |
| Topic-weighting evidence | **Weak.** Only 4 test years (2566–2569), hyperparameters tuned on those same years, and only a small Brier gain over a plain unweighted count. See the backtest section |
| Data | Past-exam question text is **not committed** (copyright). `data/metadata/exam_metadata.jsonl` holds year / chapter / sub-skill labels only for the 892 parsed questions (150 A-Level/Saman + 742 older), which is enough to re-run `python -m src.pipeline backtest --test-years 2566 2567 2568 2569` from a fresh clone |

### Why

General LLMs often write math questions with contradictory premises, wrong answer keys, topics outside the IPST 2560 curriculum, or broken LaTeX. The idea here is: **let the LLM write, but let deterministic SymPy code decide whether the answer is correct.**

### How It Works

```mermaid
flowchart LR
    A["Past exam PDFs"] --> B["LLM PDF extraction -> JSONL<br/>(tagged to 51 sub-skills)"]
    B --> D["Weighted frequency count<br/>(no LLM)"]
    D --> E["30-slot blueprint<br/>(25 MCQ + 5 numeric)"]
    E --> F["SymPy seeds pick numbers"]
    F --> G["LLM writes Thai question + SymPy code"]
    G --> H{"SymPy worker + rule checks"}
    H -- "fail: feedback" --> G
    H -- "pass" --> I["Web quiz / A4 PDF"]
```

- **Frequency forecaster (`src/frequency_forecaster.py`, was `src/model.py`):** weighted sub-skill counts from recent A-Level exams, the curriculum list, and older exams with time decay. No machine-learning training and no LLM.
- **Verifier (`src/verifier.py`):** runs LLM-written SymPy code in a separate long-lived subprocess with a restricted builtins/module whitelist and timeouts; rejects empty/ambiguous/non-real answers, out-of-range numeric answers, duplicate choices, and common LaTeX corruption.
- **Generator (`src/generator.py`):** for many sub-skills, numbers are chosen by SymPy first and the LLM only writes the wording; failed items get one repair attempt, then the slot may fall back to another sub-skill in the same strand. Items that pass SymPy on the first try skip the extra LLM logic audit to save quota.
- **Past-exam lookup (`src/past_exam_lookup.py`, was `src/rag_retriever.py`):** an in-memory index of the parsed past questions, looked up by chapter / sub-skill / difficulty, that feeds 1–2 real examples into the prompt as style references. It is **metadata lookup, not embedding/vector search**. An anti-copy check (`difflib` similarity ≥ 0.60 after masking numbers) rejects questions that copy a reference too closely.
- **Deduplication (`src/dedup.py`):** Thai character 5-gram Jaccard + SHA-1 to block near-identical questions.
- **LLM router (`src/llm_router.py`):** Gemini / OpenAI / Anthropic / OpenRouter / Ollama with retry, cooldown on 429/503, and quota counters.
- **Output:** FastAPI web UI or Streamlit app; A4 PDF via headless Chromium + KaTeX.

> **What "SymPy-checked" means:** the answer key matches what the LLM's own SymPy code computes, and the checks above pass. The same LLM writes both the question and the code, so if it misreads its own question, the code is wrong in the same way and still passes. It does **not** guarantee the Thai wording is unambiguous or that the difficulty matches the real exam. The LLM logic audit **fails closed** (since 2026-12-02): if the audit call errors, the item is rejected (`AUDIT_FAIL_OPEN=1` restores the old behaviour). Items whose numbers come from a pre-verified SymPy seed and pass on the first try still skip the audit.

### Walk-Forward Backtest (small sample)

Train on years before the test year, test on 2566–2569 (4 folds, 51 sub-skills). Mean over folds:

| Model | Recall@10 | Recall@15 | Brier ↓ | Log-loss ↓ | Chapter MAE ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| *Baseline:* `naive_uniform` (equal probabilities) | 0.75 | 0.60 | 0.241 | **0.676** | 0.56 |
| *Baseline:* `last_year_repeat` (same skills as last paper) | 0.75 | 0.77 | 0.358 | 2.909 | 0.50 |
| *Baseline:* `raw_frequency_tier1` (unweighted counts of past A-Level papers) | 0.83 | 0.80 | 0.212 | 1.055 | 0.47 |
| `model_a_tier1` | 0.80 | 0.83 | 0.240 | 1.489 | 0.53 |
| `model_b_tier1_tier2` | 0.80 | 0.83 | 0.222 | 1.073 | 0.50 |
| `model_c_full_3tier` (used by the app) | 0.83 | **0.85** | **0.204** | 1.114 | **0.44** |

`model_c_full_3tier` vs the strongest baseline (`raw_frequency_tier1`): Brier better by 0.009 on average, better in 4 of 4 folds. Reproduce with `python -m src.pipeline backtest --test-years 2566 2567 2568 2569` (writes `data/reports/ablation_backtest.json`, including per-fold `vs_baselines`).

**How to read this honestly:**

- **Base rate:** 27–36 of the 51 sub-skills appear every year, so picking 15 at random already gives Recall@15 of about 0.6. The model adds roughly 4 correct sub-skills out of 15.
- **Against stronger baselines the gain is small:** "same as last year" is clearly worse, but a plain unweighted count of past A-Level papers comes within 0.009 Brier of the full model. Most of the value comes from counting past papers at all; the time decay and extra tiers add a little on top.
- **Tuned on the test years:** the hyperparameters in `ModelHyperparams` were chosen using the same 4 test years, so these numbers are optimistic.
- **Log-loss is worse than uniform** (1.11 vs 0.68): the probabilities are not well calibrated.
- **Chapter hits are mostly constraints:** the official per-strand limits and the one-slot-per-chapter rule already give the uniform baseline about 25.5/30 (the model gets 26.5).
- **4 test exams, no confidence interval.**

Treat the output as a reasonable practice blueprint built from past frequencies, not a prediction. Output files are named `data/reports/topic_blueprint_<year>.*` (previously `forecast_<year>.*`).

### Quickstart

```bash
python -m pip install -r requirements.txt
cp .env.example .env        # add GEMINI_API_KEY or another provider key
python -m src.server        # http://127.0.0.1:8000  (or run_dashboard.bat)
streamlit run streamlit_app.py
python -m pytest -q         # 69 tests
```

### Security Note

The SymPy subprocess sandbox is fine for local use but is **not** safe for untrusted multi-user hosting; Python `exec()` restrictions can be escaped. For public deployment, run the worker in a container with no network, read-only filesystem, and CPU/memory limits.

Public Streamlit app hardening (2026-12-01):

- **API keys are per browser session.** Keys typed into the Streamlit app are kept in `st.session_state` and passed to the router through `scoped_api_keys()`; they are never written to the process-wide `RUNTIME_API_KEYS`, so other visitors cannot use them. (`RUNTIME_API_KEYS` remains only for the single-user local FastAPI server.)
- **Ollama is off by default** in the Streamlit app, and the app never accepts an Ollama URL from the browser, because the server would run SymPy code returned by that URL. To use Ollama on your own machine: `ENABLE_OLLAMA=1 streamlit run streamlit_app.py`, with `OLLAMA_BASE_URL` in `.env` if it is not on `localhost:11434`.
- Remaining risk: code written by a cloud LLM still runs in the `exec()` sandbox, so a prompt-injected model could try to escape it. The container isolation above is still needed for a fully trusted public deployment.
- **OS limits on the SymPy worker (2026-12-02, Linux/macOS):** 1 GB address space (`SYMPY_WORKER_MAX_MB`), 10 CPU-seconds per request (`SYMPY_WORKER_CPU_S`), no file writes, 64 open files, and code over 20,000 characters is rejected. These reduce the damage of an escape; they do not replace a container.
- **The LLM logic audit now fails closed:** if the auditor cannot be reached, the item is not accepted. `AUDIT_FAIL_OPEN=1` restores the old behaviour.

### Recording Results

Everything is written under `results/` and shown in the app's **DASHBOARD** page. Full Thai guide below.

| What | Where | How |
| :--- | :--- | :--- |
| Each generation run (model, prompt version, gates passed, repair rounds, LLM calls, time) | `results/runs/*.jsonl` | Automatic. Metadata only: no question text, no API keys |
| Human ratings of question quality | `eval/ratings/*.csv` → `results/quality_report.json` | `eval-sheet`, rate with `eval/RUBRIC.md`, then `eval-report` |
| Forecast vs the real exam | `results/forecast_2570/` | Frozen now (`prediction_frozen.json`); after the exam fill `actual.csv` and run `score-forecast` |
| What changed and whether it helped | `results/experiments.csv` | `python -m src.pipeline log-experiment --change ...` or the dashboard form |

Streamlit Cloud wipes its disk on restart: download the run logs from the dashboard, or run evaluations locally.

**Automatic backup of star ratings (optional).** Set `RATINGS_GITHUB_TOKEN` in the app's Streamlit secrets and every rating is also appended to `user_ratings.jsonl` on the `data` branch (created automatically); when the app restarts it pulls that file back. Without the token nothing changes. Setup:

1. GitHub → Settings → Developer settings → Fine-grained tokens → Generate. Repository access: only this repo (or a separate private repo). Permissions: **Contents: Read and write**. Nothing else.
2. Streamlit Cloud → the app → Settings → Secrets: `RATINGS_GITHUB_TOKEN = "github_pat_..."`. Optional: `RATINGS_GITHUB_REPO = "owner/name"`, `RATINGS_GITHUB_BRANCH`, `RATINGS_GITHUB_PATH`.
3. Reboot the app. The DASHBOARD → รีวิวข้อสอบ tab says whether backup is on.

This repo is public, so the `data` branch (stars, a 160-character question preview and any comment) is public too. To keep it private, point `RATINGS_GITHUB_REPO` at a private repo and give the token access to that repo only. Each rating is one commit on `data`; `main` is untouched.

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
| ขนาด | ~11,700 บรรทัด (รวมเทสต์) |
| เทสต์ | 69 tests ผ่านทั้งหมด และ GitHub Actions รันให้ทุกครั้งที่ push (schema, กฎตรวจคำตอบ, sandbox, retriever, PDF/server, การบันทึกผล, dashboard) ยังไม่มีเทสต์ที่วัดคุณภาพโจทย์ |
| คุณภาพโจทย์ | **ยังไม่เคยวัด** เครื่องมือให้คะแนนพร้อมแล้ว (`eval/RUBRIC.md`) แต่ยังไม่มีคนตรวจ จึงยังไม่รู้ว่าเฉลยถูกกี่ % โจทย์ชัดกี่ % |
| Pilot คุณภาพ | **วางแผนแล้ว ยังไม่ได้ให้คะแนน** ขั้นแรก: โจทย์ AI 20 ข้อ (+ข้อสอบจริง 5 ข้อผสมแบบ blind) ผู้จัดทำตรวจคนเดียว ([ROADMAP.md](ROADMAP.md)) ตัวเลขที่ได้ต้องติดป้าย **"pilot, 1 rater, n=20, 95% CI"** เสมอ เพราะช่วงความเชื่อมั่นกว้างและคนเดียวคำนวณ κ ไม่ได้ เป้าหมายจริงยังเป็นชุด 120 ข้อ ผู้ประเมิน 2–3 คน ดาวที่ผู้ใช้ให้บนเว็บ Streamlit สาธารณะไม่นับเป็นหลักฐานคุณภาพ |
| หลักฐานการจัดผังบท | **ยังอ่อน** ทดสอบได้ 4 ปี (2566–2569) จูนพารามิเตอร์บนปีเดียวกับที่ทดสอบ และชนะการ "นับความถี่ตรงๆ" แค่นิดเดียว |
| ข้อมูล | ตัวโจทย์ข้อสอบจริง **ไม่ได้อัปขึ้น repo** (ลิขสิทธิ์) แต่ `data/metadata/` เก็บปี/บท/ทักษะของ 892 ข้อไว้ จึงรัน backtest ซ้ำจาก clone เปล่าได้ |

### ระบบทำอะไร

> ระบบนี้**ไม่ได้เทรนหรือ fine-tune โมเดล** ส่วนจัดผังบท**ไม่ได้ใช้ LLM** และ**ทำนายตัวโจทย์จริงไม่ได้** ชื่อ repo ที่มีคำว่า "predict model" ให้อ่านว่า "ผังบทสำหรับฝึก"

1. ใช้ LLM แกะ PDF ข้อสอบเก่าเป็น JSON และติดป้าย 51 ทักษะย่อยตามหลักสูตร สสวท. 2560
2. ถ่วงน้ำหนักความถี่ของทักษะย่อย (ข้อสอบใหม่ให้น้ำหนักมาก ข้อสอบเก่าลดทอนตามเวลา) เพื่อจัดผังข้อสอบ 30 ข้อ (`src/frequency_forecaster.py`)
3. ให้ SymPy สุ่มตัวเลขก่อน แล้วให้ LLM เขียนโจทย์ภาษาไทย + โค้ด SymPy
4. รันโค้ด SymPy ในโปรเซสแยกเพื่อตรวจว่าเฉลยถูก + ตรวจกฎ (คำตอบว่าง/หลายค่า/จำนวนจินตภาพ/ตัวเลือกซ้ำ/LaTeX พัง) ถ้าไม่ผ่านให้ LLM แก้
5. ส่งออกเป็นแบบฝึกบนเว็บ หรือ PDF A4

> **"ตรวจด้วย SymPy" หมายถึง** เฉลยตรงกับที่โค้ด SymPy ของ LLM คำนวณได้และผ่านกฎข้างต้น LLM ตัวเดียวกันเขียนทั้งโจทย์และโค้ด ถ้ามันเข้าใจโจทย์ตัวเองผิด โค้ดก็ผิดตามและยังผ่าน **ไม่ได้รับประกัน** ว่าโจทย์ภาษาไทยไม่กำกวม หรือระดับความยากตรงข้อสอบจริง ส่วน logic audit เป็นแบบ **fail-closed** แล้ว (ถ้าเรียก audit ไม่สำเร็จ ข้อนั้นไม่ผ่าน)

### ผล backtest (ตัวอย่างน้อย)

ผลอยู่ในตารางภาษาอังกฤษด้านบน **สรุปตรงๆ:**

- ทักษะ 27–36 จาก 51 ออกทุกปี สุ่มเลือก 15 ทักษะก็ได้ Recall@15 ราว 0.6 อยู่แล้ว โมเดลเพิ่มมาราว 4 ทักษะจาก 15
- รันซ้ำได้ด้วย `python -m src.pipeline backtest --test-years 2566 2567 2568 2569`
- เทียบกับ baseline ที่แข็งขึ้นแล้ว: "ออกเหมือนปีที่แล้ว" แย่กว่าชัดเจน แต่ "นับความถี่ตรงๆ" ตามหลังโมเดลแค่ 0.009 Brier (โมเดลชนะครบ 4/4 ปี แต่ห่างน้อย) แปลว่าประโยชน์ส่วนใหญ่มาจากการนับข้อสอบเก่า ส่วนการถ่วงน้ำหนักช่วยเพิ่มได้เล็กน้อย
- พารามิเตอร์จูนบน 4 ปีเดียวกับที่ทดสอบ ตัวเลขจึงดีเกินจริง
- log-loss แย่กว่า uniform (1.11 vs 0.68) แปลว่าค่าความน่าจะเป็นเชื่อไม่ได้
- "บทตรงกัน 26.5/30" ส่วนใหญ่มาจากกติกาจำนวนข้อต่อสาระ baseline ที่ไม่รู้อะไรก็ได้ราว 25.5/30

ควรมองเป็น "ผังบทสำหรับฝึกที่ถ่วงน้ำหนักจากความถี่" ไม่ใช่การทำนาย ไฟล์ผลลัพธ์จึงเปลี่ยนชื่อเป็น `data/reports/topic_blueprint_<ปี>.*`

**ตัวค้นข้อสอบเก่า (`src/past_exam_lookup.py` เดิมชื่อ `src/rag_retriever.py`):** ค้นตามบท/ทักษะ/ความยาก แล้วใส่ตัวอย่างจริง 1–2 ข้อใน prompt เป็นแค่การค้นตาม metadata **ไม่ใช่ vector search** และมีตัวกันลอกโจทย์ (ความคล้าย ≥ 0.60)

### วิธีรัน

```bash
python -m pip install -r requirements.txt
cp .env.example .env
python -m src.server        # หรือ run_dashboard.bat
python -m pytest -q
```

### แนวทางพัฒนาต่อ

เน้น **การวัดผล การตรวจคุณภาพ และการแยกบทบาท LLM** แผนเต็มพร้อมเกณฑ์ว่าเสร็จเมื่อไรอยู่ที่ [ROADMAP.md](ROADMAP.md)

1. **วัดคุณภาพโจทย์:** ชุดประเมิน 120 ข้อแบบคงที่ ให้คน 2–3 คนให้คะแนนแบบ blind โดยผสมข้อสอบจริงเป็นกลุ่มควบคุม รายงาน % เฉลยถูก % โจทย์ชัด พร้อมช่วงความเชื่อมั่น
2. **แยก LLM:** แยกบทบาท writer / solver อิสระ / auditor / labeler ตั้ง provider แยกได้ ให้ทุกการเรียก LLM ผ่าน `src/llm/` จุดเดียว และให้ส่วนที่ไม่ใช้ LLM รันได้โดยไม่มี API key
3. **วัดว่าด่านตรวจแต่ละด่านช่วยได้แค่ไหน:** แก้ audit ให้ fail-closed แล้ววัดว่าแต่ละด่านจับข้อผิดได้กี่ % และทิ้งข้อดีผิดไปกี่ %
4. **ทำให้ตัวเลขผังบทซื่อตรง:** baseline ที่แข็งขึ้น แยกการจูนออกจากการทดสอบ รายงานส่วนที่ดีกว่าการสุ่มพร้อม CI ตรวจป้ายทักษะที่ LLM ติด และ commit เฉพาะ metadata ให้รัน backtest ได้จาก clone เปล่า
5. **เทียบความยากกับนักเรียนจริง** แล้วค่อยเก็บกวาด (เหลือ UI เดียว, Docker sandbox)

### การบันทึกผล

ทุกอย่างอยู่ในโฟลเดอร์ `results/` และดูได้ในหน้า **DASHBOARD** ของแอป (ปุ่มที่ 4 ในหน้าแรก)

| บันทึกอะไร | ไฟล์ | ทำอย่างไร |
| :--- | :--- | :--- |
| **การสร้างโจทย์แต่ละรอบ** | `results/runs/<วันเวลา>_<run_id>.jsonl` | บันทึกเองอัตโนมัติทุกครั้งที่สร้างข้อสอบ: commit, เวอร์ชัน prompt, provider/model, จำนวนครั้งที่ SymPy ไม่ผ่าน, audit ปฏิเสธ/เรียกไม่ได้, จำนวนเรียก LLM, เวลาต่อข้อ, และรายข้อว่าผ่านทางไหนกี่รอบ **ไม่เก็บตัวโจทย์และ API key** |
| **คุณภาพโจทย์ (คนตรวจ)** | `eval/ratings/*.csv` → `results/quality_report.json` | `python -m src.pipeline eval-sheet --exam <exam.json> --n 30 --n-real 10` → ให้คนตรวจกรอกตาม [`eval/RUBRIC.md`](eval/RUBRIC.md) → `python -m src.pipeline eval-report` |
| **คำทำนายเทียบข้อสอบจริง** | `results/forecast_2570/` | ล็อกไว้แล้วใน `prediction_frozen.json` (มี SHA-256 และ commit) หลังสอบกรอก `actual.csv` แล้วรัน `python -m src.pipeline score-forecast --target-year 2570` |
| **สมุดการทดลอง** | `results/experiments.csv` | ทุกครั้งที่แก้อะไร: `python -m src.pipeline log-experiment --change "..." --metric "..." --before ... --after ... --decision keep` |

- ถ้าเพิ่มตัวนับใหม่ในโค้ดด้วย `run_log.bump("ชื่อ")` หรือเพิ่มคอลัมน์ใหม่ใน `experiments.csv` ตัวเลขนั้นจะขึ้นใน dashboard เองโดยไม่ต้องแก้หน้า dashboard
- **Backtest:** `python -m src.pipeline backtest` ตอนนี้เทียบกับ baseline 3 แบบ (สุ่มเท่ากัน, ออกเหมือนปีที่แล้ว, นับความถี่ตรงๆ) ถ้าเครื่องไหนมี `data/parsed/` ให้รัน `python -m src.pipeline export-metadata` แล้ว commit `data/metadata/` เพื่อให้รัน backtest จาก clone เปล่าได้ (เก็บแค่ปี/บท/ทักษะ ไม่มีตัวโจทย์)
- บน Streamlit Cloud ไฟล์จะหายเมื่อแอปรีสตาร์ท ให้กดดาวน์โหลด run log จาก dashboard เก็บไว้ หรือรันวัดผลบนเครื่องตัวเอง
- **สำรองรีวิวดาวอัตโนมัติ (ไม่บังคับ):** ใส่ `RATINGS_GITHUB_TOKEN` ใน Streamlit secrets แล้วทุกรีวิวจะถูกต่อท้ายไฟล์ `user_ratings.jsonl` ในบรานช์ `data` (สร้างให้เอง) และโหลดกลับมาเองเมื่อแอปรีสตาร์ท ถ้าไม่ใส่ token ระบบทำงานเหมือนเดิม วิธีตั้งค่า:
  1. GitHub → Settings → Developer settings → Fine-grained tokens → Generate ให้สิทธิ์เฉพาะ repo นี้ (หรือ repo private แยก) สิทธิ์ **Contents: Read and write** อย่างเดียว
  2. Streamlit Cloud → แอป → Settings → Secrets ใส่ `RATINGS_GITHUB_TOKEN = "github_pat_..."` (ถ้าจะเก็บที่อื่นใส่ `RATINGS_GITHUB_REPO = "owner/name"` เพิ่ม)
  3. กด Reboot app แล้วดูที่ DASHBOARD → แท็บรีวิวข้อสอบ จะขึ้นว่าสำรองอัตโนมัติเปิดอยู่หรือไม่
  - repo นี้เป็น public บรานช์ `data` (ดาว, ตัวอย่างโจทย์ 160 ตัวอักษร, คอมเมนต์) จึงเป็น public ด้วย ถ้าอยากเก็บเป็นส่วนตัวให้ตั้ง `RATINGS_GITHUB_REPO` เป็น repo private แยก ทุกรีวิวเป็น 1 commit ในบรานช์ `data` ไม่แตะ `main`

### บันทึกการเปลี่ยนแปลง

| วันที่ | เปลี่ยนอะไร |
| :--- | :--- |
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
