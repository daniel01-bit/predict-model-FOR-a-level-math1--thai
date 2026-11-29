# Predict A-Level Math 1 — Exam Topic Forecast & SymPy-Checked Mock Exams

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://daniel01-bit-predict-model-for-a-level-mat-streamlit-app-sbut40.streamlit.app/)

<p align="center"><a href="#english">English</a> • <a href="#ภาษาไทย">ภาษาไทย</a></p>

> A personal project that (1) estimates which sub-skills are likely to appear in Thailand's **TCAS A-Level Applied Math 1 (code 61)** from past exams, and (2) uses an LLM to write mock questions whose answers are **checked by SymPy code** before they are shown or exported to an A4 PDF.

---

<a id="english"></a>
## English

### Current Status (read first)

| Area | Status |
| :--- | :--- |
| Authorship | Code written almost entirely by an AI coding assistant; the author defined the problem, the modeling approach, the verification rule, and the UX, and reviewed generated exams manually |
| Size | ~8,800 lines of Python |
| Tests | 37 `pytest` tests (all pass) — schema, verifier rules, retriever, PDF/server; no test measures question quality |
| Demo | Streamlit Community Cloud (link above); needs your own LLM API key |
| Forecast evidence | **Weak.** Only 4 test years (2566–2569). See the backtest section |
| Data | The 224 ingested past-exam questions are **not committed** (copyright); only reports, curriculum JSON, and 4 few-shot files are in the repo, so the backtest cannot be re-run from a fresh clone |

### Why

General LLMs often write math questions with contradictory premises, wrong answer keys, topics outside the IPST 2560 curriculum, or broken LaTeX. The idea here is: **let the LLM write, but let deterministic SymPy code decide whether the answer is correct.**

### How It Works

```mermaid
flowchart LR
    A["Past exam PDFs"] --> B["LLM PDF extraction -> JSONL<br/>(tagged to 51 sub-skills)"]
    B --> D["Weighted frequency forecaster"]
    D --> E["30-slot blueprint<br/>(25 MCQ + 5 numeric)"]
    E --> F["SymPy seeds pick numbers"]
    F --> G["LLM writes Thai question + SymPy code"]
    G --> H{"SymPy worker + rule checks"}
    H -- "fail: feedback" --> G
    H -- "pass" --> I["Web quiz / A4 PDF"]
```

- **Forecaster (`src/model.py`):** weighted sub-skill frequencies from recent A-Level exams, the curriculum list, and older exams with time decay.
- **Verifier (`src/verifier.py`):** runs LLM-written SymPy code in a separate long-lived subprocess with a restricted builtins/module whitelist and timeouts; rejects empty/ambiguous/non-real answers, out-of-range numeric answers, duplicate choices, and common LaTeX corruption.
- **Generator (`src/generator.py`):** for many sub-skills, numbers are chosen by SymPy first and the LLM only writes the wording; failed items get one repair attempt, then the slot may fall back to another sub-skill in the same strand. Items that pass SymPy on the first try skip the extra LLM logic audit to save quota.
- **Past-exam retriever (`src/rag_retriever.py`):** an in-memory index of the parsed past questions, looked up by chapter / sub-skill / difficulty, that feeds 1–2 real examples into the prompt as style references. It is **metadata lookup, not embedding/vector search**. An anti-copy check (`difflib` similarity ≥ 0.60 after masking numbers) rejects questions that copy a reference too closely.
- **Deduplication (`src/dedup.py`):** Thai character 5-gram Jaccard + SHA-1 to block near-identical questions.
- **LLM router (`src/llm_router.py`):** Gemini / OpenAI / Anthropic / OpenRouter / Ollama with retry, cooldown on 429/503, and quota counters.
- **Output:** FastAPI web UI or Streamlit app; A4 PDF via headless Chromium + KaTeX.

> **What "SymPy-checked" means:** the answer key matches what the LLM's SymPy code computes, and the checks above pass. It does **not** guarantee the Thai wording is unambiguous or that the difficulty matches the real exam — those are still reviewed by eye.

### Walk-Forward Backtest (small sample)

Train on years before the test year, test on 2566–2569 (4 folds, 51 sub-skills). Mean over folds:

| Model | Recall@10 | Recall@15 | Brier ↓ | Chapter MAE ↓ |
| :--- | :---: | :---: | :---: | :---: |
| `naive_uniform` | 0.75 | 0.60 | 0.241 | 1.00 |
| `model_a_tier1` | 0.80 | 0.83 | 0.240 | 0.63 |
| `model_b_tier1_tier2` | 0.80 | 0.83 | 0.222 | 0.66 |
| `model_c_full_3tier` | 0.83 | 0.85 | 0.204 | 0.47 |

**How to read this honestly:** `model_c` is best on every metric except log-loss, and it improved from 2 to 4 folds. But 4 test exams is still a small sample, and no confidence interval is reported yet. Treat the forecast as a reasonable weighting of past frequencies, not a proven predictor.

### Quickstart

```bash
python -m pip install -r requirements.txt
cp .env.example .env        # add GEMINI_API_KEY or another provider key
python -m src.server        # http://127.0.0.1:8000  (or run_dashboard.bat)
streamlit run streamlit_app.py
python -m pytest -q         # 37 tests
```

### Security Note

The SymPy subprocess sandbox is fine for local use but is **not** safe for untrusted multi-user hosting; Python `exec()` restrictions can be escaped. For public deployment, run the worker in a container with no network, read-only filesystem, and CPU/memory limits.

### Human vs. AI Roles

| Human (author) | AI coding assistant |
| :--- | :--- |
| Identified the problem, proposed the multi-source weighting and the no-leakage backtest rule, decided against fine-tuning (too few exams), required SymPy verification, chose FastAPI + headless PDF, directed the UI, generated and read full mock exams, and reported bugs | Wrote nearly all modules, the web UI, and tests; diagnosed and fixed bugs found during live runs |

### Roadmap

1. **Measure question quality:** have 2–3 people blind-rate a sample of generated questions (correct / clear / on-level) and publish the pass rate.
2. **Make results reproducible:** publish a small, shareable sample dataset (or synthetic questions) so `backtest` runs from a fresh clone.
3. **Stronger evaluation:** add leave-one-year-out over all available years and report a confidence interval instead of a 2-fold average.
4. **Measure claimed speedups:** benchmark the persistent SymPy worker vs. cold start and the quota saved by skipping audits, then put real numbers here.
5. **Docker sandbox** for the SymPy worker before any public multi-user use.

---

<a id="ภาษาไทย"></a>
## ภาษาไทย

### สถานะจริง (อ่านก่อน)

| ด้าน | สถานะ |
| :--- | :--- |
| ผู้เขียนโค้ด | AI coding assistant เขียนเกือบทั้งหมด ผู้จัดทำกำหนดโจทย์ วิธีสร้างโมเดล กติกาการตรวจ และ UX และตรวจข้อสอบที่สร้างด้วยตาตัวเอง |
| ขนาด | ~8,800 บรรทัด |
| เทสต์ | 37 tests ผ่านทั้งหมด (schema, กฎตรวจคำตอบ, retriever, PDF/server) ยังไม่มีเทสต์ที่วัดคุณภาพโจทย์ |
| หลักฐานการทำนาย | **ยังอ่อน** ทดสอบได้ 4 ปี (2566–2569) |
| ข้อมูล | ข้อสอบจริง 224 ข้อ **ไม่ได้อัปขึ้น repo** (ลิขสิทธิ์) จึงรัน backtest ใหม่จาก clone เปล่าไม่ได้ |

### ระบบทำอะไร

1. ใช้ LLM แกะ PDF ข้อสอบเก่าเป็น JSON และติดป้าย 51 ทักษะย่อยตามหลักสูตร สสวท. 2560
2. ถ่วงน้ำหนักความถี่ของทักษะย่อย (ข้อสอบใหม่ให้น้ำหนักมาก ข้อสอบเก่าลดทอนตามเวลา) เพื่อจัดผังข้อสอบ 30 ข้อ
3. ให้ SymPy สุ่มตัวเลขก่อน แล้วให้ LLM เขียนโจทย์ภาษาไทย + โค้ด SymPy
4. รันโค้ด SymPy ในโปรเซสแยกเพื่อตรวจว่าเฉลยถูก + ตรวจกฎ (คำตอบว่าง/หลายค่า/จำนวนจินตภาพ/ตัวเลือกซ้ำ/LaTeX พัง) ถ้าไม่ผ่านให้ LLM แก้
5. ส่งออกเป็นแบบฝึกบนเว็บ หรือ PDF A4

> **"ตรวจด้วย SymPy" หมายถึง** เฉลยตรงกับที่โค้ด SymPy คำนวณได้และผ่านกฎข้างต้น **ไม่ได้รับประกัน** ว่าโจทย์ภาษาไทยไม่กำกวม หรือระดับความยากตรงข้อสอบจริง

### ผล backtest (ตัวอย่างน้อย)

ผลอยู่ในตารางภาษาอังกฤษด้านบน **สรุปตรงๆ:** ขยายเป็น 4 ฉบับแล้ว `model_c` ดีที่สุดเกือบทุกตัวชี้วัด แต่ 4 ฉบับยังเป็นตัวอย่างน้อย และยังไม่มีช่วงความเชื่อมั่น ควรมองเป็น "การถ่วงน้ำหนักความถี่ที่สมเหตุสมผล" ไม่ใช่ตัวทำนายที่พิสูจน์แล้ว

**ตัวดึงข้อสอบเก่า (`src/rag_retriever.py`):** ค้นตามบท/ทักษะ/ความยาก แล้วใส่ตัวอย่างจริง 1–2 ข้อใน prompt เป็นแค่การค้นตาม metadata **ไม่ใช่ vector search** และมีตัวกันลอกโจทย์ (ความคล้าย ≥ 0.60)

### วิธีรัน

```bash
python -m pip install -r requirements.txt
cp .env.example .env
python -m src.server        # หรือ run_dashboard.bat
python -m pytest -q
```

### แนวทางพัฒนาต่อ

1. **วัดคุณภาพโจทย์:** ให้คน 2–3 คนประเมินโจทย์ที่สร้างแบบไม่รู้ที่มา (ถูก / ชัด / ระดับตรง) แล้วรายงานเปอร์เซ็นต์
2. **ทำให้รันซ้ำได้:** ใส่ dataset ตัวอย่างที่แชร์ได้ เพื่อให้ `backtest` รันจาก clone เปล่าได้
3. **ประเมินให้แน่นขึ้น:** leave-one-year-out ทุกปีที่มี พร้อมช่วงความเชื่อมั่น
4. **วัดตัวเลขที่อ้าง:** benchmark ความเร็ว SymPy worker และโควตาที่ประหยัดได้จริง
5. **Docker sandbox** ก่อนเปิดให้คนทั่วไปใช้
