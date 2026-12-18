# Decision log

Short records of design decisions that are easy to undo by accident. Newest first.

## 2026-12-18 — Lessons come from failed drafts only, never from passed ones (plan B step 4)

**Decision.** `config/generation_lessons.json` holds short rules ("ห้าม…" / "ต้อง…") learned from
drafts that were **rejected** (see `results/failures/`). Questions that passed are never pasted into a
prompt as examples.

**Why.**
1. *Repetition.* A passed question used as an example pulls the next questions toward the same
   wording, numbers and structure. The diversity work of 2026-12-13 cut "same shape as the previous
   exam" from 89.3 % to 23.9 %; feeding passed items back would undo it.
2. *Hidden errors get amplified.* "Passed" only means it got through our gates. A passed item with an
   error the gates cannot see (ambiguous wording, the wrong quantity asked) would be copied into many
   later questions. A rule from a failure names the error instead of copying it.
3. *Prompt length and quota.* A rule is one line; an example is a whole question. At most 3 lessons per
   slot (≤ 2 global) keeps the prompt short, and lessons that do not lower their target category after
   ≥ 100 items are retired.

**Order of fixes** (also in README): a category that code can check gets a code gate; failures
concentrated on one seed get a seed fix plus a regression test; only what code cannot check (e.g.
ambiguous wording) becomes a prompt lesson.

## 2026-12-18 — Seed-first answers, LLM code not executed (plan B step 1)

The answer of a seeded slot comes from our own seed code; the LLM only writes wording, choices and a key,
which is compared with the seed answer by SymPy equivalence. Running LLM-written code is possible only for
unseeded slots with `ALLOW_LLM_CODE=1` on a local machine, never on Streamlit Community Cloud. Reason: the
same model writing the question and the code that checks it shared its own misreadings, and `exec()` of
model output was the largest remaining security risk on the public app.

## 2026-12-18 — Every item audited, by a different Gemini model, 15 per call (plan B step 2)

Free-tier limits are per project and per model (~500 RPD / 15 RPM), so auditing with a second Flash-Lite
model spends a different quota; batching 15 per call keeps a 30-question test at 2 audit calls.
