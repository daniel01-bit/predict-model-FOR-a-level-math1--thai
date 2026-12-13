"""Offline question-diversity measurement (no LLM calls).

Simulates N consecutive 30-question mock tests using only the slot planner and the SymPy seed picker, and
reports how often consecutive exams repeat the same question shape (archetype) or the exact same numbers.
The LLM only rewrites a seed into Thai, so seed repetition is a good proxy for "the questions feel the same".
"""

from __future__ import annotations

import random
import tempfile
from pathlib import Path

from src.generator import _pick_seed_inner, build_slots_for_mode
from src.seed_memory import SeedUsageMemory, params_fingerprint
from src.sympy_seeds import ARCHETYPES


def _simulate(subskill_probs: dict[str, float], n_exams: int, sample_subskills: bool, use_memory: bool, seed: int) -> dict:
    import src.seed_memory as sm

    rng = random.Random(seed)
    random_state = random.getstate()
    random.seed(seed)  # seed generators that use the module-level RNG
    old_global = sm.GLOBAL_SEED_MEMORY
    with tempfile.TemporaryDirectory() as tmp:
        sm.GLOBAL_SEED_MEMORY = SeedUsageMemory(path=Path(tmp) / "seed_usage.json")
        import os

        old_env = os.environ.get("SEED_MEMORY")
        os.environ["SEED_MEMORY"] = "1" if use_memory else "0"
        try:
            exams: list[list[tuple[str, str, str]]] = []
            for _ in range(n_exams):
                slots = build_slots_for_mode(
                    "mock_test", subskill_probs, seed=rng.randint(0, 10**9), sample_subskills=sample_subskills
                )
                used: set[str] = set()
                items = []
                for slot in slots:
                    s = _pick_seed_inner(slot.chapter_id, slot.question_format, 1, used, slot.sub_skill_id)
                    if s is None:
                        continue
                    base_desc = s.params_description_th
                    items.append((slot.sub_skill_id, s.archetype_id, params_fingerprint(s.archetype_id, base_desc)))
                exams.append(items)
        finally:
            sm.GLOBAL_SEED_MEMORY = old_global
            if old_env is None:
                os.environ.pop("SEED_MEMORY", None)
            else:
                os.environ["SEED_MEMORY"] = old_env
            random.setstate(random_state)

    shape_repeat, number_repeat, pairs = 0.0, 0.0, 0
    for prev, cur in zip(exams, exams[1:]):
        prev_shapes = {(sk, a) for sk, a, _ in prev}
        prev_nums = {fp for _, _, fp in prev}
        if cur:
            shape_repeat += sum(1 for sk, a, _ in cur if (sk, a) in prev_shapes) / len(cur)
            number_repeat += sum(1 for _, _, fp in cur if fp in prev_nums) / len(cur)
            pairs += 1
    all_items = [it for ex in exams for it in ex]
    return {
        "exams": n_exams,
        "seeded_items": len(all_items),
        "distinct_sub_skills": len({sk for sk, _, _ in all_items}),
        "distinct_archetypes": len({a for _, a, _ in all_items}),
        "distinct_number_sets": len({fp for _, _, fp in all_items}),
        "same_shape_as_previous_exam_pct": round(100 * shape_repeat / max(pairs, 1), 1),
        "same_numbers_as_previous_exam_pct": round(100 * number_repeat / max(pairs, 1), 1),
    }


def diversity_report(subskill_probs: dict[str, float], n_exams: int = 10, seed: int = 2570) -> dict[str, dict]:
    """Compare the old behaviour (fixed sub-skills, no cross-run memory) with the current defaults."""
    return {
        "fixed_subskills_no_memory": _simulate(subskill_probs, n_exams, sample_subskills=False, use_memory=False, seed=seed),
        "current_default": _simulate(subskill_probs, n_exams, sample_subskills=True, use_memory=True, seed=seed),
        "archetypes_total": {"n": len(ARCHETYPES)},
    }
