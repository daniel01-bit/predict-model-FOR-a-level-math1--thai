"""Cross-run memory of which SymPy seed archetypes and number sets were used recently.

Before this, archetypes were only rotated inside one exam, so two exams in a row could get the same question
shape with the same numbers. This keeps a small least-recently-used record (no LLM calls): the seed picker
prefers the archetype used longest ago for the slot's sub-skill, then a number set it has not used yet.

Stored in ``data/reports/seed_usage.json`` (gitignored; override with ``SEED_MEMORY_PATH``, disable with
``SEED_MEMORY=0``). On Streamlit Cloud the file lives as long as the container, and the in-process copy
lasts for the life of the app process, so it helps most within one deployment.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import threading
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MEMORY_PATH = PROJECT_ROOT / "data" / "reports" / "seed_usage.json"


def params_fingerprint(archetype_id: str, params_description_th: str) -> str:
    """Fingerprint of one archetype + number set (ignores the trailing answer hint)."""
    premise = re.split(r"\(คำตอบแน่นอน|\(ใช้ตัวเลือก", params_description_th or "")[0]
    return hashlib.sha1(f"{archetype_id}|{premise.strip()}".encode("utf-8")).hexdigest()[:16]


class SeedUsageMemory:
    """Thread-safe LRU-style counters: key -> tick of last use (0 = never used)."""

    def __init__(self, path: Path | None = None, max_params: int = 4000) -> None:
        env_path = os.environ.get("SEED_MEMORY_PATH", "").strip()
        self.path = path or (Path(env_path) if env_path else DEFAULT_MEMORY_PATH)
        self.max_params = max_params
        self._lock = threading.Lock()
        self._tick = 0
        self._archetypes: dict[str, int] = {}
        self._params: dict[str, int] = {}
        self._loaded = False

    @staticmethod
    def enabled() -> bool:
        return os.environ.get("SEED_MEMORY", "1").strip().lower() not in ("0", "false", "no")

    def _load_unlocked(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self._tick = int(data.get("tick", 0))
            self._archetypes = {str(k): int(v) for k, v in (data.get("archetypes") or {}).items()}
            self._params = {str(k): int(v) for k, v in (data.get("params") or {}).items()}
        except Exception:
            pass

    def _save_unlocked(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps({"tick": self._tick, "archetypes": self._archetypes, "params": self._params}),
                encoding="utf-8",
            )
            tmp.replace(self.path)
        except Exception:
            pass  # memory is best-effort; never break generation over it

    def archetype_last_used(self, archetype_id: str) -> int:
        with self._lock:
            self._load_unlocked()
            return self._archetypes.get(archetype_id, 0)

    def params_last_used(self, fingerprint: str) -> int:
        with self._lock:
            self._load_unlocked()
            return self._params.get(fingerprint, 0)

    def pick_archetype(self, candidates: list, rng: random.Random):
        """Least recently used archetype among ``candidates`` (objects with ``archetype_id``); ties at random."""
        with self._lock:
            self._load_unlocked()
            oldest = min(self._archetypes.get(c.archetype_id, 0) for c in candidates)
            pool = [c for c in candidates if self._archetypes.get(c.archetype_id, 0) == oldest]
        return rng.choice(pool)

    def record(self, archetype_id: str, params_description_th: str) -> None:
        with self._lock:
            self._load_unlocked()
            self._tick += 1
            self._archetypes[archetype_id] = self._tick
            self._params[params_fingerprint(archetype_id, params_description_th)] = self._tick
            if len(self._params) > self.max_params:
                keep = sorted(self._params.items(), key=lambda kv: kv[1])[-self.max_params // 2 :]
                self._params = dict(keep)
            self._save_unlocked()

    def stats(self) -> dict[str, int]:
        with self._lock:
            self._load_unlocked()
            return {"uses": self._tick, "archetypes_seen": len(self._archetypes), "param_sets_seen": len(self._params)}


GLOBAL_SEED_MEMORY = SeedUsageMemory()
