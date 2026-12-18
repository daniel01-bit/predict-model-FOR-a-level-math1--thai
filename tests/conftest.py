"""Keep test runs from writing the real cross-run seed memory (data/reports/seed_usage.json)."""

import os
import tempfile

os.environ.setdefault("SEED_MEMORY_PATH", os.path.join(tempfile.mkdtemp(prefix="seedmem_"), "seed_usage.json"))
# Failure records from tests go to a temp folder, never to results/failures/.
os.environ.setdefault("FAILURES_DIR", tempfile.mkdtemp(prefix="failures_"))
# The client-side rate limiter (src/rate_limiter.py) is tested on its own with a fake clock; other tests
# must not sleep for it.
os.environ.setdefault("LLM_RPM", "0")
