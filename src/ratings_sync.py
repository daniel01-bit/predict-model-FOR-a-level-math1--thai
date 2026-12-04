"""Back up star ratings to a GitHub branch so they survive Streamlit Cloud restarts.

Streamlit Community Cloud wipes the app's disk on every restart, so
``data/reports/user_ratings.jsonl`` disappears. When ``RATINGS_GITHUB_TOKEN`` is set
(environment or Streamlit secrets), every new rating is appended to a JSONL file on a
separate branch through the GitHub Contents API, and on start-up the app pulls that file
back and merges it into the local one.

Settings (all optional except the token):

- ``RATINGS_GITHUB_TOKEN``  fine-grained token with Contents: Read and write on the repo
- ``RATINGS_GITHUB_REPO``   ``owner/name`` (default: this project's repo)
- ``RATINGS_GITHUB_BRANCH`` default ``data`` (created from the default branch if missing)
- ``RATINGS_GITHUB_PATH``   default ``user_ratings.jsonl``

Without a token every function here is a no-op, so local runs and tests are unaffected.
Network errors never reach the user: a failed push is logged and the local file keeps the row.
"""

from __future__ import annotations

import base64
import json
import os
import threading
from pathlib import Path

import requests

DEFAULT_REPO = "daniel01-bit/predict-model-FOR-a-level-math1--thai"
API = "https://api.github.com"
_PUSH_LOCK = threading.Lock()


def _settings() -> dict | None:
    token = (os.getenv("RATINGS_GITHUB_TOKEN") or "").strip()
    if not token:
        return None
    return {
        "token": token,
        "repo": (os.getenv("RATINGS_GITHUB_REPO") or DEFAULT_REPO).strip(),
        "branch": (os.getenv("RATINGS_GITHUB_BRANCH") or "data").strip(),
        "path": (os.getenv("RATINGS_GITHUB_PATH") or "user_ratings.jsonl").strip().lstrip("/"),
    }


def is_enabled() -> bool:
    return _settings() is not None


def _headers(cfg: dict) -> dict:
    return {
        "Authorization": f"Bearer {cfg['token']}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def _get_file(cfg: dict) -> tuple[str, str | None]:
    """Return (text, sha) of the backup file; ("", None) when it does not exist yet."""
    url = f"{API}/repos/{cfg['repo']}/contents/{cfg['path']}"
    r = requests.get(url, headers=_headers(cfg), params={"ref": cfg["branch"]}, timeout=15)
    if r.status_code == 404:
        return "", None
    r.raise_for_status()
    meta = r.json()
    sha = meta.get("sha")
    if meta.get("content"):
        text = base64.b64decode(meta["content"]).decode("utf-8")
    else:  # files over 1 MB come without inline content
        raw = requests.get(
            url,
            headers={**_headers(cfg), "Accept": "application/vnd.github.raw"},
            params={"ref": cfg["branch"]},
            timeout=30,
        )
        raw.raise_for_status()
        text = raw.content.decode("utf-8")
    return text, sha


def _ensure_branch(cfg: dict) -> None:
    h = _headers(cfg)
    r = requests.get(f"{API}/repos/{cfg['repo']}/git/ref/heads/{cfg['branch']}", headers=h, timeout=15)
    if r.status_code == 200:
        return
    repo = requests.get(f"{API}/repos/{cfg['repo']}", headers=h, timeout=15)
    repo.raise_for_status()
    base = repo.json()["default_branch"]
    head = requests.get(f"{API}/repos/{cfg['repo']}/git/ref/heads/{base}", headers=h, timeout=15)
    head.raise_for_status()
    created = requests.post(
        f"{API}/repos/{cfg['repo']}/git/refs",
        headers=h,
        json={"ref": f"refs/heads/{cfg['branch']}", "sha": head.json()["object"]["sha"]},
        timeout=15,
    )
    if created.status_code not in (201, 422):  # 422: another session created it first
        created.raise_for_status()


def push_rating(entry: dict, attempts: int = 4) -> bool:
    """Append one rating to the backup file. Returns True when it was stored on GitHub."""
    cfg = _settings()
    if cfg is None:
        return False
    line = json.dumps(entry, ensure_ascii=False)
    with _PUSH_LOCK:
        try:
            _ensure_branch(cfg)
            for _ in range(attempts):
                text, sha = _get_file(cfg)
                if entry.get("rating_id") and f'"rating_id": "{entry["rating_id"]}"' in text:
                    return True  # already stored
                if text and not text.endswith("\n"):
                    text += "\n"
                body = {
                    "message": f"ratings: add {entry.get('rating_id', '')}",
                    "content": base64.b64encode((text + line + "\n").encode("utf-8")).decode("ascii"),
                    "branch": cfg["branch"],
                }
                if sha:
                    body["sha"] = sha
                r = requests.put(
                    f"{API}/repos/{cfg['repo']}/contents/{cfg['path']}",
                    headers=_headers(cfg),
                    json=body,
                    timeout=20,
                )
                if r.status_code in (200, 201):
                    return True
                if r.status_code in (409, 422):  # sha changed underneath us: re-read and retry
                    continue
                r.raise_for_status()
        except Exception as exc:  # never break the app over a backup
            print(f"[ratings-sync] push failed: {exc}", flush=True)
    return False


def push_rating_async(entry: dict) -> None:
    if is_enabled():
        threading.Thread(target=push_rating, args=(dict(entry),), daemon=True).start()


def restore_into(ratings_path: Path) -> int:
    """Merge the GitHub backup into the local ratings file. Returns how many rows were added."""
    cfg = _settings()
    if cfg is None:
        return 0
    try:
        remote_text, _ = _get_file(cfg)
    except Exception as exc:
        print(f"[ratings-sync] restore failed: {exc}", flush=True)
        return 0
    local_text = ratings_path.read_text(encoding="utf-8") if ratings_path.exists() else ""
    local_ids = set()
    for ln in local_text.splitlines():
        try:
            local_ids.add(json.loads(ln).get("rating_id"))
        except Exception:
            continue
    new_lines = []
    for ln in remote_text.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            rid = json.loads(ln).get("rating_id")
        except Exception:
            continue
        if rid and rid not in local_ids:
            new_lines.append(ln)
            local_ids.add(rid)
    if not new_lines:
        return 0
    # Remote rows are older than anything written in this process, so put them first
    # (the dashboard keeps the latest row per job_id).
    ratings_path.parent.mkdir(parents=True, exist_ok=True)
    merged = "\n".join(new_lines) + "\n" + local_text
    ratings_path.write_text(merged, encoding="utf-8")
    return len(new_lines)
