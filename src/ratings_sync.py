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

Problem reports ("รายงานโจทย์ผิด", see ``src/problem_reports.py``) use the same mechanism with
their own settings, each falling back to the ratings one:

- ``REPORTS_GITHUB_TOKEN``  (falls back to ``RATINGS_GITHUB_TOKEN``)
- ``REPORTS_GITHUB_REPO``   (falls back to ``RATINGS_GITHUB_REPO``) — point this at a PRIVATE repo
- ``REPORTS_GITHUB_BRANCH`` (falls back to ``RATINGS_GITHUB_BRANCH``, then ``data``)
- ``REPORTS_GITHUB_PATH``   default ``problem_reports.jsonl``

Report comments are free text written by students (minors), so they are only pushed to a
repository that the GitHub API says is private. Pushing to a public repo keeps everything except
the comment, which then stays only on the app's local disk.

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
_PRIVATE_CACHE: dict[str, bool] = {}

RATINGS = "RATINGS"
REPORTS = "REPORTS"
_DEFAULT_PATHS = {RATINGS: "user_ratings.jsonl", REPORTS: "problem_reports.jsonl"}


def _env(kind: str, name: str) -> str:
    """REPORTS_* settings fall back to RATINGS_*; the remote path never does (different files)."""
    val = (os.getenv(f"{kind}_GITHUB_{name}") or "").strip()
    if not val and kind != RATINGS and name != "PATH":
        val = (os.getenv(f"{RATINGS}_GITHUB_{name}") or "").strip()
    return val


def _settings(kind: str = RATINGS) -> dict | None:
    token = _env(kind, "TOKEN")
    if not token:
        return None
    return {
        "token": token,
        "repo": _env(kind, "REPO") or DEFAULT_REPO,
        "branch": _env(kind, "BRANCH") or "data",
        "path": (_env(kind, "PATH") or _DEFAULT_PATHS[kind]).lstrip("/"),
    }


def is_enabled(kind: str = RATINGS) -> bool:
    return _settings(kind) is not None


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


def repo_is_private(cfg: dict) -> bool:
    """True only when GitHub confirms the target repo is private (unknown counts as public)."""
    if cfg["repo"] in _PRIVATE_CACHE:
        return _PRIVATE_CACHE[cfg["repo"]]
    try:
        r = requests.get(f"{API}/repos/{cfg['repo']}", headers=_headers(cfg), timeout=15)
        private = r.status_code == 200 and bool(r.json().get("private"))
    except Exception:
        return False  # do not cache a network failure
    _PRIVATE_CACHE[cfg["repo"]] = private
    return private


def push_line(entry: dict, kind: str = RATINGS, id_field: str = "rating_id", attempts: int = 4) -> bool:
    """Append one JSON row to the backup file for ``kind``. Returns True when it was stored on GitHub."""
    cfg = _settings(kind)
    if cfg is None:
        return False
    line = json.dumps(entry, ensure_ascii=False)
    row_id = str(entry.get(id_field) or "")
    with _PUSH_LOCK:
        try:
            _ensure_branch(cfg)
            for _ in range(attempts):
                text, sha = _get_file(cfg)
                if row_id and f'"{id_field}": "{row_id}"' in text:
                    return True  # already stored
                if text and not text.endswith("\n"):
                    text += "\n"
                body = {
                    "message": f"{kind.lower()}: add {row_id}",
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
            print(f"[{kind.lower()}-sync] push failed: {exc}", flush=True)
    return False


def push_rating(entry: dict, attempts: int = 4) -> bool:
    """Append one rating to the backup file. Returns True when it was stored on GitHub."""
    return push_line(entry, RATINGS, "rating_id", attempts)


def push_rating_async(entry: dict) -> None:
    if is_enabled():
        threading.Thread(target=push_rating, args=(dict(entry),), daemon=True).start()


def push_report(entry: dict, attempts: int = 4) -> bool:
    """Back up one problem report. The free-text comment goes only to a private repo."""
    cfg = _settings(REPORTS)
    if cfg is None:
        return False
    row = dict(entry)
    if row.get("comment") and not repo_is_private(cfg):
        row["comment"] = ""
        row["comment_withheld"] = True
    return push_line(row, REPORTS, "report_id", attempts)


def push_report_async(entry: dict) -> None:
    if is_enabled(REPORTS):
        threading.Thread(target=push_report, args=(dict(entry),), daemon=True).start()


def restore_into(ratings_path: Path, kind: str = RATINGS, id_field: str = "rating_id") -> int:
    """Merge the GitHub backup into the local file. Returns how many rows were added."""
    cfg = _settings(kind)
    if cfg is None:
        return 0
    try:
        remote_text, _ = _get_file(cfg)
    except Exception as exc:
        print(f"[{kind.lower()}-sync] restore failed: {exc}", flush=True)
        return 0
    local_text = ratings_path.read_text(encoding="utf-8") if ratings_path.exists() else ""
    local_ids = set()
    for ln in local_text.splitlines():
        try:
            local_ids.add(json.loads(ln).get(id_field))
        except Exception:
            continue
    new_lines = []
    for ln in remote_text.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            rid = json.loads(ln).get(id_field)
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
