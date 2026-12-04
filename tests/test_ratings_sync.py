"""GitHub backup of star ratings (Streamlit Cloud wipes the disk on restart)."""

from __future__ import annotations

import base64
import json

import pytest

import src.ratings_sync as rsync


class _Resp:
    def __init__(self, status: int, data=None, raw: bytes = b""):
        self.status_code = status
        self._data = data
        self.content = raw

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeGitHub:
    """Just enough of the GitHub REST API for the backup module."""

    def __init__(self, conflicts: int = 0):
        self.branches = {"main": "sha-main"}
        self.files: dict[tuple[str, str], tuple[str, str]] = {}
        self.conflicts = conflicts
        self.puts = 0

    def get(self, url, headers=None, params=None, timeout=None):
        if url.endswith("/repos/o/r"):
            return _Resp(200, {"default_branch": "main"})
        if "/git/ref/heads/" in url:
            b = url.rsplit("/heads/", 1)[1]
            return _Resp(200, {"object": {"sha": self.branches[b]}}) if b in self.branches else _Resp(404)
        if "/contents/" in url:
            key = (params["ref"], url.split("/contents/", 1)[1])
            if key not in self.files:
                return _Resp(404)
            text, sha = self.files[key]
            return _Resp(200, {"sha": sha, "content": base64.b64encode(text.encode()).decode()})
        raise AssertionError(url)

    def post(self, url, headers=None, json=None, timeout=None):
        self.branches[json["ref"].split("/")[-1]] = json["sha"]
        return _Resp(201, {})

    def put(self, url, headers=None, json=None, timeout=None):
        self.puts += 1
        if self.conflicts:
            self.conflicts -= 1
            return _Resp(409)
        key = (json["branch"], url.split("/contents/", 1)[1])
        current = self.files.get(key)
        if current and json.get("sha") != current[1]:
            return _Resp(409)
        text = base64.b64decode(json["content"]).decode()
        self.files[key] = (text, f"sha{self.puts}")
        return _Resp(201, {})


@pytest.fixture
def gh(monkeypatch):
    fake = FakeGitHub()
    monkeypatch.setenv("RATINGS_GITHUB_TOKEN", "t")
    monkeypatch.setenv("RATINGS_GITHUB_REPO", "o/r")
    monkeypatch.delenv("RATINGS_GITHUB_BRANCH", raising=False)
    monkeypatch.delenv("RATINGS_GITHUB_PATH", raising=False)
    monkeypatch.setattr(rsync.requests, "get", fake.get)
    monkeypatch.setattr(rsync.requests, "post", fake.post)
    monkeypatch.setattr(rsync.requests, "put", fake.put)
    return fake


def _row(rid: str, stars: int = 4) -> dict:
    return {"rating_id": rid, "job_id": f"job-{rid}", "stars": stars, "mode": "question"}


def test_disabled_without_token(monkeypatch, tmp_path):
    monkeypatch.delenv("RATINGS_GITHUB_TOKEN", raising=False)
    assert not rsync.is_enabled()
    assert rsync.push_rating(_row("a")) is False
    assert rsync.restore_into(tmp_path / "r.jsonl") == 0


def test_push_creates_branch_and_appends(gh):
    assert rsync.push_rating(_row("a"))
    assert rsync.push_rating(_row("b"))
    assert rsync.push_rating(_row("a"))  # same rating twice is stored once
    assert "data" in gh.branches
    text, _ = gh.files[("data", "user_ratings.jsonl")]
    assert [json.loads(x)["rating_id"] for x in text.splitlines()] == ["a", "b"]


def test_push_retries_on_conflict(gh):
    gh.conflicts = 2
    assert rsync.push_rating(_row("c"))
    assert gh.puts == 3


def test_restore_merges_without_duplicates(gh, tmp_path):
    rsync.push_rating(_row("a"))
    rsync.push_rating(_row("b"))
    local = tmp_path / "user_ratings.jsonl"
    local.write_text(json.dumps(_row("b")) + "\n" + json.dumps(_row("z")) + "\n", encoding="utf-8")
    assert rsync.restore_into(local) == 1
    ids = [json.loads(x)["rating_id"] for x in local.read_text(encoding="utf-8").splitlines()]
    assert ids == ["a", "b", "z"]
    assert rsync.restore_into(local) == 0


def test_network_errors_do_not_raise(monkeypatch, tmp_path):
    monkeypatch.setenv("RATINGS_GITHUB_TOKEN", "t")

    def boom(*a, **k):
        raise ConnectionError("offline")

    monkeypatch.setattr(rsync.requests, "get", boom)
    assert rsync.push_rating(_row("a")) is False
    assert rsync.restore_into(tmp_path / "r.jsonl") == 0


def test_record_rating_to_custom_path_never_pushes(monkeypatch, tmp_path):
    from src import ratings

    called = []
    monkeypatch.setattr(rsync, "push_rating_async", lambda e: called.append(e))
    ratings.record_rating(stars=5, mode="question", ratings_path=tmp_path / "x.jsonl")
    assert called == []
    monkeypatch.setattr(ratings, "DEFAULT_RATINGS_PATH", tmp_path / "default.jsonl")
    ratings.record_rating(stars=5, mode="question", ratings_path=ratings.DEFAULT_RATINGS_PATH)
    assert len(called) == 1
