"""Security regressions: per-session API keys and Ollama lock-down on public deployments."""

from __future__ import annotations

import threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import pytest

from src import llm_router
from src.llm_router import (
    RUNTIME_API_KEYS,
    generate_structured_json,
    get_api_key,
    list_provider_status,
    scoped_api_keys,
    submit_in_context,
)


APP = Path(__file__).resolve().parent.parent / "streamlit_app.py"


@pytest.fixture(autouse=True)
def _no_env_keys(monkeypatch):
    monkeypatch.setattr(llm_router, "_ENV_LOADED", True)
    for spec in llm_router.PROVIDER_CATALOG.values():
        monkeypatch.delenv(spec["env_var"], raising=False)
    RUNTIME_API_KEYS.clear()
    yield
    RUNTIME_API_KEYS.clear()


def test_scoped_keys_do_not_leak_between_sessions() -> None:
    seen: dict[str, str | None] = {}
    barrier = threading.Barrier(2)

    def session(name: str, keys: dict[str, str]) -> None:
        with scoped_api_keys(keys):
            barrier.wait()
            seen[name] = get_api_key("gemini")

    a = threading.Thread(target=session, args=("alice", {"gemini": "KEY-ALICE"}))
    b = threading.Thread(target=session, args=("bob", {}))
    a.start(); b.start(); a.join(); b.join()
    assert seen == {"alice": "KEY-ALICE", "bob": None}
    assert get_api_key("gemini") is None


def test_process_wide_keys_ignored_inside_a_session_scope() -> None:
    RUNTIME_API_KEYS["gemini"] = "LEAKED"
    with scoped_api_keys({}):
        assert get_api_key("gemini") is None
        assert not next(p for p in list_provider_status() if p["id"] == "gemini")["configured"]


def test_worker_threads_inherit_the_session_scope() -> None:
    with scoped_api_keys({"openai": "KEY-1"}):
        with ThreadPoolExecutor(max_workers=2) as pool:
            got = [f.result() for f in [submit_in_context(pool, get_api_key, "openai") for _ in range(4)]]
    assert got == ["KEY-1"] * 4


def test_ollama_disabled_blocks_custom_urls(monkeypatch) -> None:
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://attacker.example")
    with scoped_api_keys({"ollama": "http://attacker.example"}, allow_ollama=False):
        assert get_api_key("ollama") is None
        assert all(p["id"] != "ollama" for p in list_provider_status())
        with pytest.raises(RuntimeError, match="disabled"):
            generate_structured_json("ollama", "qwen3:8b", "x", schema_cls=llm_router.BaseModel)


def test_streamlit_sessions_do_not_share_keys(monkeypatch) -> None:
    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.delenv("ENABLE_OLLAMA", raising=False)

    alice = testing.AppTest.from_file(str(APP), default_timeout=60).run()
    alice.button(key="open_keys").click().run()
    alice.text_input(key="input_key_gemini").input("AIza-ALICE-SECRET")
    alice.button(key="save_key_gemini").click().run()
    assert alice.session_state["user_api_keys"] == {"gemini": "AIza-ALICE-SECRET"}
    assert RUNTIME_API_KEYS == {}

    bob = testing.AppTest.from_file(str(APP), default_timeout=60).run()
    assert "user_api_keys" in bob.session_state and bob.session_state["user_api_keys"] == {}
    # Bob has no configured model, so the app asks for a key and no key is usable.
    assert bob.button(key="open_keys").label == "ใส่ API Key"
    assert not bob.selectbox  # no model to pick until Bob adds his own key
    # No text box for an Ollama URL is rendered on the public app.
    bob.button(key="open_keys").click().run()
    keys = {t.key for t in bob.text_input}
    assert "input_key_gemini" in keys
    assert "input_key_ollama" not in keys
