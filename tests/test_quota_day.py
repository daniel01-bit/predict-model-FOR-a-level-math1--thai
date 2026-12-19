"""The quota day must follow Google's reset (midnight Pacific), not the server's local date."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from src import llm_router

BKK = timezone(timedelta(hours=7))


def _key_at(monkeypatch, year: int, month: int, day: int, hour: int, minute: int = 0) -> str:
    instant = datetime(year, month, day, hour, minute, tzinfo=BKK)

    class _FakeDatetime:
        @staticmethod
        def now(tz=None):
            return instant.astimezone(tz)

    monkeypatch.setattr(llm_router, "datetime", _FakeDatetime)
    return llm_router._today_key()


def test_quota_day_changes_at_15_00_bangkok_in_winter(monkeypatch):
    # December = PST (UTC-8): Google's midnight is 15:00 in Bangkok
    assert _key_at(monkeypatch, 2026, 12, 19, 10) == "2026-12-18"
    assert _key_at(monkeypatch, 2026, 12, 19, 16) == "2026-12-19"


def test_quota_day_is_the_same_across_bangkok_midnight(monkeypatch):
    # 23:30 on the 18th and 01:00 on the 19th (Bangkok) are the same Google day
    assert _key_at(monkeypatch, 2026, 12, 18, 23, 30) == _key_at(monkeypatch, 2026, 12, 19, 1)


def test_quota_day_changes_at_14_00_bangkok_in_summer(monkeypatch):
    # July = PDT (UTC-7): Google's midnight is 14:00 in Bangkok
    assert _key_at(monkeypatch, 2026, 7, 1, 13, 30) == "2026-06-30"
    assert _key_at(monkeypatch, 2026, 7, 1, 14, 30) == "2026-07-01"
