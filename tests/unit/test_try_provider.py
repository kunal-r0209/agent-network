"""Offline unit tests for scripts.try_provider CLI."""

from __future__ import annotations

import pytest

from app.config import get_settings
from scripts import try_provider


def test_try_provider_mock_succeeds_offline(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = try_provider.main(["--embedding-provider", "mock", "--llm-provider", "mock"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "[embedding] provider=mock" in captured.out
    assert "[llm] provider=mock" in captured.out


def test_try_provider_missing_key_exits_cleanly(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "")
    get_settings.cache_clear()
    try:
        exit_code = try_provider.main(
            ["--skip-embedding", "--llm-provider", "gemini", "--llm-model", "gemini-3.8-flash"]
        )
    finally:
        get_settings.cache_clear()

    captured = capsys.readouterr()
    assert exit_code == 1
    assert "GEMINI_API_KEY" in captured.err
