import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # code/ on the import path

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _default_provider(monkeypatch):
    # Tests written for the OpenRouter free tier keep that provider unless they ask for "meta".
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
