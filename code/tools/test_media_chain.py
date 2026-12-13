"""Moved to code/tests/test_media_chain.py (now runs against a mocked OpenRouter). Kept as a shortcut."""
import sys
from pathlib import Path

import pytest

sys.exit(pytest.main([str(Path(__file__).resolve().parents[1] / "tests" / "test_media_chain.py"), "-q"]))
