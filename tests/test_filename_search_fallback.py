"""Regression tests for filename search fallback when FTS5 returns no rows."""
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from routes.search import _build_async_search


class _EmptyResult:
    def __iter__(self):
        return iter(())


class _FakeSession:
    async def execute(self, stmt, params=None):
        return _EmptyResult()


@pytest.mark.asyncio
async def test_filename_search_falls_back_to_like_when_fts_returns_no_rows():
    stmt = await _build_async_search(_FakeSession(), "Screenshot", "filename")

    compiled = str(stmt)

    assert "files.filename LIKE" in compiled
    assert "files.id = :id_1" not in compiled
