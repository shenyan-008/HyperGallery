# PURPOSE: Regression tests for tagger failure accounting.
# WHEN: Run after changing WD/RAM tagger error handling or convergence status logic.
# MAINTAIN: Use fakes only; do not load real model weights or read real source libraries.
# DO NOT: Treat swallowed model failures as successful processing.
import pytest
import sys
from types import SimpleNamespace


class _FakeQuery:
    def filter_by(self, **kwargs):
        return self

    def count(self):
        return 0


class _FakeTagsSession:
    def query(self, model):
        return _FakeQuery()

    def close(self):
        pass


def test_ram_tagger_propagates_pipeline_failures(monkeypatch):
    from services import ondemand_pipeline
    import models.database

    monkeypatch.setattr(
        models.database,
        "get_tag_session",
        lambda source: _FakeTagsSession(),
    )
    monkeypatch.setitem(
        sys.modules,
        "services.ram_tagger",
        SimpleNamespace(
            get_ram_tagger=lambda: SimpleNamespace(
                tag_with_scores=lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("ram unavailable"))
            )
        ),
    )
    monkeypatch.setattr(
        ondemand_pipeline,
        "_load_tagging_image",
        lambda *args, **kwargs: SimpleNamespace(convert=lambda mode: None),
    )

    with pytest.raises(RuntimeError, match="ram unavailable"):
        ondemand_pipeline._run_ram_tagger(1, r"X:\photos\1.jpg", overwrite=True)
