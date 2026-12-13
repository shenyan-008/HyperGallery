# PURPOSE: Verify thumbnail acceptance separates processing closure from source quality.
# WHEN: Run after changing services.converge_run thumbnail audit semantics.
# MAINTAIN: Use only fakes and a temporary report target.
# DO NOT: Read production databases or source media.


def test_classified_terminal_source_failure_passes_processing_acceptance(monkeypatch, tmp_path):
    from services import converge_run, persistence_repair, signature_store

    universe = {
        1: ('a', 'a.jpg', '.jpg', 'image'),
        2: ('b', 'b.jpg', '.cr2', 'image'),
    }
    monkeypatch.setattr(converge_run, '_thumbnail_present_file_ids', lambda _universe: {1})
    monkeypatch.setattr(signature_store, 'current_file_ids', lambda *_args: {1})
    monkeypatch.setattr(signature_store, 'current_failure_file_ids', lambda *_args: {2})
    monkeypatch.setattr(signature_store, 'failure_file_ids_requiring_diagnosis', lambda *_args: set())
    monkeypatch.setattr(signature_store, 'current_failure_summary', lambda *_args: [{
        'error_code': 'raw_decoder_unavailable', 'count': 1,
    }])
    monkeypatch.setattr(persistence_repair, 'write_audit_report',
                        lambda _report, _path: tmp_path / 'audit.json')

    report, _path = converge_run._audit_thumbnail_completion(universe, 'current')

    assert report['persistence_healthy'] is True
    assert report['source_quality_healthy'] is False
    assert report['acceptance_passed'] is True
    assert report['healthy'] is True
    assert report['run_outcome'] == 'completed_with_classified_source_exceptions'
