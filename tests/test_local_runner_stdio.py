# PURPOSE: Regression tests for supervised local runner log output encoding.
# WHEN: Run after changing services.local_runner process startup behavior.
# MAINTAIN: Keep tests synthetic; do not launch real processing or touch photo libraries.
# DO NOT: Read image bytes, start supervisors, or write production databases.
import io
import sys


def test_local_runner_configures_stdio_for_unencodable_status_text(monkeypatch):
    from services import local_runner

    raw = io.BytesIO()
    strict_gbk_stdout = io.TextIOWrapper(raw, encoding="gbk", errors="strict")
    monkeypatch.setattr(sys, "stdout", strict_gbk_stdout)

    local_runner._configure_stdio()

    assert sys.stdout.encoding.lower().replace("_", "-") == "utf-8"
    assert sys.stdout.errors == "backslashreplace"
    print("\ue21a", end="")
    sys.stdout.flush()
    assert raw.getvalue()


def test_local_runner_prints_numeric_input_source_summary(capsys):
    from services import local_runner

    local_runner._print_input_sources({
        "input_sources": {
            "tags_wd": {
                "thumbnail_hits": 256,
                "original_fallbacks": 0,
                "load_failures": 0,
            }
        }
    })

    output = capsys.readouterr().out
    assert "input_sources=" in output
    assert "thumbnail_hits" in output
    assert "original_fallbacks" in output
