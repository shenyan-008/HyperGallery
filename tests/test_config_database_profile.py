# PURPOSE: Tests for env-driven public profile layout without importing config.py side effects.
# WHEN: Run before/after changing config profile layout.
# MAINTAIN: Parse config.py as text; do not execute disk detection or write cache files.
# DO NOT: Import config here or touch source libraries or database files.
from pathlib import Path


def _config_text():
    return Path("config.py").read_text(encoding="utf-8")


def test_profiles_are_declared_from_numbered_environment_blocks():
    text = _config_text()

    assert "AISMART_LIBRARY_%d_" in text
    assert "PROFILE" in text
    assert "SOURCE_DIR" in text
    assert "DATABASE_DIR" in text
    assert "PORT" in text
    assert "def _build_slot_profiles" in text
    assert "PROFILES = _build_profiles()" in text


def test_default_profile_is_environment_configurable():
    text = _config_text()

    assert "AISMART_DEFAULT_PROFILE" in text
    assert "next(iter(PROFILES))" in text


def test_profiles_can_keep_existing_database_file_prefix():
    text = _config_text()

    assert "DATABASE_PROFILE" in text
    assert "database_profile" in text
    assert 'DATABASE_PROFILE = _prof.get("database_profile", CURRENT_PROFILE)' in text


def test_config_has_no_private_machine_paths():
    text = _config_text()

    private_fragments = ("AISmart_" + "image", "10.0.0." + "65")
    for private in private_fragments:
        assert private not in text


def test_named_profile_wrapper_sets_process_local_paths(tmp_path):
    from scripts.run_named_profile import build_environment

    source = tmp_path / "source"
    database = tmp_path / "database"
    env = build_environment("test", source, database, {"KEEP": "yes"})

    assert env["KEEP"] == "yes"
    assert env["AISMART_LIBRARY_FORCE_NAMED_PROFILES"] == "1"
    assert env["AISMART_LIBRARY_PROFILES"] == "test"
    assert env["AISMART_DEFAULT_PROFILE"] == "test"
    assert env["AISMART_LIBRARY_TEST_SOURCE_DIR"] == str(source.resolve())
    assert env["AISMART_LIBRARY_TEST_DATABASE_DIR"] == str(database.resolve())
