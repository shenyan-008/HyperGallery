# PURPOSE: Lock shared WD, RAM, and Scene storage and web-display policy constants.
# WHEN: Change semantic tag storage floors, Scene result count, or web filter defaults.
# MAINTAIN: Keep storage policy distinct from web defaults and pin unaffected RAM signatures.
# DO NOT: Load media, contact services, or access profile databases.


def test_tag_storage_and_web_default_policy_constants():
    from routes import tags
    from services import signatures

    WD_STORAGE_FLOOR = getattr(signatures, "WD_STORAGE_FLOOR", signatures.WD_FLOOR)
    RAM_STORAGE_FLOOR = getattr(signatures, "RAM_STORAGE_FLOOR", signatures.RAM_FLOOR)
    SCENE_STORAGE_TOP_K = getattr(
        signatures, "SCENE_STORAGE_TOP_K", signatures.SCENE_TOP_K
    )
    WD_WEB_DEFAULT = getattr(tags, "WD_WEB_DEFAULT", None)
    RAM_WEB_DEFAULT = getattr(tags, "RAM_WEB_DEFAULT", None)
    SCENE_WEB_DEFAULT_TOP_K = getattr(tags, "SCENE_WEB_DEFAULT_TOP_K", None)

    assert WD_STORAGE_FLOOR == 0.50
    assert RAM_STORAGE_FLOOR == 0.50
    assert SCENE_STORAGE_TOP_K == 25
    assert WD_WEB_DEFAULT == 0.75
    assert RAM_WEB_DEFAULT == 0.75
    assert SCENE_WEB_DEFAULT_TOP_K == 5


def test_wd_signature_changes_without_ram_signature_drift():
    from services import signatures

    expected_ram = (
        f"v{signatures.SCHEME_VERSION}|ram|{signatures.RAM_MODEL}|floor0.5|"
        f"output={signatures.TAG_OUTPUT_SCHEMA}|{signatures._source_sig('tags_ram')}"
    )

    assert "|floor0.5|" in signatures.tags_wd_signature()
    assert signatures.tags_ram_signature() == expected_ram


def test_local_wd_filter_uses_unrounded_storage_floor():
    from services import signatures
    from services.ondemand_pipeline import _wd_filter

    names = ["below-storage", "at-storage", "below-web", "at-web"]
    output = [0.499999, 0.500000, 0.749999, 0.750000]
    kept = _wd_filter(
        output,
        names,
        [0, 0, 0, 0],
        set(),
        signatures.WD_STORAGE_FLOOR,
    )
    assert [item["tag_name"] for item in kept] == [
        "at-storage",
        "below-web",
        "at-web",
    ]
