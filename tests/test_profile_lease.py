# PURPOSE: Verify that face pipeline leases exclude concurrent writers and can be reused.
# WHEN: Run when scan/cluster orchestration or profile paths change.
# MAINTAIN: Exercise the real OS lock without touching production databases.
# DO NOT: Delete or inspect user media.
import pytest

from services.profile_lease import (
    ProfileLeaseBusy,
    acquire_face_pipeline_lease,
    acquire_search_pipeline_lease,
)


def test_profile_lease_excludes_second_holder_and_releases(tmp_path):
    first = acquire_face_pipeline_lease(tmp_path, "scan")
    try:
        with pytest.raises(ProfileLeaseBusy):
            acquire_face_pipeline_lease(tmp_path, "cluster")
    finally:
        first.release()

    second = acquire_face_pipeline_lease(tmp_path, "cluster")
    second.release()
    assert (tmp_path / ".face_pipeline.lock").is_file()


def test_search_profile_lease_is_independent_and_excludes_second_search_writer(tmp_path):
    face = acquire_face_pipeline_lease(tmp_path, "scan")
    search = acquire_search_pipeline_lease(tmp_path, "encode")
    try:
        with pytest.raises(ProfileLeaseBusy, match="search pipeline"):
            acquire_search_pipeline_lease(tmp_path, "publish")
    finally:
        search.release()
        face.release()

    replacement = acquire_search_pipeline_lease(tmp_path, "publish")
    replacement.release()
    assert (tmp_path / ".search_pipeline.lock").is_file()
