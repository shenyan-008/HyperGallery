# PURPOSE: Fail closed unless the mounted NAS library and complete existing Gallery profile are valid.
# WHEN: Run as the release Compose entrypoint before Gallery's normal privilege-dropping entrypoint.
# MAINTAIN: Validate read-only and preserve every database byte and stored path.
# DO NOT: Read media contents, create fallback databases, rewrite paths, or repair protected data.
from __future__ import annotations

import json
import os
import sys

from services.profile_snapshot import ProfileSnapshotError, validate_profile_directory


class NasBootstrapError(ProfileSnapshotError):
    pass


def prepare_existing_data(source_dir, data_dir, database_profile: str, *,
                          require_existing=True, expected_files=None,
                          expected_images=None, expected_databases=None,
                          container_source=None) -> dict:
    del container_source
    if not require_existing:
        raise NasBootstrapError("existing Gallery database profile not found")
    try:
        result = validate_profile_directory(
            data_dir,
            source_dir,
            database_profile,
            expected_files=expected_files,
            expected_images=expected_images,
            expected_databases=expected_databases,
            allow_live_wal=True,
        )
    except ProfileSnapshotError as error:
        raise NasBootstrapError(str(error)) from error
    if not os.access(data_dir, os.W_OK):
        raise NasBootstrapError("profile directory is not writable")
    return result


def _optional_integer(name: str):
    value = os.environ.get(name, "").strip()
    if not value:
        return None
    try:
        parsed = int(value)
    except ValueError as error:
        raise NasBootstrapError(f"{name} must be an integer") from error
    if parsed < 0:
        raise NasBootstrapError(f"{name} must not be negative")
    return parsed


def main(argv=None) -> int:
    command = list(sys.argv[1:] if argv is None else argv)
    if not command:
        raise NasBootstrapError("Gallery container command is required")
    required_value = os.environ.get("GALLERY_EXISTING_DATA_REQUIRED", "1").strip()
    if required_value != "1":
        raise NasBootstrapError("GALLERY_EXISTING_DATA_REQUIRED must be 1")
    result = prepare_existing_data(
        os.environ.get("GALLERY_NAS_SOURCE_DIR", "/library"),
        os.environ.get("GALLERY_NAS_DATA_DIR", "/data"),
        os.environ.get("AISMART_LIBRARY_1_DATABASE_PROFILE", ""),
        expected_files=_optional_integer("GALLERY_EXPECTED_FILE_COUNT"),
        expected_images=_optional_integer("GALLERY_EXPECTED_IMAGE_COUNT"),
        expected_databases=_optional_integer("GALLERY_EXPECTED_DATABASE_COUNT"),
    )
    print(json.dumps({"nas_bootstrap": result}, sort_keys=True), flush=True)
    os.execvp(command[0], command)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
