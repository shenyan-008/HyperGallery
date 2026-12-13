# PURPOSE: Run the authenticated controller-side remote face preflight.
# WHEN: Verify Worker protocol, exact model config, and exposed CUDA GPU IDs.
# MAINTAIN: Print only sanitized capability fields.
# DO NOT: Print tokens, read media, or write databases.
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from services.face_remote_inference import preflight


def main():
    result = preflight()
    print(json.dumps({
        "endpoint": result["endpoint"],
        "gpu_ids": result["gpu_ids"],
        "config_hash": result["config_hash"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
