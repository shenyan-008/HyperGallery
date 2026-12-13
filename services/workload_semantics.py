# PURPOSE: Compute stable workload-pool hashes shared by Controller and Worker.
# WHEN: A request combines one or more workload semantic configuration hashes.
# MAINTAIN: Keep the algorithm pure, ordered, and independent of execution microbatches.
# DO NOT: Read models, perform network calls, or include scheduling configuration.
from __future__ import annotations

import hashlib
import json


def combine_workload_hashes(workload_hashes) -> str:
    values = {str(name): str(digest) for name, digest in workload_hashes.items()}
    if not values or any(len(digest) != 64 for digest in values.values()):
        raise ValueError("workload semantic hashes must be non-empty SHA-256 values")
    encoded = json.dumps(values, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()
