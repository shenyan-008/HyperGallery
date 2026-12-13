# PURPOSE: Print path-free Worker capabilities before starting a remote face test.
# WHEN: Validate a P100 runtime after dependency, model, or Worker changes.
# MAINTAIN: Reuse worker_app capability probes and emit one JSON object.
# DO NOT: Read media, start services, expose tokens, or modify databases.
from __future__ import annotations

import json

import worker_app


def main():
    print(json.dumps(worker_app._capabilities(), sort_keys=True))


if __name__ == "__main__":
    main()
