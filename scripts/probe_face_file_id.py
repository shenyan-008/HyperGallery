# PURPOSE: Probe one face-scan file ID through the product Worker flow without persistence.
# WHEN: Diagnose a numeric face-count difference between accepted hardware runtimes.
# MAINTAIN: Emit only file ID, counts, and detection scores.
# DO NOT: Print source paths, media bytes, credentials, boxes, embeddings, or write databases.
from __future__ import annotations

import argparse
import json
from pathlib import Path


def summarize_results(file_id: int, runs: list[list[dict]]) -> dict:
    counts = [len(faces) for faces in runs]
    return {
        "file_id": int(file_id),
        "iterations": len(runs),
        "face_counts": counts,
        "det_scores": [
            [
                float(face.get("det_score", 0.0))
                if isinstance(face, dict) else float(getattr(face, "det_score", 0.0))
                for face in faces
            ]
            for faces in runs
        ],
        "stable": len(set(counts)) <= 1,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--file-id", type=int, required=True)
    parser.add_argument("--iterations", type=int, default=3, choices=range(1, 11))
    args = parser.parse_args()

    import cv2
    import numpy as np
    from services import face_remote_inference
    from services.converge_run import _image_universe

    record = _image_universe().get(args.file_id)
    if record is None:
        raise RuntimeError("requested file ID is not an eligible image")
    payload = Path(record[0]).read_bytes()
    image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("requested file ID could not be decoded")
    face_remote_inference.preflight()
    runs = [
        face_remote_inference.infer_source_bytes(payload, image) or []
        for _ in range(args.iterations)
    ]
    print(json.dumps(summarize_results(args.file_id, runs), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
