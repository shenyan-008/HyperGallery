<!-- PURPOSE: Define protected Gallery data boundaries. WHEN: Read before data, database, media, or credential operations. MAINTAIN: Keep protections explicit and conservative. DO NOT: Weaken protection without user approval. -->
# Data Protection

## Absolutely Protected

- Source photo and video libraries, including all content under configured `SOURCE_DIR` values.
- User credentials, SSH keys, API keys, tokens, and `.env` secrets.

These targets must never be modified, moved, deleted, or inspected for visual
content by repository tooling or AI workflows.

## Protected Generated Data

- Profile databases, indexes, face crops, thumbnails, audit reports, and cluster runs.

Generated data may be read numerically for diagnostics. Writes require an explicit
product operation, preflight, resumable state, and post-write validation. Deletion
or destructive reset always requires separate prior user approval.

## Remote Face Processing

- Remote clustering may receive only numeric face IDs, embeddings, and detection scores.
- Full remote face inference must be explicitly selected with authenticated worker-api transport.
- The controller may stream already-selected source bytes to that worker, but must never send source
  paths, database paths, credentials, thumbnails, or unrelated library metadata.
- The worker must process source bytes in memory and must not persist source media. It may return only
  structured detections, embeddings, and generated face crops to the authoritative controller.
- The controller remains the only database writer. Test-library validation is mandatory before any
  production-library remote processing.
