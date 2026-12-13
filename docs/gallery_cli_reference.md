<!-- PURPOSE: Public CLI reference for the standalone Gallery project. WHEN: Read before running or documenting Gallery CLI workflows. MAINTAIN: Keep command behavior aligned with cli.py/services/routes tests. DO NOT: Promise unsupported no-op controls. -->
# Gallery CLI Reference

This project is controlled through `python cli.py ...`. Source libraries are read-only inputs. Generated data is written under the configured library `DATABASE_DIR`.

## Face pipeline

Face detection and person clustering are independent, resumable stages:

```powershell
python cli.py --profile f process --scope stale_missing --only face --schedule hdd-readonce --workers 8
python cli.py --profile f face-status
python cli.py --profile f face-cluster --action plan --backend faiss-gpu --transport ssh
python cli.py --profile f face-cluster --action stage --backend faiss-gpu --transport ssh
python cli.py --profile f face-cluster --action status --run-dir <run-directory>
python cli.py --profile f face-cluster --action apply --run-dir <run-directory>
```

No-face is a successful scan result. Identical retryable failures are attempted at
most twice, then require manual review; deterministic corrupt/unsupported sources
remain skipped until the source fingerprint or face policy changes. Clustering
staging is allowed only after scan closure. Local CPU, local FAISS CPU, local
single/multi-GPU FAISS, and explicit SSH transports use the same staged result
contract. Scan and cluster writers share a per-profile OS lock.

## Profiles

Libraries are configured in `.env`, not in Python code:

```env
AISMART_DEFAULT_PROFILE=local

AISMART_LIBRARY_1_PROFILE=local
AISMART_LIBRARY_1_NAME=Local library
AISMART_LIBRARY_1_SOURCE_DIR=./sample_library
AISMART_LIBRARY_1_DATABASE_DIR=./database/local
AISMART_LIBRARY_1_PORT=37423

AISMART_LIBRARY_2_PROFILE=family
AISMART_LIBRARY_2_NAME=Family photos
AISMART_LIBRARY_2_SOURCE_DIR=D:\Photos\Family
AISMART_LIBRARY_2_DATABASE_DIR=./database/family
AISMART_LIBRARY_2_PORT=37424
```

The `PROFILE` value is the CLI selector:

```powershell
python cli.py --profile local scan --census
python cli.py --profile family serve --host 127.0.0.1 --port 37424
```

To add another library, copy a numbered block, use the next number, and fill in `PROFILE`, `NAME`, `SOURCE_DIR`, `DATABASE_DIR`, and `PORT`.

`SOURCE_DIR` is the source root prefix. Files are identified by relative paths under that root, so moving a library to another disk or folder only requires updating `SOURCE_DIR` when the inner folder structure and file names stay unchanged. If you also move the generated database/index files, update `DATABASE_DIR` for the same profile.
## Inspect And Register

Metadata-only census. It does not write the database and does not read image bytes:

```powershell
python cli.py --profile local scan --census
python cli.py --profile local scan --census --include-unsupported
```

Dry-run registration delta:

```powershell
python cli.py --profile local scan --dry-run
```

Register source metadata into the profile database. This is registration-only; artifact generation belongs to `process`, `build`, or `supervise`:

```powershell
python cli.py --profile local scan
```

## Process

Run all enabled non-LLM generated dimensions for missing or stale artifacts:

```powershell
python cli.py --profile local process --scope stale_missing
```

Run the original-read fanout stage for HDD-friendly thumbnail, face, and search work:

```powershell
python cli.py --profile local process --stage original-fanout --schedule hdd-readonce
```

Run tags only:

```powershell
python cli.py --profile local process --stage tags
```

Run explicit dimensions:

```powershell
python cli.py --profile local process --only thumbnail,face,search
```

Supported dimension controls:

- `--disable <dim>` or `--dim <dim>:enabled=false`
- `--dim <dim>:source=original|thumbnail` for executor-bound dimensions
- `--dim search:batch=<n>`
- `--resume-key <name>`
- `--change-key <name>`
- `--read-order path|name|mtime|size|leaf-folder`
- `--source-read-mode parallel|leaf-serial|read-once-fanout`
- `--schedule hdd-readonce|serial|parallel`

Unsupported controls are rejected before processing starts:

- explicit `--concurrent` or `--no-concurrent`; use `--schedule`
- `where=remote`
- explicit `device=...`
- `batch=...` on dimensions other than `search`

## Build

`build` combines planning, scan, process, and monitor phases behind one CLI entry.

Preview a safe resumable build:

```powershell
python cli.py --profile local build --plan --scan --process --monitor --stage original-fanout --schedule hdd-readonce
```

Run the same phases:

```powershell
python cli.py --profile local build --scan --process --monitor --stage original-fanout --schedule hdd-readonce
```

## Rebuild

`rebuild` is for generated database rebuilds. It must never write to the source library. Destructive rebuild requires:

- `--reset-db`
- `--backup-db`
- three exact lowercase `yes` confirmations typed interactively

Preview first:

```powershell
python cli.py --profile local rebuild --plan --reset-db --backup-db --scan --process --stage original-fanout --schedule hdd-readonce
```

Start after reviewing the plan:

```powershell
python cli.py --profile local rebuild --reset-db --backup-db --scan --process --stage original-fanout --schedule hdd-readonce
```

The current database directory is archived to a sibling `*.rebuild-backup.<run_id>` directory before the new directory is created.

## Supervise, Status, Stop, Monitor

Run a crash-resilient supervised job:

```powershell
python cli.py --profile local supervise --detached --scope stale_missing --stage original-fanout --schedule hdd-readonce
```

List local Gallery processes for the selected profile:

```powershell
python cli.py --profile local status
```

Stop only after selecting a target and passing `--yes`:

```powershell
python cli.py --profile local stop --supervisor --yes
python cli.py --profile local stop --pid 1234 --yes
```

Monitor once:

```powershell
python cli.py --profile local monitor --once
```

## Web Task Command Center

Web task buttons submit background CLI commands through `/api/cli/tasks/*`.
The server terminal prints the submitted command, for example:

```text
[cli-command] python cli.py task face
```

Supported web task commands:

```powershell
python cli.py task scan
python cli.py task thumbnail
python cli.py --profile f task thumbnail-reconcile
python cli.py --profile f task thumbnail-reconcile --detached
python cli.py task description
python cli.py task colors
python cli.py task itoi
python cli.py task video_itoi
python cli.py task integrity
python cli.py task tags
python cli.py task tag-stats
python cli.py task tag-stats --source wd
python cli.py task tag-stats --source ram,scene
python cli.py task tag-stats --source user --force
python cli.py task caption
python cli.py task caption --llm-provider my-provider-id
python cli.py task caption --file-ids 12,34,56
python cli.py task face
python cli.py task recluster
python cli.py task impact
python cli.py task converge --scope-dim face:stale_missing
```

Default task scope is resumable `stale_missing`. For example, the Web face scan button maps to:

```powershell
python cli.py task face
```

`task tag-stats` is an independent derived-statistics refresh. It reads the
already persisted labels and writes only the in-place derived statistics tables
inside the existing source stores; it never re-runs tagging. `--source` accepts
`all`, `wd`, `ram`, `scene`, or `user` (comma-separated), and `--force` rebuilds
even when the recorded generation and files revision are unchanged. Successful
tagging tasks schedule the corresponding sources automatically after completion.

That processes only files whose current face signature is missing or stale; it does not clear completed face work.

`task thumbnail-reconcile` is an explicit, targeted repair for files whose
thumbnail state or source dimensions are missing. It reads only candidate files,
uses independent media-header readers when needed, and can be rerun after an
interruption. It never runs during a web GET or lightweight scan and does not
rebuild the whole library.

The detached form starts a child process that is independent of the invoking
shell. The parent command only reports whether the child was created; the child
owns the final result and exit code. Per-run files are written under
`logs/<profile>_local/` as `<run-id>.thumbnail-reconcile.heartbeat.jsonl`,
`<run-id>.thumbnail-reconcile.status.json`, and the matching log/PID receipt.
The status file is the authoritative final receipt (`ok=0`, `partial=1`,
argument error `2`, duplicate run `3`, interrupted `4`, persistence/other
failure `5`). A second run for the same profile is refused while the profile
thumbnail lease is held. Before each batch, the runner also records an exact
replay receipt; after a signature/write failure, cancellation, or hard process
loss, the next run replays that unfinished batch (normally at most 100 files)
before continuing the ID cursor.

### Unified LLM description configuration

`task caption` is the CLI-backed batch description entry point. It reads the active
provider profile from the selected library's private `*_llm_providers.json`; pass
`--llm-provider <id>` to choose another configured profile for that one run. The
web batch-description button submits this same CLI command through the command
center. Pass `--file-ids <id,id,...>` to limit the task to at most 5,000 selected
files; the gallery multi-select button uses this exact path. Viewer single-file
generation intentionally does not spawn a CLI process:
it directly invokes the same description core in the already-running web service so
one click can send one image/video request immediately.

The selected provider JSON also carries its reasoning adapter. Qwen models use the
specialized `enable_thinking` + numeric `thinking_budget` path (4096-token default)
instead of generic `reasoning_effort` levels; the same saved budget is honored by
CLI caption tasks, web batches, and viewer regeneration.

## Web Routes

The web toolbar exposes `建库` and `重建` controls in the update panel.

- `建库` can preview or start selected `scan`, `process`, and `monitor` phases.
- `重建` shows the same phase controls plus `reset-db`, `backup-db`, and three confirmation inputs.
- `stage=original-fanout` with `schedule=hdd-readonce` maps to `thumbnail,face,search`, `leaf-folder`, and `read-once-fanout`.

The web app also exposes the same plan/start API surface:

- `POST /api/build/plan`
- `POST /api/build/start`
- `POST /api/rebuild/plan`
- `POST /api/rebuild/start`

`/api/rebuild/start` requires `confirmations: ["yes", "yes", "yes"]` for destructive rebuilds.

## Serve And Port Control

The web server is started from the CLI. Use `--host` and `--port` to control the bind address:

```powershell
python cli.py --profile local serve --host 127.0.0.1 --port 37423
```

### Select one GPU for the Windows Photos service

The Photos batch launcher defaults to NVIDIA GPU index `0` unless an operator
has already set the GPU environment. Use the index printed by `nvidia-smi -L`,
or a full NVIDIA UUID if device ordering can change:

```powershell
.\start_photos.bat --gpu 1
.\start_photos.bat --gpu GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
```

The selector is applied before importing CUDA. The chosen card is then shown
as logical `cuda:0` to Torch/ONNX Runtime; this does not mean host GPU 0 was used.
Precedence in the launcher: `--gpu`, inherited shell variable `AISMART_LOCAL_GPU`,
inherited `CUDA_VISIBLE_DEVICES`, then GPU 0. Explicit unavailable selections stop
the launch instead of choosing another card. Use `--gpu cpu` for intentional
CPU-only local operation. Selection requires a service restart, not reindexing.

The NAS/Docker worker is a separate process. Compose chooses its **host** card
with `GALLERY_WORKER_GPU_ID` and exposes that single card as logical GPU 0 inside
the worker. The Windows launcher is not used inside its container.
