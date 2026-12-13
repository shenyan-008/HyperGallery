<!-- PURPOSE: Public setup and operating guide. WHEN: Install or run Gallery. MAINTAIN: Keep recommended paths hardware-neutral and verified. DO NOT: Recommend legacy per-GPU images or unsafe production shortcuts. -->
# HyperGallery

> **Million-Scale Local-First AI Photo & Video Gallery — NAS Controller + Multi-GPU Compute Offloading**

**HyperGallery** (formerly *AISmart Gallery*) is a local-first, million-scale image and video library service with a modern web UI, unified CLI, multi-GPU remote compute offloading, visual search (CLIP/FAISS), multi-source AI tagging (WD14/RAM++/Places365), face recognition & clustering, multimodal LLM descriptions, guest access control, SSD media caching, HLS video streaming, and resumable processing pipelines.

### Highlights

- **Million-Scale Millisecond Performance**: Proven on 4.5M+ files / 870M+ tags with v3 multi-process sharded tag indexes (`1–10 ms`), lossless `mmap` color cache (`~10 ms` cold mount), and covering indexes for faces and directory sorting.
- **NAS + Multi-GPU Offloading**: Ultra-lightweight CPU-only NAS controller (zero PyTorch, strict `:ro` read-only photo mount) paired with 1–10 GPU LAN workers via `compose.unified.yaml`.
- **Full-Stack Multimodal AI**: Image/video visual search (OpenCLIP ViT-H-14 + FAISS HNSW), 3-source tagging (WD14 / RAM++ / Places365), face detection & clustering (InsightFace), and OpenAI-compatible multimodal LLM descriptions.
- **Smooth Media & Sharing**: SSD media/codec cache, HLS fMP4 video streaming, 3-tier transcode routing (local NVENC → remote GPU → CPU), and granular read-only guest access links.

## Data Boundary

- Source libraries are treated as read-only inputs.
- Generated artifacts are written under this project folder, in `database/<profile>/`.
- Library profiles are declared in `.env` with `AISMART_LIBRARY_PROFILES`; each profile writes generated data to `database/<profile>`.
- Each public profile writes to its own database directory by default.
- Model weights are user-fetched runtime dependencies and are not bundled or committed.

## Quick Start

### 1. One-Click Docker Deployment (Recommended)

Supports three unified deployment modes via `compose.unified.yaml`:
- **`all-in-one`**: Web Controller + multi-GPU Worker on a single machine
- **`nas`**: Ultra-lightweight CPU-only NAS Controller (zero PyTorch, `/library:ro` read-only protection)
- **`worker`**: Universal multi-GPU (1–10 GPUs) + CPU media compute Worker for NAS / LAN offloading

```bash
# Linux / macOS / NAS
bash start_docker.sh

# Windows
start_docker.bat
```

Or run Docker Compose directly after copying `deploy/docker/.env.example` to `deploy/docker/.env`:

```bash
docker compose -f compose.unified.yaml --env-file deploy/docker/.env --profile all-in-one up -d --build
```

Pre-built images are published automatically to GitHub Container Registry (GHCR):

```bash
docker pull ghcr.io/shenyan-008/hypergallery-nas:latest
docker pull ghcr.io/shenyan-008/hypergallery-worker-gpu:latest
```

### 2. Local Python CLI

```powershell
python cli.py --help
python cli.py --profile local scan --census
python cli.py --profile local scan --dry-run
python cli.py --profile local build --plan --scan --process --monitor --stage original-fanout --schedule hdd-readonce
python cli.py --profile local serve --host 127.0.0.1 --port 37423
```

To register the configured local library into this project's local database:

```powershell
python cli.py --profile local scan
```

To process missing or stale generated artifacts after scan:

```powershell
python cli.py --profile local process --scope stale_missing --disable llm
```

For a safe resumable build plan:

```powershell
python cli.py --profile local build --plan --scan --process --monitor --stage original-fanout --schedule hdd-readonce
```

## LLM Configuration

LLM description generation uses an OpenAI-compatible `/v1/chat/completions` API.
LLM 描述生成功能使用 OpenAI 兼容的 `/v1/chat/completions` 接口。

Copy `.env.example` to `.env`, then fill in your endpoint, API key, and model:
将 `.env.example` 复制为 `.env`，然后填写你的 API 地址、API Key 和模型名：

```powershell
copy .env.example .env
```

```env
AISMART_LLM_API_BASE=https://api.openai.com/v1
AISMART_LLM_API_KEY=your-api-key
AISMART_LLM_MODEL=gpt-4o-mini
AISMART_LLM_MAX_TOKENS=8192
```

`.env` is ignored by Git and must never be committed.
`.env` 已被 Git 忽略，禁止提交到仓库。

LLM environment variables / LLM 环境变量:

| Variable | English | 中文 |
| --- | --- | --- |
| `AISMART_LLM_API_BASE` | OpenAI-compatible API base URL. The app calls `{base}/chat/completions`. | OpenAI 兼容 API 根地址。程序会调用 `{base}/chat/completions`。 |
| `AISMART_LLM_API_KEY` | Provider API key. If set, requests send `Authorization: Bearer <key>`. | 服务商 API Key。填写后请求会带 `Authorization: Bearer <key>`。 |
| `AISMART_LLM_MODEL` | Model name sent in the request payload. | 请求中发送的模型名。 |
| `AISMART_LLM_MAX_TOKENS` | Maximum generated output tokens per request. | 单次请求最大输出 token 数。 |
| `AISMART_LLM_TEMPERATURE` | Sampling temperature for description generation. | 描述生成温度，越低越稳定。 |
| `AISMART_LLM_MAX_IMAGE_SIZE` | Longest image side sent to the LLM after local resize. | 图片发送给 LLM 前缩放到的最长边。 |
| `AISMART_LLM_CONCURRENCY` | Number of concurrent image-description requests. | 图片描述并发请求数。 |
| `AISMART_LLM_TIMEOUT` | Image-description request timeout in seconds. | 图片描述请求超时时间，单位秒。 |
| `AISMART_LLM_VIDEO_TIMEOUT` | Video/GIF request timeout in seconds. | 视频/GIF 描述请求超时时间，单位秒。 |

Run resumable LLM description generation:
运行可断点续传的 LLM 描述生成：

```powershell
python cli.py --profile local task caption
```

## Unified LLM Provider Profiles

The web **LLM Settings** panel and every description entry point use one active,
profile-scoped provider configuration.  The first save creates a private JSON file
under the selected library database directory (for example
`database/local/local_llm_providers.json`); it is Git-ignored and may contain API
keys, so do not copy or commit it.

If no provider JSON exists, the legacy `AISMART_LLM_*` values above remain the
read-only fallback.  The panel can add, edit, delete, and activate providers.  It
reads an optional project-root `api.json` as an offline seed for the official
OpenCode model catalog, and **Refresh online** downloads the current catalog from
`https://models.opencode.ai/api.json` into a per-profile cache.  Refreshing is
explicit; no background request is made merely by browsing the gallery.

Choosing a catalog preset fills every value the catalog knows, including its
provider ID, display name, OpenAI-compatible `api` Base URL, first known vision
model, and reasoning adapter; unavailable endpoints are cleared instead of
retaining values from the previously selected provider.  **Refresh models**
then calls the current `{base}/models` endpoint.  It works without a key for
public/local endpoints, uses a newly entered key immediately, or falls back to
the selected provider's saved key when the field is blank.  The returned model
IDs are cached in `database/<profile>/<profile>_llm_models.json` and restored on
the next page load; API keys are never written to that model cache.

The editable model picker keeps the selected model separate from its search
filter: clicking the field or arrow always opens the complete cached list, while
typing filters it and arbitrary manual model IDs remain valid.  **Update current
model parameters** first refreshes the official OpenCode catalog online, then
refreshes the provider `/models` response and persists the merged result.

Each selected model also shows capability metadata when the provider or official
catalog supplies it: context window, model output limit, reasoning support and
explicit effort values, input/output modalities, and multimodal support.  A live
provider value wins; missing live fields are filled only by an exact model-ID
match in the official catalog.  Unknown values stay visibly **Unknown** rather
than being guessed from the model name.  The separate **Request maximum output
tokens** field remains the user's generation cap; the discovered model maximum
is read-only capability metadata.  If a provider reports exact reasoning effort
values, unsupported choices are disabled automatically; a bare
`reasoning=true` does not invent effort levels.

Qwen reasoning is specialized instead of sending generic effort strings.  For a
Qwen model that is not explicitly marked non-reasoning, the panel switches to an
on/off control plus an exact **Qwen thinking budget tokens** field (default 4096,
persisted in the provider JSON).  Enabled requests send top-level
`enable_thinking=true` and `thinking_budget=<tokens>`; disabled requests send only
`enable_thinking=false`.  This matches the ModelScope OpenAI-compatible Qwen API;
non-Qwen models keep their own configured adapter and effort semantics.

The executable transport is currently OpenAI-compatible
`/chat/completions`.  The catalog is useful for discovering providers and visual
models; providers with a native Anthropic/Google transport need a compatible
gateway until a native adapter is added.

All explicit description paths share the same active profile:

- Viewer **Regenerate** sends one direct, lightweight request through the already
  running web service; it does not spawn a CLI process.
- Web batch generation submits `cli.py task caption` through the CLI command
  center.
- CLI batch generation can select any configured provider explicitly:

```powershell
python cli.py --profile local task caption --llm-provider my-provider-id
```

只为指定文件 ID 生成缺失的 LLM 描述（网页多选按钮使用同一路径）：

```powershell
python cli.py --profile local task caption --file-ids 12,34,56
```

The browser never generates descriptions while only loading thumbnails.  This
prevents accidental API usage; descriptions are generated only by a deliberate
single-file or batch action.

Force a full LLM description rebuild:
强制完全重建全部 LLM 描述：

```powershell
python cli.py --profile local task caption --overwrite
```

For a destructive generated-database rebuild, preview first. Starting it requires `--reset-db --backup-db` and three interactive lowercase `yes` confirmations:

```powershell
python cli.py --profile local rebuild --plan --reset-db --backup-db --scan --process --stage original-fanout --schedule hdd-readonce
python cli.py --profile local rebuild --reset-db --backup-db --scan --process --stage original-fanout --schedule hdd-readonce
```

See `docs/gallery_cli_reference.md` for the full CLI matrix.

## One-click local and remote GPU deployment

Gallery exposes two deployment roles. Users never select CUDA architectures, GPU
models, or GPU IDs:

- the local deployment runs the App/Controller and automatically adds the universal
  NVIDIA Worker when Docker can access a GPU;
- the remote deployment runs only the universal GPU Worker and refuses CPU fallback.

The universal CUDA 12 Worker contains FAISS kernels for Pascal through Hopper.
Published deployments pull exact immutable App and Worker digests; they do not build
images from the checkout. Run the Windows local installer once:

```powershell
.\scripts\deploy_local.ps1 `
  -AppImageId 'registry.example/gallery-app@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef' `
  -WorkerImageId 'registry.example/gallery-worker@sha256:fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210' `
  -ModelDir 'C:\Models\gallery-universal'
```

`-WorkerImageId` and `-ModelDir` are required when Docker exposes NVIDIA GPUs.
CPU-only deployment requires only `-AppImageId` and waits only for the App.

On an Ubuntu GPU node, run the remote installer once. It installs Docker Engine and
the NVIDIA Container Toolkit when needed, then requires real GPU readiness:

```bash
sudo bash scripts/deploy_gpu_worker_ubuntu.sh \
  --worker-image-id 'registry.example/gallery-worker@sha256:fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210' \
  --model-dir /absolute/path/to/gallery-universal \
  --proxy http://proxy-host:port
```

The installer starts one isolated Compose project and Worker container per physical
GPU. Each container sees its assigned device as logical GPU 0 and receives a unique
host port.

Point each installer to an authorized universal model root. It must contain the
InsightFace `models/buffalo_l` files plus SigLIP2 search, WD tagger, RAM, and
Places365 scene files; the installers list every missing relative path before starting
any container. Gallery does not silently download or redistribute model weights.
Remote Worker API endpoints require HTTPS by default; place TLS at a reverse proxy or
explicitly enable the trusted-LAN development override.

The older CPU, modern-wheel, SM60, and SSH commands below are compatibility and
diagnostic paths. New deployments should use the two installers above.

Configure the `AISMART_FACE_CLUSTER_*` values in `.env`. The default transport is
local. SSH is used only when `AISMART_FACE_CLUSTER_TRANSPORT=ssh` or
`--transport ssh` is explicit; source photos and face crops are never transferred.

The first run stages and validates labels locally. It writes `faces.db` only when
`AISMART_FACE_CLUSTER_APPLY=1` is explicitly set. Large `recluster` requests are
blocked before their legacy destructive reset; use `cluster` for the staged P100
path.

The scalable default engine is `faiss_ivfflat`: each GPU builds its own bounded
IVF-Flat index and queries one half of the face collection. Install a GPU-enabled
FAISS build on the remote host, then run its reusable two-GPU check in a new empty
output directory:

```bash
python scripts/face_cluster_p100_worker.py --self-test --output-dir /tmp/gallery-p100-self-test
```

To validate the complete SSH and dual-GPU protocol with 1,000 real stored
embeddings, without sending photos or applying any person assignments:

```powershell
python cli.py --profile f face-cluster-smoke --sample-size 1000 `
  --ssh user@192.168.1.100 --remote-dir /home/user/gallery-face-cluster `
  --conda /home/user/miniconda3/bin/conda --conda-env aismart --gpu-ids 0,1
```

To stage a full run, use the same remote settings. Staging transfers embeddings
only and writes no person assignments. The worker keeps a parameter-checked
checkpoint and completed GPU edge shards, so an interrupted run resumes safely.

```powershell
python cli.py --profile f face-cluster --action stage --backend faiss-gpu --transport ssh `
  --ssh user@cuda-host --remote-dir /srv/gallery-face-cluster `
  --conda /opt/conda/bin/conda --conda-env gallery --gpu-ids 0,1
```

After reviewing the staged result, explicitly apply that exact run directory:

```powershell
python cli.py --profile f face-cluster --action apply `
  --run-dir .\database\f\face_cluster_runs\YYYYMMDD-HHMMSS
```

### Local RTX GPU smoke test

Set `AISMART_FACE_CLUSTER_LOCAL_PYTHON` to an isolated CUDA Python executable,
or pass `--local-python`. This runs the same worker locally and never sends
embeddings over SSH. The following command reads a bounded 1,000-row sample from
`faces.db` and writes only a staged smoke result; it never assigns people:

```powershell
python cli.py --profile f face-cluster-smoke --sample-size 1000 `
  --local-python .\.envs\rtx3050\python.exe --gpu-ids 0 --engine exact_topk
```

`exact_topk` is an exact, bounded-memory verification engine for small samples.
It is not a full-library engine: use a verified GPU FAISS backend before staging
millions of faces.

Face scanning and clustering are independent stages. Check numeric closure first;
these commands do not read source image content:

```powershell
python cli.py --profile f face-status
python cli.py --profile f face-cluster --action plan --backend faiss-gpu --transport ssh `
  --ssh user@192.168.1.100 --remote-dir /home/user/gallery-face-cluster `
  --conda /home/user/miniconda3/bin/conda --conda-env aismart --gpu-ids 0,1
python cli.py --profile f face-cluster --action status --run-dir .\database\f\face_cluster_runs\YYYYMMDD-HHMMSS
```

`stage` refuses to export embeddings while retryable or manual-review scan items
remain. Scan and cluster stage/apply share a per-profile OS lock, so they cannot
write the same face database concurrently.

### Safe Windows GPU runtime

Do not use `KMP_DUPLICATE_LIB_OK` to hide an OpenMP DLL conflict. It can crash
or silently produce incorrect search features, so `process --only search`
refuses to start when its PyTorch preflight is unsafe.

Create one isolated environment for Gallery and run the CLI through that
environment's Python. For the tested CUDA 12.4 combination, install the normal
requirements with the matched Torch constraints:

```powershell
python -m venv .envs\gallery-gpu
.\.envs\gallery-gpu\Scripts\python.exe -m pip install -r requirements.txt `
  -c requirements-gpu-cu124.txt --extra-index-url https://download.pytorch.org/whl/cu124
.\.envs\gallery-gpu\Scripts\python.exe cli.py --profile f process --only search `
  --scope stale_missing --schedule hdd-readonce
```

Search inference is serialized on the shared GPU while source reads remain
parallel. `AISMART_SEARCH_VRAM_LIMIT_MB=7000` stops safely before the RTX 3050
is exhausted; committed 64-vector Parquet parts and SQLite signatures resume on
the next command. The durable FAISS index is checkpointed every 250,000 vectors.
`AISMART_SEARCH_GPU_PRECISION=fp16` is the RTX 3050 default and is included in
the generation signature, so a precision change safely re-encodes rather than
mixing incompatible feature generations.

On Windows, `AISMART_SEARCH_CPU_LOGICAL_CPUS=20` caps the search process to 20
logical CPUs (set `0` to disable it). The four read/fanout workers remain within
that budget; Torch/OpenMP/MKL receive the remaining 16 compute threads. This
caps runnable CPU capacity, not the number of waiting OS threads created by
Python or third-party libraries.

Use a CUDA/Torch pair appropriate for your driver if CUDA 12.4 is not supported.
The command remains resumable: completed batches are stored before progress is
reported, while failed files remain retryable with their structured reason.

### Persistence audit and repair

Face resume state is keyed by the current `face_scans` record, which is committed in the same
SQLite transaction as the detected `faces` rows. Every face convergence run writes a numeric JSON
audit under `<database_dir>/persistence_audits/` and returns a non-zero CLI exit code if the final
state is inconsistent.

Preview conservative repair for an interrupted legacy database:

```bash
python cli.py --profile local repair-persistence
```

Apply only provable repairs (existing face rows plus an existing face signature) and recount cached
Person totals:

```bash
python cli.py --profile local repair-persistence --apply
```

The command never deletes data, never reads media/BLOB fields, never overwrites an existing scan
marker, and never guesses that a signature-only file contains zero faces. Such ambiguous files stay
pending and are processed by the next `face:stale_missing` run.

## License

AISmart Gallery is released under the MIT License. See `LICENSE`.

## Library Profiles

Libraries are configured in `.env`, not in Python code. A normal user only edits these variables:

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

Meaning:

- `AISMART_DEFAULT_PROFILE`: library used when `--profile` is omitted.
- `AISMART_LIBRARY_1_PROFILE`: CLI library id, used as `--profile local`.
- `AISMART_LIBRARY_1_NAME`: display name in logs/UI.
- `AISMART_LIBRARY_1_SOURCE_DIR`: read-only source root prefix. Files are identified by their relative path under this root.
- `AISMART_LIBRARY_1_DATABASE_DIR`: generated database/artifact folder for that library.
- `AISMART_LIBRARY_1_PORT`: default web port for that library.

To add a new library, copy the numbered block, change `2` to the next number, and fill in the four values. No source-code edit is required.

To move a library to another disk or folder, keep the folder structure under the source root unchanged and update only `AISMART_LIBRARY_N_SOURCE_DIR`. If you also move the built database/index files, update `AISMART_LIBRARY_N_DATABASE_DIR` for the same profile.

Run a specific library by passing its profile id:

```powershell
python cli.py --profile local scan --census
python cli.py --profile family serve --host 127.0.0.1 --port 37424
```
## Release Notes For Maintainers

- Do not commit `database/`, `logs/`, `models_cache/`, local model weights, local test images, or downloaded binary runtimes.
- Keep VR/Godot work in a separate project folder. This repository is for the Gallery system.
- `AGENTS.md` and `CLAUDE.md` may exist locally for AI workflow governance, but they are not required public release files until they are reviewed as contributor documentation.
- License is selected as MIT and recorded in `LICENSE`.
