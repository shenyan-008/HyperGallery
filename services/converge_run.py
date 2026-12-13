# PURPOSE: 1d selective convergence EXECUTOR — actually (re)generate the exact scoped (stale/missing)
#          files per dimension and record their new generation signatures, so the impact conflict
#          CLEARS after a run (this was the missing piece in the first 1b attempt — query could see
#          a conflict but nothing closed the loop). Spec §3.2 (scope->start), §5 (per-file), §7.0 (dep).
# WHEN: read/extend when wiring the 收敛 UI or adding a convergence dimension.
# MAINTAIN: dimensions = thumbnail|tags_wd|tags_ram (the ones carrying a signature); run thumbnail
#           BEFORE tags (tags read the current-signature thumbnail); regeneration is ADDITIVE/overwrite
#           of the user-selected files only — NEVER a bulk clear of database/ (that is the force path).
# DO NOT: bulk-delete the thumbnail/tags stores here; only the explicitly-scoped files are touched.
"""1d selective convergence executor (background thread + pollable state)."""
from collections import deque
import copy
import ctypes
import gc
import hashlib
import json
import os
import logging
import math
from pathlib import Path
import threading
import re
import sqlite3
import time
import subprocess
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

os.environ.setdefault("MALLOC_ARENA_MAX", "2")

import config


def _trim_process_heap() -> None:
    gc.collect()
    if os.name == "posix":
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass

logger = logging.getLogger(__name__)

DIMENSIONS = ("thumbnail", "tags_wd", "tags_ram", "color", "scene", "search", "face", "llm")
FULL_RERUN_DIMENSIONS = frozenset(("tags_wd", "tags_ram", "scene"))
FULL_RERUN_MANIFEST_SCHEMA_VERSION = 1
_FULL_RERUN_CODE_FILES = (
    "gpu_worker_runtime.py",
    "services/gpu_remote_inference.py",
    "services/signatures.py",
    "services/converge_run.py",
    "services/local_runner.py",
    "services/local_supervisor.py",
)

# Background progress state for the single convergence executor.
# per_dimension = the planned work-unit count per dimension for this run.
_state = {
    'running': False, 'total': 0, 'done': 0, 'success': 0, 'errors': 0,
    'current_dimension': '', 'status_text': '', 'per_dimension': {},
    'dimension_progress': {}, 'faces_found': 0,
    'items_per_sec': 0.0, 'eta_seconds': None,
    'active_lanes': {'hdd': None, 'nvme_cpu': None, 'nvme_gpu': None},
    'cluster_telemetry': {'mode': 'local', 'inflight_total': 0, 'nodes': []},
    'already_done': 0, 'total_work': 0, 'total_files': 0,
    'thumb_prereq': 0,  # tag-target thumbnails regenerated purely to satisfy the dependency
    'consistency_ok': None, 'audit_report': '', 'consistency': {},
    'error_summary': {}, 'error_samples': [], 'fanout_successes': {}, 'fatal_error': None,
    'known_terminal_failures': 0, 'gpu_memory_mb': None, 'gpu_memory_peak_mb': 0,
    'search_index_vectors': 0, 'search_stage_vectors': 0, 'tag_persistence_retries': 0,
    'tag_pipeline_timings': {}, 'scene_pipeline_timings': {},
    'scene_telemetry_events': [],
    'owner_task_id': None,
}
_lock = threading.Lock()
_lane_context = threading.local()
_rate_samples = deque(maxlen=120)
_run_started_mono = None
_run_finished_mono = None
_run_thread = None
_owner_threads = {}
_owner_states = {}
_OWNER_FINAL_STATE_LIMIT = 64
_TAG_STATS_SOURCES = {
    'tags_wd': 'wd',
    'tags_ram': 'ram',
    'scene': 'scene',
}
_face_inference_lock = threading.Lock()
_face_persistence_lock = threading.Lock()
_scene_scheduling_control_lock = threading.Lock()
_active_scene_scheduling_control = None


class FaceFanoutError(RuntimeError):
    def __init__(self, stage, error_code, exception_type):
        self.stage = stage
        self.error_code = error_code
        self.exception_type = exception_type
        super().__init__("%s:%s" % (stage, exception_type))


class _SceneSchedulingGate:
    def __init__(self):
        self._lock = threading.Lock()
        self._drained = threading.Condition(self._lock)
        self._stopped = False
        self._active_submissions = 0

    def stop(self):
        with self._lock:
            self._stopped = True
            self._drained.notify_all()

    def submit_if_open(self, _stage, executor, function, *args):
        with self._lock:
            if self._stopped:
                return None
            self._active_submissions += 1
        try:
            return executor.submit(function, *args)
        except BaseException:
            self.complete_submission()
            raise

    def complete_submission(self):
        with self._lock:
            if self._active_submissions <= 0:
                raise RuntimeError("Scene scheduling submission completed twice")
            self._active_submissions -= 1
            if self._active_submissions == 0:
                self._drained.notify_all()

    def stop_and_wait(self, timeout=None):
        deadline = (
            None if timeout is None else time.monotonic() + max(0.0, float(timeout))
        )
        with self._lock:
            self._stopped = True
            while self._active_submissions:
                remaining = (
                    None if deadline is None else deadline - time.monotonic()
                )
                if remaining is not None and remaining <= 0.0:
                    return False
                self._drained.wait(timeout=remaining)
            return True


def create_scene_scheduling_gate():
    """Create one explicit Scene admission gate for an isolated formal run."""
    return _SceneSchedulingGate()


def snapshot_scene_run_state(state):
    """Copy one isolated Scene state under the canonical publication lock."""
    with _lock:
        return copy.deepcopy(state)


def _register_scene_scheduling_control(run_token, gate):
    global _active_scene_scheduling_control
    control = (run_token, gate, threading.current_thread())
    with _scene_scheduling_control_lock:
        if _active_scene_scheduling_control is not None:
            raise RuntimeError("strict Scene scheduling control is already active")
        _active_scene_scheduling_control = control


def _clear_scene_scheduling_control(run_token, gate):
    global _active_scene_scheduling_control
    with _scene_scheduling_control_lock:
        active = _active_scene_scheduling_control
        if active is not None and active[0] is run_token and active[1] is gate:
            _active_scene_scheduling_control = None


def freeze_scene_scheduling_and_wait(timeout=None):
    """Stop strict Scene submissions, drain accepted work, and join its run."""
    deadline = (
        None if timeout is None else time.monotonic() + max(0.0, float(timeout))
    )
    with _scene_scheduling_control_lock:
        active = _active_scene_scheduling_control
    if active is None:
        return False
    _run_token, gate, thread = active
    remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
    if not gate.stop_and_wait(timeout=remaining):
        return False
    if thread is threading.current_thread():
        return False
    remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
    thread.join(timeout=remaining)
    return not thread.is_alive()


def _safe_exception_type(exc):
    module = str(getattr(type(exc), '__module__', '') or '')
    name = str(getattr(type(exc), '__name__', 'runtime_error') or 'runtime_error')
    return "%s.%s" % (module, name) if module and module != 'builtins' else name


def _fresh_dimension_state(total=0):
    return {'total': int(total or 0), 'done': 0, 'success': 0, 'errors': 0}


def _ensure_dimension_entry(state, dimension):
    per_dimension = state.setdefault('per_dimension', {})
    if dimension not in per_dimension:
        per_dimension[dimension] = _fresh_dimension_state()
    return per_dimension[dimension]


def _record_input_source(state, dimension, bucket, count=1):
    sources = state.setdefault('input_sources', {})
    dimension_sources = sources.setdefault(dimension, {
        'thumbnail_hits': 0,
        'original_fallbacks': 0,
        'load_failures': 0,
    })
    if bucket not in dimension_sources:
        raise ValueError(f'unknown input source audit bucket: {bucket}')
    dimension_sources[bucket] += int(count)


def _set_dimension_total(state, dimension, total):
    entry = _ensure_dimension_entry(state, dimension)
    entry['total'] = int(total or 0)


def _set_dimension_done(state, dimension, done):
    entry = _ensure_dimension_entry(state, dimension)
    entry['done'] = max(0, int(done or 0))


def _bump_dimension(state, dimension, done=0, success=0, errors=0):
    entry = _ensure_dimension_entry(state, dimension)
    entry['done'] += int(done or 0)
    entry['success'] += int(success or 0)
    entry['errors'] += int(errors or 0)


def _fanout_failure_threshold():
    try:
        return max(1, int(os.environ.get('AISMART_FANOUT_FAILURE_THRESHOLD', '25')))
    except (TypeError, ValueError):
        return 25


def _record_fanout_failure(state, dimension, error_code, file_id, extension, abort_event,
                           terminal=False):
    """Record bounded, path-free failure evidence and stop systemic all-failure runs."""
    code = str(error_code or 'internal_error')
    with _lock:
        summary = state.setdefault('error_summary', {}).setdefault(dimension, {})
        summary[code] = int(summary.get(code, 0)) + 1
        samples = state.setdefault('error_samples', [])
        sample = {
            'dimension': dimension,
            'file_id': int(file_id),
            'extension': str(extension or ''),
            'error_code': code,
        }
        if len(samples) < 5 and sample not in samples:
            samples.append(sample)
        failures = sum(int(value) for value in summary.values())
        successes = int(state.setdefault('fanout_successes', {}).get(dimension, 0))
        threshold = _fanout_failure_threshold()
        if not terminal and successes == 0 and failures >= threshold and not state.get('fatal_error'):
            state['fatal_error'] = {
                'dimension': dimension,
                'error_code': code,
                'threshold': threshold,
            }
            state['status_text'] = (
                'stopped after %d %s failures without a successful result' % (
                    failures, dimension
                )
            )
            abort_event.set()


def _record_fanout_success(state, dimension, count=1):
    with _lock:
        successes = state.setdefault('fanout_successes', {})
        successes[dimension] = int(successes.get(dimension, 0)) + int(count)


def _fresh_active_lanes():
    return {'hdd': None, 'nvme_cpu': None, 'nvme_gpu': None}


def _fresh_dimension_progress(total=0):
    return {'total': int(total or 0), 'done': 0, 'success': 0, 'errors': 0}


def _bump_dimension_progress_locked(state, dimension, done=0, success=0, errors=0):
    prog = state.setdefault('dimension_progress', {})
    entry = prog.get(dimension)
    if not isinstance(entry, dict):
        planned = 0
        per_dim = state.get('per_dimension')
        if isinstance(per_dim, dict) and isinstance(per_dim.get(dimension), int):
            planned = int(per_dim[dimension])
        entry = _fresh_dimension_progress(planned)
        prog[dimension] = entry
    entry['done'] = int(entry.get('done') or 0) + int(done or 0)
    entry['success'] = int(entry.get('success') or 0) + int(success or 0)
    entry['errors'] = int(entry.get('errors') or 0) + int(errors or 0)


def _set_active_lane_locked(state, lane, stage):
    lanes = state.get('active_lanes')
    if not isinstance(lanes, dict):
        lanes = _fresh_active_lanes()
        state['active_lanes'] = lanes
    lanes[lane] = stage


def _reset_rate_tracker_locked():
    global _run_started_mono, _run_finished_mono
    now = time.monotonic()
    _run_started_mono = now
    _run_finished_mono = None
    _rate_samples.clear()
    _rate_samples.append((now, 0))


def _finish_rate_tracker_locked():
    global _run_finished_mono
    _run_finished_mono = time.monotonic()


def _refresh_rate_metrics_locked(target_state):
    now = time.monotonic()
    done = max(0, int(target_state.get('done') or 0))
    total = max(0, int(target_state.get('total') or 0))
    running = bool(target_state.get('running'))
    if running:
        if _run_started_mono is None:
            _reset_rate_tracker_locked()
        if not _rate_samples:
            _rate_samples.append((now, done))
        else:
            last_t, last_d = _rate_samples[-1]
            if (now - last_t) >= 0.2 or (done != last_d and (now - last_t) >= 0.02):
                _rate_samples.append((now, done))
        cutoff = now - 30.0
        while len(_rate_samples) > 2 and _rate_samples[1][0] <= cutoff:
            _rate_samples.popleft()
        t0, d0 = _rate_samples[0]
        dt = now - t0
        dd = done - d0
        if dt >= 0.02 and dd > 0:
            raw_rate = dd / dt
        elif _run_started_mono is not None and (now - _run_started_mono) >= 0.02 and done > 0:
            raw_rate = done / (now - _run_started_mono)
        else:
            raw_rate = 0.0
        items_per_sec = round(float(raw_rate), 1)
        remaining = max(0, total - done)
        if total > 0 and remaining == 0:
            eta_seconds = 0
        elif raw_rate > 0.0 and remaining > 0:
            eta_seconds = int(math.ceil(remaining / raw_rate))
        else:
            eta_seconds = None
    else:
        if _run_started_mono is not None and done > 0:
            end_mono = _run_finished_mono if _run_finished_mono is not None else now
            elapsed = max(0.001, end_mono - _run_started_mono)
            items_per_sec = round(float(done / elapsed), 1)
        else:
            items_per_sec = round(float(target_state.get('items_per_sec') or 0.0), 1)
        if total > 0 and done >= total and not target_state.get('fatal_error'):
            eta_seconds = 0
        else:
            eta_seconds = None
    target_state['items_per_sec'] = items_per_sec
    target_state['eta_seconds'] = eta_seconds


def _safe_cluster_live_telemetry():
    try:
        from services import remote_compute as _rc
        return _rc.get_cluster_live_telemetry()
    except Exception:
        return {'mode': 'local', 'inflight_total': 0, 'nodes': []}


def _resolve_lane_remote_pipeline_settings(workload):
    from services import remote_compute as _rc

    hdd_gpu_event = getattr(_lane_context, 'hdd_gpu_active_event', None)
    if (
        getattr(_lane_context, 'lane', None) == 'nvme_gpu'
        and hdd_gpu_event is not None
        and hdd_gpu_event.is_set()
    ):
        pol = _rc.get_compute_policy()
        wcfgs = pol.get('workload_configs') or {}
        wl_cfg = wcfgs.get(str(workload or '').strip().lower()) or {}
        search_cfg = wcfgs.get('search') or {}
        wl_node = str(wl_cfg.get('node_id') or '').strip()
        search_node = str(search_cfg.get('node_id') or '').strip()
        disjoint_nodes = bool(wl_node and search_node and wl_node != search_node)
        has_explicit_conc = int(wl_cfg.get('concurrency') or 0) > 0
        if not disjoint_nodes and not has_explicit_conc:
            gpu_cluster_cap = _rc._estimate_cluster_capacity(workload, pol)
            return _rc.get_remote_pipeline_settings(
                workload, max_concurrency_cap=max(2, int(gpu_cluster_cap or 0))
            )
    return _rc.get_remote_pipeline_settings(workload)


def get_state() -> dict:
    cluster_telemetry = _safe_cluster_live_telemetry()
    with _lock:
        _refresh_rate_metrics_locked(_state)
        _state['cluster_telemetry'] = cluster_telemetry
        snapshot = dict(_state)
        snapshot['per_dimension'] = copy.deepcopy(_state.get('per_dimension') or {})
        snapshot['dimension_progress'] = copy.deepcopy(
            _state.get('dimension_progress') or {}
        )
        snapshot['active_lanes'] = dict(
            _state.get('active_lanes') or _fresh_active_lanes()
        )
        snapshot['cluster_telemetry'] = copy.deepcopy(cluster_telemetry)
        snapshot['tag_pipeline_timings'] = dict(
            _state.get('tag_pipeline_timings') or {}
        )
        snapshot['scene_pipeline_timings'] = dict(
            _state.get('scene_pipeline_timings') or {}
        )
        snapshot['scene_telemetry_events'] = [
            dict(event)
            for event in (_state.get('scene_telemetry_events') or [])
        ]
        return snapshot


def get_owner_state(owner_task_id):
    """Return the active or frozen final state for one exact task owner."""
    cluster_telemetry = _safe_cluster_live_telemetry()
    with _lock:
        if _state.get('owner_task_id') == owner_task_id:
            _refresh_rate_metrics_locked(_state)
            _state['cluster_telemetry'] = cluster_telemetry
            return copy.deepcopy(_state)
        state = _owner_states.get(owner_task_id)
        if state is None:
            return None
        frozen = copy.deepcopy(state)
        if 'cluster_telemetry' not in frozen:
            frozen['cluster_telemetry'] = cluster_telemetry
        return frozen


def _prune_dead_owner_threads_locked():
    for owner_task_id, thread in list(_owner_threads.items()):
        if not thread.is_alive() and _owner_threads.get(owner_task_id) is thread:
            _owner_threads.pop(owner_task_id, None)


def _remember_owner_state_locked(owner_task_id):
    _refresh_rate_metrics_locked(_state)
    _owner_states.pop(owner_task_id, None)
    _owner_states[owner_task_id] = copy.deepcopy(_state)
    running_owner = _state.get('owner_task_id') if _state.get('running') else None
    while len(_owner_states) > _OWNER_FINAL_STATE_LIMIT:
        for completed_owner in list(_owner_states):
            if completed_owner != running_owner:
                _owner_states.pop(completed_owner, None)
                break
        else:
            break


def release_owner_state(owner_task_id):
    """Release one command owner's frozen state and consumed finished thread."""
    with _lock:
        _owner_states.pop(owner_task_id, None)
        thread = _owner_threads.get(owner_task_id)
        if thread is not None and not thread.is_alive():
            if _owner_threads.get(owner_task_id) is thread:
                _owner_threads.pop(owner_task_id, None)


def cancel():
    """Cooperative cancel — checked between files / passes (in-flight thumbnail batch finishes)."""
    with _lock:
        _state['running'] = False


def wait_for_stop(timeout=None):
    """Wait for the active convergence thread to finish its current safe boundary."""
    with _lock:
        thread = _run_thread
    if thread is None or thread is threading.current_thread():
        return thread is None
    thread.join(timeout=timeout)
    return not thread.is_alive()


def wait_for_owner_stop(owner_task_id, timeout=None):
    """Wait only for the convergence thread registered to one task owner."""
    with _lock:
        thread = _owner_threads.get(owner_task_id)
    if thread is None:
        return True
    if thread is threading.current_thread():
        return False
    thread.join(timeout=timeout)
    stopped = not thread.is_alive()
    if stopped:
        with _lock:
            if _owner_threads.get(owner_task_id) is thread:
                _owner_threads.pop(owner_task_id, None)
    return stopped


def request_owner_cancel(owner_task_id):
    """Signal only the executor currently registered to this command owner."""
    if not owner_task_id:
        return False
    with _lock:
        thread = _owner_threads.get(owner_task_id)
        if (_state.get('owner_task_id') != owner_task_id or not _state['running']
                or thread is None or not thread.is_alive()):
            return False
        _state['running'] = False
        return True


def cancel_and_wait(timeout=None, owner_task_id=None):
    if owner_task_id is None:
        cancel()
        return wait_for_stop(timeout=timeout)
    request_owner_cancel(owner_task_id)
    return wait_for_owner_stop(owner_task_id, timeout=timeout)


def _image_universe(include_video: bool = False) -> dict:
    """{file_id: (absolute_path, relative_path, extension, file_type)}.

    Defaults to file_type='image'. The thumbnail dimension may pass
    include_video=True so videos and GIFs enter the queue and get thumbnails
    too (they used to be silently skipped because the query was image-only).
    """
    from models.database import get_engine
    from services.security import source_relative_path
    from sqlalchemy import text
    eng = get_engine()
    type_clause = "IN ('image', 'video', 'gif')" if include_video else "= 'image'"
    with eng.connect() as conn:
        rows = conn.execute(text(
            "SELECT id, relative_path, extension, file_type "
            "FROM files WHERE file_type %s" % type_clause
        )).fetchall()
    return {
        int(r[0]): (source_relative_path(r[1]), r[1], r[2], r[3])
        for r in rows
    }


def _natural_path_key(path):
    parts = re.split(r'[\\/]+', path or '')
    key = []
    for part in parts:
        if not part:
            continue
        key.append([int(piece) if piece.isdigit() else piece.casefold()
                    for piece in re.split(r'(\d+)', part)])
    return key


_NATURAL_PATH_KEY_DIR_CACHE = {}


def _cached_natural_path_key(path):
    """Natural-sort key with shared-directory prefix reuse for large libraries.

    The directory part of a path is parsed once per distinct parent and then
    reused, because large libraries share a small number of folders. Returns
    exactly the same value as _natural_path_key for every input.
    """
    raw = path or ''
    slash = raw.replace('\\', '/')
    last = slash.rfind('/')
    if last < 0:
        return _natural_path_key(raw)
    parent = slash[:last]
    parent_key = _NATURAL_PATH_KEY_DIR_CACHE.get(parent)
    if parent_key is None:
        parent_key = _natural_path_key(parent)
        _NATURAL_PATH_KEY_DIR_CACHE[parent] = parent_key
    tail = slash[last + 1:]
    if not tail:
        return parent_key
    tail_key = _natural_path_key(tail)
    return parent_key + tail_key


def _file_sort_stats(file_ids):
    ids = [int(fid) for fid in file_ids or []]
    if not ids:
        return {}
    from models.database import get_engine
    from sqlalchemy import bindparam, text

    stmt = text(
        "SELECT id, size, modified_time FROM files WHERE id IN :ids"
    ).bindparams(bindparam("ids", expanding=True))
    stats = {}
    eng = get_engine()
    with eng.connect() as conn:
        for start in range(0, len(ids), 500):
            rows = conn.execute(stmt, {"ids": ids[start:start + 500]}).fetchall()
            for row in rows:
                stats[int(row[0])] = {"size": row[1], "modified_time": row[2]}
    return stats


def _sort_scalar(value, numeric=False):
    if value is None:
        return (1, 0)
    if numeric:
        try:
            return (0, int(value))
        except (TypeError, ValueError):
            return (0, 0)
    if hasattr(value, "timestamp"):
        return (0, value.timestamp())
    return (0, str(value))


def _ordered_file_ids(file_ids, universe, read_order='path'):
    from services import source_read_policy

    ids = list(file_ids or [])
    order = source_read_policy.normalize_read_order(read_order)

    def rel(fid):
        meta = universe.get(fid) or ()
        return meta[1] if len(meta) > 1 and meta[1] else str(fid)

    if order in ('path', 'leaf-folder'):
        return sorted(ids, key=lambda fid: (_cached_natural_path_key(rel(fid)), int(fid)))
    if order == 'name':
        return sorted(ids, key=lambda fid: (_cached_natural_path_key(os.path.basename(rel(fid))), int(fid)))
    stats = _file_sort_stats(ids)
    if order == 'mtime':
        return sorted(ids, key=lambda fid: (
            _sort_scalar((stats.get(int(fid)) or {}).get("modified_time")),
            _cached_natural_path_key(rel(fid)),
            int(fid),
        ))
    if order == 'size':
        return sorted(ids, key=lambda fid: (
            _sort_scalar((stats.get(int(fid)) or {}).get("size"), numeric=True),
            _cached_natural_path_key(rel(fid)),
            int(fid),
        ))
    return ids


def _converge_limit():
    raw = (os.environ.get('AISMART_CONVERGE_LIMIT') or '').strip()
    if not raw:
        return 0
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning("Ignoring invalid AISMART_CONVERGE_LIMIT=%r", raw)
        return 0


def _tag_target_limit():
    raw = (os.environ.get('AISMART_TAG_TARGET_LIMIT') or '').strip()
    if not raw:
        return 0
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning("Ignoring invalid AISMART_TAG_TARGET_LIMIT=%r", raw)
        return 0


def _tag_rerun_anchor():
    raw = (os.environ.get('AISMART_TAG_RERUN_STARTED_AT') or '').strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(
            'AISMART_TAG_RERUN_STARTED_AT must be a positive timestamp'
        ) from exc
    if not math.isfinite(value) or value <= 0:
        raise ValueError('AISMART_TAG_RERUN_STARTED_AT must be a positive timestamp')
    return raw, value


def _tag_rerun_started_at():
    anchor = _tag_rerun_anchor()
    return anchor[1] if anchor is not None else None


def _full_rerun_dimension(scopes):
    selected = [
        dimension for dimension, scope in (scopes or {}).items()
        if dimension in FULL_RERUN_DIMENSIONS and scope == 'all'
    ]
    if not selected:
        return None
    if len(selected) != 1 or len(scopes or {}) != 1:
        raise ValueError(
            'full rerun requires exactly one enabled WD, RAM, or Scene dimension'
        )
    return selected[0]


def _full_rerun_code_signature():
    repository = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for relative in _FULL_RERUN_CODE_FILES:
        data = (repository / relative).read_bytes()
        digest.update(relative.encode('utf-8'))
        digest.update(b'\0')
        digest.update(hashlib.sha256(data).digest())
    return 'sha256:' + digest.hexdigest()


def _full_rerun_universe_fingerprint(universe):
    digest = hashlib.sha256()
    for file_id in sorted(int(value) for value in universe):
        meta = universe[file_id]
        payload = [file_id]
        payload.extend(str(value or '') for value in tuple(meta)[1:4])
        encoded = json.dumps(
            payload, ensure_ascii=False, separators=(',', ':'),
        ).encode('utf-8')
        digest.update(len(encoded).to_bytes(8, 'big'))
        digest.update(encoded)
    return {'count': len(universe), 'sha256': digest.hexdigest()}


def _full_rerun_manifest_document(dimension, anchor_text, universe, current_signature):
    from services import processing_settings
    from services.tag_store import tag_store_path

    source = {'tags_wd': 'wd', 'tags_ram': 'ram', 'scene': 'scene'}[dimension]

    def resolved(value):
        return os.path.realpath(os.path.abspath(value))

    return {
        'schema_version': FULL_RERUN_MANIFEST_SCHEMA_VERSION,
        'dimension': dimension,
        'rerun_anchor': anchor_text,
        'generation_signature': current_signature,
        'input_source': processing_settings.get_dimension_input_source(dimension),
        'target_universe': _full_rerun_universe_fingerprint(universe),
        'code_signature': _full_rerun_code_signature(),
        'profile': {
            'name': str(config.CURRENT_PROFILE),
            'database_profile': str(config.DATABASE_PROFILE),
            'source_dir': resolved(config.SOURCE_DIR),
            'database_dir': resolved(config.DATABASE_DIR),
            'files_db': resolved(config.DATABASE_PATH),
            'tag_store': resolved(tag_store_path(source)),
            'artifact_signature_db': resolved(
                config.SIG_DB_PATHS.get(dimension, config.ARTIFACT_SIG_DB_PATH)
            ),
        },
    }


def build_full_rerun_manifest(scopes, pipeline_overrides=None, universe=None):
    """Build the deterministic document that a formal full rerun must retain."""
    from services import pipeline_config, processing_settings, signatures

    dimension = _full_rerun_dimension(scopes)
    if dimension is None:
        raise ValueError('full rerun manifest requires scope=all')
    anchor = _tag_rerun_anchor()
    if anchor is None:
        raise ValueError('full rerun anchor is required')
    token = None
    try:
        source_overrides = pipeline_config.explicit_source_overrides(
            pipeline_overrides or {}
        )
        if source_overrides:
            token = processing_settings.set_runtime_dimension_input_sources(
                source_overrides
            )
        current = signatures.current_signatures()
        target_universe = (
            _image_universe(include_video=('thumbnail' in scopes))
            if universe is None else dict(universe)
        )
        return _full_rerun_manifest_document(
            dimension, anchor[0], target_universe, current[dimension]
        )
    finally:
        if token is not None:
            processing_settings.reset_runtime_dimension_input_sources(token)


def _search_batch_size(value=None):
    if value is None:
        raw = os.environ.get("AISMART_SEARCH_BATCH", "")
    else:
        raw = value
    try:
        return min(64, max(1, int(raw or 8)))
    except (TypeError, ValueError):
        return 8


def _scene_batch_size(value=None):
    if value is None:
        raw = os.environ.get("AISMART_SCENE_BATCH", "")
    else:
        raw = value
    try:
        return min(64, max(1, int(raw or 32)))
    except (TypeError, ValueError):
        return 32


def _fanout_worker_count():
    raw = os.environ.get("AISMART_FANOUT_WORKERS") or os.environ.get("AISMART_MAX_WORKERS") or ""
    default = min(24, max(8, (os.cpu_count() or 8) // 2))
    try:
        return max(1, int(raw)) if str(raw).strip() else default
    except (TypeError, ValueError):
        return default


def _source_reader_count():
    raw = os.environ.get("AISMART_SOURCE_READ_WORKERS", "2")
    try:
        return max(1, min(8, int(raw or 2)))
    except (TypeError, ValueError):
        return 2


def _remote_infer_queue_depth(workloads):
    from services import gpu_remote_inference

    return gpu_remote_inference.recommended_queue_depth(workloads)


def _source_prefetch_count():
    raw = os.environ.get("AISMART_SOURCE_PREFETCH_FILES", "256")
    try:
        return max(1, int(raw or 256))
    except (TypeError, ValueError):
        return 256


def _source_prefetch_bytes():
    raw_mb = os.environ.get("AISMART_SOURCE_PREFETCH_MB", "512")
    try:
        return max(1, int(raw_mb or 512)) * 1024 * 1024
    except (TypeError, ValueError):
        return 512 * 1024 * 1024


class _ReadAheadBuffer:
    def __init__(self, max_files, max_bytes):
        import queue
        import threading

        self._queue = queue.Queue(maxsize=max_files)
        self._max_bytes = int(max_bytes)
        self._inflight_bytes = 0
        self._leased_bytes = {}
        self._threading = threading
        self._cond = threading.Condition()

    def _reservation_bytes(self, byte_count):
        byte_count = max(0, int(byte_count or 0))
        return min(byte_count, self._max_bytes)

    def reserve(self, byte_count):
        reservation = self._reservation_bytes(byte_count)
        with self._cond:
            while reservation and self._inflight_bytes and self._inflight_bytes + reservation > self._max_bytes:
                self._cond.wait(timeout=0.5)
            self._inflight_bytes += reservation
        return reservation

    def cancel_reservation(self, reservation):
        reservation = max(0, int(reservation or 0))
        if not reservation:
            return
        with self._cond:
            self._inflight_bytes -= reservation
            self._cond.notify_all()

    def put(self, item, byte_count=0, reservation=None):
        if reservation is None:
            reservation = self.reserve(byte_count)
        try:
            self._queue.put((item, reservation))
        except Exception:
            self.cancel_reservation(reservation)
            raise

    def get(self):
        item, reservation = self._queue.get()
        if reservation:
            thread_id = self._threading.get_ident()
            with self._cond:
                self._leased_bytes[thread_id] = reservation
        return item

    def task_done(self):
        try:
            self._queue.task_done()
        finally:
            thread_id = self._threading.get_ident()
            with self._cond:
                reservation = self._leased_bytes.pop(thread_id, 0)
                if reservation:
                    self._inflight_bytes -= reservation
                    self._cond.notify_all()


def _adopt_existing_artifacts_as_current_signatures(scopes, universe, cur):
    """Backfill missing current signatures from existing thumbnail/face artifacts.

    This lets stale_missing resume from previously completed work even if artifact_sig rows were
    never recorded for those historical artifacts. Existing signature rows are preserved.
    """
    from services import signature_store

    requested = {dim for dim, scope in (scopes or {}).items() if scope == "stale_missing"}
    if not requested:
        return

    universe_ids = {int(fid) for fid in (universe or {})}

    if "face" in requested:
        from services import face_progress
        face_current = signature_store.current_file_ids("face", cur["face"]) & universe_ids
        scan_current = face_progress.scanned_file_ids(cur["face"]) & universe_ids
        rows = [(fid, "face", cur["face"]) for fid in (scan_current - face_current)]
        if rows:
            signature_store.record_signatures_batch(rows)

    if "search" in requested:
        search_present = signature_store.present_file_ids("search") & universe_ids
        if len(search_present) < len(universe_ids):
            from services.image_search import feature_file_ids_for_signature
            durable_ids = feature_file_ids_for_signature(
                cur["search"], config.ITOI_PARQUET_PATH
            ) & universe_ids
            rows = [
                (fid, "search", cur["search"])
                for fid in durable_ids - search_present
            ]
            if rows:
                signature_store.record_signatures_batch(rows)


def _thumbnail_present_file_ids(universe):
    """Map physical thumbnail keys to active file ids without reading BLOB data."""
    from pathlib import Path
    from services.thumb_store import make_thumbnail_key

    thumb_path = Path(config.THUMBNAIL_DB_PATH)
    if not thumb_path.is_file() or thumb_path.stat().st_size == 0:
        return set()
    connection = sqlite3.connect(
        thumb_path.resolve().as_uri() + "?mode=ro", uri=True, timeout=30
    )
    try:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        if "thumbnails" not in tables:
            return set()
        keys = {
            row[0]
            for row in connection.execute(
                "SELECT key FROM thumbnails"
            )
        }
    finally:
        connection.close()
    return {
        int(file_id)
        for file_id, meta in (universe or {}).items()
        if meta and len(meta) > 1 and make_thumbnail_key(meta[1]) in keys
    }


def _dimension_batch(pipeline_overrides, dimension):
    raw = ((pipeline_overrides or {}).get(dimension) or {}).get("batch")
    if raw is None:
        return None
    try:
        return max(1, int(raw))
    except (TypeError, ValueError):
        return None


def _face_service_available():
    try:
        from services import face_remote_inference
        if face_remote_inference.enabled():
            face_remote_inference.preflight()
            return True
        from services import remote_compute as _rc
        if _rc.should_try_remote("face"):
            if _rc._candidate_targets("face"):
                return True
            if _rc.is_remote_only("face"):
                logger.warning("remote face service unavailable in remote_only mode")
                return False
        from services.face_recognition import get_face_service
        get_face_service().ensure_loaded()
        return True
    except Exception as e:
        logger.warning("face service unavailable; skipping face dimension for this run: %s", e)
        return False


def _thumb_sig_chunk_size() -> int:
    """Chunk size for thumbnail persistence (files per DB checkpoint)."""
    from services.thumbnail_persistence import thumbnail_batch_size

    return thumbnail_batch_size()


def _iter_prefetched_media_inputs(
    file_ids,
    universe,
    thumb_store,
    should_stop,
    chunk_size=512,
    *,
    read_original_bytes=True,
):
    """Prefetch media inputs in chunks of 512 via ThumbnailStore.load_many(..., populate_cache=False)."""
    from itertools import islice
    from services.thumb_store import make_thumbnail_key

    it = iter(file_ids or ())
    eff_chunk = max(1, int(chunk_size or 256))
    while True:
        if should_stop is not None and should_stop():
            return
        chunk = list(islice(it, eff_chunk))
        if not chunk:
            return
        if thumb_store is not None:
            key_by_fid = {}
            keys_to_load = []
            for fid in chunk:
                meta = universe.get(fid)
                if meta and len(meta) > 1 and meta[1]:
                    key = make_thumbnail_key(meta[1])
                    key_by_fid[fid] = key
                    keys_to_load.append(key)
            loaded = {}
            if keys_to_load:
                load_many_fn = getattr(thumb_store, 'load_many', None)
                if callable(load_many_fn):
                    loaded = load_many_fn(keys_to_load, populate_cache=False) or {}
                else:
                    load_fn = getattr(thumb_store, 'load', None)
                    if callable(load_fn):
                        for key in dict.fromkeys(keys_to_load):
                            val = load_fn(key)
                            if val and val[0]:
                                loaded[key] = val
            for fid in chunk:
                if should_stop is not None and should_stop():
                    return
                meta = universe.get(fid)
                if not meta:
                    yield (fid, meta, FileNotFoundError('missing file metadata'), True)
                    continue
                key = key_by_fid.get(fid)
                if not key:
                    yield (fid, meta, FileNotFoundError('missing thumbnail key'), True)
                    continue
                entry = loaded.get(key)
                data = entry[0] if isinstance(entry, tuple) else entry
                if not data:
                    yield (fid, meta, FileNotFoundError('missing thumbnail'), True)
                    continue
                raw = bytes(data) if not isinstance(data, bytes) else data
                yield (fid, meta, raw, True)
        else:
            for fid in chunk:
                if should_stop is not None and should_stop():
                    return
                meta = universe.get(fid)
                if not meta:
                    yield (fid, meta, FileNotFoundError('missing file metadata'), False)
                    continue
                if not meta[0] or not os.path.isfile(meta[0]):
                    yield (fid, meta, FileNotFoundError('missing original'), False)
                    continue
                if not read_original_bytes:
                    yield (fid, meta, meta[0], False)
                    continue
                try:
                    with open(meta[0], 'rb') as fh:
                        raw = fh.read()
                    if not raw:
                        raise ValueError('empty_image_payload')
                    yield (fid, meta, raw, False)
                except Exception as exc:
                    yield (fid, meta, exc, False)


def _regen_thumbnails(file_ids, universe, thumb_sig, state):
    """Overwrite-regenerate the given files' thumbnails (current params) + record the signature.

    Chunked persistence: each N files (default 100, env AISMART_THUMB_SIG_CHUNK) are
    generated, then their files.db markers and signatures are durably committed.
    An interruption loses at most the in-flight chunk; already-committed chunks survive
    and are skipped by the next stale_missing planning.
    """
    total = len(file_ids or [])
    if total == 0:
        return
    from services.thumbnail_persistence import run_thumbnail_records

    records = []
    skipped = 0
    for fid in file_ids:
        meta = universe.get(fid)
        if not meta:
            skipped += 1
            continue
        abs_path, rel, ext, ftype = meta
        if not rel:
            skipped += 1
            continue
        records.append({
            'id': int(fid), 'file_id': int(fid), 'absolute_path': abs_path or '',
            'relative_path': rel, 'extension': ext, 'file_type': ftype,
            'has_thumbnail': 0,
        })

    reported_done = 0
    if skipped:
        with _lock:
            state['done'] = int(state.get('done') or 0) + skipped
            _bump_dimension_progress_locked(state, 'thumbnail', done=skipped, errors=skipped)

    def _progress(done, _total, _success):
        nonlocal reported_done
        new_done = max(0, int(done or 0))
        delta = new_done - reported_done
        if delta > 0:
            reported_done = new_done
            with _lock:
                state['done'] = int(state.get('done') or 0) + delta
                _bump_dimension_progress_locked(state, 'thumbnail', done=delta)

    result = run_thumbnail_records(
        records,
        signature=thumb_sig,
        overwrite=True,
        should_cancel=lambda: not state.get('running'),
        progress_callback=_progress,
    )
    final_processed = max(0, int(result.get('processed', 0) or 0))
    rem_done = final_processed - reported_done
    succ = int(result.get('success', 0) or 0)
    fail = int(result.get('failed', 0) or 0)
    with _lock:
        if rem_done:
            state['done'] = int(state.get('done') or 0) + rem_done
        state['success'] += succ
        state['errors'] += fail + skipped
        _bump_dimension_progress_locked(
            state, 'thumbnail', done=rem_done, success=succ, errors=fail
        )
        if result.get('status') == 'failed':
            details = result.get('error_summary') or []
            failure = details[0] if details else {}
            code = failure.get('error_code', 'thumbnail_checkpoint_failed')
            state['fatal_error'] = {
                'dimension': 'thumbnail',
                'error_code': code,
                'message': failure.get('error') or '缩略图批次未能提交；未推进检查点。',
                'detail': details,
                'recoverable': code != 'thumbnail_worker_access_denied',
            }


def _run_tag_dimension(dimension, file_ids, universe, state):
    """Re-run WD or RAM on the given files (taggers read the current thumbnail + record the sig)."""
    from services import gpu_remote_inference
    from services.ondemand_pipeline import (
        _load_tagging_image,
        _persist_remote_tag_batch,
        _remote_tag_pairs_batch,
        _run_ram_tagger,
        _run_wd_tagger,
    )
    runner = _run_wd_tagger if dimension == 'tags_wd' else _run_ram_tagger
    with _lock:
        state['current_dimension'] = dimension
        state['status_text'] = f'{dimension} 重打 {len(file_ids)} 张...'

    from services import remote_compute as _rc
    _rc_workload = 'wd' if dimension == 'tags_wd' else 'ram'
    if not gpu_remote_inference.enabled() and _rc.should_try_remote(_rc_workload):
        if not _rc._candidate_targets(_rc_workload):
            if _rc.is_remote_only(_rc_workload):
                with _lock:
                    state['fatal_error'] = {
                        'dimension': dimension,
                        'error_code': 'remote_compute_unavailable',
                        'message': f'远程算力节点不可用（{_rc_workload} 当前为仅远程模式，已暂停且保留检查点）',
                        'recoverable': True,
                    }
                return
            logger.warning("远程 %s 节点不可用，降级本地打标", _rc_workload)
        else:
            thumb_store = None
            if _dimension_source(dimension) == 'thumbnail':
                from services.thumb_store import get_thumb_store
                thumb_store = get_thumb_store()
            byte_cap = int(getattr(_rc, 'REMOTE_JSON_BATCH_MAX_BYTES', 24 * 1024 * 1024))
            all_fids = list(file_ids)
            completed_fids = set()
            cursor = 0
            fell_back = False

            def _iter_tag_batches(window_fids, batch_limit):
                payloads, exts, valid_fids = [], [], []
                batch_bytes = 0
                for fid, meta, raw_or_exc, _is_thumb in _iter_prefetched_media_inputs(
                    window_fids,
                    universe,
                    thumb_store,
                    lambda: not state['running'],
                    chunk_size=512,
                ):
                    if isinstance(raw_or_exc, BaseException):
                        completed_fids.add(fid)
                        with _lock:
                            state['errors'] += 1
                            state['done'] += 1
                            _bump_dimension_progress_locked(state, dimension, done=1, errors=1)
                        continue
                    raw = raw_or_exc
                    if payloads and (len(payloads) >= batch_limit or (batch_bytes + len(raw)) > byte_cap):
                        yield (valid_fids, payloads, exts)
                        payloads, exts, valid_fids = [], [], []
                        batch_bytes = 0
                    payloads.append(raw)
                    exts.append(meta[2] if meta and len(meta) > 2 else '.jpg')
                    valid_fids.append(fid)
                    batch_bytes += len(raw)
                    if len(payloads) >= batch_limit or batch_bytes >= byte_cap:
                        yield (valid_fids, payloads, exts)
                        payloads, exts, valid_fids = [], [], []
                        batch_bytes = 0
                if payloads:
                    yield (valid_fids, payloads, exts)

            pending_tag_persist = []

            def _flush_tag_persist():
                if not pending_tag_persist:
                    return
                to_write = list(pending_tag_persist)
                pending_tag_persist.clear()
                _persist_remote_tag_batch(dimension, to_write)
                completed_fids.update(fid for fid, _ in to_write)
                with _lock:
                    state['success'] += len(to_write)
                    state['done'] += len(to_write)
                    _bump_dimension_progress_locked(
                        state, dimension, done=len(to_write), success=len(to_write)
                    )

            try:
                while cursor < len(all_fids) and state['running']:
                    hdd_gpu_event = getattr(_lane_context, 'hdd_gpu_active_event', None)
                    throttled = bool(
                        getattr(_lane_context, 'lane', None) == 'nvme_gpu'
                        and hdd_gpu_event is not None
                        and hdd_gpu_event.is_set()
                    )
                    pipe = _resolve_lane_remote_pipeline_settings(_rc_workload)
                    tag_batch_size = max(1, min(128, int(pipe['batch_size'])))
                    if throttled:
                        step = max(64, tag_batch_size * max(1, int(pipe['concurrency'])) * 2)
                        window_fids = all_fids[cursor:cursor + step]
                        cursor += len(window_fids)
                    else:
                        window_fids = all_fids[cursor:]
                        cursor = len(all_fids)
                    with _lock:
                        state['status_text'] = (
                            f'{dimension} {len(all_fids)} files '
                            f'(remote concurrency={pipe["concurrency"]}, batch={tag_batch_size})...'
                        )
                    for (valid_fids, _payloads, _exts), out_items in _rc.pipelined_remote_batches(
                        _iter_tag_batches(window_fids, tag_batch_size),
                        lambda b: _rc.remote_infer_ai(b[1], [_rc_workload], extensions=b[2]),
                        concurrency=pipe['concurrency'],
                        should_cancel=lambda: not state['running'],
                    ):
                        item_errors = 0
                        for fid, item in zip(valid_fids, out_items):
                            slot = item.get(_rc_workload) or {}
                            if slot.get('error_code'):
                                item_errors += 1
                                completed_fids.add(fid)
                                continue
                            raw_tags = slot.get('tags') or []
                            pairs = [(str(t['name']), float(t['score'])) for t in raw_tags if t.get('name')]
                            pending_tag_persist.append((fid, pairs))
                        if item_errors:
                            with _lock:
                                state['errors'] += item_errors
                                state['done'] += item_errors
                                _bump_dimension_progress_locked(
                                    state, dimension, done=item_errors, errors=item_errors
                                )
                        if len(pending_tag_persist) >= 256:
                            _flush_tag_persist()
                    _flush_tag_persist()
            except _rc.RemoteComputeUnavailable as exc:
                _flush_tag_persist()
                if _rc.is_remote_only(_rc_workload):
                    with _lock:
                        state['fatal_error'] = {
                            'dimension': dimension,
                            'error_code': 'remote_compute_unavailable',
                            'message': str(exc),
                            'recoverable': True,
                        }
                    return
                logger.warning("远程 %s 批次中断，剩余降级本地: %s", _rc_workload, exc)
                file_ids = [fid for fid in all_fids if fid not in completed_fids]
                fell_back = True
            if not fell_back:
                return

    if gpu_remote_inference.enabled():
        import queue

        workload = 'wd' if dimension == 'tags_wd' else 'ram'
        batch_size = 32 if workload == 'wd' else 64
        persistence_target_items = 128 if workload == 'wd' else batch_size

        def record_stage_timing(stage, elapsed_ms, item_count):
            with _lock:
                metrics = state.setdefault('tag_pipeline_timings', {})
                metrics[f'{stage}_batches'] = int(
                    metrics.get(f'{stage}_batches', 0)
                ) + 1
                metrics[f'{stage}_items'] = int(
                    metrics.get(f'{stage}_items', 0)
                ) + int(item_count)
                metrics[f'{stage}_ms'] = float(
                    metrics.get(f'{stage}_ms', 0.0)
                ) + max(0.0, float(elapsed_ms))

        def record_worker_timing(values):
            if not isinstance(values, dict):
                return
            valid = {
                str(name): float(value)
                for name, value in values.items()
                if isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(float(value))
                and float(value) >= 0.0
            }
            if not valid:
                return
            with _lock:
                metrics = state.setdefault('tag_pipeline_timings', {})
                metrics['worker_timing_batches'] = int(
                    metrics.get('worker_timing_batches', 0)
                ) + 1
                for name, value in valid.items():
                    key = (
                        f'{name}_ms'
                        if name.startswith('worker_')
                        else f'worker_{name}_ms'
                    )
                    metrics[key] = float(metrics.get(key, 0.0)) + value

        def record_persistence_timing(values):
            if not isinstance(values, dict):
                return
            valid = {
                str(name): float(value)
                for name, value in values.items()
                if isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(float(value))
                and float(value) >= 0.0
            }
            if not valid:
                return
            with _lock:
                metrics = state.setdefault('tag_pipeline_timings', {})
                for name, value in valid.items():
                    key = f'persistence_{name}'
                    if name.endswith('_ms'):
                        metrics[key] = float(metrics.get(key, 0.0)) + value
                    else:
                        metrics[key] = int(metrics.get(key, 0)) + int(value)

        def record_wait_timing(stage, elapsed_ms):
            with _lock:
                metrics = state.setdefault('tag_pipeline_timings', {})
                metrics[f'{stage}_batches'] = int(
                    metrics.get(f'{stage}_batches', 0)
                ) + 1
                metrics[f'{stage}_ms'] = float(
                    metrics.get(f'{stage}_ms', 0.0)
                ) + max(0.0, float(elapsed_ms))

        def record_queue_peak(stage, size):
            with _lock:
                metrics = state.setdefault('tag_pipeline_timings', {})
                key = f'{stage}_queue_peak'
                metrics[key] = max(int(metrics.get(key, 0)), int(size))

        with _lock:
            metrics = state.setdefault('tag_pipeline_timings', {})
            metrics.setdefault('persistence_backpressure_events', 0)
            metrics.setdefault('persistence_backpressure_ms', 0.0)
            metrics['persistence_target_items'] = persistence_target_items

        def prepare_batch(start):
            timing_started = time.perf_counter()
            prepared = []
            records = []
            for fid in file_ids[start:start + batch_size]:
                meta = universe.get(fid)
                if not meta or not meta[0]:
                    with _lock:
                        state['done'] += 1
                        _bump_dimension_progress_locked(state, dimension, done=1, errors=1)
                        _record_input_source(state, dimension, 'load_failures')
                    continue
                records.append((fid, meta))
            prefetch_started = time.perf_counter()
            prefetched_items = 0
            try:
                from services import processing_settings
                if (
                    processing_settings.get_dimension_input_source(dimension)
                    == processing_settings.INPUT_THUMBNAIL
                ):
                    from services.thumb_store import get_thumb_store, make_thumbnail_key
                    keys = [
                        make_thumbnail_key(meta[1])
                        for _fid, meta in records if len(meta) > 1 and meta[1]
                    ]
                    prefetched_items = len(keys)
                    get_thumb_store().load_many(keys)
            except Exception as exc:
                logger.debug("%s thumbnail batch prefetch failed: %s", dimension, exc)
            record_stage_timing(
                'thumbnail_prefetch',
                (time.perf_counter() - prefetch_started) * 1000.0,
                prefetched_items,
            )
            image_load_started = time.perf_counter()
            for fid, meta in records:
                try:
                    relative_path = meta[1] if len(meta) > 1 else None
                    image, input_source = _load_tagging_image(
                        fid, meta[0], dimension=dimension, relative_path=relative_path,
                        return_source=True,
                    )
                    with _lock:
                        _record_input_source(state, dimension, input_source)
                    prepared.append((fid, meta[0], image))
                except Exception as exc:
                    with _lock:
                        state['done'] += 1
                        state['errors'] += 1
                        _bump_dimension_progress_locked(state, dimension, done=1, errors=1)
                        _record_input_source(state, dimension, 'load_failures')
                    logger.debug("%s image load failed file_id=%d: %s", dimension, fid, exc)
            record_stage_timing(
                'image_load',
                (time.perf_counter() - image_load_started) * 1000.0,
                len(prepared),
            )
            record_stage_timing(
                'prepare',
                (time.perf_counter() - timing_started) * 1000.0,
                len(prepared),
            )
            return prepared

        def infer_batch(prepared):
            timing_started = time.perf_counter()
            request_images = [item[2] for item in prepared]
            if len(request_images) < batch_size:
                request_images.extend(
                    [request_images[-1]] * (batch_size - len(request_images))
                )
            try:
                return _remote_tag_pairs_batch(
                    request_images, workload, timing_sink=record_worker_timing
                )[:len(prepared)]
            finally:
                record_stage_timing(
                    'inference',
                    (time.perf_counter() - timing_started) * 1000.0,
                    len(prepared),
                )

        def resolve_inference(future, prepared):
            try:
                pair_batches = future.result()
            except Exception as exc:
                with _lock:
                    state['done'] += len(prepared)
                    state['errors'] += len(prepared)
                    _bump_dimension_progress_locked(
                        state, dimension, done=len(prepared), errors=len(prepared)
                    )
                    state['fatal_error'] = {
                        'dimension': dimension,
                        'error_code': 'remote_tag_batch_failed',
                        'threshold': 2,
                        'recoverable': True,
                    }
                    state['status_text'] = (
                        f'stopped: {dimension} remote batch failed after bounded retries'
                    )
                logger.warning("%s remote batch failed size=%d: %s", dimension, len(prepared), exc)
                return None
            if not state['running']:
                return None
            return pair_batches

        persistence_failed = threading.Event()
        infer_queue_depth = _remote_infer_queue_depth([workload])
        persistence_queue = queue.Queue(maxsize=infer_queue_depth)
        persistence_sentinel = object()

        def persist_inference(persist_items):
            if not state['running']:
                return False
            timing_started = time.perf_counter()
            persist_error = None
            for attempt in range(1, 3):
                try:
                    _persist_remote_tag_batch(
                        dimension, persist_items,
                        timing_sink=record_persistence_timing,
                    )
                    persist_error = None
                    break
                except Exception as exc:
                    persist_error = exc
                    with _lock:
                        state['tag_persistence_retries'] = int(
                            state.get('tag_persistence_retries') or 0
                        ) + 1
                    logger.warning(
                        "%s remote batch persistence attempt %d/2 failed size=%d: %s",
                        dimension, attempt, len(persist_items), exc,
                    )
            if persist_error is not None:
                with _lock:
                    state['done'] += len(persist_items)
                    state['errors'] += len(persist_items)
                    _bump_dimension_progress_locked(
                        state, dimension, done=len(persist_items), errors=len(persist_items)
                    )
                    state['fatal_error'] = {
                        'dimension': dimension,
                        'error_code': 'tag_persistence_failed',
                        'threshold': 2,
                        'recoverable': True,
                    }
                    state['status_text'] = (
                        f'stopped: {dimension} persistence failed twice'
                    )
                logger.warning(
                    "%s remote batch persistence stopped size=%d: %s",
                    dimension, len(persist_items), persist_error,
                )
                persistence_failed.set()
                record_stage_timing(
                    'persistence',
                    (time.perf_counter() - timing_started) * 1000.0,
                    len(persist_items),
                )
                return False
            with _lock:
                state['done'] += len(persist_items)
                state['success'] += len(persist_items)
                _bump_dimension_progress_locked(
                    state, dimension, done=len(persist_items), success=len(persist_items)
                )
            record_stage_timing(
                'persistence',
                (time.perf_counter() - timing_started) * 1000.0,
                len(persist_items),
            )
            return True

        def persistence_worker():
            pending_batches = []
            pending_items = 0

            def flush_pending():
                nonlocal pending_batches, pending_items
                if not pending_batches:
                    return
                try:
                    if not persistence_failed.is_set() and state['running']:
                        persist_inference([
                            item
                            for batch in pending_batches
                            for item in batch
                        ])
                finally:
                    for _batch in pending_batches:
                        persistence_queue.task_done()
                    pending_batches = []
                    pending_items = 0

            while True:
                item = persistence_queue.get()
                if item is persistence_sentinel:
                    flush_pending()
                    persistence_queue.task_done()
                    return
                if pending_batches and pending_items + len(item) > persistence_target_items:
                    flush_pending()
                pending_batches.append(item)
                pending_items += len(item)
                if pending_items >= persistence_target_items:
                    flush_pending()

        source_workers = _source_reader_count()
        persistence_thread = threading.Thread(
            target=persistence_worker, name='remote-tag-persist', daemon=True,
        )
        persistence_thread.start()
        try:
            with (
                ThreadPoolExecutor(
                    max_workers=source_workers, thread_name_prefix='remote-tag-prepare'
                ) as prepare_pool,
                ThreadPoolExecutor(
                    max_workers=infer_queue_depth, thread_name_prefix='remote-tags'
                ) as infer_pool,
            ):
                next_start = 0
                preparing = {}
                scheduled = {}

                def fill_prepare_slots():
                    nonlocal next_start
                    while (
                        state['running']
                        and not persistence_failed.is_set()
                        and next_start < len(file_ids)
                        and len(preparing) < infer_queue_depth
                    ):
                        start = next_start
                        next_start += batch_size
                        preparing[prepare_pool.submit(prepare_batch, start)] = start
                        record_queue_peak('prepare', len(preparing))

                fill_prepare_slots()
                while (
                    state['running']
                    and not persistence_failed.is_set()
                    and (preparing or scheduled)
                ):
                    while (
                        state['running']
                        and not persistence_failed.is_set()
                        and len(scheduled) < infer_queue_depth
                        and preparing
                    ):
                        wait_started = time.perf_counter()
                        ready, _pending = wait(tuple(preparing), return_when=FIRST_COMPLETED)
                        record_wait_timing(
                            'prepare_wait', (time.perf_counter() - wait_started) * 1000.0,
                        )
                        prepared_future = min(ready, key=lambda item: preparing[item])
                        prepared = prepared_future.result()
                        del preparing[prepared_future]
                        fill_prepare_slots()
                        if prepared:
                            scheduled[infer_pool.submit(infer_batch, prepared)] = prepared
                            record_queue_peak('inference', len(scheduled))
                    if not scheduled:
                        fill_prepare_slots()
                        continue
                    wait_started = time.perf_counter()
                    ready, _pending = wait(tuple(scheduled), return_when=FIRST_COMPLETED)
                    record_wait_timing(
                        'inference_wait', (time.perf_counter() - wait_started) * 1000.0,
                    )
                    inference_future = min(
                        ready, key=lambda item: scheduled[item][0][0]
                    )
                    prepared = scheduled.pop(inference_future)
                    pair_batches = resolve_inference(inference_future, prepared)
                    if pair_batches is None:
                        return
                    persist_items = [
                        (fid, pairs) for (fid, _path, _image), pairs
                        in zip(prepared, pair_batches)
                    ]
                    queued = False
                    backpressure_started = None
                    backpressure_events = 0
                    while state['running'] and not persistence_failed.is_set():
                        try:
                            persistence_queue.put(
                                persist_items, timeout=0.05,
                            )
                            queued = True
                            record_queue_peak(
                                'persistence', max(1, persistence_queue.qsize()),
                            )
                            break
                        except queue.Full:
                            if backpressure_started is None:
                                backpressure_started = time.perf_counter()
                            backpressure_events += 1
                            continue
                    if backpressure_started is not None:
                        with _lock:
                            metrics = state.setdefault('tag_pipeline_timings', {})
                            metrics['persistence_backpressure_events'] = int(
                                metrics.get('persistence_backpressure_events', 0)
                            ) + backpressure_events
                            metrics['persistence_backpressure_ms'] = float(
                                metrics.get('persistence_backpressure_ms', 0.0)
                            ) + (time.perf_counter() - backpressure_started) * 1000.0
                    if not queued:
                        return
                    fill_prepare_slots()
        finally:
            persistence_queue.put(persistence_sentinel)
            persistence_queue.join()
            persistence_thread.join()
            with _lock:
                timing_summary = dict(state.get('tag_pipeline_timings') or {})
            if timing_summary:
                logger.info("%s numeric pipeline timings=%s", dimension, timing_summary)
        return

    from services.ondemand_pipeline import _prepare_local_tag_input
    from services.parallel_batches import ordered_parallel, worker_budget

    input_source = _dimension_source(dimension)
    workers = worker_budget('AISMART_LOCAL_TAG_PREP_WORKERS', 4, 8)
    if input_source == 'thumbnail' and file_ids:
        from services.thumb_store import get_thumb_store
        get_thumb_store()  # initialize the shared store before reader threads

    def prepare(fid):
        meta = universe.get(fid)
        if not meta or not meta[0]:
            return None
        return _prepare_local_tag_input(fid, meta[0], dimension=dimension,
                                        relative_path=meta[1], input_source=input_source)

    with ordered_parallel(file_ids, prepare, workers=workers,
                          stopped=lambda: not state['running'], name='tag-prepare',
                          discard=lambda value: value.close() if value is not None else None) as prepared:
        for fid, future in prepared:
            if not state['running']:
                break
            image = None
            item_ok = False
            item_err = False
            try:
                image = future.result()
                if image is None:
                    item_err = True
                    continue
                # Model inference and tag/SQLite write stay on one coordinator.
                runner(fid, universe[fid][0], overwrite=True, prepared_input=image)
                item_ok = True
                with _lock:
                    state['success'] += 1
            except FileNotFoundError as exc:
                item_err = True
                msg = str(exc)
                if any(token in msg for token in ('模型权重', '.onnx', '.pth')):
                    with _lock:
                        state['errors'] += 1
                        state['fatal_error'] = {
                            'dimension': dimension,
                            'error_code': f'{dimension}_model_unavailable',
                            'threshold': 1,
                            'message': msg,
                            'recoverable': False,
                        }
                        state['status_text'] = msg
                    logger.error('%s model weights missing; stopping: %s', dimension, msg)
                    break
                with _lock:
                    state['errors'] += 1
                logger.debug('%s local convergence failed file_id=%d (%s)',
                             dimension, fid, type(exc).__name__)
            except Exception as exc:
                item_err = True
                with _lock:
                    state['errors'] += 1
                logger.debug('%s local convergence failed file_id=%d (%s)',
                             dimension, fid, type(exc).__name__)
            finally:
                if image is not None:
                    image.close()
                with _lock:
                    state['done'] += 1
                    _bump_dimension_progress_locked(
                        state,
                        dimension,
                        done=1,
                        success=1 if item_ok else 0,
                        errors=1 if item_err else 0,
                    )



def _delete_faces_and_resync_persons(face_session, file_id: int) -> None:
    """Delete Face rows for one file and resync face_count/cover_face_id on affected Persons."""
    from datetime import datetime
    from models.database import Face, Person

    affected_rows = face_session.query(Face.person_id).filter(
        Face.file_id == file_id,
        Face.person_id.isnot(None),
    ).distinct().all()
    affected_pids = [row[0] for row in affected_rows if row[0] is not None]
    face_session.query(Face).filter_by(file_id=file_id).delete(synchronize_session=False)
    if not affected_pids:
        return
    face_session.flush()
    now = datetime.now()
    for pid in affected_pids:
        person = face_session.get(Person, pid)
        if person is None:
            continue
        count = face_session.query(Face.id).filter(Face.person_id == pid).count()
        person.face_count = count
        if count == 0:
            person.cover_face_id = None
        else:
            cover_ok = (
                person.cover_face_id is not None
                and face_session.query(Face.id).filter(
                    Face.id == person.cover_face_id,
                    Face.person_id == pid,
                ).first() is not None
            )
            if not cover_ok:
                best = face_session.query(Face.id).filter(
                    Face.person_id == pid
                ).order_by(Face.det_score.desc(), Face.id.asc()).first()
                person.cover_face_id = best[0] if best else None
        person.updated_time = now


def _clear_cuda_cache():
    import gc
    import sys
    gc.collect()
    try:
        torch = sys.modules.get('torch')
        if torch is None:
            return
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as e:
        logger.debug("clear cuda cache failed: %s", e)


def _release_dimension_resources(dimension):
    """Release GPU-heavy model state after a dimension has finished."""
    global _scene_cache
    try:
        if dimension in {'tags_wd', 'tags_ram'}:
            from services import gpu_remote_inference
            if gpu_remote_inference.enabled():
                return
        if dimension == 'tags_wd':
            from services.wd_tagger import unload_tagger
            unload_tagger()
        elif dimension == 'tags_ram':
            from services.ram_tagger import unload_ram_tagger
            unload_ram_tagger()
        elif dimension == 'scene':
            _scene_cache = None
        elif dimension == 'face':
            import services.face_recognition as face_recognition
            service = getattr(face_recognition, '_service_instance', None)
            if service is not None:
                service._app = None
                service._loaded = False
            face_recognition._service_instance = None
        elif dimension == 'search':
            import services.image_search as image_search
            engine = getattr(image_search, '_engine_instance', None)
            if engine is not None:
                engine._clip_model = None
                engine._clip_preprocess = None
                engine._clip_tokenizer = None
                engine._torch_model = None
                engine._transform = None
                engine._cnn_model = None
                engine._initialized = False
                engine._model_type = None
        else:
            return
    except Exception as e:
        logger.debug("release %s resources failed: %s", dimension, e)
    finally:
        _clear_cuda_cache()


def _release_dimensions(dimensions):
    for dimension in dimensions:
        _release_dimension_resources(dimension)


def _dimension_source(dimension):
    import services.processing_settings as ps
    return ps.get_dimension_input_source(dimension)


def _cleanup_temp(path):
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


def _thumbnail_temp_path(fid, meta, suffix='.png'):
    """Materialize the stored thumbnail to a temporary image path for path-only generators."""
    import io
    import tempfile
    from PIL import Image
    try:
        import pillow_avif  # noqa: F401
    except Exception:
        pass
    from services.thumb_store import get_thumb_store, make_thumbnail_key
    rel = meta[1] if meta else None
    if not rel:
        raise FileNotFoundError(f"missing relative_path for file_id={fid}")
    data, _mime = get_thumb_store().load(make_thumbnail_key(rel))
    if not data:
        raise FileNotFoundError(f"missing thumbnail for file_id={fid}")
    with Image.open(io.BytesIO(data)) as image, image.convert('RGB') as rgb:
        with tempfile.NamedTemporaryFile(prefix=f'aismart_{fid}_', suffix=suffix, delete=False) as tmp:
            path = tmp.name
        try:
            rgb.save(path)
        except BaseException:
            _cleanup_temp(path)
            raise
    return path


def _input_path_for_dimension(dimension, fid, meta, input_source=None):
    source = (
        _dimension_source(dimension)
        if input_source is None
        else input_source
    )
    if source != 'thumbnail':
        return meta[0], None
    tmp = _thumbnail_temp_path(fid, meta)
    return tmp, tmp


def _read_original_bytes(path):
    with open(path, 'rb') as fh:
        return fh.read()


def _fanout_thumbnail_from_bytes(fid, meta, file_bytes, thumb_sig):
    from services.thumbnail import generate_thumbnail

    abs_path, rel, ext, ftype = meta
    return generate_thumbnail(
        abs_path, rel, ext, ftype, src_data=file_bytes,
        overwrite=True, require_dimensions=True,
    )


def _persist_remote_face_batch(items_with_faces, face_sig, state=None):
    """Persist a batch of (fid, faces_out) remote face results in ONE SQLite commit."""
    import base64
    from datetime import datetime
    from models.database import get_faces_session, Face, FaceScan, Person
    from services import signature_store

    items = [(int(fid), list(faces_out or ())) for fid, faces_out in (items_with_faces or ())]
    if not items:
        return 0
    target_state = _state if state is None else state
    fids = [fid for fid, _ in items]
    total_faces = 0
    now_dt = datetime.now()
    now_ts = time.time()

    with _face_persistence_lock:
        session = get_faces_session()
        try:
            affected_rows = session.query(Face.person_id).filter(
                Face.file_id.in_(fids),
                Face.person_id.isnot(None),
            ).distinct().all()
            affected_pids = [row[0] for row in affected_rows if row[0] is not None]
            session.query(Face).filter(Face.file_id.in_(fids)).delete(synchronize_session=False)
            if affected_pids:
                session.flush()
                for pid in affected_pids:
                    person = session.get(Person, pid)
                    if person is None:
                        continue
                    count = session.query(Face.id).filter(Face.person_id == pid).count()
                    person.face_count = count
                    if count == 0:
                        person.cover_face_id = None
                    else:
                        cover_ok = (
                            person.cover_face_id is not None
                            and session.query(Face.id).filter(
                                Face.id == person.cover_face_id,
                                Face.person_id == pid,
                            ).first() is not None
                        )
                        if not cover_ok:
                            best = session.query(Face.id).filter(
                                Face.person_id == pid
                            ).order_by(Face.det_score.desc(), Face.id.asc()).first()
                            person.cover_face_id = best[0] if best else None
                    person.updated_time = now_dt

            existing_scans = {
                row.file_id: row
                for row in session.query(FaceScan).filter(FaceScan.file_id.in_(fids)).all()
            }
            for fid, faces_out in items:
                total_faces += len(faces_out)
                for f in faces_out:
                    bbox = f["bbox"]
                    emb_bytes = (
                        f["embedding"]
                        if isinstance(f.get("embedding"), (bytes, bytearray))
                        else base64.b64decode(f["embedding_b64"])
                    )
                    crop_bytes = (
                        f["crop"]
                        if isinstance(f.get("crop"), (bytes, bytearray))
                        else (base64.b64decode(f["crop_b64"]) if f.get("crop_b64") else b"")
                    )
                    session.add(Face(
                        file_id=fid,
                        bbox_x1=int(bbox[0]), bbox_y1=int(bbox[1]),
                        bbox_x2=int(bbox[2]), bbox_y2=int(bbox[3]),
                        det_score=float(f.get("det_score", 0.0)),
                        embedding=emb_bytes,
                        face_image=crop_bytes,
                        face_image_mime=str(f.get("crop_mime") or "image/jpeg"),
                        age=int(f.get("age") or 0),
                        gender=str(f.get("gender") or ""),
                        created_time=now_dt,
                    ))
                scan = existing_scans.get(fid)
                if scan is None:
                    scan = FaceScan(
                        file_id=fid, signature=face_sig, face_count=len(faces_out), updated_at=now_ts
                    )
                    session.add(scan)
                    existing_scans[fid] = scan
                else:
                    scan.signature = face_sig
                    scan.face_count = len(faces_out)
                    scan.updated_at = now_ts
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()
        signature_store.record_signatures_batch([(fid, 'face', face_sig) for fid in fids])

    with _lock:
        target_state['faces_found'] = int(target_state.get('faces_found') or 0) + total_faces
    return total_faces


def _fanout_face_from_bytes_local(fid, meta, file_bytes, face_sig, state=None):
    from datetime import datetime
    import numpy as np
    from models.database import get_faces_session, Face, FaceScan
    from services import face_remote_inference, signature_store
    from services.ondemand_pipeline import _crop_face_to_blob
    from services.image_failure_diagnostics import decode_image_bytes
    import config

    target_state = _state if state is None else state
    img, diagnostic = decode_image_bytes(file_bytes, meta[2])
    if img is None:
        return {"success": False, "diagnostic": diagnostic}

    try:
        if face_remote_inference.enabled():
            faces = face_remote_inference.infer_source_bytes(file_bytes, img) or []
        else:
            with _face_inference_lock:
                from services.face_recognition import get_face_service
                service = get_face_service()
                service.ensure_loaded()
                faces = service._app.get(img) or []
    except Exception as exc:
        raise FaceFanoutError(
            'face_inference', 'face_inference_failed', _safe_exception_type(exc)
        ) from exc
    # Crop CPU work can now overlap across fanout workers; only DB work is locked.
    crops = []
    try:
        for face in faces:
            bbox = face.bbox.astype(int).tolist()
            crops.append((face, bbox, _crop_face_to_blob(img, bbox, config.FACE_CROP_SIZE)))
    except Exception as exc:
        raise FaceFanoutError(
            'face_persistence', 'face_persistence_failed', _safe_exception_type(exc)
        ) from exc
    with _face_persistence_lock:
        session = get_faces_session()
        try:
            _delete_faces_and_resync_persons(session, fid)
            for face, bbox, crop in crops:
                session.add(Face(
                    file_id=fid,
                    bbox_x1=bbox[0], bbox_y1=bbox[1], bbox_x2=bbox[2], bbox_y2=bbox[3],
                    det_score=float(getattr(face, 'det_score', 0) or 0),
                    embedding=face.normed_embedding.astype(np.float32).tobytes(),
                    face_image=crop,
                    face_image_mime='image/jpeg',
                    age=int(face.age) if getattr(face, 'age', None) is not None else 0,
                    gender='M' if getattr(face, 'gender', None) == 1 else 'F' if getattr(face, 'gender', None) is not None else '',
                    created_time=datetime.now(),
                ))
            scan = session.get(FaceScan, fid)
            if scan is None:
                session.add(FaceScan(
                    file_id=fid, signature=face_sig, face_count=len(faces), updated_at=time.time()
                ))
            else:
                scan.signature = face_sig
                scan.face_count = len(faces)
                scan.updated_at = time.time()
            session.commit()
        except Exception as exc:
            session.rollback()
            raise FaceFanoutError(
                'face_persistence', 'face_persistence_failed', _safe_exception_type(exc)
            ) from exc
        finally:
            session.close()
        try:
            signature_store.record_signature(fid, 'face', face_sig)
        except Exception as exc:
            logger.warning(
                'face signature checkpoint deferred file_id=%d exception_type=%s',
                fid, type(exc).__name__,
            )
    with _lock:
        target_state['faces_found'] = int(target_state.get('faces_found') or 0) + len(faces)
    return {"success": True, "face_count": len(faces)}


def _fanout_face_from_bytes(fid, meta, file_bytes, face_sig):
    from services import face_remote_inference, remote_compute as _rc

    if not face_remote_inference.enabled() and _rc.should_try_remote("face"):
        from services.image_failure_diagnostics import classify_source_failure
        if not file_bytes:
            return {
                "success": False,
                "diagnostic": classify_source_failure("face_source_decode_failed", meta[2], b""),
            }
        try:
            remote_item = _rc.remote_infer_ai(
                [file_bytes], ["face"], extensions=[meta[2] if meta and len(meta) > 2 else ".jpg"]
            )[0]
        except Exception as exc:
            raise FaceFanoutError(
                'face_inference', 'face_inference_failed', _safe_exception_type(exc)
            ) from exc
        face_slot = remote_item.get("face") or {}
        if face_slot.get("error_code"):
            return {
                "success": False,
                "diagnostic": classify_source_failure(
                    "face_source_decode_failed", meta[2], file_bytes[:64]
                ),
            }
        faces_out = face_slot.get("faces") or []
        try:
            _persist_remote_face_batch([(fid, faces_out)], face_sig)
        except Exception as exc:
            raise FaceFanoutError(
                'face_persistence', 'face_persistence_failed', _safe_exception_type(exc)
            ) from exc
        return {"success": True, "face_count": len(faces_out)}

    return _fanout_face_from_bytes_local(fid, meta, file_bytes, face_sig)


def _prepare_search_tensor(engine, file_bytes):
    """Pillow and CPU transforms run on bounded fanout threads outside CUDA."""
    import io
    from PIL import Image

    source = io.BytesIO(file_bytes)
    try:
        with Image.open(source) as image:
            rgb = image.convert('RGB')
    except Image.DecompressionBombError:
        if file_bytes[:3] != b'\xff\xd8\xff':
            raise
        from services.search_source_policy import bounded_large_jpeg
        rgb = bounded_large_jpeg(io.BytesIO(file_bytes))
    with rgb:
        if engine._model_type == 'clip':
            return engine._clip_preprocess(rgb)
        if engine._model_type == 'torch':
            return engine._transform(rgb)
    return None


def _forward_search_tensor(engine, prepared):
    if prepared is None:
        return None
    import numpy as np
    import torch

    tensor = prepared.unsqueeze(0).to(engine._device, dtype=engine._inference_dtype)
    with torch.no_grad():
        if engine._model_type == 'clip':
            features = engine._clip_model.encode_image(tensor)
            features = features / features.norm(dim=-1, keepdim=True)
        elif engine._model_type == 'torch':
            features = engine._torch_model(tensor)
        else:
            return None
    return features.cpu().numpy().flatten().astype(np.float32)


def _encoding_search_engine():
    from services.image_search import get_search_engine

    engine = get_search_engine()
    engine.initialize_for_encoding()
    return engine


def _encode_universal_remote_search_batch(items):
    """Encode a batch of (fid, meta, file_bytes) via universal remote_compute aligned AI."""
    import base64
    import numpy as np
    from services import remote_compute as _rc

    payloads = [file_bytes for _fid, _meta, file_bytes in items]
    extensions = [
        (meta[2] if meta and len(meta) > 2 and meta[2] else ".jpg")
        for _fid, meta, _file_bytes in items
    ]
    results = _rc.remote_infer_ai(payloads, ["search"], extensions=extensions)
    if len(results) != len(items):
        raise RuntimeError("universal remote search batch returned an incomplete result")
    decoded = []
    for result in results:
        slot = result.get("search") or {}
        err_code = str(slot.get("error_code") or "").strip()
        b64 = slot.get("embedding_b64") or ""
        if err_code or not b64:
            decoded.append((None, err_code or "image_decode_failed"))
            continue
        vec = np.frombuffer(base64.b64decode(b64), dtype=np.float32).copy()
        if vec.size <= 0 or not np.isfinite(vec).all() or not np.any(vec != 0):
            decoded.append((None, "search_encode_failed"))
            continue
        decoded.append((vec, ""))
    return decoded


def _encode_search_from_bytes(fid, meta, file_bytes):
    from services import gpu_remote_inference, remote_compute as _rc

    if gpu_remote_inference.enabled():
        result = gpu_remote_inference.infer_batch([file_bytes], ['search'])[0]
        return gpu_remote_inference.decode_embedding(result['search'])
    if _rc.should_try_remote("search"):
        vec, _err = _encode_universal_remote_search_batch([(fid, meta, file_bytes)])[0]
        return vec
    engine = _encoding_search_engine()
    return _forward_search_tensor(engine, _prepare_search_tensor(engine, file_bytes))


def _encode_search_batch_from_bytes(items):
    from services import gpu_remote_inference

    if not gpu_remote_inference.enabled():
        return [
            _encode_search_from_bytes(fid, meta, file_bytes)
            for fid, meta, file_bytes in items
        ]
    results = gpu_remote_inference.infer_batch(
        [file_bytes for _fid, _meta, file_bytes in items], ['search']
    )
    if len(results) != len(items):
        raise RuntimeError("remote search batch returned an incomplete result")
    features = []
    for result in results:
        value = gpu_remote_inference.decode_embedding(result['search'])
        if int(value.size) != 1152:
            raise RuntimeError("remote search embedding dimension is not 1152")
        features.append(value)
    return features


def _publish_search_features(paths, features, path_to_file_id, search_sig):
    import numpy as np
    from services.image_search import get_search_engine
    from services import signature_store

    if not paths or not features:
        return set()
    engine = get_search_engine()
    if not engine._initialized:
        engine.initialize()
    arr = np.vstack(features).astype('float32')
    new_index = engine._build_faiss_index(arr)
    with engine._index_lock:
        engine.index = new_index
        engine.file_mapping = list(paths)
    engine._save_to_parquet(paths, features)
    signed = [(path_to_file_id[path], 'search', search_sig)
              for path in paths if path in path_to_file_id]
    if signed:
        signature_store.record_signatures_batch(signed)
    return set(paths)


def _append_search_features(
    paths,
    features,
    path_to_file_id,
    search_sig,
    *,
    path_to_relative=None,
    commit_buffer=None,
):
    from services.image_search import get_search_engine
    from services import gpu_remote_inference
    from services import signature_store

    if not paths or not features:
        return set()
    if len(paths) != len(features):
        raise RuntimeError("search feature batch path/vector counts differ")
    if commit_buffer is not None:
        if path_to_relative is None:
            raise RuntimeError("search feature staging requires profile-relative paths")
        rows = []
        for path, feature in zip(paths, features):
            if path not in path_to_file_id or path not in path_to_relative:
                raise RuntimeError("search feature batch is missing file metadata")
            rows.append((path_to_file_id[path], path_to_relative[path], feature))
        committed = commit_buffer.accept(rows)
        if committed:
            signature_store.record_signatures_batch([
                (file_id, "search", search_sig) for file_id, _relative_path in committed
            ])
        return set(paths)
    engine = get_search_engine()
    from services import remote_compute as _rc
    if not gpu_remote_inference.enabled() and not _rc.should_try_remote("search"):
        engine.initialize_for_encoding()
    file_ids = [path_to_file_id[path] for path in paths if path in path_to_file_id]
    if len(file_ids) != len(paths):
        raise RuntimeError("search feature batch is missing file IDs")
    engine.append_to_parquet(
        paths,
        features,
        file_ids=file_ids,
        generation_signature=search_sig,
    )
    signed = [(path_to_file_id[path], 'search', search_sig)
              for path in paths if path in path_to_file_id]
    if signed:
        signature_store.record_signatures_batch(signed)
    return set(paths)


def _checkpoint_search_commit_buffer(commit_buffer, search_sig):
    from services import signature_store

    committed = commit_buffer.flush()
    if committed:
        signature_store.record_signatures_batch([
            (file_id, "search", search_sig) for file_id, _relative_path in committed
        ])
    return committed


def _publish_search_commit_buffer(commit_buffer, universe, search_sig, *, release_universe=False):
    from services import search_index_store, signature_store
    from services.image_search import feature_vector_for_file_id, get_search_engine
    from services.search_artifact_publish import publish_search_generation

    expected_paths = {
        int(file_id): str(meta[1])
        for file_id, meta in universe.items()
        if meta and len(meta) > 1 and meta[1]
    }
    if len(expected_paths) != len(universe) or not expected_paths:
        raise RuntimeError("search publication requires one relative path for every image")

    if commit_buffer.stage is None:
        seed_id = min(expected_paths)
        vector = feature_vector_for_file_id(
            seed_id, search_sig, config.ITOI_PARQUET_PATH
        )
        if vector is None:
            raise RuntimeError("search migration has no committed vector to seed publication")
        commit_buffer.accept([(seed_id, expected_paths[seed_id], vector)])

    _checkpoint_search_commit_buffer(commit_buffer, search_sig)
    from services.search_feature_store import SearchFeatureStageError
    from services.search_source_policy import terminal_source_exceptions

    current_ids = set(signature_store.current_file_ids("search", search_sig)) & expected_paths.keys()
    expected_ids = set(expected_paths)
    source_exceptions = terminal_source_exceptions(config.SIG_DB_PATHS['search'], search_sig, universe)
    if release_universe and isinstance(universe, dict):
        universe.clear()
        _trim_process_heap()
    # A previously valid indexed image may not silently disappear from a live
    # generation. Prefer its current durable vector over an old failure record.
    unavailable = {fid: code for fid, code in source_exceptions.items() if fid not in current_ids}
    if unavailable and os.path.isfile(os.path.join(search_index_store.index_dir(config.ITOI_PARQUET_PATH), 'current.json')):
        from services.image_search import feature_file_ids_for_signature
        pointer, previous = search_index_store.load_current_manifest(config.ITOI_PARQUET_PATH)
        if not pointer or not previous or previous['generation_signature'] != search_sig:
            raise SearchFeatureStageError('Refusing partial publication over a different or unreadable published search generation.')
        old_ids = feature_file_ids_for_signature(search_sig, config.ITOI_PARQUET_PATH)
        if old_ids & unavailable.keys():
            raise SearchFeatureStageError('Refusing to drop previously published search vectors for unavailable sources.')
    expected_ids.difference_update(unavailable)
    if current_ids != expected_ids:
        raise SearchFeatureStageError(
            "search signature ID set differs before publication: "
            f"actual={len(current_ids)} expected={len(expected_ids)}; incomplete generation retained"
        )
    expected_paths = {fid: path for fid, path in expected_paths.items() if fid in expected_ids}

    engine = get_search_engine()
    engine.release_model()
    manifest = publish_search_generation(
        config.ITOI_PARQUET_PATH,
        commit_buffer.stage,
        expected_paths,
        **({'source_exceptions': unavailable} if unavailable else {}),
    )
    index, loaded_manifest = search_index_store.load_current_index(
        config.ITOI_PARQUET_PATH, search_sig
    )
    if index is None or loaded_manifest is None:
        raise RuntimeError("published search index could not be reloaded")
    if int(index.ntotal) != len(expected_ids):
        raise RuntimeError("published search index count differs after reload")
    with engine._index_lock:
        engine.index = index
        engine.file_mapping = []
        engine._index_type = "hnsw_l2"
        engine._index_returns_file_ids = True
        engine._initialized = True
    return manifest


def _search_vram_limit_mb():
    try:
        return max(0, int(os.environ.get('AISMART_SEARCH_VRAM_LIMIT_MB', '7000')))
    except ValueError:
        return 7000


def _nvidia_memory_used_mb():
    """Sample the GPU actually selected for the local encoder."""
    from services.local_gpu_selection import local_gpu_memory_selector

    selected = local_gpu_memory_selector(os.environ)
    if selected == '':
        return None  # explicitly CPU-only, not a VRAM cap on another device
    command = ['nvidia-smi']
    if selected:
        command += ['--id=' + selected]
    try:
        result = subprocess.run(
            command + ['--query-gpu=memory.used', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=5, check=True,
        )
        values = [int(value.strip()) for value in result.stdout.splitlines() if value.strip()]
        return max(values) if values else None
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        logger.debug('NVIDIA memory monitor unavailable: %s', exc)
        return None


def _run_read_once_fanout(ordered_ids, universe, state, thumbnail_ids, face_ids, search_ids,
                          thumb_sig, face_sig, search_sig, search_batch_size=None,
                          search_commit_buffer=None):
    import queue
    import threading
    from services import face_remote_inference, gpu_remote_inference, remote_compute as _rc

    thumbnail_ids = set(thumbnail_ids or [])
    face_ids = set(face_ids or [])
    search_ids = set(search_ids or [])
    search_flush_size = _search_batch_size(search_batch_size)
    use_universal_remote_search = bool(
        search_ids and not gpu_remote_inference.enabled() and _rc.should_try_remote("search")
    )
    if use_universal_remote_search and not _rc._candidate_targets("search"):
        if _rc.is_remote_only("search"):
            with _lock:
                state['fatal_error'] = {
                    'dimension': 'search',
                    'error_code': 'remote_compute_unavailable',
                    'message': '远程算力节点不可用（search 当前为仅远程模式，已暂停且保留检查点）',
                    'recoverable': True,
                }
                state['status_text'] = 'stopped: remote search compute worker unavailable'
            return
        logger.warning("远程以图搜图节点不可用，降级本地编码")
        use_universal_remote_search = False
    remote_search = bool(search_ids and (gpu_remote_inference.enabled() or use_universal_remote_search))
    if use_universal_remote_search:
        _pipe = _rc.get_remote_pipeline_settings('search')
        if search_batch_size is None:
            search_flush_size = max(1, min(128, int(_pipe['batch_size'])))
        search_queue_depth = max(1, min(64, int(_pipe['concurrency'])))
        search_batch_byte_cap = int(getattr(_rc, 'REMOTE_JSON_BATCH_MAX_BYTES', 24 * 1024 * 1024))
    else:
        search_queue_depth = _remote_infer_queue_depth(["search"]) if remote_search else 0
        search_batch_byte_cap = 0

    use_universal_remote_face = bool(
        face_ids and not face_remote_inference.enabled() and _rc.should_try_remote("face")
    )
    if use_universal_remote_face and not _rc._candidate_targets("face"):
        if _rc.is_remote_only("face"):
            with _lock:
                state['fatal_error'] = {
                    'dimension': 'face',
                    'error_code': 'remote_compute_unavailable',
                    'message': '远程算力节点不可用（face 当前为仅远程模式，已暂停且保留检查点）',
                    'recoverable': True,
                }
                state['status_text'] = 'stopped: remote face compute worker unavailable'
            return
        logger.warning("远程人脸检测节点不可用，降级本地检测")
        use_universal_remote_face = False

    if face_ids and not use_universal_remote_face and not _face_service_available():
        with _lock:
            state['done'] += len(face_ids)
            state['errors'] += len(face_ids)
            _bump_dimension_progress_locked(
                state, 'face', done=len(face_ids), errors=len(face_ids)
            )
        face_ids = set()

    _pol_wl_cfgs = (
        (_rc.get_compute_policy().get("workload_configs") or {})
        if (use_universal_remote_face and use_universal_remote_search)
        else {}
    )
    _face_pin = str((_pol_wl_cfgs.get("face") or {}).get("node_id") or "").strip()
    _search_pin = str((_pol_wl_cfgs.get("search") or {}).get("node_id") or "").strip()
    can_fuse_face_search = bool(
        use_universal_remote_face
        and use_universal_remote_search
        and (not _face_pin or not _search_pin or _face_pin == _search_pin)
    )
    need_face_only_remote = bool(
        use_universal_remote_face
        and (not can_fuse_face_search or bool(face_ids - search_ids))
    )
    if need_face_only_remote:
        _face_pipe = _rc.get_remote_pipeline_settings('face')
        face_flush_size = max(1, min(64, int(_face_pipe['batch_size'])))
        face_queue_depth = max(1, min(64, int(_face_pipe['concurrency'])))
        face_batch_byte_cap = int(getattr(_rc, 'REMOTE_JSON_BATCH_MAX_BYTES', 24 * 1024 * 1024))
    else:
        face_flush_size = 0
        face_queue_depth = 0
        face_batch_byte_cap = 0

    active_ids = thumbnail_ids | face_ids | search_ids
    search_paths, search_features, path_to_file_id = [], [], {}
    search_lock = threading.Lock()
    search_inference_lock = threading.Lock()
    search_engine = None
    search_commit_lock = threading.Lock()
    search_pending = []
    search_pending_bytes = 0
    search_pending_include_face = False
    search_batch_queue = (
        queue.Queue(maxsize=search_queue_depth) if remote_search else None
    )
    search_batch_workers = []

    face_batch_lock = threading.Lock()
    face_pending = []
    face_pending_bytes = 0
    face_batch_queue = (
        queue.Queue(maxsize=face_queue_depth) if need_face_only_remote else None
    )
    face_batch_workers = []

    # One arrival-ordered buffer makes the 100-row threshold apply to the
    # combined success+failure result count, rather than independently to two
    # queues (which previously allowed up to 256 pending results).
    thumbnail_pending = []
    thumbnail_lock = threading.Lock()
    thumbnail_persist_lock = threading.Lock()
    face_failure_rows = []
    face_failure_lock = threading.Lock()
    abort_event = threading.Event()
    from services.thumbnail_persistence import thumbnail_batch_size, persist_thumbnail_batch

    thumbnail_checkpoint_size = thumbnail_batch_size()
    vram_limit_mb = _search_vram_limit_mb()

    with _lock:
        state['current_dimension'] = 'read-once-fanout'
        state['status_text'] = f'read-once fanout {len(ordered_ids)} files...'

    fanout_workers = _fanout_worker_count()
    source_readers = _source_reader_count()
    prefetch_files = _source_prefetch_count()
    prefetch_bytes = _source_prefetch_bytes()
    work_queue = _ReadAheadBuffer(max_files=prefetch_files, max_bytes=prefetch_bytes)
    sentinel = object()

    with _lock:
        state['status_text'] = (
            f'read-once fanout {len(ordered_ids)} files '
            f'(readers={source_readers}, workers={fanout_workers}, '
            f'prefetch={prefetch_files} files/{prefetch_bytes // (1024 * 1024)} MB)...'
        )

    def _bump(done=0, success=0, errors=0, *, dim_updates=None):
        with _lock:
            state['done'] += int(done or 0)
            state['success'] += int(success or 0)
            state['errors'] += int(errors or 0)
            if dim_updates:
                for dim_name, counts in dim_updates.items():
                    d_inc, s_inc, e_inc = counts
                    _bump_dimension_progress_locked(
                        state, dim_name, done=d_inc, success=s_inc, errors=e_inc
                    )

    def _stop_for_vram(used_mb):
        with _lock:
            if state.get('fatal_error'):
                return
            state['gpu_memory_mb'] = int(used_mb)
            state['gpu_memory_peak_mb'] = max(int(state.get('gpu_memory_peak_mb') or 0), int(used_mb))
            state['fatal_error'] = {
                'dimension': 'search', 'error_code': 'gpu_vram_limit_exceeded',
                'threshold': int(vram_limit_mb), 'used_mb': int(used_mb),
                'recoverable': True,
            }
            state['status_text'] = 'stopped: GPU VRAM safety limit exceeded'
        abort_event.set()

    vram_sample_lock = threading.Lock()
    next_vram_probe_at = 0.0

    def _sample_vram():
        # nvidia-smi starts a process; coalesce the worker and monitor checks
        # within the same one-second interval. Keep the initial check and the
        # existing stop-on-high-usage behavior, never relaxing the threshold.
        nonlocal next_vram_probe_at
        with vram_sample_lock:
            if abort_event.is_set():
                return False
            if time.monotonic() < next_vram_probe_at:
                return True
            used_mb = _nvidia_memory_used_mb()
            next_vram_probe_at = time.monotonic() + 1.0
            if used_mb is None:
                return True
            with _lock:
                state['gpu_memory_mb'] = int(used_mb)
                state['gpu_memory_peak_mb'] = max(int(state.get('gpu_memory_peak_mb') or 0), int(used_mb))
            if vram_limit_mb and used_mb >= vram_limit_mb:
                _stop_for_vram(used_mb)
                return False
            return True

    def _vram_monitor():
        while not abort_event.wait(1.0):
            _sample_vram()

    def _thumbnail_failure_record(fid, error_code, extension, file_type='', source_data=None):
        from services.thumbnail_diagnostics import classify_failure

        diagnostic = classify_failure(error_code, extension, file_type, source_data)
        diagnostic.update(file_id=int(fid), dimension='thumbnail', signature=thumb_sig)
        return diagnostic

    def _queue_thumbnail_failure(fid, error_code, extension, file_type='', source_data=None):
        diagnostic = _thumbnail_failure_record(
            fid, error_code, extension, file_type, source_data
        )
        terminal = diagnostic['retry_disposition'] == 'skip_until_source_or_config_changes'
        # Observe systemic failures immediately so the reader/worker admission
        # gate can stop new work at the configured threshold.  The final flush
        # only persists the row and must not count it a second time.
        _record_fanout_failure(
            state, 'thumbnail', diagnostic['error_code'], int(fid), extension,
            abort_event, terminal=terminal,
        )
        diagnostic['_fanout_failure_noted'] = True
        with thumbnail_lock:
            thumbnail_pending.append(('failure', int(fid), diagnostic))
        return terminal

    def _face_failure_record(fid, meta, diagnostic):
        payload = dict(diagnostic)
        payload.update(file_id=int(fid), dimension='face', signature=face_sig)
        try:
            stat = os.stat(meta[0]) if meta and meta[0] else None
        except OSError:
            stat = None
        payload['source_size'] = int(stat.st_size) if stat else None
        payload['source_mtime_ns'] = int(stat.st_mtime_ns) if stat else None
        return payload

    def _flush_face_failures(force=False):
        from services import signature_store

        with face_failure_lock:
            if not face_failure_rows or (not force and len(face_failure_rows) < 128):
                return
            rows = list(face_failure_rows)
            face_failure_rows.clear()
        try:
            signature_store.record_failures_batch(rows)
        except Exception as exc:
            with _lock:
                state['fatal_error'] = {
                    'dimension': 'face',
                    'error_code': 'face_failure_state_write_failed',
                    'threshold': 1,
                    'recoverable': True,
                }
            abort_event.set()
            logger.exception('face failure checkpoint failed: %s', exc)

    def _queue_face_failure(fid, meta, diagnostic):
        with face_failure_lock:
            face_failure_rows.append(_face_failure_record(fid, meta, diagnostic))
        _flush_face_failures()
        return diagnostic.get('retry_disposition') in {
            'skip_until_source_or_config_changes', 'manual_review_required'
        }

    def _thumbnail_row(fid):
        meta = universe.get(fid) or ('', '', '', '')
        return {
            'id': int(fid), 'file_id': int(fid), 'absolute_path': meta[0] or '',
            'relative_path': meta[1] or '', 'extension': meta[2] or '',
            'file_type': meta[3] or '',
        }

    def _flush_thumbnail_checkpoint(force=False):
        """Persist a combined thumbnail checkpoint after all three writes."""
        with thumbnail_lock:
            if not thumbnail_pending:
                return
            if not force and len(thumbnail_pending) < thumbnail_checkpoint_size:
                return
            take = len(thumbnail_pending) if force else thumbnail_checkpoint_size
            ready = thumbnail_pending[:take]
            del thumbnail_pending[:take]

        rows = []
        results = []
        for kind, fid, payload in ready:
            row = _thumbnail_row(fid)
            result = dict(payload or {})
            result.update(
                file_id=int(fid), id=int(fid),
                relative_path=row['relative_path'],
                extension=row['extension'], file_type=row['file_type'],
            )
            if kind == 'failure':
                result.setdefault('success', False)
                result.setdefault('diagnostic', dict(payload or {}))
            rows.append(row)
            results.append(result)

        if not results:
            return
        try:
            # Multiple fanout workers may reach the threshold together; keep
            # the independent SQLite commits in one deterministic checkpoint
            # order and avoid concurrent files/signature writers.
            with thumbnail_persist_lock:
                stats = persist_thumbnail_batch(rows, results, thumb_sig)
        except Exception as exc:
            for _kind, fid, payload in ready:
                if _kind == 'success':
                    _record_fanout_failure(
                        state, 'thumbnail', 'thumbnail_checkpoint_failed', int(fid),
                        (payload or {}).get('extension', ''), abort_event,
                    )
            with _lock:
                state['fatal_error'] = {
                    'dimension': 'thumbnail',
                    'error_code': 'thumbnail_checkpoint_failed',
                    'stage': getattr(exc, 'stage', 'persistence'),
                    'threshold': 1,
                    'recoverable': True,
                }
            abort_event.set()
            logger.exception('read-once thumbnail checkpoint failed: %s', exc)
            return

        success_count = int(stats.get('success_count', 0) or 0)
        failed_count = int(stats.get('failed_count', 0) or 0)
        _bump(
            done=success_count + failed_count,
            success=success_count,
            errors=failed_count,
            dim_updates={
                'thumbnail': (success_count + failed_count, success_count, failed_count)
            },
        )
        if success_count:
            _record_fanout_success(state, 'thumbnail', success_count)
        for result in results:
            if result.get('success') and not result.get('metadata_error'):
                continue
            diagnostic = result.get('diagnostic') or {}
            if diagnostic.get('_fanout_failure_noted') or result.get('_fanout_failure_noted'):
                continue
            terminal = diagnostic.get('retry_disposition') == 'skip_until_source_or_config_changes'
            _record_fanout_failure(
                state, 'thumbnail', result.get('error_code') or result.get('metadata_error')
                or 'thumbnail_generation_failed', int(result['file_id']),
                result.get('extension', ''), abort_event, terminal=terminal,
            )

    ordered_iter = iter(ordered_ids)
    ordered_iter_lock = threading.Lock()

    def _reader():
        try:
            while True:
                with ordered_iter_lock:
                    try:
                        fid = next(ordered_iter)
                    except StopIteration:
                        return
                if not state['running'] or abort_event.is_set():
                    break
                if fid not in active_ids:
                    continue
                meta = universe.get(fid)
                if not meta or not meta[0] or not os.path.isfile(meta[0]):
                    missing_work = int(fid in thumbnail_ids) + int(fid in face_ids) + int(fid in search_ids)
                    thumbnail_work = int(fid in thumbnail_ids)
                    dim_err = {}
                    if fid in face_ids:
                        dim_err['face'] = (1, 0, 1)
                    if fid in search_ids:
                        dim_err['search'] = (1, 0, 1)
                    _bump(
                        done=missing_work - thumbnail_work,
                        errors=missing_work - thumbnail_work,
                        dim_updates=dim_err,
                    )
                    for dimension, file_ids in (
                        ('thumbnail', thumbnail_ids), ('face', face_ids), ('search', search_ids)
                    ):
                        if fid in file_ids:
                            terminal = False
                            if dimension == 'thumbnail':
                                terminal = _queue_thumbnail_failure(
                                    fid, 'source_missing',
                                    meta[2] if meta and len(meta) > 2 else '',
                                    meta[3] if meta and len(meta) > 3 else '',
                                )
                            elif dimension == 'face':
                                from services.image_failure_diagnostics import classify_source_failure
                                terminal = _queue_face_failure(
                                    fid, meta, classify_source_failure(
                                        'source_missing', meta[2] if meta else ''
                                    )
                                )
                            if dimension != 'thumbnail':
                                _record_fanout_failure(
                                    state, dimension, 'source_missing', fid,
                                    meta[2] if meta and len(meta) > 2 else '', abort_event,
                                    terminal=terminal,
                                )
                    _flush_thumbnail_checkpoint()
                    continue
                try:
                    source_stat = os.stat(meta[0]) if fid in search_ids and search_commit_buffer is not None else None
                    reservation = work_queue.reserve(source_stat.st_size if source_stat is not None else os.path.getsize(meta[0]))
                except OSError as e:
                    failed_work = int(fid in thumbnail_ids) + int(fid in face_ids) + int(fid in search_ids)
                    thumbnail_work = int(fid in thumbnail_ids)
                    dim_err = {}
                    if fid in face_ids:
                        dim_err['face'] = (1, 0, 1)
                    if fid in search_ids:
                        dim_err['search'] = (1, 0, 1)
                    _bump(
                        done=failed_work - thumbnail_work,
                        errors=failed_work - thumbnail_work,
                        dim_updates=dim_err,
                    )
                    for dimension, file_ids in (
                        ('thumbnail', thumbnail_ids), ('face', face_ids), ('search', search_ids)
                    ):
                        if fid in file_ids:
                            terminal = False
                            if dimension == 'thumbnail':
                                terminal = _queue_thumbnail_failure(fid, 'source_stat_failed', meta[2], meta[3])
                            elif dimension == 'face':
                                from services.image_failure_diagnostics import classify_source_failure
                                terminal = _queue_face_failure(
                                    fid, meta, classify_source_failure('source_stat_failed', meta[2])
                                )
                            if dimension != 'thumbnail':
                                _record_fanout_failure(
                                    state, dimension, 'source_stat_failed', fid, meta[2], abort_event,
                                    terminal=terminal,
                                )
                    _flush_thumbnail_checkpoint()
                    logger.debug('read-once fanout stat failed file_id=%d: %s', fid, e)
                    continue
                try:
                    file_bytes = _read_original_bytes(meta[0])
                except Exception as e:
                    work_queue.cancel_reservation(reservation)
                    failed_work = int(fid in thumbnail_ids) + int(fid in face_ids) + int(fid in search_ids)
                    thumbnail_work = int(fid in thumbnail_ids)
                    dim_err = {}
                    if fid in face_ids:
                        dim_err['face'] = (1, 0, 1)
                    if fid in search_ids:
                        dim_err['search'] = (1, 0, 1)
                    _bump(
                        done=failed_work - thumbnail_work,
                        errors=failed_work - thumbnail_work,
                        dim_updates=dim_err,
                    )
                    for dimension, file_ids in (
                        ('thumbnail', thumbnail_ids), ('face', face_ids), ('search', search_ids)
                    ):
                        if fid in file_ids:
                            terminal = False
                            if dimension == 'thumbnail':
                                terminal = _queue_thumbnail_failure(fid, 'source_read_failed', meta[2], meta[3])
                            elif dimension == 'face':
                                from services.image_failure_diagnostics import classify_source_failure
                                terminal = _queue_face_failure(
                                    fid, meta, classify_source_failure('source_read_failed', meta[2])
                                )
                            if dimension != 'thumbnail':
                                _record_fanout_failure(
                                    state, dimension, 'source_read_failed', fid, meta[2], abort_event,
                                    terminal=terminal,
                                )
                    _flush_thumbnail_checkpoint()
                    logger.debug('read-once fanout read failed file_id=%d: %s', fid, e)
                    continue
                decoded_meta = (*meta, (source_stat.st_size, source_stat.st_mtime_ns)) if source_stat is not None else meta
                work_queue.put((fid, decoded_meta, file_bytes), byte_count=len(file_bytes), reservation=reservation)
        finally:
            pass

    def _reader_coordinator():
        readers = [threading.Thread(target=_reader, daemon=True) for _ in range(source_readers)]
        for reader in readers:
            reader.start()
        for reader in readers:
            reader.join()
        for _ in range(fanout_workers):
            work_queue.put(sentinel)

    def _persist_search_failures(file_ids, error_code, stage):
        from services import signature_store

        rows = [
            {
                "file_id": int(file_id), "dimension": "search", "signature": search_sig,
                "error_code": error_code, "failure_stage": stage,
                "failure_class": "runtime", "reason_key": error_code,
                "reason_text": "Search feature generation did not produce a committed vector.",
                "retry_disposition": "retry_on_next_run", "diagnostic_version": 1,
            }
            for file_id in file_ids
        ]
        if rows:
            signature_store.record_failures_batch(rows)

    def _stop_search_commit(pending_ids, exc=None):
        code = "search_batch_commit_failed"
        programming_error = isinstance(exc, sqlite3.ProgrammingError)
        message = str(exc) if exc is not None else '搜图批次返回的向量不完整'
        try:
            _persist_search_failures(pending_ids, code, "search_commit")
        except Exception:
            code = "search_failure_state_write_failed"
        _bump(errors=len(pending_ids), dim_updates={'search': (0, 0, len(pending_ids))})
        with _lock:
            summary = state.setdefault("error_summary", {}).setdefault("search", {})
            summary[code] = int(summary.get(code, 0)) + len(pending_ids)
            state["fatal_error"] = {
                "dimension": "search", "error_code": code, "threshold": 1,
                "message": message, "recoverable": not programming_error,
            }
            state["status_text"] = "stopped: search batch commit failed"
        abort_event.set()

    def _flush_search_locked(reason):
        if not search_paths:
            return True
        pending_ids = [path_to_file_id[path] for path in search_paths]
        try:
            append_kwargs = {}
            if search_commit_buffer is not None:
                append_kwargs = {
                    "path_to_relative": {
                        path: universe[file_id][1]
                        for path, file_id in path_to_file_id.items()
                    },
                    "commit_buffer": search_commit_buffer,
                }
            flushed = set(_append_search_features(
                list(search_paths),
                list(search_features),
                dict(path_to_file_id),
                search_sig,
                **append_kwargs,
            ))
        except Exception as exc:
            logger.error('read-once search append %s failed: %s', reason, exc)
            _stop_search_commit(pending_ids, exc)
            search_paths.clear()
            search_features.clear()
            path_to_file_id.clear()
            return False

        if flushed:
            with _lock:
                state['success'] += len(flushed)
                _bump_dimension_progress_locked(state, 'search', success=len(flushed))
            _record_fanout_success(state, "search", len(flushed))

        if len(flushed) >= len(search_paths):
            search_paths.clear()
            search_features.clear()
            path_to_file_id.clear()
            return True

        _stop_search_commit(pending_ids)
        search_paths.clear()
        search_features.clear()
        path_to_file_id.clear()
        return False

    def _record_search_result(fid, meta, value, diagnostic=None):
        with search_lock:
            if abort_event.is_set():
                return
            if value is None:
                _bump(errors=1, dim_updates={'search': (0, 0, 1)})
                code = "search_encode_failed"
                terminal = False
                try:
                    if diagnostic is not None:
                        from services import signature_store
                        from services.search_source_policy import source_token
                        original = meta[-1] if len(meta) == 5 else None
                        # Never mark bytes terminal if the file changed during the read.
                        if original is not None and source_token(meta[0]) == original:
                            code = diagnostic['error_code']
                            terminal = True
                            signature_store.record_failures_batch([dict(diagnostic,
                                file_id=fid, dimension='search', signature=search_sig,
                                source_size=original[0], source_mtime_ns=original[1])])
                    if not terminal:
                        _persist_search_failures([fid], code, "search_encode")
                except Exception as exc:
                    _stop_search_commit([fid], exc)
                    return
                _record_fanout_failure(
                    state, "search", code, fid, meta[2], abort_event, terminal=terminal,
                )
                return
            search_paths.append(meta[0])
            search_features.append(value)
            path_to_file_id[meta[0]] = fid
            if len(search_paths) >= search_flush_size:
                _flush_search_locked("batch")

    def _classify_remote_search_item_error(err_code, meta, file_bytes):
        from PIL import Image, UnidentifiedImageError
        from services.search_source_policy import classify_decode_error

        if err_code in ("image_size_limit", "payload_too_large_for_remote_worker"):
            return classify_decode_error(Image.DecompressionBombError(err_code), meta[2], file_bytes)
        if err_code in ("image_decode_failed", "empty_payload"):
            return classify_decode_error(UnidentifiedImageError(err_code), meta[2], file_bytes)
        return None

    def _handle_remote_face_slots(batch_items, result_items):
        from services.image_failure_diagnostics import (
            classify_runtime_failure,
            classify_source_failure,
        )

        face_ok_items = []
        for (fid, meta, file_bytes), remote_item in zip(batch_items, result_items):
            face_slot = remote_item.get("face") or {}
            if face_slot.get("error_code"):
                ext = meta[2] if meta and len(meta) > 2 else ""
                diag = classify_source_failure(
                    "face_source_decode_failed", ext, file_bytes[:64]
                )
                terminal = _queue_face_failure(fid, meta, diag)
                _bump(done=1, errors=1, dim_updates={'face': (1, 0, 1)})
                _record_fanout_failure(
                    state, 'face', diag['error_code'], fid, ext,
                    abort_event, terminal=terminal,
                )
                continue
            face_ok_items.append((fid, face_slot.get("faces") or []))

        if face_ok_items:
            try:
                _persist_remote_face_batch(face_ok_items, face_sig, state)
                ok_cnt = len(face_ok_items)
                _bump(
                    done=ok_cnt,
                    success=ok_cnt,
                    dim_updates={'face': (ok_cnt, ok_cnt, 0)},
                )
                _record_fanout_success(state, 'face', ok_cnt)
            except Exception as exc:
                err_cnt = len(face_ok_items)
                _bump(
                    done=err_cnt,
                    errors=err_cnt,
                    dim_updates={'face': (err_cnt, 0, err_cnt)},
                )
                exc_type = _safe_exception_type(exc)
                for fid, _faces_out in face_ok_items:
                    meta_f = universe.get(fid) or ('', '', '', '')
                    ext = meta_f[2] if len(meta_f) > 2 else ''
                    diag = classify_runtime_failure(
                        'face_persistence_failed', ext,
                        failure_stage='face_persistence',
                        exception_type=exc_type,
                    )
                    terminal = _queue_face_failure(fid, meta_f, diag)
                    _record_fanout_failure(
                        state, 'face', diag['error_code'], fid, ext,
                        abort_event, terminal=terminal,
                    )

    def _record_remote_face_failure(batch, error_code):
        from services.image_failure_diagnostics import classify_runtime_failure

        _bump(
            done=len(batch),
            errors=len(batch),
            dim_updates={'face': (len(batch), 0, len(batch))},
        )
        for fid, meta, _file_bytes in batch:
            ext = meta[2] if meta and len(meta) > 2 else ''
            diag = classify_runtime_failure(
                error_code, ext, failure_stage='face_inference',
                exception_type=error_code,
            )
            terminal = _queue_face_failure(fid, meta, diag)
            _record_fanout_failure(
                state, 'face', diag['error_code'], fid, ext,
                abort_event, terminal=terminal,
            )
        with _lock:
            if not state.get('fatal_error'):
                state['fatal_error'] = {
                    'dimension': 'face',
                    'error_code': error_code,
                    'threshold': len(batch),
                    'recoverable': True,
                }
                state['status_text'] = 'stopped: remote face batch failed'
        abort_event.set()

    def _fallback_local_face_batch(batch):
        from services.image_failure_diagnostics import classify_runtime_failure

        try:
            from services.face_recognition import get_face_service
            get_face_service().ensure_loaded()
        except Exception:
            _record_remote_face_failure(batch, 'remote_compute_unavailable')
            return
        for fid, meta, file_bytes in batch:
            if abort_event.is_set():
                _bump(done=1, errors=1, dim_updates={'face': (1, 0, 1)})
                continue
            try:
                result = _fanout_face_from_bytes_local(fid, meta, file_bytes, face_sig, state)
                ok = bool(result.get('success')) if isinstance(result, dict) else bool(result)
                _bump(
                    done=1,
                    success=1 if ok else 0,
                    errors=0 if ok else 1,
                    dim_updates={'face': (1, 1 if ok else 0, 0 if ok else 1)},
                )
                if ok:
                    _record_fanout_success(state, 'face')
                else:
                    diagnostic = result['diagnostic'] if isinstance(result, dict) else {
                        'error_code': 'face_processing_failed',
                        'retry_disposition': 'retry_next_run',
                        'diagnostic_version': 'legacy-result',
                    }
                    terminal = _queue_face_failure(fid, meta, diagnostic)
                    _record_fanout_failure(
                        state, 'face', diagnostic['error_code'], fid,
                        meta[2], abort_event, terminal=terminal,
                    )
            except Exception as exc:
                _bump(done=1, errors=1, dim_updates={'face': (1, 0, 1)})
                stage = getattr(exc, 'stage', 'face_processing')
                error_code = getattr(exc, 'error_code', 'face_processing_failed')
                exception_type = getattr(exc, 'exception_type', _safe_exception_type(exc))
                diagnostic = classify_runtime_failure(
                    error_code, meta[2], failure_stage=stage,
                    exception_type=exception_type,
                )
                terminal = _queue_face_failure(fid, meta, diagnostic)
                _record_fanout_failure(
                    state, 'face', diagnostic['error_code'], fid,
                    meta[2], abort_event, terminal=terminal,
                )

    def _queue_remote_face(fid, meta, file_bytes):
        nonlocal face_pending_bytes
        if not file_bytes:
            from services.image_failure_diagnostics import classify_source_failure
            ext = meta[2] if meta and len(meta) > 2 else ""
            diag = classify_source_failure("face_source_decode_failed", ext, b"")
            terminal = _queue_face_failure(fid, meta, diag)
            _bump(done=1, errors=1, dim_updates={'face': (1, 0, 1)})
            _record_fanout_failure(
                state, 'face', diag['error_code'], fid, ext,
                abort_event, terminal=terminal,
            )
            return
        batches_to_send = []
        item_len = len(file_bytes)
        with face_batch_lock:
            if (
                face_batch_byte_cap > 0
                and face_pending
                and (face_pending_bytes + item_len) > face_batch_byte_cap
            ):
                batches_to_send.append(list(face_pending))
                face_pending.clear()
                face_pending_bytes = 0
            face_pending.append((fid, meta, file_bytes))
            face_pending_bytes += item_len
            if len(face_pending) >= face_flush_size or (
                face_batch_byte_cap > 0 and face_pending_bytes >= face_batch_byte_cap
            ):
                batches_to_send.append(list(face_pending))
                face_pending.clear()
                face_pending_bytes = 0
        for batch in batches_to_send:
            face_batch_queue.put(batch)

    def _process_remote_face_batch(batch):
        payloads = [fb for _fid, _meta, fb in batch]
        extensions = [
            (meta[2] if meta and len(meta) > 2 and meta[2] else ".jpg")
            for _fid, meta, _fb in batch
        ]
        try:
            results = _rc.remote_infer_ai(payloads, ["face"], extensions=extensions)
        except _rc.RemoteComputeUnavailable as exc:
            logger.warning(
                "read-once universal remote face unavailable count=%d: %s",
                len(batch), exc,
            )
            if not _rc.is_remote_only("face"):
                _fallback_local_face_batch(batch)
            else:
                _record_remote_face_failure(batch, "remote_compute_unavailable")
            return
        except Exception as exc:
            logger.error(
                "read-once universal remote face batch failed count=%d: %s",
                len(batch), exc,
            )
            _record_remote_face_failure(batch, "face_remote_batch_failed")
            return
        _handle_remote_face_slots(batch, results)

    def _remote_face_worker():
        while True:
            batch = face_batch_queue.get()
            try:
                if batch is sentinel:
                    return
                if abort_event.is_set():
                    _bump(
                        done=len(batch),
                        errors=len(batch),
                        dim_updates={'face': (len(batch), 0, len(batch))},
                    )
                    continue
                _process_remote_face_batch(batch)
            finally:
                face_batch_queue.task_done()

    def _queue_remote_search(fid, meta, file_bytes, *, include_face=False):
        nonlocal search_pending_bytes, search_pending_include_face
        if use_universal_remote_search and not file_bytes:
            diag = _classify_remote_search_item_error("image_decode_failed", meta, b"")
            _record_search_result(fid, meta, None, diagnostic=diag)
            _bump(done=1, dim_updates={'search': (1, 0, 0)})
            if include_face:
                from services.image_failure_diagnostics import classify_source_failure
                ext = meta[2] if meta and len(meta) > 2 else ""
                diag_face = classify_source_failure("face_source_decode_failed", ext, b"")
                terminal = _queue_face_failure(fid, meta, diag_face)
                _bump(done=1, errors=1, dim_updates={'face': (1, 0, 1)})
                _record_fanout_failure(
                    state, 'face', diag_face['error_code'], fid, ext,
                    abort_event, terminal=terminal,
                )
            return
        batches_to_send = []
        item_len = len(file_bytes)
        eff_limit = min(32, search_flush_size) if include_face else search_flush_size
        with search_lock:
            cur_limit = (
                min(32, search_flush_size) if search_pending_include_face else search_flush_size
            )
            if search_pending and (
                search_pending_include_face != include_face
                or len(search_pending) >= cur_limit
                or (
                    search_batch_byte_cap > 0
                    and (search_pending_bytes + item_len) > search_batch_byte_cap
                )
            ):
                batches_to_send.append((list(search_pending), search_pending_include_face))
                search_pending.clear()
                search_pending_bytes = 0
            search_pending_include_face = include_face
            search_pending.append((fid, meta, file_bytes))
            search_pending_bytes += item_len
            if len(search_pending) >= eff_limit or (
                search_batch_byte_cap > 0 and search_pending_bytes >= search_batch_byte_cap
            ):
                batches_to_send.append((list(search_pending), search_pending_include_face))
                search_pending.clear()
                search_pending_bytes = 0
        for batch_entry in batches_to_send:
            search_batch_queue.put(batch_entry)

    def _record_remote_search_failure(batch, error_code):
        file_ids = [fid for fid, _meta, _file_bytes in batch]
        try:
            _persist_search_failures(file_ids, error_code, "search_encode")
        except Exception:
            error_code = "search_failure_state_write_failed"
        _bump(
            done=len(batch),
            errors=len(batch),
            dim_updates={'search': (len(batch), 0, len(batch))},
        )
        for fid, meta, _file_bytes in batch:
            _record_fanout_failure(
                state, "search", error_code, fid, meta[2], abort_event,
            )
        with _lock:
            if not state.get("fatal_error"):
                state["fatal_error"] = {
                    "dimension": "search",
                    "error_code": error_code,
                    "threshold": len(batch),
                    "recoverable": True,
                }
                state["status_text"] = "stopped: remote search batch failed"
        abort_event.set()

    def _fallback_local_search_batch(batch):
        nonlocal search_engine
        from services.image_search import SearchModelUnavailable

        if search_engine is None:
            with search_inference_lock:
                if search_engine is None and not abort_event.is_set():
                    try:
                        search_engine = _encoding_search_engine()
                    except (SearchModelUnavailable, ImportError) as exc:
                        logger.warning(
                            "local search fallback unavailable after remote interruption: %s",
                            exc,
                        )
                        _record_remote_search_failure(batch, "remote_compute_unavailable")
                        return
        engine = search_engine
        if engine is None:
            _record_remote_search_failure(batch, "remote_compute_unavailable")
            return
        ok_rows = []
        for fid, meta, file_bytes in batch:
            if abort_event.is_set():
                _bump(done=1, errors=1, dim_updates={'search': (1, 0, 1)})
                continue
            try:
                try:
                    prepared = _prepare_search_tensor(engine, file_bytes)
                except Exception as exc:
                    from services.search_source_policy import classify_decode_error
                    diagnostic = classify_decode_error(exc, meta[2], file_bytes)
                    if diagnostic is None:
                        raise
                    _record_search_result(fid, meta, None, diagnostic=diagnostic)
                    _bump(done=1, dim_updates={'search': (1, 0, 0)})
                    continue
                with search_inference_lock:
                    if abort_event.is_set():
                        _bump(done=1, errors=1, dim_updates={'search': (1, 0, 1)})
                        continue
                    vec = _forward_search_tensor(engine, prepared)
                if vec is None:
                    _record_search_result(fid, meta, None)
                    _bump(done=1, dim_updates={'search': (1, 0, 0)})
                else:
                    ok_rows.append((fid, meta, vec))
            except Exception as exc:
                logger.error("local search fallback failed file_id=%d: %s", fid, exc)
                _record_search_result(fid, meta, None)
                _bump(done=1, dim_updates={'search': (1, 0, 0)})

        if not ok_rows:
            return
        paths = [meta[0] for _fid, meta, _vec in ok_rows]
        features = [vec for _fid, _meta, vec in ok_rows]
        fids_map = {meta[0]: fid for fid, meta, _vec in ok_rows}
        with search_commit_lock:
            fatal_code = (state.get("fatal_error") or {}).get("error_code")
            if fatal_code == "search_batch_commit_failed":
                _bump(
                    done=len(ok_rows),
                    errors=len(ok_rows),
                    dim_updates={'search': (len(ok_rows), 0, len(ok_rows))},
                )
                return
            try:
                append_kwargs = {}
                if search_commit_buffer is not None:
                    append_kwargs = {
                        "path_to_relative": {
                            meta[0]: meta[1] for _fid, meta, _vec in ok_rows
                        },
                        "commit_buffer": search_commit_buffer,
                    }
                flushed = set(_append_search_features(
                    paths, features, fids_map, search_sig, **append_kwargs,
                ))
            except Exception as exc:
                _bump(done=len(ok_rows), dim_updates={'search': (len(ok_rows), 0, 0)})
                _stop_search_commit([fid for fid, _meta, _vec in ok_rows], exc)
                return
            if len(flushed) != len(ok_rows):
                _bump(done=len(ok_rows), dim_updates={'search': (len(ok_rows), 0, 0)})
                _stop_search_commit([fid for fid, _meta, _vec in ok_rows])
                return
        _bump(
            done=len(ok_rows),
            success=len(ok_rows),
            dim_updates={'search': (len(ok_rows), len(ok_rows), 0)},
        )
        _record_fanout_success(state, "search", len(ok_rows))

    def _process_remote_search_batch(batch, *, include_face=False):
        if use_universal_remote_search:
            try:
                if include_face:
                    import base64
                    import numpy as np

                    payloads = [fb for _fid, _meta, fb in batch]
                    extensions = [
                        (meta[2] if meta and len(meta) > 2 and meta[2] else ".jpg")
                        for _fid, meta, _fb in batch
                    ]
                    results = _rc.remote_infer_ai(
                        payloads, ["face", "search"], extensions=extensions
                    )
                    if len(results) != len(batch):
                        raise RuntimeError(
                            "universal remote fused face+search batch returned an incomplete result"
                        )
                    _handle_remote_face_slots(batch, results)
                    decoded = []
                    for result in results:
                        slot = result.get("search") or {}
                        err_code = str(slot.get("error_code") or "").strip()
                        b64 = slot.get("embedding_b64") or ""
                        if err_code or not b64:
                            decoded.append((None, err_code or "image_decode_failed"))
                            continue
                        vec = np.frombuffer(base64.b64decode(b64), dtype=np.float32).copy()
                        if vec.size <= 0 or not np.isfinite(vec).all() or not np.any(vec != 0):
                            decoded.append((None, "search_encode_failed"))
                            continue
                        decoded.append((vec, ""))
                else:
                    decoded = _encode_universal_remote_search_batch(batch)
            except _rc.RemoteComputeUnavailable as exc:
                logger.warning(
                    "read-once universal remote search unavailable count=%d fused_face=%s: %s",
                    len(batch), include_face, exc,
                )
                if include_face:
                    if not _rc.is_remote_only("face"):
                        _fallback_local_face_batch(batch)
                    else:
                        _record_remote_face_failure(batch, "remote_compute_unavailable")
                if not _rc.is_remote_only("search") and not abort_event.is_set():
                    _fallback_local_search_batch(batch)
                else:
                    _record_remote_search_failure(batch, "remote_compute_unavailable")
                return
            except Exception as exc:
                logger.error(
                    "read-once universal remote search batch failed count=%d fused_face=%s: %s",
                    len(batch), include_face, exc,
                )
                if include_face:
                    _record_remote_face_failure(batch, "face_remote_batch_failed")
                _record_remote_search_failure(batch, "search_remote_batch_failed")
                return

            ok_rows = []
            bad_rows = []
            for (fid, meta, file_bytes), (vec, err_code) in zip(batch, decoded):
                if vec is not None:
                    ok_rows.append((fid, meta, vec))
                else:
                    bad_rows.append((fid, meta, file_bytes, err_code))

            for fid, meta, file_bytes, err_code in bad_rows:
                diag = _classify_remote_search_item_error(err_code, meta, file_bytes)
                _record_search_result(fid, meta, None, diagnostic=diag)
                _bump(done=1, dim_updates={'search': (1, 0, 0)})

            if not ok_rows:
                return

            paths = [meta[0] for _fid, meta, _vec in ok_rows]
            features = [vec for _fid, _meta, vec in ok_rows]
            file_ids = {meta[0]: fid for fid, meta, _vec in ok_rows}
            with search_commit_lock:
                fatal_code = (state.get("fatal_error") or {}).get("error_code")
                if fatal_code == "search_batch_commit_failed":
                    _bump(
                        done=len(ok_rows),
                        errors=len(ok_rows),
                        dim_updates={'search': (len(ok_rows), 0, len(ok_rows))},
                    )
                    return
                try:
                    append_kwargs = {}
                    if search_commit_buffer is not None:
                        append_kwargs = {
                            "path_to_relative": {
                                meta[0]: meta[1] for _fid, meta, _vec in ok_rows
                            },
                            "commit_buffer": search_commit_buffer,
                        }
                    flushed = set(_append_search_features(
                        paths, features, file_ids, search_sig,
                        **append_kwargs,
                    ))
                except Exception as exc:
                    logger.error(
                        "read-once universal remote search commit failed count=%d: %s",
                        len(ok_rows), exc,
                    )
                    _bump(done=len(ok_rows), dim_updates={'search': (len(ok_rows), 0, 0)})
                    _stop_search_commit([fid for fid, _meta, _vec in ok_rows], exc)
                    return
                if len(flushed) != len(ok_rows):
                    _bump(done=len(ok_rows), dim_updates={'search': (len(ok_rows), 0, 0)})
                    _stop_search_commit([fid for fid, _meta, _vec in ok_rows])
                    return
            _bump(
                done=len(ok_rows),
                success=len(ok_rows),
                dim_updates={'search': (len(ok_rows), len(ok_rows), 0)},
            )
            _record_fanout_success(state, "search", len(ok_rows))
            return

        try:
            features = _encode_search_batch_from_bytes(batch)
        except Exception as exc:
            logger.error(
                "read-once remote search batch failed count=%d: %s",
                len(batch), exc,
            )
            _record_remote_search_failure(batch, "search_remote_batch_failed")
            return

        paths = [meta[0] for _fid, meta, _file_bytes in batch]
        file_ids = {meta[0]: fid for fid, meta, _file_bytes in batch}
        with search_commit_lock:
            fatal_code = (state.get("fatal_error") or {}).get("error_code")
            if fatal_code == "search_batch_commit_failed":
                _bump(
                    done=len(batch),
                    errors=len(batch),
                    dim_updates={'search': (len(batch), 0, len(batch))},
                )
                return
            try:
                append_kwargs = {}
                if search_commit_buffer is not None:
                    append_kwargs = {
                        "path_to_relative": {
                            meta[0]: meta[1] for _fid, meta, _file_bytes in batch
                        },
                        "commit_buffer": search_commit_buffer,
                    }
                flushed = set(_append_search_features(
                    paths, features, file_ids, search_sig,
                    **append_kwargs,
                ))
            except Exception as exc:
                logger.error(
                    "read-once remote search batch commit failed count=%d: %s",
                    len(batch), exc,
                )
                _bump(done=len(batch), dim_updates={'search': (len(batch), 0, 0)})
                _stop_search_commit([fid for fid, _meta, _bytes in batch], exc)
                return
            if len(flushed) != len(batch):
                _bump(done=len(batch), dim_updates={'search': (len(batch), 0, 0)})
                _stop_search_commit([fid for fid, _meta, _bytes in batch])
                return
        _bump(
            done=len(batch),
            success=len(batch),
            dim_updates={'search': (len(batch), len(batch), 0)},
        )
        _record_fanout_success(state, "search", len(batch))

    def _remote_search_worker():
        while True:
            entry = search_batch_queue.get()
            try:
                if entry is sentinel:
                    return
                if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[1], bool):
                    batch, include_face = entry
                else:
                    batch, include_face = entry, False
                if abort_event.is_set():
                    dim_abort = {'search': (len(batch), 0, len(batch))}
                    extra = 0
                    if include_face:
                        dim_abort['face'] = (len(batch), 0, len(batch))
                        extra = len(batch)
                    _bump(
                        done=len(batch) + extra,
                        errors=len(batch) + extra,
                        dim_updates=dim_abort,
                    )
                    continue
                _process_remote_search_batch(batch, include_face=include_face)
            finally:
                search_batch_queue.task_done()

    def _worker():
        nonlocal search_engine
        while True:
            item = work_queue.get()
            try:
                if item is sentinel:
                    return
                if abort_event.is_set():
                    continue
                fid, meta, file_bytes = item
                if fid in thumbnail_ids:
                    try:
                        result = _fanout_thumbnail_from_bytes(fid, meta, file_bytes, thumb_sig)
                        if not isinstance(result, dict):
                            result = {
                                'success': bool(result),
                                'relative_path': meta[1],
                                'orig_width': 0, 'orig_height': 0,
                                'error_code': '' if result else 'thumbnail_generation_failed',
                            }
                        result.setdefault('extension', meta[2])
                        result.setdefault('relative_path', meta[1])
                        result.setdefault('file_id', int(fid))
                        if not result.get('success'):
                            error_code = result.get('error_code') or 'thumbnail_generation_failed'
                            result['error_code'] = error_code
                            result['diagnostic'] = result.get('diagnostic') or _thumbnail_failure_record(
                                fid, error_code, meta[2], meta[3], file_bytes
                            )
                            terminal = result['diagnostic'].get(
                                'retry_disposition'
                            ) == 'skip_until_source_or_config_changes'
                            _record_fanout_failure(
                                state, 'thumbnail', result['diagnostic'].get(
                                    'error_code', error_code
                                ), int(fid), meta[2], abort_event, terminal=terminal,
                            )
                            result['_fanout_failure_noted'] = True
                            result['diagnostic']['_fanout_failure_noted'] = True
                        with thumbnail_lock:
                            thumbnail_pending.append((
                                'success' if result.get('success') else 'failure',
                                int(fid), result,
                            ))
                        _flush_thumbnail_checkpoint()
                    except Exception as e:
                        diagnostic = _thumbnail_failure_record(
                            fid, 'thumbnail_internal_error', meta[2], meta[3], file_bytes
                        )
                        _record_fanout_failure(
                            state, 'thumbnail', diagnostic['error_code'], int(fid),
                            meta[2], abort_event,
                        )
                        diagnostic['_fanout_failure_noted'] = True
                        with thumbnail_lock:
                            thumbnail_pending.append((
                                'failure', int(fid), {
                                    'file_id': int(fid), 'relative_path': meta[1],
                                    'extension': meta[2], 'file_type': meta[3],
                                    'success': False, 'error_code': 'thumbnail_internal_error',
                                    'diagnostic': diagnostic,
                                },
                            ))
                        _flush_thumbnail_checkpoint()
                        logger.debug('read-once thumbnail failed file_id=%d: %s', fid, e)

                fused_face_search = bool(
                    can_fuse_face_search and (fid in face_ids) and (fid in search_ids)
                )

                if fid in face_ids and not fused_face_search:
                    if need_face_only_remote:
                        _queue_remote_face(fid, meta, file_bytes)
                    else:
                        try:
                            result = _fanout_face_from_bytes(fid, meta, file_bytes, face_sig)
                            ok = bool(result.get('success')) if isinstance(result, dict) else bool(result)
                            _bump(
                                done=1,
                                success=1 if ok else 0,
                                errors=0 if ok else 1,
                                dim_updates={'face': (1, 1 if ok else 0, 0 if ok else 1)},
                            )
                            if ok:
                                _record_fanout_success(state, 'face')
                            else:
                                diagnostic = result['diagnostic'] if isinstance(result, dict) else {
                                    'error_code': 'face_processing_failed',
                                    'retry_disposition': 'retry_next_run',
                                    'diagnostic_version': 'legacy-result',
                                }
                                terminal = _queue_face_failure(fid, meta, diagnostic)
                                _record_fanout_failure(
                                    state, 'face', diagnostic['error_code'], fid,
                                    meta[2], abort_event, terminal=terminal,
                                )
                        except Exception as e:
                            from services.image_failure_diagnostics import classify_runtime_failure
                            _bump(done=1, errors=1, dim_updates={'face': (1, 0, 1)})
                            stage = getattr(e, 'stage', 'face_processing')
                            error_code = getattr(e, 'error_code', 'face_processing_failed')
                            exception_type = getattr(e, 'exception_type', _safe_exception_type(e))
                            diagnostic = classify_runtime_failure(
                                error_code, meta[2], failure_stage=stage,
                                exception_type=exception_type,
                            )
                            terminal = _queue_face_failure(fid, meta, diagnostic)
                            _record_fanout_failure(
                                state, 'face', diagnostic['error_code'], fid,
                                meta[2], abort_event, terminal=terminal,
                            )
                            logger.warning(
                                'read-once face failed file_id=%d stage=%s exception_type=%s',
                                fid, stage, exception_type,
                            )

                if fid in search_ids:
                    if remote_search:
                        _queue_remote_search(fid, meta, file_bytes, include_face=fused_face_search)
                    else:
                        try:
                            if abort_event.is_set() or not _sample_vram():
                                continue
                            if search_engine is None:
                                with search_inference_lock:
                                    if search_engine is None and not abort_event.is_set():
                                        from services.image_search import SearchModelUnavailable
                                        try:
                                            search_engine = _encoding_search_engine()
                                        except SearchModelUnavailable as exc:
                                            with _lock:
                                                state['fatal_error'] = {
                                                    'dimension': 'search', 'error_code': 'search_model_unavailable',
                                                    'threshold': 1, 'message': str(exc),
                                                    'recoverable': False,
                                                }
                                            abort_event.set()
                                            continue
                            if abort_event.is_set():
                                continue
                            engine = search_engine
                            try:
                                prepared = _prepare_search_tensor(engine, file_bytes)
                            except Exception as exc:
                                from services.search_source_policy import classify_decode_error
                                diagnostic = classify_decode_error(exc, meta[2], file_bytes)
                                if diagnostic is None:
                                    raise
                                logger.warning('search source rejected id=%d reason=%s', fid, diagnostic['error_code'])
                                _record_search_result(fid, meta, None, diagnostic=diagnostic)
                                continue
                            # Bounded fanout workers overlap CPU work; a single
                            # local model/device forward remains serialized.
                            with search_inference_lock:
                                if abort_event.is_set():
                                    continue
                                value = _forward_search_tensor(engine, prepared)
                            _record_search_result(fid, meta, value)
                        except Exception as e:
                            logger.error('read-once search failed file_id=%d: %s', fid, e)
                            _record_search_result(fid, meta, None)
                        finally:
                            with _lock:
                                state['done'] += 1
                                _bump_dimension_progress_locked(state, 'search', done=1)
            finally:
                work_queue.task_done()

    reader_thread = threading.Thread(target=_reader_coordinator, daemon=True)
    reader_thread.start()
    if need_face_only_remote:
        face_batch_workers = [
            threading.Thread(target=_remote_face_worker, daemon=True)
            for _ in range(face_queue_depth)
        ]
        for face_worker in face_batch_workers:
            face_worker.start()
    if remote_search:
        search_batch_workers = [
            threading.Thread(target=_remote_search_worker, daemon=True)
            for _ in range(search_queue_depth)
        ]
        for search_worker in search_batch_workers:
            search_worker.start()
    vram_thread = None
    if search_ids and not remote_search:
        vram_thread = threading.Thread(target=_vram_monitor, daemon=True)
        vram_thread.start()
    workers = [
        threading.Thread(target=_worker, daemon=True)
        for _ in range(fanout_workers)
    ]
    for worker in workers:
        worker.start()

    try:
        for worker in workers:
            worker.join()
    finally:
        reader_thread.join()
        if need_face_only_remote:
            with face_batch_lock:
                tail_face_batch = list(face_pending)
                face_pending.clear()
            if tail_face_batch:
                face_batch_queue.put(tail_face_batch)
            for _ in face_batch_workers:
                face_batch_queue.put(sentinel)
            face_batch_queue.join()
            for face_worker in face_batch_workers:
                face_worker.join()
        if remote_search:
            with search_lock:
                tail_batch = (
                    (list(search_pending), search_pending_include_face)
                    if search_pending
                    else None
                )
                search_pending.clear()
            if tail_batch is not None:
                search_batch_queue.put(tail_batch)
            for _ in search_batch_workers:
                search_batch_queue.put(sentinel)
            search_batch_queue.join()
            for search_worker in search_batch_workers:
                search_worker.join()
        _flush_face_failures(force=True)
        if vram_thread is not None:
            abort_event.set()
            vram_thread.join(timeout=6)

    _flush_thumbnail_checkpoint(force=True)

    if search_ids and not remote_search:
        with search_lock:
            fatal_code = (state.get('fatal_error') or {}).get('error_code')
            if fatal_code not in {'search_batch_commit_failed', 'search_failure_state_write_failed'}:
                _flush_search_locked("final")

    # Flush even when stopping before publication. Keep the completed work
    # resumable without advancing the active FAISS/Parquet generation.
    fatal_code = (state.get('fatal_error') or {}).get('error_code')
    if search_commit_buffer is not None and fatal_code not in {
        'search_batch_commit_failed', 'search_failure_state_write_failed',
    }:
        try:
            _checkpoint_search_commit_buffer(search_commit_buffer, search_sig)
        except Exception as exc:
            logger.exception('read-once search tail commit failed: %s', exc)
            _stop_search_commit([], exc)


def _color_worker_count(count):
    default = min(28, max(2, (os.cpu_count() or 4) - 2))
    try:
        workers = int(os.environ.get('AISMART_COLOR_WORKERS', default))
    except ValueError:
        workers = default
    return min(count, max(1, min(32, workers)))


def _color_worker_pool(workers):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    from services.color_extract import init_color_process

    return ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn'),
                               initializer=init_color_process)


def _local_media_input(meta, thumbnail_store):
    if not meta:
        raise FileNotFoundError('missing file metadata')
    if thumbnail_store is None:
        if not meta[0] or not os.path.isfile(meta[0]):
            raise FileNotFoundError('missing original')
        return meta[0]
    from services.thumb_store import make_thumbnail_key

    # The original may be offline; a thumbnail is a complete input on its own.
    if not meta[1]:
        raise FileNotFoundError('missing thumbnail key')
    data, _mime = thumbnail_store.load(make_thumbnail_key(meta[1]))
    if not data:
        raise FileNotFoundError('missing thumbnail')
    return data


def _commit_color_batch(rows, signature):
    from models.database import get_colors_session, FileColor
    from services import signature_store

    if not rows:
        return
    session = get_colors_session()
    try:
        existing = {
            row.file_id: row
            for row in session.query(FileColor).filter(
                FileColor.file_id.in_([fid for fid, _ in rows])
            ).all()
        }
        # Stable insertion order, even when workers finish out of order.
        for fid, colors_json in rows:
            if fid in existing:
                existing[fid].dominant_colors = colors_json
            else:
                session.add(FileColor(file_id=fid, dominant_colors=colors_json))
        session.commit()
    finally:
        session.close()
    # Count success only when both writes are durable. If the signature write
    # fails, stale/missing work can be replayed without duplicating color rows.
    signature_store.record_signatures_batch([(fid, 'color', signature) for fid, _ in rows])


def _run_color_dimension(file_ids, universe, state):
    """Run bounded image workers with one ordered, checkpointing SQLite writer."""
    from concurrent.futures.process import BrokenProcessPool
    from itertools import islice
    from services.color_extract import extract_convergence_colors
    from services.signatures import color_signature

    if not file_ids:
        return
    workers = _color_worker_count(len(file_ids))
    # Snapshot the input in the configured coordinator context. Workers receive
    # only image bytes or a resolved original path, never an ORM/DB connection.
    thumbnail_store = None
    if _dimension_source('color') == 'thumbnail':
        from services.thumb_store import get_thumb_store
        thumbnail_store = get_thumb_store()
    sig = color_signature()
    with _lock:
        state['current_dimension'] = 'color'
        state['status_text'] = f'color {len(file_ids)} files ({workers} workers)...'
    logger.info('color convergence: %d files, %d workers', len(file_ids), workers)

    def note_error(fid, exc):
        code = _safe_exception_type(exc)
        meta = universe.get(fid)
        with _lock:
            state['errors'] += 1
            state['done'] += 1
            _bump_dimension_progress_locked(state, 'color', done=1, errors=1)
            summary = state.setdefault('error_summary', {}).setdefault('color', {})
            summary[code] = summary.get(code, 0) + 1
            samples = state.setdefault('error_samples', [])
            if len(samples) < 5:
                samples.append({'dimension': 'color', 'file_id': int(fid),
                                'extension': meta[2] if meta else '', 'error_code': code})
        err_msg = str(exc)
        is_terminal_decode = (
            code.endswith(('UnidentifiedImageError', 'DecompressionBombError', 'SyntaxError'))
            or err_msg in {'empty_image_payload', 'image_decode_failed', 'no colors extracted'}
        )
        if is_terminal_decode:
            try:
                from services import signature_store
                src_size, src_mtime = None, None
                if meta and meta[0]:
                    try:
                        st = os.stat(meta[0])
                        src_size, src_mtime = int(st.st_size), int(st.st_mtime_ns)
                    except OSError:
                        pass
                signature_store.record_failures_batch([{
                    'file_id': int(fid),
                    'dimension': 'color',
                    'signature': sig,
                    'error_code': err_msg if err_msg in {'empty_image_payload', 'image_decode_failed'} else code,
                    'failure_stage': 'color_decode',
                    'failure_class': 'source',
                    'reason_key': code,
                    'reason_text': err_msg[:200],
                    'retry_disposition': 'skip_until_source_or_config_changes',
                    'declared_extension': meta[2] if meta and len(meta) > 2 else '',
                    'diagnostic_version': 1,
                    'source_size': src_size,
                    'source_mtime_ns': src_mtime,
                }])
            except Exception:
                pass
        logger.debug('color convergence failed file_id=%d (%s)', fid, code)

    all_color_fids = list(file_ids)
    remaining_fids = all_color_fids
    from services import remote_compute as _rc
    use_remote_color = _rc.should_try_remote('color')
    if use_remote_color:
        if not _rc._candidate_targets('color'):
            if _rc.is_remote_only('color'):
                with _lock:
                    state['fatal_error'] = {
                        'dimension': 'color',
                        'error_code': 'remote_compute_unavailable',
                        'message': '远程算力节点不可用（color 当前为仅远程模式，已暂停且保留检查点）',
                        'recoverable': True,
                    }
                return
            logger.warning("远程色调节点不可用，降级本地主色调提取")
            use_remote_color = False

    if use_remote_color:
        pipe = _rc.get_remote_pipeline_settings('color')
        color_batch_size = max(1, min(128, int(pipe['batch_size'])))
        byte_cap = int(getattr(_rc, 'REMOTE_JSON_BATCH_MAX_BYTES', 24 * 1024 * 1024))
        with _lock:
            state['status_text'] = (
                f'color {len(all_color_fids)} files '
                f'(remote concurrency={pipe["concurrency"]}, batch={color_batch_size})...'
            )
        logger.info('color convergence: %d files (remote worker, concurrency=%d, batch=%d)',
                    len(all_color_fids), pipe['concurrency'], color_batch_size)
        completed_color_fids = set()
        fell_back = False

        def _iter_color_batches():
            send_items = []
            send_fids = []
            batch_bytes = 0
            for fid, meta, raw_or_exc, is_thumb in _iter_prefetched_media_inputs(
                all_color_fids,
                universe,
                thumbnail_store,
                lambda: not state['running'],
                chunk_size=512,
            ):
                if isinstance(raw_or_exc, BaseException):
                    completed_color_fids.add(fid)
                    note_error(fid, raw_or_exc)
                    continue
                raw = raw_or_exc
                ext = meta[2] if meta and len(meta) > 2 else '.jpg'
                if send_items and (len(send_items) >= color_batch_size or (batch_bytes + len(raw)) > byte_cap):
                    yield (send_fids, send_items)
                    send_items, send_fids = [], []
                    batch_bytes = 0
                send_items.append({'bytes': raw, 'extension': ext, 'thumbnail': is_thumb})
                send_fids.append(fid)
                batch_bytes += len(raw)
                if len(send_items) >= color_batch_size or batch_bytes >= byte_cap:
                    yield (send_fids, send_items)
                    send_items, send_fids = [], []
                    batch_bytes = 0
            if send_items:
                yield (send_fids, send_items)

        pending_color_commits = []

        def _flush_color_commits() -> bool:
            if not pending_color_commits:
                return True
            to_write = list(pending_color_commits)
            pending_color_commits.clear()
            try:
                _commit_color_batch(to_write, sig)
            except Exception as exc:
                for fid, _ in to_write:
                    note_error(fid, exc)
                logger.exception('color batch checkpoint failed; stopping before the next batch')
                return False
            completed_color_fids.update(fid for fid, _ in to_write)
            with _lock:
                state['success'] += len(to_write)
                state['done'] += len(to_write)
                _bump_dimension_progress_locked(
                    state, 'color', done=len(to_write), success=len(to_write)
                )
            return True

        try:
            for (send_fids, _send_items), remote_results in _rc.pipelined_remote_batches(
                _iter_color_batches(),
                lambda b: _rc.remote_extract_colors(b[1]),
                concurrency=pipe['concurrency'],
                should_cancel=lambda: not state['running'],
            ):
                for fid, item in zip(send_fids, remote_results):
                    if item.get('success') and item.get('colors_json'):
                        pending_color_commits.append((fid, item['colors_json']))
                    else:
                        completed_color_fids.add(fid)
                        note_error(fid, RuntimeError(item.get('error_code') or 'remote_color_failed'))
                if len(pending_color_commits) >= 256:
                    if not _flush_color_commits():
                        return
            if not _flush_color_commits():
                return
        except _rc.RemoteComputeUnavailable as exc:
            if not _flush_color_commits():
                return
            if _rc.is_remote_only('color'):
                with _lock:
                    state['fatal_error'] = {
                        'dimension': 'color',
                        'error_code': 'remote_compute_unavailable',
                        'message': str(exc),
                        'recoverable': True,
                    }
                return
            logger.warning("远程色调批次中断，剩余降级本地处理: %s", exc)
            remaining_fids = [fid for fid in all_color_fids if fid not in completed_color_fids]
            fell_back = True
        if not fell_back:
            return

    pool = _color_worker_pool(workers) if workers > 1 else None
    local_window = min(256, max(32, 8 * workers))
    prefetched_local = _iter_prefetched_media_inputs(
        remaining_fids,
        universe,
        thumbnail_store,
        lambda: not state['running'],
        chunk_size=512,
        read_original_bytes=False,
    )
    try:
        # A bounded window covers both in-flight jobs and uncommitted results.
        # 1 worker is kept as a serial baseline / diagnostic mode.
        while state['running']:
            batch = list(islice(prefetched_local, local_window))
            if not batch:
                break
            results = []
            futures = []
            for fid, _meta, source_or_exc, _is_thumb in batch:
                if not state['running']:
                    return
                if isinstance(source_or_exc, BaseException):
                    note_error(fid, source_or_exc)
                    continue
                source = source_or_exc
                try:
                    if pool is None:
                        colors = extract_convergence_colors(source)
                        if not colors:
                            raise RuntimeError('no colors extracted')
                        results.append((fid, colors))
                    else:
                        futures.append((fid, pool.submit(extract_convergence_colors, source)))
                except BrokenProcessPool as exc:
                    note_error(fid, exc)
                    logger.error('color worker pool stopped during submission: %s', exc)
                    return
                except Exception as exc:
                    note_error(fid, exc)
            for fid, future in futures:
                if not state['running']:
                    return
                try:
                    colors = future.result()
                    if not colors:
                        raise RuntimeError('no colors extracted')
                    results.append((fid, colors))
                except BrokenProcessPool as exc:
                    note_error(fid, exc)
                    logger.error('color worker pool exited before the batch was persisted: %s', exc)
                    return
                except Exception as exc:
                    note_error(fid, exc)
            if not state['running']:
                return
            try:
                _commit_color_batch(results, sig)
            except Exception as exc:
                for fid, _ in results:
                    note_error(fid, exc)
                logger.exception('color batch checkpoint failed; stopping before the next batch')
                return
            with _lock:
                state['success'] += len(results)
                state['done'] += len(results)
                _bump_dimension_progress_locked(
                    state, 'color', done=len(results), success=len(results)
                )
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)


def _face_decode_failure_record(fid, meta, error, signature):
    """Build one terminal failure row for a source neither decoder can read."""
    from services.image_failure_diagnostics import classify_source_failure

    path = meta[0] if meta else None
    extension = meta[2] if meta and len(meta) > 2 else ''
    diagnostic = classify_source_failure(
        'face_source_decode_failed', extension, getattr(error, 'source_head', b''),
    )
    if path:
        try:
            stat = os.stat(path)
            diagnostic['source_size'] = int(stat.st_size)
            diagnostic['source_mtime_ns'] = int(stat.st_mtime_ns)
        except OSError:
            pass
    payload = dict(diagnostic)
    payload.update(file_id=int(fid), dimension='face', signature=signature)
    return payload


def _record_face_terminal_failure(payload, state):
    """Persist a proven-unreadable face source so later runs skip it.

    This mirrors the thumbnail/search source-exception policy: a deterministic
    decode failure is closed as skip_until_source_or_config_changes and is not
    counted as a retryable error, so a repeated run cannot loop forever.
    """
    from services import signature_store

    try:
        signature_store.record_failures_batch([payload])
    except Exception:
        with _lock:
            state['errors'] += 1
        logger.exception(
            'face terminal failure write failed file_id=%s', payload.get('file_id')
        )
        return
    with _lock:
        state['known_terminal_failures'] += 1


def _run_face_dimension(file_ids, universe, state):
    from datetime import datetime
    import numpy as np
    from models.database import get_faces_session, Face, FaceScan
    from services.face_recognition import get_face_service
    from services.signatures import face_signature
    from services import signature_store
    sig = face_signature()
    with _lock:
        state['current_dimension'] = 'face'
        state['status_text'] = f'face {len(file_ids)} files...'
    from services import face_remote_inference
    if file_ids and face_remote_inference.enabled():
        with _lock:
            state['done'] += len(file_ids)
            state['errors'] += len(file_ids)
            _bump_dimension_progress_locked(
                state, 'face', done=len(file_ids), errors=len(file_ids)
            )
            state['fatal_error'] = {
                'dimension': 'face',
                'error_code': 'remote_face_requires_read_once_fanout',
                'threshold': 0,
            }
            state['status_text'] = 'remote face inference requires hdd-readonce schedule'
        return

    from services import remote_compute as _rc
    if file_ids and not face_remote_inference.enabled() and _rc.should_try_remote('face'):
        if not _rc._candidate_targets('face'):
            if _rc.is_remote_only('face'):
                with _lock:
                    state['fatal_error'] = {
                        'dimension': 'face',
                        'error_code': 'remote_compute_unavailable',
                        'message': '远程算力节点不可用（face 当前为仅远程模式，已暂停且保留检查点）',
                        'recoverable': True,
                    }
                return
            logger.warning("远程人脸检测节点不可用，降级本地检测")
        else:
            from types import SimpleNamespace
            source_mode = _dimension_source('face')
            pipe = _rc.get_remote_pipeline_settings('face')
            face_batch_size = max(1, min(64, int(pipe['batch_size'])))
            byte_cap = int(getattr(_rc, 'REMOTE_JSON_BATCH_MAX_BYTES', 24 * 1024 * 1024))
            with _lock:
                state['status_text'] = (
                    f'face {len(file_ids)} files '
                    f'(remote concurrency={pipe["concurrency"]}, batch={face_batch_size})...'
                )
            rem = iter(file_ids)
            fell_back = False

            def _iter_face_batches():
                payloads, exts, valid_fids, heads = [], [], [], []
                batch_bytes = 0
                for fid in rem:
                    if not state['running']:
                        return
                    meta = universe.get(fid)
                    path, tmp = _input_path_for_dimension('face', fid, meta, source_mode) if meta else (None, None)
                    try:
                        if not path or not os.path.isfile(path):
                            raise FileNotFoundError(fid)
                        with open(path, 'rb') as fh:
                            raw = fh.read()
                    except Exception:
                        with _lock:
                            state['errors'] += 1
                            state['done'] += 1
                            _bump_dimension_progress_locked(state, 'face', done=1, errors=1)
                        continue
                    finally:
                        _cleanup_temp(tmp)
                    if not raw:
                        _record_face_terminal_failure(
                            _face_decode_failure_record(fid, meta, SimpleNamespace(source_head=b''), sig),
                            state,
                        )
                        with _lock:
                            state['done'] += 1
                            _bump_dimension_progress_locked(state, 'face', done=1, errors=1)
                        continue
                    if payloads and (len(payloads) >= face_batch_size or (batch_bytes + len(raw)) > byte_cap):
                        yield (valid_fids, payloads, exts, heads)
                        payloads, exts, valid_fids, heads = [], [], [], []
                        batch_bytes = 0
                    payloads.append(raw)
                    exts.append(meta[2] if meta and len(meta) > 2 else '.jpg')
                    valid_fids.append(fid)
                    heads.append(raw[:64])
                    batch_bytes += len(raw)
                    if len(payloads) >= face_batch_size or batch_bytes >= byte_cap:
                        yield (valid_fids, payloads, exts, heads)
                        payloads, exts, valid_fids, heads = [], [], [], []
                        batch_bytes = 0
                if payloads:
                    yield (valid_fids, payloads, exts, heads)

            try:
                for (valid_fids, _payloads, _exts, heads), out_items in _rc.pipelined_remote_batches(
                    _iter_face_batches(),
                    lambda b: _rc.remote_infer_ai(b[1], ['face'], extensions=b[2]),
                    concurrency=pipe['concurrency'],
                    should_cancel=lambda: not state['running'],
                ):
                    batch_ok_faces = []
                    for fid, head, item in zip(valid_fids, heads, out_items):
                        face_slot = item.get('face') or {}
                        if face_slot.get('error_code'):
                            _record_face_terminal_failure(
                                _face_decode_failure_record(fid, universe.get(fid), SimpleNamespace(source_head=head), sig),
                                state,
                            )
                            with _lock:
                                state['done'] += 1
                                _bump_dimension_progress_locked(state, 'face', done=1, errors=1)
                            continue
                        batch_ok_faces.append((fid, face_slot.get('faces') or []))
                    if batch_ok_faces:
                        _persist_remote_face_batch(batch_ok_faces, sig, state)
                        with _lock:
                            state['success'] += len(batch_ok_faces)
                            state['done'] += len(batch_ok_faces)
                            _bump_dimension_progress_locked(
                                state,
                                'face',
                                done=len(batch_ok_faces),
                                success=len(batch_ok_faces),
                            )
            except _rc.RemoteComputeUnavailable as exc:
                if _rc.is_remote_only('face'):
                    with _lock:
                        state['fatal_error'] = {
                            'dimension': 'face',
                            'error_code': 'remote_compute_unavailable',
                            'message': str(exc),
                            'recoverable': True,
                        }
                    return
                logger.warning("远程人脸批次中断，剩余降级本地: %s", exc)
                retry_fids = []
                for b in exc.uncompleted_batches:
                    retry_fids.extend(b[0])
                file_ids = retry_fids + list(rem)
                fell_back = True
            if not fell_back:
                return

    if file_ids and not _face_service_available():
        with _lock:
            state['done'] += len(file_ids)
            state['errors'] += len(file_ids)
            _bump_dimension_progress_locked(
                state, 'face', done=len(file_ids), errors=len(file_ids)
            )
        return
    from services.face_recognition import prepare_face_image
    from services.parallel_batches import ordered_parallel, worker_budget

    service = get_face_service()
    source = _dimension_source('face')
    workers = worker_budget('AISMART_FACE_PREP_WORKERS', 8, 16)

    def prepare(fid):
        meta = universe.get(fid)
        if not meta:
            raise FileNotFoundError(fid)
        # Keep the previous Pillow-to-PNG normalization for thumbnail formats
        # such as AVIF which some OpenCV builds cannot decode directly.
        path, tmp = _input_path_for_dimension('face', fid, meta, source)
        try:
            if not path or not os.path.isfile(path):
                raise FileNotFoundError(fid)
            return prepare_face_image(path)
        finally:
            _cleanup_temp(tmp)

    with ordered_parallel(file_ids, prepare, workers=workers,
                          stopped=lambda: not state['running'], name='face-prepare') as prepared:
        for fid, future in prepared:
            if not state['running']:
                break
            try:
                image_bgr = future.result()
                faces = service.detect_faces_from_array(image_bgr) or []
                # Do not reread the image per face or hold a DB transaction while cropping.
                crops = [service.crop_face_array_to_blob(image_bgr, f['bbox']) for f in faces]
                face_session = get_faces_session()
                try:
                    _delete_faces_and_resync_persons(face_session, fid)
                    for face_data, crop in zip(faces, crops):
                        bbox = face_data['bbox']
                        face_session.add(Face(
                            file_id=fid,
                            bbox_x1=bbox[0], bbox_y1=bbox[1], bbox_x2=bbox[2], bbox_y2=bbox[3],
                            det_score=face_data.get('det_score', 0),
                            embedding=face_data['embedding'].astype(np.float32).tobytes(),
                            face_image=crop,
                            face_image_mime='image/jpeg',
                            age=face_data.get('age'),
                            gender=face_data.get('gender'),
                            created_time=datetime.now(),
                        ))
                    scan = face_session.get(FaceScan, fid)
                    if scan is None:
                        face_session.add(FaceScan(
                            file_id=fid, signature=sig, face_count=len(faces), updated_at=time.time()
                        ))
                    else:
                        scan.signature = sig
                        scan.face_count = len(faces)
                        scan.updated_at = time.time()
                    face_session.commit()
                except Exception:
                    face_session.rollback()
                    raise
                finally:
                    face_session.close()
                signature_store.record_signature(fid, 'face', sig)
                with _lock:
                    state['success'] += 1
                    state['faces_found'] = int(state.get('faces_found') or 0) + len(faces)
                    _bump_dimension_progress_locked(state, 'face', success=1)
            except Exception as e:
                if getattr(e, 'error_code', None) == 'face_source_decode_failed':
                    _record_face_terminal_failure(
                        _face_decode_failure_record(fid, universe.get(fid), e, sig), state,
                    )
                    with _lock:
                        _bump_dimension_progress_locked(state, 'face', errors=1)
                    logger.warning(
                        'face source decode failed; recorded terminal failure file_id=%d', fid,
                    )
                else:
                    with _lock:
                        state['errors'] += 1
                        _bump_dimension_progress_locked(state, 'face', errors=1)
                    logger.debug('face convergence failed file_id=%d: %s', fid, e)
            finally:
                with _lock:
                    state['done'] += 1
                    _bump_dimension_progress_locked(state, 'face', done=1)


def _cluster_faces_for_updated_face_artifacts(state):
    """Build/update Person rows after the face dimension has written Face rows."""
    with _lock:
        state['current_dimension'] = 'face_cluster'
        state['status_text'] = 'face clustering...'
    try:
        from services.face_recognition import get_face_service
        new_persons = get_face_service().cluster_faces()
        logger.info("face clustering completed: new_persons=%d", new_persons)
    except Exception as e:
        logger.warning("face clustering failed after face convergence: %s", e)
        with _lock:
            state['errors'] += 1


def _audit_face_completion(universe_ids, current_signature):
    """Persist a post-run face audit and return its report and path."""
    from services.persistence_repair import audit_face_persistence, write_audit_report

    report = audit_face_persistence(
        faces_db=config.FACES_DB_PATH,
        signature_db=config.SIG_DB_PATHS['face'],
        files_db=config.DATABASE_PATH,
        universe_ids=universe_ids,
        current_signature=current_signature,
    )
    report['profile'] = config.CURRENT_PROFILE
    report['created_at'] = time.time()
    filename = 'converge_face_%s_%d.json' % (
        time.strftime('%Y%m%d_%H%M%S'), time.time_ns() % 1_000_000
    )
    path = write_audit_report(
        report, os.path.join(config.DATABASE_DIR, 'persistence_audits', filename)
    )
    return report, str(path)


def _audit_thumbnail_completion(universe, current_signature):
    """Persist a signature-versus-entity thumbnail audit without reading BLOBs."""
    from services import signature_store
    from services.persistence_repair import write_audit_report

    universe_ids = {int(file_id) for file_id in universe}
    physical = _thumbnail_present_file_ids(universe)
    current = signature_store.current_file_ids('thumbnail', current_signature) & universe_ids
    terminal_failures = (
        signature_store.current_failure_file_ids('thumbnail', current_signature) & universe_ids
    )
    needs_reclassification = (
        signature_store.failure_file_ids_requiring_diagnosis('thumbnail', current_signature)
        & universe_ids
    )
    failure_summary = signature_store.current_failure_summary('thumbnail', current_signature)
    missing_physical = universe_ids - physical
    missing_current = universe_ids - current
    actionable_missing_physical = missing_physical - terminal_failures
    actionable_missing_current = missing_current - terminal_failures
    report = {
        'profile': config.CURRENT_PROFILE,
        'created_at': time.time(),
        'read_only': True,
        'current_universe': {
            'files': len(universe_ids),
            'physical_thumbnails': len(physical),
            'current_signatures': len(current),
            'missing_physical_thumbnails': len(missing_physical),
            'missing_current_signatures': len(missing_current),
            'current_signatures_without_thumbnail': len(current - physical),
            'thumbnails_without_current_signature': len((physical - current) - terminal_failures),
            'known_terminal_failures': len(terminal_failures),
            'actionable_missing_physical_thumbnails': len(actionable_missing_physical),
            'actionable_missing_current_signatures': len(actionable_missing_current),
            'needs_reclassification': len(needs_reclassification),
        },
        'failure_states': {
            'open_total': sum(item['count'] for item in failure_summary),
            'terminal_current_source_or_config': len(terminal_failures),
            'needs_reclassification': len(needs_reclassification),
            'by_reason': failure_summary,
        },
    }
    report['persistence_healthy'] = not any(
        report['current_universe'][name]
        for name in (
            'actionable_missing_physical_thumbnails',
            'actionable_missing_current_signatures',
            'current_signatures_without_thumbnail',
            'thumbnails_without_current_signature',
        )
    )
    report['source_quality_healthy'] = not terminal_failures
    report['acceptance_passed'] = report['persistence_healthy']
    report['run_outcome'] = (
        'passed' if report['persistence_healthy'] and report['source_quality_healthy']
        else 'completed_with_classified_source_exceptions' if report['persistence_healthy']
        else 'incomplete'
    )
    # Backward-compatible health means the requested processing acceptance: every source is
    # either current or has a structured current failure state. Source quality remains separate.
    report['healthy'] = report['acceptance_passed']
    filename = 'converge_thumbnail_%s_%d.json' % (
        time.strftime('%Y%m%d_%H%M%S'), time.time_ns() % 1_000_000
    )
    path = write_audit_report(
        report, os.path.join(config.DATABASE_DIR, 'persistence_audits', filename)
    )
    return report, str(path)


_scene_cache = None

def _scene_model():
    global _scene_cache
    if _scene_cache is None:
        from services.signatures import SCENE_MODEL, local_scene_backend

        if local_scene_backend() == 'onnx':
            from services.scene_local_runtime import load_bundled_local_scene
            runtime = load_bundled_local_scene()
            _scene_cache = (runtime, None, runtime.prepare, 'onnx')
        else:
            import torch
            import birder
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            net, model_info, tf = birder.load_pretrained_model_and_transform(
                SCENE_MODEL, inference=True, device=device)
            _scene_cache = (net.eval(), model_info, tf, device)
    return _scene_cache


def _prepare_scene_tensor(meta, input_source, transform, thumb_store):
    import io
    from PIL import Image

    source = _local_media_input(meta, thumb_store)
    if input_source == 'thumbnail':
        try:
            import pillow_avif  # noqa: F401
        except ImportError:
            pass
        source = io.BytesIO(source)
    with Image.open(source) as image:
        with image.convert('RGB') as rgb:
            return transform(rgb)


def _scene_topk_prepared(model, tensor, k=25):
    net, model_info, _transform, device = model
    if device == 'onnx':
        return net.topk(tensor, k)
    import torch
    with torch.no_grad():
        out = net(tensor.unsqueeze(0).to(device))[0]
        probs = torch.softmax(out, dim=0)
        vals, idxs = probs.topk(k)
    names = getattr(model_info, 'class_names', None) or getattr(model_info, 'categories', None) or getattr(model_info, 'labels', None)
    out_tags = []
    for score, idx in zip(vals.detach().cpu().tolist(), idxs.detach().cpu().tolist()):
        name = names[idx] if names and idx < len(names) else f'places365_{idx}'
        out_tags.append((str(name), float(score)))
    return out_tags


def _load_scene_payload(fid, meta, return_source=False):
    def loaded(payload, source):
        value = bytes(payload)
        return (value, source) if return_source else value

    if _dimension_source('scene') != 'thumbnail':
        return loaded(_read_original_bytes(meta[0]), 'original_fallbacks')
    from services.thumb_store import get_thumb_store, make_thumbnail_key

    relative_path = meta[1] if meta and len(meta) > 1 else None
    if not relative_path:
        raise FileNotFoundError(f'missing relative_path for file_id={fid}')
    payload, _mime = get_thumb_store().load(make_thumbnail_key(relative_path))
    if not payload:
        raise FileNotFoundError(f'missing thumbnail for file_id={fid}')
    return loaded(payload, 'thumbnail_hits')


def _normalize_scene_items(items):
    normalized = []
    all_names = set()
    for file_id, pairs in items:
        if len(pairs) != 25:
            raise ValueError('scene persistence requires exactly 25 labels per file')
        seen = set()
        previous = float('inf')
        values = []
        for rank, (name, score) in enumerate(pairs, start=1):
            name = str(name).strip()
            score = float(score)
            if (
                not name or name in seen or not math.isfinite(score)
                or score < 0.0 or score > 1.0 or score > previous
            ):
                raise ValueError('scene persistence received invalid ordered labels')
            seen.add(name)
            all_names.add(name)
            previous = score
            values.append((name, score, rank))
        normalized.append((int(file_id), values))
    return normalized, all_names


def _validate_explicit_scene_persistence(
    scene_tag_session_factory,
    scene_signature_database,
    connection_guard,
    scene_execution_recorder,
):
    dependencies = (
        scene_tag_session_factory,
        scene_signature_database,
        connection_guard,
        scene_execution_recorder,
    )
    if any(value is not None for value in dependencies) and not all(
        value is not None for value in dependencies
    ):
        raise ValueError(
            'explicit Scene persistence requires tag session, signature path, '
            'connection guard, and execution recorder'
        )
    return scene_tag_session_factory is not None


def _replace_scene_tags_batch(
    items,
    *,
    scene_tag_session_factory=None,
    connection_guard=None,
    return_change_metadata=False,
):
    from models.database import get_tag_session, FileTag, Tag
    from services.tag_store import (
        _normalized_change_parts,
        record_tag_store_change,
    )

    normalized, all_names = _normalize_scene_items(items)
    file_ids = [file_id for file_id, _pairs in normalized]
    if not file_ids:
        return ([], None) if return_change_metadata else []
    if connection_guard is not None and scene_tag_session_factory is None:
        raise ValueError(
            'Scene connection_guard requires an explicit tag session factory'
        )
    session = (
        get_tag_session('scene')
        if scene_tag_session_factory is None
        else scene_tag_session_factory()
    )
    try:
        # Single-source scene store: every row has source='scene', so letting SQLite pick
        # ix_file_tags_source degenerates into a FULL table scan per batch (~30 s on F's
        # 1 GB store). Pin the file_id index exactly like the RAM/WD persistence path.
        from sqlalchemy import bindparam as _bindparam, text as _text
        _scene_delete = _text(
            "DELETE FROM file_tags WHERE id IN ("
            "SELECT id FROM file_tags INDEXED BY ix_file_tags_file_id "
            "WHERE file_id IN :file_ids AND source = 'scene')"
        ).bindparams(_bindparam('file_ids', expanding=True))
        for _offset in range(0, len(file_ids), 500):
            session.execute(_scene_delete, {'file_ids': file_ids[_offset:_offset + 500]})
        tags_by_name = {
            tag.name: tag
            for tag in session.query(Tag).filter(Tag.name.in_(all_names)).all()
        }
        missing = [Tag(name=name) for name in sorted(all_names - set(tags_by_name))]
        if missing:
            session.add_all(missing)
            session.flush()
            tags_by_name.update((tag.name, tag) for tag in missing)
        mappings = []
        for file_id, pairs in normalized:
            mappings.extend({
                'file_id': file_id,
                'tag_id': tags_by_name[name].id,
                'confidence': int(round(score * 1000)),
                'source': 'scene',
                'rank': rank,
            } for name, score, rank in pairs)
        session.bulk_insert_mappings(FileTag, mappings)
        generation = record_tag_store_change(
            session,
            source='scene',
            kind='replace_files',
            file_ids=tuple(file_ids),
        )
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
    if return_change_metadata:
        _source, parts = _normalized_change_parts(
            'scene', 'replace_files', tuple(file_ids), ()
        )
        change_payload = {
            'kind': 'replace_files',
            'parts': [json.loads(part) for part in parts],
        }
        return file_ids, {
            'generation': generation,
            'change_payload_digest': hashlib.sha256(
                json.dumps(
                    change_payload,
                    ensure_ascii=True,
                    allow_nan=False,
                    sort_keys=True,
                    separators=(',', ':'),
                ).encode('ascii')
            ).hexdigest(),
        }
    return file_ids


def _persist_remote_scene_batch(
    items,
    signature,
    timing_sink=None,
    *,
    scene_tag_session_factory=None,
    scene_signature_database=None,
    connection_guard=None,
    scene_execution_recorder=None,
):
    from services import signature_store

    _validate_explicit_scene_persistence(
        scene_tag_session_factory,
        scene_signature_database,
        connection_guard,
        scene_execution_recorder,
    )
    source_started = time.perf_counter()
    if scene_tag_session_factory is None:
        file_ids = _replace_scene_tags_batch(items)
        pending_execution = None
    else:
        file_ids, pending_execution = _replace_scene_tags_batch(
            items,
            scene_tag_session_factory=scene_tag_session_factory,
            connection_guard=connection_guard,
            return_change_metadata=True,
        )
    timings = {
        'source_store_commit_ms': (
            time.perf_counter() - source_started
        ) * 1000.0,
    }
    signature_started = time.perf_counter()
    try:
        rows = [(file_id, 'scene', signature) for file_id in file_ids]
        if scene_signature_database is None:
            signature_store.record_signatures_batch(rows)
        else:
            checkpoint_timestamp = float(time.time())
            if (
                not math.isfinite(checkpoint_timestamp)
                or checkpoint_timestamp <= 0.0
            ):
                raise RuntimeError(
                    'Scene signature checkpoint timestamp is not finite and positive'
                )
            signature_store.record_signatures_batch(
                rows,
                _ts=checkpoint_timestamp,
                database_path=scene_signature_database,
                connection_guard=connection_guard,
            )
        if scene_execution_recorder is not None:
            signature_path = Path(scene_signature_database).resolve(strict=True)
            signature_details = signature_path.stat()
            scene_execution_recorder.record_committed_batch(
                file_ids=tuple(file_ids),
                row_count=sum(len(pairs) for _file_id, pairs in items),
                signature=signature,
                generation=pending_execution['generation'],
                change_payload_digest=(
                    pending_execution['change_payload_digest']
                ),
                signature_checkpoint={
                    'database_path': str(signature_path),
                    'device': int(signature_details.st_dev),
                    'inode': int(signature_details.st_ino),
                    'updated_at': checkpoint_timestamp,
                },
            )
    finally:
        timings['signature_checkpoint_ms'] = (
            time.perf_counter() - signature_started
        ) * 1000.0
        if timing_sink is not None:
            timing_sink(timings)
    return file_ids


def _validate_scene_performance_telemetry(value):
    if type(value) is not bool:
        raise TypeError('scene_performance_telemetry must be bool')
    return value


def _validate_scene_input_source(value):
    if value is None:
        value = _dimension_source('scene')
    if value not in ('original', 'thumbnail'):
        raise ValueError('scene input source must be original or thumbnail')
    return value


def _run_scene_dimension(
    file_ids,
    universe,
    state,
    batch_size=None,
    scene_performance_telemetry=False,
    scheduling_gate=None,
    *,
    scene_tag_session_factory=None,
    scene_signature_database=None,
    connection_guard=None,
    scene_execution_recorder=None,
    scene_input_source=None,
    measurement_ready_event=None,
):
    scene_performance_telemetry = _validate_scene_performance_telemetry(
        scene_performance_telemetry
    )
    scene_input_source = _validate_scene_input_source(scene_input_source)
    if measurement_ready_event is not None and not callable(
        getattr(measurement_ready_event, 'set', None)
    ):
        raise TypeError('measurement_ready_event must provide set()')
    _validate_explicit_scene_persistence(
        scene_tag_session_factory,
        scene_signature_database,
        connection_guard,
        scene_execution_recorder,
    )
    from models.database import get_tag_session, Tag, FileTag
    from services.tag_store import record_tag_store_change
    from services.signatures import scene_signature
    from services import gpu_remote_inference, signature_store
    sig = scene_signature()
    with _lock:
        state['current_dimension'] = 'scene'
        state['status_text'] = f'scene {len(file_ids)} files...'

    from services import remote_compute as _rc
    if not gpu_remote_inference.enabled() and _rc.should_try_remote('scene'):
        if not _rc._candidate_targets('scene'):
            if _rc.is_remote_only('scene'):
                with _lock:
                    state['fatal_error'] = {
                        'dimension': 'scene',
                        'error_code': 'remote_compute_unavailable',
                        'message': '远程算力节点不可用（scene 当前为仅远程模式，已暂停且保留检查点）',
                        'recoverable': True,
                    }
                return
            logger.warning("远程场景打标节点不可用，降级本地场景打标")
        else:
            thumb_store = None
            if scene_input_source == 'thumbnail':
                from services.thumb_store import get_thumb_store
                thumb_store = get_thumb_store()
            byte_cap = int(getattr(_rc, 'REMOTE_JSON_BATCH_MAX_BYTES', 24 * 1024 * 1024))
            all_scene_fids = list(file_ids)
            completed_scene_fids = set()
            cursor = 0
            fell_back = False

            def _iter_scene_batches(window_fids, batch_limit):
                payloads, exts, valid_fids = [], [], []
                batch_bytes = 0
                for fid, meta, raw_or_exc, _is_thumb in _iter_prefetched_media_inputs(
                    window_fids,
                    universe,
                    thumb_store,
                    lambda: not state['running'],
                    chunk_size=512,
                ):
                    if isinstance(raw_or_exc, BaseException):
                        completed_scene_fids.add(fid)
                        with _lock:
                            state['errors'] += 1
                            state['done'] += 1
                            _bump_dimension_progress_locked(state, 'scene', done=1, errors=1)
                        continue
                    raw = raw_or_exc
                    if payloads and (len(payloads) >= batch_limit or (batch_bytes + len(raw)) > byte_cap):
                        yield (valid_fids, payloads, exts)
                        payloads, exts, valid_fids = [], [], []
                        batch_bytes = 0
                    payloads.append(raw)
                    exts.append(meta[2] if meta and len(meta) > 2 else '.jpg')
                    valid_fids.append(fid)
                    batch_bytes += len(raw)
                    if len(payloads) >= batch_limit or batch_bytes >= byte_cap:
                        yield (valid_fids, payloads, exts)
                        payloads, exts, valid_fids = [], [], []
                        batch_bytes = 0
                if payloads:
                    yield (valid_fids, payloads, exts)

            pending_scene_commits = []

            def _flush_scene_commits():
                if not pending_scene_commits:
                    return
                to_write = list(pending_scene_commits)
                pending_scene_commits.clear()
                _persist_remote_scene_batch(
                    to_write,
                    sig,
                    scene_tag_session_factory=scene_tag_session_factory,
                    scene_signature_database=scene_signature_database,
                    connection_guard=connection_guard,
                    scene_execution_recorder=scene_execution_recorder,
                )
                completed_scene_fids.update(fid for fid, _ in to_write)
                with _lock:
                    state['success'] += len(to_write)
                    state['done'] += len(to_write)
                    _bump_dimension_progress_locked(
                        state,
                        'scene',
                        done=len(to_write),
                        success=len(to_write),
                    )

            try:
                while cursor < len(all_scene_fids) and state['running']:
                    hdd_gpu_event = getattr(_lane_context, 'hdd_gpu_active_event', None)
                    throttled = bool(
                        getattr(_lane_context, 'lane', None) == 'nvme_gpu'
                        and hdd_gpu_event is not None
                        and hdd_gpu_event.is_set()
                    )
                    pipe = _resolve_lane_remote_pipeline_settings('scene')
                    scene_batch_size = (
                        max(1, min(128, int(batch_size)))
                        if batch_size is not None
                        else max(1, min(128, int(pipe['batch_size'])))
                    )
                    if throttled:
                        step = max(64, scene_batch_size * max(1, int(pipe['concurrency'])) * 2)
                        window_fids = all_scene_fids[cursor:cursor + step]
                        cursor += len(window_fids)
                    else:
                        window_fids = all_scene_fids[cursor:]
                        cursor = len(all_scene_fids)
                    with _lock:
                        state['status_text'] = (
                            f'scene {len(all_scene_fids)} files '
                            f'(remote concurrency={pipe["concurrency"]}, batch={scene_batch_size})...'
                        )
                    for (valid_fids, _payloads, _exts), out_items in _rc.pipelined_remote_batches(
                        _iter_scene_batches(window_fids, scene_batch_size),
                        lambda b: _rc.remote_infer_ai(b[1], ['scene'], extensions=b[2]),
                        concurrency=pipe['concurrency'],
                        should_cancel=lambda: not state['running'],
                    ):
                        item_errors = 0
                        for fid, item in zip(valid_fids, out_items):
                            slot = item.get('scene') or {}
                            raw_scenes = slot.get('scenes') or []
                            pairs = [(str(s['name']), float(s['score'])) for s in raw_scenes if s.get('name')]
                            if slot.get('error_code') or len(pairs) != 25:
                                item_errors += 1
                                completed_scene_fids.add(fid)
                                continue
                            pending_scene_commits.append((fid, pairs))
                        if item_errors:
                            with _lock:
                                state['errors'] += item_errors
                                state['done'] += item_errors
                                _bump_dimension_progress_locked(
                                    state, 'scene', done=item_errors, errors=item_errors
                                )
                        if len(pending_scene_commits) >= 256:
                            _flush_scene_commits()
                    _flush_scene_commits()
            except _rc.RemoteComputeUnavailable as exc:
                _flush_scene_commits()
                if _rc.is_remote_only('scene'):
                    with _lock:
                        state['fatal_error'] = {
                            'dimension': 'scene',
                            'error_code': 'remote_compute_unavailable',
                            'message': str(exc),
                            'recoverable': True,
                        }
                    return
                logger.warning("远程场景批次中断，剩余降级本地: %s", exc)
                file_ids = [fid for fid in all_scene_fids if fid not in completed_scene_fids]
                fell_back = True
            if not fell_back:
                return

    if gpu_remote_inference.enabled():
        remote_batch_size = _scene_batch_size(batch_size)
        infer_queue_depth = _remote_infer_queue_depth(['scene'])
        source_workers = max(1, min(8, _source_reader_count()))
        stop_scheduling = False
        stop_committing = False
        telemetry_delivery_failed = False
        scheduling_gate = scheduling_gate or _SceneSchedulingGate()

        def record_duration(name, elapsed_ms):
            value = float(elapsed_ms)
            if not math.isfinite(value) or value < 0.0:
                return
            with _lock:
                metrics = state.setdefault('scene_pipeline_timings', {})
                metrics[name] = float(metrics.get(name, 0.0)) + value

        def record_stage_completion(stage, item_count, durations):
            items = max(0, int(item_count))
            valid_durations = {}
            for name, value in durations.items():
                if (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(float(value))
                    and float(value) >= 0.0
                ):
                    valid_durations[name] = float(value)
            with _lock:
                metrics = state.setdefault('scene_pipeline_timings', {})
                for name, value in valid_durations.items():
                    metrics[name] = float(metrics.get(name, 0.0)) + value
                batch_key = f'{stage}_batches'
                item_key = f'{stage}_items'
                metrics[batch_key] = int(metrics.get(batch_key, 0)) + 1
                metrics[item_key] = int(metrics.get(item_key, 0)) + items

        def record_worker_timing(values):
            if not isinstance(values, dict):
                return
            updates = {}
            for name, value in values.items():
                if (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(float(value))
                    and float(value) >= 0.0
                ):
                    key = (
                        f'{name}_ms'
                        if str(name).startswith('worker_')
                        else f'worker_{name}_ms'
                    )
                    updates[key] = float(value)
            with _lock:
                metrics = state.setdefault('scene_pipeline_timings', {})
                for key, value in updates.items():
                    metrics[key] = float(metrics.get(key, 0.0)) + value
                metrics['worker_timing_batches'] = int(
                    metrics.get('worker_timing_batches', 0)
                ) + 1

        def record_transport_counts(values):
            if not isinstance(values, dict):
                return
            updates = {}
            for name in ('transport_attempts', 'transport_retries'):
                value = values.get(name)
                if type(value) is int and value >= 0:
                    updates[name] = value
            with _lock:
                metrics = state.setdefault('scene_pipeline_timings', {})
                for name, value in updates.items():
                    metrics[name] = int(metrics.get(name, 0)) + value
                if 'transport_retries' in updates:
                    metrics['retries'] = int(
                        metrics.get('retries', 0)
                    ) + updates['transport_retries']

        def record_telemetry_failure(failure):
            nonlocal stop_scheduling, telemetry_delivery_failed
            scheduling_gate.stop()
            failure = failure if isinstance(failure, dict) else {}
            event = {
                'event': 'scene_telemetry_delivery_failed',
                'reason': str(failure.get('reason') or 'unknown'),
                'error_type': str(failure.get('error_type') or 'unknown'),
                'error': str(failure.get('error') or ''),
            }
            with _lock:
                if telemetry_delivery_failed:
                    return
                telemetry_delivery_failed = True
                stop_scheduling = True
                metrics = state.setdefault('scene_pipeline_timings', {})
                metrics['telemetry_failures'] = int(
                    metrics.get('telemetry_failures', 0)
                ) + 1
                state.setdefault('scene_telemetry_events', []).append(event)

        def promote_telemetry_failure():
            with _lock:
                if telemetry_delivery_failed and not state.get('fatal_error'):
                    state['fatal_error'] = {
                        'dimension': 'scene',
                        'error_code': 'scene_telemetry_delivery_failed',
                        'threshold': 1,
                        'recoverable': True,
                    }
                    state['status_text'] = (
                        'stopped: Scene performance telemetry failed closed'
                    )

        def record_persistence_timing(values):
            if not isinstance(values, dict):
                return
            updates = {}
            for name in ('source_store_commit_ms', 'signature_checkpoint_ms'):
                value = values.get(name)
                if (
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(float(value))
                    and float(value) >= 0.0
                ):
                    updates[name] = float(value)
            with _lock:
                metrics = state.setdefault('scene_pipeline_timings', {})
                for name, value in updates.items():
                    metrics[name] = float(metrics.get(name, 0.0)) + value

        def is_oom_error(exc):
            message = str(exc).casefold()
            return 'out of memory' in message or 'cuda oom' in message

        def record_item_error(exc):
            with _lock:
                state['done'] += 1
                state['errors'] += 1
                _bump_dimension_progress_locked(state, 'scene', done=1, errors=1)
                metrics = state.setdefault('scene_pipeline_timings', {})
                metrics['errors'] = int(metrics.get('errors', 0)) + 1
                if is_oom_error(exc):
                    metrics['oom_errors'] = int(
                        metrics.get('oom_errors', 0)
                    ) + 1

        with _lock:
            metrics = state.setdefault('scene_pipeline_timings', {})
            for name in (
                'completed_items', 'errors', 'retries', 'oom_errors',
                'persistence_failures', 'transport_attempts',
                'transport_retries', 'telemetry_failures', 'scene_rows',
                'source_store_items', 'signature_items', 'checkpoint_items',
            ):
                metrics.setdefault(name, 0)
            for stage in ('source_read', 'prepare', 'inference', 'persistence'):
                metrics.setdefault(f'{stage}_queue_occupancy', 0)
                metrics.setdefault(f'{stage}_queue_peak', 0)

        def prepare_batch(start, queued_at):
            from services import processing_settings

            input_token = (
                processing_settings.set_runtime_dimension_input_sources(
                    {'scene': scene_input_source}
                )
            )
            source_read_started = time.perf_counter()
            try:
                record_duration(
                    'source_read_wait_ms',
                    (source_read_started - queued_at) * 1000.0,
                )
                prepared = []
                source_read_ms = 0.0
                prepare_ms = 0.0
                for fid in file_ids[start:start + remote_batch_size]:
                    metadata_started = time.perf_counter()
                    prepare_ms += (
                        time.perf_counter() - metadata_started
                    ) * 1000.0
                    meta = universe.get(fid)
                    if not meta or not meta[0]:
                        record_item_error(FileNotFoundError(fid))
                        continue
                    source_started = time.perf_counter()
                    try:
                        payload = _load_scene_payload(fid, meta)
                        arrange_started = time.perf_counter()
                        prepared.append((fid, payload))
                        prepare_ms += (
                            time.perf_counter() - arrange_started
                        ) * 1000.0
                    except Exception as exc:
                        record_item_error(exc)
                        logger.debug(
                            'scene payload load failed file_id=%d: %s',
                            fid,
                            exc,
                        )
                    finally:
                        source_read_ms += (
                            time.perf_counter() - source_started
                        ) * 1000.0
                record_stage_completion(
                    'prepare', len(prepared), {
                        'source_read_ms': source_read_ms,
                        'prepare_ms': prepare_ms,
                    },
                )
                return prepared, time.perf_counter()
            finally:
                processing_settings.reset_runtime_dimension_input_sources(
                    input_token
                )

        def infer_batch(prepared, queued_at):
            inference_started = time.perf_counter()
            record_duration(
                'inference_wait_ms', (inference_started - queued_at) * 1000.0
            )
            try:
                infer_kwargs = {}
                if scene_performance_telemetry is True:
                    infer_kwargs = {
                        'timing_sink': record_worker_timing,
                        'count_sink': record_transport_counts,
                        'telemetry_error_sink': record_telemetry_failure,
                        'require_complete_timings': True,
                    }
                results = gpu_remote_inference.infer_batch(
                    [payload for _fid, payload in prepared],
                    ['scene'],
                    **infer_kwargs,
                )
                if len(results) != len(prepared):
                    raise RuntimeError(
                        'remote scene batch returned an incomplete result'
                    )
                decoded = [
                    gpu_remote_inference.decode_scenes(result['scene'])
                    for result in results
                ]
                return decoded, time.perf_counter()
            finally:
                record_stage_completion(
                    'inference', len(prepared), {
                        'inference_ms': (
                            time.perf_counter() - inference_started
                        ) * 1000.0,
                    },
                )

        def record_fatal(code, count, text, *, exc=None,
                         persistence_failure=False):
            with _lock:
                state['done'] += count
                state['errors'] += count
                _bump_dimension_progress_locked(state, 'scene', done=count, errors=count)
                metrics = state.setdefault('scene_pipeline_timings', {})
                metrics['errors'] = int(metrics.get('errors', 0)) + count
                if exc is not None and is_oom_error(exc):
                    metrics['oom_errors'] = int(
                        metrics.get('oom_errors', 0)
                    ) + 1
                if persistence_failure:
                    metrics['persistence_failures'] = int(
                        metrics.get('persistence_failures', 0)
                    ) + 1
                existing_code = (
                    (state.get('fatal_error') or {}).get('error_code')
                )
                if (
                    not state.get('fatal_error')
                    or existing_code == 'scene_telemetry_delivery_failed'
                ):
                    state['fatal_error'] = {
                        'dimension': 'scene', 'error_code': code, 'threshold': count,
                        'recoverable': True,
                    }
                    state['status_text'] = text

        with (
            ThreadPoolExecutor(
                max_workers=source_workers, thread_name_prefix='remote-scene-prepare'
            ) as prepare_pool,
            ThreadPoolExecutor(
                max_workers=infer_queue_depth, thread_name_prefix='remote-scene'
            ) as infer_pool,
        ):
            next_start = 0
            next_infer_start = 0
            next_persist_start = 0
            preparing = {}
            prepared_by_start = {}
            scheduled = {}
            resolved_by_start = {}
            queue_state_lock = threading.Lock()
            ready_preparing = set()
            claimed_preparing = set()
            ready_for_persistence = set()
            claimed_for_persistence = set()
            active_persistence = set()
            source_read_pending = set()
            inference_pending = set()
            next_transition_token = 0

            def publish_queue_state_locked():
                occupancies = {
                    'source_read': len(source_read_pending),
                    'prepare': len(ready_preparing),
                    'inference': len(inference_pending),
                    'persistence': (
                        len(ready_for_persistence)
                        + len(active_persistence)
                    ),
                }
                with _lock:
                    metrics = state.setdefault('scene_pipeline_timings', {})
                    for stage, occupancy in occupancies.items():
                        key = f'{stage}_queue_occupancy'
                        peak = f'{stage}_queue_peak'
                        metrics[key] = occupancy
                        metrics[peak] = max(
                            int(metrics.get(peak, 0)), occupancy,
                        )
                    metrics['prepare_claimed_occupancy'] = len(
                        claimed_preparing
                    )
                    metrics['persistence_claimed_occupancy'] = len(
                        claimed_for_persistence
                    )

            def new_transition():
                nonlocal next_transition_token
                next_transition_token += 1
                return next_transition_token, {'waiter_observed': False}

            def mark_prepare_ready(_future, token, transition):
                with queue_state_lock:
                    source_read_pending.discard(token)
                    if transition['waiter_observed']:
                        ready_preparing.discard(token)
                        claimed_preparing.discard(token)
                    else:
                        ready_preparing.add(token)
                    publish_queue_state_locked()

            def claim_prepared(
                token, transition, *, inference_token=None
            ):
                with queue_state_lock:
                    transition['waiter_observed'] = True
                    source_read_pending.discard(token)
                    if token not in ready_preparing:
                        claimed_preparing.add(token)
                    ready_preparing.discard(token)
                    claimed_preparing.discard(token)
                    if inference_token is not None:
                        inference_pending.add(inference_token)
                        if (
                            measurement_ready_event is not None
                            and len(inference_pending) >= min(2, infer_queue_depth)
                        ):
                            measurement_ready_event.set()
                    publish_queue_state_locked()
                scheduling_gate.complete_submission()

            def mark_persistence_ready(_future, token, transition):
                with queue_state_lock:
                    inference_pending.discard(token)
                    if transition['waiter_observed']:
                        ready_for_persistence.discard(token)
                    else:
                        ready_for_persistence.add(token)
                    publish_queue_state_locked()

            def claim_for_persistence(token, transition):
                with queue_state_lock:
                    transition['waiter_observed'] = True
                    inference_pending.discard(token)
                    ready_for_persistence.discard(token)
                    claimed_for_persistence.add(token)
                    publish_queue_state_locked()

            def finish_persistence(token):
                with queue_state_lock:
                    ready_for_persistence.discard(token)
                    claimed_for_persistence.discard(token)
                    active_persistence.discard(token)
                    publish_queue_state_locked()
                scheduling_gate.complete_submission()

            def begin_persistence(token):
                with queue_state_lock:
                    active_persistence.add(token)
                    publish_queue_state_locked()

            def fill_slots():
                nonlocal next_start
                while (
                    state['running'] and not stop_scheduling
                    and next_start < len(file_ids)
                    and (
                        len(preparing) + len(prepared_by_start)
                        + len(scheduled) + len(resolved_by_start)
                    ) < infer_queue_depth
                ):
                    start = next_start
                    next_start += remote_batch_size
                    queued_at = time.perf_counter()
                    future = scheduling_gate.submit_if_open(
                        'prepare', prepare_pool, prepare_batch, start, queued_at
                    )
                    if future is None:
                        break
                    token, transition = new_transition()
                    preparing[future] = (start, token, transition)
                    with queue_state_lock:
                        source_read_pending.add(token)
                        publish_queue_state_locked()
                    future.add_done_callback(
                        lambda done, token=token, transition=transition:
                        mark_prepare_ready(done, token, transition)
                    )

            def schedule_prepared_prefix():
                nonlocal next_infer_start, stop_committing
                while next_infer_start in prepared_by_start:
                    (
                        prepared,
                        prepare_completed,
                        token,
                        transition,
                    ) = prepared_by_start.pop(next_infer_start)
                    expected = file_ids[
                        next_infer_start:next_infer_start + remote_batch_size
                    ]
                    if (
                        scene_execution_recorder is not None
                        and [fid for fid, _payload in prepared] != list(expected)
                    ):
                        stop_committing = True
                    if prepared and state['running'] and not stop_scheduling:
                        queued_at = time.perf_counter()
                        inference_future = scheduling_gate.submit_if_open(
                            'inference',
                            infer_pool,
                            infer_batch,
                            prepared,
                            queued_at,
                        )
                        if inference_future is not None:
                            inference_token, inference_transition = (
                                new_transition()
                            )
                            scheduled[inference_future] = (
                                next_infer_start,
                                prepared,
                                inference_token,
                                inference_transition,
                            )
                            claim_prepared(
                                token,
                                transition,
                                inference_token=inference_token,
                            )
                            inference_future.add_done_callback(
                                lambda done, token=inference_token,
                                transition=inference_transition:
                                mark_persistence_ready(
                                    done, token, transition
                                )
                            )
                            record_duration(
                                'prepare_wait_ms',
                                (queued_at - prepare_completed) * 1000.0,
                            )
                        else:
                            claim_prepared(token, transition)
                    else:
                        claim_prepared(token, transition)
                    next_infer_start += remote_batch_size

            def persist_resolved_prefix():
                nonlocal next_persist_start, stop_scheduling, stop_committing
                while next_persist_start in resolved_by_start:
                    (
                        prepared,
                        token,
                        transition,
                        outcome,
                    ) = resolved_by_start.pop(next_persist_start)
                    next_persist_start += remote_batch_size
                    if outcome[0] == 'error':
                        exc = outcome[1]
                        stop_scheduling = True
                        stop_committing = True
                        record_fatal(
                            'remote_scene_batch_failed', len(prepared),
                            'stopped: remote scene batch failed after bounded retries',
                            exc=exc,
                        )
                        logger.warning(
                            'remote scene batch failed size=%d: %s',
                            len(prepared),
                            exc,
                        )
                        finish_persistence(token)
                        continue
                    scene_batches, inference_completed = outcome[1:]
                    promote_telemetry_failure()
                    record_duration(
                        'persistence_wait_ms',
                        (time.perf_counter() - inference_completed) * 1000.0,
                    )
                    if stop_committing or not state['running']:
                        record_fatal(
                            'scene_batch_not_committed', len(prepared),
                            'stopped: scene batch was not committed',
                        )
                        finish_persistence(token)
                        continue
                    items = [
                        (fid, pairs)
                        for (fid, _payload), pairs
                        in zip(prepared, scene_batches)
                    ]
                    try:
                        begin_persistence(token)
                        persistence_started = time.perf_counter()
                        persistence_kwargs = {}
                        if scene_tag_session_factory is not None:
                            persistence_kwargs = {
                                'scene_tag_session_factory': (
                                    scene_tag_session_factory
                                ),
                                'scene_signature_database': (
                                    scene_signature_database
                                ),
                                'connection_guard': connection_guard,
                                'scene_execution_recorder': (
                                    scene_execution_recorder
                                ),
                            }
                        committed = _persist_remote_scene_batch(
                            items,
                            sig,
                            timing_sink=record_persistence_timing,
                            **persistence_kwargs,
                        )
                        record_stage_completion(
                            'persistence', len(items), {
                                'persistence_ms': (
                                    time.perf_counter()
                                    - persistence_started
                                ) * 1000.0,
                            },
                        )
                    except Exception as exc:
                        stop_scheduling = True
                        stop_committing = True
                        record_fatal(
                            'scene_batch_commit_failed', len(prepared),
                            'stopped: scene batch commit failed',
                            exc=exc, persistence_failure=True,
                        )
                        logger.warning(
                            'remote scene batch commit failed size=%d: %s',
                            len(prepared),
                            exc,
                        )
                        finish_persistence(token)
                        continue
                    if len(committed) != len(prepared):
                        stop_scheduling = True
                        stop_committing = True
                        record_fatal(
                            'scene_batch_commit_failed', len(prepared),
                            'stopped: scene batch commit was incomplete',
                            persistence_failure=True,
                        )
                        finish_persistence(token)
                        continue
                    completed = len(committed)
                    scene_rows = sum(len(pairs) for _fid, pairs in items)
                    with _lock:
                        state['done'] += completed
                        state['success'] += completed
                        _bump_dimension_progress_locked(
                            state, 'scene', done=completed, success=completed
                        )
                        metrics = state.setdefault(
                            'scene_pipeline_timings', {}
                        )
                        metrics['completed_items'] = int(
                            metrics.get('completed_items', 0)
                        ) + completed
                        metrics['scene_rows'] = int(
                            metrics.get('scene_rows', 0)
                        ) + scene_rows
                        for name in (
                            'source_store_items', 'signature_items',
                            'checkpoint_items',
                        ):
                            metrics[name] = int(
                                metrics.get(name, 0)
                            ) + completed
                    finish_persistence(token)

            fill_slots()
            while preparing or prepared_by_start or scheduled or resolved_by_start:
                schedule_prepared_prefix()
                persist_resolved_prefix()
                fill_slots()
                if not preparing and not scheduled:
                    if prepared_by_start or resolved_by_start:
                        raise RuntimeError(
                            'Scene ordered pipeline has a sequence gap'
                        )
                    break
                ready, _pending = wait(
                    tuple(preparing) + tuple(scheduled), return_when=FIRST_COMPLETED
                )
                completed_preparing = [
                    future for future in ready if future in preparing
                ]
                for future in sorted(
                    completed_preparing, key=lambda item: preparing[item][0]
                ):
                    start, token, transition = preparing.pop(future)
                    try:
                        prepared, prepare_completed = future.result()
                    except BaseException:
                        claim_prepared(token, transition)
                        raise
                    prepared_by_start[start] = (
                        prepared,
                        prepare_completed,
                        token,
                        transition,
                    )
                schedule_prepared_prefix()
                ready_scheduled = [future for future in ready if future in scheduled]
                ordered_scheduled = sorted(
                    ready_scheduled, key=lambda item: scheduled[item][0]
                )
                for future in ordered_scheduled:
                    start, prepared, token, transition = scheduled.pop(future)
                    claim_for_persistence(token, transition)
                    try:
                        scene_batches, inference_completed = future.result()
                    except Exception as exc:
                        stop_scheduling = True
                        resolved_by_start[start] = (
                            prepared,
                            token,
                            transition,
                            ('error', exc),
                        )
                    else:
                        resolved_by_start[start] = (
                            prepared,
                            token,
                            transition,
                            (
                                'success',
                                scene_batches,
                                inference_completed,
                            ),
                        )
                persist_resolved_prefix()
                fill_slots()
                prepared = None
                scene_batches = None
                items = None
                committed = None
                inference_completed = None
                ready = None
                completed_preparing = None
                ready_scheduled = None
                ordered_scheduled = None
                future = None
        return

    if not file_ids or not state['running']:
        return
    from services.parallel_batches import ordered_parallel, worker_budget

    try:
        model = _scene_model()
    except (FileNotFoundError, ImportError) as exc:
        with _lock:
            state['errors'] += len(file_ids)
            state['done'] += len(file_ids)
            _bump_dimension_progress_locked(
                state, 'scene', done=len(file_ids), errors=len(file_ids)
            )
            state['fatal_error'] = {
                'dimension': 'scene',
                'error_code': 'scene_model_unavailable',
                'threshold': 1,
                'message': str(exc),
                'recoverable': False,
            }
            state['status_text'] = str(exc)
        logger.error('local Scene model unavailable: %s', exc)
        return
    except Exception as exc:
        with _lock:
            state['errors'] += len(file_ids)
            state['done'] += len(file_ids)
            _bump_dimension_progress_locked(
                state, 'scene', done=len(file_ids), errors=len(file_ids)
            )
        logger.warning('local Scene model initialization failed: %s', type(exc).__name__)
        return
    input_source = scene_input_source or _dimension_source('scene')
    thumb_store = None
    if input_source == 'thumbnail':
        from services.thumb_store import get_thumb_store
        thumb_store = get_thumb_store()
    workers = worker_budget('AISMART_SCENE_PREP_WORKERS', 8, 24)

    def prepare(fid):
        return _prepare_scene_tensor(universe.get(fid), input_source, model[2], thumb_store)

    with ordered_parallel(file_ids, prepare, workers=workers,
                          stopped=lambda: not state['running'], name='scene-prepare') as prepared:
        for fid, future in prepared:
            if not state['running']:
                break
            scene_ok = False
            try:
                tags = _scene_topk_prepared(model, future.result(), 25)
                session = (
                    get_tag_session('scene')
                    if scene_tag_session_factory is None
                    else scene_tag_session_factory()
                )
                try:
                    session.query(FileTag).filter_by(file_id=fid, source='scene').delete()
                    for rank, (name, score) in enumerate(tags, start=1):
                        tag = session.query(Tag).filter_by(name=name).first()
                        if not tag:
                            tag = Tag(name=name)
                            session.add(tag)
                            session.flush()
                        session.add(FileTag(
                            file_id=fid,
                            tag_id=tag.id,
                            source='scene',
                            confidence=int(round(score * 1000)),
                            rank=rank,
                        ))
                    record_tag_store_change(
                        session,
                        source='scene',
                        kind='replace_files',
                        file_ids=(int(fid),),
                    )
                    session.commit()
                except Exception:
                    session.rollback()
                    raise
                finally:
                    session.close()
                if scene_signature_database is None:
                    signature_store.record_signature(fid, 'scene', sig)
                else:
                    signature_store.record_signature(
                        fid,
                        'scene',
                        sig,
                        database_path=scene_signature_database,
                        connection_guard=connection_guard,
                    )
                scene_ok = True
                with _lock:
                    state['success'] += 1
            except Exception as e:
                with _lock:
                    state['errors'] += 1
                logger.debug('scene convergence failed file_id=%d: %s', fid, e)
            finally:
                with _lock:
                    state['done'] += 1
                    _bump_dimension_progress_locked(
                        state,
                        'scene',
                        done=1,
                        success=1 if scene_ok else 0,
                        errors=0 if scene_ok else 1,
                    )


def _run_llm_dimension(file_ids, universe, state, runtime=None):
    from models.database import get_desc_session
    from services.llm_description import (
        MAX_VIDEO_DESCRIPTION_WORKERS,
        generate_single_description,
        persist_description,
    )
    from services.llm_provider_registry import get_active_runtime
    from services.parallel_batches import ordered_parallel
    from services.signatures import llm_signature
    from services import signature_store

    runtime = runtime or get_active_runtime()
    sig = llm_signature(runtime)
    source = _dimension_source('llm')
    workers = max(1, min(64, int(runtime.concurrency)))
    from threading import BoundedSemaphore
    video_slots = BoundedSemaphore(min(workers, MAX_VIDEO_DESCRIPTION_WORKERS))
    with _lock:
        state['current_dimension'] = 'llm'
        state['status_text'] = f'llm {len(file_ids)} files ({workers} workers)...'

    def generate(fid):
        meta = universe.get(fid)
        if not meta:
            raise FileNotFoundError(fid)
        input_path, tmp = _input_path_for_dimension('llm', fid, meta, source)
        try:
            if not input_path or not os.path.isfile(input_path):
                raise FileNotFoundError(fid)
            file_type = 'image' if tmp else (meta[3] or 'image')
            if file_type in ('video', 'gif'):
                # Independent clips can overlap, without multiplying full-video
                # frame memory by the image-provider concurrency setting.
                while state['running']:
                    if video_slots.acquire(timeout=0.1):
                        break
                else:
                    return None
                try:
                    if not state['running']:
                        return None
                    content, token_info = generate_single_description(input_path, file_type, runtime=runtime)
                finally:
                    video_slots.release()
            else:
                if not state['running']:
                    return None
                content, token_info = generate_single_description(input_path, file_type, runtime=runtime)
            if content is None:
                raise RuntimeError('LLM returned no content')
            return content, token_info
        finally:
            _cleanup_temp(tmp)

    # Concurrent media reads and requests; sidecars, ORM, and the signature
    # checkpoint are only written by this coordinator, in input order.
    with ordered_parallel(file_ids, generate, workers=workers, window=workers,
                          stopped=lambda: not state['running'], name='llm-generate') as prepared:
        for fid, future in prepared:
            if not state['running']:
                break
            try:
                generated = future.result()
                if generated is None:
                    break
                content, token_info = generated
                relative_path = universe[fid][1]
                session = get_desc_session()
                try:
                    persist_description(session, fid, os.path.basename(relative_path),
                                        relative_path, content, token_info=token_info,
                                        runtime=runtime, commit=True)
                except Exception:
                    session.rollback()
                    raise
                finally:
                    session.close()
                signature_store.record_signature(fid, 'llm', sig)
                with _lock:
                    state['success'] += 1
                    _bump_dimension_progress_locked(state, 'llm', success=1)
            except Exception as exc:
                with _lock:
                    state['errors'] += 1
                    _bump_dimension_progress_locked(state, 'llm', errors=1)
                logger.debug('llm convergence failed file_id=%d (%s)', fid, type(exc).__name__)
            finally:
                with _lock:
                    state['done'] += 1
                    _bump_dimension_progress_locked(state, 'llm', done=1)


def _run_search_dimension(file_ids, universe, state, batch_size=None):
    """Rebuild image-search index for all valid image files with the selected input source."""
    import numpy as np
    from services.image_search import SearchModelUnavailable, get_search_engine
    from services.signatures import search_signature
    from services import signature_store
    sig = search_signature()
    work = [(fid, meta) for fid, meta in universe.items() if meta and meta[0] and os.path.isfile(meta[0])]
    with _lock:
        state['current_dimension'] = 'search'
        state['status_text'] = f'search rebuild {len(work)} files...'
    if not work:
        with _lock:
            state['errors'] += len(file_ids)
            state['done'] += len(file_ids)
        return
    # Reuse the app's initialized singleton (mirrors routes/update.py). A fresh ImageSearchEngine()
    # is NOT initialized, so _model_type stays None and encode_image returns None for every file
    # (the live-verify failure: "没有成功编码任何图片"). The singleton also makes the rebuilt index
    # visible to the running app's search immediately (in-memory index + parquet both refreshed).
    engine = get_search_engine()
    if not engine._initialized:
        try:
            engine.initialize()
        except SearchModelUnavailable as exc:
            with _lock:
                state['errors'] += len(work)
                state['done'] += len(work)
                state['fatal_error'] = {
                    'dimension': 'search',
                    'error_code': 'search_model_unavailable',
                    'threshold': 1,
                    'message': str(exc),
                    'recoverable': False,
                }
                state['status_text'] = str(exc)
            return
    try:
        success_paths = set()
        if _dimension_source('search') != 'thumbnail':
            paths = [meta[0] for _fid, meta in work]
            if batch_size is None:
                engine.build_index(paths)
            else:
                engine.build_index(paths, batch_size=batch_size)
            success_paths = set(engine.file_mapping or [])
        else:
            paths, features, tmp_paths = [], [], []
            try:
                for fid, meta in work:
                    if not state['running']:
                        return
                    tmp = _thumbnail_temp_path(fid, meta)
                    tmp_paths.append(tmp)
                    vec = engine.encode_image(tmp)
                    if vec is not None:
                        paths.append(meta[0])
                        features.append(vec)
                    with _lock:
                        state['done'] += 1
                if not features:
                    raise RuntimeError('no search features encoded')
                arr = np.vstack(features).astype('float32')
                new_index = engine._build_faiss_index(arr)
                with engine._index_lock:
                    engine.index = new_index
                    engine.file_mapping = paths
                engine._save_to_parquet(paths, features)
                success_paths = set(paths)
            finally:
                for tmp in tmp_paths:
                    _cleanup_temp(tmp)
        signed = [(fid, 'search', sig) for fid, meta in work if meta[0] in success_paths]
        if signed:
            signature_store.record_signatures_batch(signed)
        with _lock:
            state['success'] += len(signed)
            state['errors'] += max(0, len(work) - len(signed))
            if _dimension_source('search') != 'thumbnail':
                state['done'] += len(work)
    except Exception as e:
        from services.remote_compute import RemoteComputeUnavailable
        with _lock:
            state['errors'] += len(work)
            if _dimension_source('search') != 'thumbnail':
                state['done'] += len(work)
            if isinstance(e, RemoteComputeUnavailable):
                state['fatal_error'] = {
                    'dimension': 'search',
                    'error_code': 'remote_compute_unavailable',
                    'message': str(e),
                    'recoverable': True,
                }
        logger.debug('search convergence failed: %s', e)


_ORIG_RUN_TAG_DIMENSION = _run_tag_dimension
_ORIG_RUN_SCENE_DIMENSION = _run_scene_dimension


def _run_fused_remote_nvme_gpu_slice(fusable_dims, common_ids, universe, state, scene_sig):
    """Upload & decode each NVMe thumbnail ONCE across remote GPUs for 2..3 of (tags_wd, tags_ram, scene)."""
    from services import remote_compute as _rc
    from services.ondemand_pipeline import _persist_remote_tag_batch
    from services.thumb_store import get_thumb_store

    dim_to_wl = {'tags_wd': 'wd', 'tags_ram': 'ram', 'scene': 'scene'}
    wanted_wls = [dim_to_wl[d] for d in fusable_dims]
    handled_by_dim = {d: set() for d in fusable_dims}
    if not common_ids or not state.get('running') or state.get('fatal_error'):
        return handled_by_dim

    thumb_store = get_thumb_store()
    byte_cap = int(getattr(_rc, 'REMOTE_JSON_BATCH_MAX_BYTES', 24 * 1024 * 1024))
    all_fids = list(common_ids)
    cursor = 0
    fused_label = '+'.join(fusable_dims)

    pending_commits = {d: [] for d in fusable_dims}

    # Durable SQLite commits run on a dedicated writer thread so the remote GPU
    # pipeline keeps streaming while tag/scene/signature batches are persisted
    # (previously every 1024-file commit froze uploads and left the GPUs idle).
    import queue as _queue
    write_q = _queue.Queue(maxsize=2)
    writer_errors: list = []

    def _write_job(job):
        for d, to_write in job:
            if d == 'scene':
                _persist_remote_scene_batch(to_write, scene_sig)
            else:
                _persist_remote_tag_batch(d, to_write)
            n_ok = len(to_write)
            with _lock:
                handled_by_dim[d].update(fid for fid, _ in to_write)
                state['success'] += n_ok
                state['done'] += n_ok
                _bump_dimension_progress_locked(state, d, done=n_ok, success=n_ok)

    def _writer_loop():
        while True:
            job = write_q.get()
            if job is None:
                return
            if writer_errors:
                continue
            try:
                _write_job(job)
            except BaseException as exc:  # surfaced to the producer thread
                writer_errors.append(exc)

    writer_thread = threading.Thread(
        target=_writer_loop, name='fused-tag-writer', daemon=True
    )
    writer_thread.start()

    def _raise_writer_error():
        if writer_errors:
            raise writer_errors[0]

    def _flush_all_fused():
        _raise_writer_error()
        job = []
        for d in fusable_dims:
            buf = pending_commits[d]
            if not buf:
                continue
            job.append((d, list(buf)))
            buf.clear()
        if job:
            write_q.put(job)

    def _stop_writer():
        write_q.put(None)
        writer_thread.join()
        _raise_writer_error()

    def _iter_fused_batches(window_fids, batch_limit):
        payloads, exts, valid_fids = [], [], []
        batch_bytes = 0
        for fid, meta, raw_or_exc, _is_thumb in _iter_prefetched_media_inputs(
            window_fids,
            universe,
            thumb_store,
            lambda: not state['running'],
            chunk_size=1024,
        ):
            if isinstance(raw_or_exc, BaseException):
                for d in fusable_dims:
                    handled_by_dim[d].add(fid)
                with _lock:
                    state['errors'] += len(fusable_dims)
                    state['done'] += len(fusable_dims)
                    for d in fusable_dims:
                        _bump_dimension_progress_locked(state, d, done=1, errors=1)
                continue
            raw = raw_or_exc
            if payloads and (len(payloads) >= batch_limit or (batch_bytes + len(raw)) > byte_cap):
                yield (valid_fids, payloads, exts)
                payloads, exts, valid_fids = [], [], []
                batch_bytes = 0
            payloads.append(raw)
            exts.append(meta[2] if meta and len(meta) > 2 else '.jpg')
            valid_fids.append(fid)
            batch_bytes += len(raw)
            if len(payloads) >= batch_limit or batch_bytes >= byte_cap:
                yield (valid_fids, payloads, exts)
                payloads, exts, valid_fids = [], [], []
                batch_bytes = 0
        if payloads:
            yield (valid_fids, payloads, exts)

    try:
        while cursor < len(all_fids) and state['running'] and not state.get('fatal_error'):
            hdd_gpu_event = getattr(_lane_context, 'hdd_gpu_active_event', None)
            pol = _rc.get_compute_policy()
            wcfgs = pol.get('workload_configs') or {}
            wl_cfg = wcfgs.get(wanted_wls[0]) or {}
            search_cfg = wcfgs.get('search') or {}
            wl_node = str(wl_cfg.get('node_id') or '').strip()
            search_node = str(search_cfg.get('node_id') or '').strip()
            disjoint_or_explicit = bool(
                (wl_node and search_node and wl_node != search_node)
                or int(wl_cfg.get('concurrency') or 0) > 0
            )
            throttled = bool(
                not disjoint_or_explicit
                and getattr(_lane_context, 'lane', None) == 'nvme_gpu'
                and hdd_gpu_event is not None
                and hdd_gpu_event.is_set()
            )
            pipe = _resolve_lane_remote_pipeline_settings(wanted_wls[0])
            fused_batch_size = max(1, min(64, int(pipe['batch_size'])))
            if throttled:
                step = max(64, fused_batch_size * max(1, int(pipe['concurrency'])) * 2)
                window_fids = all_fids[cursor:cursor + step]
                cursor += len(window_fids)
            else:
                window_fids = all_fids[cursor:]
                cursor = len(all_fids)
            with _lock:
                state['current_dimension'] = fusable_dims[0]
                state['status_text'] = (
                    f'{fused_label} fused {len(all_fids)} files '
                    f'(remote concurrency={pipe["concurrency"]}, batch={fused_batch_size})...'
                )
            for (valid_fids, _payloads, _exts), out_items in _rc.pipelined_remote_batches(
                _iter_fused_batches(window_fids, fused_batch_size),
                lambda b: _rc.remote_infer_ai(b[1], wanted_wls, extensions=b[2]),
                concurrency=pipe['concurrency'],
                should_cancel=lambda: (not state['running'] or bool(state.get('fatal_error'))),
            ):
                errs_per_dim = {d: 0 for d in fusable_dims}
                for fid, item in zip(valid_fids, out_items):
                    for d in fusable_dims:
                        wl = dim_to_wl[d]
                        slot = item.get(wl) or {}
                        if d == 'scene':
                            raw_scenes = slot.get('scenes') or []
                            pairs = [(str(s['name']), float(s['score'])) for s in raw_scenes if s.get('name')]
                            if slot.get('error_code') or len(pairs) != 25:
                                errs_per_dim[d] += 1
                                handled_by_dim[d].add(fid)
                            else:
                                pending_commits[d].append((fid, pairs))
                        else:
                            if slot.get('error_code'):
                                errs_per_dim[d] += 1
                                handled_by_dim[d].add(fid)
                            else:
                                raw_tags = slot.get('tags') or []
                                pairs = [(str(t['name']), float(t['score'])) for t in raw_tags if t.get('name')]
                                pending_commits[d].append((fid, pairs))
                total_errs = sum(errs_per_dim.values())
                if total_errs:
                    with _lock:
                        state['errors'] += total_errs
                        state['done'] += total_errs
                        for d, c_err in errs_per_dim.items():
                            if c_err:
                                _bump_dimension_progress_locked(state, d, done=c_err, errors=c_err)
                if any(len(pending_commits[d]) >= 1024 for d in fusable_dims):
                    _flush_all_fused()
            _flush_all_fused()
    except _rc.RemoteComputeUnavailable as exc:
        _flush_all_fused()
        logger.warning("远程融合批次 (%s) 中断，未完成项交由单维度续跑/回退: %s", fused_label, exc)
    finally:
        _stop_writer()
    return handled_by_dim


def run_convergence(
    scopes: dict, read_order='path', source_read_mode=None, pipeline_overrides=None,
    profile_leases=None, full_rerun_manifest=None,
    scene_performance_telemetry=False,
):
    """Converge the selected dimensions to the current settings.

    scopes = {dimension: scope}, scope in {'stale','stale_missing','all'}. Dimensions absent
    from `scopes` are NOT touched. Any thumbnail-fed target gets a current thumbnail first.
    """
    scene_performance_telemetry = _validate_scene_performance_telemetry(
        scene_performance_telemetry
    )
    from services import disk_guard, signatures, convergence, signature_store
    disk_guard.ensure_project_temp_dir()
    disk_guard.prune_stale_temp_files()
    state = _state
    runtime_source_token = None
    search_commit_buffer = None
    scopes = {d: s for d, s in (scopes or {}).items() if d in DIMENSIONS}
    llm_runtime = None
    if 'llm' in scopes:
        from services.llm_provider_registry import get_active_runtime
        llm_runtime = get_active_runtime()
    try:
        if pipeline_overrides:
            from services import pipeline_config, processing_settings
            source_overrides = pipeline_config.explicit_source_overrides(pipeline_overrides)
            if source_overrides:
                runtime_source_token = processing_settings.set_runtime_dimension_input_sources(source_overrides)
        mode = (source_read_mode or os.environ.get('AISMART_SOURCE_READ_MODE', 'parallel')).strip().lower()
        with _lock:
            state['current_dimension'] = 'planning'
            state['status_text'] = 'planning image universe...'
        cur = signatures.current_signatures()
        if llm_runtime is not None:
            cur['llm'] = signatures.llm_signature(llm_runtime)
        deps = signatures.current_dependencies()
        include_video_in_universe = ('thumbnail' in scopes or 'llm' in scopes)
        universe = _image_universe(include_video=include_video_in_universe)
        if 'search' in scopes:
            publication_universe = (
                {fid: meta for fid, meta in universe.items() if meta[3] != 'video'}
                if include_video_in_universe
                else universe
            )
        else:
            publication_universe = {}
        with _lock:
            state['status_text'] = f'planning targets for {len(universe)} images...'
        if full_rerun_manifest is not None:
            dimension = _full_rerun_dimension(scopes)
            anchor = _tag_rerun_anchor()
            if dimension is None or anchor is None:
                raise ValueError('full_rerun_manifest_mismatch')
            expected_manifest = _full_rerun_manifest_document(
                dimension, anchor[0], universe, cur[dimension]
            )
            if full_rerun_manifest != expected_manifest:
                raise ValueError('full_rerun_manifest_mismatch')
        _adopt_existing_artifacts_as_current_signatures(scopes, universe, cur)
        limit = _converge_limit()
        if limit > 0:
            limited_ids = _ordered_file_ids(universe.keys(), universe, read_order)[:limit]
            universe = {fid: universe[fid] for fid in limited_ids if fid in universe}
        universe_ids = list(universe.keys())
        universe_set = set(universe_ids)

        if not scopes:
            with _lock:
                state['status_text'] = 'no dimensions selected'
            return
        if 'search' in scopes and mode != 'read-once-fanout':
            with _lock:
                state['fatal_error'] = {
                    'dimension': 'search', 'error_code': 'unsafe_search_schedule',
                    'threshold': 0, 'recoverable': False,
                }
                state['status_text'] = 'stopped: search requires read-once-fanout persistence'
            return

        needs_thumbnail_state = (
            'thumbnail' in scopes
            or any(deps.get(dimension) == 'thumbnail' for dimension in scopes)
        )
        if needs_thumbnail_state:
            current_thumb = signature_store.current_file_ids('thumbnail', cur['thumbnail']) & universe_set
            thumb_stale_dep = universe_set - current_thumb
            terminal_thumb_failures = (
                signature_store.current_failure_file_ids('thumbnail', cur['thumbnail'])
                & universe_set
            )
        else:
            current_thumb = set()
            thumb_stale_dep = set()
            terminal_thumb_failures = set()

        targets = {}
        tag_rerun_started_at = _tag_rerun_started_at()
        for d, s in scopes.items():
            dep = thumb_stale_dep if deps.get(d) == 'thumbnail' else None
            if d == 'face':
                from services import face_progress
                targets[d] = face_progress.files_to_process(cur[d], universe_ids, s)
                if s == 'stale_missing':
                    terminal_failures = (
                        signature_store.current_nonretryable_failure_file_ids(
                            'face', cur['face']
                        ) & universe_set
                    )
                    with _lock:
                        state['known_terminal_failures'] += len(terminal_failures)
            else:
                targets[d] = convergence.files_to_process(
                    d, cur[d], universe_ids, s, dep_stale_ids=dep,
                    ordered=(d != 'search'),
                )
                if deps.get(d) == 'thumbnail' and (
                    s == 'stale_missing'
                    or (s == 'all' and d in FULL_RERUN_DIMENSIONS)
                ):
                    blocked = set(targets[d]) & terminal_thumb_failures
                    targets[d] = sorted(set(targets[d]) - blocked)
                    with _lock:
                        state['known_terminal_failures'] += len(blocked)
                if d == 'color' and s == 'stale_missing':
                    color_terminal = (
                        signature_store.current_failure_file_ids('color', cur['color'])
                        & universe_set
                    )
                    if color_terminal:
                        blocked_color = set(targets[d]) & color_terminal
                        targets[d] = [fid for fid in targets[d] if fid not in blocked_color]
                        with _lock:
                            state['known_terminal_failures'] += len(blocked_color)
                if (
                    s == 'all'
                    and d in FULL_RERUN_DIMENSIONS
                    and tag_rerun_started_at is not None
                ):
                    completed = signature_store.current_file_ids_updated_since(
                        d, cur[d], tag_rerun_started_at,
                    )
                    targets[d] = sorted(set(targets[d]) - completed)
            if d == 'thumbnail' and s == 'stale_missing':
                physical = _thumbnail_present_file_ids(universe)
                targets[d] = sorted(set(targets[d]) | (universe_set - physical))
                terminal_failures = terminal_thumb_failures
                targets[d] = sorted(set(targets[d]) - terminal_failures)
                targets[d] = sorted(
                    set(targets[d]) | (
                        signature_store.failure_file_ids_requiring_diagnosis(
                            'thumbnail', cur['thumbnail']
                        ) & universe_set
                    )
                )
                with _lock:
                    state['known_terminal_failures'] = len(terminal_failures)

        # Videos enter the thumbnail dimension only; every other dimension
        # stays image-only because its processors do not handle video files.
        if any(meta[3] == 'video' for meta in universe.values()):
            for dimension in targets:
                if dimension != 'thumbnail':
                    targets[dimension] = [
                        fid for fid in targets[dimension]
                        if universe[fid][3] != 'video'
                    ]

        tag_target_limit = _tag_target_limit()
        if tag_target_limit > 0:
            for dimension in ('tags_wd', 'tags_ram', 'scene'):
                if dimension in targets:
                    targets[dimension] = _ordered_file_ids(
                        targets[dimension], universe, read_order,
                    )[:tag_target_limit]

        total_files = len(universe_set)
        dimension_totals = {d: total_files for d in scopes}
        dimension_pending = {d: len(targets.get(d, [])) for d in scopes}
        dimension_done = {
            d: max(0, dimension_totals[d] - dimension_pending.get(d, 0))
            for d in scopes
        }

        thumb_regen = set(targets.get('thumbnail', []))
        dependent_targets = set()
        for d, ids in targets.items():
            if deps.get(d) == 'thumbnail':
                dependent_targets |= set(ids)
        prereq = dependent_targets - current_thumb - thumb_regen
        thumb_regen |= prereq

        # Search is resumable: only current missing/stale targets are read and appended.
        search_work_ids = set()
        search_count = 0
        search_index_missing = False
        search_migration_required = False
        if targets.get('search'):
            from services.search_source_policy import terminal_source_exceptions
            unavailable = terminal_source_exceptions(config.SIG_DB_PATHS['search'], cur['search'], universe)
            search_work_ids = (set(targets['search']) & universe_set) - unavailable.keys()
            search_count = len(search_work_ids)
            with _lock:
                state['search_source_exclusions'] = len(unavailable)
        if 'search' in scopes:
            from services import search_index_store
            from services.search_artifact_publish import resume_pending_recycle
            from services.search_feature_store import SearchFeatureCommitBuffer, SearchFeatureStageError

            resume_pending_recycle(config.ITOI_PARQUET_PATH)
            existing_index, _manifest = search_index_store.load_current_index(
                config.ITOI_PARQUET_PATH, cur['search']
            )
            search_index_missing = existing_index is None
            search_migration_required = bool(
                _manifest is not None and _manifest.get('format') != 2
            )
            if existing_index is not None and hasattr(existing_index, 'ntotal'):
                with _lock:
                    state['search_index_vectors'] = int(existing_index.ntotal)
            existing_index = None
            try:
                search_commit_buffer = SearchFeatureCommitBuffer(
                    config.ITOI_PARQUET_PATH,
                    cur['search'],
                    expected_rows=len(publication_universe),
                )
            except SearchFeatureStageError as exc:
                with _lock:
                    state['fatal_error'] = {'dimension': 'search', 'error_code': 'search_stage_conflict',
                                            'message': str(exc), 'recoverable': False}
                    state['status_text'] = 'search staging checkpoint retained; inspect the conflict'
                return

        per_dimension = {d: len(targets.get(d, [])) for d in DIMENSIONS}
        per_dimension['thumbnail'] = len(thumb_regen)
        if 'search' in scopes and (search_count or targets.get('search')):
            per_dimension['search'] = search_count
            dimension_pending['search'] = search_count

        total = len(thumb_regen) + sum(
            per_dimension.get(d, 0) for d in DIMENSIONS if d != 'thumbnail'
        )
        pending_total = sum(dimension_pending.values())
        total_work = sum(dimension_totals.values())
        already_done = sum(dimension_done.values())
        dimension_progress = {
            d: _fresh_dimension_progress(per_dimension.get(d, 0))
            for d in scopes
        }
        if len(thumb_regen) > 0 and 'thumbnail' not in dimension_progress:
            dimension_progress['thumbnail'] = _fresh_dimension_progress(len(thumb_regen))
        with _lock:
            _reset_rate_tracker_locked()
            state.update(total=total, done=0, success=0, errors=0,
                         faces_found=0, items_per_sec=0.0, eta_seconds=None,
                         active_lanes=_fresh_active_lanes(),
                         dimension_progress=dimension_progress,
                         already_done=already_done, total_work=total_work,
                         total_files=total_files, pending_total=pending_total,
                         dimension_done=dimension_done,
                         dimension_pending=dimension_pending,
                         thumb_prereq=len(prereq), per_dimension=per_dimension)

        fanout_ids = (
            set(thumb_regen) | set(targets.get('face', [])) | set(search_work_ids)
            if mode == 'read-once-fanout'
            else set()
        )
        _trim_process_heap()
        should_publish_search = bool(
            mode == 'read-once-fanout'
            and search_commit_buffer is not None
            and (
                search_work_ids
                or search_index_missing
                or search_migration_required
                or search_commit_buffer.stage is not None
            )
        )
        has_hdd_work = bool(
            (fanout_ids or should_publish_search)
            if mode == 'read-once-fanout'
            else (thumb_regen or targets.get('face'))
        )
        has_nvme_cpu_work = bool(targets.get('color'))
        has_nvme_gpu_work = bool(
            targets.get('tags_wd') or targets.get('tags_ram') or targets.get('scene')
        )
        lanes_with_work = int(has_hdd_work) + int(has_nvme_cpu_work) + int(has_nvme_gpu_work)
        nvme_gpu_dim_count = sum(1 for d in ('tags_wd', 'tags_ram', 'scene') if targets.get(d))
        parallel_lanes_enabled = (
            os.environ.get('AISMART_PARALLEL_LANES', '1').strip().lower()
            not in {'0', 'false', 'no', 'off'}
            and scene_performance_telemetry is not True
            and (lanes_with_work >= 2 or nvme_gpu_dim_count >= 2)
        )

        def _reconcile_mocked_dim_progress(dim, before_done, planned_batch_ids):
            if not planned_batch_ids:
                return
            with _lock:
                entry = (state.get('dimension_progress') or {}).get(dim)
                if (
                    isinstance(entry, dict)
                    and int(entry.get('done') or 0) == before_done
                    and state.get('running')
                    and not state.get('fatal_error')
                ):
                    n = len(planned_batch_ids)
                    entry['done'] = int(entry.get('done') or 0) + n
                    entry['success'] = int(entry.get('success') or 0) + n

        def _run_wd_slice(wd_ids, *, release_after=True):
            if not wd_ids or not state['running'] or state.get('fatal_error'):
                return
            with _lock:
                before_wd = int(((state.get('dimension_progress') or {}).get('tags_wd') or {}).get('done') or 0)
            try:
                _run_tag_dimension('tags_wd', wd_ids, universe, state)
                _reconcile_mocked_dim_progress('tags_wd', before_wd, wd_ids)
                if release_after and state['running'] and not state.get('fatal_error'):
                    from services import gpu_remote_inference
                    if gpu_remote_inference.enabled():
                        try:
                            gpu_remote_inference.release_workload('wd')
                        except Exception as exc:
                            logger.error(
                                'remote WD model release failed: %s',
                                type(exc).__name__,
                            )
                            with _lock:
                                state['fatal_error'] = {
                                    'dimension': 'tags_wd',
                                    'error_code': 'remote_model_release_failed',
                                    'threshold': 1,
                                    'recoverable': True,
                                }
            finally:
                if release_after:
                    _release_dimension_resources('tags_wd')

        def _run_ram_slice(ram_ids, *, release_after=True):
            if not ram_ids or not state['running'] or state.get('fatal_error'):
                return
            with _lock:
                before_ram = int(((state.get('dimension_progress') or {}).get('tags_ram') or {}).get('done') or 0)
            try:
                _run_tag_dimension('tags_ram', ram_ids, universe, state)
                _reconcile_mocked_dim_progress('tags_ram', before_ram, ram_ids)
            finally:
                if release_after:
                    _release_dimension_resources('tags_ram')

        def _run_scene_slice(scene_ids, *, release_after=True):
            if not scene_ids or not state['running'] or state.get('fatal_error'):
                return
            scene_gate = (
                _SceneSchedulingGate()
                if scene_performance_telemetry is True else None
            )
            scene_run_token = object()
            if scene_gate is not None:
                _register_scene_scheduling_control(scene_run_token, scene_gate)
            with _lock:
                before_sc = int(((state.get('dimension_progress') or {}).get('scene') or {}).get('done') or 0)
            try:
                scene_kwargs = {}
                if scene_gate is not None:
                    scene_kwargs["scene_performance_telemetry"] = True
                    scene_kwargs["scheduling_gate"] = scene_gate
                _run_scene_dimension(
                    scene_ids,
                    universe,
                    state,
                    batch_size=_dimension_batch(pipeline_overrides, 'scene'),
                    **scene_kwargs,
                )
                _reconcile_mocked_dim_progress('scene', before_sc, scene_ids)
            finally:
                if scene_gate is not None:
                    _clear_scene_scheduling_control(
                        scene_run_token, scene_gate
                    )
                if release_after:
                    _release_dimension_resources('scene')

        def _run_color_slice(color_ids):
            if not color_ids or not state['running'] or state.get('fatal_error'):
                return
            with _lock:
                before_col = int(((state.get('dimension_progress') or {}).get('color') or {}).get('done') or 0)
            _run_color_dimension(color_ids, universe, state)
            _reconcile_mocked_dim_progress('color', before_col, color_ids)

        def _filter_tail_after_thumbnails(tail_list, dim_name):
            if not tail_list:
                return []
            try:
                post_current = signature_store.current_file_ids('thumbnail', cur['thumbnail']) & universe_set
                post_failed = (
                    signature_store.current_nonretryable_failure_file_ids('thumbnail', cur['thumbnail'])
                    | signature_store.failure_file_ids_requiring_diagnosis('thumbnail', cur['thumbnail'])
                ) & universe_set
            except Exception:
                return list(tail_list)
            new_activity = bool(
                (post_current - current_thumb) or (post_failed - terminal_thumb_failures)
            )
            if not new_activity:
                return [fid for fid in tail_list if fid not in post_failed]
            usable = [fid for fid in tail_list if fid in post_current]
            skipped_failed = len(tail_list) - len(usable)
            if skipped_failed > 0:
                with _lock:
                    state['done'] += skipped_failed
                    state['errors'] += skipped_failed
                    _bump_dimension_progress_locked(
                        state, dim_name, done=skipped_failed, errors=skipped_failed
                    )
            return usable

        def _publish_search_stage_now(*, release_universe=False):
            with _lock:
                _set_active_lane_locked(state, 'hdd', 'search_index')
                state['current_dimension'] = 'search_index'
                state['status_text'] = 'publishing one verified search vector store and index...'
            try:
                manifest = None
                if limit > 0:
                    _checkpoint_search_commit_buffer(
                        search_commit_buffer, cur['search']
                    )
                    full_ids = set(publication_universe)
                    current_ids = set(
                        signature_store.current_file_ids('search', cur['search'])
                    )
                    if current_ids == full_ids:
                        manifest = _publish_search_commit_buffer(
                            search_commit_buffer, publication_universe, cur['search'],
                            release_universe=release_universe,
                        )
                    else:
                        with _lock:
                            state['search_stage_vectors'] = int(
                                search_commit_buffer.stage.row_count()
                                if search_commit_buffer.stage is not None else 0
                            )
                else:
                    manifest = _publish_search_commit_buffer(
                        search_commit_buffer, publication_universe, cur['search'],
                        release_universe=release_universe,
                    )
            except Exception as exc:
                logger.exception('durable search publication failed: %s', exc)
                with _lock:
                    state['fatal_error'] = {
                        'dimension': 'search', 'error_code': 'search_index_checkpoint_failed',
                        'threshold': 1, 'message': str(exc),
                        'recoverable': not isinstance(exc, (sqlite3.ProgrammingError, SearchFeatureStageError)),
                    }
                    state['status_text'] = 'stopped: durable search publication failed'
            else:
                if manifest is not None:
                    with _lock:
                        state['search_index_vectors'] = int(manifest.get('vector_count', 0))
                        state['search_source_exclusions'] = int(manifest.get('source_excluded_count', 0))
                        if set(scopes) == {'search'} and state['search_source_exclusions']:
                            state['status_text'] = '以图搜图已可用；源文件异常未入索引'
                            return 'early_return_search_exclusions'
            if set(scopes) == {'search'}:
                universe.clear()
            return None

        def _execute_hdd_lane(thumb_done_event, hdd_gpu_active_event, *, defer_search_publish=False):
            try:
                if mode == 'read-once-fanout':
                    if state['running'] and fanout_ids:
                        with _lock:
                            _set_active_lane_locked(state, 'hdd', 'read-once-fanout')
                        if targets.get('face') or search_work_ids:
                            hdd_gpu_active_event.set()
                        release_after_fanout = []
                        if targets.get('face'):
                            release_after_fanout.append('face')
                        if search_work_ids:
                            release_after_fanout.append('search')
                        try:
                            fanout_kwargs = {}
                            search_batch_size = _dimension_batch(pipeline_overrides, 'search')
                            if search_batch_size is not None:
                                fanout_kwargs["search_batch_size"] = search_batch_size
                            if search_commit_buffer is not None:
                                fanout_kwargs["search_commit_buffer"] = search_commit_buffer
                            _run_read_once_fanout(
                                _ordered_file_ids(fanout_ids, universe, read_order),
                                universe,
                                state,
                                thumbnail_ids=thumb_regen,
                                face_ids=targets.get('face', []),
                                search_ids=search_work_ids,
                                thumb_sig=cur['thumbnail'],
                                face_sig=cur['face'],
                                search_sig=cur['search'],
                                **fanout_kwargs,
                            )
                        finally:
                            _release_dimensions(release_after_fanout)
                            hdd_gpu_active_event.clear()
                            thumb_done_event.set()
                    else:
                        hdd_gpu_active_event.clear()
                        thumb_done_event.set()
                    if state['running'] and should_publish_search and not state.get('fatal_error'):
                        if defer_search_publish:
                            _checkpoint_search_commit_buffer(search_commit_buffer, cur['search'])
                        else:
                            pub_res = _publish_search_stage_now(
                                release_universe=(set(scopes) == {'search'})
                            )
                            if pub_res is not None:
                                return pub_res
                else:
                    try:
                        if state['running'] and thumb_regen:
                            with _lock:
                                _set_active_lane_locked(state, 'hdd', 'thumbnail')
                                state['current_dimension'] = 'thumbnail'
                                state['status_text'] = f'thumbnail {len(thumb_regen)} files ({len(prereq)} prerequisite)...'
                            _regen_thumbnails(
                                _ordered_file_ids(thumb_regen, universe, read_order),
                                universe,
                                cur['thumbnail'],
                                state,
                            )
                    finally:
                        thumb_done_event.set()
                    if (
                        parallel_lanes_enabled
                        and state['running']
                        and not state.get('fatal_error')
                        and targets.get('face')
                    ):
                        hdd_gpu_active_event.set()
                        with _lock:
                            _set_active_lane_locked(state, 'hdd', 'face')
                            before_f = int(((state.get('dimension_progress') or {}).get('face') or {}).get('done') or 0)
                        try:
                            face_ordered = _ordered_file_ids(targets['face'], universe, read_order)
                            _run_face_dimension(face_ordered, universe, state)
                            _reconcile_mocked_dim_progress('face', before_f, face_ordered)
                        finally:
                            hdd_gpu_active_event.clear()
                            _release_dimension_resources('face')
                return None
            finally:
                hdd_gpu_active_event.clear()
                thumb_done_event.set()
                with _lock:
                    _set_active_lane_locked(state, 'hdd', None)

        if parallel_lanes_enabled:
            thumb_done_event = threading.Event()
            hdd_gpu_active_event = threading.Event()
            if not thumb_regen and not (mode == 'read-once-fanout' and fanout_ids):
                thumb_done_event.set()
            if (
                mode == 'read-once-fanout'
                and fanout_ids
                and (targets.get('face') or search_work_ids)
            ):
                hdd_gpu_active_event.set()

            lane_errors = []
            lane_errors_lock = threading.Lock()

            def _wait_thumb_ready():
                while not thumb_done_event.wait(timeout=0.05):
                    if not state['running'] or state.get('fatal_error'):
                        return False
                return bool(state['running'] and not state.get('fatal_error'))

            defer_parallel_search_publish = bool(
                should_publish_search and (has_nvme_cpu_work or has_nvme_gpu_work)
            )

            def _lane_hdd_worker():
                try:
                    _execute_hdd_lane(
                        thumb_done_event,
                        hdd_gpu_active_event,
                        defer_search_publish=defer_parallel_search_publish,
                    )
                except BaseException as exc:
                    with lane_errors_lock:
                        lane_errors.append(exc)

            def _lane_nvme_cpu_worker():
                try:
                    ordered_color = _ordered_file_ids(targets.get('color', []), universe, read_order)
                    if not ordered_color:
                        return
                    if deps.get('color') == 'thumbnail':
                        ready_color = [fid for fid in ordered_color if fid in current_thumb]
                        tail_color = [fid for fid in ordered_color if fid not in current_thumb]
                    else:
                        ready_color = []
                        tail_color = ordered_color
                    if ready_color and state['running'] and not state.get('fatal_error'):
                        with _lock:
                            _set_active_lane_locked(state, 'nvme_cpu', 'color')
                        _run_color_slice(ready_color)
                    if tail_color and state['running'] and not state.get('fatal_error'):
                        if not thumb_done_event.is_set():
                            with _lock:
                                _set_active_lane_locked(state, 'nvme_cpu', 'waiting_thumbnail')
                        if _wait_thumb_ready():
                            usable_tail = (
                                _filter_tail_after_thumbnails(tail_color, 'color')
                                if deps.get('color') == 'thumbnail'
                                else tail_color
                            )
                            if usable_tail:
                                with _lock:
                                    _set_active_lane_locked(state, 'nvme_cpu', 'color')
                                _run_color_slice(usable_tail)
                except BaseException as exc:
                    with lane_errors_lock:
                        lane_errors.append(exc)
                finally:
                    with _lock:
                        _set_active_lane_locked(state, 'nvme_cpu', None)

            def _lane_nvme_gpu_worker():
                _lane_context.lane = 'nvme_gpu'
                _lane_context.hdd_gpu_active_event = hdd_gpu_active_event
                try:
                    gpu_dims = [
                        dim for dim in ('tags_wd', 'tags_ram', 'scene')
                        if targets.get(dim)
                    ]
                    if not gpu_dims:
                        return
                    ready_map = {}
                    tail_map = {}
                    for dim in gpu_dims:
                        ordered_dim = _ordered_file_ids(targets[dim], universe, read_order)
                        if deps.get(dim) == 'thumbnail':
                            ready_map[dim] = [fid for fid in ordered_dim if fid in current_thumb]
                            tail_map[dim] = [fid for fid in ordered_dim if fid not in current_thumb]
                        else:
                            ready_map[dim] = []
                            tail_map[dim] = ordered_dim

                    def _run_nvme_gpu_slice_map(slice_map):
                        remaining = {d: list(slice_map.get(d) or ()) for d in gpu_dims}
                        can_fuse = (
                            len(gpu_dims) >= 2
                            and not scene_performance_telemetry
                            and _run_tag_dimension is _ORIG_RUN_TAG_DIMENSION
                            and _run_scene_dimension is _ORIG_RUN_SCENE_DIMENSION
                            and os.environ.get('AISMART_FUSE_NVME_GPU', '1').strip().lower()
                            not in {'0', 'false', 'no', 'off'}
                        )
                        if can_fuse:
                            try:
                                from services import gpu_remote_inference, remote_compute as _rc
                                if (
                                    not gpu_remote_inference.enabled()
                                    and callable(getattr(_rc, 'remote_infer_ai', None))
                                    and callable(getattr(_rc, '_candidate_targets', None))
                                ):
                                    dim_to_wl = {'tags_wd': 'wd', 'tags_ram': 'ram', 'scene': 'scene'}
                                    fusable = []
                                    common_nodes = None
                                    for d in gpu_dims:
                                        wl = dim_to_wl[d]
                                        if (
                                            len(remaining[d]) >= 8
                                            and deps.get(d) == 'thumbnail'
                                            and _rc.should_try_remote(wl)
                                        ):
                                            cands = _rc._candidate_targets(wl)
                                            node_ids = {c.get('node_id') for c in (cands or ()) if isinstance(c, dict)}
                                            if node_ids and (common_nodes is None or (common_nodes & node_ids)):
                                                common_nodes = node_ids if common_nodes is None else (common_nodes & node_ids)
                                                fusable.append(d)
                                    if len(fusable) >= 2:
                                        common_set = set.intersection(*(set(remaining[d]) for d in fusable))
                                        if len(common_set) >= 8:
                                            common_ordered = [fid for fid in remaining[fusable[0]] if fid in common_set]
                                            with _lock:
                                                _set_active_lane_locked(state, 'nvme_gpu', '+'.join(fusable))
                                            handled = _run_fused_remote_nvme_gpu_slice(
                                                fusable, common_ordered, universe, state, cur['scene']
                                            )
                                            for d in fusable:
                                                done_set = handled.get(d) or set()
                                                if done_set:
                                                    remaining[d] = [fid for fid in remaining[d] if fid not in done_set]
                            except Exception as exc:
                                logger.debug("NVMe GPU 融合预判跳过，回退逐维度执行: %s", exc)

                        for dim in gpu_dims:
                            r_ids = remaining[dim]
                            if not r_ids or not state['running'] or state.get('fatal_error'):
                                continue
                            with _lock:
                                _set_active_lane_locked(state, 'nvme_gpu', dim)
                            if dim == 'tags_wd':
                                _run_wd_slice(r_ids, release_after=True)
                            elif dim == 'tags_ram':
                                _run_ram_slice(r_ids, release_after=True)
                            elif dim == 'scene':
                                _run_scene_slice(r_ids, release_after=True)

                    _run_nvme_gpu_slice_map(ready_map)

                    if any(tail_map[dim] for dim in gpu_dims) and state['running'] and not state.get('fatal_error'):
                        if not thumb_done_event.is_set():
                            with _lock:
                                _set_active_lane_locked(state, 'nvme_gpu', 'waiting_thumbnail')
                        if _wait_thumb_ready():
                            usable_tail_map = {}
                            for dim in gpu_dims:
                                t_ids = tail_map[dim]
                                if not t_ids:
                                    usable_tail_map[dim] = []
                                    continue
                                usable_tail_map[dim] = (
                                    _filter_tail_after_thumbnails(t_ids, dim)
                                    if deps.get(dim) == 'thumbnail'
                                    else t_ids
                                )
                            _run_nvme_gpu_slice_map(usable_tail_map)
                except BaseException as exc:
                    with lane_errors_lock:
                        lane_errors.append(exc)
                finally:
                    _lane_context.lane = None
                    _lane_context.hdd_gpu_active_event = None
                    with _lock:
                        _set_active_lane_locked(state, 'nvme_gpu', None)

            lane_threads = []
            if has_hdd_work:
                lane_threads.append(
                    threading.Thread(target=_lane_hdd_worker, name='converge-lane-hdd', daemon=True)
                )
            if has_nvme_cpu_work:
                lane_threads.append(
                    threading.Thread(target=_lane_nvme_cpu_worker, name='converge-lane-nvme-cpu', daemon=True)
                )
            if has_nvme_gpu_work:
                lane_threads.append(
                    threading.Thread(target=_lane_nvme_gpu_worker, name='converge-lane-nvme-gpu', daemon=True)
                )
            for lt in lane_threads:
                lt.start()
            for lt in lane_threads:
                lt.join()
            if lane_errors:
                raise lane_errors[0]
            if (
                defer_parallel_search_publish
                and state['running']
                and not state.get('fatal_error')
            ):
                can_free_universe = (
                    'thumbnail' not in scopes
                    and 'face' not in scopes
                    and not targets.get('llm')
                )
                if can_free_universe:
                    targets.clear()
                    universe_ids.clear()
                    universe_set.clear()
                    current_thumb.clear()
                    dependent_targets.clear()
                    search_work_ids.clear()
                    fanout_ids.clear()
                    _trim_process_heap()
                try:
                    pub_res = _publish_search_stage_now(release_universe=can_free_universe)
                    if pub_res == 'early_return_search_exclusions':
                        return
                finally:
                    with _lock:
                        _set_active_lane_locked(state, 'hdd', None)
        else:
            single_thumb_event = threading.Event()
            single_gpu_event = threading.Event()
            hdd_res = _execute_hdd_lane(single_thumb_event, single_gpu_event)
            if hdd_res == 'early_return_search_exclusions':
                return
            if state['running'] and targets.get('tags_wd'):
                with _lock:
                    _set_active_lane_locked(state, 'nvme_gpu', 'tags_wd')
                try:
                    _run_wd_slice(
                        _ordered_file_ids(targets['tags_wd'], universe, read_order),
                        release_after=True,
                    )
                finally:
                    with _lock:
                        _set_active_lane_locked(state, 'nvme_gpu', None)
            if state['running'] and not state.get('fatal_error') and targets.get('tags_ram'):
                with _lock:
                    _set_active_lane_locked(state, 'nvme_gpu', 'tags_ram')
                try:
                    _run_ram_slice(
                        _ordered_file_ids(targets['tags_ram'], universe, read_order),
                        release_after=True,
                    )
                finally:
                    with _lock:
                        _set_active_lane_locked(state, 'nvme_gpu', None)
            if state['running'] and not state.get('fatal_error') and targets.get('color'):
                with _lock:
                    _set_active_lane_locked(state, 'nvme_cpu', 'color')
                try:
                    _run_color_slice(_ordered_file_ids(targets['color'], universe, read_order))
                finally:
                    with _lock:
                        _set_active_lane_locked(state, 'nvme_cpu', None)
            if state['running'] and not state.get('fatal_error') and targets.get('scene'):
                with _lock:
                    _set_active_lane_locked(state, 'nvme_gpu', 'scene')
                try:
                    _run_scene_slice(
                        _ordered_file_ids(targets['scene'], universe, read_order),
                        release_after=True,
                    )
                finally:
                    with _lock:
                        _set_active_lane_locked(state, 'nvme_gpu', None)
            if (mode != 'read-once-fanout' and state['running']
                    and not state.get('fatal_error') and targets.get('face')):
                with _lock:
                    _set_active_lane_locked(state, 'hdd', 'face')
                    before_f = int(((state.get('dimension_progress') or {}).get('face') or {}).get('done') or 0)
                try:
                    face_ordered = _ordered_file_ids(targets['face'], universe, read_order)
                    _run_face_dimension(face_ordered, universe, state)
                    _reconcile_mocked_dim_progress('face', before_f, face_ordered)
                finally:
                    _release_dimension_resources('face')
                    with _lock:
                        _set_active_lane_locked(state, 'hdd', None)

        if state['running'] and not state.get('fatal_error') and targets.get('llm'):
            _run_llm_dimension(
                _ordered_file_ids(targets['llm'], universe, read_order), universe, state,
                runtime=llm_runtime,
            )
        consistency = {}
        audit_paths = []
        if state['running'] and not state.get('fatal_error') and 'thumbnail' in scopes:
            with _lock:
                state['current_dimension'] = 'thumbnail_audit'
                state['status_text'] = 'verifying thumbnail persistence...'
            report, report_path = _audit_thumbnail_completion(universe, cur['thumbnail'])
            consistency['thumbnail'] = report
            audit_paths.append(report_path)
        if state['running'] and not state.get('fatal_error') and 'face' in scopes:
            with _lock:
                state['current_dimension'] = 'face_audit'
                state['status_text'] = 'verifying face persistence...'
            face_audit_universe_ids = (
                {fid for fid, meta in universe.items() if meta[3] != 'video'}
                if include_video_in_universe
                else universe_set
            )
            report, report_path = _audit_face_completion(face_audit_universe_ids, cur['face'])
            consistency['face'] = report
            audit_paths.append(report_path)
        if consistency:
            with _lock:
                state['consistency'] = consistency
                state['consistency_ok'] = all(
                    bool(
                        report.get('persistence_healthy', report.get('healthy'))
                    ) for report in consistency.values()
                )
                state['audit_report'] = os.pathsep.join(audit_paths)

        with _lock:
            if not state['running']:
                state['status_text'] = 'cancelled'
            elif state.get('fatal_error'):
                fatal = state['fatal_error']
                message = fatal.get('message')
                summary = 'stopped: systemic %s failure (%s)' % (
                    fatal['dimension'], fatal['error_code']
                )
                if fatal.get('threshold') is not None:
                    summary = 'stopped: systemic %s failure (%s after %d failures)' % (
                        fatal['dimension'], fatal['error_code'], fatal['threshold']
                    )
                state['status_text'] = f'{summary}: {message}' if message else summary
            elif state.get('consistency_ok') is False:
                face_missing = state.get('consistency', {}).get('face', {}).get(
                    'current_universe', {}
                ).get('missing_current_scans', 0)
                thumb_missing = state.get('consistency', {}).get('thumbnail', {}).get(
                    'current_universe', {}
                ).get('missing_physical_thumbnails', 0)
                state['status_text'] = (
                    f'finished but inconsistent: missing_face_scans {face_missing}, '
                    f'missing_thumbnails {thumb_missing}, '
                    f'errors {state["errors"]}'
                )
            elif state.get('consistency', {}).get('thumbnail', {}).get('source_quality_healthy') is False:
                terminal = state['consistency']['thumbnail']['failure_states'][
                    'terminal_current_source_or_config'
                ]
                state['status_text'] = (
                    f'completed with {terminal} classified source/config thumbnail failures'
                )
            elif state.get('consistency', {}).get('face', {}).get(
                'current_universe', {}
            ).get('source_quality_healthy') is False:
                terminal = state['consistency']['face']['current_universe']['terminal_failures']
                state['status_text'] = (
                    f'completed with {terminal} classified source/config face failures'
                )
            elif state['errors']:
                state['status_text'] = f'finished with errors: {state["errors"]}'
            else:
                state['status_text'] = f'finished: success {state["success"]}, errors {state["errors"]}'
    except Exception as e:
        logger.error("convergence run failed: %s", e, exc_info=True)
        with _lock:
            state['status_text'] = f'failed: {e}'
            state['fatal_error'] = state.get('fatal_error') or {
                'dimension': 'runtime', 'error_code': 'convergence_unhandled_exception', 'threshold': 1,
            }
    finally:
        with _lock:
            _finish_rate_tracker_locked()
            state['running'] = False
            state['current_dimension'] = ''
            state['active_lanes'] = _fresh_active_lanes()
            _refresh_rate_metrics_locked(state)
        if runtime_source_token is not None:
            from services import processing_settings
            processing_settings.reset_runtime_dimension_input_sources(runtime_source_token)
        try:
            if search_commit_buffer is not None:
                search_commit_buffer.close()
        finally:
            try:
                _post_run_cleanup()
            finally:
                for lease in reversed(profile_leases or []):
                    lease.release()

def _post_run_cleanup():
    """Release tag-model VRAM and invalidate the views that changed.
    Extracted from run_convergence's finally so a unit test can stub it — unload/invalidate
    import torch/onnx/routes, which a pure unit test must not load (they can hard-crash the
    test interpreter)."""
    try:
        from services.wd_tagger import unload_tagger
        from services.ram_tagger import unload_ram_tagger
        unload_tagger()
        unload_ram_tagger()
    except Exception as e:
        logger.debug("释放打标模型显存失败: %s", e)
    try:
        from routes.gallery import invalidate_gallery_cache, invalidate_stats_cache
        from routes.tags import invalidate_tags_cache
        invalidate_gallery_cache()
        invalidate_stats_cache()
        invalidate_tags_cache()
    except Exception:
        pass
    try:
        from services.color_extract import _color_cache
        _color_cache.clear()  # rebuilt on next color search (colors.db just changed)
    except Exception:
        pass


def _schedule_tag_stats_after_convergence(scopes):
    """Refresh derived tag counts after a successful background convergence.

    This is the common completion seam for web/build/local-runner starts that
    do not have a CLI command-center owner.  Source tag relations remain the
    authority; a failed or cancelled convergence never publishes statistics.
    """
    sources = tuple(dict.fromkeys(
        _TAG_STATS_SOURCES[dimension]
        for dimension in (scopes or {})
        if dimension in _TAG_STATS_SOURCES
    ))
    if not sources:
        return None
    with _lock:
        final_state = copy.deepcopy(_state)
    if (
        final_state.get('running')
        or final_state.get('errors')
        or final_state.get('fatal_error')
        or final_state.get('consistency_ok') is False
        or final_state.get('status_text') == 'cancelled'
    ):
        logger.info(
            "tag stats not scheduled after unsuccessful convergence: sources=%s",
            ",".join(sources),
        )
        return None
    result = None
    try:
        from services import tag_stats

        if tag_stats.is_enabled():
            # This wrapper also serves direct/background CLI starts.  The
            # directory index remains an independent asynchronous tail task.
            result = tag_stats.schedule_after_tag_change(sources, wait=True)
            logger.info(
                "tag stats scheduled after convergence: status=%s sources=%s",
                result.get('status') or result.get('state', 'unknown'),
                ",".join(sources),
            )
    except Exception as exc:
        # Tagging is already complete; a derived refresh failure must not turn
        # the completed convergence into a failed run.
        logger.warning(
            "tag stats scheduling failed after convergence sources=%s: %s",
            ",".join(sources), exc,
        )
        result = {"status": "error", "message": str(exc)}
    try:
        from services import tag_directory_index

        index_result = tag_directory_index.schedule_after_tag_task(
            sources, wait=True
        )
        logger.info(
            "tag directory index scheduled after convergence: status=%s sources=%s",
            index_result.get('status', 'unknown'), ",".join(sources),
        )
    except Exception as index_exc:
        logger.warning(
            "tag directory index scheduling failed after convergence sources=%s: %s",
            ",".join(sources), index_exc,
        )
    return result


def _run_owned_convergence(owner_task_id, kwargs):
    try:
        run_convergence(**kwargs)
    finally:
        if owner_task_id is None:
            _schedule_tag_stats_after_convergence(kwargs.get('scopes'))
        if owner_task_id is not None:
            with _lock:
                if _state.get('owner_task_id') == owner_task_id:
                    _remember_owner_state_locked(owner_task_id)


def start(
    scopes: dict,
    read_order='path',
    source_read_mode=None,
    pipeline_overrides=None,
    owner_task_id=None,
    cancel_event=None,
    full_rerun_manifest=None,
    scene_performance_telemetry=False,
) -> bool:
    """Launch the convergence run in a background daemon thread. Returns False if already running.
    The check-and-set of `running` is performed UNDER the lock so two concurrent POST /converge/start
    requests cannot both pass the guard and launch two executor threads (which would corrupt the
    shared _state counters and double the work)."""
    global _run_thread

    scene_performance_telemetry = _validate_scene_performance_telemetry(
        scene_performance_telemetry
    )

    from services import source_read_policy

    mode = source_read_policy.normalize_mode(source_read_mode)
    read_order = source_read_policy.validate_read_order(mode, read_order)
    profile_leases = []
    with _lock:
        _prune_dead_owner_threads_locked()
        if _state['running'] or (_run_thread is not None and _run_thread.is_alive()):
            return False
        if cancel_event is not None and cancel_event.is_set():
            return False
        try:
            if {'face', 'search'} & set(scopes or {}):
                import config
                from services.profile_lease import (
                    acquire_face_pipeline_lease,
                    acquire_search_pipeline_lease,
                )
            if 'face' in (scopes or {}):
                profile_leases.append(
                    acquire_face_pipeline_lease(config.DATABASE_DIR, 'face-scan')
                )
            if 'search' in (scopes or {}):
                profile_leases.append(
                    acquire_search_pipeline_lease(config.DATABASE_DIR, 'search-converge')
                )
        except Exception:
            for lease in reversed(profile_leases):
                lease.release()
            raise
        _reset_rate_tracker_locked()
        _state.update(running=True, status_text='正在启动...', total=0, done=0,
                      success=0, errors=0, current_dimension='', per_dimension={},
                      dimension_progress={}, faces_found=0,
                      items_per_sec=0.0, eta_seconds=None,
                      active_lanes=_fresh_active_lanes(),
                      cluster_telemetry={'mode': 'local', 'inflight_total': 0, 'nodes': []},
                      already_done=0, total_work=0, total_files=0, pending_total=0,
                      dimension_done={}, dimension_pending={},
                      thumb_prereq=0, consistency_ok=None, audit_report='', consistency={},
                      error_summary={}, error_samples=[], fanout_successes={}, fatal_error=None,
                      known_terminal_failures=0, gpu_memory_mb=None, gpu_memory_peak_mb=0,
                      search_index_vectors=0, search_stage_vectors=0, search_source_exclusions=0,
                       tag_persistence_retries=0, tag_pipeline_timings={},
                       scene_pipeline_timings={},
                       scene_telemetry_events=[],
                       owner_task_id=owner_task_id)
        thread = None
        try:
            run_kwargs = {
                'scopes': scopes,
                'read_order': read_order,
                'source_read_mode': mode,
                'pipeline_overrides': pipeline_overrides,
                'profile_leases': profile_leases,
                'full_rerun_manifest': full_rerun_manifest,
                'scene_performance_telemetry': scene_performance_telemetry,
            }
            thread = threading.Thread(
                target=_run_owned_convergence,
                args=(owner_task_id, run_kwargs),
                daemon=True,
            )
            _run_thread = thread
            if owner_task_id is not None:
                _owner_threads[owner_task_id] = thread
            thread.start()
        except Exception:
            # Do not leave `running` stuck if thread creation or launch fails.
            _state['running'] = False
            _run_thread = None
            if owner_task_id is not None and _owner_threads.get(owner_task_id) is thread:
                _owner_threads.pop(owner_task_id, None)
            for lease in reversed(profile_leases):
                lease.release()
            raise
    return True
