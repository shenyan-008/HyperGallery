"""Resolve one local Gallery GPU before importing CUDA consumers.

NVIDIA indices refer to the current host's nvidia-smi inventory; the resolved
UUID becomes the only visible GPU. Device numbers must not be embedded in
saved index signatures or in a shareable project configuration.
"""
import csv
import re
import subprocess


_SELECTOR = re.compile(r"(?:[0-9]+|GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12})\Z")


def _inventory():
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,uuid,name', '--format=csv,noheader'],
            capture_output=True, text=True, timeout=5, check=True, encoding='utf-8', errors='replace',
        )
    except (OSError, subprocess.SubprocessError):
        return None
    rows = []
    for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
        if len(row) >= 3 and row[0].strip().isdecimal() and row[1].strip().startswith('GPU-'):
            rows.append((row[0].strip(), row[1].strip(), ','.join(row[2:]).strip()))
    return rows


def configure_local_gpu(env, selector=None, *, default_gpu=False):
    """Mutate only a launch environment; preserve injected container masks.

    Precedence: CLI selector, AISMART_LOCAL_GPU, inherited CUDA mask, default.
    Return a safe display label, or None when not changing device selection.
    """
    requested = selector if selector is not None else env.get('AISMART_LOCAL_GPU') or None
    explicit = requested is not None
    if not explicit:
        if 'CUDA_VISIBLE_DEVICES' in env:
            return 'inherited CUDA_VISIBLE_DEVICES=' + env['CUDA_VISIBLE_DEVICES']
        if not default_gpu:
            return None
        requested = '0'
    spec = str(requested).strip()
    if spec.lower() == 'cpu' or spec == '-1':
        env['CUDA_VISIBLE_DEVICES'] = '-1'
        env.pop('AISMART_LOCAL_GPU_REQUIRED', None)
        return 'CPU only'
    if not _SELECTOR.fullmatch(spec):
        raise ValueError('GPU must be a nonnegative nvidia-smi index, a full GPU UUID, or cpu')
    if spec.isdecimal():
        spec = str(int(spec))
    devices = _inventory()
    if devices is not None:
        for index, uuid, name in devices:
            if spec == index or spec.lower() == uuid.lower():
                env['CUDA_VISIBLE_DEVICES'] = uuid
                if explicit:
                    env['AISMART_LOCAL_GPU_REQUIRED'] = '1'
                return f'GPU {index}: {name} ({uuid}; logical cuda:0)'
    if explicit:
        reason = 'nvidia-smi inventory is unavailable' if devices is None else 'GPU is not present in nvidia-smi inventory'
        raise RuntimeError(f'{reason}: {spec}; refusing to switch to another device')
    # A CPU-only host (or deployment without nvidia-smi on PATH) must still
    # serve. CUDA, if present, sees only PCI-order GPU 0.
    env.setdefault('CUDA_DEVICE_ORDER', 'PCI_BUS_ID')
    env['CUDA_VISIBLE_DEVICES'] = '0'
    return 'default GPU 0 (nvidia-smi inventory unavailable or no GPUs)'


def local_gpu_memory_selector(env):
    """nvidia-smi selector for the single physical device used as cuda:0."""
    value = env.get('CUDA_VISIBLE_DEVICES')
    if value is None:
        return None  # legacy caller with no process-level GPU binding
    visible = value.strip().split(',', 1)[0].strip()
    return visible if _SELECTOR.fullmatch(visible) else ''
