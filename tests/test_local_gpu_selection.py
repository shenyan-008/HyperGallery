"""GPU binding does not import Torch or attach to production in regressions."""

import subprocess

import pytest

from services import local_gpu_selection as select


ZERO = 'GPU-00000000-0000-0000-0000-000000000000'
ONE = 'GPU-11111111-1111-1111-1111-111111111111'
NINE = 'GPU-99999999-9999-9999-9999-999999999999'


@pytest.fixture(autouse=True)
def inventory(monkeypatch):
    monkeypatch.setattr(select, '_inventory', lambda: [('1',ONE,'Card B'),('0',ZERO,'Card A'),('9',NINE,'Card J')])


def test_default_is_physical_zero_not_first_serialized_device():
    env = {}
    assert 'GPU 0: Card A' in select.configure_local_gpu(env, default_gpu=True)
    assert env['CUDA_VISIBLE_DEVICES'] == ZERO and 'AISMART_LOCAL_GPU_REQUIRED' not in env


def test_argument_overrides_config_and_resolves_gpu_nine():
    env = {'AISMART_LOCAL_GPU':'1','CUDA_VISIBLE_DEVICES':ZERO}
    assert 'GPU 9: Card J' in select.configure_local_gpu(env, '9', default_gpu=True)
    assert env['CUDA_VISIBLE_DEVICES'] == NINE and env['AISMART_LOCAL_GPU_REQUIRED'] == '1'
    select.configure_local_gpu(env, ONE)
    assert env['CUDA_VISIBLE_DEVICES'] == ONE


def test_environment_index_and_external_container_mask():
    env = {'AISMART_LOCAL_GPU':'1'}
    select.configure_local_gpu(env, default_gpu=True)
    assert env['CUDA_VISIBLE_DEVICES'] == ONE
    env = {'CUDA_VISIBLE_DEVICES':'0,1'}
    select.configure_local_gpu(env, default_gpu=True)
    assert env == {'CUDA_VISIBLE_DEVICES':'0,1'}
    assert select.local_gpu_memory_selector(env) == '0'


def test_unavailable_gpu_fails_without_switching():
    env = {'CUDA_VISIBLE_DEVICES':ZERO}
    with pytest.raises(RuntimeError, match='refusing'):
        select.configure_local_gpu(env, '7', default_gpu=True)
    assert env['CUDA_VISIBLE_DEVICES'] == ZERO
    with pytest.raises(ValueError, match='index'):
        select.configure_local_gpu(env, '0,1')
    select.configure_local_gpu(env, 'cpu')
    assert select.local_gpu_memory_selector(env) == ''


def test_monitor_uses_selected_uuid_not_another_gpus_usage(monkeypatch):
    from services import converge_run
    seen = []
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', ONE)
    def smi(argv, **kwargs):
        seen.append(argv)
        return subprocess.CompletedProcess(argv, 0, '1410\n', '')
    monkeypatch.setattr(converge_run.subprocess, 'run', smi)
    assert converge_run._nvidia_memory_used_mb() == 1410
    assert '--id=' + ONE in seen[0]
