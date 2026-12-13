"""回归：单文件 LLM 生成进行中注册表（查看器进度恢复 + 防重复）。"""
import threading

from routes import description as desc_routes


def test_inflight_registry_lifecycle():
    assert desc_routes._is_generating(4242) is False
    assert desc_routes._mark_generating(4242) is True
    assert desc_routes._is_generating(4242) is True
    # 同一文件不允许并发重复生成
    assert desc_routes._mark_generating(4242) is False
    desc_routes._unmark_generating(4242)
    assert desc_routes._is_generating(4242) is False
    # 重复注销安全
    desc_routes._unmark_generating(4242)


def test_inflight_registry_is_threadsafe():
    results = []
    def worker():
        results.append(desc_routes._mark_generating(5252))
    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results.count(True) == 1
    assert desc_routes._is_generating(5252) is True
    desc_routes._unmark_generating(5252)
    assert desc_routes._is_generating(5252) is False
