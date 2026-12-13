"""
缓存工具（纯 Python，不依赖 Flask）
"""
import time
import threading
from functools import wraps


class TTLCache:
    """带过期时间的简易缓存"""

    def __init__(self, maxsize=256, ttl=300):
        self._cache = {}
        self._maxsize = maxsize
        self._ttl = ttl
        self._lock = threading.Lock()

    def get(self, key):
        with self._lock:
            if key in self._cache:
                value, expire_at = self._cache[key]
                if time.time() < expire_at:
                    return value
                del self._cache[key]
        return None

    def set(self, key, value, ttl=None):
        with self._lock:
            if len(self._cache) >= self._maxsize:
                self._evict()
            self._cache[key] = (value, time.time() + (ttl or self._ttl))

    def delete(self, key):
        with self._lock:
            self._cache.pop(key, None)

    def clear(self):
        with self._lock:
            self._cache.clear()

    def _evict(self):
        """清除过期项，如果都没过期则删最旧的"""
        now = time.time()
        expired = [k for k, (_, t) in self._cache.items() if now >= t]
        for k in expired:
            del self._cache[k]
        if len(self._cache) >= self._maxsize:
            oldest = min(self._cache, key=lambda k: self._cache[k][1])
            del self._cache[oldest]


def cached(cache: TTLCache, key_func=None):
    """装饰器：缓存函数返回值"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            if key_func:
                cache_key = key_func(*args, **kwargs)
            else:
                cache_key = f"{func.__name__}:{args}:{kwargs}"
            result = cache.get(cache_key)
            if result is not None:
                return result
            result = func(*args, **kwargs)
            cache.set(cache_key, result)
            return result
        return wrapper
    return decorator


# 全局缓存实例
gallery_cache = TTLCache(maxsize=512, ttl=300)
timeline_cache = TTLCache(maxsize=64, ttl=600)
tree_cache = TTLCache(maxsize=128, ttl=600)
