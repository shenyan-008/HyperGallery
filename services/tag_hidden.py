"""标签隐藏配置：按库隔离的本地 JSON（放 profile 数据目录），绝不碰 sqlite 库。

- 原子写：先写 .tmp 再 os.replace
- 损坏/缺失 → 视为无隐藏，不崩溃
- 结构：{"hidden": {"wd": [tag_id, ...], "ram": [...], "scene": [...], "user": [...]}}
"""

import json
import os

import config

SOURCES = ("wd", "ram", "scene", "user")


def _path():
    return os.path.join(config.DATABASE_DIR, "tag_hidden.json")


def _empty():
    return {"hidden": {s: [] for s in SOURCES}}


def load():
    path = _path()
    if not os.path.exists(path):
        return _empty()
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (ValueError, OSError):
        return _empty()
    hidden = data.get("hidden", {}) if isinstance(data, dict) else {}
    result = _empty()
    for source in SOURCES:
        items = hidden.get(source)
        if isinstance(items, list):
            result["hidden"][source] = [int(t) for t in items]
    return result


def save(data):
    path = _path()
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False)
    os.replace(tmp, path)


def is_hidden(source, tag_id):
    return int(tag_id) in load()["hidden"].get(source, [])


def set_hidden(source, tag_id, hidden):
    data = load()
    items = data["hidden"].setdefault(source, [])
    tag_id = int(tag_id)
    if hidden and tag_id not in items:
        items.append(tag_id)
    elif not hidden and tag_id in items:
        items.remove(tag_id)
    save(data)


def replace_source(source, tag_ids):
    """整源替换隐藏列表（组级全部隐藏/清空用）。"""
    data = load()
    data["hidden"][source] = [int(t) for t in tag_ids]
    save(data)
