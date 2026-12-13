import os
import json
import logging
from typing import List, Dict

import config

TAGS_DIR = getattr(config, "TAGS_DIR", os.path.join(getattr(config, "DATABASE_DIR", "."), "tags"))

logger = logging.getLogger(__name__)


def save_tags_to_json(tags_data: List[Dict]):
    """将标签数据持久化到 JSON 文件"""
    os.makedirs(TAGS_DIR, exist_ok=True)
    json_path = os.path.join(TAGS_DIR, 'tags_data.json')

    try:
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(tags_data, f, ensure_ascii=False, indent=2)
        logger.info("标签数据已保存到 %s", json_path)
    except Exception as e:
        logger.error("保存标签数据失败: %s", e)


def load_tags_from_json() -> List[Dict]:
    """从 JSON 文件加载标签数据"""
    json_path = os.path.join(TAGS_DIR, 'tags_data.json')

    if not os.path.exists(json_path):
        return []

    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        logger.error("加载标签数据失败: %s", e)
        return []
