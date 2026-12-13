import logging

logger = logging.getLogger(__name__)


def toggle_favorite(file_record):
    """切换文件收藏状态，返回新状态"""
    new_state = 0 if file_record.is_favorite else 1
    file_record.is_favorite = new_state
    return new_state
