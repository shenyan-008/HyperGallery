import logging

from models.database import File

logger = logging.getLogger(__name__)

# 可用的排序字段映射
SORT_FIELDS = {
    'filename': File.filename,
    'modified_time': File.modified_time,
    'created_time': File.created_time,
    'size': File.size,
    'resolution': File.resolution,
}


def apply_sort(query, sort_by: str = 'filename', sort_order: str = 'asc'):
    """
    对查询应用排序。

    参数:
        query: SQLAlchemy 查询对象
        sort_by: 排序字段（filename/modified_time/size/resolution）
        sort_order: 排序方向（asc/desc）
    返回:
        排序后的查询对象
    """
    column = SORT_FIELDS.get(sort_by, File.filename)

    if sort_order == 'desc':
        return query.order_by(column.desc())
    return query.order_by(column.asc())
