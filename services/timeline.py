import logging
from sqlalchemy import extract, func, desc

from models.database import get_session, File

logger = logging.getLogger(__name__)


def get_timeline_data(folder: str = '') -> list:
    """
    获取时间线数据，按年/月分组。

    参数:
        folder: 文件夹相对路径过滤

    返回:
        [{'year': 2024, 'months': [{'month': 12, 'count': 45}, ...]}, ...]
    """
    session = get_session()
    try:
        query = session.query(
            extract('year', File.modified_time).label('year'),
            extract('month', File.modified_time).label('month'),
            func.count(File.id).label('count')
        ).filter(File.modified_time.isnot(None))

        if folder:
            query = query.filter(File.relative_path.like(f'{folder}%'))

        query = query.group_by('year', 'month').order_by(
            desc('year'), desc('month')
        )

        results = query.all()

        timeline = {}
        for row in results:
            year = int(row.year)
            month = int(row.month)
            if year not in timeline:
                timeline[year] = []
            timeline[year].append({'month': month, 'count': row.count})

        return [
            {'year': y, 'months': sorted(timeline[y], key=lambda x: x['month'], reverse=True)}
            for y in sorted(timeline.keys(), reverse=True)
        ]
    finally:
        session.close()
