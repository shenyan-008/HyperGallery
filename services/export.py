import os
import io
import zipfile
import logging
from typing import List

from models.database import get_session, File
from services.security import source_relative_path

logger = logging.getLogger(__name__)


def create_zip_for_files(file_ids: List[int]) -> io.BytesIO:
    """
    为指定文件创建 ZIP 压缩包。

    参数:
        file_ids: 文件 ID 列表
    返回:
        包含 ZIP 数据的 BytesIO 对象
    """
    session = get_session()
    try:
        files = session.query(File).filter(File.id.in_(file_ids)).all()

        zip_buffer = io.BytesIO()
        added = 0

        with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
            for f in files:
                abs_path = source_relative_path(f.relative_path)
                if os.path.exists(abs_path):
                    arcname = f.filename
                    if arcname in [info.filename for info in zf.infolist()]:
                        base, ext = os.path.splitext(arcname)
                        arcname = f"{base}_{f.id}{ext}"

                    zf.write(abs_path, arcname)
                    added += 1

        zip_buffer.seek(0)
        logger.info("ZIP 创建完成: %d 个文件", added)
        return zip_buffer
    finally:
        session.close()
