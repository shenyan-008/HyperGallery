# tests/test_tag_count_distinct.py
"""A tag present on one file from two sources counts as ONE file, not two."""
import sys
from pathlib import Path

from sqlalchemy import create_engine, text, func, select, distinct
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _session(tmp_path):
    from models.database import TagsBase, FileTag
    eng = create_engine(f"sqlite:///{tmp_path / 'tags.db'}")
    TagsBase.metadata.create_all(eng)
    s = sessionmaker(bind=eng)()
    for fid, src in [(1, 'wd'), (1, 'user'), (2, 'wd')]:
        s.execute(text("INSERT INTO file_tags(file_id, tag_id, confidence, source) VALUES (:f,10,500,:s)"),
                  {"f": fid, "s": src})
    s.commit()
    return s, FileTag


def test_distinct_file_count_is_two_not_three(tmp_path):
    s, FileTag = _session(tmp_path)
    rows = s.execute(select(func.count(FileTag.id)).where(FileTag.tag_id == 10)).scalar()
    assert rows == 3
    files = s.execute(select(func.count(distinct(FileTag.file_id))).where(FileTag.tag_id == 10)).scalar()
    assert files == 2
    s.close()
