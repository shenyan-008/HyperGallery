# PURPOSE: Lock the timeline month filter to an index-usable half-open range.
# WHEN: routes/gallery.py _timeline_filters / get_gallery timeline filtering changes.
# MAINTAIN: Synthetic DB only; assert both equivalence with the old extract() semantics
# and that the generated SQL lets SQLite push the range into the index.
import datetime

from sqlalchemy import and_, func, or_, select

from models.database import File


def _filters(*timeline):
    from routes.gallery import _timeline_filters

    return _timeline_filters(",".join(timeline))


def test_timeline_filter_uses_half_open_range_not_extract():
    """核心回归：必须是范围比较，不能再出现 strftime/CAST 函数调用（那会让索引失效）。"""
    filters = _filters("2024-01")
    assert len(filters) == 1
    sql = str(select(func.count()).select_from(File.__table__).where(and_(*filters)))
    lowered = sql.lower()
    assert "modified_time >=" in lowered and "modified_time <" in lowered
    assert "strftime" not in lowered
    assert "cast(" not in lowered


def test_timeline_filter_bounds_and_december_rollover():
    from routes.gallery import _timeline_filters

    jan = _timeline_filters("2024-01")[0]
    dec = _timeline_filters("2024-12")[0]
    text_jan = str(jan.compile(compile_kwargs={"literal_binds": True}))
    text_dec = str(dec.compile(compile_kwargs={"literal_binds": True}))
    assert "2024-01-01" in text_jan and "2024-02-01" in text_jan
    # 12 月必须跨年到次年 1 月
    assert "2024-12-01" in text_dec and "2025-01-01" in text_dec
    # 非法输入不产生过滤条件
    assert _timeline_filters("not-a-month") == []
    assert _timeline_filters("1200-01") == []
    assert _timeline_filters("2024-13") == []


def test_timeline_filter_matches_rows_on_month_boundaries(tmp_path):
    """行为等价：半开区间必须精确命中该月（含边界日/时），且不误伤相邻月份。"""
    from sqlalchemy import create_engine, insert
    from sqlalchemy.orm import Session

    from models.database import File, FilesBase

    engine = create_engine(f"sqlite:///{tmp_path / 'files.db'}")
    FilesBase.metadata.create_all(engine, tables=[File.__table__])

    def row(name, modified):
        return {
            "absolute_path": f"C:\\src\\{name}",
            "relative_path": name,
            "filename": name,
            "extension": ".jpg",
            "size": 1,
            "width": 10,
            "height": 10,
            "resolution": 100,
            "created_time": modified,
            "modified_time": modified,
            "file_type": "image",
            "is_excluded": 0,
        }

    with Session(engine) as session:
        session.execute(insert(File.__table__), [
            row("first.jpg", datetime.datetime(2024, 1, 1, 0, 0, 0)),
            row("mid.jpg", datetime.datetime(2024, 1, 15, 12, 30, 45)),
            row("last.jpg", datetime.datetime(2024, 1, 31, 23, 59, 59)),
            row("next.jpg", datetime.datetime(2024, 2, 1, 0, 0, 0)),
            row("prev.jpg", datetime.datetime(2023, 12, 31, 23, 59, 59)),
            row("dec.jpg", datetime.datetime(2024, 12, 5, 8, 0, 0)),
            row("unknown.jpg", None),
        ])
        session.commit()

        def count(*timeline):
            stmt = select(func.count()).select_from(File.__table__)
            filters = _filters(*timeline)
            if filters:
                stmt = stmt.where(or_(*filters))
            return session.execute(stmt).scalar()

        assert count("2024-01") == 3          # 含首日 00:00:00 与末日 23:59:59
        assert count("2023-12") == 1
        assert count("2024-02") == 1
        assert count("2024-12") == 1          # 跨年边界
        assert count("unknown") == 1          # NULL 仍按未知处理
        assert count("2024-01", "2024-12") == 4
        assert count() == 7                   # 无时间线时不过滤
