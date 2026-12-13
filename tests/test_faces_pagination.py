# PURPOSE: Prove People APIs stay bounded and avoid N+1 behavior at large group counts.
# WHEN: Person list/detail queries or frontend pagination contracts change.
# MAINTAIN: Use an isolated async SQLite database and deterministic ordering.
# DO NOT: Read media, crops, or production databases.
import asyncio
from contextlib import asynccontextmanager


def test_person_list_is_paginated_and_bounded(monkeypatch, tmp_path):
    from sqlalchemy import create_engine, event
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    from models import database
    from models.database import Face, FacesBase, Person
    from routes.faces import list_persons

    path = tmp_path / "faces.db"
    sync = create_engine(f"sqlite:///{path}")
    FacesBase.metadata.create_all(sync)
    with sync.begin() as connection:
        connection.execute(Person.__table__.insert(), [
            {"id": index, "name": f"Person {index}", "face_count": index, "is_hidden": 0}
            for index in range(1, 251)
        ])
        connection.execute(Face.__table__.insert(), [
            {
                "id": index, "file_id": index, "person_id": index,
                "bbox_x1": 0, "bbox_y1": 0, "bbox_x2": 1, "bbox_y2": 1,
                "det_score": 0.9, "embedding": b"12345678",
            } for index in range(1, 251)
        ])
    async_engine = create_async_engine(f"sqlite+aiosqlite:///{path}")
    factory = async_sessionmaker(async_engine, expire_on_commit=False)
    queries = []
    event.listen(async_engine.sync_engine, "before_cursor_execute", lambda *_args: queries.append(_args[2]))

    @asynccontextmanager
    async def fake_faces_db():
        async with factory() as session:
            yield session

    monkeypatch.setattr(database, "get_faces_db", fake_faces_db)

    async def run():
        result = await list_persons(show_hidden=0, page=2, page_size=100, q="", exclude_id=None)
        await async_engine.dispose()
        return result

    result = asyncio.run(run())
    assert result["total"] == 250
    assert len(result["items"]) == 100
    assert result["items"][0]["id"] == 150
    assert result["items"][0]["file_count"] == 1
    assert len([query for query in queries if query.lstrip().upper().startswith("SELECT")]) <= 3


def test_frontend_uses_server_pagination_contract():
    from pathlib import Path

    source = Path("static/js/faces.js").read_text(encoding="utf-8")
    assert "_personAllFiles" not in source
    assert "payload.items" in source
    assert "page_size=${pageSize}" in source
    assert "img.loading = 'lazy'" in source
