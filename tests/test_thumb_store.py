# PURPOSE: Verify bounded batch reads from the SQLite thumbnail store.
# WHEN: Change thumbnail caching, lookup batching, or concurrent readers.
# MAINTAIN: Use a real temporary SQLite database and count executed SELECT statements.
# DO NOT: Read user media or production databases.


def test_load_many_reads_uncached_keys_once_and_populates_lru(tmp_path):
    from services.thumb_store import ThumbnailStore

    store = ThumbnailStore(str(tmp_path / "thumbs.db"), cache_size_mb=1)
    store.initialize()
    connection = store._get_conn()
    connection.executemany(
        "INSERT INTO thumbnails (key, data, mime_type, size) VALUES (?, ?, ?, ?)",
        [
            ("folder/a", b"a", "image/jpeg", 1),
            ("folder/b", b"bb", "image/jpeg", 2),
        ],
    )
    connection.commit()
    statements = []
    connection.set_trace_callback(statements.append)

    loaded = store.load_many(["folder/a", "folder/b", "missing", "folder/a"])

    selects = [
        statement for statement in statements
        if statement.lstrip().upper().startswith("SELECT KEY, DATA, MIME_TYPE")
    ]
    assert loaded == {
        "folder/a": (b"a", "image/jpeg"),
        "folder/b": (b"bb", "image/jpeg"),
    }
    assert len(selects) == 1

    statements.clear()
    assert store.load("folder/a") == (b"a", "image/jpeg")
    assert store.load("folder/b") == (b"bb", "image/jpeg")
    assert not any(
        statement.lstrip().upper().startswith("SELECT DATA, MIME_TYPE")
        for statement in statements
    )
