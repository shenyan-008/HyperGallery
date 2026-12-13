"""End-to-end backend tests for multi-guest read-only RBAC and scope isolation."""
from __future__ import annotations

import base64
from datetime import datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from services import auth as auth_svc
from services import guest_access


@pytest.fixture()
def isolated_gallery_env(tmp_path, monkeypatch):
    """Build a self-contained multi-DB gallery fixture in tmp_path (zero touch to real DBs)."""
    import config
    from models import database as db_mod
    from routes import file_tree as ft_route
    from routes import gallery as gallery_route
    from routes import tags as tags_route
    from routes import timeline as timeline_route
    from services import tag_hidden, tag_query, tag_stats, tag_store, thumb_store, view_cache

    source_dir = tmp_path / "source"
    db_dir = tmp_path / "db"
    source_dir.mkdir()
    db_dir.mkdir()

    # Create sample source image files across allowed / private / work / excluded folders
    sample_jpeg = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"
    files_spec = [
        ("Trips/2026/beach.jpg", 1, 0, "Sunny beach vacation", "user_public"),
        ("Trips/2026/mountain.jpg", 0, 0, "Snow mountain peak", "user_nature"),
        ("Trips/Private/secret_trip.jpg", 1, 0, "Secret trip note", "user_public"),
        ("Work/confidential.jpg", 0, 0, "Confidential budget", "user_hidden"),
        ("Trips/2026/excluded.jpg", 1, 1, "Excluded photo", "user_public"),
    ]
    for rel, _, _, _, _ in files_spec:
        fp = source_dir / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(sample_jpeg)

    # Isolate all config & DB paths into tmp_path
    tag_stores_dir = db_dir / "gtest_tag_stores"
    tag_stores_dir.mkdir(parents=True, exist_ok=True)
    files_db = str(db_dir / "gtest_files.db")
    legacy_tags_db = str(db_dir / "gtest_tags.db")
    wd_tags_db = str(tag_stores_dir / "gtest_tags_wd.db")
    ram_tags_db = str(tag_stores_dir / "gtest_tags_ram.db")
    scene_tags_db = str(tag_stores_dir / "gtest_tags_scene.db")
    user_tags_db = str(tag_stores_dir / "gtest_tags_user.db")
    agg_tags_db = str(tag_stores_dir / "gtest_tags_all.db")
    desc_db = str(db_dir / "gtest_descriptions.db")
    faces_db = str(db_dir / "gtest_faces.db")
    colors_db = str(db_dir / "gtest_colors.db")
    thumbs_db = str(db_dir / "gtest_thumbnails.db")
    settings_db = str(db_dir / "gtest_settings.db")
    sig_db = str(db_dir / "gtest_artifact_sig.db")

    monkeypatch.setattr(config, "SOURCE_DIR", str(source_dir))
    monkeypatch.setattr(config, "DATABASE_DIR", str(db_dir))
    monkeypatch.setattr(config, "DATABASE_PROFILE", "gtest")
    monkeypatch.setattr(config, "DATABASE_PATH", files_db)
    monkeypatch.setattr(config, "LEGACY_TAGS_DB_PATH", legacy_tags_db)
    monkeypatch.setattr(config, "TAGS_DB_PATH", legacy_tags_db)
    monkeypatch.setattr(config, "TAG_STORES_DIR", str(tag_stores_dir))
    monkeypatch.setattr(config, "TAGS_WD_DB_PATH", wd_tags_db)
    monkeypatch.setattr(config, "TAGS_RAM_DB_PATH", ram_tags_db)
    monkeypatch.setattr(config, "TAGS_SCENE_DB_PATH", scene_tags_db)
    monkeypatch.setattr(config, "TAGS_USER_DB_PATH", user_tags_db)
    monkeypatch.setattr(config, "TAGS_AGGREGATE_DB_PATH", agg_tags_db)
    monkeypatch.setattr(config, "DESCRIPTIONS_DB_PATH", desc_db)
    monkeypatch.setattr(config, "FACES_DB_PATH", faces_db)
    monkeypatch.setattr(config, "COLORS_DB_PATH", colors_db)
    monkeypatch.setattr(config, "THUMBNAIL_DB_PATH", thumbs_db)
    monkeypatch.setattr(config, "SETTINGS_DB_PATH", settings_db)
    monkeypatch.setattr(config, "ARTIFACT_SIG_DB_PATH", sig_db)
    monkeypatch.setattr(config, "SIG_DB_PATHS", {
        "thumbnail": str(db_dir / "gtest_thumb_sig.db"),
        "tags_wd": str(db_dir / "gtest_tag_sig.db"),
        "tags_ram": str(db_dir / "gtest_tag_sig.db"),
        "scene": str(db_dir / "gtest_tag_sig.db"),
        "face": str(db_dir / "gtest_face_sig.db"),
        "search": str(db_dir / "gtest_search_sig.db"),
    })

    # Also patch imported SOURCE_DIR constants on route modules
    from routes import viewer as viewer_route
    from services import security as security_svc
    monkeypatch.setattr(ft_route, "SOURCE_DIR", str(source_dir))
    monkeypatch.setattr(viewer_route, "SOURCE_DIR", str(source_dir))
    security_svc.invalidate_db_path_sep_cache()

    # Clear auth env vars & runtime caches
    for key in (
        "AISMART_AUTH_ENABLED",
        "AISMART_AUTH_USERNAME",
        "AISMART_AUTH_PASSWORD",
        "AISMART_AUTH_PASSWORD_HASH",
        "AISMART_AUTH_SECRET_KEY",
        "AISMART_AUTH_SESSION_TTL_HOURS",
        "AISMART_AUTH_MAX_ATTEMPTS",
        "AISMART_AUTH_WINDOW_SECONDS",
        "AISMART_ALLOW_PUBLIC_IP",
    ):
        monkeypatch.delenv(key, raising=False)

    auth_svc.reset_auth_runtime_state()
    guest_access.invalidate_guest_runtime_caches()

    def _reset_all_db_globals():
        for attr in (
            "_files_engine", "_files_session_factory", "_files_async_engine", "_files_async_factory",
            "_faces_engine", "_faces_session_factory", "_faces_async_engine", "_faces_async_factory",
            "_desc_engine", "_desc_session_factory", "_desc_async_engine", "_desc_async_factory",
            "_colors_engine", "_colors_session_factory", "_colors_async_engine", "_colors_async_factory",
        ):
            obj = getattr(db_mod, attr, None)
            if obj is not None and hasattr(obj, "dispose"):
                try:
                    if not attr.endswith("_async_engine"):
                        obj.dispose()
                except Exception:
                    pass
            setattr(db_mod, attr, None)
        for dict_attr in ("_tag_engines", "_tag_session_factories", "_tag_async_engines", "_tag_async_factories"):
            mapping = getattr(db_mod, dict_attr, None)
            if isinstance(mapping, dict):
                if dict_attr == "_tag_engines":
                    for eng in list(mapping.values()):
                        try:
                            eng.dispose()
                        except Exception:
                            pass
                mapping.clear()

    _reset_all_db_globals()
    monkeypatch.setattr(thumb_store, "_store", None, raising=False)
    monkeypatch.setattr(tag_stats, "is_enabled", lambda: False)
    if hasattr(view_cache, "invalidate_all"):
        try:
            view_cache.invalidate_all()
        except Exception:
            pass

    db_mod.init_db()

    # Seed files.db, descriptions.db, tags.db, faces.db, thumbnails.db, folders
    file_ids: dict[str, int] = {}
    session = db_mod.get_session()
    try:
        for idx, (rel, is_fav, is_excl, _desc, _tag_name) in enumerate(files_spec, start=1):
            norm_rel = rel.replace("/", "\\")
            rec = db_mod.File(
                filename=Path(rel).name,
                relative_path=norm_rel,
                absolute_path=str(source_dir / rel),
                size=len(sample_jpeg),
                modified_time=datetime(2026, 5, idx, 12, 0, 0),
                created_time=datetime(2026, 5, idx, 12, 0, 0),
                file_type="image",
                extension=".jpg",
                width=800,
                height=600,
                resolution=800 * 600,
                is_favorite=is_fav,
                is_excluded=is_excl,
                has_thumbnail=1,
            )
            session.add(rec)
            session.flush()
            file_ids[rel] = int(rec.id)
        session.commit()
    finally:
        session.close()

    db_mod.rebuild_folder_table()
    ft_route.set_folders_ready(True)

    # Seed thumbnails
    ts = thumb_store.get_thumb_store()
    for rel, _, _, _, _ in files_spec:
        ts.save(thumb_store.make_thumbnail_key(rel), sample_jpeg, mime_type="image/jpeg")

    # Seed descriptions
    desc_sess = db_mod.get_desc_session()
    try:
        for rel, _, _, desc_text, _ in files_spec:
            desc_sess.add(db_mod.FileDescription(
                file_id=file_ids[rel],
                content=desc_text,
                model="test-vlm",
                tokens=10,
            ))
        desc_sess.commit()
    finally:
        desc_sess.close()

    # Seed user tags (user:1 public, user:2 nature, user:3 hidden)
    tag_ids: dict[str, int] = {}
    tag_sess = db_mod.get_tag_session("user")
    try:
        for tname in ("user_public", "user_nature", "user_hidden"):
            t = db_mod.Tag(name=tname)
            tag_sess.add(t)
            tag_sess.flush()
            tag_ids[tname] = int(t.id)
        for rel, _, _, _, tname in files_spec:
            tag_sess.add(db_mod.FileTag(file_id=file_ids[rel], tag_id=tag_ids[tname], source="user"))
        tag_sess.commit()
    finally:
        tag_sess.close()

    # Mark user_hidden as admin-hidden tag
    tag_hidden.set_hidden("user", tag_ids["user_hidden"], True)

    # Seed faces & persons (Alice in Trips/2026, Bob in Trips/Private, Charlie hidden in Work)
    face_ids: dict[str, int] = {}
    person_ids: dict[str, int] = {}
    face_sess = db_mod.get_faces_session()
    try:
        p_alice = db_mod.Person(name="Alice", face_count=2, is_hidden=0)
        p_bob = db_mod.Person(name="Bob", face_count=1, is_hidden=0)
        p_charlie = db_mod.Person(name="Charlie", face_count=1, is_hidden=1)
        face_sess.add_all([p_alice, p_bob, p_charlie])
        face_sess.flush()
        person_ids["Alice"] = int(p_alice.id)
        person_ids["Bob"] = int(p_bob.id)
        person_ids["Charlie"] = int(p_charlie.id)

        f_alice1 = db_mod.Face(
            file_id=file_ids["Trips/2026/beach.jpg"],
            person_id=p_alice.id,
            bbox_x1=10, bbox_y1=10, bbox_x2=100, bbox_y2=100,
            det_score=0.98, embedding=b"\x00" * 16, face_image=sample_jpeg, face_image_mime="image/jpeg",
        )
        f_alice2 = db_mod.Face(
            file_id=file_ids["Trips/2026/mountain.jpg"],
            person_id=p_alice.id,
            bbox_x1=15, bbox_y1=15, bbox_x2=110, bbox_y2=110,
            det_score=0.95, embedding=b"\x00" * 16, face_image=sample_jpeg, face_image_mime="image/jpeg",
        )
        f_bob = db_mod.Face(
            file_id=file_ids["Trips/Private/secret_trip.jpg"],
            person_id=p_bob.id,
            bbox_x1=20, bbox_y1=20, bbox_x2=120, bbox_y2=120,
            det_score=0.97, embedding=b"\x00" * 16, face_image=sample_jpeg, face_image_mime="image/jpeg",
        )
        f_charlie = db_mod.Face(
            file_id=file_ids["Work/confidential.jpg"],
            person_id=p_charlie.id,
            bbox_x1=30, bbox_y1=30, bbox_x2=130, bbox_y2=130,
            det_score=0.96, embedding=b"\x00" * 16, face_image=sample_jpeg, face_image_mime="image/jpeg",
        )
        face_sess.add_all([f_alice1, f_alice2, f_bob, f_charlie])
        face_sess.flush()
        p_alice.cover_face_id = f_alice1.id
        p_bob.cover_face_id = f_bob.id
        p_charlie.cover_face_id = f_charlie.id
        face_ids["Alice"] = int(f_alice1.id)
        face_ids["Bob"] = int(f_bob.id)
        face_ids["Charlie"] = int(f_charlie.id)
        face_sess.commit()
    finally:
        face_sess.close()

    # Clear route caches before running tests
    gallery_route.invalidate_gallery_cache()
    gallery_route.invalidate_stats_cache()
    ft_route.invalidate_tree_cache()
    timeline_route.invalidate_timeline_cache()
    tags_route.invalidate_tags_cache()
    tag_query.invalidate_tag_query_cache()

    # Build a clean FastAPI app mounting all real routers + security/auth middleware
    from fastapi import FastAPI
    from app import register_index_route, register_routers
    from services.security import CSRFMiddleware, LocalOnlyMiddleware

    test_app = FastAPI()
    test_app.add_middleware(CSRFMiddleware)
    test_app.add_middleware(auth_svc.AuthMiddleware)
    test_app.add_middleware(LocalOnlyMiddleware)
    register_routers(test_app)
    register_index_route(test_app)

    # Enable login protection with admin account
    auth_svc.save_auth_settings(
        enabled=True,
        username="admin",
        new_password="AdminPassword!2026",
        session_ttl_hours=24,
        allow_public_ip=False,
    )

    yield {
        "app": test_app,
        "file_ids": file_ids,
        "tag_ids": tag_ids,
        "person_ids": person_ids,
        "face_ids": face_ids,
        "db_dir": db_dir,
        "source_dir": source_dir,
    }

    auth_svc.reset_auth_runtime_state()
    guest_access.invalidate_guest_runtime_caches()
    _reset_all_db_globals()
    security_svc.invalidate_db_path_sep_cache()
    monkeypatch.setattr(thumb_store, "_store", None, raising=False)


def _login_client(app, username: str, password: str) -> TestClient:
    client = TestClient(app, client=("127.0.0.1", 50100))
    resp = client.post(
        "/api/auth/login",
        json={"username": username, "password": password, "remember_me": True},
        headers={"X-Requested-With": "XMLHttpRequest"},
    )
    assert resp.status_code == 200, f"Login failed for {username}: {resp.status_code} {resp.text}"
    return client


def test_guest_crud_conflicts_revocation_and_env_lock_preservation(isolated_gallery_env, monkeypatch):
    app = isolated_gallery_env["app"]
    xhr = {"X-Requested-With": "XMLHttpRequest"}
    admin = _login_client(app, "admin", "AdminPassword!2026")

    # Rejects collision with admin username (case-insensitive)
    r_conflict = admin.post(
        "/api/auth/guests",
        json={"username": "ADMIN", "password": "GuestPass!1"},
        headers=xhr,
    )
    assert r_conflict.status_code == 409
    assert r_conflict.json()["code"] == "username_conflict"

    # Rejects traversal in allowed_folders
    r_bad_path = admin.post(
        "/api/auth/guests",
        json={
            "username": "badpath",
            "password": "GuestPass!1",
            "policy": {"folder_scope": "selected", "allowed_folders": ["../etc"]},
        },
        headers=xhr,
    )
    assert r_bad_path.status_code == 400
    assert r_bad_path.json()["code"] == "invalid_policy"

    # Create two guests
    r_g1 = admin.post(
        "/api/auth/guests",
        json={
            "username": "family",
            "display_name": "家人相册",
            "password": "FamilyPass!1",
            "policy": {"folder_scope": "selected", "allowed_folders": ["Trips/2026"]},
        },
        headers=xhr,
    )
    assert r_g1.status_code == 201
    g1 = r_g1.json()["guest"]
    assert "password_hash" not in g1
    assert g1["has_password"] is True

    r_g2 = admin.post(
        "/api/auth/guests",
        json={
            "username": "friend",
            "display_name": "朋友",
            "password": "FriendPass!1",
            "policy": {"folder_scope": "all"},
        },
        headers=xhr,
    )
    assert r_g2.status_code == 201
    g2 = r_g2.json()["guest"]

    # Duplicate guest username rejected
    assert admin.post(
        "/api/auth/guests",
        json={"username": "Family", "password": "AnotherPass!1"},
        headers=xhr,
    ).status_code == 409

    # Never store plaintext guest password on disk
    cfg_text = (isolated_gallery_env["db_dir"] / "gtest_auth_config.json").read_text(encoding="utf-8")
    assert "FamilyPass!1" not in cfg_text
    assert "FriendPass!1" not in cfg_text

    # Both guests log in and get independent sessions
    c_g1 = _login_client(app, "family", "FamilyPass!1")
    c_g2 = _login_client(app, "friend", "FriendPass!1")
    assert c_g1.get("/api/auth/me").json()["role"] == "guest"
    assert c_g2.get("/api/auth/me").json()["role"] == "guest"

    # Revoking g1 kicks ONLY g1; g2 and admin stay signed in!
    assert admin.post(f"/api/auth/guests/{g1['id']}/revoke", headers=xhr).status_code == 200
    assert c_g1.get("/api/auth/me").status_code == 401
    assert c_g2.get("/api/auth/me").status_code == 200
    assert admin.get("/api/auth/me").status_code == 200

    # Admin updating own settings preserves existing guest accounts!
    r_admin_save = admin.post(
        "/api/auth/settings",
        json={
            "enabled": True,
            "username": "admin",
            "session_ttl_hours": 48,
            "allow_public_ip": False,
        },
        headers=xhr,
    )
    assert r_admin_save.status_code == 200
    assert r_admin_save.json()["guest_count"] == 2
    assert len(admin.get("/api/auth/guests").json()["guests"]) == 2

    # Guest CRUD still works when admin credentials are locked by env vars (Docker/.env mode)
    monkeypatch.setenv("AISMART_AUTH_ENABLED", "1")
    monkeypatch.setenv("AISMART_AUTH_USERNAME", "admin")
    monkeypatch.setenv("AISMART_AUTH_PASSWORD_HASH", auth_svc.hash_password("AdminPassword!2026"))
    admin_env = _login_client(app, "admin", "AdminPassword!2026")
    assert admin_env.delete(f"/api/auth/guests/{g2['id']}", headers=xhr).status_code == 200
    assert c_g2.get("/api/auth/me").status_code == 401


def test_guest_strict_readonly_and_folder_scope_isolation(isolated_gallery_env):
    app = isolated_gallery_env["app"]
    fids = isolated_gallery_env["file_ids"]
    tids = isolated_gallery_env["tag_ids"]
    xhr = {"X-Requested-With": "XMLHttpRequest"}
    admin = _login_client(app, "admin", "AdminPassword!2026")

    # Warm admin caches first to verify guest NEVER receives admin's cached data!
    admin_gal = admin.get("/api/gallery").json()
    assert admin_gal["total"] == 4
    admin_stats = admin.get("/api/gallery/stats").json()
    assert admin_stats["total"] == 4
    admin_tree = admin.get("/api/file_tree").json()
    assert {n["data"]["name"] for n in admin_tree} == {"Trips", "Work"}
    admin_tl = admin.get("/api/timeline").json()
    assert sum(m["count"] for y in admin_tl["timeline"] for m in y["months"]) == 4

    # Create Guest A scoped strictly to Trips/2026, default read-only (no download, no desc, no favorites, no persons)
    r_g = admin.post(
        "/api/auth/guests",
        json={
            "username": "trip_viewer",
            "display_name": "旅行访客",
            "password": "TripViewer!1",
            "policy": {
                "areas": {
                    "folders": True,
                    "favorites": False,
                    "tags": True,
                    "persons": False,
                    "search": True,
                    "timeline": True,
                },
                "search_modes": {
                    "filename": True,
                    "description": False,
                    "color": False,
                    "image": False,
                    "video_image": False,
                },
                "capabilities": {
                    "allow_download": False,
                    "allow_description": False,
                },
                "folder_scope": "selected",
                "allowed_folders": ["Trips/2026"],
                "tag_scope": "all",
                "allowed_tags": [],
            },
        },
        headers=xhr,
    )
    assert r_g.status_code == 201
    guest_id = r_g.json()["guest"]["id"]
    guest = _login_client(app, "trip_viewer", "TripViewer!1")

    # 1. SSR index injects guest role & policy
    html = guest.get("/").text
    assert 'data-auth-role="guest"' in html
    assert 'AUTH_ROLE: "guest"' in html
    assert '"Trips/2026"' in html

    # 2. Strict read-only & admin route blocks (ALL must be 403!)
    forbidden_requests = [
        ("GET", "/api/auth/settings"),
        ("POST", "/api/auth/settings"),
        ("GET", "/api/auth/guests"),
        ("POST", "/api/auth/guests"),
        ("POST", "/api/auth/revoke-all"),
        ("GET", "/api/settings"),
        ("POST", "/api/settings/thumbnail"),
        ("GET", "/api/impact"),
        ("GET", "/api/search/history"),
        ("GET", "/api/tags/hidden"),
        ("GET", "/api/faces/persons"),
        ("GET", "/api/faces/stats"),
        ("GET", "/api/faces/config"),
        ("GET", "/api/favorites"),
        ("GET", "/api/compute/nodes"),
        ("GET", "/api/llm/providers"),
        ("GET", "/api/media/ssd-cache/status"),
        ("POST", "/api/update/scan"),
        ("POST", f"/api/favorites/{fids['Trips/2026/beach.jpg']}"),
        ("POST", "/api/batch/favorite"),
        ("POST", "/api/batch/exclude"),
        ("POST", "/api/tags"),
        ("POST", "/api/tags/hide"),
        ("POST", "/api/file_tags"),
        ("DELETE", "/api/file_tags"),
        ("DELETE", f"/api/description/{fids['Trips/2026/beach.jpg']}"),
        ("POST", f"/api/description/{fids['Trips/2026/beach.jpg']}/regenerate"),
        ("GET", f"/api/description/{fids['Trips/2026/beach.jpg']}"),
        ("GET", f"/api/download/{fids['Trips/2026/beach.jpg']}"),
        ("POST", "/api/download/batch"),
        ("GET", "/api/search?q=Sunny&type=description"),
        ("GET", "/api/search/color?hex=%23FFFFFF"),
        ("POST", "/api/search/image"),
        ("POST", "/api/search/video-image"),
    ]
    for method, url in forbidden_requests:
        resp = guest.request(method, url, headers=xhr, json={} if method in {"POST", "PUT", "DELETE"} else None)
        assert resp.status_code == 403, f"Expected 403 for guest {method} {url}, got {resp.status_code}: {resp.text}"

    # 3. File tree hides Work & Trips/Private and reports scoped count (2, NOT 3!) for ancestor Trips
    root_nodes = guest.get("/api/file_tree").json()
    assert len(root_nodes) == 1
    assert root_nodes[0]["data"]["name"] == "Trips"
    assert root_nodes[0]["data"]["file_count"] == 2
    trips_children = guest.get("/api/file_tree?path=Trips").json()
    assert [n["data"]["name"] for n in trips_children] == ["2026"]
    assert guest.get("/api/file_tree?path=Work").json() == []
    assert guest.get("/api/file_tree?path=Trips/Private").json() == []

    # 4. Gallery, stats, extensions, timeline strictly scoped & favorites stripped
    g_gal = guest.get("/api/gallery").json()
    assert g_gal["total"] == 2
    assert {f["filename"] for f in g_gal["files"]} == {"beach.jpg", "mountain.jpg"}
    assert all(f["is_favorite"] == 0 for f in g_gal["files"])  # favorites disabled -> never leak fav flag!
    assert guest.get("/api/gallery?folder=Work").json()["total"] == 0
    assert guest.get("/api/gallery?folder=Trips/Private").json()["total"] == 0
    assert guest.get("/api/gallery/stats").json()["total"] == 2
    assert guest.get("/api/gallery/extensions").json()["image"] == {".jpg": 2}
    guest_tl = guest.get("/api/timeline").json()
    assert sum(m["count"] for y in guest_tl["timeline"] for m in y["months"]) == 2

    # 5. Filename search scoped + never pollutes admin search_history
    assert guest.get("/api/search?q=secret&type=filename").json()["total"] == 0
    assert guest.get("/api/search?q=confidential&type=filename").json()["total"] == 0
    beach_search = guest.get("/api/search?q=beach&type=filename").json()
    assert beach_search["total"] == 1
    assert beach_search["files"][0]["filename"] == "beach.jpg"
    assert admin.get("/api/search/history").json() == []

    # 6. Direct media / thumbnail / file_info / locate URL bypass attempts blocked
    assert guest.get("/api/file/Trips/2026/beach.jpg").status_code == 200
    assert guest.get("/api/file/Trips/Private/secret_trip.jpg").status_code == 403
    assert guest.get("/api/file/Work/confidential.jpg").status_code == 403
    assert guest.get("/api/file/Trips/2026/excluded.jpg").status_code == 403

    assert guest.get("/api/thumbnail/Trips/2026/beach.jpg").status_code == 200
    assert guest.get("/api/thumbnail/Trips/Private/secret_trip.jpg").status_code == 403
    assert guest.get("/api/thumbnail/Trips/2026/excluded.jpg").status_code == 403

    batch_resp = guest.post(
        "/api/thumbnails/batch",
        json={"paths": ["Trips/2026/beach.jpg", "Trips/Private/secret_trip.jpg", "Work/confidential.jpg"]},
        headers=xhr,
    )
    assert batch_resp.status_code == 200
    assert batch_resp.headers["x-batch-hit"] == "1"
    assert b'name="i0"' in batch_resp.content
    assert b'name="i1"' not in batch_resp.content
    assert b'name="i2"' not in batch_resp.content

    info_ok = guest.get(f"/api/file_info/{fids['Trips/2026/beach.jpg']}")
    assert info_ok.status_code == 200
    assert info_ok.json()["description_content"] == ""  # allow_description is False
    assert info_ok.json()["is_favorite"] == 0
    assert guest.get(f"/api/file_info/{fids['Trips/Private/secret_trip.jpg']}").status_code == 403
    assert guest.get(f"/api/gallery/locate/{fids['Trips/Private/secret_trip.jpg']}").status_code == 403
    assert guest.get(f"/api/gallery/locate/{fids['Trips/2026/beach.jpg']}").status_code == 200

    # 7. Tags hide admin-hidden tag & scope tag file queries strictly to Trips/2026
    guest_tags = guest.get("/api/tags").json()
    guest_tag_names = {t["name"] for t in guest_tags}
    assert "user_hidden" not in guest_tag_names
    assert "user_public" in guest_tag_names
    # Unscoped global counts must NOT be leaked when folder restriction is active
    assert all(t["file_count"] is None for t in guest_tags)
    pub_key = f"user:{tids['user_public']}"
    hid_key = f"user:{tids['user_hidden']}"
    assert guest.get(f"/api/gallery?tag={hid_key}").status_code == 403
    assert guest.get(f"/api/tags/{hid_key}/files").status_code == 403
    pub_gal = guest.get(f"/api/gallery?tag={pub_key}").json()
    assert pub_gal["total"] == 1
    assert [f["filename"] for f in pub_gal["files"]] == ["beach.jpg"]  # NOT secret_trip.jpg!
    pub_files = guest.get(f"/api/tags/{pub_key}/files").json()
    assert pub_files["total"] == 1
    assert [f["filename"] for f in pub_files["files"]] == ["beach.jpg"]

    # 8. Hot policy update: enabling allow_download & allow_description takes effect IMMEDIATELY on existing cookie!
    upd = admin.put(
        f"/api/auth/guests/{guest_id}",
        json={
            "policy": {
                "areas": {"folders": True, "favorites": False, "tags": True, "persons": False, "search": True, "timeline": True},
                "search_modes": {"filename": True, "description": True, "color": False, "image": False, "video_image": False},
                "capabilities": {"allow_download": True, "allow_description": True},
                "folder_scope": "selected",
                "allowed_folders": ["Trips/2026"],
                "tag_scope": "all",
                "allowed_tags": [],
            }
        },
        headers=xhr,
    )
    assert upd.status_code == 200
    assert guest.get(f"/api/download/{fids['Trips/2026/beach.jpg']}").status_code == 200
    assert guest.get(f"/api/download/{fids['Trips/Private/secret_trip.jpg']}").status_code == 403
    assert guest.post("/api/download/batch", json={"file_ids": [fids["Trips/2026/beach.jpg"]]}, headers=xhr).status_code == 403
    desc_resp = guest.get(f"/api/description/{fids['Trips/2026/beach.jpg']}")
    assert desc_resp.status_code == 200
    assert desc_resp.json()["description_content"] == "Sunny beach vacation"
    assert desc_resp.json()["description_file"] == ""  # never leak internal disk path
    assert guest.get(f"/api/description/{fids['Trips/Private/secret_trip.jpg']}").status_code == 403
    # Timeline area parameter cross-checks & trailing slash normalization
    assert guest.get("/api/timeline?favorite=1").status_code == 403
    assert guest.get("/api/timeline?person_id=1").status_code == 403
    assert guest.get("/api/auth/settings/").status_code == 403
    # Admin hides a tag -> immediately disappears from guest's /api/tags (no stale cache)
    assert admin.post(
        "/api/tags/hide",
        json={"source": "user", "tag_id": tids["user_nature"], "hidden": True},
        headers=xhr,
    ).status_code == 200
    assert "user_nature" not in {t["name"] for t in guest.get("/api/tags").json()}
    assert admin.post(
        "/api/tags/hide",
        json={"source": "user", "tag_id": tids["user_nature"], "hidden": False},
        headers=xhr,
    ).status_code == 200
    # Description search now allowed and strictly scoped
    desc_search = guest.get("/api/search?q=Secret&type=description").json()
    assert desc_search["total"] == 0
    desc_search_ok = guest.get("/api/search?q=Sunny&type=description").json()
    assert desc_search_ok["total"] == 1

    # 9. Admin still sees full unscoped library (no cache poisoning from guest!)
    assert admin.get("/api/gallery").json()["total"] == 4
    assert admin.get("/api/gallery/stats").json()["total"] == 4
    assert len(admin.get("/api/file_tree").json()) == 2


def test_guest_tag_whitelist_favorites_only_and_scoped_persons(isolated_gallery_env):
    app = isolated_gallery_env["app"]
    fids = isolated_gallery_env["file_ids"]
    tids = isolated_gallery_env["tag_ids"]
    pids = isolated_gallery_env["person_ids"]
    face_ids = isolated_gallery_env["face_ids"]
    xhr = {"X-Requested-With": "XMLHttpRequest"}
    admin = _login_client(app, "admin", "AdminPassword!2026")

    pub_key = f"user:{tids['user_public']}"
    nat_key = f"user:{tids['user_nature']}"

    # ── Guest B: Tag Whitelist only (user_public across all folders) ──
    assert admin.post(
        "/api/auth/guests",
        json={
            "username": "tag_guest",
            "password": "TagGuest!1",
            "policy": {
                "areas": {"folders": True, "favorites": True, "tags": True, "persons": False, "search": True, "timeline": True},
                "folder_scope": "all",
                "allowed_folders": [],
                "tag_scope": "selected",
                "allowed_tags": [pub_key],
            },
        },
        headers=xhr,
    ).status_code == 201
    tag_guest = _login_client(app, "tag_guest", "TagGuest!1")

    g_tags = tag_guest.get("/api/tags").json()
    assert [t["id"] for t in g_tags] == [pub_key]
    assert tag_guest.get(f"/api/gallery?tag={nat_key}").status_code == 403
    assert tag_guest.get(f"/api/tags/{nat_key}/files").status_code == 403
    gal = tag_guest.get("/api/gallery").json()
    assert {f["filename"] for f in gal["files"]} == {"beach.jpg", "secret_trip.jpg"}
    assert tag_guest.get("/api/file/Trips/2026/beach.jpg").status_code == 200
    assert tag_guest.get("/api/file/Trips/2026/mountain.jpg").status_code == 403  # tagged user_nature, NOT user_public!
    # Unrelated empty folders (Work has 0 files matching user_public) must NOT leak in file_tree
    tag_tree = tag_guest.get("/api/file_tree").json()
    assert [n["data"]["name"] for n in tag_tree] == ["Trips"]

    # ── Guest C: Favorites-Only guest (folders/tags/persons/search ALL disabled!) ──
    assert admin.post(
        "/api/auth/guests",
        json={
            "username": "fav_guest",
            "password": "FavGuest!1",
            "policy": {
                "areas": {"folders": False, "favorites": True, "tags": False, "persons": False, "search": False, "timeline": False},
                "folder_scope": "all",
                "allowed_folders": [],
                "tag_scope": "all",
                "allowed_tags": [],
            },
        },
        headers=xhr,
    ).status_code == 201
    fav_guest = _login_client(app, "fav_guest", "FavGuest!1")

    assert fav_guest.get("/api/file_tree").status_code == 403
    assert fav_guest.get("/api/gallery").status_code == 403  # unscoped gallery blocked when folders=False!
    assert fav_guest.get("/api/gallery/stats?folder=Trips").status_code == 403
    assert fav_guest.get("/api/gallery/extensions?folder=Trips").status_code == 403
    fav_res = fav_guest.get("/api/favorites").json()
    assert {f["filename"] for f in fav_res["files"]} == {"beach.jpg", "secret_trip.jpg"}
    assert fav_guest.get("/api/file/Trips/2026/beach.jpg").status_code == 200
    assert fav_guest.get("/api/file/Trips/2026/mountain.jpg").status_code == 403  # NOT favorited!

    # ── Guest D: Scoped Persons guest (Trips/2026 only, persons enabled) ──
    assert admin.post(
        "/api/auth/guests",
        json={
            "username": "people_guest",
            "password": "PeopleGuest!1",
            "policy": {
                "areas": {"folders": True, "favorites": False, "tags": False, "persons": True, "search": False, "timeline": True},
                "folder_scope": "selected",
                "allowed_folders": ["Trips/2026"],
                "tag_scope": "all",
                "allowed_tags": [],
            },
        },
        headers=xhr,
    ).status_code == 201
    people_guest = _login_client(app, "people_guest", "PeopleGuest!1")

    persons_resp = people_guest.get("/api/faces/persons?show_hidden=1").json()
    assert [p["name"] for p in persons_resp["items"]] == ["Alice"]  # Bob (Trips/Private) & Charlie (hidden) excluded!
    assert people_guest.get(f"/api/faces/persons/{pids['Charlie']}").status_code == 403
    assert people_guest.get(f"/api/faces/persons/{pids['Bob']}").status_code == 403  # out-of-scope person returns 403, never leaks name/count!
    assert people_guest.get(f"/api/faces/persons/{pids['Bob']}/faces").status_code == 403
    alice_detail = people_guest.get(f"/api/faces/persons/{pids['Alice']}").json()
    assert alice_detail["person"]["face_count"] == 2
    assert alice_detail["person"]["cover_face_id"] == face_ids["Alice"]
    assert people_guest.get(f"/api/faces/crop/{face_ids['Alice']}").status_code == 200
    assert people_guest.get(f"/api/faces/crop/{face_ids['Bob']}").status_code == 403
    assert people_guest.get(f"/api/faces/crop/{face_ids['Charlie']}").status_code == 403
    assert people_guest.get(f"/api/faces/file/{fids['Trips/2026/beach.jpg']}").status_code == 200
    assert people_guest.get(f"/api/faces/file/{fids['Trips/Private/secret_trip.jpg']}").status_code == 403

    # ── Guest E: Empty folder whitelist fails closed (0 files, NEVER full library!) ──
    assert admin.post(
        "/api/auth/guests",
        json={
            "username": "empty_scope",
            "password": "EmptyScope!1",
            "policy": {
                "areas": {"folders": True, "favorites": True, "tags": True, "persons": True, "search": True, "timeline": True},
                "folder_scope": "selected",
                "allowed_folders": [],
                "tag_scope": "all",
                "allowed_tags": [],
            },
        },
        headers=xhr,
    ).status_code == 201
    empty_guest = _login_client(app, "empty_scope", "EmptyScope!1")
    assert empty_guest.get("/api/gallery").json()["total"] == 0
    assert empty_guest.get("/api/file_tree").json() == []
    assert empty_guest.get("/api/favorites").json()["total"] == 0
    assert empty_guest.get("/api/file/Trips/2026/beach.jpg").status_code == 403

    # ── Guest Basic Auth fallback enforces same read-only RBAC ──
    basic = base64.b64encode(b"empty_scope:EmptyScope!1").decode("ascii")
    anon = TestClient(app, client=("127.0.0.1", 50101))
    assert anon.get("/api/gallery", headers={"Authorization": f"Basic {basic}"}).json()["total"] == 0
    assert anon.get("/api/auth/settings", headers={"Authorization": f"Basic {basic}"}).status_code == 403
