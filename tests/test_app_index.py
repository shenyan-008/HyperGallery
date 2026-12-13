# PURPOSE: Verify the real index template renders with the supported Starlette API.
# WHEN: Change the root route, template runtime, or FastAPI/Starlette versions.
# MAINTAIN: Exercise the real template without starting a network server.
# DO NOT: Load gallery media, profile data, or external resources.
from fastapi import FastAPI
from fastapi.testclient import TestClient


def test_index_route_renders_with_current_starlette():
    import app as app_module

    application = FastAPI()
    app_module.register_index_route(application)

    response = TestClient(application).get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
