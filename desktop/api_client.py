from __future__ import annotations

import threading
from typing import Any, Dict, Optional
from urllib.parse import urljoin

import httpx


class ApiClient:
    """Thin HTTP client reused by the desktop frontend."""

    def __init__(self, base_url: str, timeout: float = 15.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._lock = threading.Lock()
        self._client: Optional[httpx.Client] = None

    def _get_client(self) -> httpx.Client:
        with self._lock:
            if self._client is None or self._client.is_closed:
                self._client = httpx.Client(base_url=self.base_url, timeout=self.timeout)
            return self._client

    def close(self) -> None:
        with self._lock:
            if self._client is not None and not self._client.is_closed:
                self._client.close()
            self._client = None

    def __enter__(self) -> "ApiClient":
        self._get_client()
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def absolute_url(self, path: str) -> str:
        return urljoin(f"{self.base_url}/", path.lstrip("/"))

    def get_json(self, path: str, params: Optional[Dict[str, Any]] = None) -> Any:
        response = self._get_client().get(path, params=params)
        response.raise_for_status()
        return response.json()

    def ping(self) -> Dict[str, Any]:
        return self.get_json("/health")

    def get_gallery(
        self,
        *,
        folder: str,
        page: int,
        per_page: int,
        sort_by: str,
        sort_order: str,
        file_type: str,
    ) -> Dict[str, Any]:
        return self.get_json(
            "/api/gallery",
            params={
                "folder": folder,
                "page": page,
                "per_page": per_page,
                "sort_by": sort_by,
                "sort_order": sort_order,
                "file_type": file_type,
            },
        )

    def get_file_tree(self, path: str) -> Any:
        return self.get_json("/api/file_tree", params={"path": path})

    def get_file_info(self, file_id: int) -> Dict[str, Any]:
        return self.get_json(f"/api/file_info/{file_id}")
