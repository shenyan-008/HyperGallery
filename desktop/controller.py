from __future__ import annotations

from collections import OrderedDict
import os
import threading
from typing import Any, Dict, Iterable, List, Optional
from urllib.parse import parse_qsl, quote, unquote, urlencode, urlsplit, urlunsplit

from PySide6.QtCore import QObject, Property, Signal, Slot

import config
from desktop.api_client import ApiClient
from desktop.thumbnail_cache import ThumbnailCache


_MAX_PAGE_CACHE = 50


def normalize_folder_path(path: str) -> str:
    return "/".join(part for part in str(path or "").replace("\\", "/").split("/") if part)


def split_folder_segments(path: str) -> List[str]:
    return [part for part in str(path or "").replace("\\", "/").split("/") if part]


def build_media_urls(api: ApiClient, file: Dict[str, Any]) -> Dict[str, str]:
    rel = str(file.get("relative_path") or "").replace("\\", "/")
    encoded_rel = quote(rel, safe="/")
    raw_thumb = file.get("thumb_url")
    if raw_thumb:
        parsed = urlsplit(str(raw_thumb))
        encoded_path = quote(unquote(parsed.path), safe="/")
        query_pairs = parse_qsl(parsed.query, keep_blank_values=True)
        if not any(key == "format" for key, _val in query_pairs):
            query_pairs.append(("format", "jpeg"))
        thumb_path = urlunsplit(("", "", encoded_path, urlencode(query_pairs), ""))
    else:
        thumb_path = f"/api/thumbnail/{encoded_rel}?format=jpeg"
    return {
        "thumb_url_full": api.absolute_url(thumb_path),
        "file_url_full": api.absolute_url(f"/api/file/{encoded_rel}"),
        "video_url_full": api.absolute_url(f"/api/video/{encoded_rel}"),
    }


class DesktopController(QObject):
    serviceAvailableChanged = Signal()
    errorMessageChanged = Signal()
    loadingGalleryChanged = Signal()
    loadingTreeChanged = Signal()
    galleryItemsChanged = Signal()
    folderTreeChanged = Signal()
    currentFolderChanged = Signal()
    currentPageChanged = Signal()
    totalPagesChanged = Signal()
    totalChanged = Signal()
    sortByChanged = Signal()
    sortOrderChanged = Signal()
    fileTypeChanged = Signal()
    viewerVisibleChanged = Signal()
    viewerIndexChanged = Signal()
    currentViewerFileChanged = Signal()
    currentViewerMetaChanged = Signal()
    viewerSlideshowEnabledChanged = Signal()
    viewerSlideshowIntervalMsChanged = Signal()
    statusMessageChanged = Signal()

    _serviceCheckFinished = Signal(bool, str)
    _galleryLoaded = Signal(object)
    _treeRootLoaded = Signal(object)
    _treeChildrenLoaded = Signal(str, object, bool)
    _viewerMetaLoaded = Signal(object)
    _requestFailed = Signal(str)

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._service_url = self._build_service_url()
        self._api = ApiClient(self._service_url)
        self._thumbnail_cache = ThumbnailCache(self)

        self._service_available = False
        self._error_message = ""
        self._status_message = "等待连接本地服务"
        self._loading_gallery = False
        self._loading_tree = False

        self._gallery_items: List[Dict[str, Any]] = []
        self._folder_tree: List[Dict[str, Any]] = []
        self._page_cache: "OrderedDict[tuple, Dict[str, Any]]" = OrderedDict()
        self._state_lock = threading.Lock()
        self._pending_gallery_keys: set[tuple] = set()
        self._pending_tree_paths: set[str] = set()
        self._gallery_request_seq = 0

        self._current_folder = ""
        self._current_page = 1
        self._per_page = config.DEFAULT_PAGE_SIZE
        self._total = 0
        self._total_pages = 1
        self._sort_by = "filename"
        self._sort_order = "asc"
        self._file_type = ""

        self._viewer_visible = False
        self._viewer_index = -1
        self._current_viewer_file: Dict[str, Any] = {}
        self._current_viewer_meta: Dict[str, Any] = {}
        self._viewer_slideshow_enabled = False
        self._viewer_slideshow_interval_ms = 3000

        self._serviceCheckFinished.connect(self._on_service_check_finished)
        self._galleryLoaded.connect(self._on_gallery_loaded)
        self._treeRootLoaded.connect(self._on_tree_root_loaded)
        self._treeChildrenLoaded.connect(self._on_tree_children_loaded)
        self._viewerMetaLoaded.connect(self._on_viewer_meta_loaded)
        self._requestFailed.connect(self._on_request_failed)

    @Property(str, constant=True)
    def serviceUrl(self) -> str:
        return self._service_url

    @Property(QObject, constant=True)
    def thumbnailCache(self) -> ThumbnailCache:
        return self._thumbnail_cache

    @Property(bool, notify=serviceAvailableChanged)
    def serviceAvailable(self) -> bool:
        return self._service_available

    @Property(str, notify=errorMessageChanged)
    def errorMessage(self) -> str:
        return self._error_message

    @Property(str, notify=statusMessageChanged)
    def statusMessage(self) -> str:
        return self._status_message

    @Property(bool, notify=loadingGalleryChanged)
    def loadingGallery(self) -> bool:
        return self._loading_gallery

    @Property(bool, notify=loadingTreeChanged)
    def loadingTree(self) -> bool:
        return self._loading_tree

    @Property("QVariantList", notify=galleryItemsChanged)
    def galleryItems(self) -> List[Dict[str, Any]]:
        return self._gallery_items

    @Property("QVariantList", notify=folderTreeChanged)
    def folderTree(self) -> List[Dict[str, Any]]:
        return self._folder_tree

    @Property("QVariantList", notify=folderTreeChanged)
    def folderTreeFlat(self) -> List[Dict[str, Any]]:
        return self._flatten_tree()

    @Property(str, notify=currentFolderChanged)
    def currentFolder(self) -> str:
        return self._current_folder

    @Property(int, notify=currentPageChanged)
    def currentPage(self) -> int:
        return self._current_page

    @Property(int, constant=True)
    def perPage(self) -> int:
        return self._per_page

    @Property(int, notify=totalChanged)
    def total(self) -> int:
        return self._total

    @Property(int, notify=totalPagesChanged)
    def totalPages(self) -> int:
        return self._total_pages

    @Property(str, notify=sortByChanged)
    def sortBy(self) -> str:
        return self._sort_by

    @Property(str, notify=sortOrderChanged)
    def sortOrder(self) -> str:
        return self._sort_order

    @Property(str, notify=fileTypeChanged)
    def fileType(self) -> str:
        return self._file_type

    @Property(bool, notify=viewerVisibleChanged)
    def viewerVisible(self) -> bool:
        return self._viewer_visible

    @Property(int, notify=viewerIndexChanged)
    def viewerIndex(self) -> int:
        return self._viewer_index

    @Property("QVariantMap", notify=currentViewerFileChanged)
    def currentViewerFile(self) -> Dict[str, Any]:
        return self._current_viewer_file

    @Property("QVariantMap", notify=currentViewerMetaChanged)
    def currentViewerMeta(self) -> Dict[str, Any]:
        return self._current_viewer_meta

    @Property(bool, notify=viewerSlideshowEnabledChanged)
    def viewerSlideshowEnabled(self) -> bool:
        return self._viewer_slideshow_enabled

    @Property(int, notify=viewerSlideshowIntervalMsChanged)
    def viewerSlideshowIntervalMs(self) -> int:
        return self._viewer_slideshow_interval_ms

    @Slot()
    def initialize(self) -> None:
        self._set_status("正在检查本地服务")
        self._run_in_thread(self._check_service)

    @Slot()
    def cleanup(self) -> None:
        self._api.close()

    @Slot()
    def retryServiceCheck(self) -> None:
        self.initialize()

    @Slot(str)
    def navigateFolder(self, path: str) -> None:
        target = path or ""
        if target == self._current_folder and self._gallery_items:
            self._ensure_folder_path_expanded(target)
            return
        self._current_folder = target
        self._current_page = 1
        self.currentFolderChanged.emit()
        self.currentPageChanged.emit()
        self._ensure_folder_path_expanded(target)
        self._load_gallery(target, 1)

    @Slot(str)
    def toggleFolder(self, path: str) -> None:
        node = self._find_node(path)
        if not node:
            return
        if node.get("expanded"):
            node["expanded"] = False
            self._emit_tree_changed()
            return
        node["expanded"] = True
        if node.get("has_children") and not node.get("children_loaded"):
            node["loading_children"] = True
            self._emit_tree_changed()
            self._load_tree_children(path, expand_only=False)
        else:
            self._emit_tree_changed()

    @Slot()
    def goToNextPage(self) -> None:
        if self._current_page < self._total_pages:
            self._current_page += 1
            self.currentPageChanged.emit()
            self._load_gallery(self._current_folder, self._current_page)

    @Slot()
    def goToPreviousPage(self) -> None:
        if self._current_page > 1:
            self._current_page -= 1
            self.currentPageChanged.emit()
            self._load_gallery(self._current_folder, self._current_page)

    @Slot(int)
    def goToPage(self, page: int) -> None:
        target = max(1, min(page, self._total_pages or 1))
        if target == self._current_page and self._gallery_items:
            return
        self._current_page = target
        self.currentPageChanged.emit()
        self._load_gallery(self._current_folder, target)

    @Slot(str)
    def setSortBy(self, value: str) -> None:
        if value == self._sort_by:
            return
        self._sort_by = value
        self.sortByChanged.emit()
        self._reset_paging_and_reload()

    @Slot(str)
    def setSortOrder(self, value: str) -> None:
        if value == self._sort_order:
            return
        self._sort_order = value
        self.sortOrderChanged.emit()
        self._reset_paging_and_reload()

    @Slot(str)
    def setFileType(self, value: str) -> None:
        normalized = value if value in ("", "image", "video") else ""
        if normalized == self._file_type:
            return
        self._file_type = normalized
        self.fileTypeChanged.emit()
        self._reset_paging_and_reload()

    @Slot(int)
    def openViewer(self, index: int) -> None:
        if index < 0 or index >= len(self._gallery_items):
            return
        self._viewer_visible = True
        self._viewer_index = index
        self._current_viewer_file = dict(self._gallery_items[index])
        self._current_viewer_meta = {}
        self.viewerVisibleChanged.emit()
        self.viewerIndexChanged.emit()
        self.currentViewerFileChanged.emit()
        self.currentViewerMetaChanged.emit()
        self._run_in_thread(self._fetch_viewer_meta, self._current_viewer_file["id"])

    @Slot()
    def closeViewer(self) -> None:
        if not self._viewer_visible:
            return
        self._viewer_visible = False
        self._viewer_slideshow_enabled = False
        self.viewerVisibleChanged.emit()
        self.viewerSlideshowEnabledChanged.emit()

    @Slot()
    def nextViewer(self) -> None:
        if self._viewer_index >= len(self._gallery_items) - 1:
            self._viewer_slideshow_enabled = False
            self.viewerSlideshowEnabledChanged.emit()
            return
        self._set_viewer_index(self._viewer_index + 1)

    @Slot()
    def previousViewer(self) -> None:
        if self._viewer_index <= 0:
            return
        self._set_viewer_index(self._viewer_index - 1)

    @Slot()
    def toggleViewerSlideshow(self) -> None:
        self._viewer_slideshow_enabled = not self._viewer_slideshow_enabled
        self.viewerSlideshowEnabledChanged.emit()

    @Slot(float)
    def setViewerSlideshowIntervalSeconds(self, value: float) -> None:
        try:
            seconds = float(value)
        except (TypeError, ValueError):
            return
        seconds = max(0.5, min(seconds, 600.0))
        interval_ms = int(seconds * 1000)
        if interval_ms == self._viewer_slideshow_interval_ms:
            return
        self._viewer_slideshow_interval_ms = interval_ms
        self.viewerSlideshowIntervalMsChanged.emit()

    def _build_service_url(self) -> str:
        env_url = os.environ.get("AISMART_DESKTOP_SERVICE_URL")
        if env_url:
            return env_url.rstrip("/")
        return f"http://127.0.0.1:{config.PORT}"

    def _check_service(self) -> None:
        try:
            self._api.ping()
        except Exception as exc:
            self._serviceCheckFinished.emit(False, str(exc))
            return
        self._serviceCheckFinished.emit(True, "")

    def _fetch_gallery(self, key: tuple, prefetch_only: bool, request_id: int) -> None:
        folder, page, per_page, sort_by, sort_order, file_type = key
        try:
            data = self._api.get_gallery(
                folder=folder,
                page=page,
                per_page=per_page,
                sort_by=sort_by,
                sort_order=sort_order,
                file_type=file_type,
            )
        except Exception as exc:
            with self._state_lock:
                self._pending_gallery_keys.discard(key)
            if not prefetch_only:
                self._requestFailed.emit(f"加载图库失败: {exc}")
            return
        payload = {
            "key": key,
            "folder": folder,
            "page": page,
            "prefetch_only": prefetch_only,
            "request_id": request_id,
            "data": data,
        }
        self._galleryLoaded.emit(payload)

    def _fetch_tree_root(self) -> None:
        try:
            nodes = self._api.get_file_tree("")
        except Exception as exc:
            self._requestFailed.emit(f"加载目录树失败: {exc}")
            return
        self._treeRootLoaded.emit(self._normalize_tree_nodes(nodes))

    def _fetch_tree_children(self, path: str, expand_only: bool) -> None:
        try:
            nodes = self._api.get_file_tree(path)
        except Exception as exc:
            with self._state_lock:
                self._pending_tree_paths.discard(path)
            self._requestFailed.emit(f"加载子目录失败: {exc}")
            return
        self._treeChildrenLoaded.emit(path, self._normalize_tree_nodes(nodes), expand_only)

    def _fetch_viewer_meta(self, file_id: int) -> None:
        try:
            data = self._api.get_file_info(file_id)
        except Exception:
            return
        self._viewerMetaLoaded.emit(data)

    def _load_gallery(self, folder: str, page: int) -> None:
        self._gallery_request_seq += 1
        request_id = self._gallery_request_seq
        key = self._gallery_cache_key(folder, page)
        cached = self._page_cache.get(key)
        if cached:
            self._page_cache.move_to_end(key)
            self._apply_gallery_state(cached["data"], folder, page)
            self._prefetch_neighbor_pages(folder, page)
            return
        with self._state_lock:
            if key in self._pending_gallery_keys:
                if not self._loading_gallery:
                    self._loading_gallery = True
                    self.loadingGalleryChanged.emit()
                return
            self._pending_gallery_keys.add(key)
        self._loading_gallery = True
        self.loadingGalleryChanged.emit()
        self._set_status("正在加载图库")
        self._run_in_thread(self._fetch_gallery, key, False, request_id)

    def _load_tree_root(self) -> None:
        self._loading_tree = True
        self.loadingTreeChanged.emit()
        self._run_in_thread(self._fetch_tree_root)

    def _load_tree_children(self, path: str, expand_only: bool) -> None:
        with self._state_lock:
            if path in self._pending_tree_paths:
                return
            self._pending_tree_paths.add(path)
        self._loading_tree = True
        self.loadingTreeChanged.emit()
        self._run_in_thread(self._fetch_tree_children, path, expand_only)

    def _prefetch_neighbor_pages(self, folder: str, page: int) -> None:
        for neighbor in (page - 1, page + 1):
            if neighbor < 1 or neighbor > self._total_pages:
                continue
            key = self._gallery_cache_key(folder, neighbor)
            with self._state_lock:
                if key in self._page_cache or key in self._pending_gallery_keys:
                    continue
                self._pending_gallery_keys.add(key)
            self._run_in_thread(self._fetch_gallery, key, True, 0)

        urls: List[str] = []
        for neighbor in (page, page + 1, page - 1):
            key = self._gallery_cache_key(folder, neighbor)
            cached = self._page_cache.get(key)
            if not cached:
                continue
            urls.extend(item["thumb_url_full"] for item in cached["data"]["files"][:48])
        self._thumbnail_cache.set_prefetch_urls(urls)

    def _apply_gallery_state(self, data: Dict[str, Any], folder: str, page: int) -> None:
        self._gallery_items = list(data.get("files", []))
        self._total = int(data.get("total", 0))
        self._total_pages = max(1, int(data.get("total_pages", 1)))
        self._current_folder = folder
        self._current_page = page
        self._loading_gallery = False
        self.galleryItemsChanged.emit()
        self.totalChanged.emit()
        self.totalPagesChanged.emit()
        self.currentFolderChanged.emit()
        self.currentPageChanged.emit()
        self.loadingGalleryChanged.emit()
        self._set_status(f"已加载 {len(self._gallery_items)} 个项目")
        if self._viewer_visible:
            if not self._gallery_items:
                self.closeViewer()
            elif self._viewer_index >= 0:
                self._set_viewer_index(min(self._viewer_index, len(self._gallery_items) - 1))

    def _reset_paging_and_reload(self) -> None:
        self._current_page = 1
        self.currentPageChanged.emit()
        self._load_gallery(self._current_folder, 1)

    def _set_viewer_index(self, index: int) -> None:
        if index < 0 or index >= len(self._gallery_items):
            return
        self._viewer_index = index
        self._current_viewer_file = dict(self._gallery_items[index])
        self._current_viewer_meta = {}
        self.viewerIndexChanged.emit()
        self.currentViewerFileChanged.emit()
        self.currentViewerMetaChanged.emit()
        self._run_in_thread(self._fetch_viewer_meta, self._current_viewer_file["id"])

    def _gallery_cache_key(self, folder: str, page: int) -> tuple:
        return (folder, page, self._per_page, self._sort_by, self._sort_order, self._file_type)

    def _normalize_gallery_files(self, files: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
        normalized = []
        for file in files:
            normalized.append({
                **file,
                **build_media_urls(self._api, file),
            })
        return normalized

    def _normalize_tree_nodes(self, nodes: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
        normalized = []
        for node in nodes:
            data = node.get("data") or {}
            normalized.append({
                "name": data.get("name") or node.get("text", ""),
                "path": data.get("path") or node.get("id", ""),
                "count": data.get("file_count", 0),
                "has_children": bool(node.get("children")),
                "expanded": False,
                "loading_children": False,
                "children_loaded": False,
                "children": [],
            })
        return normalized

    def _flatten_tree(self, nodes: Optional[List[Dict[str, Any]]] = None, depth: int = 0) -> List[Dict[str, Any]]:
        nodes = self._folder_tree if nodes is None else nodes
        flat: List[Dict[str, Any]] = []
        for node in nodes:
            item = dict(node)
            item["depth"] = depth
            flat.append(item)
            if node.get("expanded"):
                flat.extend(self._flatten_tree(node.get("children", []), depth + 1))
        return flat

    def _find_node(self, path: str, nodes: Optional[List[Dict[str, Any]]] = None) -> Optional[Dict[str, Any]]:
        nodes = self._folder_tree if nodes is None else nodes
        target = normalize_folder_path(path)
        for node in nodes:
            if normalize_folder_path(node.get("path", "")) == target:
                return node
            found = self._find_node(path, node.get("children", []))
            if found:
                return found
        return None

    def _ensure_folder_path_expanded(self, path: str) -> None:
        if not path:
            return
        parts = split_folder_segments(path)
        current = ""
        for part in parts:
            current = f"{current}/{part}" if current else part
            node = self._find_node(current)
            if not node:
                break
            node["expanded"] = True
            if node.get("has_children") and not node.get("children_loaded"):
                node["loading_children"] = True
                self._load_tree_children(node["path"], expand_only=True)
        self._emit_tree_changed()

    def _emit_tree_changed(self) -> None:
        self._folder_tree = list(self._folder_tree)
        self.folderTreeChanged.emit()

    def _set_status(self, message: str) -> None:
        if message == self._status_message:
            return
        self._status_message = message
        self.statusMessageChanged.emit()

    def _run_in_thread(self, fn, *args) -> None:
        thread = threading.Thread(target=fn, args=args, daemon=True)
        thread.start()

    def _set_service_state(self, available: bool, error_message: str = "") -> None:
        if available != self._service_available:
            self._service_available = available
            self.serviceAvailableChanged.emit()
        if error_message != self._error_message:
            self._error_message = error_message
            self.errorMessageChanged.emit()

    def _merge_tree_children(self, path: str, children: List[Dict[str, Any]], expand_only: bool) -> None:
        if not path:
            self._folder_tree = children
            self.folderTreeChanged.emit()
            return
        node = self._find_node(path)
        if not node:
            return
        node["children"] = children
        node["children_loaded"] = True
        node["expanded"] = True if expand_only else node.get("expanded", True)
        node["loading_children"] = False
        self._emit_tree_changed()

    @Slot(bool, str)
    def _on_service_check_finished(self, available: bool, error_message: str) -> None:
        self._set_service_state(available, "" if available else error_message)
        if not available:
            self._loading_gallery = False
            self._loading_tree = False
            self.loadingGalleryChanged.emit()
            self.loadingTreeChanged.emit()
            self._set_status("无法连接本地服务")
            return
        self._set_status("本地服务已连接")
        self._load_tree_root()
        self._load_gallery(self._current_folder, self._current_page)

    def _cache_page(self, key: tuple, normalized: Dict[str, Any]) -> None:
        self._page_cache[key] = {"data": normalized}
        self._page_cache.move_to_end(key)
        while len(self._page_cache) > _MAX_PAGE_CACHE:
            self._page_cache.popitem(last=False)

    @Slot(object)
    def _on_gallery_loaded(self, payload: Dict[str, Any]) -> None:
        key = tuple(payload["key"])
        raw_data = payload["data"]
        normalized = {
            **raw_data,
            "files": self._normalize_gallery_files(raw_data.get("files", [])),
        }
        self._cache_page(key, normalized)
        with self._state_lock:
            self._pending_gallery_keys.discard(key)
        expected_key = self._gallery_cache_key(self._current_folder, self._current_page)
        if payload["prefetch_only"]:
            if key == expected_key and self._loading_gallery:
                self._apply_gallery_state(normalized, payload["folder"], payload["page"])
                self._prefetch_neighbor_pages(payload["folder"], payload["page"])
            return
        if payload.get("request_id") != self._gallery_request_seq or key != expected_key:
            return
        self._apply_gallery_state(normalized, payload["folder"], payload["page"])
        self._prefetch_neighbor_pages(payload["folder"], payload["page"])

    @Slot(object)
    def _on_tree_root_loaded(self, nodes: List[Dict[str, Any]]) -> None:
        with self._state_lock:
            self._loading_tree = bool(self._pending_tree_paths)
        self.loadingTreeChanged.emit()
        self._folder_tree = nodes
        self.folderTreeChanged.emit()
        self._ensure_folder_path_expanded(self._current_folder)

    @Slot(str, object, bool)
    def _on_tree_children_loaded(self, path: str, nodes: List[Dict[str, Any]], expand_only: bool) -> None:
        with self._state_lock:
            self._pending_tree_paths.discard(path)
            self._loading_tree = bool(self._pending_tree_paths)
        self.loadingTreeChanged.emit()
        self._merge_tree_children(path, nodes, expand_only)
        if expand_only:
            self._ensure_folder_path_expanded(self._current_folder)

    @Slot(object)
    def _on_viewer_meta_loaded(self, data: Dict[str, Any]) -> None:
        if not self._current_viewer_file or data.get("id") != self._current_viewer_file.get("id"):
            return
        self._current_viewer_meta = data
        self.currentViewerMetaChanged.emit()

    @Slot(str)
    def _on_request_failed(self, message: str) -> None:
        self._loading_gallery = False
        with self._state_lock:
            self._loading_tree = bool(self._pending_tree_paths)
        self.loadingGalleryChanged.emit()
        self.loadingTreeChanged.emit()
        if message != self._error_message:
            self._error_message = message
            self.errorMessageChanged.emit()
        self._set_status(message)


