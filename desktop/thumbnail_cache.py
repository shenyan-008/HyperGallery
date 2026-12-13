from __future__ import annotations

from typing import Iterable, List

from PySide6.QtCore import QObject, Property, Signal


class ThumbnailCache(QObject):
    """Expose prefetch URLs so QML can warm the same image cache it renders from."""

    prefetchUrlsChanged = Signal()

    def __init__(self, parent: QObject | None = None):
        super().__init__(parent)
        self._prefetch_urls: List[str] = []

    @Property("QVariantList", notify=prefetchUrlsChanged)
    def prefetchUrls(self) -> List[str]:
        return self._prefetch_urls

    def set_prefetch_urls(self, urls: Iterable[str]) -> None:
        normalized = []
        seen = set()
        for url in urls:
            if not url or url in seen:
                continue
            seen.add(url)
            normalized.append(url)
        if normalized == self._prefetch_urls:
            return
        self._prefetch_urls = normalized
        self.prefetchUrlsChanged.emit()
