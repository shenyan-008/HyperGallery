# PURPOSE: Lock task 7 — main-page left/right sidebar drag-resize (handles, CSS
# variable clamping, localStorage persistence, narrow-screen protection) so it
# cannot silently regress.
# WHEN: templates/index.html main layout, static/css/main.css / mobile.css panel
# rules, or static/js/mobile.js DesktopPanels change.
# MAINTAIN: Source-contract assertions on handle presence, clamp bounds, CSS
# variable mechanism, and the narrow-screen !important guards.
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def _read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def test_index_has_resize_handles():
    html = _read("templates/index.html")
    assert 'id="sidebar-resize-handle"' in html
    assert 'id="timeline-resize-handle"' in html
    assert html.count('class="panel-resize-handle"') == 2
    left_handle = html.split('id="sidebar-resize-handle"', 1)[1].split('</div>', 1)[0]
    right_handle = html.split('id="timeline-resize-handle"', 1)[1].split('</div>', 1)[0]
    assert 'id="desktop-sidebar-toggle"' in left_handle
    assert 'id="desktop-timeline-toggle"' in right_handle
    assert html.count('type="button" title="收起/展开') == 2
    # i18n 复用现成的拖拽提示 key
    assert 'data-i18n-title="viewer.resize_width"' in html


def test_main_css_decouples_min_width_and_styles_handles():
    css = _read("static/css/main.css")
    # min-width 与 width 解耦（原来 min==width 等于写死，拖不动）
    assert "min-width: 160px" in css and "max-width: 600px" in css   # #sidebar
    assert "min-width: 120px" in css and "max-width: 400px" in css   # #timeline-panel
    assert css.count("min-width: var(--sidebar-width)") == 0
    assert css.count("min-width: var(--timeline-width)") == 0
    # 手柄样式 + 拖拽期间禁过渡
    assert ".panel-resize-handle {" in css
    assert "cursor: col-resize" in css
    assert "body.panel-resizing #sidebar," in css
    assert "transition: none !important" in css
    # 收起时两侧仍保留 5px 轨道，按钮绝对定位不参与 flex 占位
    assert "flex: 0 0 5px" in css
    assert "position: relative" in css
    assert "position: absolute" in css
    assert "overflow: visible" in css
    assert "#sidebar.desktop-collapsed + .panel-resize-handle {" not in css
    assert ".panel-resize-handle::before" in css
    assert "left: 100%" in css and "right: 100%" in css
    assert "#gallery-container" in css
    assert "padding: var(--spacing-md) 0" in css
    assert ".desktop-panel-toggle-left" in css and ".desktop-panel-toggle-right" in css
    assert ".panel-resize-handle.panel-collapsed" in css
    assert "@media (min-width: 1025px)" in css
    desktop = css.split("@media (min-width: 1025px)", 1)[1].split("}", 1)[0]
    assert "width: 26px" in desktop and "height: 44px" in desktop
    assert "font-size: 15px" in desktop
    assert "opacity: 0.5" not in desktop
    assert "background: var(--accent) !important" not in desktop
    assert "border: 2px solid var(--accent-hover) !important" not in desktop


def test_mobile_css_narrow_screen_guards():
    css = _read("static/css/mobile.css")
    # 两个断点的变量声明必须 !important：压过拖拽写入 documentElement 的 inline 变量，
    # 否则拖宽过的宽度带进窄屏破坏布局（自审查抓出的优先级坑）
    assert "--sidebar-width: 200px !important" in css   # ≤1024px
    assert "--timeline-width: 140px !important" in css
    assert "--sidebar-width: 280px !important" in css   # ≤768px
    assert "--timeline-width: 220px !important" in css
    # 平板保留按钮宿主，手机隐藏桌面轨道
    assert ".panel-resize-handle" in css
    assert "display: block !important" in css
    assert "width: 16px" in css
    assert "display: none !important" in css


def test_desktop_panels_resize_logic():
    js = _read("static/js/mobile.js")
    # 拖拽：CSS 变量机制 + clamp + 持久化 + 触发重排
    assert "_startResize(e, which)" in js
    assert "if (window.innerWidth <= 1024) return;" in js
    assert "closest?.('.desktop-panel-toggle')" in js
    assert "document.documentElement.style.setProperty(cssVar, w + 'px')" in js
    assert "Math.max(min, Math.min(max, startWidth + dx))" in js
    assert "panel.classList.remove('desktop-collapsed')" in js
    assert "Number.isFinite(remembered)" in js
    assert "localStorage.setItem(isSidebar ? 'sidebar_width' : 'timeline_width'" in js
    assert "_triggerRelayout()" in js
    # 边界常量与 CSS 一致
    assert "_sidebarMin: 160, _sidebarMax: 600" in js
    assert "_timelineMin: 120, _timelineMax: 400" in js
    # 恢复 + 窄屏保护（inline 变量优先级高于媒体查询，必须清除）
    assert "_applyStoredWidths" in js
    assert "_watchNarrowScreens" in js
    assert "removeProperty('--sidebar-width')" in js
    assert "matchMedia('(max-width: 1024px)')" in js
    # 拖拽方向：左手柄右拖变宽、右手柄左拖变宽
    assert "isSidebar ? (ev.clientX - startX) : (startX - ev.clientX)" in js
    # 无偏好首次默认收起；显式 0 才展开
    assert "const sidebarCollapsed = sidebarState !== '0';" in js
    assert "const timelineCollapsed = timelineState !== '0';" in js
    assert "_syncHandleState" in js
    assert "panel-collapsed" in js


def test_gallery_has_no_desktop_horizontal_gutter():
    gallery_css = _read("static/css/gallery.css")
    gallery_js = _read("static/js/gallery.js")
    assert "padding: var(--spacing-sm) 0" in gallery_css
    assert ".layout-justified" in gallery_css
    justified = gallery_css.split(".layout-justified", 1)[1].split("}", 1)[0]
    assert "padding: 0" in justified
    assert "_galleryContentWidth()" in gallery_js
    assert "container.clientWidth - 16" not in gallery_js


def test_index_bumps_panel_asset_cache_versions():
    html = _read("templates/index.html")
    assert '/static/css/main.css?v=18' in html
    assert '/static/css/mobile.css?v=7' in html
    assert '/static/js/mobile.js?v=6' in html
    assert '/static/css/gallery.css?v=8' in html
    assert '/static/js/gallery.js?v=10' in html


def test_mobile_js_syntax_is_valid():
    node = shutil.which("node")
    if not node:
        return
    result = subprocess.run(
        [node, "--check", str(ROOT / "static" / "js" / "mobile.js")],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
