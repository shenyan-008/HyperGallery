# PURPOSE: Lock task 5 (locate must open the file's REAL folder, not the thumbnail
# sort position, and expand the left file tree to it) so it cannot silently regress.
# WHEN: viewer.js locateInGallery, sidebar.js file tree, or app.js URL restore changes.
# MAINTAIN: Source-contract assertions on the three integration points.
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def test_viewer_locates_real_folder_not_view_position():
    """定位必须用文件真实目录（_getFolder），不得用当前视图 App.state.currentFolder。"""
    src = _read("static/js/viewer.js")
    # 新语义：真实目录 + 反斜杠归一化 + 根目录回退全部文件视图
    assert "_getFolder(this.currentFile.relative_path" in src
    assert "realFolder.replace(/\\//g, '\\\\')" in src
    assert "if (realFolder === '/' || realFolder === '\\\\') realFolder = ''" in src
    # 禁止回退：定位参数不得再继承当前视图过滤（旧实现的核心错误）
    locate_fn = src.split("async locateInGallery()", 1)[1].split("},", 1)[0]
    assert "App.state.currentFolder" not in locate_fn
    assert "selectedTimeline" not in locate_fn


def test_sidebar_expand_to_path_exists():
    """expandToPath：逐级展开 + 末级选中 + 数据滞后静默降级。"""
    src = _read("static/js/sidebar.js")
    assert "async expandToPath(targetPath)" in src
    assert src.count("expandToPath") >= 1
    # 归一化反斜杠；逐级匹配；找不到就停在已展开最深处
    assert "replace(/\\//g, '\\\\')" in src
    assert "dataset.path === currentPath" in src
    assert "停在已展开最深处" in src or "break; // 树数据滞后" in src
    # 末级选中高亮 + 滚动可见
    assert "header.classList.add('active')" in src
    assert "scrollIntoView" in src


def test_app_url_restore_expands_tree():
    """URL 带 folder 参数时左树必须同步展开（定位新窗口的联动入口）。"""
    src = _read("static/js/app.js")
    assert "Sidebar.expandToPath(this.state.currentFolder)" in src


def test_locate_api_accepts_folder_param():
    """后端 locate 路由保持 folder 参数语义（文件夹视图内定位页码）。"""
    src = _read("routes/gallery.py")
    assert '"/gallery/locate/{file_id}"' in src
    assert "folder" in src.split('"/gallery/locate/{file_id}"', 1)[1].split("@", 1)[0]
