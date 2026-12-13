# PURPOSE: Metadata-only directory census for scanner troubleshooting and CLI scan --census.
# WHEN: Need extension counts, link directories, and unreadable directory evidence.
# MAINTAIN: Keep independent from DB registration/update code.
# DO NOT: Read image bytes, compute hashes, write DBs, or add supported formats silently.
import os

_REPARSE_POINT = 0x400


def _rel(path, root):
    rel = os.path.relpath(path, root)
    return "." if rel == "." else rel.replace("\\", "/")


def _extension(name):
    ext = os.path.splitext(name)[1].lower()
    return ext if ext else "<none>"


def _has_reparse_attr(entry):
    try:
        st = entry.stat(follow_symlinks=False)
    except OSError:
        return False
    return bool(getattr(st, "st_file_attributes", 0) & _REPARSE_POINT)


def _record_extension(report, ext, supported):
    item = report["extensions"].setdefault(ext, {"count": 0, "supported": bool(supported)})
    item["count"] += 1


def census_source_directory(source_dir=None, follow_links=False, supported_extensions=None):
    if source_dir is None or supported_extensions is None:
        import config
        source_dir = source_dir or config.SOURCE_DIR
        supported_extensions = supported_extensions or config.ALL_SUPPORTED_EXTENSIONS
    root = os.path.abspath(source_dir)
    supported_exts = set(supported_extensions)
    report = {
        "source_dir": root,
        "follow_links": bool(follow_links),
        "total_files": 0,
        "supported_files": 0,
        "unsupported_files": 0,
        "extensions": {},
        "link_dirs_count": 0,
        "link_dirs": [],
        "error_dirs_count": 0,
        "error_dirs": [],
    }
    seen_dirs = set()

    def add_error(path, exc):
        report["error_dirs"].append({
            "relative_path": _rel(path, root),
            "absolute_path": path,
            "error": str(exc),
        })

    def count_file(entry):
        ext = _extension(entry.name)
        supported = ext in supported_exts
        report["total_files"] += 1
        if supported:
            report["supported_files"] += 1
        else:
            report["unsupported_files"] += 1
        _record_extension(report, ext, supported)

    def recurse(path):
        real = os.path.realpath(path)
        if real in seen_dirs:
            return
        seen_dirs.add(real)
        try:
            with os.scandir(path) as it:
                dirs = []
                for entry in it:
                    try:
                        is_linkish = entry.is_symlink() or _has_reparse_attr(entry)
                        if is_linkish:
                            try:
                                target_is_dir = entry.is_dir(follow_symlinks=True)
                            except OSError:
                                target_is_dir = entry.is_dir(follow_symlinks=False)
                            if target_is_dir:
                                report["link_dirs"].append({
                                    "relative_path": _rel(entry.path, root),
                                    "absolute_path": entry.path,
                                    "kind": "symlink" if entry.is_symlink() else "junction",
                                })
                                if follow_links:
                                    dirs.append(entry.path)
                                continue
                        if entry.is_dir(follow_symlinks=False):
                            from services.scanner import _should_skip_directory_name
                            if _should_skip_directory_name(entry.name):
                                continue
                            dirs.append(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            count_file(entry)
                    except OSError as exc:
                        add_error(entry.path, exc)
                for child in dirs:
                    recurse(child)
        except (PermissionError, OSError) as exc:
            add_error(path, exc)

    recurse(root)
    report["link_dirs_count"] = len(report["link_dirs"])
    report["error_dirs_count"] = len(report["error_dirs"])
    return report
