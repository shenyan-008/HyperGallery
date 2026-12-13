"""
文件扫描器（HDD 百万级优化）

扫描策略（按优先级自动选择）：
1. NTFS MFT 直读 (FSCTL_ENUM_USN_DATA) — 百万文件 3-5 秒，需管理员权限
2. os.scandir() 递归 — 比 os.walk() 减少 50% 系统调用
3. os.walk() — 最终降级方案

函数签名和返回值与原版完全一致，上层调用者零改动。
"""
import os
import sys
import time
import struct
import logging
try:
    import ctypes
except ImportError:
    ctypes = None
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, List, Dict, Set

from datetime import datetime

from config import SOURCE_DIR, ALL_SUPPORTED_EXTENSIONS, GIF_EXTENSION, VIDEO_EXTENSIONS, IMAGE_EXTENSIONS
from services.task_control import TaskCancelled, check_cancelled

logger = logging.getLogger(__name__)

# Synology / QNAP / OS internal metadata, thumbnail, recycle, and snapshot folders
# that must never be indexed as user media when mounting native NAS photo shares.
IGNORED_NAS_SYSTEM_DIRS = frozenset({
    "@eadir",
    "#recycle",
    "#snapshot",
    "@synoresource",
    ".@__thumb",
    "$recycle.bin",
    "system volume information",
})


def _should_skip_directory_name(name: str) -> bool:
    if os.environ.get("AISMART_SCAN_INCLUDE_NAS_SYSTEM_DIRS", "").strip() == "1":
        return False
    return str(name or "").strip().lower() in IGNORED_NAS_SYSTEM_DIRS


def _path_has_skipped_directory(rel_path: str) -> bool:
    if os.environ.get("AISMART_SCAN_INCLUDE_NAS_SYSTEM_DIRS", "").strip() == "1":
        return False
    parts = os.path.normpath(rel_path).split(os.sep)
    return any(part.strip().lower() in IGNORED_NAS_SYSTEM_DIRS for part in parts[:-1])


class IncompleteScan(RuntimeError):
    """An enumeration error is not proof that a file was removed."""


def _scan_error(path, exc):
    return IncompleteScan(f"扫描未完成；未据此删除或替换文件记录：{path} ({exc})")


def _sanitize_time(ts: float) -> datetime | None:
    """
    清洗文件时间戳：
    - 未来时间（超过今天 24h 以上）→ None（标记为未知时间）
    - 1970 年以前 → None
    - 异常值 → None
    """
    try:
        dt = datetime.fromtimestamp(ts)
        now = datetime.now()
        if dt.year < 1970:
            return None
        if dt > now:
            from datetime import timedelta
            if (dt - now) > timedelta(hours=24):
                logger.debug("时间戳异常（未来日期 %s），标记为未知时间", dt.isoformat())
                return None
        return dt
    except (OSError, ValueError, OverflowError):
        return None


def classify_file_type(extension: str) -> str:
    """根据扩展名判断文件类型"""
    ext = extension.lower()
    if ext == GIF_EXTENSION:
        return 'gif'
    elif ext in VIDEO_EXTENSIONS:
        return 'video'
    elif ext in IMAGE_EXTENSIONS:
        return 'image'
    return 'unknown'


# ──────── 策略 1: NTFS MFT 直读 ────────

def _is_admin() -> bool:
    """检查当前进程是否有管理员权限"""
    try:
        _ctypes = ctypes
        if _ctypes is None:
            import ctypes as _ctypes
        return _ctypes.windll.shell32.IsUserAnAdmin() != 0
    except Exception:
        return False


def _scan_via_mft(source_dir: str, *, cancel_event=None) -> List[Dict] | None:
    """
    通过 NTFS MFT (FSCTL_ENUM_USN_DATA) 直接枚举卷上所有文件。
    百万文件 3-5 秒，比 os.walk 快 500 倍。

    原理：MFT 是 NTFS 的文件索引表，所有文件元数据集中存储。
    直接顺序读取 MFT，不需要递归遍历目录树。

    需要管理员权限。不可用时返回 None，由调用者降级。
    """
    if sys.platform != 'win32':
        return None

    if not _is_admin():
        logger.debug("MFT 直读需要管理员权限，跳过")
        return None

    try:
        import win32file
        import win32con
        import winioctlcon
    except ImportError:
        logger.debug("pywin32 不可用，跳过 MFT 直读")
        return None

    source_dir = os.path.abspath(source_dir)
    drive = os.path.splitdrive(source_dir)[0]  # 'G:'
    if not drive:
        return None

    volume_path = f'\\\\.\\{drive}'

    try:
        handle = win32file.CreateFile(
            volume_path,
            win32con.GENERIC_READ,
            win32con.FILE_SHARE_READ | win32con.FILE_SHARE_WRITE | win32con.FILE_SHARE_DELETE,
            None,
            win32con.OPEN_EXISTING,
            0, None
        )
    except Exception as e:
        logger.debug("无法打开卷 %s: %s", volume_path, e)
        return None

    try:
        # 阶段 1: 枚举 MFT，收集所有文件的 (FileReferenceNumber, ParentFRN, FileName, IsDir)
        # FSCTL_ENUM_USN_DATA 输入: (StartFileReferenceNumber, LowUsn, HighUsn)
        # 我们设置 LowUsn=0, HighUsn=0x7FFFFFFFFFFFFFFF 枚举全部
        frn_to_name = {}      # FRN -> filename
        frn_to_parent = {}    # FRN -> parent FRN
        frn_is_dir = set()    # 是目录的 FRN 集合
        file_entries = []     # (FRN, filename, ext) 所有匹配的文件

        SIZEOF_ULONGLONG = 8
        BUF_SIZE = 65536

        # MFT_ENUM_DATA_V0: StartFileReferenceNumber(8) + LowUsn(8) + HighUsn(8)
        med = struct.pack('<QqQ', 0, 0, 0x7FFFFFFFFFFFFFFF)

        logger.info("开始 MFT 直读: %s ...", drive)

        while True:
            check_cancelled(cancel_event)
            try:
                buf = win32file.DeviceIoControl(
                    handle,
                    winioctlcon.FSCTL_ENUM_USN_DATA,
                    med, BUF_SIZE
                )
            except Exception as exc:
                # FSCTL_ENUM_USN_DATA uses ERROR_HANDLE_EOF at normal exhaustion.
                if getattr(exc, 'winerror', None) == 38:
                    break
                raise

            if len(buf) == SIZEOF_ULONGLONG:
                break
            if len(buf) < SIZEOF_ULONGLONG:
                raise ValueError('short MFT batch')

            # 前 8 字节是下一次的 StartFileReferenceNumber
            next_frn = struct.unpack('<Q', buf[:SIZEOF_ULONGLONG])[0]
            if next_frn <= struct.unpack_from('<Q', med)[0]:
                raise ValueError('non-advancing MFT cursor')

            # 解析 USN_RECORD_V2 记录
            offset = SIZEOF_ULONGLONG
            while offset < len(buf):
                if offset + 60 > len(buf):
                    raise ValueError('short USN record')
                record_len, major = struct.unpack_from('<IH', buf, offset)
                if major != 2 or record_len < 60 or offset + record_len > len(buf):
                    raise ValueError('malformed or unsupported USN record')

                # USN_RECORD_V2 结构:
                # 0:  RecordLength (4)
                # 4:  MajorVersion (2)
                # 6:  MinorVersion (2)
                # 8:  FileReferenceNumber (8)
                # 16: ParentFileReferenceNumber (8)
                # 24: Usn (8)
                # 32: TimeStamp (8)
                # 40: Reason (4)
                # 44: SourceInfo (4)
                # 48: SecurityId (4)
                # 52: FileAttributes (4)
                # 56: FileNameLength (2)
                # 58: FileNameOffset (2)
                # 60: FileName (variable, UTF-16LE)

                frn = struct.unpack('<Q', buf[offset + 8:offset + 16])[0]
                parent_frn = struct.unpack('<Q', buf[offset + 16:offset + 24])[0]
                file_attr = struct.unpack('<I', buf[offset + 52:offset + 56])[0]
                name_len = struct.unpack('<H', buf[offset + 56:offset + 58])[0]
                name_offset = struct.unpack('<H', buf[offset + 58:offset + 60])[0]

                name_start = offset + name_offset
                name_end = name_start + name_len

                if name_offset < 60 or not name_len or name_len % 2 or name_end > offset + record_len:
                    raise ValueError('invalid USN filename')
                filename = buf[name_start:name_end].decode('utf-16-le')
                is_dir = bool(file_attr & 0x10)
                frn_to_name[frn] = filename
                frn_to_parent[frn] = parent_frn
                if is_dir:
                    frn_is_dir.add(frn)
                else:
                    ext = os.path.splitext(filename)[1].lower()
                    if ext in ALL_SUPPORTED_EXTENSIONS:
                        file_entries.append((frn, filename, ext))

                offset += record_len

            # 设置下一轮的 StartFileReferenceNumber
            med = struct.pack('<QqQ', next_frn, 0, 0x7FFFFFFFFFFFFFFF)

        logger.info("MFT 枚举完成: 共 %d 个文件记录, %d 个匹配扩展名",
                     len(frn_to_name), len(file_entries))

        # 阶段 2: 通过 ParentFRN 链解析唯一父目录，排序后按目录顺序 scandir（消除百万级随机 os.stat 寻道）
        source_abs = os.path.normpath(os.path.abspath(source_dir))
        source_nc = os.path.normcase(source_abs)
        source_prefix = source_nc if source_nc.endswith(os.sep) else (source_nc + os.sep)
        drive_prefix = drive + '\\'

        # 路径缓存（避免重复遍历 FRN 链）
        path_cache = {}

        def build_path(frn):
            """从 FRN 向上遍历 parent 链，构建完整路径"""
            if frn in path_cache:
                return path_cache[frn]

            chain = []
            current = frn
            seen = set()

            while True:
                if (current & ((1 << 48) - 1)) == 5:  # NTFS root record
                    root = drive_prefix
                    break
                if current in path_cache:
                    root = path_cache[current]
                    break
                if current in seen or current not in frn_is_dir:
                    raise ValueError('incomplete MFT parent chain')
                seen.add(current)
                chain.append(frn_to_name[current])
                current = frn_to_parent[current]
            full = os.path.join(root, *reversed(chain))
            path_cache[frn] = full
            return full

        valid_dir_cache: Dict[str, bool] = {'': True, '.': True}

        def _dir_rel_allowed(rel_dir: str) -> bool:
            norm_rel = os.path.normpath(rel_dir)
            if norm_rel in valid_dir_cache:
                return valid_dir_cache[norm_rel]
            if _path_has_skipped_directory(os.path.join(norm_rel, '_probe_')):
                valid_dir_cache[norm_rel] = False
                return False
            parts = norm_rel.split(os.sep)
            acc = ''
            for part in parts:
                if not part or part == '.':
                    continue
                if _should_skip_directory_name(part):
                    valid_dir_cache[norm_rel] = False
                    return False
                acc = part if not acc else os.path.join(acc, part)
                if acc in valid_dir_cache:
                    if not valid_dir_cache[acc]:
                        valid_dir_cache[norm_rel] = False
                        return False
                    continue
                abs_cur = os.path.join(source_abs, acc)
                if os.path.islink(abs_cur):
                    valid_dir_cache[acc] = False
                    valid_dir_cache[norm_rel] = False
                    return False
                valid_dir_cache[acc] = True
            valid_dir_cache[norm_rel] = True
            return True

        unique_parent_frns = []
        seen_parent_frns = set()
        for frn, _filename, _ext in file_entries:
            pfrn = frn_to_parent[frn]
            if pfrn not in seen_parent_frns:
                seen_parent_frns.add(pfrn)
                unique_parent_frns.append(pfrn)

        dir_by_normcase: Dict[str, str] = {}
        if os.path.isdir(source_dir) and not os.path.islink(source_abs):
            dir_by_normcase[source_nc] = source_dir

        for pfrn in unique_parent_frns:
            check_cancelled(cancel_event)
            parent_abs = os.path.normpath(build_path(pfrn))
            parent_nc = os.path.normcase(parent_abs)
            if parent_nc != source_nc and not parent_nc.startswith(source_prefix):
                continue
            rel_dir = os.path.relpath(parent_abs, source_abs)
            if rel_dir in ('', '.'):
                target_dir = source_dir
            else:
                if not _dir_rel_allowed(rel_dir):
                    continue
                target_dir = os.path.join(source_dir, rel_dir)
            dir_by_normcase.setdefault(os.path.normcase(os.path.normpath(target_dir)), target_dir)

        sorted_dirs = [dir_by_normcase[k] for k in sorted(dir_by_normcase.keys())]

        files = []

        def emit_mft_row(row: Dict) -> None:
            files.append(row)
            scan_count = len(files)
            if scan_count % 50000 == 0:
                print(f"\r[扫描] MFT 目录顺序读取: {scan_count} 个文件...", end='', flush=True)

        for dir_path in sorted_dirs:
            check_cancelled(cancel_event)
            _scan_one_directory(dir_path, source_dir, emit_mft_row, cancel_event=cancel_event)

        print()  # 换行结束原地刷新
        logger.info("MFT 扫描完成: %s 下共 %d 个支持的文件（%d 个目录）", source_dir, len(files), len(sorted_dirs))
        return files

    except TaskCancelled:
        raise
    except Exception as e:
        logger.warning("MFT 直读失败: %s，将降级到 scandir", e)
        return None
    finally:
        try:
            handle.Close()
        except Exception:
            pass


# ──────── 策略 2: os.scandir() 递归（比 os.walk 少 50% 系统调用）────────

_MAX_SCANDIR_WORKERS = 16


def _scandir_worker_count() -> int:
    # 默认保持 HDD/未知磁盘的串行访问；只对显式配置启用并行。
    raw = os.environ.get('AISMART_SCAN_WORKERS')
    if not raw:
        return 1
    try:
        return max(1, min(_MAX_SCANDIR_WORKERS, int(raw)))
    except ValueError:
        logger.warning("AISMART_SCAN_WORKERS=%r 无效，使用串行扫描", raw)
        return 1


def _scan_one_directory(dir_path: str, source_dir: str, emit: Callable[[Dict], None],
                        *, cancel_event=None) -> List[str]:
    """List one directory without following symlinks or hiding I/O errors."""
    children = []
    try:
        check_cancelled(cancel_event)
        with os.scandir(dir_path) as entries:
            for entry in entries:
                check_cancelled(cancel_event)
                try:
                    if entry.is_dir(follow_symlinks=False):
                        if _should_skip_directory_name(entry.name):
                            continue
                        children.append(entry.path)
                        continue
                    ext = os.path.splitext(entry.name)[1].lower()
                    if ext not in ALL_SUPPORTED_EXTENSIONS or not entry.is_file(follow_symlinks=False):
                        continue
                    file_type = classify_file_type(ext)
                    if file_type == 'unknown':
                        continue
                    st = entry.stat(follow_symlinks=False)
                except OSError as exc:
                    raise _scan_error(entry.path, exc) from exc
                emit({
                    'absolute_path': entry.path,
                    'relative_path': os.path.relpath(entry.path, source_dir),
                    'filename': entry.name, 'extension': ext, 'file_type': file_type,
                    'size': st.st_size, 'created_time': _sanitize_time(st.st_ctime),
                    'modified_time': _sanitize_time(st.st_mtime),
                })
    except OSError as exc:
        raise _scan_error(dir_path, exc) from exc
    children.sort(key=os.path.normcase)
    return children


def _collect_scandir_directory(dir_path: str, source_dir: str, *, cancel_event=None) -> tuple[List[Dict], List[str]]:
    files = []
    options = {'cancel_event': cancel_event} if cancel_event is not None else {}
    children = _scan_one_directory(dir_path, source_dir, files.append, **options)
    return files, children


def _scan_scandir_parallel(source_dir: str, workers: int, emit: Callable[[Dict], None],
                           *, cancel_event=None) -> None:
    options = {'cancel_event': cancel_event} if cancel_event is not None else {}
    pending = [source_dir]
    prefetched = {}
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix='gallery-scan') as pool:
        while pending:
            check_cancelled(cancel_event)
            directory = pending.pop()
            future = prefetched.pop(directory, None)
            if future is None:
                future = pool.submit(_collect_scandir_directory, directory, source_dir, **options)

            # 给当前目录保留一个槽位，最多预取 workers - 1 个待处理目录。
            # 仅协调线程提交和合并结果；合并仍按原本的深度优先顺序。
            for offset in range(1, min(len(pending), workers - 1) + 1):
                if len(prefetched) == workers - 1:
                    break
                candidate = pending[-offset]
                if candidate not in prefetched:
                    prefetched[candidate] = pool.submit(_collect_scandir_directory, candidate, source_dir, **options)

            rows, children = future.result()
            for row in rows:
                emit(row)
            pending.extend(reversed(children))


def _scan_via_scandir(source_dir: str, *, cancel_event=None) -> List[Dict]:
    """扫描元数据。AISMART_SCAN_WORKERS=1（默认）串行，2–16 为显式并行。"""
    files = []

    def emit(row):
        files.append(row)
        scan_count = len(files)
        if scan_count % 50000 == 0:
            print(f"\r[扫描] 已扫描 {scan_count} 个文件...", end='', flush=True)

    options = {'cancel_event': cancel_event} if cancel_event is not None else {}
    workers = _scandir_worker_count()
    if workers == 1:
        pending = [source_dir]
        while pending:
            children = _scan_one_directory(pending.pop(), source_dir, emit, **options)
            pending.extend(reversed(children))
    else:
        _scan_scandir_parallel(source_dir, workers, emit, **options)

    print()  # 换行结束原地刷新
    logger.info("scandir 扫描完成: 共 %d 个支持的文件", len(files))
    return files


# ──────── 策略 3: os.walk() 兜底 ────────

def _scan_via_walk(source_dir: str, *, cancel_event=None) -> List[Dict]:
    """原始 os.walk() 兜底方案"""

    files = []
    scan_count = 0

    def on_error(exc):
        raise _scan_error(exc.filename or source_dir, exc) from exc

    for root, _dirs, filenames in os.walk(source_dir, onerror=on_error, followlinks=False):
        check_cancelled(cancel_event)
        _dirs[:] = [d for d in _dirs if not _should_skip_directory_name(d)]
        for fname in filenames:
            check_cancelled(cancel_event)
            ext = os.path.splitext(fname)[1].lower()
            if ext not in ALL_SUPPORTED_EXTENSIONS:
                continue

            abs_path = os.path.join(root, fname)
            rel_path = os.path.relpath(abs_path, source_dir)
            file_type = classify_file_type(ext)

            if file_type == 'unknown':
                continue

            try:
                st = os.stat(abs_path, follow_symlinks=False)
                if os.path.islink(abs_path):
                    continue
                size = st.st_size
                created_time = _sanitize_time(st.st_ctime)
                modified_time = _sanitize_time(st.st_mtime)
            except OSError as exc:
                raise _scan_error(abs_path, exc) from exc

            files.append({
                'absolute_path': abs_path,
                'relative_path': rel_path,
                'filename': fname,
                'extension': ext,
                'file_type': file_type,
                'size': size,
                'created_time': created_time,
                'modified_time': modified_time,
            })

            scan_count += 1
            if scan_count % 50000 == 0:
                print(f"\r[扫描] 已扫描 {scan_count} 个文件...", end='', flush=True)

    print()  # 换行结束原地刷新
    logger.info("walk 扫描完成: 共 %d 个支持的文件", len(files))
    return files


# ──────── 统一入口（自动选择最快策略）────────

def scan_source_directory(source_dir: str = None, *, cancel_event=None) -> List[Dict]:
    """
    递归扫描源目录，收集所有支持的图片/GIF/视频文件。

    自动选择最快的扫描策略：
    1. NTFS MFT 直读（需管理员权限）→ 百万文件 3-5 秒
    2. os.scandir() 递归 → 比 os.walk 快约 50%
    3. os.walk() 兜底

    返回: [{
        'absolute_path': str,
        'relative_path': str,
        'filename': str,
        'extension': str,
        'file_type': str
    }, ...]
    """
    if source_dir is None:
        source_dir = SOURCE_DIR

    check_cancelled(cancel_event)
    if not os.path.isdir(source_dir):
        raise _scan_error(source_dir, '源目录不存在或无法访问')
    options = {'cancel_event': cancel_event} if cancel_event is not None else {}

    # 策略 1: MFT 直读（Windows + 管理员权限 + NTFS）
    if sys.platform == 'win32' and os.environ.get('AISMART_SCAN_DISABLE_MFT') != '1':
        result = _scan_via_mft(source_dir, **options)
        if result is not None:
            return result
        logger.info("MFT 不可用，降级到 scandir")

    # 策略 2: scandir 递归
    try:
        return _scan_via_scandir(source_dir, **options)
    except (IncompleteScan, TaskCancelled):
        raise
    except Exception as e:
        logger.warning("scandir 失败: %s，降级到 walk", e)

    # 策略 3: walk 兜底
    return _scan_via_walk(source_dir, **options)


def confirm_missing_paths(relative_paths, *, cancel_event=None):
    """Recheck deletion candidates, including changing mounts or scan strategies."""
    root = os.path.abspath(SOURCE_DIR)
    if not os.path.isdir(root):
        raise _scan_error(root, '源目录在枚举后不可访问')
    for rel in sorted(relative_paths):
        check_cancelled(cancel_event)
        path = os.path.abspath(os.path.join(root, rel))
        if os.path.commonpath((root, path)) != root or path == root:
            raise _scan_error(path, '登记路径不在源目录内')
        try:
            os.lstat(path)
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise _scan_error(path, exc) from exc
        raise _scan_error(path, '登记路径仍存在，但未被扫描枚举')


def get_existing_files_set(source_dir: str = None) -> set:
    """获取源目录中所有支持文件的绝对路径集合，用于增量检测"""
    if source_dir is None:
        source_dir = SOURCE_DIR

    # 复用 scan_source_directory（已自动选择最快策略）
    file_list = scan_source_directory(source_dir)
    return {f['absolute_path'] for f in file_list}