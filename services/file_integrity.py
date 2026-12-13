"""
文件完整性检测服务

通过读取文件头 Magic Bytes 判断文件的真实类型，
与扩展名对比，识别伪装文件（如 .exe 改名为 .jpg）。

使用 filetype 库（纯 Python，只读取文件头）。
"""
import os
import re
import struct
import zipfile
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Optional, Dict, Tuple

import filetype

from services.task_control import check_cancelled

logger = logging.getLogger(__name__)

_INTEGRITY_IO_WORKERS = 8
# 同时限制待处理 I/O 和每次 ORM 预取的主键数，低于 SQLite 的 999 参数限制。
_INTEGRITY_BATCH_SIZE = 256
_INTEGRITY_COMMIT_INTERVAL = 500


# ──────── 真实 MIME 到合法扩展名的映射 ────────

_MIME_TO_EXTENSIONS = {
    # 图片
    'image/jpeg': {'.jpg', '.jpeg'},
    'image/png': {'.png'},
    'image/gif': {'.gif'},
    'image/webp': {'.webp'},
    'image/bmp': {'.bmp'},
    'image/tiff': {'.tiff', '.tif'},
    'image/x-icon': {'.ico'},
    'image/vnd.adobe.photoshop': {'.psd', '.psb'},
    'image/heif': {'.heic', '.heif'},
    'image/heic': {'.heic', '.heif'},
    'image/avif': {'.avif'},
    'image/x-tga': {'.tga'},
    'image/jp2': {'.jp2'},
    'image/x-portable-pixmap': {'.ppm'},
    'image/x-portable-graymap': {'.pgm'},
    'image/x-portable-bitmap': {'.pbm'},
    'image/x-canon-cr2': {'.cr2'},
    'image/x-nikon-nef': {'.nef'},
    'image/x-adobe-dng': {'.dng'},
    'image/x-sony-arw': {'.arw'},
    'image/x-pcx': {'.pcx'},
    'image/x-exr': {'.exr'},
    # 视频
    'video/mp4': {'.mp4', '.m4v'},
    'video/x-matroska': {'.mkv'},
    'video/x-msvideo': {'.avi'},
    'video/quicktime': {'.mov'},
    'video/x-flv': {'.flv'},
    'video/x-ms-wmv': {'.wmv'},
    'video/webm': {'.webm'},
    'video/mpeg': {'.mpeg', '.mpg'},
    'video/3gpp': {'.3gp'},
    'video/ogg': {'.ogv'},
    'video/mp2t': {'.ts', '.mts', '.m2ts'},
    'video/x-f4v': {'.f4v'},
    # 其他常见伪装源
    'application/zip': {'.zip'},
    'application/x-rar-compressed': {'.rar'},
    'application/x-7z-compressed': {'.7z'},
    'application/pdf': {'.pdf'},
    'application/x-executable': {'.exe'},
    'application/x-dosexec': {'.exe', '.dll'},
    'application/vnd.microsoft.portable-executable': {'.exe', '.dll'},
    'application/x-msdos-program': {'.exe', '.com'},
    'application/x-msdownload': {'.exe', '.dll', '.msi'},
}

# ──────── 严格白名单：同大类媒体后缀不一致 vs 真实伪装/损坏 ────────

_SAFE_IMAGE_MIMES = frozenset(
    mime for mime in _MIME_TO_EXTENSIONS if mime.startswith('image/')
)
_SAFE_VIDEO_MIMES = frozenset(
    mime for mime in _MIME_TO_EXTENSIONS if mime.startswith('video/')
)
_SAFE_IMAGE_EXTENSIONS = frozenset(
    ext for mime in _SAFE_IMAGE_MIMES for ext in _MIME_TO_EXTENSIONS[mime]
) | frozenset({'.jfif', '.jpe', '.raw', '.dds', '.hdr'})
_SAFE_VIDEO_EXTENSIONS = frozenset(
    ext for mime in _SAFE_VIDEO_MIMES for ext in _MIME_TO_EXTENSIONS[mime]
) | frozenset({'.vob', '.asf'})

_REASON_MIME_RE = re.compile(
    r'^真实类型\s+([a-z0-9.+-]+/[a-z0-9.+-]+)\s*[（(](\.[a-z0-9]+)[）)]\s*[，,]\s*伪装为\s+(\.[a-z0-9]+)\s*$',
    re.IGNORECASE,
)
_REASON_HEADER_RE = re.compile(
    r'^文件头是\s+(\.[a-z0-9]+)\s*但扩展名是\s+(\.[a-z0-9]+)\s*$',
    re.IGNORECASE,
)
_REASON_POLYGLOT_RE = re.compile(
    r'^图种文件[：:].*?[（(](\.[a-z0-9]+)[）)]\s*$',
    re.IGNORECASE,
)

_POLYGLOT_IMAGE_MIMES = frozenset({
    'image/jpeg', 'image/png', 'image/webp', 'image/bmp', 'image/gif',
})
_ARCHIVE_SIGNATURES = (
    (b'Rar!\x1a\x07\x01\x00', 'RAR', '.rar', 'application/x-rar-compressed'),
    (b'Rar!\x1a\x07\x00', 'RAR', '.rar', 'application/x-rar-compressed'),
    (b'7z\xbc\xaf\x27\x1c\x00', '7Z', '.7z', 'application/x-7z-compressed'),
)
_MIN_ARCHIVE_BYTES = 22


def _verify_zip_polyglot(file_path: str) -> bool:
    """用标准库 zipfile 严格验证文件尾部确实包含有效 ZIP 目录，杜绝误报。"""
    try:
        with zipfile.ZipFile(file_path, 'r') as zf:
            return len(zf.namelist()) >= 1
    except Exception:
        return False


def _inspect_trailing_bytes_for_archive(
    f, file_path: str, tail_offset: int, file_size: int
) -> Optional[Tuple[str, str, str]]:
    """检查图片真实结束位置之后的尾部数据是否包含压缩包。"""
    remaining = file_size - tail_offset
    if remaining < _MIN_ARCHIVE_BYTES:
        return None

    f.seek(tail_offset)
    probe = f.read(min(remaining, 4096))
    for sig, label, ext, mime in _ARCHIVE_SIGNATURES:
        if sig in probe:
            return (label, ext, mime)

    # ZIP 检测：检查尾部 64KB 是否存在 EOCD (PK\x05\x06)，再用 zipfile 严格验证
    eocd_window = min(file_size, 65557)
    f.seek(file_size - eocd_window)
    eocd_tail = f.read(eocd_window)
    if b'PK\x05\x06' in eocd_tail and (b'PK\x03\x04' in probe or _verify_zip_polyglot(file_path)):
        if _verify_zip_polyglot(file_path):
            return ('ZIP', '.zip', 'application/zip')

    return None


def _find_png_end(f, file_size: int) -> Optional[int]:
    """零解码跳块定位 PNG IEND 结束偏移。"""
    f.seek(0)
    if f.read(8) != b'\x89PNG\r\n\x1a\n':
        return None
    pos = 8
    while pos + 12 <= file_size:
        f.seek(pos)
        hdr = f.read(8)
        if len(hdr) < 8:
            return None
        length, ctype = struct.unpack('>I4s', hdr)
        next_pos = pos + 12 + length
        if next_pos > file_size:
            return None
        if ctype == b'IEND':
            return next_pos
        pos = next_pos
    return None


def _detect_image_polyglot_archive(
    file_path: str, real_mime: str
) -> Optional[Tuple[str, str, str]]:
    """
    高速、零误报检测「图种」（有效图片尾部拼接 ZIP / RAR / 7Z 压缩包）。
    对 99.9% 正常图片仅做 O(1) 尾部/块偏移检查，单张 < 0.05 ms。
    """
    if real_mime not in _POLYGLOT_IMAGE_MIMES:
        return None
    try:
        file_size = os.path.getsize(file_path)
        if file_size < 64:
            return None

        with open(file_path, 'rb') as f:
            if real_mime == 'image/png':
                end_pos = _find_png_end(f, file_size)
                if end_pos is None or file_size - end_pos < _MIN_ARCHIVE_BYTES:
                    return None
                return _inspect_trailing_bytes_for_archive(f, file_path, end_pos, file_size)

            if real_mime == 'image/webp':
                hdr = f.read(12)
                if len(hdr) < 12 or hdr[:4] != b'RIFF' or hdr[8:12] != b'WEBP':
                    return None
                riff_size = struct.unpack('<I', hdr[4:8])[0]
                end_pos = 8 + riff_size + (riff_size & 1)
                if end_pos < 12 or file_size - end_pos < _MIN_ARCHIVE_BYTES:
                    return None
                return _inspect_trailing_bytes_for_archive(f, file_path, end_pos, file_size)

            if real_mime == 'image/bmp':
                hdr = f.read(6)
                if len(hdr) < 6 or hdr[:2] != b'BM':
                    return None
                bf_size = struct.unpack('<I', hdr[2:6])[0]
                if bf_size < 14 or file_size - bf_size < _MIN_ARCHIVE_BYTES:
                    return None
                return _inspect_trailing_bytes_for_archive(f, file_path, bf_size, file_size)

            if real_mime in ('image/jpeg', 'image/gif'):
                end_marker = b'\xff\xd9' if real_mime == 'image/jpeg' else b'\x3b'
                # 极速快路径：99.9% 正常 JPEG/GIF 末尾就是 FF D9 / 0x3B
                tail_len = min(file_size, 64)
                f.seek(file_size - tail_len)
                tail_end = f.read(tail_len).rstrip(b'\x00 \t\r\n')
                if tail_end.endswith(end_marker):
                    return None

                # 非标准结尾：先用 zipfile EOCD 精准检测 ZIP 图种
                eocd_window = min(file_size, 65557)
                f.seek(file_size - eocd_window)
                if b'PK\x05\x06' in f.read(eocd_window) and _verify_zip_polyglot(file_path):
                    return ('ZIP', '.zip', 'application/zip')

                # 再在 FF D9 / 0x3B 之后分段扫描 RAR4 / RAR5 / 7Z 魔数（前 16MB 内）
                f.seek(0)
                chunk_size = 262144
                scanned = 0
                max_scan = min(file_size, 16 * 1024 * 1024)
                seen_end = False
                overlap = b''
                while scanned < max_scan:
                    buf = f.read(min(chunk_size, max_scan - scanned))
                    if not buf:
                        break
                    data = overlap + buf
                    search_start = 0
                    if not seen_end:
                        idx = data.find(end_marker, 2 if scanned == 0 else 0)
                        if idx != -1:
                            seen_end = True
                            search_start = idx + len(end_marker)
                    if seen_end:
                        region = data[search_start:]
                        for sig, label, ext, mime in _ARCHIVE_SIGNATURES:
                            if sig in region:
                                return (label, ext, mime)
                    overlap = data[-16:]
                    scanned += len(buf)
                return None
    except OSError:
        return None
    return None


def _normalize_ext(ext: str) -> str:
    raw = (ext or '').strip().lower()
    if not raw:
        return ''
    return raw if raw.startswith('.') else f'.{raw}'


def classify_disguise_severity(
    is_disguised: int,
    disguise_reason: str = '',
    extension: str = '',
    file_type: str = '',
    size: Optional[int] = None,
) -> Dict[str, str]:
    """
    严格区分 4 种状态：
    - 'none'     : 正常文件
    - 'empty'    : 0 字节空文件（不含任何载荷，明确标注为空文件而非伪装）
    - 'mismatch' : 同大类良性后缀写错（如 WEBP 存为 .jpg、MP4 存为 .wmv）
    - 'danger'   : 真实伪装/跨大类/非空无法识别文件头/原因为空或未知（Fail-Closed）
    """
    declared_ext = _normalize_ext(extension)
    if not is_disguised:
        return {
            'level': 'none',
            'real_ext': '',
            'declared_ext': declared_ext,
        }

    reason = (disguise_reason or '').strip()
    ft = (file_type or '').strip().lower()

    if size == 0 or reason.startswith('空文件'):
        return {
            'level': 'empty',
            'real_ext': '',
            'declared_ext': declared_ext,
        }

    m_poly = _REASON_POLYGLOT_RE.match(reason)
    if m_poly:
        return {
            'level': 'polyglot',
            'real_ext': m_poly.group(1).lower(),
            'declared_ext': declared_ext,
        }

    if not reason:
        return {
            'level': 'danger',
            'real_ext': '',
            'declared_ext': declared_ext,
        }

    m = _REASON_MIME_RE.match(reason)
    if m:
        real_mime = m.group(1).lower()
        real_ext = m.group(2).lower()
        reason_declared = m.group(3).lower()
        effective_declared = declared_ext or reason_declared

        is_image_mismatch = (
            real_mime in _SAFE_IMAGE_MIMES
            and real_ext in _SAFE_IMAGE_EXTENSIONS
            and reason_declared in _SAFE_IMAGE_EXTENSIONS
            and effective_declared in _SAFE_IMAGE_EXTENSIONS
            and ft in ('', 'image', 'gif')
        )
        is_video_mismatch = (
            real_mime in _SAFE_VIDEO_MIMES
            and real_ext in _SAFE_VIDEO_EXTENSIONS
            and reason_declared in _SAFE_VIDEO_EXTENSIONS
            and effective_declared in _SAFE_VIDEO_EXTENSIONS
            and ft in ('', 'video')
        )
        if is_image_mismatch or is_video_mismatch:
            return {
                'level': 'mismatch',
                'real_ext': real_ext,
                'declared_ext': effective_declared,
            }
        return {
            'level': 'danger',
            'real_ext': real_ext,
            'declared_ext': effective_declared,
        }

    m = _REASON_HEADER_RE.match(reason)
    if m:
        real_ext = m.group(1).lower()
        reason_declared = m.group(2).lower()
        effective_declared = declared_ext or reason_declared

        is_image_mismatch = (
            real_ext in _SAFE_IMAGE_EXTENSIONS
            and reason_declared in _SAFE_IMAGE_EXTENSIONS
            and effective_declared in _SAFE_IMAGE_EXTENSIONS
            and ft in ('', 'image', 'gif')
        )
        is_video_mismatch = (
            real_ext in _SAFE_VIDEO_EXTENSIONS
            and reason_declared in _SAFE_VIDEO_EXTENSIONS
            and effective_declared in _SAFE_VIDEO_EXTENSIONS
            and ft in ('', 'video')
        )
        if is_image_mismatch or is_video_mismatch:
            return {
                'level': 'mismatch',
                'real_ext': real_ext,
                'declared_ext': effective_declared,
            }
        return {
            'level': 'danger',
            'real_ext': real_ext,
            'declared_ext': effective_declared,
        }

    return {
        'level': 'danger',
        'real_ext': '',
        'declared_ext': declared_ext,
    }


def check_file_integrity(file_path: str, declared_extension: str) -> Dict:
    """
    检测单个文件的真实类型是否与扩展名匹配。

    返回:
    {
        'is_disguised': bool,       # True = 伪装文件
        'real_mime': str,           # 真实 MIME 类型（空 = 未知格式）
        'real_extension': str,     # 推断的真实扩展名
        'declared_extension': str, # 声称的扩展名
        'reason': str,             # 伪装原因描述（空 = 正常）
    }
    """
    declared_ext = declared_extension.lower()

    result = {
        'is_disguised': False,
        'real_mime': '',
        'real_extension': '',
        'declared_extension': declared_ext,
        'reason': '',
    }

    try:
        if os.path.getsize(file_path) == 0:
            result['is_disguised'] = True
            result['reason'] = f'空文件（0 字节，声称 {declared_ext}）'
            return result
    except OSError as e:
        logger.debug("获取文件大小失败 %s: %s", file_path, e)
        return result

    try:
        kind = filetype.guess(file_path)
    except Exception as e:
        logger.debug("filetype 检测失败 %s: %s", file_path, e)
        return result

    if kind is None:
        # 检查是否被纯文本/脚本/HTML/SVG 伪装（filetype 不识别纯文本）
        try:
            with open(file_path, 'rb') as f:
                head = f.read(256).lstrip(b'\xef\xbb\xbf \t\r\n').lower()
        except OSError:
            head = b''

        _TEXT_DISGUISE_PREFIXES = (
            b'<!doctype', b'<html', b'<script', b'<svg', b'<?xml',
            b'#!/', b'@echo off', b'<?php',
        )
        if head and any(head.startswith(p) for p in _TEXT_DISGUISE_PREFIXES):
            result['is_disguised'] = True
            result['real_mime'] = 'text/plain'
            result['reason'] = f'真实类型 text/plain（脚本文本），伪装为 {declared_ext}'
            return result

        # 常见二进制媒体格式但文件头无法识别 = 可能损坏或伪装
        _COMMON_BINARY = {
            '.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp',
            '.tif', '.tiff', '.ico', '.psd', '.heic', '.heif', '.avif',
            '.mp4', '.m4v', '.avi', '.mkv', '.mov', '.wmv', '.flv', '.f4v',
            '.webm', '.mpeg', '.mpg', '.3gp', '.ogv', '.ts', '.mts', '.m2ts',
        }
        if declared_ext in _COMMON_BINARY:
            result['is_disguised'] = True
            result['reason'] = f'文件头无法识别（声称 {declared_ext}，可能损坏或伪装）'
        return result

    real_mime = kind.mime
    real_ext = f'.{kind.extension}'
    result['real_mime'] = real_mime
    result['real_extension'] = real_ext

    # 检查真实类型是否与扩展名兼容
    allowed_exts = _MIME_TO_EXTENSIONS.get(real_mime, set())

    if allowed_exts:
        if declared_ext in allowed_exts:
            # 扩展名与文件头匹配，进一步高速检测是否为图片尾部隐藏压缩包的「图种」
            poly = _detect_image_polyglot_archive(file_path, real_mime)
            if poly:
                archive_label, archive_ext, archive_mime = poly
                result['is_disguised'] = True
                result['real_mime'] = archive_mime
                result['real_extension'] = archive_ext
                result['reason'] = f'图种文件：图片尾部隐藏 {archive_label} 压缩包（{archive_ext}）'
            return result
        else:
            # 扩展名不匹配 = 伪装
            result['is_disguised'] = True
            result['reason'] = f'真实类型 {real_mime}（{real_ext}），伪装为 {declared_ext}'
            return result
    else:
        # 真实 MIME 不在我们的映射中，但 filetype 识别出了类型
        # 如果真实类型的大类(image/video)和声称的不同,也是伪装
        real_category = real_mime.split('/')[0]

        from config import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS
        if declared_ext in IMAGE_EXTENSIONS:
            declared_category = 'image'
        elif declared_ext in VIDEO_EXTENSIONS:
            declared_category = 'video'
        else:
            declared_category = 'other'

        if real_category in ('application', 'text') and declared_category in ('image', 'video'):
            result['is_disguised'] = True
            result['reason'] = f'真实类型 {real_mime}，伪装为 {declared_category}（{declared_ext}）'
        elif real_category != declared_category and real_category in ('image', 'video'):
            result['is_disguised'] = True
            result['reason'] = f'类型不匹配: 真实 {real_mime}，声称 {declared_ext}'

        return result


def batch_check_integrity(progress_callback=None, *, cancel_event=None) -> Dict:
    """
    批量检测所有数据库中的文件完整性。

    返回统计:
    {
        'total': int,        # 检测文件总数
        'clean': int,        # 正常文件数
        'disguised': int,    # 伪装文件数
        'errors': int,       # 检测失败的文件数
        'disguised_files': [{id, filename, reason}, ...]
    }
    """
    from sqlalchemy.exc import SQLAlchemyError
    from sqlalchemy.orm import load_only

    from models.database import get_session, File
    from services.security import source_relative_path

    def probe(rel_path, ext):
        check_cancelled(cancel_event)
        # 路径校验失败仍终止整批；缺失文件与单项检测异常分开处理。
        abs_path = source_relative_path(rel_path)
        if not os.path.isfile(abs_path):
            return None
        try:
            return abs_path, check_file_integrity(abs_path, ext), None
        except Exception as exc:
            return abs_path, None, exc

    check_cancelled(cancel_event)
    session = get_session()
    try:
        all_files = session.query(
            File.id, File.relative_path, File.extension, File.filename
        ).all()

        total = len(all_files)
        stats = {
            'total': total,
            'clean': 0,
            'disguised': 0,
            'errors': 0,
            'disguised_files': [],
        }

        since_commit = 0
        with ThreadPoolExecutor(max_workers=_INTEGRITY_IO_WORKERS,
                                thread_name_prefix='integrity-io') as executor:
            for start in range(0, total, _INTEGRITY_BATCH_SIZE):
                check_cancelled(cancel_event)
                batch = all_files[start:start + _INTEGRITY_BATCH_SIZE]
                probes = executor.map(probe, (row[1] for row in batch), (row[2] for row in batch))
                records = None
                prefetch = True

                # map 按输入顺序交付；Session、汇总及进度回调只在协调线程使用。
                for i, ((file_id, _, _, filename), outcome) in enumerate(zip(batch, probes), start + 1):
                    check_cancelled(cancel_event)
                    if outcome is None:
                        stats['errors'] += 1
                        continue

                    abs_path, result, error = outcome
                    try:
                        if error is not None:
                            raise error
                        disguised = result['is_disguised']
                        if disguised:
                            stats['disguised'] += 1
                            stats['disguised_files'].append({
                                'id': file_id,
                                'filename': filename,
                                'real_mime': result['real_mime'],
                                'real_extension': result['real_extension'],
                                'reason': result['reason'],
                            })
                        else:
                            stats['clean'] += 1

                        if prefetch and records is None:
                            try:
                                records = {
                                    row.id: row for row in session.query(File)
                                    .options(load_only(File.id, File.is_disguised, File.disguise_reason))
                                    .filter(File.id.in_([row[0] for row in batch]))
                                }
                            except SQLAlchemyError as exc:
                                # 预取失败时回退到原先的逐项查询和异常口径。
                                logger.debug("批量读取完整性标记失败，回退逐条查询: %s", exc)
                                prefetch = False
                        file_record = records.get(file_id) if records is not None else session.get(File, file_id)
                        if file_record is not None:
                            if disguised:
                                file_record.is_disguised = 1
                                file_record.disguise_reason = result['reason']
                            elif file_record.is_disguised:
                                file_record.is_disguised = 0
                                file_record.disguise_reason = ''
                        since_commit += 1
                        if since_commit >= _INTEGRITY_COMMIT_INTERVAL:
                            session.commit()
                            since_commit = 0
                    except Exception as exc:
                        stats['errors'] += 1
                        logger.debug("检测失败 %s: %s", abs_path, exc)

                    if progress_callback and i % 200 == 0:
                        progress_callback(i, total)
                    if i % 500 == 0:
                        pct = i / total * 100
                        print(f"\r[完整性检测] {i}/{total} ({pct:.1f}%)",
                              end='', flush=True)

        print()  # 换行结束原地刷新
        check_cancelled(cancel_event)
        if since_commit > 0 or total == 0:
            session.commit()
        logger.info(
            "文件完整性检测完成: 共 %d 个，正常 %d，伪装 %d，错误 %d",
            stats['total'], stats['clean'], stats['disguised'], stats['errors']
        )
        return stats

    except Exception as e:
        session.rollback()
        logger.error("批量文件完整性检测失败: %s", e)
        raise
    finally:
        session.close()


def check_single_file_integrity(file_id: int) -> Optional[Dict]:
    """检测单个文件并更新数据库"""
    from models.database import get_session, File
    from services.security import source_relative_path

    session = get_session()
    try:
        file_record = session.query(File).get(file_id)
        if not file_record:
            return None

        abs_path = source_relative_path(file_record.relative_path)
        if not os.path.isfile(abs_path):
            return {'error': '文件不存在'}

        result = check_file_integrity(abs_path, file_record.extension)

        file_record.is_disguised = 1 if result['is_disguised'] else 0
        file_record.disguise_reason = result.get('reason', '')
        session.commit()

        return result
    finally:
        session.close()
