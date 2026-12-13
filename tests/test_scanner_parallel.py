"""Exercise directory enumeration without loading a Gallery profile or database."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime
import importlib.util
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Barrier, Lock, get_ident
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SCANNER = Path(__file__).resolve().parents[1] / 'services' / 'scanner.py'
WORKER_ENV = 'AISMART_SCAN_WORKERS'


def load_scanner(root):
    config = SimpleNamespace(
        SOURCE_DIR=str(root),
        IMAGE_EXTENSIONS={'.jpg', '.jpeg', '.png', '.gif'},
        GIF_EXTENSION='.gif',
        VIDEO_EXTENSIONS={'.mp4'},
        ALL_SUPPORTED_EXTENSIONS={'.jpg', '.jpeg', '.png', '.gif', '.mp4', '.unknown'},
    )
    spec = importlib.util.spec_from_file_location('isolated_gallery_scanner', SCANNER)
    scanner = importlib.util.module_from_spec(spec)
    # Real config may probe disks and update disk_type_cache on import.
    with patch.dict(sys.modules, {'config': config}):
        spec.loader.exec_module(scanner)
    scanner.sys = SimpleNamespace(platform='test')  # Never call the real Windows MFT path.
    return scanner


class ScannerParallelTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory(prefix='gallery-scanner-test-')))
        self.scanner = load_scanner(self.root)
        self.enterContext(patch.dict(os.environ))
        os.environ.pop('AISMART_SCAN_DISABLE_MFT', None)

    def add_file(self, relative, contents=b'synthetic'):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
        return path

    def scan(self, workers):
        with patch.dict(os.environ, {WORKER_ENV: str(workers)}):
            return self.scanner.scan_source_directory()

    def test_opt_in_is_capped_and_serial_default_never_builds_a_pool(self):
        for value, expected in ((None, 1), ('', 1), ('invalid', 1), ('-2', 1),
                                ('0', 1), ('1', 1), (' 4 ', 4), ('999', 16)):
            with self.subTest(value=value), patch.dict(os.environ):
                if value is None:
                    os.environ.pop(WORKER_ENV, None)
                else:
                    os.environ[WORKER_ENV] = value
                self.assertEqual(self.scanner._scandir_worker_count(), expected)
        with patch.dict(os.environ), patch.object(self.scanner, 'ThreadPoolExecutor') as pool:
            os.environ.pop(WORKER_ENV, None)
            self.add_file('child/photo.JPG')
            self.assertEqual(len(self.scanner.scan_source_directory()), 1)
            pool.assert_not_called()

    def test_parallel_and_serial_return_the_same_ordered_metadata(self):
        types = {
            'root.JPEG': 'image', '照片/loop.GiF': 'gif',
            '照片/nested/future.PNG': 'image', 'other/movie.Mp4': 'video',
        }
        expected = {}
        for index, (relative, file_type) in enumerate(types.items(), start=1):
            data = b'x' * index
            path = self.add_file(relative, data)
            future = path.stem == 'future'
            stamp = time.time() + 3 * 86400 if future else 1_600_000_000 + index
            os.utime(path, (stamp, stamp))
            stat = path.stat()
            rel = str(path.relative_to(self.root))
            expected[rel] = {
                'absolute_path': str(path), 'relative_path': rel, 'filename': path.name,
                'extension': path.suffix.lower(), 'file_type': file_type, 'size': len(data),
                'created_time': datetime.fromtimestamp(stat.st_ctime),
                'modified_time': None if future else datetime.fromtimestamp(stat.st_mtime),
            }
        self.add_file('other/ignored.txt')
        self.add_file('other/ignored.unknown')
        (self.root / 'empty').mkdir()

        serial = self.scan(1)
        self.assertEqual(len(serial), len(expected))
        self.assertEqual({row['relative_path']: row for row in serial}, expected)
        self.assertEqual(serial[0]['relative_path'], 'root.JPEG')
        keys = [row['relative_path'] for row in serial]
        self.assertEqual(keys.index(os.path.join('照片', 'nested', 'future.PNG')),
                         keys.index(os.path.join('照片', 'loop.GiF')) + 1)
        self.assertEqual(self.scan(2), serial)
        self.assertEqual(self.scan(4), serial)

    def test_directory_workers_overlap_without_queueing_the_full_frontier(self):
        for index in range(24):
            self.add_file(f'folder-{index:02}/file.jpg')
        serial = self.scan(1)
        real_scandir = os.scandir
        barrier = Barrier(2, timeout=5)
        lock = Lock()
        child_threads = []
        submitted = []
        outstanding = peak = 0

        @contextmanager
        def gated_scandir(path):
            if Path(path) != self.root:
                with lock:
                    child_threads.append(get_ident())
                    rendezvous = len(child_threads) <= 2
                if rendezvous:
                    barrier.wait()
            with real_scandir(path) as entries:
                yield entries

        class TrackingExecutor(ThreadPoolExecutor):
            def submit(self, fn, path, *args):
                nonlocal outstanding, peak
                submitted.append(path)
                outstanding += 1
                peak = max(peak, outstanding)
                future = super().submit(fn, path, *args)
                result = future.result

                def consume():
                    nonlocal outstanding
                    try:
                        return result()
                    finally:
                        outstanding -= 1

                future.result = consume
                return future

        with patch.object(self.scanner, 'ThreadPoolExecutor', TrackingExecutor), \
                patch.object(self.scanner.os, 'scandir', gated_scandir):
            actual = self.scan(2)
        self.assertEqual(actual, serial)
        self.assertEqual(len(set(child_threads[:2])), 2)  # Barrier required both to be in-flight.
        self.assertNotIn(get_ident(), child_threads)
        self.assertEqual((peak, outstanding), (2, 0))
        self.assertEqual(len(set(submitted)), len(submitted))
        self.assertEqual(len(submitted), len(serial) + 1)  # Exactly one job per directory.

    def test_file_stat_or_directory_error_rejects_entire_listing(self):
        for relative in ('file-error.jpg', 'stat-error.JPG', 'kept.JPG', 'denied/skip.jpg',
                         'missing/skip.jpg', 'partial/before.JPG', 'partial/hidden/skip.jpg'):
            self.add_file(relative)
        real_scandir = os.scandir

        class Link:
            def __init__(self, path, is_directory):
                self.path, self.name = str(path), path.name
                self.is_directory = is_directory

            def is_dir(self, *, follow_symlinks):
                return follow_symlinks and self.is_directory

            def is_file(self, *, follow_symlinks):
                return follow_symlinks and not self.is_directory

        def fail_entry_check(*, follow_symlinks):
            self.assertFalse(follow_symlinks)
            raise PermissionError('entry access')

        def fail_stat(*, follow_symlinks):
            self.assertFalse(follow_symlinks)
            raise OSError('stat lost')

        @contextmanager
        def failing_scandir(path):
            path = Path(path)
            if path.name == 'denied':
                raise PermissionError('directory access')
            if path.name == 'missing':
                raise FileNotFoundError('directory disappeared')
            with real_scandir(path) as entries:
                by_name = {entry.name: entry for entry in entries}
                if path.name == 'partial':
                    def interrupted():
                        yield by_name['hidden']
                        yield by_name['before.JPG']
                        raise OSError('iteration interrupted')
                    yield interrupted()
                elif path == self.root:
                    for name, method, replacement in (
                        ('file-error.jpg', 'is_dir', fail_entry_check),
                        ('stat-error.JPG', 'stat', fail_stat),
                    ):
                        entry = by_name[name]
                        attrs = {key: getattr(entry, key)
                                 for key in ('path', 'name', 'is_dir', 'is_file', 'stat')}
                        attrs[method] = replacement
                        by_name[name] = SimpleNamespace(**attrs)
                    yield iter([*by_name.values(), Link(path / 'link.jpg', False),
                                Link(path / 'linkdir', True)])
                else:
                    yield iter(by_name.values())

        with patch.object(self.scanner.os, 'scandir', failing_scandir), \
                patch.object(self.scanner, '_scan_via_walk') as walk:
            for workers in (1, 4):
                with self.assertRaises(self.scanner.IncompleteScan):
                    self.scan(workers)
            walk.assert_not_called()

    def test_unexpected_worker_error_falls_back_to_walk_without_partial_rows(self):
        self.add_file('root.jpg')
        child = self.add_file('branch/video.mp4').parent
        collect = self.scanner._collect_scandir_directory

        def failing_collect(path, source):
            if Path(path) == child:
                raise RuntimeError('unexpected worker failure')
            return collect(path, source)

        self.scanner.sys.platform = 'win32'
        expected = self.scanner._scan_via_walk(str(self.root))
        with patch.object(self.scanner, '_scan_via_mft', return_value=None) as mft, \
                patch.object(self.scanner, '_collect_scandir_directory', failing_collect), \
                patch.object(self.scanner, '_scan_via_walk', wraps=self.scanner._scan_via_walk) as walk, \
                self.assertLogs(self.scanner.logger, level='WARNING') as logs:
            self.assertEqual(self.scan(2), expected)
        mft.assert_called_once_with(str(self.root))
        walk.assert_called_once_with(str(self.root))
        self.assertIn('unexpected worker failure', logs.output[0])

    def test_root_guard_and_even_empty_mft_result_preempt_the_pool(self):
        self.scanner.sys.platform = 'win32'
        mft_rows = []
        with patch.object(self.scanner, '_scan_via_mft', return_value=mft_rows) as mft, \
                patch.object(self.scanner, '_scan_via_scandir') as scandir, \
                patch.object(self.scanner, '_scan_via_walk') as walk, \
                patch.dict(os.environ, {WORKER_ENV: '4'}):
            with self.assertRaises(self.scanner.IncompleteScan):
                self.scanner.scan_source_directory(str(self.root / 'absent'))
            mft.assert_not_called()
            self.assertIs(self.scanner.scan_source_directory(), mft_rows)
            mft.assert_called_once_with(str(self.root))
            scandir.assert_not_called()
            walk.assert_not_called()


if __name__ == '__main__':
    unittest.main()
