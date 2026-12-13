# PURPOSE: Verify migrated Gallery launchers without starting a real service or importing the application.
# WHEN: Changing local runtime selection, dependency paths, BAT arguments, or exit propagation.
# MAINTAIN: Use only stdlib, temporary fake executables, and mocked process/runpy boundaries.
# DO NOT: Load app/config/models, touch profile databases, install dependencies, or invoke the real CLI.
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts" / "local_gallery_launcher.py"


def load_launcher():
    spec = importlib.util.spec_from_file_location("isolated_gallery_launcher", LAUNCHER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class LocalGalleryLauncherTests(unittest.TestCase):
    def setUp(self):
        self.launcher = load_launcher()

    def test_root_comes_from_script_not_current_directory(self):
        self.assertEqual(self.launcher.repository_root(), ROOT)

    def test_fixed_profile_ports_and_loopback(self):
        for profile, port in (("f", "37423"), ("sy", "37424")):
            self.assertEqual(self.launcher.cli_arguments(Path("workspace"), profile), [
                str(Path("workspace") / "cli.py"), "--profile", profile, "serve",
                "--host", "127.0.0.1", "--port", port,
            ])

    def test_inherited_python_paths_are_discarded_without_mutating_caller(self):
        source = {"USERPROFILE": "current-user", "PYTHONPATH": "foreign-packages", "PYTHONHOME": "old-home"}
        clean = self.launcher.clean_environment(source)
        self.assertNotIn("PYTHONPATH", clean)
        self.assertNotIn("PYTHONHOME", clean)
        self.assertEqual(source["PYTHONPATH"], "foreign-packages")
        self.assertEqual(clean["PYTHONDONTWRITEBYTECODE"], "1")
        self.assertEqual(clean["PYTHONNOUSERSITE"], "1")

    def test_candidates_prefer_project_then_current_user_conda_not_path(self):
        root, home = Path("workspace"), Path("current-user")
        self.assertEqual(self.launcher.interpreter_candidates(root, {"USERPROFILE": str(home)}), [
            root / ".envs" / "rtx3050" / "python.exe",
            home / "miniconda3" / "python.exe",
            home / "anaconda3" / "python.exe",
        ])
        self.assertEqual(self.launcher.interpreter_candidates(root, {"USERPROFILE": "WindowsApps"}), [
            root / ".envs" / "rtx3050" / "python.exe",
        ])

    def test_candidate_path_prepends_only_existing_directories_without_mutation(self):
        prefix = Path("candidate-conda")
        directories = (prefix / "Library" / "bin", prefix / "Scripts", prefix)
        source = {"PATH": "original-tools", "PYTHONPATH": "foreign", "PYTHONHOME": "old"}
        for existing in (set(directories), {directories[0], prefix}):
            with patch.object(self.launcher, "repository_root", return_value=Path("isolated-no-ffmpeg")), \
                    patch.object(Path, "is_dir", autospec=True, side_effect=lambda path: path in existing):
                env = self.launcher.runtime_environment(prefix / "python.exe", source)
            expected = [str(path) for path in directories if path in existing] + ["original-tools"]
            self.assertEqual(env["PATH"], os.pathsep.join(expected))
            self.assertNotIn("PYTHONPATH", env)
            self.assertNotIn("PYTHONHOME", env)
        self.assertEqual(source, {"PATH": "original-tools", "PYTHONPATH": "foreign", "PYTHONHOME": "old"})

    def test_missing_or_unusable_temp_is_replaced_with_a_writable_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            env = {}
            resolved = self.launcher.ensure_temp_environment(env, root)
            self.assertEqual(resolved, str((root / "logs" / "tmp").resolve()))
            self.assertEqual(env["TEMP"], resolved)
            self.assertEqual(env["TMP"], resolved)
            self.assertTrue((root / "logs" / "tmp").is_dir())
            # A real directory is kept untouched (no silent relocation).
            kept = self.launcher.ensure_temp_environment({"TEMP": directory}, root)
            self.assertEqual(kept, str(Path(directory).resolve()))
            # A file masquerading as TEMP is unusable and must be replaced.
            blocked = root / "not-a-directory"
            blocked.write_text("x", encoding="utf-8")
            env = {"TEMP": str(blocked), "TMP": str(blocked)}
            resolved = self.launcher.ensure_temp_environment(env, root)
            self.assertEqual(resolved, str((root / "logs" / "tmp").resolve()))
            self.assertEqual(env["TMP"], resolved)

    def test_project_media_tools_only_prepend_with_both_binaries(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / '.envs' / 'ffmpeg' / 'bin'
            target.mkdir(parents=True)
            (target / 'ffmpeg.exe').touch()
            source = {'PATH': 'system-path'}
            with patch.object(self.launcher, 'repository_root', return_value=root):
                incomplete = self.launcher.runtime_environment(root / 'rtx3050' / 'python.exe', source)
                (target / 'ffprobe.exe').touch()
                complete = self.launcher.runtime_environment(root / 'rtx3050' / 'python.exe', source)
            self.assertEqual(incomplete['PATH'], 'system-path')
            self.assertEqual(complete['PATH'].split(os.pathsep), [str(target), 'system-path'])
            self.assertEqual(source, {'PATH': 'system-path'})

    def test_probe_and_actual_run_each_use_the_selected_candidate_environment(self):
        root = Path("isolated-workspace")
        first, second = Path("conda-one/python.exe"), Path("conda-two/python.exe")
        source = {"PATH": "original"}
        probe_one, probe_two, run_two = ({"PATH": name} for name in ("one", "two", "two-run"))
        results = [subprocess.CompletedProcess([], 1, "", "missing"),
                   subprocess.CompletedProcess([], 0, "deps OK", "")]
        with patch.object(self.launcher, "repository_root", return_value=root), \
                patch.object(self.launcher, "clean_environment", return_value=source), \
                patch.object(self.launcher, "_configure_photos_gpu", return_value=None), \
                patch.object(self.launcher, "interpreter_candidates", return_value=[first, second]), \
                patch.object(Path, "is_file", return_value=True), \
                patch.object(self.launcher, "runtime_environment", side_effect=[probe_one, probe_two, run_two]) as prepare, \
                patch.object(self.launcher.subprocess, "run", side_effect=results) as probe, \
                patch.object(self.launcher.subprocess, "call", return_value=6) as child, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.launcher.main(["--profile", "sy"]), 6)
        self.assertEqual([call.args for call in prepare.call_args_list],
                         [(first, source), (second, source), (second, source)])
        self.assertIs(probe.call_args_list[0].kwargs["env"], probe_one)
        self.assertIs(probe.call_args_list[1].kwargs["env"], probe_two)
        self.assertIs(child.call_args.kwargs["env"], run_two)
        self.assertEqual(child.call_args.args[0][0], str(second))

    def test_311_dependency_directory_is_prepended_before_processing_pth(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            extra = root / ".envs" / "gallery-all-gpu-clean" / "Lib" / "site-packages"
            extra.mkdir(parents=True)
            original_path = ["base-packages", str(extra), str(root)]
            with patch.object(sys, "version_info", (3, 11, 15)), \
                    patch.object(sys, "path", original_path), \
                    patch.object(sys, "dont_write_bytecode", False), \
                    patch.dict(os.environ, {"PYTHONPATH": "foreign", "PYTHONHOME": "old"}, clear=True):
                seen = []
                with patch.object(self.launcher.site, "addsitedir", side_effect=lambda path: seen.append(sys.path[:])):
                    paths = self.launcher.prepare_runtime(root)
                self.assertEqual(sys.path[:2], [str(root), str(extra)])
                self.assertEqual(seen, [sys.path[:]])
                self.assertEqual(os.environ["PYTHONPATH"], os.pathsep.join(paths))
                self.assertNotIn("foreign", os.environ["PYTHONPATH"])
                self.assertNotIn("PYTHONHOME", os.environ)
                self.assertTrue(sys.dont_write_bytecode)

    def test_314_does_not_load_311_native_extensions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".envs" / "gallery-all-gpu-clean" / "Lib" / "site-packages").mkdir(parents=True)
            with patch.object(sys, "version_info", (3, 14, 0)), patch.object(sys, "path", []), \
                    patch.object(sys, "dont_write_bytecode", False), patch.dict(os.environ, {}, clear=True), \
                    patch.object(self.launcher.site, "addsitedir") as addsite:
                self.assertEqual(self.launcher.prepare_runtime(root), [str(root)])
                addsite.assert_not_called()

    def test_dependency_probe_never_imports_application_or_native_models(self):
        with patch.object(self.launcher.importlib, "import_module") as importer:
            self.launcher.probe_dependencies()
        names = [call.args[0] for call in importer.call_args_list]
        self.assertEqual(names, list(self.launcher.REQUIRED_MODULES))
        self.assertTrue({"fastapi", "uvicorn", "PIL.Image"}.issubset(names))
        self.assertTrue({"app", "config", "models.database", "torch", "pyvips"}.isdisjoint(names))

    def test_missing_dependency_reports_error(self):
        with patch.object(self.launcher.importlib, "import_module", side_effect=ImportError("missing")):
            with self.assertRaisesRegex(RuntimeError, "dependency fastapi is unavailable"):
                self.launcher.probe_dependencies()

    def test_runtime_probe_falls_back_only_after_dependency_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first, second = root / "project.exe", root / "current-user.exe"
            first.touch()
            second.touch()
            results = [subprocess.CompletedProcess([], 1, "", "dependency missing"),
                       subprocess.CompletedProcess([], 0, "dependencies OK", "")]
            env = {"USERPROFILE": "current-user"}
            with patch.object(self.launcher, "interpreter_candidates", return_value=[first, second]), \
                    patch.object(self.launcher.subprocess, "run", side_effect=results) as runner:
                self.assertEqual(self.launcher.choose_runtime(root, "sy", env), (second, "dependencies OK"))
            for call, python in zip(runner.call_args_list, (first, second)):
                self.assertEqual(call.args[0], self.launcher.runtime_command(python, root, "sy", "--_probe"))
                self.assertEqual(call.kwargs["env"], self.launcher.runtime_environment(python, env, root=root))
                self.assertEqual(call.kwargs["cwd"], str(root))
                self.assertEqual(call.kwargs["timeout"], 30)

    def test_register_conda_dll_directories_retains_handles(self):
        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory)
            (prefix / "Library" / "bin").mkdir(parents=True)
            (prefix / "DLLs").mkdir(parents=True)
            fake_python = prefix / "python.exe"
            fake_python.touch()
            added = []
            with patch.object(self.launcher.os, "add_dll_directory", side_effect=lambda p: (added.append(p), object())[1], create=True):
                before = len(self.launcher._DLL_DIR_HANDLES)
                self.launcher.register_conda_dll_directories(fake_python)
                after = len(self.launcher._DLL_DIR_HANDLES)
            self.assertEqual(after - before, 3)
            self.assertIn(str(prefix / "Library" / "bin"), added)

    def test_all_unusable_runtimes_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(self.launcher, "interpreter_candidates", return_value=[root / "missing.exe"]), \
                    patch.object(self.launcher.subprocess, "run") as runner:
                with self.assertRaisesRegex(RuntimeError, "No service was started"):
                    self.launcher.choose_runtime(root, "f", {})
                runner.assert_not_called()

    def test_check_both_profiles_never_executes_cli_or_real_run(self):
        for profile, port in (("f", "37423"), ("sy", "37424")):
            output = io.StringIO()
            with patch.object(self.launcher, "choose_runtime", return_value=(Path("project.exe"), "deps OK")), \
                    patch.object(self.launcher, "run_cli") as cli, \
                    patch.object(self.launcher.subprocess, "call") as child, contextlib.redirect_stdout(output):
                self.assertEqual(self.launcher.main(["--profile", profile, "--check"]), 0)
                cli.assert_not_called()
                child.assert_not_called()
            self.assertIn("--profile %s serve --host 127.0.0.1 --port %s" % (profile, port), output.getvalue())
            self.assertIn("no service was started", output.getvalue())

    def test_photos_gpu_selection_is_passed_to_the_actual_child(self):
        selected = 'GPU-11111111-1111-1111-1111-111111111111'
        def bind(_root, profile, env, selector):
            self.assertEqual((profile, selector), ('sy', '1'))
            env['CUDA_VISIBLE_DEVICES'] = selected
            env['AISMART_LOCAL_GPU_REQUIRED'] = '1'
            return 'GPU 1: test card'
        with patch.object(self.launcher, '_configure_photos_gpu', side_effect=bind), \
                patch.object(self.launcher, 'choose_runtime', return_value=(Path('project.exe'), 'deps OK')) as probe, \
                patch.object(self.launcher.subprocess, 'call', return_value=0) as child, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.launcher.main(['--profile','sy','--gpu','1']), 0)
        self.assertEqual(probe.call_args.args[2]['CUDA_VISIBLE_DEVICES'], selected)
        self.assertEqual(child.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'], selected)
        self.assertEqual(child.call_args.kwargs['env']['AISMART_LOCAL_GPU_REQUIRED'], '1')

    def test_check_cannot_be_combined_with_run_worker(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for mode in ("--_run", "--_probe"):
                with self.assertRaises(SystemExit) as caught:
                    self.launcher.main(["--profile", "f", "--check", mode])
                self.assertEqual(caught.exception.code, 2)

    def test_normal_launch_preserves_child_failure_without_retry(self):
        with patch.object(self.launcher, "choose_runtime", return_value=(Path("project.exe"), "deps OK")) as choose, \
                patch.object(self.launcher.subprocess, "call", return_value=7) as child, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(self.launcher.main(["--profile", "f"]), 7)
            choose.assert_called_once()
            child.assert_called_once()
            self.assertEqual(child.call_args.args[0][-1], "--_run")
            self.assertNotIn("PYTHONPATH", child.call_args.kwargs["env"])

    def test_runpy_uses_workspace_and_exact_cli_arguments_and_propagates_exit(self):
        root = Path("isolated workspace")
        with patch.object(self.launcher.os, "chdir") as chdir, patch.object(sys, "argv", []), \
                patch.object(self.launcher.runpy, "run_path", side_effect=SystemExit(9)) as run:
            with self.assertRaises(SystemExit) as caught:
                self.launcher.run_cli(root, "sy")
            self.assertEqual(caught.exception.code, 9)
            chdir.assert_called_once_with(root)
            run.assert_called_once_with(str(root / "cli.py"), run_name="__main__")
            self.assertEqual(sys.argv, self.launcher.cli_arguments(root, "sy"))

    def test_bats_forward_check_keep_errors_and_follow_current_user(self):
        for name, profile in (("start_f.bat", "f"), ("start_photos.bat", "sy")):
            text = (ROOT / name).read_text(encoding="utf-8")
            self.assertIn('set "PYTHONPATH="', text)
            self.assertIn(r"%USERPROFILE%\miniconda3\python.exe", text)
            self.assertNotIn("5950x", text)
            self.assertIn('local_gallery_launcher.py" --profile %s %%*' % profile, text)
            self.assertIn('if /i "%~1"=="--check" goto done', text)
            self.assertLess(text.index('"--check" goto done'), text.index("pause"))
            self.assertIn('set "LAUNCH_RC=%ERRORLEVEL%"', text)
            self.assertIn("exit /b %LAUNCH_RC%", text)


if __name__ == "__main__":
    unittest.main()
