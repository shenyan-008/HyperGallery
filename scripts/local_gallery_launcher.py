# PURPOSE: Launch the local F/photos profiles with the existing migrated Python dependencies.
# WHEN: Called by start_f.bat/start_photos.bat; --check validates dependencies without loading the app.
# MAINTAIN: Prefer the project Conda runtime and keep profile/port pairs fixed.
# DO NOT: Install packages, repair environments, import app/config during checks, or manage existing services.
from __future__ import annotations

import argparse
import importlib
import importlib.util
import os
from pathlib import Path
import runpy
import site
import socket
import subprocess
import sys


PORTS = {"f": 37423, "sy": 37424, "test": 37425}
PYTHON_FLAGS = ("-E", "-s", "-B", "-X", "utf8")
REQUIRED_MODULES = (
    "fastapi", "uvicorn", "sqlalchemy.ext.asyncio", "aiosqlite",
    "jinja2", "multipart", "PIL.Image", "httpx",
)
_DLL_DIR_HANDLES = []


def register_conda_dll_directories(python_executable=None):
    """Explicitly register Conda Library\\bin with Win32 AddDllDirectory when -E disables Conda's hook."""
    add_dll = getattr(os, "add_dll_directory", None)
    if add_dll is None:
        return
    prefix = Path(python_executable or sys.executable).resolve().parent
    for candidate in (prefix / "Library" / "bin", prefix / "DLLs", prefix):
        if candidate.is_dir():
            try:
                _DLL_DIR_HANDLES.append(add_dll(str(candidate)))
            except OSError:
                pass


def repository_root():
    return Path(__file__).resolve().parents[1]


def clean_environment(source):
    env = dict(source)
    # Discard inherited Hermes/other venv paths; never modify the caller or an environment on disk.
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def interpreter_candidates(root, env):
    candidates = [root / ".envs" / "rtx3050" / "python.exe"]
    home = env.get("USERPROFILE")
    if home:
        candidates.extend(Path(home) / name / "python.exe" for name in ("miniconda3", "anaconda3"))
    # Do not use PATH/python/py: those can resolve to the WindowsApps installation stub.
    return [path for path in candidates if "windowsapps" not in str(path).casefold()]


def runtime_environment(python, source, *, root=None):
    env = clean_environment(source)
    prefix = Path(python).parent
    # Match the candidate Conda DLL/tool lookup without activation or global changes.
    directories = (prefix / "Library" / "bin", prefix / "Scripts", prefix)
    entries = [str(path) for path in directories if path.is_dir()]
    # A project-managed pair wins over arbitrary binaries on the system PATH.
    base_root = Path(root) if root is not None else repository_root()
    tools_bin = base_root / '.envs' / 'ffmpeg' / 'bin'
    if all((tools_bin / name).is_file() for name in ('ffmpeg.exe', 'ffprobe.exe')):
        entries.insert(0, str(tools_bin))
    if env.get("PATH"):
        entries.append(env["PATH"])
    env["PATH"] = os.pathsep.join(entries)
    return env


def ensure_temp_environment(env, root=None):
    """Guarantee a writable temp directory for the child service.

    SQLite falls back to an unwritable location when TEMP/TMP are missing, and
    every query that needs a sorter then fails with "unable to open database
    file" (for example the read-only tag aggregate used by /api/tags). Keep the
    inherited temp directory when it is usable; otherwise use a workspace-local
    directory that is already ignored by git.
    """
    root = Path(root) if root is not None else repository_root()
    candidates = []
    for name in ("TEMP", "TMP"):
        value = (env.get(name) or "").strip()
        if value:
            candidates.append(Path(value))
    candidates.append(root / "logs" / "tmp")
    for candidate in candidates:
        try:
            candidate.mkdir(parents=True, exist_ok=True)
            probe = candidate / ("gallery-temp-probe-%d" % os.getpid())
            probe.write_bytes(b"")
            probe.unlink()
        except OSError:
            continue
        resolved = str(candidate.resolve())
        env["TEMP"] = resolved
        env["TMP"] = resolved
        return resolved
    return None


def runtime_command(python, root, profile, mode):
    return [str(python), *PYTHON_FLAGS, str(root / "scripts" / "local_gallery_launcher.py"),
            "--profile", profile, mode]


def cli_arguments(root, profile):
    host = (os.environ.get("AISMART_HOST") or "").strip() or "127.0.0.1"
    return [str(root / "cli.py"), "--profile", profile, "serve",
            "--host", host, "--port", str(PORTS[profile])]


def _project_runtime_fast_ready(root, python):
    """Fast-path check when launching the known project .envs/rtx3050 runtime without --check."""
    expected_py = root / ".envs" / "rtx3050" / "python.exe"
    base_site = root / ".envs" / "rtx3050" / "Lib" / "site-packages"
    extra_site = root / ".envs" / "gallery-all-gpu-clean" / "Lib" / "site-packages"
    if python != expected_py or not python.is_file() or not extra_site.is_dir():
        return False
    has_pkg = lambda name: (base_site / name).is_dir() or (extra_site / name).is_dir()
    return has_pkg("fastapi") and has_pkg("uvicorn")


def choose_runtime(root, profile, env, *, allow_fast_path=False):
    failures = []
    candidates = interpreter_candidates(root, env)
    if allow_fast_path and candidates and _project_runtime_fast_ready(root, candidates[0]):
        py = candidates[0]
        extra = root / ".envs" / "gallery-all-gpu-clean" / "Lib" / "site-packages"
        evidence = (
            "[launcher] Python: %s (fast-path)\n"
            "[launcher] Dependency paths: %s"
            % (py, os.pathsep.join((str(root), str(extra))))
        )
        return py, evidence
    for python in candidates:
        if not python.is_file():
            failures.append("%s: not found" % python)
            continue
        try:
            result = subprocess.run(
                runtime_command(python, root, profile, "--_probe"),
                cwd=str(root), env=runtime_environment(python, env, root=root), capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=30, check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            failures.append("%s: %s" % (python, exc))
            continue
        if result.returncode == 0:
            return python, result.stdout.strip()
        detail = (result.stderr or result.stdout or "dependency probe failed").strip()
        failures.append("%s: %s" % (python, detail))
    raise RuntimeError("No usable Gallery Python runtime. No service was started.\n" + "\n".join(failures))


def prepare_runtime(root):
    sys.dont_write_bytecode = True
    os.environ.pop("PYTHONPATH", None)
    os.environ.pop("PYTHONHOME", None)
    register_conda_dll_directories()
    paths = [str(root)]
    extra = root / ".envs" / "gallery-all-gpu-clean" / "Lib" / "site-packages"
    # This copied environment contains CPython 3.11 extensions. Its Scripts/python.exe
    # still points at E: via pyvenv.cfg; reuse packages, never that broken executable.
    # Do not mix its native extensions with the current-user Python 3.14 fallback.
    if sys.version_info[:2] == (3, 11) and extra.is_dir():
        paths.append(str(extra))
    sys.path[:] = paths + [path for path in sys.path if path not in paths]
    if len(paths) > 1:
        # Prepend first (Pillow must override the incomplete base copy), then process .pth.
        site.addsitedir(paths[1])
    # The CLI can create Python children. Export only our controlled paths, not the
    # inherited PYTHONPATH, so they also resolve the same dependency set.
    os.environ["PYTHONPATH"] = os.pathsep.join(paths)
    os.environ["PYTHONNOUSERSITE"] = "1"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    return paths


def probe_dependencies():
    # Third-party imports only: app/config/models can create logs/directories or DB state.
    # In particular, do not import torch/pyvips or run any application lifecycle here.
    for name in REQUIRED_MODULES:
        try:
            importlib.import_module(name)
        except Exception as exc:
            raise RuntimeError("dependency %s is unavailable: %s" % (name, exc)) from exc


def run_cli(root, profile):
    os.chdir(root)
    sys.argv = cli_arguments(root, profile)
    runpy.run_path(sys.argv[0], run_name="__main__")
    return 0


def _configure_photos_gpu(root, profile, env, requested):
    # This script is called by path; the project is not guaranteed on sys.path yet.
    root_str = str(root)
    inserted = root_str not in sys.path
    if inserted:
        sys.path.insert(0, root_str)
    try:
        from services.local_gpu_selection import configure_local_gpu
    finally:
        if inserted:
            try:
                sys.path.remove(root_str)
            except ValueError:
                pass
    return configure_local_gpu(env, requested, default_gpu=profile == 'sy')


def _is_local_port_open(port: int, host: str = "127.0.0.1", timeout: float = 0.2) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def _load_photos_public_tunnel():
    sibling = Path(__file__).resolve().parent / "photos_public_tunnel.py"
    spec = importlib.util.spec_from_file_location("_local_gallery_photos_public_tunnel", sibling)
    if spec is None or spec.loader is None:
        raise RuntimeError("Photos public tunnel helper was not found at %s" % sibling)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _resolve_public_tunnel_enabled(profile, env, requested, tunnel_mod):
    if profile != "sy":
        return False
    if requested is not None:
        return requested
    return bool(tunnel_mod.parse_bool_flag(env.get("AISMART_PHOTOS_PUBLIC_TUNNEL")))


def _run_service_with_public_tunnel(python, root, profile, base_env, child_env, tunnel_mod, tunnel_config):
    ok, reason = tunnel_mod.validate_tunnel_config(tunnel_config)
    if not ok:
        print("[launcher] WARNING: Public tunnel skipped (%s); starting local Photos service only." % reason,
              flush=True)
        return subprocess.call(runtime_command(python, root, profile, "--_run"),
                               cwd=str(root), env=child_env)
    if tunnel_mod.is_tcp_port_open(tunnel_config.local_host, tunnel_config.local_port):
        print("[launcher] WARNING: Local port %d is already listening; skipping duplicate public tunnel."
              % tunnel_config.local_port, flush=True)
        return subprocess.call(runtime_command(python, root, profile, "--_run"),
                               cwd=str(root), env=child_env)
    proc = subprocess.Popen(runtime_command(python, root, profile, "--_run"),
                            cwd=str(root), env=child_env)
    tunnel = tunnel_mod.PhotosTunnelSupervisor(
        tunnel_config,
        env=base_env,
        wait_for_local=True,
        owner_alive=lambda: proc.poll() is None,
    )
    tunnel.start()
    try:
        try:
            return proc.wait()
        except KeyboardInterrupt:
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
            return 130
    finally:
        tunnel.stop()


def main(argv=None):
    parser = argparse.ArgumentParser(description="Start a local Gallery profile using existing dependencies.")
    parser.add_argument("--profile", choices=tuple(PORTS), required=True)
    parser.add_argument("--check", action="store_true", help="Check dependencies and command only; never start the app.")
    parser.add_argument("--gpu", metavar="INDEX|UUID|cpu",
                        help="Select one physical NVIDIA GPU (Photos default: GPU 0).")
    tunnel_group = parser.add_mutually_exclusive_group()
    tunnel_group.add_argument("--public-tunnel", dest="public_tunnel", action="store_true", default=None,
                              help="Start the Photos Aliyun SSH reverse tunnel alongside the sy server.")
    tunnel_group.add_argument("--no-public-tunnel", dest="public_tunnel", action="store_false",
                              help="Disable the Photos Aliyun SSH reverse tunnel for this launch.")
    worker = parser.add_mutually_exclusive_group()
    worker.add_argument("--_probe", action="store_true", help=argparse.SUPPRESS)
    worker.add_argument("--_run", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.check and (args._probe or args._run):
        parser.error("--check cannot be combined with internal worker modes")
    if args.public_tunnel is True and args.profile != "sy":
        parser.error("--public-tunnel is only supported for --profile sy")
    root = repository_root()
    try:
        if not (root / "cli.py").is_file():
            raise RuntimeError("Gallery cli.py was not found under %s" % root)
        if args._probe or args._run:
            paths = prepare_runtime(root)
            if args._run:
                return run_cli(root, args.profile)
            probe_dependencies()
            print("[launcher] Python: %s (%s)" % (sys.executable, sys.version.split()[0]), flush=True)
            print("[launcher] Dependency paths: %s" % os.pathsep.join(paths), flush=True)
            print("[launcher] Required web dependencies: OK", flush=True)
            return 0
        env = clean_environment(os.environ)
        if args.profile == 'sy' or args.gpu is not None:
            chosen_gpu = _configure_photos_gpu(root, args.profile, env, args.gpu)
            if chosen_gpu:
                print('[launcher] CUDA selection: ' + chosen_gpu, flush=True)
        tunnel_mod = None
        tunnel_config = None
        if args.profile == "sy" and (args.public_tunnel is True or (args.public_tunnel is None and env.get("AISMART_PHOTOS_PUBLIC_TUNNEL"))):
            tunnel_mod = _load_photos_public_tunnel()
            if _resolve_public_tunnel_enabled(args.profile, env, args.public_tunnel, tunnel_mod):
                tunnel_config = tunnel_mod.build_tunnel_config(env, root, local_port=PORTS[args.profile])
        python, evidence = (
            choose_runtime(root, args.profile, env)
            if args.check
            else choose_runtime(root, args.profile, env, allow_fast_path=True)
        )
        print(evidence, flush=True)
        print("[launcher] CLI: %s" % subprocess.list2cmdline(cli_arguments(root, args.profile)), flush=True)
        if tunnel_config is not None:
            ok, reason = tunnel_mod.validate_tunnel_config(tunnel_config)
            if ok:
                print("[launcher] Public tunnel: enabled (%s -> %s, key=%s)"
                      % (tunnel_config.public_url, tunnel_config.forward_spec, tunnel_config.key_path),
                      flush=True)
            else:
                print("[launcher] Public tunnel: skipped (%s)" % reason, flush=True)
        if args.check:
            print("[launcher] Check only: app/config/CLI were not loaded; no service was started.", flush=True)
            return 0
        # Probe in a separate process so its third-party imports cannot disturb app.py
        # native-library import ordering. Never retry/fall back after the real CLI starts.
        child_env = runtime_environment(python, env, root=root)
        temp_dir = ensure_temp_environment(child_env, root)
        print("[launcher] TEMP: %s" % (temp_dir or "inherited temp directory is unusable"),
              flush=True)
        if tunnel_config is not None:
            return _run_service_with_public_tunnel(
                python, root, args.profile, env, child_env, tunnel_mod, tunnel_config
            )
        if _is_local_port_open(PORTS[args.profile]):
            print(
                "[launcher] ERROR: Local port %d is already listening; refusing to start duplicate %s service."
                % (PORTS[args.profile], args.profile),
                file=sys.stderr,
                flush=True,
            )
            return 1
        return subprocess.call(runtime_command(python, root, args.profile, "--_run"),
                               cwd=str(root), env=child_env)
    except (OSError, RuntimeError, ValueError) as exc:
        print("[launcher] ERROR: %s" % exc, file=sys.stderr, flush=True)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
