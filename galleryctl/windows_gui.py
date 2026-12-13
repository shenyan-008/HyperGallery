# PURPOSE: Let Windows users select Gallery library and data directories only.
# WHEN: Start the optional galleryctl Windows GUI entry point.
# MAINTAIN: Keep user input limited to two directory pickers and show state-machine status.
# DO NOT: Print JSON, collect secrets, or bypass installer confirmations.
from __future__ import annotations

import json
import os
from pathlib import Path
import sys


DIRECTORY_SELECTION_SCOPE = ("library_dir", "data_dir")
RELEASE_CONFIG_NAME = "release-config.json"


def select_directories() -> dict:
    from tkinter import Tk, filedialog

    root = Tk()
    root.withdraw()
    try:
        return {
            "library_dir": filedialog.askdirectory(title="Select Gallery library directory"),
            "data_dir": filedialog.askdirectory(title="Select Gallery data directory"),
        }
    finally:
        root.destroy()


def _show_status(value):
    from tkinter import messagebox

    messagebox.showinfo("Gallery installation", str(value))


def _show_error(value):
    from tkinter import messagebox

    messagebox.showerror("Gallery installation", str(value))


def confirm_host_actions() -> bool:
    from tkinter import messagebox

    return bool(messagebox.askyesno(
        "Gallery installation",
        "Allow the confirmed Gallery installation actions on this computer?",
    ))


def _release_config_path(explicit=None) -> Path:
    if explicit is not None:
        return Path(explicit).resolve()
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS) / RELEASE_CONFIG_NAME
    configured = os.environ.get("GALLERYCTL_RELEASE_CONFIG", "").strip()
    if configured:
        return Path(configured).expanduser().resolve()
    return Path(__file__).with_name(RELEASE_CONFIG_NAME)


def load_release_config(path=None) -> dict:
    target = _release_config_path(path)
    if not target.is_file():
        raise RuntimeError("embedded Gallery release configuration is unavailable")
    config = json.loads(target.read_text(encoding="utf-8"))
    required = {
        "version", "controller_image_id", "worker_image_id", "secret_ref",
        "model_refs", "root_default", "controller_url",
    }
    if frozenset(config) not in {frozenset(required), frozenset(required | {"model_version"})} or not isinstance(config.get("model_refs"), dict):
        raise RuntimeError("embedded Gallery release configuration is invalid")
    return config


def run_selected_controller_install(install, *, selected=None, **options):
    selected = select_directories() if selected is None else selected
    return install(library_dir=selected["library_dir"], data_dir=selected["data_dir"], **options)


def main(*, runner=None, release_config_path=None, status_sink=None, error_sink=None) -> int:
    from galleryctl.installer import SubprocessRunner, run_controller_install

    try:
        config = load_release_config(release_config_path)
        selected = select_directories()
        if not selected.get("library_dir") or not selected.get("data_dir"):
            (status_sink or _show_status)("cancelled")
            return 1
        confirmed = confirm_host_actions()
        if not confirmed:
            (status_sink or _show_status)("cancelled")
            return 1
        result = run_selected_controller_install(
            run_controller_install,
            selected=selected,
            root=config["root_default"],
            version=config["version"],
            image_id=config["controller_image_id"],
            controller_url=config["controller_url"],
            worker_image_id=config["worker_image_id"],
            model_version=config.get("model_version", "legacy"),
            secret_ref=config["secret_ref"],
            runner=runner or SubprocessRunner(),
            confirmed=True,
            platform="windows",
            accept_license=True,
            admin_approved=True,
        )
        status = result.get("install_state") or result.get("active_version") or "unknown"
        (status_sink or _show_status)(status)
        return 0
    except Exception as exc:
        (error_sink or _show_error)(str(exc))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
