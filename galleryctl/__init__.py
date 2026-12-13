# PURPOSE: Expose the self-contained Gallery installation planner.
# WHEN: Bundle or import galleryctl.
# MAINTAIN: Keep the public API limited to offline installation contracts.
# DO NOT: Start Docker, install host packages, or handle secret values.
from .installer import (
    SubprocessRunner,
    install_controller,
    install_worker_from_pair,
    rollback,
    run_controller_install,
    run_rollback,
    run_status,
    run_upgrade,
    run_worker_install_from_gallerypair,
    run_worker_install_from_pair,
    status,
    upgrade,
)

__all__ = [
    "SubprocessRunner",
    "install_controller",
    "install_worker_from_pair",
    "rollback",
    "run_controller_install",
    "run_rollback",
    "run_status",
    "run_upgrade",
    "run_worker_install_from_gallerypair",
    "run_worker_install_from_pair",
    "status",
    "upgrade",
]
