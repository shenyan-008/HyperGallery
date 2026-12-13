# PURPOSE: Runtime logging setup shared by app.py and CLI serve.
# WHEN: Configure quiet console output while keeping detailed logs in logs/<profile>_local.
# MAINTAIN: Keep this side-effect small and explicit; callers decide when to configure.
# DO NOT: Start services, import heavy ML modules, or write outside the repo log directory.
import logging
from pathlib import Path


def configure_runtime_logging(base_dir, profile):
    """Route detailed logs to logs/<profile>_local/web.log; keep console quiet."""
    safe_profile = (profile or "default").strip() or "default"
    log_dir = Path(base_dir) / "logs" / ("%s_local" % safe_profile)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "web.log"
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
        try:
            handler.close()
        except Exception:
            pass
    root.setLevel(logging.INFO)
    formatter = logging.Formatter(
        '%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.WARNING)
    console_handler.setFormatter(formatter)
    root.addHandler(file_handler)
    root.addHandler(console_handler)
    return log_path
