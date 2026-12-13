from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QGuiApplication
from PySide6.QtQml import QQmlApplicationEngine

from desktop.controller import DesktopController


def main() -> int:
    os.environ.setdefault("QT_QUICK_CONTROLS_STYLE", "Basic")

    app = QGuiApplication(sys.argv)
    app.setApplicationName("AISmart Gallery Desktop")
    app.setOrganizationName("AISmart")

    engine = QQmlApplicationEngine()
    controller = DesktopController()
    engine.rootContext().setContextProperty("desktopController", controller)

    qml_path = Path(__file__).resolve().parent / "qml" / "Main.qml"
    engine.load(QUrl.fromLocalFile(str(qml_path)))
    if not engine.rootObjects():
        return 1

    app.aboutToQuit.connect(controller.cleanup)
    controller.initialize()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
