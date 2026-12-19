"""Launch with: python -m cezai.ui"""

import sys

from PyQt6.QtWidgets import QApplication, QMessageBox

from cezai.ui.application import ApplicationController
from cezai.ui.auth import AuthService, AuthStorageError


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("CezAI")
    service = AuthService()
    try:
        service.initialize()
        service.ensure_demo_admin()
    except AuthStorageError as error:
        QMessageBox.critical(None, "CezAI · Veritabanı hatası", str(error))
        return 1
    controller = ApplicationController(service)
    controller.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
