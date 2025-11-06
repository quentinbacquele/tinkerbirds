from __future__ import annotations

import sys
from pathlib import Path

from PyQt6.QtGui import QColor, QPalette
from PyQt6.QtWidgets import QApplication

from .main_window import MainWindow


def _build_palette(dark_mode: bool = True) -> QPalette:
    palette = QPalette()
    if dark_mode:
        palette.setColor(QPalette.ColorRole.Window, QColor(30, 32, 38))
        palette.setColor(QPalette.ColorRole.WindowText, QColor(232, 232, 235))
        palette.setColor(QPalette.ColorRole.Base, QColor(24, 26, 32))
        palette.setColor(QPalette.ColorRole.AlternateBase, QColor(38, 41, 48))
        palette.setColor(QPalette.ColorRole.ToolTipBase, QColor(45, 48, 56))
        palette.setColor(QPalette.ColorRole.ToolTipText, QColor(232, 232, 235))
        palette.setColor(QPalette.ColorRole.Text, QColor(232, 232, 235))
        palette.setColor(QPalette.ColorRole.Button, QColor(38, 41, 48))
        palette.setColor(QPalette.ColorRole.ButtonText, QColor(232, 232, 235))
        palette.setColor(QPalette.ColorRole.Highlight, QColor(92, 163, 255))
        palette.setColor(QPalette.ColorRole.HighlightedText, QColor(0, 0, 0))
    return palette


def run_app(default_config: Path | None = None) -> int:
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setPalette(_build_palette(dark_mode=True))
    app.setApplicationName("Tinkerbirds Studio")
    app.setOrganizationName("Tinkerbirds Lab")

    window = MainWindow(default_config=default_config)
    window.show()
    return app.exec()
