"""Shared radar palette; no widget behavior or application state."""

STYLESHEET = """
QMainWindow, QWidget { background: #0c1320; color: #dce5f2; font-family: 'Segoe UI'; font-size: 13px; }
QLabel { background: transparent; }
QFrame#sidebar { background: #101c2e; border-right: 1px solid #223149; }
QLabel#brand { color: #f1f6ff; font-size: 27px; font-weight: 800; }
QLabel#brandCaption, QLabel#sidebarNote { color: #8094af; font-size: 11px; }
QLabel#pageTitle { font-size: 23px; font-weight: 700; color: #f4f7fc; }
QLabel#subtitle, QLabel#sessionInfo, QLabel#fileLabel { color: #8fa2bc; }
QPushButton { background: #19263a; border: 1px solid #2b3b54; border-radius: 7px; padding: 10px 17px; font-weight: 600; }
QPushButton:hover { background: #243650; border-color: #4b74a3; }
QPushButton:disabled { color: #62718a; background: #151f2f; border-color: #243047; }
QPushButton[nav="true"] { text-align: left; padding: 13px; border: none; background: transparent; color: #a4b5cb; }
QPushButton[nav="true"]:checked { color: #74b8ff; background: #193657; border-left: 3px solid #419aff; border-radius: 4px; }
QPushButton#startButton { background: #2877df; color: white; border-color: #388cf3; }
QPushButton#startButton:disabled { background: #183656; color: #6b88ab; border-color: #24425f; }
QPushButton#stopButton { background: #3d222e; color: #ff929e; border-color: #71404d; }
QPushButton#stopButton:disabled { background: #1c202c; color: #665365; border-color: #333041; }
QComboBox { background: #18263b; border: 1px solid #30435e; border-radius: 6px; padding: 8px 12px; min-width: 190px; }
QComboBox QAbstractItemView { background: #18263b; color: #e0e9f5; selection-background-color: #285789; }
QFrame[card="true"] { background: #142136; border: 1px solid #26364e; border-radius: 9px; }
QFrame[card="true"] QLabel { background: transparent; border: none; }
QLabel[role="caption"] { color: #8ca2be; font-size: 11px; font-weight: 600; }
QLabel[role="metric"] { color: #f4f7ff; font-size: 28px; font-weight: 700; }
QLabel#violationCount { color: #ff798b; }
QLabel#limitValue { font-size: 20px; color: #7fb9ff; }
QLabel#modeBanner { background: #142b46; border: 1px solid #26527b; border-radius: 6px; color: #a3c9f5; padding: 10px; }
QLabel#alarmLabel { background: #15302c; color: #74d9b3; border: 1px solid #285044; border-radius: 6px; padding: 9px; }
QLabel#alarmLabel[alarm="true"] { background: #3d202e; color: #ff93a3; border-color: #7a3a4c; }
QFrame#videoShell { background: #080e18; border: 1px solid #27374f; border-radius: 9px; }
QLabel#videoLabel { background: #080e18; color: #6d839f; font-size: 16px; border: none; }
QLabel[role="section"] { font-size: 14px; font-weight: 700; color: #e4edfa; }
QLabel#previewMeta { color: #7893b3; font-size: 11px; }
QTableWidget { background: #111c2d; alternate-background-color: #152236; border: 1px solid #27374e; border-radius: 5px; gridline-color: #23334a; selection-background-color: #21476f; }
QHeaderView::section { background: #1a2940; color: #91a8c4; border: none; border-bottom: 1px solid #2a3c56; padding: 9px 5px; font-size: 11px; font-weight: 600; }
QTableCornerButton::section { background: #1a2940; border: none; }
QScrollBar:vertical { background: #101a29; width: 9px; }
QScrollBar::handle:vertical { background: #344a67; border-radius: 4px; min-height: 25px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QLabel#footerStatus { border-top: 1px solid #24344c; padding-top: 9px; color: #83b8f2; }
QLabel#placeholderTitle { font-size: 24px; font-weight: 700; color: #e1ebfa; }
QLabel#placeholderDescription { color: #92a6bf; font-size: 14px; }
"""


# Explicit local arrow artwork stays visible on both native Windows and offscreen Qt.
from pathlib import Path
_ARROW_UP = (Path(__file__).with_name("assets") / "arrow-up.svg").as_posix()
_ARROW_DOWN = (Path(__file__).with_name("assets") / "arrow-down.svg").as_posix()
STYLESHEET += """
QPushButton:pressed { background: #294d76; border-color: #80b8ee; }
QPushButton:focus, QPushButton#startButton:focus, QPushButton#stopButton:focus {
    border: 1px solid #83bfff;
}
QPushButton[nav="true"]:hover { background: #182d46; }
QPushButton[nav="true"]:pressed { background: #23476d; }
QPushButton[nav="true"]:disabled { color: #788ca6; background: transparent; }
QPushButton#startButton:hover { background: #3489f2; }
QPushButton#startButton:pressed { background: #1e5fae; }
QPushButton#stopButton:hover { background: #57303d; }
QPushButton#stopButton:pressed { background: #713a49; }
QLineEdit, QAbstractSpinBox {
    background: #17283f; color: #e0edff; border: 1px solid #34516f;
    border-radius: 4px; padding: 6px 8px; selection-background-color: #315f8b;
    selection-color: white;
}
QLineEdit:focus, QAbstractSpinBox:focus, QComboBox:focus { border: 1px solid #83bfff; }
QAbstractSpinBox:disabled, QComboBox:disabled { color: #788ca6; background: #121e30; }
QSpinBox::up-button, QDoubleSpinBox::up-button {
    subcontrol-origin: border; subcontrol-position: top right; width: 21px;
    background: #243b57; border-left: 1px solid #45617e;
}
QSpinBox::down-button, QDoubleSpinBox::down-button {
    subcontrol-origin: border; subcontrol-position: bottom right; width: 21px;
    background: #243b57; border-left: 1px solid #45617e;
}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover { background: #34577d; }
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow { image: url("__UP__"); width: 12px; height: 8px; }
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow { image: url("__DOWN__"); width: 12px; height: 8px; }
QComboBox::drop-down, QDateTimeEdit::drop-down {
    subcontrol-origin: border; subcontrol-position: top right; width: 23px;
    border-left: 1px solid #45617e; background: #243b57;
}
QComboBox::down-arrow, QDateTimeEdit::down-arrow { image: url("__DOWN__"); width: 12px; height: 8px; }
QTableWidget::item:selected, QTableWidget::item:selected:!active {
    background: #2b5681; color: #ffffff;
}
QTableWidget:focus { border: 1px solid #629cce; }
QSplitter::handle { background: #23364e; }
QSplitter::handle:hover { background: #447cb0; }
QLabel#sessionInfo[userRole="admin"] {
    background: #17332f; color: #9de6c6; border: 1px solid #315d50; border-radius: 6px; padding: 7px 10px;
}
QLabel#sessionInfo[userRole="operator"] {
    background: #17304d; color: #b2d8ff; border: 1px solid #365b80; border-radius: 6px; padding: 7px 10px;
}
""".replace("__UP__", _ARROW_UP).replace("__DOWN__", _ARROW_DOWN)

STYLESHEET += """
QFrame[card="true"][compact="true"] QLabel[role="metric"] { font-size: 22px; }
QFrame[card="true"][compact="true"] QLabel#limitValue { font-size: 14px; }
"""

STYLESHEET += """
QScrollBar:horizontal { background: #101a29; height: 9px; }
QScrollBar::handle:horizontal { background: #344a67; border-radius: 4px; min-width: 25px; }
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal { width: 0; }
"""
