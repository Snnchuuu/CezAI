"""Small local line icons rendered by Qt; no external icon/font package."""
from functools import lru_cache

from PyQt6.QtGui import QIcon, QPixmap


_SHAPES = {
    "radar": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="4"/><path d="M12 12L19 5"/>',
    "calibration": '<path d="M3 8V3H8M16 3H21V8M21 16V21H16M8 21H3V16M7 8L16 6L18 17L6 18Z"/>',
    "archive": '<path d="M3 7H10L12 9H21V20H3ZM3 7V4H10L12 6H21V9"/>',
    "reports": '<path d="M5 3H15L20 8V21H5ZM15 3V8H20M9 12H16M9 16H16"/>',
    "settings": '<circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/><path d="M12 2V6M12 18V22M2 12H6M18 12H22M5 5L8 8M16 16L19 19M5 19L8 16M16 8L19 5"/>',
    "lock": '<rect x="5" y="10" width="14" height="11" rx="2"/><path d="M8 10V7A4 4 0 0 1 16 7V10M12 14V17"/>',
    "logout": '<path d="M10 3H4V21H10M9 12H22M17 7L22 12L17 17"/>',
}


@lru_cache(maxsize=7)
def navigation_icon(name):
    icon = QIcon()
    for mode, color in ((QIcon.Mode.Normal, "#a9ccef"), (QIcon.Mode.Disabled, "#91a4bd")):
        for ratio in (1, 2):
            svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{20*ratio}" height="{20*ratio}" '
                   f'viewBox="0 0 24 24"><g fill="none" stroke="{color}" stroke-width="1.7" '
                   f'stroke-linecap="round" stroke-linejoin="round">{_SHAPES[name]}</g></svg>')
            pixmap = QPixmap()
            if not pixmap.loadFromData(svg.encode(), "SVG"):
                raise RuntimeError("Qt yerel menü simgesini yükleyemedi.")
            pixmap.setDevicePixelRatio(ratio)
            icon.addPixmap(pixmap, mode)
    return icon
