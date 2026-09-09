"""Tray icon drawn at runtime, so the package needs no image assets."""

from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QBrush, QColor, QIcon, QPainter, QPen, QPixmap


def make_icon(active):
    """Split disc, struck through when the filter is off.

    State is carried by the slash as well as by colour - a colour-vision
    tool must not encode its own status in colour alone.
    """
    pix = QPixmap(64, 64)
    pix.fill(Qt.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.Antialiasing)

    left = QColor("#D64545") if active else QColor("#9AA0A6")
    right = QColor("#3FA34D") if active else QColor("#6B7075")
    rect = QRect(6, 6, 52, 52)
    p.setPen(Qt.NoPen)
    p.setBrush(QBrush(left))
    p.drawPie(rect, 90 * 16, 180 * 16)
    p.setBrush(QBrush(right))
    p.drawPie(rect, -90 * 16, 180 * 16)
    p.setBrush(Qt.NoBrush)
    p.setPen(QPen(QColor("#F5F5F5"), 5))
    p.drawEllipse(rect)
    if not active:
        p.setPen(QPen(QColor("#F5F5F5"), 8, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(16, 48, 48, 16)
        p.setPen(QPen(QColor("#2B2F33"), 4, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(16, 48, 48, 16)
    p.end()
    return QIcon(pix)
