"""??????? ???? ???? ???? ?????? ? HUD ?????."""

from __future__ import annotations

import math

import cv2
import numpy as np


def draw_dashed_line(
    frame,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 1,
    dash_length: int = 8,
    gap_length: int = 6,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    dx, dy = x2 - x1, y2 - y1
    length = math.hypot(dx, dy)
    if length < 1:
        return

    ux, uy = dx / length, dy / length
    drawn = 0.0
    drawing = True
    while drawn < length:
        seg = dash_length if drawing else gap_length
        next_pos = min(drawn + seg, length)
        if drawing:
            sx = int(x1 + ux * drawn)
            sy = int(y1 + uy * drawn)
            ex = int(x1 + ux * next_pos)
            ey = int(y1 + uy * next_pos)
            cv2.line(frame, (sx, sy), (ex, ey), color, thickness, cv2.LINE_AA)
        drawn = next_pos
        drawing = not drawing


def draw_dashed_polyline(
    frame,
    points: list[tuple[int, int]],
    color: tuple[int, int, int],
    thickness: int = 1,
    dash_length: int = 8,
    gap_length: int = 6,
    closed: bool = False,
) -> None:
    if len(points) < 2:
        return
    pairs = list(zip(points, points[1:]))
    if closed:
        pairs.append((points[-1], points[0]))
    for a, b in pairs:
        draw_dashed_line(frame, a, b, color, thickness, dash_length, gap_length)


def draw_solid_polyline(
    frame,
    points: list[tuple[int, int]],
    color: tuple[int, int, int],
    thickness: int = 1,
    closed: bool = False,
) -> None:
    if len(points) < 2:
        return
    pts = np.array(points, dtype=np.int32)
    cv2.polylines(frame, [pts], closed, color, thickness, cv2.LINE_AA)


def fill_poly_alpha(
    frame,
    points: list[tuple[int, int]],
    color: tuple[int, int, int],
    alpha: float = 0.15,
) -> None:
    if len(points) < 3:
        return
    overlay = frame.copy()
    pts = np.array(points, dtype=np.int32)
    cv2.fillPoly(overlay, [pts], color)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def draw_panel(
    frame,
    x: int,
    y: int,
    w: int,
    h: int,
    fill: tuple[int, int, int] = (12, 14, 20),
    alpha: float = 0.72,
    border_color: tuple[int, int, int] | None = (70, 80, 100),
    border_thickness: int = 1,
) -> None:
    x2, y2 = min(x + w, frame.shape[1]), min(y + h, frame.shape[0])
    x, y = max(0, x), max(0, y)
    if x2 <= x or y2 <= y:
        return
    roi = frame[y:y2, x:x2]
    overlay = roi.copy()
    overlay[:] = fill
    cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, roi)
    if border_color is not None:
        cv2.rectangle(frame, (x, y), (x2 - 1, y2 - 1), border_color, border_thickness, cv2.LINE_AA)


def draw_chip(
    frame,
    x: int,
    y: int,
    label: str,
    active: bool,
    active_color: tuple[int, int, int] = (0, 200, 120),
    inactive_color: tuple[int, int, int] = (70, 75, 85),
    text_scale: float = 0.48,
) -> int:
    """??? ?? chip ?????? ??? ??????? ?? ???????????."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(label, font, text_scale, 1)
    pad_x, pad_y = 10, 7
    chip_w, chip_h = tw + pad_x * 2 + 14, th + pad_y * 2
    color = active_color if active else inactive_color

    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + chip_w, y + chip_h), color, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.85 if active else 0.45, frame, 0.15 if active else 0.55, 0, frame)
    cv2.rectangle(frame, (x, y), (x + chip_w, y + chip_h), color, 1, cv2.LINE_AA)

    # ???? ?????
    cv2.circle(frame, (x + 10, y + chip_h // 2), 4, (255, 255, 255) if active else (160, 160, 160), -1, cv2.LINE_AA)

    text_color = (255, 255, 255) if active else (190, 195, 205)
    cv2.putText(
        frame,
        label,
        (x + 20, y + pad_y + th - 1),
        font,
        text_scale,
        text_color,
        1,
        cv2.LINE_AA,
    )
    return chip_w


def put_text(
    frame,
    text: str,
    org: tuple[int, int],
    color: tuple[int, int, int] = (255, 255, 255),
    scale: float = 0.55,
    thickness: int = 1,
) -> None:
    cv2.putText(
        frame,
        text,
        org,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )
