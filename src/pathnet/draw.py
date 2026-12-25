"""Draw paths on the camera image and on a small map seen from above. Images are RGB."""

import cv2
import numpy as np

from pathnet.geometry import device_to_camera, path_on_road, project

BLUE, PALE, GREEN, RED = (40, 120, 255), (150, 190, 255), (60, 220, 90), (255, 70, 60)
HALF_WIDTH = 0.9  # metres; the chosen path is drawn as wide as the car


def _dense(xy: np.ndarray) -> np.ndarray:
    """Start the path at the car and fill in points, so that drawing begins right at the bonnet."""
    xy = np.concatenate([[[0.0, 0.0]], xy])
    at = np.linspace(0, len(xy) - 1, 5 * (len(xy) - 1) + 1)
    return np.column_stack([np.interp(at, np.arange(len(xy)), xy[:, i]) for i in (0, 1)])


def _pixels(xy: np.ndarray, pitch_deg: float) -> np.ndarray:
    uv, ok = project(device_to_camera(path_on_road(xy, pitch_deg)))
    ok &= xy[:, 0] > 4.5  # closer road is hidden behind the bonnet
    return np.round(np.clip(uv[ok], -5000, 5000)).astype(np.int32)


def _ribbon(xy: np.ndarray, pitch_deg: float) -> np.ndarray:
    step = np.gradient(xy, axis=0)
    length = np.linalg.norm(step, axis=1, keepdims=True)
    side = np.where(length > 1e-3, np.column_stack([-step[:, 1], step[:, 0]]) / np.maximum(length, 1e-3), [0.0, 1.0])
    left, right = _pixels(xy - side * HALF_WIDTH, pitch_deg), _pixels(xy + side * HALF_WIDTH, pitch_deg)
    return np.concatenate([left, right[::-1]])


def draw_paths(image: np.ndarray, paths, scores, chosen: int, truth=None, pitch_deg: float = 0.0) -> np.ndarray:
    """Every candidate as a thin line (stronger = more confident), the chosen one as a ribbon."""
    out = image.copy()
    layer = out.copy()
    ribbon = _ribbon(_dense(paths[chosen]), pitch_deg)
    if len(ribbon) >= 4:
        cv2.fillPoly(layer, [ribbon], BLUE, cv2.LINE_AA)
        cv2.addWeighted(layer, 0.45, out, 0.55, 0, dst=out)
    for k in np.argsort(scores):
        if k != chosen:
            strength = 0.25 + 0.75 * float(scores[k])
            colour = tuple(int(c * strength + 60 * (1 - strength)) for c in PALE)
            cv2.polylines(out, [_pixels(_dense(paths[k]), pitch_deg)], False, colour, 2, cv2.LINE_AA)
    if truth is not None:
        cv2.polylines(out, [_pixels(_dense(truth), pitch_deg)], False, GREEN, 4, cv2.LINE_AA)
    return out


def draw_map(image: np.ndarray, paths, scores, chosen: int, truth=None, size=(200, 330), ahead_m=110.0) -> None:
    """Bird's-eye view in the top right corner (edits the image). Forward is up; 10 m grid."""
    w, h = size
    x0, y0 = image.shape[1] - w - 16, 16
    panel = image[y0:y0 + h, x0:x0 + w]
    panel[:] = panel // 5
    scale = h / ahead_m

    def spot(xy):
        xy = np.concatenate([[[0.0, 0.0]], xy])
        return np.round(np.column_stack([w / 2 + xy[:, 1] * scale * 2, h - 8 - xy[:, 0] * scale])).astype(np.int32)

    for m in range(0, int(ahead_m), 10):
        y = int(h - 8 - m * scale)
        cv2.line(panel, (0, y), (w, y), (70, 70, 70) if m % 50 else (130, 130, 130), 1)
    for k in np.argsort(scores):
        if k != chosen:
            cv2.polylines(panel, [spot(paths[k])], False, PALE, 1, cv2.LINE_AA)
    cv2.polylines(panel, [spot(paths[chosen])], False, BLUE, 3, cv2.LINE_AA)
    if truth is not None:
        cv2.polylines(panel, [spot(truth)], False, GREEN, 2, cv2.LINE_AA)
    cv2.putText(panel, "from above (sideways x2)", (6, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 220), 1, cv2.LINE_AA)


def caption(image: np.ndarray, lines: list[str], colour=(255, 255, 255), size: float = 0.75) -> None:
    """Text on a dark strip in the top left corner (edits the image)."""
    step = int(38 * size)
    width = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, size, 2)[0][0] for t in lines) + 24
    strip = image[12:12 + step * len(lines) + 14, 12:12 + width]
    strip[:] = strip // 4
    for i, text in enumerate(lines):
        cv2.putText(image, text, (24, 12 + step * (i + 1) - 2), cv2.FONT_HERSHEY_SIMPLEX, size, colour, 2, cv2.LINE_AA)
