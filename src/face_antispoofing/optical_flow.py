"""Optical-flow feature extraction utilities."""

from __future__ import annotations

import numpy as np
from PIL import Image


def optical_flow_image(previous: Image.Image, current: Image.Image) -> Image.Image:
    """Return a three-channel HSV visualization of Farneback optical flow."""

    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("Optical-flow extraction requires opencv-python-headless.") from exc

    prev = np.asarray(previous.convert("RGB"))
    curr = np.asarray(current.convert("RGB"))
    prev_gray = cv2.cvtColor(prev, cv2.COLOR_RGB2GRAY)
    curr_gray = cv2.cvtColor(curr, cv2.COLOR_RGB2GRAY)
    flow = cv2.calcOpticalFlowFarneback(prev_gray, curr_gray, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    magnitude, angle = cv2.cartToPolar(flow[..., 0], flow[..., 1])
    hsv = np.zeros_like(prev)
    hsv[..., 0] = angle * 180 / np.pi / 2
    hsv[..., 1] = 255
    hsv[..., 2] = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
    rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    return Image.fromarray(rgb)
