"""Shared MediaPipe hand landmark normalization for training and inference.

MediaPipe returns image landmarks with x normalized by image width, y by image
height, and z on roughly the same scale as x. Scaling back to isotropic pixel
coordinates before centering on the wrist and dividing by the maximum Euclidean
distance makes the 63-feature vector invariant to image aspect ratio, camera
resolution, hand position, distance, and in-plane rotation scale distortion.
"""

import math


def normalize_landmarks(hand_landmarks, width, height):
    """Return 63 aspect-ratio- and scale-invariant landmark coordinates."""
    if not (math.isfinite(width) and math.isfinite(height) and width > 0 and height > 0):
        raise ValueError("Image width and height must be finite positive numbers.")
    points = hand_landmarks.landmark
    if not points:
        raise ValueError("Hand landmarks cannot be empty.")

    raw = [(p.x * width, p.y * height, p.z * width) for p in points]
    x0, y0, z0 = raw[0]
    shifted = [(x - x0, y - y0, z - z0) for x, y, z in raw]
    scale = max(math.sqrt(x * x + y * y + z * z) for x, y, z in shifted) + 1e-6
    return [coord / scale for point in shifted for coord in point]
