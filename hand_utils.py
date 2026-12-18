import cv2
import numpy as np
from scipy.signal import find_peaks


def elliptical_kernel(n: int) -> np.ndarray:
    """Return an n x n elliptical morphological structuring element."""
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))


def fill_enclosed(mask: np.ndarray) -> np.ndarray:
    """Fill holes completely surrounded by foreground regions in a binary mask."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def grow_from_seed(skin: np.ndarray, seed: np.ndarray, min_seed: int) -> np.ndarray:
    """Keep only connected skin blobs that contain at least min_seed seed pixels."""
    n, labels = cv2.connectedComponents(skin, connectivity=8)
    counts = np.bincount(labels[seed > 0], minlength=n)
    keep = counts >= min_seed
    keep[0] = False
    return keep[labels].astype(np.uint8) * 255


def clean_hand_mask(mask: np.ndarray, join_kernel: np.ndarray | None = None,
                    blur_k: int = 5) -> np.ndarray:
    """Fill internal holes, bridge small gaps, and smooth mask edges."""
    if join_kernel is None:
        join_kernel = elliptical_kernel(7)
    mask = fill_enclosed(mask)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, join_kernel)
    mask = fill_enclosed(mask)
    if blur_k and blur_k >= 3 and blur_k % 2 == 1:
        mask = cv2.medianBlur(mask, blur_k)
    return mask


def largest_contour(mask: np.ndarray, min_area: float = 600):
    """Return the largest external contour with area >= min_area, or None."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = [c for c in contours if cv2.contourArea(c) >= min_area]
    return max(contours, key=cv2.contourArea) if contours else None


def smooth_circular(signal: np.ndarray, sigma: float) -> np.ndarray:
    """Apply circular Gaussian smoothing to a closed 1D contour signal."""
    radius = int(3 * sigma)
    if radius <= 0 or len(signal) == 0:
        return signal
    k = cv2.getGaussianKernel(2 * radius + 1, sigma).ravel()
    padded = np.pad(signal, radius, mode="wrap")
    return np.convolve(padded, k, mode="valid")


def find_fingertips(contour: np.ndarray, mask: np.ndarray,
                    smooth_sigma: float = 3, min_reach: float = 1.5,
                    prominence: float = 0.4, min_distance: int | None = None):
    """Detect fingertips as radial distance peaks from the distance-transform palm center."""
    points = contour.reshape(-1, 2)
    dist_map = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    _, radius, _, center = cv2.minMaxLoc(dist_map)
    if radius <= 0 or len(points) == 0:
        return np.empty((0, 2), dtype=points.dtype), (int(center[0]), int(center[1])), float(radius)

    distances = np.linalg.norm(points - np.array(center, dtype=np.float32), axis=1)
    distances = smooth_circular(distances, smooth_sigma)

    # Rotate so the global minimum is at index 0; otherwise find_peaks misses a tip at index 0.
    shift = int(np.argmin(distances))
    rolled = np.roll(distances, -shift)

    peak_kwargs = {
        "height": min_reach * radius,
        "prominence": prominence * radius,
    }
    if min_distance is not None:
        peak_kwargs["distance"] = max(1, min_distance)

    peaks, _ = find_peaks(rolled, **peak_kwargs)
    peaks = (peaks + shift) % len(points)
    return points[peaks], (int(center[0]), int(center[1])), float(radius)


def find_convexity_defects(cnt: np.ndarray, cy: int, min_depth: float = 5.0):
    """Extract (start, end, far) defect tuples above cy with depth >= min_depth."""
    if len(cnt) < 4:
        return []
    hull = cv2.convexHull(cnt, returnPoints=False)
    if hull is None or len(hull) < 3:
        return []
    defects = cv2.convexityDefects(cnt, hull)
    if defects is None:
        return []

    results = []
    for s, e, f, d in defects.reshape(-1, 4):
        if d / 256.0 < min_depth:
            continue
        start = tuple(cnt[s][0])
        end = tuple(cnt[e][0])
        far = tuple(cnt[f][0])
        if start[1] > cy or end[1] > cy:
            continue
        results.append((start, end, far))
    return results
