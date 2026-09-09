"""Colour model: perception, correction and content-adaptive gain.

  Simulation:    M(s) = I + s*(M1 - I)          (Machado)
  Daltonization: D(a) = I + a*S*(I - M)         (Fidaner error shift)
  Verification:  clip(M * clip(D * x))          two stages, never M*D

The whole correction pipeline is linear, so it collapses into a single
3x3 matrix costing exactly as much as simulation - which is why the
timings published for the simulation kernel carry over to correction.
"""

import cv2
import numpy as np

CVD_TYPES = ('protan', 'deutan', 'tritan')
UA_CVD = {'protan': 'протанопія', 'deutan': 'дейтеранопія',
          'tritan': 'тританопія'}
UA_CVD_SHORT = {'protan': 'протан', 'deutan': 'дейтан', 'tritan': 'тритан'}
MODES = ('Дальтонізація', 'Симуляція', 'Верифікація')

_MACHADO = {
    'protan': np.array([[0.152286, 1.052583, -0.204868],
                        [0.114503, 0.786281, 0.099216],
                        [-0.003882, -0.048116, 1.051998]], dtype=np.float32),
    'deutan': np.array([[0.367322, 0.860646, -0.227968],
                        [0.280085, 0.672501, 0.047413],
                        [-0.011820, 0.042940, 0.968881]], dtype=np.float32),
    'tritan': np.array([[1.255528, -0.076749, -0.178779],
                        [-0.078411, 0.930809, 0.147602],
                        [0.004733, 0.691367, 0.303900]], dtype=np.float32),
}

# BGR<->RGB permutation: pre-permuting the matrix removes the per-frame
# cvtColor call entirely.
P_BGR = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]], dtype=np.float32)


def to_bgr(matrix):
    return (P_BGR @ matrix @ P_BGR).astype(np.float32)


def get_cvd_matrix(cvd_type, severity):
    """Machado simulation matrix M(s) - the perception model."""
    identity = np.eye(3, dtype=np.float32)
    return identity + float(severity) * (_MACHADO[cvd_type] - identity)


def get_error_shift_matrix(cvd_type):
    """Fidaner error redistribution matrix S.

    The information lost to the observer is shifted into channels that
    are still perceived: red-green error into blue for protan/deutan,
    blue-yellow error into red and green for tritan.
    """
    if cvd_type in ('protan', 'deutan'):
        return np.array([[0.0, 0.0, 0.0],
                         [0.7, 1.0, 0.0],
                         [0.7, 0.0, 1.0]], dtype=np.float32)
    return np.array([[1.0, 0.0, 0.7],
                     [0.0, 1.0, 0.7],
                     [0.0, 0.0, 0.0]], dtype=np.float32)


def get_daltonization_matrix(cvd_type, severity, alpha=1.0):
    """D(alpha) = I + alpha*S*(I - M).

    alpha is the correction gain: how aggressively the lost information
    is redistributed. Above 1 it improves discriminability for the CVD
    observer at the cost of stronger distortion and gamut clipping - the
    classic daltonization trade-off, and the reason the gain is a
    per-user, per-content parameter rather than a constant.
    """
    identity = np.eye(3, dtype=np.float32)
    m = get_cvd_matrix(cvd_type, severity)
    s = get_error_shift_matrix(cvd_type)
    return identity + float(alpha) * (s @ (identity - m))


def confusion_direction(cvd_type):
    """Direction in RGB the observer is (near) blind to.

    Smallest singular vector of the full-severity simulation matrix: the
    axis along which the screening stimulus is displaced.
    """
    _, _, vt = np.linalg.svd(get_cvd_matrix(cvd_type, 1.0))
    return vt[-1].astype(np.float32)


def dominant_palette(image_bgr, k=8):
    """Dominant colours (k-means in RGB on a downsampled copy)."""
    h = max(1, 128 * image_bgr.shape[0] // image_bgr.shape[1])
    small = cv2.resize(image_bgr, (128, h), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).reshape(-1, 3)
    rgb = rgb.astype(np.float32) / 255.0
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, _, centers = cv2.kmeans(rgb, k, None, criteria, 3,
                               cv2.KMEANS_PP_CENTERS)
    return centers


def optimal_alpha(image_bgr, cvd_type, severity, k=8, fallback=1.0):
    """Gain maximising the minimum pairwise *perceived* distance.

    Daltonization remaps a 3D gamut into an almost 2D perceived space, so
    it can create NEW collisions (corrected reds landing on true blues).
    The min-pairwise-distance criterion over the actual palette balances
    rescuing confused pairs against breaking distinguishable ones; the
    dependence on alpha is non-monotonic, hence the grid search.

    Content-dependent by construction, which is exactly why it cannot be
    baked into a static display LUT.
    """
    palette = dominant_palette(image_bgr, k=k)
    m = get_cvd_matrix(cvd_type, severity)

    # Only pairs a normal observer tells apart are worth preserving:
    # without this filter, k-means on a low-variety screen returns
    # near-duplicate centroids whose distance is ~0 for every alpha, and
    # the search degenerates.
    pairs = [(i, j) for i in range(len(palette))
             for j in range(i + 1, len(palette))
             if np.linalg.norm(palette[i] - palette[j]) > 0.15]
    if not pairs:
        return round(float(fallback), 2), 0.0

    def perceived(c):
        return np.clip(m @ np.clip(c, 0, 1), 0, 1)

    best_alpha, best_score = 1.0, -1.0
    for alpha in np.arange(0.0, 2.51, 0.1):
        d = get_daltonization_matrix(cvd_type, severity, alpha)
        ps = [perceived(d @ c) for c in palette]
        worst = min(np.linalg.norm(ps[i] - ps[j]) for i, j in pairs)
        if worst > best_score + 1e-6:
            best_score, best_alpha = worst, float(alpha)
    return round(best_alpha, 2), best_score
