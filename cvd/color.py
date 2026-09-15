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


# ---------------------------------------------------------------------------
# Perceptual difference
# ---------------------------------------------------------------------------
# sRGB -> linear RGB -> XYZ (D65), the standard path before CIELAB.
_RGB_TO_XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                        [0.2126729, 0.7151522, 0.0721750],
                        [0.0193339, 0.1191920, 0.9503041]], dtype=np.float64)
_D65 = np.array([0.95047, 1.00000, 1.08883])

# One CIEDE2000 unit is a just-noticeable difference; above 10 two colours
# are clearly different, which is what the correction must keep apart.
NORMAL_VISIBLE_DE = 10.0


def rgb_to_lab(rgb):
    """sRGB in [0,1] -> CIELAB. Accepts (..., 3) arrays."""
    rgb = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    linear = np.where(rgb <= 0.04045, rgb / 12.92,
                      ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = linear @ _RGB_TO_XYZ.T / _D65
    eps, kappa = 216 / 24389, 24389 / 27
    f = np.where(xyz > eps, np.cbrt(xyz), (kappa * xyz + 16) / 116)
    return np.stack([116 * f[..., 1] - 16,
                     500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])], axis=-1)


def delta_e_2000(lab1, lab2, k_l=1.0, k_c=1.0, k_h=1.0):
    """CIEDE2000 colour difference (CIE 142-2001).

    The industry standard for perceived difference, used instead of a
    Euclidean RGB distance so the measured discriminability is
    comparable with published work rather than expressed in a metric of
    our own.
    """
    lab1 = np.asarray(lab1, dtype=np.float64)
    lab2 = np.asarray(lab2, dtype=np.float64)
    l1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    l2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]

    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    c_bar = (c1 + c2) / 2
    g = 0.5 * (1 - np.sqrt(c_bar ** 7 / (c_bar ** 7 + 25.0 ** 7)))
    a1p, a2p = (1 + g) * a1, (1 + g) * a2
    c1p, c2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360

    dlp = l2 - l1
    dcp = c2p - c1p
    zero_c = (c1p * c2p) == 0
    dhp = h2p - h1p
    dhp = np.where(dhp > 180, dhp - 360, np.where(dhp < -180, dhp + 360, dhp))
    dhp = np.where(zero_c, 0.0, dhp)
    dHp = 2 * np.sqrt(c1p * c2p) * np.sin(np.radians(dhp) / 2)

    lp_bar = (l1 + l2) / 2
    cp_bar = (c1p + c2p) / 2
    h_sum, h_diff = h1p + h2p, np.abs(h1p - h2p)
    hp_bar = np.where(
        zero_c, h_sum,
        np.where(h_diff <= 180, h_sum / 2,
                 np.where(h_sum < 360, (h_sum + 360) / 2,
                          (h_sum - 360) / 2)))

    t = (1
         - 0.17 * np.cos(np.radians(hp_bar - 30))
         + 0.24 * np.cos(np.radians(2 * hp_bar))
         + 0.32 * np.cos(np.radians(3 * hp_bar + 6))
         - 0.20 * np.cos(np.radians(4 * hp_bar - 63)))
    d_theta = 30 * np.exp(-(((hp_bar - 275) / 25) ** 2))
    r_c = 2 * np.sqrt(cp_bar ** 7 / (cp_bar ** 7 + 25.0 ** 7))
    s_l = 1 + (0.015 * (lp_bar - 50) ** 2) / np.sqrt(20 + (lp_bar - 50) ** 2)
    s_c = 1 + 0.045 * cp_bar
    s_h = 1 + 0.015 * cp_bar * t
    r_t = -np.sin(np.radians(2 * d_theta)) * r_c

    return np.sqrt((dlp / (k_l * s_l)) ** 2
                   + (dcp / (k_c * s_c)) ** 2
                   + (dHp / (k_h * s_h)) ** 2
                   + r_t * (dcp / (k_c * s_c)) * (dHp / (k_h * s_h)))


def perceived_delta_e(rgb1, rgb2, cvd_type, severity):
    """CIEDE2000 between two colours AS SEEN by a CVD observer.

    Both colours pass through the perception model first, so the result
    answers the question the method actually cares about: can this
    observer still tell these two apart?
    """
    m = get_cvd_matrix(cvd_type, severity)
    seen1 = np.clip(m @ np.clip(np.asarray(rgb1, dtype=np.float64), 0, 1), 0, 1)
    seen2 = np.clip(m @ np.clip(np.asarray(rgb2, dtype=np.float64), 0, 1), 0, 1)
    return float(delta_e_2000(rgb_to_lab(seen1), rgb_to_lab(seen2)))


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
    palette = np.clip(dominant_palette(image_bgr, k=k), 0, 1)
    m = get_cvd_matrix(cvd_type, severity)

    # Only pairs a normal observer clearly tells apart are worth
    # preserving: without this filter, k-means on a low-variety screen
    # returns near-duplicate centroids whose distance is ~0 for every
    # alpha, and the search degenerates.
    first, second = np.triu_indices(len(palette), 1)
    lab = rgb_to_lab(palette)
    visible = delta_e_2000(lab[first], lab[second]) > NORMAL_VISIBLE_DE
    first, second = first[visible], second[visible]
    if first.size == 0:
        return round(float(fallback), 2), 0.0

    # CIEDE2000, not Euclidean RGB: the two metrics pick opposite optima
    # on some interfaces (experiment 3), and only the perceptual one
    # measures what the observer actually sees.
    best_alpha, best_score = 1.0, -1.0
    for alpha in np.arange(0.0, 2.5 + 1e-9, 0.1):
        d = get_daltonization_matrix(cvd_type, severity, alpha)
        seen = rgb_to_lab(np.clip(np.clip(palette @ d.T, 0, 1) @ m.T, 0, 1))
        worst = float(delta_e_2000(seen[first], seen[second]).min())
        if worst > best_score + 1e-6:
            best_score, best_alpha = worst, float(alpha)
    return round(best_alpha, 2), best_score
