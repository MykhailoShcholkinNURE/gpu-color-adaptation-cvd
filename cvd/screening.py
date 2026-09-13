"""Adaptive colour-vision screening, independent of its presentation."""

import numpy as np

from .color import CVD_TYPES, confusion_direction
from .log import log


class CVDStaircase:
    """Adaptive CVD screening procedure (Cambridge Colour Test style).

    For each confusion axis a staircase finds the chromatic offset
    threshold: four dot patches are shown, one displaced along the tested
    confusion line by s. A correct pick lowers s, a miss raises it. Dot
    luminance is jittered, so only chromaticity identifies the target
    (the Ishihara principle).

    The axis with the highest threshold gives the type; the threshold
    magnitude maps to the Machado severity parameter.

    This is a screening procedure on an uncalibrated monitor, not a
    medical diagnosis - stated to the user before the test starts.
    """

    AXES = CVD_TYPES
    BASE = np.array([0.55, 0.55, 0.55], dtype=np.float32)
    S_START, S_MIN, S_MAX = 0.35, 0.02, 0.45
    STEP_DOWN, STEP_UP = 0.65, 1.8          # ~70%-correct staircase
    MAX_TRIALS, MAX_REVERSALS = 12, 5
    # Threshold -> severity, calibrated per axis on simulated observers
    # (tools/experiments.py, experiment 4): the threshold grows roughly
    # exponentially with severity, ln(t) = ln(t0) + k*s, and the tritan
    # axis responds far more weakly (k = 1.18 against ~2.1), so a single
    # linear mapping underestimated everything but full dichromacy.
    SEVERITY_FIT = {'protan': (0.029, 2.11),
                    'deutan': (0.025, 2.16),
                    'tritan': (0.030, 1.18)}
    # Decision threshold for "no impairment": the 95th percentile of the
    # largest axis threshold over simulated normal observers, i.e. a
    # deliberate 5% false-positive rate. Deciding by severity value
    # instead would call one normal observer in four impaired.
    NORMAL_CUTOFF = 0.09
    LUM_JITTER = 0.28
    DOTS_PER_PATCH = 130

    def __init__(self, rng=None):
        self.rng = rng or np.random.default_rng()
        self.thresholds = {}
        self.reset()

    def reset(self):
        self.thresholds = {}
        self.axis_idx = 0
        self._start_axis()

    def _start_axis(self):
        self.s = self.S_START
        self.trial = 0
        self.reversals = []
        self.history = []
        self.last_correct = None
        self.target_patch = 0

    @property
    def axis(self):
        return self.AXES[self.axis_idx]

    def next_trial(self):
        """Colours for the next trial; target_patch is the odd one out."""
        self.trial += 1
        n = confusion_direction(self.axis)
        sign = 1 if self.rng.random() < 0.5 else -1
        target = np.clip(self.BASE + sign * self.s * n, 0, 1)
        self.target_patch = int(self.rng.integers(0, 4))
        self.history.append(self.s)
        return {'base': self.BASE, 'target': target.astype(np.float32),
                'target_patch': self.target_patch, 'axis': self.axis,
                'trial': self.trial, 'axis_idx': self.axis_idx}

    def answer(self, picked):
        """Register a response; returns 'next', 'axis_done' or 'done'."""
        correct = (picked == self.target_patch)
        if self.last_correct is not None and correct != self.last_correct:
            self.reversals.append(self.s)
        self.last_correct = correct
        self.s = self.s * (self.STEP_DOWN if correct else self.STEP_UP)
        self.s = float(np.clip(self.s, self.S_MIN, self.S_MAX))

        if (len(self.reversals) >= self.MAX_REVERSALS
                or self.trial >= self.MAX_TRIALS):
            self._finish_axis()
            return 'done' if self.axis_idx >= len(self.AXES) else 'axis_done'
        return 'next'

    def _finish_axis(self):
        # Threshold: geometric mean of the reversal points.
        vals = self.reversals[-4:] if len(self.reversals) >= 2 \
            else self.history[-3:]
        threshold = float(np.exp(np.mean(np.log(np.maximum(vals, 1e-4)))))
        self.thresholds[self.axis] = threshold
        log(f"cvd test: axis={self.axis} threshold={threshold:.3f} "
            f"trials={self.trial} reversals={len(self.reversals)}")
        self.axis_idx += 1
        if self.axis_idx < len(self.AXES):
            self._start_axis()

    def severity_of(self, threshold, axis):
        t0, k = self.SEVERITY_FIT[axis]
        return float(np.clip(np.log(max(threshold, 1e-4) / t0) / k, 0, 1))

    def result(self):
        """(cvd_type, severity, alpha, normal_vision, per-axis severities)."""
        severities = {a: self.severity_of(t, a)
                      for a, t in self.thresholds.items()}
        best = max(severities, key=severities.get)
        sev = severities[best]
        if max(self.thresholds.values()) < self.NORMAL_CUTOFF:
            return best, 0.0, 1.0, True, severities
        alpha = 0.8 if sev < 0.35 else (1.0 if sev < 0.7 else 1.2)
        return best, round(sev, 2), alpha, False, severities
