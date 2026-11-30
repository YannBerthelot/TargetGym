"""Probe only: S5's active tower damper around the frozen reference.

Duckwitz and Shan 2014 (J. Phys. Conf. Ser. 555, 012030), Sect. 3.1, Eq. 6:
the nacelle's fore-aft acceleration to collective pitch through

    F_C(s) = K_C * s / ((s / w1 + 1)^2 (s / w3 + 1)),   w1 < w_tower < w3,

an extra loop around the main controller, its output added to the pitch
demand. The 3p notch (Eq. 7) is left out: the plant has no 3p. S5 tuned K_C,
w1 and w3 by hand in a GUI and published none of them, so here w1 and w3 sit a
factor ``spread`` either side of the tower frequency and the gain is given as
K_v, deg of pitch per m/s of tower-top velocity at the tower frequency (the
filter's magnitude there is 1 / w_tower, its phase near the velocity's).
"""

from __future__ import annotations

import numpy as np
from scipy import signal

PITCH_SPAN_DEG = 90.0  # env: pitch_min 0, pitch_max 90, raw [-1, 1]


class TowerDamper:
    def __init__(self, inner, k_v: float, f_tower_hz: float = 0.3240, spread: float = 3.0, dt: float = 0.25):
        self.inner, self.k_v = inner, float(k_v)
        wt = 2.0 * np.pi * f_tower_hz
        w1, w3 = wt / spread, wt * spread
        num = [1.0, 0.0]
        den = np.polymul(np.polymul([1.0 / w1, 1.0], [1.0 / w1, 1.0]), [1.0 / w3, 1.0])
        g = abs(np.polyval(num, 1j * wt) / np.polyval(den, 1j * wt))
        num = [1.0 / (g * wt), 0.0]  # |G(j w_tower)| = 1 / w_tower: a -> v
        self.phase_deg = float(np.degrees(np.angle(np.polyval(num, 1j * wt) / np.polyval(den, 1j * wt))))
        bd, ad, _ = signal.cont2discrete((num, den), dt, method="bilinear")
        self.b, self.a = np.ravel(bd), np.ravel(ad)
        self.zi0 = np.zeros(max(len(self.a), len(self.b)) - 1)
        self.reset_filter()
        self.dtheta = []

    def reset_filter(self):
        self.zi = self.zi0.copy()

    def reset(self):
        if callable(getattr(self.inner, "reset", None)):
            self.inner.reset()
        self.reset_filter()
        self.dtheta = []

    def __call__(self, obs):
        v_hat, self.zi = signal.lfilter(self.b, self.a, [float(obs[5])], zi=self.zi)
        dtheta = self.k_v * float(v_hat[0])  # deg, toward feather as the tower moves downwind
        self.dtheta.append(dtheta)
        act = np.array(self.inner(obs), dtype=float)
        act[0] = np.clip(act[0] + 2.0 * dtheta / PITCH_SPAN_DEG, -1.0, 1.0)
        return act
