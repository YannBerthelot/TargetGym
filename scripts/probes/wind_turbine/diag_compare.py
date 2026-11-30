"""Probe only: what the lines do differently on one diagnostic piece.

    python diag_compare.py DIR LABEL [LABEL ...]

Reads DIR/<label>_normal_203.{json,npz} and prints, per line: the cost by term,
the tower moment's spread split into slow swings (under 0.1 Hz) and the tower's
own mode (0.2 to 0.5 Hz), the rotor speed's band, the pitch rate, and how far
the hub's point wind leads the rotor's wind (the lag that maximises their
cross-correlation).
"""

import json
import pathlib
import sys

import numpy as np

DT = 0.25
d = pathlib.Path(sys.argv[1])


def band(x, lo, hi):
    f = np.fft.rfftfreq(len(x), DT)
    X = np.fft.rfft(x - x.mean())
    X[(f < lo) | (f >= hi)] = 0.0
    return np.fft.irfft(X, len(x))


def lead(a, b, max_lag=40):
    """Steps by which a leads b (b[t] ~ a[t - k])."""
    a, b = a - a.mean(), b - b.mean()
    best = max(range(max_lag), key=lambda k: np.dot(a[: len(a) - k], b[k:]))
    return best


for label in sys.argv[2:]:
    r = json.loads((d / f"{label}_normal_203.json").read_text())
    z = np.load(d / f"{label}_normal_203.npz")
    m = z["moment"] / 1e6
    om, pitch = z["omega"], z["pitch_deg"]
    t = {k: f"{v:.2e}" for k, v in r["terms"].items() if k in ("lost", "pitch", "tower", "failure")}
    print(f"{label:10s} J={r['cost']:.3e} {t} solves={r.get('solves')} capped={r.get('capped')} failed={r.get('failed')}")
    print(
        f"   moment MN m: std {m.std():.2f}  slow<0.1Hz {band(m, 0, 0.1).std():.2f}  "
        f"mode 0.2-0.5Hz {band(m, 0.2, 0.5).std():.2f}  range {m.max() - m.min():.1f}"
    )
    print(
        f"   omega rad/s: mean {om.mean():.4f} std {om.std():.4f} max {om.max():.4f}  "
        f"pitch rate std {np.diff(pitch).std() / DT:.3f} deg/s  power std {z['power_w'].std() / 1e3:.1f} kW"
    )
    print(f"   hub wind leads rotor wind by {lead(z['v_hub'], z['v_wind']) * DT:.2f} s")
    if "est" in r:
        print("   est", {k: round(v, 3) for k, v in r["est"].items() if v is not None and np.isfinite(v)})
