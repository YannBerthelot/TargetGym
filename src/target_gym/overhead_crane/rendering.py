"""Control-room rendering for the overhead crane.

The schematic is the bay from the side: the rail with its end stops, the
trolley, the rope and the load, and the set-down spot's 4 cm band on the floor.
The gauges read the trolley, the drive's speed and the swing against its trip;
the strips trace the load's position against the spot and the swing.
"""

import numpy as np

from target_gym import render_kit as rk
from target_gym.overhead_crane.env import compute_reward, landed

HISTORY_KEYS = ("t", "load", "target", "sway", "reward")

# The bay in the schematic's unit square: the rail at the top, the floor below
# the longest rope.
_U0, _U1, _RAIL, _FLOOR, _ROPE_MAX = 0.05, 0.95, 0.86, 0.10, 10.5


def _u(x, params):
    lo, hi = params.rail
    return _U0 + (x - lo) / (hi - lo) * (_U1 - _U0)


def _draw_bay(ax, x, L, theta, target, params, color):
    per_m = (_RAIL - _FLOOR) / _ROPE_MAX
    ax.plot([_U0, _U1], [_RAIL, _RAIL], color=rk.FRAME, lw=3.0)
    for end in (_U0, _U1):
        ax.plot([end, end], [_RAIL - 0.04, _RAIL + 0.04], color=rk.RED, lw=2.0)
    ax.plot([_U0, _U1], [_FLOOR, _FLOOR], color=rk.DIM, lw=1.0)
    half = params.band / (params.rail[1] - params.rail[0]) * (_U1 - _U0)
    spot = _u(target, params)
    # The 4 cm band is a sliver at the bay's scale, so it is drawn wider and
    # marked with the spot's line.
    ax.add_patch(
        rk.patches.Rectangle(
            (spot - max(half, 0.006), _FLOOR - 0.02),
            2 * max(half, 0.006),
            0.04,
            color=rk.GREEN,
            alpha=0.5,
        )
    )
    ax.plot([spot, spot], [_FLOOR, _FLOOR + 0.06], color=rk.GREEN, lw=1.2)
    trolley = _u(x, params)
    rk.vessel(ax, trolley - 0.03, _RAIL - 0.02, 0.06, 0.04, fc=rk.PANEL, ec=rk.TEXT)
    hook_u = _u(x + L * np.sin(theta), params)
    hook_v = _RAIL - 0.02 - L * np.cos(theta) * per_m
    ax.plot([trolley, hook_u], [_RAIL - 0.02, hook_v], color=rk.TEXT, lw=1.2)
    rk.disc(ax, hook_u, hook_v, 0.022, fc=color, ec=rk.TEXT)
    rk.caption(ax, f"rope {L:.1f} m  ·  spot at {target:.2f} m  ·  band ±4 cm")


def render_overhead_crane(state, params, step, history):
    x, v, L = float(state.x), float(state.v), float(state.L)
    theta, omega, target = float(state.theta), float(state.omega), float(state.target)
    sway = L * np.sin(theta)
    history["t"].append(step * params.delta_t)
    history["load"].append(x + sway)
    history["target"].append(target)
    history["sway"].append(100.0 * sway)
    history["reward"].append(float(compute_reward(state, params)))

    is_landed = bool(landed(state, params, np))
    if abs(sway) > 0.8 * params.trip_distance:
        status = rk.ALARM
    elif not is_landed:
        status = rk.WATCH
    else:
        status = rk.NOMINAL
    lo, hi = params.rail
    trip = params.trip_distance
    gauges = [
        rk.Gauge(
            "TROLLEY",
            f"{x:.2f} m",
            (x - lo) / (hi - lo),
            rk.CYAN,
            target_frac=(target - lo) / (hi - lo),
        ),
        rk.Gauge("SPEED", f"{v:+.2f} m/s", v / params.v_max, rk.BLUE, bipolar=True),
        rk.Gauge(
            "SWING",
            f"{100 * sway:+.1f} cm",
            float(np.clip(sway / trip, -1, 1)),
            rk.AMBER,
            bipolar=True,
            limit_frac=1.0,
        ),
        rk.Gauge(
            "SWING RATE",
            f"{omega:+.3f} rad/s",
            float(np.clip(omega / 0.2, -1, 1)),
            rk.PURPLE,
            bipolar=True,
            hidden=True,
        ),
        rk.cost_gauge(history["reward"], params, "$"),
    ]
    band_cm = 100.0 * params.band
    strips = [
        rk.Strip(
            history["t"],
            [
                rk.Series(history["load"], "load", rk.CYAN),
                rk.Series(history["target"], "spot", "white", ls="--", lw=1.0),
            ],
            ylabel="position  [m]",
        ),
        rk.Strip(
            history["t"],
            [rk.Series(history["sway"], "sway", rk.AMBER)],
            ylabel="sway  [cm]",
            xlabel="seconds",
            bands=[(-band_cm, band_cm, rk.GREEN)],
        ),
    ]
    color = rk.GREEN if is_landed else rk.ORANGE
    fig = rk.frame(
        title="OVERHEAD CRANE  ·  LANDING THE LOAD",
        step=step,
        elapsed_s=step * params.delta_t,
        schematic=lambda ax: _draw_bay(ax, x, L, theta, target, params, color),
        schematic_title="BAY, SIDE VIEW",
        gauges=gauges,
        strips=strips,
        status=status,
        subtitle=f"the drive's speed is the input  ·  trips on a {100 * trip:.0f} cm swing",
    )
    return rk.finish(fig), history


_render = rk.make_render_hook(render_overhead_crane, HISTORY_KEYS)
