"""Control-room rendering for the jacketed CSTR.

The schematic is the reactor itself: contents tinted by bulk temperature, a
cooling jacket tinted by coolant temperature, and a reaction bloom whose
intensity follows conversion. The exothermic loop the controller is fighting --
hotter contents burn reactant faster, which releases more heat -- is the thing
the picture is meant to make legible. The scenario's event is drawn as it
acts: the feed concentration the reactor actually receives, the catalyst's
remaining activity (hidden), and a cooling-water failure.
"""

from target_gym import render_kit as rk
from target_gym.pc_gym.cstr.env import compute_reward, events


def _now(state, params):
    """``(Caf, activity, cooling up)`` acting on the reactor now."""
    _, Caf, k0, cooling = events(state, params, float(state.time) * params.delta_t)
    return float(Caf), float(k0) / params.k0, bool(cooling)


def _event_text(state, params):
    """The scenario's event and its timing, or None in a normal run."""
    p = params
    minute = float(state.time) * p.delta_t
    at = float(state.event_at)
    if at > 1e8:
        return None, rk.DIM
    names = []
    if p.feed_rise:
        names.append(f"feed +{p.feed_rise:.0%}")
    if p.k0_drop:
        names.append(f"catalyst -{p.k0_drop:.0%}")
    if p.cooling_loss:
        names.append(f"cooling lost {p.cooling_loss:.0f} min")
    if p.setpoint_step:
        names.append(f"setpoint {p.setpoint_step:+.1f} K")
    if not names:
        return None, rk.DIM
    what = ", ".join(names)
    if minute < at:
        return f"{what} in {at - minute:.0f} min", rk.AMBER
    return what, rk.ORANGE


HISTORY_KEYS = ("t", "C_a", "target", "T", "T_j", "reward")

#: The drawing's temperature span, K: the feed to the interlock.
_T_LO, _T_HI = 295.0, 350.0


def _draw_reactor(ax, state, params):
    C_a = float(state.C_a)
    T = float(state.T)
    T_j = float(state.T_j)
    Caf, activity, cooling = _now(state, params)

    vx, vy, vw, vh = 0.26, 0.16, 0.46, 0.62
    jacket_pad = 0.055

    # Cooling jacket -- the manipulated variable, drawn as the outer shell.
    # Coolant: deep blue when cold (strong cooling), pale once it has warmed
    # toward the reactor. Red would read as danger on a cooling jacket.
    jc_frac = rk.clamp01((T_j - _T_LO) / (_T_HI - _T_LO))
    jc = rk.duty_hex(jc_frac, "#1565c0", "#8aa8bd")
    rk.vessel(
        ax,
        vx - jacket_pad,
        vy - jacket_pad * 0.6,
        vw + 2 * jacket_pad,
        vh + jacket_pad * 1.2,
        fc=jc,
        ec=rk.FRAME,
        lw=1.8,
        alpha=0.30,
    )
    rk.label(
        ax,
        vx - jacket_pad - 0.02,
        vy + vh * 0.5,
        "JACKET",
        color=rk.DIM,
        size=7,
        ha="right",
        rotation=90,
    )

    # Reactor contents, tinted by bulk temperature.
    body = rk.duty_hex((T - _T_LO) / (_T_HI - _T_LO), "#1a3a5c", rk.ORANGE)
    rk.vessel(ax, vx, vy, vw, vh, fc="#0b1420", ec=rk.FRAME, lw=2.2)
    rk.fill_level(ax, vx, vy, vw, vh, 0.84, color=body, alpha=0.45)

    # Reaction bloom: how much of the feed has been consumed.
    conv = rk.clamp01((Caf - C_a) / max(Caf, 1e-9))
    rk.glow(ax, vx + vw / 2, vy + vh * 0.42, 0.16, color=rk.AMBER, strength=conv * 2.2)

    # Impeller.
    cx, cy = vx + vw / 2, vy + vh * 0.40
    ax.plot([cx, cx], [cy, vy + vh + 0.05], color=rk.DIM, lw=2, zorder=5)
    for dx in (-0.075, 0.075):
        ax.plot(
            [cx, cx + dx], [cy, cy - 0.028], color=rk.TEXT, lw=2.4, alpha=0.75, zorder=5
        )

    # Feed and product.
    rk.pipe(
        ax,
        [(0.06, 0.90), (cx - 0.14, 0.90), (cx - 0.14, vy + vh - 0.02)],
        color=rk.FRAME,
        lw=4,
    )
    rk.flow_arrow(
        ax, cx - 0.14, vy + vh + 0.03, cx - 0.14, vy + vh - 0.03, color=rk.CYAN, lw=1.5
    )
    rk.label(
        ax,
        0.06,
        0.945,
        f"FEED  Caf {Caf:.2f}  Tf {float(state.T_feed):.0f}K",
        color=rk.ORANGE if Caf != params.Caf else rk.DIM,
        size=7,
        ha="left",
    )

    rk.pipe(ax, [(cx, vy), (cx, 0.07), (0.90, 0.07)], color=rk.FRAME, lw=4)
    rk.flow_arrow(ax, 0.80, 0.07, 0.93, 0.07, color=body, lw=1.6)
    rk.label(
        ax, 0.93, 0.135, f"PRODUCT  Ca {C_a:.3f}", color=rk.TEXT, size=7.5, ha="right"
    )

    # Coolant loop.
    if cooling:
        rk.flow_arrow(ax, 0.10, 0.30, 0.10, 0.58, color=jc, lw=1.8)
    else:
        rk.label(ax, 0.10, 0.44, "NO\nWATER", color=rk.RED, size=7.5, weight="bold")
    rk.label(ax, 0.10, 0.25, f"Tj {T_j:.1f}K", color=jc, size=7.5)
    if activity < 1.0:
        rk.label(
            ax,
            vx + vw / 2,
            vy + 0.05,
            f"catalyst {activity:.0%} ●",
            color=rk.PURPLE,
            size=7,
            zorder=8,
        )
    text, c = _event_text(state, params)
    if text:
        rk.label(ax, 0.02, 0.02, text, color=c, size=9, weight="bold", ha="left")

    rk.label(
        ax, cx, vy + vh + 0.14, f"T = {T:.1f} K", color=rk.TEXT, size=11, weight="bold"
    )
    rk.caption(ax, "exothermic A -> B   ·   jacket removes the heat")


def render_cstr(state, params, step, history):
    history["t"].append(step * params.delta_t)
    history["C_a"].append(float(state.C_a))
    history["target"].append(float(state.target_T))
    history["T"].append(float(state.T))
    history["T_j"].append(float(state.T_j))
    history["reward"].append(float(compute_reward(state, params)))

    # On spec within the band the reward reads (``off_spec``), watched beyond it.
    err = abs(float(state.T) - float(state.target_T))
    band = params.T_band
    status = rk.NOMINAL if err <= band else (rk.WATCH if err <= 2 * band else rk.ALARM)
    Caf, activity, cooling = _now(state, params)
    status_text = None
    if not cooling:
        status, status_text = rk.ALARM, "COOLING WATER LOST"
    span = _T_HI - _T_LO
    water = (float(state.F_w) - params.Fw_min) / (params.Fw_max - params.Fw_min)
    feed = (float(state.q) - params.q_min) / (params.q_max - params.q_min)
    conv = rk.clamp01((Caf - float(state.C_a)) / Caf)

    gauges = [
        rk.Gauge(
            "T REACTOR",
            f"{float(state.T):.2f} K",
            (float(state.T) - _T_LO) / span,
            rk.ORANGE,
            target_frac=(float(state.target_T) - _T_LO) / span,
            limit_frac=(params.T_trip - _T_LO) / span,
        ),
        rk.Gauge(
            "SETPOINT",
            f"{float(state.target_T):.2f} K",
            (float(state.target_T) - _T_LO) / span,
            rk.DIM,
        ),
        rk.Gauge(
            "T JACKET",
            f"{float(state.T_j):.1f} K",
            (float(state.T_j) - _T_LO) / span,
            rk.BLUE,
        ),
        rk.Gauge(
            "WATER", f"{float(state.F_w) / 60.0:.0f} g/s", rk.clamp01(water), rk.CYAN
        ),
        rk.Gauge(  # q is L/min, rho g/L
            "FEED",
            f"{float(state.q) * params.rho / 60.0:.0f} g/s",
            rk.clamp01(feed),
            rk.TEAL,
        ),
        rk.Gauge("CONVERSION", f"{conv * 100:.1f} %", conv, rk.AMBER, hidden=True),
        rk.Gauge(
            "CATALYST", f"{activity * 100:.0f} %", activity, rk.PURPLE, hidden=True
        ),
        rk.cost_gauge(history["reward"], params),
    ]

    strip = rk.Strip(
        history["t"],
        [
            rk.Series(history["T"], "T", rk.ORANGE, fill_to=history["target"]),
            rk.Series(
                history["target"], "setpoint", "white", ls="--", lw=1.0, alpha=0.6
            ),
            rk.Series(
                [t + band for t in history["target"]],
                f"band ±{band:g} K",
                rk.DIM,
                ls=":",
                lw=1.0,
            ),
            rk.Series(
                [t - band for t in history["target"]], "_", rk.DIM, ls=":", lw=1.0
            ),
        ],
        ylabel="T  [K]",
        xlabel="minutes",
    )
    fig = rk.frame(
        title="CSTR  —  JACKETED  REACTOR",
        step=step,
        elapsed_s=step * params.delta_t * 60.0,
        schematic=lambda ax: _draw_reactor(ax, state, params),
        schematic_title="REACTOR",
        gauges=gauges,
        strips=[strip],
        status=status,
        status_text=status_text,
        subtitle="exothermic first-order reaction  ·  cooling water and feed are the inputs",
    )
    return rk.finish(fig), history


_render = rk.make_render_hook(render_cstr, HISTORY_KEYS)
