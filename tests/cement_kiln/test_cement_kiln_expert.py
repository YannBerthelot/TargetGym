"""The kiln expert: a fuzzy supervisor on free lime over a burning-zone loop.

Contract, from Swain and Subudhi (1996), "Fuzzy logic based cement kiln
control", IE(I) Journal-EL 77, pp. 58-61 (a rule base run at a 2500 t/day dry
kiln), and kiln practice (not from the code):

* The supervisor reads free lime (LOW / OK / HIGH) and the kiln-speed trend
  (INCR / OK / DECR) and moves the burning-zone temperature setpoint by
  large / medium / small decreases, zero, or small / medium / large increases.
  Their rule block, rows free lime, columns speed INCR / OK / DECR:

      LOW   SINCR  MDECR  LDECR
      OK    MINCR  ZERO   MDECR
      HIGH  LINCR  MINCR  SDECR

* A loop on the burning-zone pyrometer holds that setpoint with fuel; kiln
  speed follows the measured feed so the bed depth stays put.
* Ours (the paper gives no breakpoints): triangles on the free-lime error with
  half-width ``b`` and on the speed's change over 5 min with half-width ``s``,
  shoulders beyond; the output sets are singletons at 1, 2, 3 steps of ``u``;
  min for AND and the centroid of the singletons. ``b`` and ``u`` are tuned on
  training seeds; ``s`` is the speed change one feed standard deviation
  causes.
"""

import json

import jax
import numpy as np
import pytest

import target_gym as tg
from target_gym.provenance import GAINS_PATH
from target_gym.registry import REGISTRY

P = REGISTRY["cement_kiln"].make_test_params()


def _obs(lime, target=1.2, speed=40.0, feed=None, T_bz=1765.0):
    feed = float(P.raw_meal_nominal) if feed is None else feed
    return np.array([lime, T_bz, 600.0, 900.0, feed, 50.0, speed, target], np.float32)


def _expert():
    expert = tg.make_expert("cement_kiln").host()
    expert.reset()
    return expert


def _setpoint_move(lime, trend):
    """The setpoint step, in units of ``u``, after five minutes of steady
    speed and then a speed change of ``trend`` half-widths ``s``."""
    expert = _expert()
    params = tg.make_expert("cement_kiln").params
    for _ in range(10):
        expert(_obs(1.2, speed=40.0))
    before = float(expert.state.sp_trim)
    expert(_obs(lime, speed=40.0 + trend * params.speed_halfwidth))
    return (float(expert.state.sp_trim) - before) / params.step


def _lime(level):
    """Free lime in pp at ``level`` half-widths from the setpoint: the 1.2 pp
    limit the observation reads, less the expert's margin (v1, 2026-12-05)."""
    p = tg.make_expert("cement_kiln").params
    return 1.2 - 100.0 * p.lime_margin + 100.0 * level * p.lime_halfwidth


@pytest.mark.parametrize(
    "lime, trend, move",
    [
        (-2, 2, 1.0),  # LOW, INCR: SINCR
        (-2, 0, -2.0),  # LOW, OK: MDECR
        (-2, -2, -3.0),  # LOW, DECR: LDECR
        (0, 2, 2.0),  # OK, INCR: MINCR
        (0, 0, 0.0),  # OK, OK: ZERO
        (0, -2, -2.0),  # OK, DECR: MDECR
        (2, 2, 3.0),  # HIGH, INCR: LINCR
        (2, 0, 2.0),  # HIGH, OK: MINCR
        (2, -2, -1.0),  # HIGH, DECR: SDECR
    ],
)
def test_the_rule_block_is_swain_and_subudhis(lime, trend, move):
    assert _setpoint_move(_lime(lime), trend) == pytest.approx(move, abs=1e-4)


def test_between_sets_the_centroid_interpolates():
    """Half a half-width high, speed steady: OK and HIGH at 0.5 each, so the
    centroid of ZERO (0) and MINCR (2) is 1."""
    assert _setpoint_move(_lime(0.5), 0) == pytest.approx(1.0, abs=1e-4)


def test_rules_fire_at_the_minimum_of_their_two_memberships():
    """Mamdani AND. Free lime a quarter half-width high (OK 0.75, HIGH 0.25)
    and the speed half a half-width up (OK 0.5, INCR 0.5): the four rules fire
    at 0.5, 0.5, 0.25 and 0.25 with ZERO, MINCR, MINCR and LINCR, so the
    centroid is (0 + 1 + 0.5 + 0.75) / 1.5 = 1.5 (a product would give
    1.375)."""
    assert _setpoint_move(_lime(0.25), 0.5) == pytest.approx(1.5, abs=1e-4)


def test_the_burning_zone_loop_follows_simc_for_its_step_test():
    m = json.loads(GAINS_PATH.read_text())["cement_kiln"]["model_inner"]
    k, tau, theta, tau_c = m["k"], m["tau"], m["theta"], m["tau_c"]
    Kc = tau / (k * (tau_c + theta))
    Ti = min(tau, 4.0 * (tau_c + theta))
    params = tg.make_expert("cement_kiln").params
    assert params.Kp_inner == pytest.approx(Kc, rel=1e-9)
    assert params.Ki_inner == pytest.approx(Kc / Ti, rel=1e-9)


def test_kiln_speed_follows_the_feed():
    """Bed depth held: rpm = rpm_nominal * feed / feed_nominal."""
    feed = 1.1 * float(P.raw_meal_nominal)
    a = _expert()(_obs(1.2, feed=feed))
    rpm = float(P.rpm_min) + 0.5 * (float(a[1]) + 1.0) * (
        float(P.rpm_max) - float(P.rpm_min)
    )
    assert rpm == pytest.approx(1.1 * float(P.rpm_nominal), rel=1e-5)


# Spec, stated before measuring: rule-based kiln control holds free lime to a
# few tenths of a percent. On held-out seeds, over the scored hold, the mean
# free-lime error from the expert's setpoint, the day's limit less its margin
# (v1, 2026-12-05), is under 0.25 pp on every seed, and nothing trips.
HELD_OUT = range(200, 210)


@pytest.mark.large
def test_free_lime_holds_on_held_out_seeds():
    from target_gym.eval import scored_burn_in

    spec = REGISTRY["cement_kiln"]
    env, p = spec.make_env(), spec.make_test_params()
    step = jax.jit(env.step_env)
    burn = scored_burn_in("cement_kiln", p)
    margin = 100.0 * tg.make_expert("cement_kiln").params.lime_margin  # pp
    for seed in HELD_OUT:
        expert = tg.make_expert("cement_kiln").host()
        expert.reset()
        key = jax.random.PRNGKey(seed)
        obs, state = env.reset_env(key, p)
        errors = []
        for t in range(int(p.max_steps_in_episode)):
            key, k = jax.random.split(key)
            obs, state, _, _, info = step(k, state, expert(np.asarray(obs)), p)
            assert not bool(info["tripped"])
            if t >= burn:
                o = np.asarray(obs)
                errors.append(abs(o[0] - (o[7] - margin)))
        assert np.mean(errors) < 0.25, f"seed {seed}: {np.mean(errors):.3f} pp"


def test_the_expert_holds_its_margin_under_the_days_limit():
    """v1 (owner, 2026-12-05): the observation's index 7 is the day's free-lime
    limit, and the expert's setpoint is the limit less its margin, placed by the
    zone rule. So an expert with margin m on limit L acts, step by step, as one
    with no margin on limit L - m."""
    import dataclasses

    from target_gym.cement_kiln.experts import make_cement_kiln_pid_controller

    ctrl = make_cement_kiln_pid_controller()
    margined = dataclasses.replace(ctrl.params, lime_margin=0.004)
    plain = dataclasses.replace(ctrl.params, lime_margin=0.0)

    def obs(lime, limit):  # float64, so the limits differ by the margin exactly
        feed = float(P.raw_meal_nominal)
        return np.array([lime, 1765.0, 600.0, 900.0, feed, 50.0, 40.0, limit])

    m1 = m2 = ctrl.init_state
    for lime in (1.9, 1.5, 1.4, 1.7):
        a1, m1 = ctrl.step(margined, m1, obs(lime, 1.8), np)
        a2, m2 = ctrl.step(plain, m2, obs(lime, 1.4), np)
        np.testing.assert_allclose(np.asarray(a1), np.asarray(a2), rtol=1e-12)


def _tuner():
    import importlib.util
    import pathlib

    path = (
        pathlib.Path(__file__).resolve().parents[2]
        / "scripts"
        / "tune_industrial_experts.py"
    )
    spec = importlib.util.spec_from_file_location("tune_industrial_experts", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_scaling_rule_is_half_the_ideal_band_and_jantzens_integrator():
    """docs/proposals/v1-cement-kiln.md, the expert's two scaling factors:
    half-width = half of the 1.0 to 1.5 % ideal band; from a step test fitted
    as k = -0.002 per K (free-lime fraction), tau = 1200 s, theta = 600 s, SIMC
    tight (tau_c = theta) gives Kc = 1200 / (0.002 x 1200) = 500 K per unit and
    tau_I = min(1200, 4 x 1200) = 1200 s, so K_I = 500 / 1200 K/s per unit, and
    step = K_I x 0.0025 x 30 / 2 = 0.015625 K a sample."""
    halfwidth, step = _tuner().kiln_scaling_rule(
        k=-0.002, tau=1200.0, theta=600.0, dt=30.0
    )
    assert halfwidth == pytest.approx(0.0025, rel=1e-12)
    assert step == pytest.approx(0.015625, rel=1e-9)
