"""overhead_crane's hidden deviation D1, the payload on its rigging.

Contract (overhead_crane/PHYSICS.md, D1; REALITY.md [P229], US 8,235,229 B2):
the rope of the observed length carries the hook, and the payload hangs
``rigging`` metres below it, ``mass_ratio`` times the hook's mass, a double
pendulum. Its small swings are the two modes of the textbook double pendulum,
whose frequencies solve m1 L1 L2 w^4 - (m1 + m2) g (L1 + L2) w^2
+ (m1 + m2) g^2 = 0; on a 6 m crane the patent finds the long mode between
0.2040 and 0.2521 Hz. The camera reads the rope's angle to the hook; the score
and the trip read the payload. At no rigging the plant is the design model bit
for bit.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym.transfer.hidden import widen
from target_gym.transfer.hidden.overhead_crane import RiggedCrane, RiggedParams

G = 9.81
STEP_PRICE = 68080.0 / 2080.0 * 0.05 / 3600.0


@pytest.mark.parametrize("traced", [True, False])
def test_no_rigging_is_the_design_model_bit_for_bit(same_as_design, traced):
    design, params = tg.make("overhead_crane")
    # An off-centre pick, so the swing and the camera's noise both move.
    params = params.replace(swing=(0.05, 0.2))
    actions = jax.random.uniform(jax.random.PRNGKey(1), (40, 1), minval=-1, maxval=1)
    hidden = widen(params, RiggedParams)
    same_as_design(design, params, RiggedCrane(), hidden, actions, traced)


def _plant(L, l2, ratio=0.27):
    p = widen(tg.make("overhead_crane")[1], RiggedParams, rigging=l2, mass_ratio=ratio)
    return p.replace(sensor_noise_scale=0.0, damping_ratio=0.0, rope=(L, L))


def _at(env, p, **fields):
    _, s = env.reset_env(jax.random.PRNGKey(0), p)
    return s.replace(**{k: jnp.float32(v) for k, v in fields.items()})


def _long_mode(L1, L2, ratio):
    """The textbook's slower mode, rad/s, per unit hook mass."""
    m1, m2 = 1.0, ratio
    w2 = np.roots([m1 * L1 * L2, -(m1 + m2) * G * (L1 + L2), (m1 + m2) * G**2])
    return float(np.sqrt(w2.min()))


def test_the_long_mode_swings_at_the_textbook_period_inside_the_patents_band():
    L1, L2, R = 3.7, 2.3, 0.27  # a 6 m crane, the patent's rigging and payload
    w = _long_mode(L1, L2, R)
    assert 0.2040 <= w / (2 * np.pi) <= 0.2521
    # Start in that mode alone: linearised, (m1 + m2)(g - L1 w^2) A1 equals
    # m2 L2 w^2 A2, so the sling leads the rope by this ratio.
    a1 = 0.01
    a2 = a1 * (1 + R) * (G - L1 * w**2) / (R * L2 * w**2)
    env, p = RiggedCrane(), _plant(L1, L2, R)
    s = _at(env, p, theta=a1, theta2=a2, x=5.0, target=5.0)

    def body(s, _):
        _, s, *_ = env.step_env(jax.random.PRNGKey(1), s, jnp.zeros(1), p)
        return s, s.theta

    th = np.asarray(jax.lax.scan(body, s, None, length=600)[1], float)
    t = 0.05 * np.arange(1, th.size + 1)
    up = np.where((th[:-1] < 0) & (th[1:] >= 0))[0]
    crossings = t[up] - th[up + 1] * 0.05 / (th[up + 1] - th[up])
    np.testing.assert_allclose(np.diff(crossings), 2 * np.pi / w, atol=0.02)


def test_the_camera_reads_the_hook_and_the_score_the_payload():
    # The hook hangs straight on the spot; the payload's sling is swung 5 cm out
    # at its turning point, so the load's swing reaches past the 4 cm band.
    env, p = RiggedCrane(), _plant(4.0, 2.0)
    s = _at(env, p, x=5.0, target=5.0, theta2=float(np.arcsin(0.05 / 2.0)))
    assert float(env.get_obs(s, p)[3]) == 0.0
    np.testing.assert_allclose(float(env.compute_reward(s, p)), -STEP_PRICE, rtol=1e-5)
    still = _at(env, p, x=5.0, target=5.0)
    assert float(env.compute_reward(still, p)) == 0.0


def test_a_payload_swung_past_the_trip_distance_trips_with_the_hook_inside():
    env, p = RiggedCrane(), _plant(4.0, 2.3)
    s = _at(env, p, x=5.0, target=5.0, theta2=float(np.arcsin(0.6 / 2.3)))
    _, _, r, _, info = env.step_env(jax.random.PRNGKey(0), s, jnp.zeros(1), p)
    assert bool(info["tripped"])
    np.testing.assert_allclose(float(r), -(1200 + 6000) * STEP_PRICE, rtol=1e-5)
