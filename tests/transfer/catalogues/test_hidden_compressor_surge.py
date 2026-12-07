"""compressor_surge's hidden deviation D3: the plenum's gas at discharge
temperature.

Contract (compressor_surge/PHYSICS.md, D3; ``transfer/hidden/compressor_surge.py``):
the plenum holds gas compressed from suction, at least as warm as isentropic
compression makes it, so its speed of sound, and with it the Helmholtz
frequency, is higher than at suction temperature: about 4 % on the peak, where
D3's own test asks for at least 3 %. ``plenum_heating`` is the share of the
isentropic rise the plenum carries; at 0 the plant is the design model bit for
bit.

The frequency is read as in tests/compressor_surge/test_compressor_surge_physics.py:
from the one-step Jacobian of the (m_c, dp) block at an equilibrium on the
peak, with the drive and valve held. A speed of sound goes as the square root
of the temperature (ideal gas), and the pair's modulus as the speed of sound.
"""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import target_gym as tg
from target_gym.compressor_surge.env import (
    N_DEMAND_BLOCKS,
    N_SETPOINT_BLOCKS,
    VALVE_HISTORY,
    CompressorSurgeState,
    characteristic,
    consumer_flow,
    recycle_flow,
    suction_density,
    surge_flow_per_speed,
)
from target_gym.compressor_surge.env_jax import CompressorSurge
from target_gym.transfer.hidden import widen
from target_gym.transfer.hidden.compressor_surge import (
    DischargePlenumCompressor,
    PlenumParams,
)

try:
    from jax import enable_x64
except ImportError:  # JAX 0.6
    from jax.experimental import enable_x64

#: U.S. Standard Atmosphere 1976, sea level: the speed of sound at suction.
ISA_SOUND_SPEED = 340.294  # m/s


@pytest.mark.parametrize("traced", [True, False])
def test_no_heating_is_the_design_model_bit_for_bit(same_as_design, traced):
    design, params = tg.make("compressor_surge")
    actions = jax.random.uniform(jax.random.PRNGKey(1), (24, 2), minval=-1, maxval=1)
    hidden = widen(params, PlenumParams)
    same_as_design(design, params, DischargePlenumCompressor(), hidden, actions, traced)


def _peak(params):
    """(u, m_c, dp): the consumer opening, flow and pressure of the equilibrium
    on the peak at rated speed with the recycle shut."""
    rho, U = suction_density(params), params.U_r
    m = float(surge_flow_per_speed(params))
    dp = rho * U**2 * float(characteristic(2.0 * params.W, params, np))
    u = (m - float(recycle_flow(dp, 0.0, params, np))) / float(
        consumer_flow(dp, 1.0, params, np)
    )
    return u, m, dp


def _modulus(env, params):
    """|lambda| of the (m_c, dp) block's oscillating pair, lambda = ln(mu) / dt
    for the eigenvalues mu of ``env.step_env``'s one-step Jacobian on the peak."""
    u, m, dp = _peak(params)
    with enable_x64():
        f64 = functools.partial(jnp.asarray, dtype=jnp.float64)
        state = CompressorSurgeState(
            time=jnp.asarray(0, jnp.int32),
            m_c=f64(m),
            dp=f64(dp),
            N=f64(1.0),
            N_ramp=f64(1.0),
            x=f64(0.0),
            demand_dev=f64(0.0),
            phi_min=f64(2.0 * params.W),
            setpoint_levels=f64(np.full(N_SETPOINT_BLOCKS, 24.0e3)),
            demand_levels=f64(np.full(N_DEMAND_BLOCKS, u)),
            block_clock=jnp.asarray(0, jnp.int32),
            valve_cmds=f64(np.zeros(VALVE_HISTORY)),
        )
        N_raw = 2.0 * (1.0 - params.N_min) / (params.N_max - params.N_min) - 1.0
        action = jnp.array([N_raw, -1.0], jnp.float64)
        key = jax.random.PRNGKey(0)

        def f(y):
            s = env.step_env(key, state.replace(m_c=y[0], dp=y[1]), action, params)[1]
            return jnp.stack([s.m_c, s.dp])

        J = np.asarray(jax.jacfwd(f)(jnp.array([m, dp], jnp.float64)))
    lam = np.log(np.linalg.eigvals(J).astype(complex)) / params.delta_t
    return abs(lam[np.argmax(lam.imag)])


def test_the_helmholtz_frequency_sees_the_discharge_temperature():
    _, params = tg.make("compressor_surge")
    params = params.replace(line_shift_max=0.0)
    hot = widen(params, PlenumParams, plenum_heating=1.0)
    _, _, dp = _peak(params)
    # Isentropic discharge: T = T01 (p2 / p1)^((gamma - 1) / gamma).
    ratio = (1.0 + dp / params.P01) ** ((params.gamma - 1.0) / params.gamma)
    design = _modulus(CompressorSurge(), params)
    heated = _modulus(DischargePlenumCompressor(), hot)
    suction = ISA_SOUND_SPEED * math.sqrt(params.A_c / (params.V_p * params.L_c))
    assert heated >= 1.03 * suction
    np.testing.assert_allclose(heated / design, math.sqrt(ratio), rtol=2e-3)
