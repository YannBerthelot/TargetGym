"""The formation expert's wingmen in the lead's turns (owner, 2026-12-08:
"Recipe turn entry, else park").

Contract, from CNATRA TW-4's *Primary Formation*, "Turns Into Wing" and "Turns
Away From Wing (VMC)" (formation/PHYSICS.md, [TW-4]):
- A wingman on the inside of the lead's turn matches the lead's bank and rolls
  "about the Lead's longitudinal axis", lowering the nose and reducing power:
  it keeps its place in the lead's wing plane, so a slot ``L`` out sits
  ``L sin(bank)`` below the lead's level, 11 m for a 22 m slot at the parade
  turn's 30 deg.
- A wingman on the outside rotates about its own axis and keeps the lead on
  its horizon: it stays at its slot's height.
- In level flight neither moves: the slot is the task's.
The lead's bank is read off its turn, ``tan(bank) = V w / g``, a coordinated
turn (formation/PHYSICS.md, validation targets).
"""

import jax
import numpy as np
import pytest

import target_gym as tg


def _turns(seed=101, steps=300):
    """Per step: the lead's bank, each wingman's slot side and its height above
    its slot in the lead's level frame; on the scored configuration with the
    shipped expert."""
    env, params = tg.make("formation")
    expert = tg.make_expert("formation")

    def run(key):
        k0, k1 = jax.random.split(key)
        obs, state = env.reset_env(k0, params)

        def body(carry, k):
            obs, state, mem = carry
            action, mem = expert.step(mem, obs)
            obs, state, _, _, info = env.step_env(k, state, action, params)
            up = state.wingmen.z - state.lead.z - state.slot_up
            return (obs, state, mem), (
                state.lead.phi,
                state.slot_right,
                up,
                info["tripped"],
            )

        return jax.lax.scan(
            body, (obs, state, expert.reset()), jax.random.split(k1, steps)
        )[1]

    return [np.asarray(x) for x in jax.jit(run)(jax.random.PRNGKey(seed))]


@pytest.mark.medium
def test_in_a_steady_turn_the_inside_wingman_steps_down_and_the_outside_one_stays_level():
    bank, side, up, tripped = _turns()
    assert not tripped.any()
    # Steady in the parade turn: the lead banked past 25 deg for the last 5 s.
    steady = np.array(
        [
            i >= 5 and np.all(np.abs(bank[i - 5 : i + 1]) > np.deg2rad(25))
            for i in range(len(bank))
        ]
    )
    assert steady.sum() >= 20
    # Positive bank turns toward minus the right axis, so a wingman is inside
    # when its slot's side is against the bank's sign.
    inside = np.sign(side[steady]) == -np.sign(bank[steady])[:, None]
    drop = np.abs(side[steady]) * np.sin(np.abs(bank[steady]))[:, None]
    stepped = -up[steady] / drop
    # The hold tracks its reference to a few metres; the procedure's step-down
    # is 11 to 22 m here, so half to one and a half of it, at the median.
    assert 0.5 < np.median(stepped[inside]) < 1.5
    assert abs(np.median(stepped[~inside])) < 0.5
