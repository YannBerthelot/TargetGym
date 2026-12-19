"""Tests for the close-patrol (formation-keeping) environment."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from target_gym import PlanePatrol
from target_gym.patrol.env import (
    PatrolParams,
    check_is_terminal_patrol,
    clear_spawn,
    compute_reward_patrol,
    desired_slot_position,
    separation,
    slot_error,
    slot_error_vector,
)
from target_gym.patrol.experts import make_patrol_pid_controller

# ─── Reset ──────────────────────────────────────────────


class TestReset:
    def test_lead_starts_at_origin(self):
        env = PlanePatrol()
        _, state = env.reset(jax.random.PRNGKey(0))
        assert float(state.lead.x) == 0.0
        assert float(state.lead.y) == 0.0
        assert state.time == 0

    def test_follower_spawns_near_slot(self):
        # follower_spawn_noise is the only offset from the exact slot at reset
        env = PlanePatrol()
        params = env.default_params.replace(follower_spawn_noise=0.0)
        _, state = env.reset(jax.random.PRNGKey(1), params)
        assert float(slot_error(state)) == pytest.approx(0.0, abs=1e-3)

    def test_slots_randomized_across_seeds(self):
        env = PlanePatrol()
        _, s1 = env.reset(jax.random.PRNGKey(0))
        _, s2 = env.reset(jax.random.PRNGKey(123))
        assert float(s1.slot_back) != pytest.approx(float(s2.slot_back), abs=1e-3)


# ─── The spawn starts clear of the separation ───────────
#
# Contract (owner, 2026-12-05, "Fix now, test first"): no follower starts inside
# the separation, whatever the draw. A spawn is the slot plus the drawn offset,
# unless that would put it nearer the lead than the separation plus one spawn
# sigma; then the offset is shortened along its own direction to that distance.
# Before, 2 resets in 4,096 started inside 56 ft and tripped at step 0
# (v1 probe, seeds 10000160 and 10000471).


def _clearance(params):
    return params.min_separation + params.follower_spawn_noise


def _nearest_slot(params):
    """The scored slot nearest the lead: its shortest back and side, level."""
    return params.replace(
        slot_back_range=(params.slot_back_range[0],) * 2,
        slot_right_range=(params.slot_right_range[0],) * 2,
        slot_up_range=(0.0, 0.0),
    )


class TestSpawnClearance:
    def test_no_reset_starts_inside_the_separation(self):
        env = PlanePatrol()
        params = env.default_params
        keys = jax.random.split(jax.random.PRNGKey(20261205), 4096)
        states = jax.vmap(lambda k: env.reset_env(k, params)[1])(keys)
        assert float(jax.vmap(separation)(states).min()) >= _clearance(params) - 1e-3

    def test_no_reset_starts_inside_the_separation_at_the_nearest_slot(self):
        env = PlanePatrol()
        params = _nearest_slot(env.default_params)
        keys = jax.random.split(jax.random.PRNGKey(7), 1024)
        states = jax.vmap(lambda k: env.reset_env(k, params)[1])(keys)
        assert float(jax.vmap(separation)(states).min()) >= _clearance(params) - 1e-3

    def test_a_follower_re_forming_after_a_trip_starts_clear(self):
        env = PlanePatrol()
        # A follower flown into the lead trips; the step returns the restart.
        params = _nearest_slot(env.default_params)
        _, state = env.reset_env(jax.random.PRNGKey(3), params)
        state = state.replace(follower=state.lead.replace(x=state.lead.x - 5.0))
        keys = jax.random.split(jax.random.PRNGKey(11), 1024)
        step = jax.vmap(lambda k: env.step_env(k, state, jnp.zeros(3), params))
        _, restarted, _, _, info = step(keys)
        assert bool(np.all(np.asarray(info["tripped"])))
        assert float(jax.vmap(separation)(restarted).min()) >= _clearance(params) - 1e-3

    def test_a_spawn_already_clear_is_the_drawn_one(self):
        slot, lead = jnp.array([-40.0, 20.0, 0.0]), jnp.zeros(3)
        noise = jnp.array([-3.0, 4.0, 1.0])  # away from the lead
        np.testing.assert_array_equal(
            np.asarray(clear_spawn(slot, lead, noise, 27.0)), np.asarray(slot + noise)
        )

    def test_a_spawn_too_near_is_moved_back_along_its_offset_to_the_clearance(self):
        slot, lead = jnp.array([-34.0, 17.0, 0.0]), jnp.zeros(3)
        noise = jnp.array([20.0, -9.0, 2.0])  # most of the way to the lead
        p = np.asarray(clear_spawn(slot, lead, noise, 27.0))
        assert np.linalg.norm(p) == pytest.approx(27.0, abs=1e-3)
        moved = p - np.asarray(slot)
        k = moved @ np.asarray(noise) / (np.asarray(noise) @ np.asarray(noise))
        assert 0.0 < k < 1.0
        np.testing.assert_allclose(moved, k * np.asarray(noise), atol=1e-4)


# ─── Slot geometry ──────────────────────────────────────


class TestSlotGeometry:
    def test_slot_error_zero_at_slot(self):
        env = PlanePatrol()
        params = env.default_params.replace(follower_spawn_noise=0.0)
        _, state = env.reset(jax.random.PRNGKey(4), params)
        eb, er, eu = (float(v) for v in slot_error_vector(state))
        assert eb == pytest.approx(0.0, abs=1e-2)
        assert er == pytest.approx(0.0, abs=1e-2)
        assert eu == pytest.approx(0.0, abs=1e-2)

    def test_desired_slot_offset_is_behind_lead(self):
        # With a due-east lead (heading 0) and pure back-slot, the slot sits
        # behind the lead at lower x.
        env = PlanePatrol()
        params = env.default_params
        _, state = env.reset(jax.random.PRNGKey(0), params)
        state = state.replace(
            lead=state.lead.replace(x=0.0, y=0.0, psi=0.0),
            slot_back=200.0,
            slot_right=0.0,
            slot_up=0.0,
        )
        sx, sy, sz = (float(v) for v in desired_slot_position(state))
        assert sx == pytest.approx(-200.0, abs=1e-3)
        assert sy == pytest.approx(0.0, abs=1e-3)


# ─── Step / reward / termination ────────────────────────


class TestStep:
    def test_reward_near_one_in_slot(self):
        env = PlanePatrol()
        params = env.default_params.replace(follower_spawn_noise=0.0, reward_version=1)
        _, state = env.reset(jax.random.PRNGKey(2), params)
        r = float(compute_reward_patrol(state, params))
        assert r == pytest.approx(1.0, abs=1e-2)

    def test_collision_terminates_with_penalty(self):
        env = PlanePatrol()
        params = env.default_params
        _, state = env.reset(jax.random.PRNGKey(0), params)
        # Place the follower on top of the lead.
        state = state.replace(
            follower=state.follower.replace(
                x=state.lead.x, y=state.lead.y, z=state.lead.z
            )
        )
        assert float(separation(state)) < params.min_separation
        terminated, _ = check_is_terminal_patrol(state, params)
        assert bool(terminated)
        # Version 1 punished a collision by ending the episode: every remaining
        # step was forgone, and the per-step reward was non-negative, so a
        # short episode could never beat a long one.
        assert (
            0.0
            <= float(compute_reward_patrol(state, params.replace(reward_version=1)))
            <= 1.0
        )
        # Version 2 is a cost, so a terminal state must itself cost more than
        # any step in the envelope, or crashing would read as an improvement.
        assert float(compute_reward_patrol(state, params)) <= -params.failure_cost

    def test_lost_formation_terminates(self):
        env = PlanePatrol()
        params = env.default_params
        _, state = env.reset(jax.random.PRNGKey(0), params)
        state = state.replace(follower=state.follower.replace(x=state.lead.x + 5000.0))
        terminated, _ = check_is_terminal_patrol(state, params)
        assert bool(terminated)


# ─── Expert behaviour ───────────────────────────────────


class TestExpert:
    def _settled_error(self, turn_rate, seed, n=1500):
        env = PlanePatrol()
        params = env.default_params.replace(
            max_steps_in_episode=n, lead_turn_rate_range=(turn_rate, turn_rate)
        )
        ctrl = make_patrol_pid_controller()
        pid0 = ctrl.init_state
        obs, state = env.reset(jax.random.PRNGKey(seed), params)

        def step(carry, _):
            obs, state, pid = carry
            action, pid = ctrl.act(pid, obs)
            obs, state, r, done, _ = env.step_env(
                jax.random.PRNGKey(seed), state, action, params
            )
            return (obs, state, pid), (slot_error(state), separation(state))

        _, (errs, seps) = jax.lax.scan(step, (obs, state, pid0), None, length=n)
        return float(jnp.mean(errs[-500:])), float(jnp.min(seps))

    @pytest.mark.parametrize(
        "turn",
        [
            0.0,
            0.002,
            # The lead's hardest turn, which used to settle 78 m from the
            # slot against a 60 m tolerance and was an xfail. The follower now
            # feeds the lead's turn rate forward, so the offset that was
            # exactly linear in that rate -- 25.9 m per 0.001 rad/step -- is
            # gone, and this settles at 2.4 m, against a reward precision floor
            # of 3 m. Kept parametrised at the extreme because that is the case
            # that exposed the missing term.
            -0.003,
            0.003,
            # The route's hardest leg since PR 7b.
            -0.03,
            0.03,
        ],
    )
    def test_expert_holds_formation(self, turn):
        # Averaged over a few seeds, the tuned expert holds the slot well
        # within the reward tolerance and never collides.
        settled = np.mean([self._settled_error(turn, s)[0] for s in range(3)])
        assert settled < PatrolParams().slot_tolerance

    def test_expert_never_collides(self):
        min_sep = min(self._settled_error(0.002, s)[1] for s in range(3))
        assert min_sep > PatrolParams().min_separation


def test_retuning_the_heading_expert_leaves_the_scripted_lead_alone(monkeypatch):
    """The lead is part of the plant: it flies the 3D heading gains as tuned
    on 2026-11-03, held as task constants, so a retune of the 3D heading
    expert (pid_gains.json's ``plane3d_heading``) does not change it."""
    from target_gym.experts import pid

    def lead_after_two_steps():
        env = PlanePatrol()
        params = env.default_params
        _, state = env.reset_env(jax.random.PRNGKey(0), params)
        for t in range(2):
            _, state, *_ = env.step_env(
                jax.random.PRNGKey(t), state, jnp.zeros(3), params
            )
        return state.lead

    before = lead_after_two_steps()
    gains = pid.load_gains()
    retuned = {**gains, "plane3d_heading": {**gains["plane3d_heading"], "power": 0.9}}
    monkeypatch.setattr(pid, "load_gains", lambda: retuned)
    after = lead_after_two_steps()
    for a, b in zip(jax.tree.leaves(before), jax.tree.leaves(after)):
        np.testing.assert_array_equal(a, b)
