"""Wrappers for training: the Gymnasium API, the measured reward, the scored
objective as a reward, and a per-episode draw over a task's scenarios.

- :class:`GymnasiumEnv`: a task behind the stateful Gymnasium API
  (``target_gym.make_gymnasium(name)`` builds one).
- :func:`MeasuredReward`: the reward a learner trains on,
  ``info["measured_reward"]`` (docs/rl-protocol.md, section 2), on a gymnax
  environment or a Gymnasium one.
- :class:`ScoredReward`: a reward whose undiscounted return over an episode is
  the scored objective: unscored steps give nothing, and the store's value lost
  across the scored window is charged at its last step.
- :func:`make_mix`: a task whose every episode draws its scenario by the
  score's weights, as gymnax environment and parameters.
- :func:`make_training`: the three above in one call, what a learner trains
  on by docs/rl-protocol.md section 2.
- :class:`MultiAgentEpisodes`: the multi-agent formation's step with a
  truncation flag and each agent's final observation.

Every wrapper here keeps the true reward of the step as ``info["raw_reward"]``,
in the task's own units, whatever their order, and ``ScaledEnv``
(``target_gym.scaled``) does the same. Outside every fingerprint
(``provenance``): a change here stales no record.
"""

import warnings
from typing import Any, Callable, NamedTuple, Optional, Type

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from flax import serialization, struct
from gymnasium import spaces
from gymnax.environments import environment
from gymnax.wrappers.purerl import GymnaxWrapper

from target_gym.base import EnvParams

__all__ = [
    "GymnasiumEnv",
    "MeasuredReward",
    "MixParams",
    "MixState",
    "MultiAgentEpisodes",
    "ScenarioMix",
    "ScoredReward",
    "ScoredState",
    "Window",
    "make_mix",
    "make_training",
    "scored_window",
]


class GymnasiumEnv(gym.Env):
    """A JAX environment behind the stateful Gymnasium API.

    Build it with ``target_gym.make_gymnasium(name)``, which passes the scored
    parameters. ``env_params=None`` falls back to ``jax_env.default_params``.

    Seeds: ``reset(seed=s)`` starts the episode from the key
    ``jax.random.split(jax.random.PRNGKey(s))[1]``, and each later reset and
    step splits a fresh key from it. An unseeded first reset draws its key from
    Gymnasium's ``np_random``, seeded from the operating system's entropy, so
    copies made apart (``gymnasium.vector.SyncVectorEnv`` reset with no seed)
    start in different worlds. A Gymnasium seed does not name the episode
    ``tg.score`` runs on that seed: the score builds its keys apart
    (``benchmark.seed_keys``), on its own parameters, and reads its own window.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(
        self,
        jax_env,
        env_params: Optional[EnvParams] = None,
        render_mode: Optional[str] = None,
    ):
        super().__init__()
        self.jax_env = jax_env
        self.render_mode = render_mode

        # Infer observation shape
        self.obs_shape = getattr(self.jax_env, "obs_shape", None)
        if self.obs_shape is None:
            obs, _ = self.jax_env.reset_env(
                jax.random.PRNGKey(0), getattr(self.jax_env, "default_params", None)
            )
            self.obs_shape = np.array(obs).shape

        # Observation space
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=self.obs_shape, dtype=np.float32
        )

        # Action space
        if hasattr(self.jax_env, "action_space"):
            action_space = self.jax_env.action_space()
            self.action_space = spaces.Box(
                low=np.broadcast_to(action_space.low, action_space.shape),
                high=np.broadcast_to(action_space.high, action_space.shape),
                shape=action_space.shape,
                dtype=np.float32,
            )
        else:
            # Default fallback
            self.action_space = spaces.Box(
                low=np.array([0.0, -1.0]),
                high=np.array([1.0, 1.0]),
                shape=(2,),
                dtype=np.float32,
            )

        # Compiled once. Called as plain Python, a task's sub-step loops are
        # rebuilt and compiled again on every step, and JAX keeps each program.
        self._step = jax.jit(self.jax_env.step_env)

        # Internal state
        self.state = None
        self.env_params = (
            env_params
            if env_params is not None
            else getattr(self.jax_env, "default_params", None)
        )
        self.frames = []
        self.screen = None
        self.clock = None
        # Set by the first reset: from its seed, or from ``np_random``.
        self.key = None

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        # Seeds Gymnasium's ``np_random``, which the API promises after a
        # seeded reset. The dynamics draw from ``self.key`` alone.
        super().reset(seed=seed)
        if seed is not None:
            self.key = jax.random.PRNGKey(seed)
        elif self.key is None:
            # Unseeded, ``np_random`` is seeded from the system's entropy, so
            # two copies do not replay one world.
            self.key = jax.random.PRNGKey(int(self.np_random.integers(2**31 - 1)))
        # A fresh subkey per call, so unseeded episodes start differently.
        self.key, key = jax.random.split(self.key)
        obs, self.state = self.jax_env.reset_env(key, self.env_params)
        self.frames = []
        self.screen = None
        self.clock = None
        return np.array(obs, dtype=np.float32), {}

    def is_terminated(self, *args, **kwargs):
        return self.jax_env.is_terminated(*args, **kwargs)

    def is_truncated(self, *args, **kwargs):
        return self.jax_env.is_truncated(*args, **kwargs)

    def step(self, action: np.ndarray):
        self.key, key = jax.random.split(self.key)
        obs, new_state, reward, terminated, info = self._step(
            key,
            self.state,
            jnp.array(action, dtype=jnp.float32),
            self.env_params,
        )
        self.state = new_state
        # `step_env` reports natural termination only; the time limit is the
        # env's `is_truncated`, which Gymnasium wants apart.
        truncated = self.jax_env.is_truncated(new_state, self.env_params)
        # NumPy like the rest of the step: Gymnasium compares info leaves as
        # NumPy or Python values. A state dataclass with an array field cannot
        # be compared with ``==``, so the state goes out as a plain dict.
        info = jax.tree_util.tree_map(np.asarray, info)
        info["last_state"] = serialization.to_state_dict(info["last_state"])
        return (
            np.array(obs, dtype=np.float32),
            float(reward),
            bool(terminated),
            bool(truncated),
            info,
        )

    def render(self):
        frames, self.screen, self.clock = self.jax_env.render(
            self.screen, self.state, self.env_params, self.frames, self.clock
        )
        self.frames = frames

        if self.render_mode == "human":
            # Only renderers that open a pygame window hand a screen back.
            # Pumping an uninitialised video system raises, so an environment
            # with no window is not asked about its events.
            if self.screen is not None:
                import pygame

                pygame.event.pump()
                if self.clock:
                    self.clock.tick(self.metadata["render_fps"])
            return None
        elif self.render_mode in ["rgb_array", "rgb_array_list"]:
            return self.frames[-1] if self.frames else None

    def save_video(
        self,
        select_action: Callable,
        folder: str = "videos",
        episode_index: int = 0,
        FPS: int = 60,
        format: str = "mp4",
        seed: Optional[int] = None,
    ):
        return self.jax_env.save_video(
            select_action,
            seed if seed is not None else 0,
            self.env_params,
            folder=folder,
            episode_index=episode_index,
            FPS=FPS,
            format=format,
        )


def _class_wrapper(jax_env_class: Type) -> Type[GymnasiumEnv]:
    class GymWrapperJaxEnv(GymnasiumEnv):
        def __init__(
            self,
            render_mode: Optional[str] = None,
            env_params: Optional[EnvParams] = None,
            **jax_env_kwargs,
        ):
            super().__init__(jax_env_class(**jax_env_kwargs), env_params, render_mode)

    return GymWrapperJaxEnv


def gym_wrapper_factory(jax_env_class: Type) -> Type[GymnasiumEnv]:
    """Deprecated: use ``target_gym.make_gymnasium(name)``, which also sets the
    scored parameters."""
    warnings.warn(
        "gym_wrapper_factory is deprecated; use target_gym.make_gymnasium(name)",
        DeprecationWarning,
        stacklevel=2,
    )
    return _class_wrapper(jax_env_class)


# ---------------------------------------------------------------------------
# The measured reward
# ---------------------------------------------------------------------------


def _with_raw(info, reward):
    """``info`` with the step's true reward kept as ``raw_reward``, unless a
    wrapper further in has already kept it."""
    return {**info, "raw_reward": info.get("raw_reward", reward)}


def _measured(out):
    *head, info = out
    info = _with_raw(info, head[2])
    head[2] = info["measured_reward"]
    return (*head, info)


class _ForwardingWrapper(GymnaxWrapper):
    def __getattr__(self, name):
        # Ajax slides its auto-reset under this layer, and copies it before
        # ``_env`` is set; a copy asks for dunders first.
        if name == "_env" or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self._env, name)


class _GymnaxMeasured(_ForwardingWrapper):
    def step_env(self, key, state, action, params):
        return _measured(self._env.step_env(key, state, action, params))

    def step(self, key, state, action, params=None):
        return _measured(self._env.step(key, state, action, params))


class _GymnasiumMeasured(gym.Wrapper):
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info = _with_raw(info, reward)
        return obs, float(info["measured_reward"]), terminated, truncated, info


def MeasuredReward(env):
    """``env`` with ``info["measured_reward"]`` as its reward: the cost a plant
    computes from its own sensors, which a learner trains on (docs/rl-protocol.md,
    section 2). ``tg.score`` reads the true reward, kept as
    ``info["raw_reward"]``. cstr's measured reward is an exception: it still
    reads the reactant concentration and the feed strength, which the plant
    does not measure.

    ``env`` is ``tg.make``'s gymnax environment (``reset``/``step`` with a key
    and params, jittable) or a Gymnasium one (``tg.make_gymnasium``)::

        env, params = tg.make("cstr")
        env = MeasuredReward(env)            # gymnax: jit, vmap, scan
        gym_env = MeasuredReward(tg.make_gymnasium("cstr"))
    """
    if isinstance(env, gym.Env):
        return _GymnasiumMeasured(env)
    return _GymnaxMeasured(env)


# ---------------------------------------------------------------------------
# The scored objective as a reward
# ---------------------------------------------------------------------------


class Window(NamedTuple):
    """The steps a score reads of an episode, and its edge charge
    (``evaluation.Evaluation``'s fields): the first ``unscored_steps`` are
    not read, then ``scored_steps`` are (the rest of the episode when None).
    ``edge_charge`` names the environment's method valuing its store, charged
    for what it lost across the window and credited for a gain with
    ``edge_credit``."""

    unscored_steps: int = 0
    scored_steps: Optional[int] = None
    edge_charge: Optional[str] = None
    edge_credit: bool = False


def scored_window(name: str) -> Window:
    """Task ``name``'s :class:`Window` as ``tg.score`` reads it: its declared
    evaluation, or, for a task scored on runs (the reactor), the whole episode
    with the run's edge charge valued from the reset. The reactor's score reads
    seven-day runs of its stream pinned to each scenario
    (``scoring_runs.stream``), while ``tg.make`` and :func:`make_mix` give
    one-day episodes, so this window over those episodes stands in for a
    scored run and is not one."""
    from target_gym import evaluation, registry, scoring_runs

    if name in scoring_runs.PROTOCOLS:
        p = scoring_runs.PROTOCOLS[name]
        return Window(0, None, p.edge_charge, p.edge_credit)
    ev = evaluation.of(registry.get(name))
    return Window(ev.unscored_steps, ev.scored_steps, ev.edge_charge, ev.edge_credit)


@struct.dataclass
class ScoredState:
    """The wrapped environment's state, the steps taken in the episode, and
    the store's value where the scored window starts."""

    env_state: Any
    steps: jax.Array
    start_value: jax.Array

    @property
    def time(self):
        return self.env_state.time


class ScoredReward(environment.Environment):
    """``env`` with a reward whose undiscounted return over an episode is minus
    the scored objective in total form: the scored window's length times the
    cost ``tg.score`` reads of the episode (``evaluation.episode_cost``). On
    the reactor, scored on seven-day runs of its stream, the episode is a
    stand-in for a run (:func:`scored_window`).

    - Steps outside the scored window (a burn-in, a tail after it) give 0;
      ``mask_unscored=False`` keeps their reward.
    - At the window's last step, or where the episode ends inside it, the
      store's value lost across the window is charged (and a gain credited
      where the task credits one), read on the true state as the score reads it.
    - A trip's charge is in the step's reward already, as in the score; a trip
      in an unscored step is masked with it.

    The window is task ``name``'s (:func:`scored_window`), or ``evaluation``
    (an ``evaluation.Evaluation`` or a :class:`Window`). The same shaping is
    applied to ``info["measured_reward"]``, so ``MeasuredReward`` and
    ``ScaledEnv`` may sit on either side; the charge is divided by the reward
    scale of a ``ScaledEnv`` inside. The charge is valued on the true state,
    as in the score, so the shaped measured reward is not computed from
    readings alone: hvac's charge reads its building mass temperature, which
    has no reading. ``info["edge_charge"]`` is the charge, and
    ``info["scored_step"]`` whether the step is in the window.

    The window counts steps from the reset, so an episode should be the task's
    own (``tg.make``, or :func:`make_mix`). It is a gymnax environment:
    ``step`` auto-resets as gymnax's does.
    """

    def __init__(
        self,
        env,
        name: Optional[str] = None,
        evaluation=None,
        mask_unscored: bool = True,
    ):
        if (name is None) == (evaluation is None):
            raise ValueError("give either the task's name or an evaluation")
        w = scored_window(name) if evaluation is None else evaluation
        self._env = env
        self.window = Window(
            w.unscored_steps, w.scored_steps, w.edge_charge, w.edge_credit
        )
        self.mask_unscored = mask_unscored
        self._store = None if w.edge_charge is None else getattr(env, w.edge_charge)
        self._scale = float(getattr(env, "reward_scale", 1.0))

    def __getattr__(self, name):
        if name == "_env" or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self._env, name)

    @property
    def default_params(self):
        return self._env.default_params

    def action_space(self, params=None):
        return self._env.action_space(params)

    def observation_space(self, params=None):
        return self._env.observation_space(params)

    def _value(self, state, params):
        return jnp.float32(0.0) if self._store is None else self._store(state, params)

    # gymnax's Environment defines get_obs, so __getattr__ would never serve it.
    def get_obs(self, state, params=None, key=None):
        return self._env.get_obs(state.env_state, params)

    def reset_env(self, key, params):
        obs, state = self._env.reset_env(key, params)
        start = jnp.asarray(self._value(state, params), jnp.float32)
        return obs, ScoredState(state, jnp.int32(0), start)

    def is_truncated(self, state, params):
        return self._env.is_truncated(state.env_state, params)

    def is_terminated(self, state, params):
        return self._env.is_terminated(state.env_state, params)

    def step_env(self, key, state, action, params):
        obs, inner, reward, terminated, info = self._env.step_env(
            key, state.env_state, action, params
        )
        k, (u, n, edge, credit) = state.steps, self.window
        in_window = k >= u if n is None else (k >= u) & (k < u + n)
        ends = terminated | self._env.is_truncated(inner, params)
        last = in_window & (ends if n is None else ends | (k == u + n - 1))
        start = state.start_value
        charge = jnp.float32(0.0)
        if edge is not None:
            value = jnp.asarray(self._value(inner, params), jnp.float32)
            if u >= 1:  # valued after the step before the window
                start = jnp.where(k == u - 1, value, start)
            lost = start - value
            lost = lost if credit else jnp.maximum(lost, 0.0)
            charge = jnp.where(last, lost, 0.0) / self._scale

        def shape(r):
            kept = r if not self.mask_unscored else jnp.where(in_window, r, 0.0)
            return kept - charge

        info = _with_raw(info, reward)
        if "measured_reward" in info:
            info["measured_reward"] = shape(info["measured_reward"])
        info |= {"edge_charge": charge, "scored_step": in_window}
        state = ScoredState(inner, k + 1, start)
        return obs, state, shape(reward), terminated, info


# ---------------------------------------------------------------------------
# A per-episode draw over the scenarios
# ---------------------------------------------------------------------------


@struct.dataclass
class MixParams:
    """A task's parameters, one row per scenario on a leading axis, each
    scenario's weight, the scenarios' names in that order, and the longest
    episode of any scenario as ``max_steps_in_episode``, a scalar, as gymnax
    params carry it (a learner reads it, and Ajax reads a params whose every
    leaf has a leading axis as one system per copy)."""

    rows: Any
    weights: jax.Array
    max_steps_in_episode: jax.Array
    names: tuple = struct.field(pytree_node=False)

    # By value, as ``tg.make``'s params hash, so a learner may pass a mix to
    # ``jax.jit`` as static configuration (Ajax does).
    def _key(self):
        leaves = [np.asarray(x) for x in jax.tree.leaves(self)]
        return self.names, tuple((x.dtype.str, x.shape, x.tobytes()) for x in leaves)

    def __eq__(self, other):
        return isinstance(other, MixParams) and self._key() == other._key()

    def __hash__(self):
        return hash(self._key())


@struct.dataclass
class MixState:
    """The episode's state, its scenario's parameters and the scenario's index
    in ``MixParams.names``."""

    env_state: Any
    params: Any
    scenario: jax.Array

    @property
    def time(self):
        return self.env_state.time


class ScenarioMix(environment.Environment):
    """``env`` whose every episode draws its scenario from ``params.weights``:
    the reset spends the first half of its key on the draw and resets ``env``
    on that scenario's parameters with the second. Steps run on the episode's
    scenario, and ``info["scenario"]`` is its index. Build it with
    :func:`make_mix`. It does not render."""

    #: The environment's methods that read a state, served on the episode's
    #: (``get_obs`` is defined below: gymnax's Environment has one, so
    #: ``__getattr__`` never sees it).
    _STATE_METHODS = ("stored_value", "reward_terms")

    def __init__(self, env, params: MixParams):
        self._env, self._params = env, params

    def __getattr__(self, name):
        if name == "_env" or name.startswith("__"):
            raise AttributeError(name)
        inner = getattr(self._env, name)
        if name in self._STATE_METHODS:
            return lambda state, params=None, **kw: inner(
                state.env_state, state.params, **kw
            )
        return inner

    @property
    def default_params(self) -> MixParams:
        return self._params

    @property
    def name(self) -> str:
        return f"{getattr(self._env, 'name', type(self._env).__name__)}-mix"

    def _first(self, params):
        params = self._params if params is None else params
        return jax.tree.map(lambda x: x[0], params.rows)

    def action_space(self, params=None):
        return self._env.action_space(self._first(params))

    def observation_space(self, params=None):
        return self._env.observation_space(self._first(params))

    def get_obs(self, state, params=None, key=None):
        return self._env.get_obs(state.env_state, state.params)

    @staticmethod
    def _on_scenario(params, scenario, fn):
        """``fn(row)`` on the scenario ``scenario`` names, run on each
        scenario's own row of ``params`` and selected. A row is the mix's,
        shared by every copy a learner runs, so the work a plant does on its
        parameters alone is done once per scenario, as on ``tg.make``'s
        parameters, rather than once per copy on a row gathered per episode."""
        n = len(params.names)
        outs = [fn(jax.tree.map(lambda x, j=j: x[j], params.rows)) for j in range(n)]
        if n == 1:
            return outs[0]
        return jax.tree.map(lambda *xs: jax.lax.select_n(scenario, *xs), *outs)

    def reset_env(self, key, params):
        draw, key = jax.random.split(key)
        n = len(params.names)
        i = jax.random.choice(draw, n, p=params.weights)
        row = jax.tree.map(lambda x: x[i], params.rows)
        obs, state = self._on_scenario(params, i, lambda r: self._env.reset_env(key, r))
        return obs, MixState(state, row, i)

    def step_env(self, key, state, action, params):
        obs, inner, reward, terminated, info = self._on_scenario(
            params,
            state.scenario,
            lambda r: self._env.step_env(key, state.env_state, action, r),
        )
        info = {**info, "scenario": state.scenario}
        return obs, state.replace(env_state=inner), reward, terminated, info

    def is_truncated(self, state, params):
        return self._env.is_truncated(state.env_state, state.params)

    def is_terminated(self, state, params):
        return self._env.is_terminated(state.env_state, state.params)


def make_mix(name: str, **overrides):
    """``(env, params)`` for task ``name`` with a scenario drawn at every reset,
    by the weights ``tg.score`` gives them (``certified.weights``: on the
    reactor, its four folded scenarios). Each scenario runs ``tg.make(name,
    scenario=s, **overrides)``'s parameters. Every task with scenarios has
    one, overhead_crane included, which ``tg.make_stream`` refuses::

        env, params = make_mix("hvac")
        obs, state = env.reset(key, params)          # gymnax, jittable
        gym_env = GymnasiumEnv(*make_mix("hvac"))    # Gymnasium

    A task is scored on all its scenarios at their weights, so on every
    scored task but the reactor, training on this mix trains on the
    distribution the score reads, episode by episode. The reactor is scored on
    seven-day runs of its stream pinned to each scenario
    (``scoring_runs.stream``), with the stream's events; this mix gives
    ``tg.make``'s one-day episodes on ``tg.make(name, scenario=s)``'s
    parameters, and those episodes stand in for the runs.
    """
    from target_gym import api, certified

    weights = certified.weights(name)
    rows = [api.make(name, scenario=s, **overrides)[1] for s in weights]
    stacked = jax.tree.map(lambda *xs: jnp.stack([jnp.asarray(x) for x in xs]), *rows)
    w = jnp.asarray(list(weights.values()), jnp.float32)
    longest = jnp.max(jnp.asarray(stacked.max_steps_in_episode))
    params = MixParams(
        rows=stacked,
        weights=w / w.sum(),
        max_steps_in_episode=longest,
        names=tuple(weights),
    )
    return ScenarioMix(api.make(name)[0], params), params


def make_training(name: str, **overrides):
    """``(env, params)``: what a learner trains on for task ``name``, by
    docs/rl-protocol.md section 2. Every episode draws its scenario by the
    score's weights (:func:`make_mix`), the reward is the measured one
    (:func:`MeasuredReward`), and an episode's undiscounted return is the
    scored objective, nothing before the scored window and the store's loss
    charged at its end (:class:`ScoredReward`)::

        env, params = make_training("hvac")                 # gymnax, jittable
        gym_env = GymnasiumEnv(*make_training("hvac"))      # Gymnasium

    ``info["raw_reward"]`` keeps each step's true reward. ``tg.score`` reads
    the policy on the true cost; on the reactor these episodes stand in for
    its scored runs (:func:`make_mix`).
    """
    env, params = make_mix(name, **overrides)
    return ScoredReward(MeasuredReward(env), name), params


# ---------------------------------------------------------------------------
# Truncation and the final observation for the multi-agent formation
# ---------------------------------------------------------------------------


class MultiAgentEpisodes:
    """``FormationMARL``'s JaxMARL step with what an auto-resetting step owes a
    learner: ``info["terminated"]`` (a trip that ends the episode, with
    ``params.continuing = False``), ``info["truncated"]`` (the time limit, where
    a learner bootstraps) and ``info["final_observation"]``, each agent's
    observation before the reset. ``dones`` and everything else are
    ``FormationMARL``'s, on the same keys.

    ``env = MultiAgentEpisodes(FormationMARL())``. It lives here, not in the
    formation's package, whose every module is hashed into its stamp."""

    def __init__(self, env):
        self._env = env

    def __getattr__(self, name):
        if name == "_env" or name.startswith("__"):
            raise AttributeError(name)
        return getattr(self._env, name)

    def step(self, key, state, actions, params=None):
        params = self._env.default_params if params is None else params
        # The keys ``FormationMARL.step`` uses, so the episodes are its own.
        key, key_reset = jax.random.split(key)
        obs_st, state_st, rewards, dones, info = self._env.step_env(
            key, state, actions, params
        )
        # ``base.failure_kernel``: a trip ends the episode only where the
        # plant is not continuing and does not restart in place.
        continuing = jnp.asarray(getattr(params, "continuing", False), bool)
        in_place = jnp.asarray(getattr(params, "restart_in_place", False), bool)
        terminated = jnp.asarray(info["tripped"], bool) & ~continuing & ~in_place
        truncated = (state_st.time >= params.max_steps_in_episode) & ~terminated
        done = dones["__all__"]
        obs_re, state_re = self._env.reset(key_reset, params)
        state = jax.tree.map(lambda re, st: jnp.where(done, re, st), state_re, state_st)
        obs = {a: jnp.where(done, obs_re[a], obs_st[a]) for a in self._env.agents}
        info = {
            **info,
            "terminated": terminated,
            "truncated": truncated,
            "final_observation": obs_st,
        }
        return obs, state, rewards, dones, info
