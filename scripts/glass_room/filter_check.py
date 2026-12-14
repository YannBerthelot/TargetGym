"""The observation-only MPC's filter, run alongside the expert: how well it knows the
glass's fining share, per episode (the pilot's check of 2026-12-08 on the roughening).

    python filter_check.py SCENARIO SEED OUT.json [rough|plain] [STEPS]

The reference ladder's frozen expert plays the episode (``scorecard.host_episode``);
the filter is fed each reading and the action the expert asked, as ``ReadingsMPC``
feeds it (the pull's announcement, the silo's supply off its level). Each step the
filter's weighted mean and spread of the plant's fining share are set against the
plant's own. ``plain`` runs the filter without roughening (``ROUGHEN_K`` 0).
"""

import json
import pathlib
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from target_gym import api as tg
from target_gym import registry, scorecard
from target_gym.api import FullState
from target_gym.glass_furnace import oracle as O
from target_gym.glass_furnace import physical as P

TASK = "glass_furnace"


class Alongside:
    """The expert's action, the filter stepped on what it read and asked."""

    def __init__(self, expert, filt, params):
        self.expert, self.filt, self.p = expert, filt, params
        self.hour = float(params.delta_t) / 3600.0
        self.rows, self.belief = [], belief(params)
        self.reset()

    def reset(self):
        self.carry, self.asked, self.t, self.silo = None, None, 0, None
        self.pull = O.PullAnnouncement(self.p)
        if callable(getattr(self.expert, "reset", None)):
            self.expert.reset()

    def __call__(self, obs, state):
        y = jnp.asarray(obs, jnp.float32)
        start = self.pull.update(self.t * self.hour, float(y[9]))
        known = jnp.float32(O.NEVER if start is None else start)
        drawn = float(y[10]) * float(y[8])
        if self.silo is None:
            supply = float(self.p.cullet) * float(y[8])
        else:
            supply = 1000.0 * (float(y[14]) - self.silo) / float(self.p.delta_t) + drawn
        self.silo, supply = float(y[14]), jnp.float32(max(supply, 0.0))
        if self.carry is None:
            self.carry = self.filt.start(O.OWN, y, known, supply)
        else:
            self.carry, _ = self.filt.step(self.carry, self.asked, y, known, supply)
        mean, sd = (float(v) for v in self.belief(self.carry))
        true = float(P.sensors(state.plant, self.p.grid, self.p.plant)["fining"])
        self.rows.append((mean, sd, true))
        a = self.expert(obs)
        self.asked = jnp.asarray(a, jnp.float32).reshape(-1)
        self.t += 1
        return a


def belief(p):
    """The filter's weighted mean and spread of the plant's fining share."""

    @jax.jit
    def of(carry):
        states, logw, _ = carry
        w = jax.nn.softmax(logw)
        f = jax.vmap(lambda s: P.sensors(s, p.grid, p.plant)["fining"])(states.plant)
        m = w @ f
        return m, jnp.sqrt(w @ (f - m) ** 2)

    return of


def main(scenario, seed, out, mode="rough", steps=None):
    if mode == "plain":
        O.ROUGHEN_K = 0.0
    spec, env = registry.get(TASK), registry.get(TASK).make_env()
    ref = tg.make_reference(TASK)
    params = ref.params(scenario)
    if steps:
        params = params.replace(max_steps_in_episode=int(steps))
    filt = O.ReadingsFilter(env, params)
    along = Alongside(tg.as_policy(ref), filt, params)
    t0 = time.time()
    rec = scorecard.host_episode(spec, params, FullState(along), seed)
    r = np.asarray(along.rows)
    err, sd = r[:, 0] - r[:, 2], r[:, 1]
    late = slice(30, None)  # past the first hour, when the copies start from the law
    rec = dict(
        scenario=scenario, seed=int(seed), mode=mode, steps=len(r),
        cost=float(rec["cost"]), wall_s=round(time.time() - t0, 1),
        rms=float(np.sqrt(np.mean(err[late] ** 2))),
        bias=float(np.mean(err[late])),
        sd=float(np.mean(sd[late])),
        cover2=float(np.mean(np.abs(err[late]) <= 2.0 * sd[late])),
        worst=float(np.max(np.abs(err[late]))),
    )  # fmt: skip
    pathlib.Path(out).write_text(json.dumps(rec) + "\n")
    print(json.dumps(rec))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(
        a[0],
        int(a[1]),
        a[2],
        a[3] if len(a) > 3 else "rough",
        a[4] if len(a) > 4 else None,
    )
