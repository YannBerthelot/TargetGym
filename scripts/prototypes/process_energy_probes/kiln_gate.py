"""The kiln's pre-flight gate before its v1 record (owner, 2026-12-05).

    python kiln_gate.py census OUT        # 4 x 1,024 reference episodes: trips
    python kiln_gate.py canary OUT        # nothing and expert on 200-209, this stack
    python kiln_gate.py endprobe OUT      # the expert with its fuel cut in the last hour

census: the frozen reference by plain MC on fresh seeds (10,000,000 on), as
``tg.score`` reads them: trips, cost, the top 1 % share. A record waits on zero
trips. canary: each line's cost per seed on the scoring seeds, with the stack, to
compare across Python and JAX versions. endprobe: the score's edge charge must
make a fuel cut at the window's end cost more than it saves (v1 item 2, no
gameable end): the expert, and the expert with its fuel at the minimum over the
last 120 steps, on the scoring seeds.
Run from a checkout with PYTHONPATH=src:scripts.
"""

from __future__ import annotations

import json
import pathlib
import platform
import sys

import numpy as np

TASK = "cement_kiln"
SCORING = list(range(200, 210))


def _stack():
    import jax

    return {"python": platform.python_version(), "jax": jax.__version__}


def _costs(policy, seeds, params=None):
    import target_gym as tg
    from target_gym import scorecard
    from target_gym.registry import get

    spec = get(TASK)
    params = tg.make_reference(TASK).params("normal") if params is None else params
    out = scorecard.rollouts(spec, params, policy, seeds, terms=True)
    trips = np.asarray(out["tripped"]).any(axis=1)
    return scorecard.episode_costs(spec, out), trips


def census(out: pathlib.Path) -> None:
    import target_gym as tg

    ref = tg.make_reference(TASK)
    costs, trips = [], []
    for k in range(4):
        seeds = list(range(10_000_000 + 1024 * k, 10_000_000 + 1024 * (k + 1)))
        c, t = _costs(ref, seeds)
        costs.append(c), trips.append(t)
    c, t = np.concatenate(costs), np.concatenate(trips)
    row = dict(
        n=int(c.size), trips=int(t.sum()), mean=float(c.mean()),
        se=float(c.std(ddof=1) / np.sqrt(c.size)), max=float(c.max()),
        top1pct_share=float(np.sort(c)[-c.size // 100 :].sum() / c.sum()),
        stack=_stack(),
    )  # fmt: skip
    print(json.dumps(row))
    (out / "census.json").write_text(json.dumps(row, indent=1))


def canary(out: pathlib.Path) -> None:
    import record_v1

    import target_gym as tg
    from target_gym.api import FullState
    from target_gym.registry import get

    ref = tg.make_reference(TASK)
    hold = FullState(record_v1.Hold(get(TASK).make_env(), ref.params("normal")))
    rows = {"stack": _stack()}
    for name, policy in (("nothing", hold), ("expert", ref)):
        c, t = _costs(policy, SCORING)
        rows[name] = {"costs": c.tolist(), "trips": int(t.sum())}
    tag = rows["stack"]["python"].replace(".", "")
    print(json.dumps(rows))
    (out / f"canary_{tag}.json").write_text(json.dumps(rows, indent=1))


class _CutAtEnd:
    """The expert, with its fuel at the minimum over the last ``steps`` steps
    of a ``length``-step window."""

    def __init__(self, expert, length=700, steps=120):
        self.expert, self.start = expert, length - steps

    def reset(self, n_envs=None):
        import jax.numpy as jnp

        inner = self.expert.reset(n_envs)
        t = jnp.zeros(() if n_envs is None else (n_envs,), jnp.int32)
        return (inner, t)

    def step(self, memory, obs):
        import jax.numpy as jnp

        inner, t = memory
        action, inner = self.expert.step(inner, obs)
        cut = jnp.where(t >= self.start, -1.0, action[..., 0])
        action = action.at[..., 0].set(cut)
        return action, (inner, t + 1)


def endprobe(out: pathlib.Path) -> None:
    import target_gym as tg

    ref = tg.make_reference(TASK)
    plain, _ = _costs(ref, SCORING)
    cut, trips = _costs(_CutAtEnd(ref), SCORING)
    row = dict(expert=plain.tolist(), cut=cut.tolist(), cut_trips=int(trips.sum()),
               cut_pays_on=[s for s, a, b in zip(SCORING, plain, cut) if b < a])  # fmt: skip
    print(json.dumps(row))
    (out / "endprobe.json").write_text(json.dumps(row, indent=1))


if __name__ == "__main__":
    cmd, where = sys.argv[1], pathlib.Path(sys.argv[2])
    where.mkdir(parents=True, exist_ok=True)
    {"census": census, "canary": canary, "endprobe": endprobe}[cmd](where)
