"""Wind's MPC record path, timed with its real horizon (study code for
docs/proposals/gpu-warp-study.md).

PR 347's ``measure.py`` with two changes. The episode keeps the record's 2400
steps (``max_steps_in_episode`` is not cut to ``--steps``), so the Oracle plans
120 stages as the record does, not ``min(P, N_ep)`` = 12; the run is cut at
``--steps`` by ``run_policy``. And ``--fix`` runs the IPM's restoration only on
an iteration that restores (``mpc_probe.cond_restore``'s patch), with the
predicate summed over the lockstep lanes so that it stays a ``lax.cond`` under
``Lockstep``'s ``vmap``: the restoration runs for every lane when any lane
needs it.

Needs PR 347's ``target_gym/lockstep.py`` on the path and the wind v1 probe's
``wind_obs_mpc.py`` beside this file (both copied in on bob, not committed).

    python record_path_probe.py --batch 0|B --steps 12 [--fix]
"""

import argparse
import functools
import inspect
import json
import resource
import time

import jax
import jax.numpy as jnp
import numpy as np


def any_lane(pred):
    """``pred`` summed over the lockstep lanes when traced under their
    ``vmap``, else as is."""
    try:
        return jax.lax.psum(pred.astype(jnp.int32), "lane") > 0
    except NameError:  # no lane axis: a serial solve
        return pred


def fix_restoration():
    from target_gym import lockstep
    from target_gym.oracles import ipm, shooting

    src = inspect.getsource(ipm.interior_point)
    old = "            z_r = restore(z)\n"
    new = "            z_r = jax.lax.cond(_any_lane(resto), restore, lambda q: q, z)\n"
    assert src.count(old) == 1, "ipm.interior_point changed; update the patch"
    ipm._any_lane = any_lane
    exec(compile(src.replace(old, new), ipm.__file__, "exec"), ipm.__dict__)
    shooting.interior_point = ipm.interior_point

    class Jax:  # lockstep's jax, with its vmap naming the lane axis
        def __getattr__(self, name):
            return getattr(jax, name)

        @staticmethod
        def vmap(fn, *a, **k):
            return jax.vmap(fn, *a, axis_name="lane", **k)

    lockstep.jax = Jax()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=0, help="lanes; 0 runs serially")
    ap.add_argument("--seeds", type=int, default=1, help="serial episodes")
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--fix", action="store_true")
    args = ap.parse_args()
    if args.fix:
        fix_restoration()

    import wind_obs_mpc as W
    from mpc_probe import cache_hold

    from target_gym import charter, lockstep, registry, scenarios
    from target_gym.benchmark import CallablePolicy, run_policy, task_info
    from target_gym.energy.wind_turbine import oracle as O
    from target_gym.experts.mpc import plan_params

    charter.FLAGSHIP = (*charter.FLAGSHIP, "wind_turbine")
    cache_hold(O)
    spec = registry.get("wind_turbine")
    env = spec.make_env()
    params = scenarios.params_for(
        spec, scenarios.suite(spec)[0], sensor_noise_scale=1.0
    )
    plan = plan_params(spec, params)

    def build():
        return W.observation_only_mpc(env, params, plan, rows=True, horizon=120)

    def oracle_of(policy):
        inner = policy.policy
        return getattr(inner, "o", inner)

    def episode(policy, seed):
        policy.reset()
        stamps = []

        def call(o, s):
            a = policy(o)
            stamps.append(time.perf_counter())
            return a

        info = task_info("wind_turbine", env, params, 1)
        r = run_policy(CallablePolicy(lambda _t: call, name="p"), env, params, info,
                       jax.random.PRNGKey(seed), n_steps=args.steps)  # fmt: skip
        return {"reward": r["reward"][0].tolist(), "action": r["action"][0].tolist(),
                "stamps": stamps}  # fmt: skip

    lanes = args.batch or args.seeds
    seeds = [200 + i for i in range(lanes)]
    t0 = time.perf_counter()
    if args.batch == 0:
        policy = build()
        eps, iters = [], []
        for s in seeds:
            eps.append(episode(policy, s))
            iters.append([c["iterations"] for c in oracle_of(policy).certificates])
            oracle_of(policy).certificates.clear()
        horizon = oracle_of(policy).P
    else:
        batch = lockstep.Batch([build() for _ in seeds])
        eps = batch.lock.run(
            [functools.partial(episode, p, s) for p, s in zip(batch.policies, seeds)]
        )
        iters = [[c["iterations"] for c in oracle_of(p).certificates] for p in batch.policies]  # fmt: skip
        horizon = oracle_of(batch.policies[0]).P
    wall = time.perf_counter() - t0
    # Lockstep (or serial) step time after step 4, from the first episode.
    s = eps[0]["stamps"]
    step_s = float(np.mean(np.diff(s[4:])))
    per_episode_step = step_s / (args.batch or 1)
    print(json.dumps({
        "batch": args.batch, "fix": args.fix, "steps": args.steps, "horizon": horizon,
        "device": jax.devices()[0].device_kind, "wall_s": wall, "step_s": step_s,
        "per_episode_step_s": per_episode_step, "iterations": iters,
        "rewards": [float(np.sum(e["reward"])) for e in eps],
        "actions": [e["action"] for e in eps],
        "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
    }), flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
