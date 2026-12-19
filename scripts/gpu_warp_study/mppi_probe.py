"""MPPI against the shared IPM on wind's observing problem (study code for
docs/proposals/gpu-warp-study.md).

Same set-up as ``mpc_probe.py``: the record line's solver on the true state,
horizon 120 one-step stages, online rainflow rows. MPPI (Williams et al., ICRA
2016) plans the same moves on the same objective: the planner model's step
cost, its hinge prices (surrogates included, as the IPM pays them) and its
overspeed limit priced per unit at the trip cost. It reads the tables exactly,
needing no gradient, and runs in float32.

- Open loop: along an episode the IPM drives, at every ``--every``-th step, the
  IPM's warm plan and MPPI's plan from the same shifted warm start, each scored
  by the Oracle's own replay on ``step_env`` from that state (K8's
  ``reward_replay``), with their solve times.
- Closed loop (``--closed N``): the same seed's first N steps driven by MPPI,
  the env's summed reward, against the IPM's over the same steps.

    python mppi_probe.py --configs 4096,8,0.1,12 1024,8,0.3,0 --steps 40 --closed 200
"""

import argparse
import json
import time

import jax
import jax.numpy as jnp
import numpy as np
from mpc_probe import build

from target_gym.energy.wind_turbine import oracle as O
from target_gym.oracles.controller import enable_x64, float64, hinge_costs, widths_row
from target_gym.oracles.horizon import horizon_at


def float_model(env, params, policy):
    """The planner's problem in float32 with exact tables: (model, data(state))."""
    from target_gym.experts.mpc import plan_params
    from target_gym.registry import get

    hold = O.hold_backoff(env, params) - float(
        widths_row("wind_turbine")["limit_noise"][0]
    )
    model = O.wind_model(
        env, plan_params(get("wind_turbine"), params), hold=hold, disturbances=params
    )

    def data(state, rows):
        rows = tuple(jnp.asarray(r, jnp.float32) for r in rows[:2]) + (float(rows[2]),)
        return {"task": (*model.data(state), rows), "widths": jnp.zeros(5, jnp.float32)}

    return model, data


def make_mppi(model, P, samples, iters, sigma, temp, knots=0):
    """``plan(key, d, x0, U0) -> (U, cost(U0), cost(U), ess)``. Each iteration
    perturbs the plan (white noise per stage, or with ``knots`` > 0 noise on
    that many knots, linearly interpolated over the horizon), weights the
    samples by softmax(-(c - c_min) / (temp * (median(c) - c_min))), so a few
    priced trips do not flatten the weights, and keeps the cheaper of the
    weighted mean and the best sample. Sample 0 is the plan itself, so the
    plan's own cost never rises."""
    nh = len(model.hinges)
    lims = [
        (jnp.float32(q.lo), jnp.float32(q.hi), jnp.float32(q.price))
        for q in model.limits
    ]

    def rollout(d, x0, U):
        def f(x, inp):
            u, t = inp
            x1, cost, y = model.step(d, x, u, t)[:3]
            c = cost + hinge_costs(model.hinges, y)
            for i, (lo, hi, price) in enumerate(lims):
                q = y[nh + i]
                c = c + price * (jnp.maximum(q - hi, 0.0) + jnp.maximum(lo - q, 0.0))
            return x1, c

        return jnp.sum(jax.lax.scan(f, x0, (U, jnp.arange(P)))[1])

    costs = jax.vmap(rollout, in_axes=(None, None, 0))
    pos = jnp.linspace(0.0, max(knots - 1, 0), P)
    lo_k = jnp.floor(pos).astype(jnp.int32)
    hi_k = jnp.minimum(lo_k + 1, max(knots - 1, 0))
    frac = (pos - lo_k)[None, :, None]

    def noise(k, nu):
        if not knots:
            return sigma * jax.random.normal(k, (samples, P, nu))
        z = sigma * jax.random.normal(k, (samples, knots, nu))
        return z[:, lo_k] * (1.0 - frac) + z[:, hi_k] * frac

    @jax.jit
    def plan(key, d, x0, U0):
        def it(carry, k):
            U, cU = carry
            eps = noise(k, U.shape[1]).at[0].set(0.0)  # sample 0: U itself
            Us = jnp.clip(U[None] + eps, -1.0, 1.0)
            c = costs(d, x0, Us)
            c_min = jnp.min(c)
            spread = jnp.maximum(jnp.median(c) - c_min, 1e-12)
            w = jax.nn.softmax(-(c - c_min) / (temp * spread))
            mean = jnp.einsum("k,kpu->pu", w, Us)
            c_mean = rollout(d, x0, mean)
            best = jnp.argmin(c)
            take = c_mean < c[best]
            U = jnp.where(take, mean, Us[best])
            return (U, jnp.where(take, c_mean, c[best])), 1.0 / jnp.sum(w * w)

        c0 = rollout(d, x0, U0)
        (U, cU), ess = jax.lax.scan(it, (U0, c0), jax.random.split(key, iters))
        return U, c0, cU, jnp.median(ess)

    return plan


def rows_for(policy, model, data, state, U):
    """The online rainflow rows on MPPI's own shifted plan (``_count``)."""
    us = jnp.concatenate([U[1:], U[-1:] * 0.0])
    d = data(state, policy._zero)

    def f(x, inp):
        x1 = model.step(d, x, inp[0], inp[1])[0]
        return x1, O.tower_base_moment(x1[3], policy._p)

    moments = jax.lax.scan(f, model.state_x(state), (us, jnp.arange(us.shape[0])))[1]
    return O.rainflow_rows(
        np.asarray(state.moment_stack), int(state.moment_depth), float(state.moment),
        np.asarray(moments, float), float(policy._p.fatigue_exponent),
    )  # fmt: skip


def certify(policy, state, moves):
    o = policy.o
    with enable_x64():
        st = float64(state)
        k = min(int(state.time) // o.tc, o.n_ep - 1)
        active = horizon_at(o.P, o.n_ep, k)
        d = {
            "task": o.model.data(st),
            "end": active * o.tc,
            "widths": jnp.asarray(o.widths),
        }
        r = o._certify(
            d, st, o.model.state_x(st), jnp.asarray(moves, jnp.float64), active
        )
    return float(r["reward_replay"]), float(r["reward_plan"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", default=["1024,8,0.3,0"],
                    help="samples,iters,sigma,knots; the closed loop runs the first")  # fmt: skip
    ap.add_argument("--temp", type=float, default=0.1)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--every", type=int, default=4)
    ap.add_argument("--closed", type=int, default=0)
    ap.add_argument("--seed", type=int, default=200)
    args = ap.parse_args()
    env, params, policy = build()
    o = policy.o
    model, data = float_model(env, params, policy)
    cfgs = []
    for c in args.configs:
        n, it, sg, kn = c.split(",")
        cfg = {"samples": int(n), "iters": int(it), "sigma": float(sg),
               "knots": int(kn), "temp": args.temp}  # fmt: skip
        cfgs.append((cfg, make_mppi(model, o.P, cfg["samples"], cfg["iters"],
                                    cfg["sigma"], args.temp, cfg["knots"])))  # fmt: skip
    step = jax.jit(env.step_env)
    key = jax.random.PRNGKey(args.seed)
    obs, state = env.reset(key, params)
    rows, ipm_total = [[] for _ in cfgs], 0.0
    for t in range(max(args.steps, args.closed)):
        warm = None
        if o._plan is not None:
            mv = np.asarray(o.shooting.moves(o._plan), np.float32)[: o.P]
            warm = np.concatenate([mv[1:], mv[-1:]])
        a = jnp.asarray(policy.step(obs, state), jnp.float32)
        if warm is not None and t < args.steps and t % args.every == 0:
            ipm = o.certificates[-1]
            d = data(state, policy.rows)
            x0 = model.state_x(state)
            warm_replay = certify(policy, state, warm)[0]
            for (cfg, plan), out in zip(cfgs, rows):
                jax.block_until_ready(
                    plan(jax.random.PRNGKey(t), d, x0, jnp.asarray(warm))
                )
                t0 = time.perf_counter()
                U, c_warm, c_mppi, ess = jax.block_until_ready(
                    plan(jax.random.PRNGKey(t + 1), d, x0, jnp.asarray(warm))
                )
                mppi_s = time.perf_counter() - t0
                replay, planned = certify(policy, state, U)
                out.append({"t": t, "ipm_replay": ipm["reward_replay"], "ipm_s": ipm["seconds"],
                            "ipm_iters": ipm["iterations"], "mppi_replay": replay,
                            "mppi_plan": planned, "mppi_s": mppi_s, "warm_replay": warm_replay,
                            "internal_warm": float(c_warm), "internal_mppi": float(c_mppi),
                            "ess": float(ess)})  # fmt: skip
        key, k = jax.random.split(key)
        obs, state, r, _, _ = step(k, state, a, params)
        if t < args.closed:
            ipm_total += float(r)
    dev = jax.devices()[0].device_kind
    for (cfg, _), out in zip(cfgs, rows):
        print(json.dumps({"check": "mppi_open", "config": cfg, "device": dev, "rows": out}),
              flush=True)  # fmt: skip
    if args.closed:
        cfg, plan = cfgs[0]
        key = jax.random.PRNGKey(args.seed)
        obs, state = env.reset(key, params)
        U = jnp.zeros((o.P, 2), jnp.float32)
        total, secs, trips = 0.0, [], 0
        for t in range(args.closed):
            d = data(state, rows_for(policy, model, data, state, U))
            t0 = time.perf_counter()
            U = jax.block_until_ready(
                plan(jax.random.PRNGKey(t), d, model.state_x(state), U)
            )[0]
            secs.append(time.perf_counter() - t0)
            a = model.action(state, U[0])
            U = jnp.concatenate([U[1:], U[-1:]])
            key, k = jax.random.split(key)
            obs, state, r, _, info = step(k, state, jnp.asarray(a, jnp.float32), params)
            total += float(r)
            trips += int(info["tripped"])
        print(json.dumps({"check": "mppi_closed", "config": cfg, "device": dev,
                          "steps": args.closed, "ipm_reward": ipm_total, "mppi_reward": total,
                          "mppi_trips": trips, "mppi_s_median": float(np.median(secs[1:]))}),
              flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
