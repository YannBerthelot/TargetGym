"""Probe only: one line of wind_turbine on one scenario and seeds, as tg.score
runs it (scorecard._scenario_run's per-seed path, the frozen reference's
params), with each episode's cost by term saved beside.

    python episode.py LINE SCENARIO SEEDS OUT [key=value ...]

LINE: expert (the frozen reference, compiled), full (receding MPC on the true
state, no tower rows), full_rows, obs (observation-only, no rows), obs_rows.
SEEDS: comma list or a-b. Extra key=value go to the filter (linearize=...).
"""

import json
import pathlib
import sys
import time

import numpy as np

from target_gym import charter

charter.FLAGSHIP = (*charter.FLAGSHIP, "wind_turbine")  # probe only

from target_gym import eval as E  # noqa: E402
from target_gym import evaluation  # noqa: E402
from target_gym.api import FullState, as_policy, make_reference  # noqa: E402
from target_gym.experts import mpc  # noqa: E402
from target_gym.registry import REGISTRY  # noqa: E402

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import wind_obs_mpc as W  # noqa: E402

line, scen, seeds_arg, out = sys.argv[1:5]
kw = dict(a.split("=", 1) for a in sys.argv[5:])
if "-" in seeds_arg:
    a, b = (int(x) for x in seeds_arg.split("-"))
    seeds = list(range(a, b + 1))
else:
    seeds = [int(x) for x in seeds_arg.split(",")]

label = kw.pop("label", line)
horizon = int(kw.pop("horizon")) if "horizon" in kw else None
tower_del = float(kw.pop("tower_del")) if "tower_del" in kw else None
steps = int(kw.pop("steps")) if "steps" in kw else None
if "channels" in kw:  # the observation entries the filter reads, e.g. 0,1,2,3,4,5
    kw["channels"] = tuple(int(c) for c in kw["channels"].split(","))
spec = REGISTRY["wind_turbine"]
env = spec.make_env()
ref = make_reference("wind_turbine")
params = ref.params(scen)
# Sourced prices (docs/proposals/v1-wind-turbine.md), applied before the plan so
# the MPC plans on them and the episode is scored on them.
PRICES = ("energy_price", "capex_per_kw", "turbine_share", "tower_share", "pitch_share",
          "pitch_travel_design", "reset_callout")
prices = {k: float(kw.pop(k)) for k in PRICES if k in kw}
if prices:
    params = params.replace(**prices)
if tower_del is not None:
    # A tower designed for a published 20-year load: tower_del MN m as a
    # 2e6-cycle damage-equivalent load at the slope m (PHYSICS.md D4, [S25]).
    from target_gym.energy.wind_turbine.env import life_steps

    m = float(params.fatigue_exponent)
    design = 2.0e6 * tower_del**m / float(life_steps(params))
    params = params.replace(tower_damage_design=design)
    print("tower_damage_design", design, flush=True)
if steps is not None:  # a diagnostic piece of the window, not a scored one
    params = params.replace(max_steps_in_episode=steps)
plan = mpc.plan_params(spec, params)
# speed_cap: the planner's overspeed level, x rated (the plant's stays 1.2)
speed_cap = float(kw.pop("speed_cap")) if "speed_cap" in kw else None
mpc_plan = plan.replace(overspeed_factor=speed_cap) if speed_cap else None


def build():
    rows = line.endswith("_rows")
    if line == "expert":
        return as_policy(ref)
    if line == "damp":  # S5's tower damper around the reference (tower_damper.py)
        from tower_damper import TowerDamper

        return TowerDamper(as_policy(ref), float(kw["k_v"]), spread=float(kw.get("spread", 3.0)))
    if line == "s1":
        from target_gym.api import make_expert

        return as_policy(make_expert("wind_turbine"))
    if line == "shaved":  # S1's with ROSCO's peak shaving, the ladder's other published rung
        from target_gym.energy.wind_turbine.experts import make_wind_turbine_shaved_controller

        from target_gym.api import Expert

        return as_policy(Expert(make_wind_turbine_shaved_controller()))
    if line.startswith("full"):
        m = W.receding_mpc(env, plan if mpc_plan is None else mpc_plan, params, rows, horizon)
        pol = FullState(lambda o, s: m.step(o, s))
        pol.certificates = m.certificates
        pol.reset = m.reset
        return pol
    if line.startswith("obs"):
        return W.observation_only_mpc(env, params, plan, rows=rows, horizon=horizon, mpc_plan=mpc_plan, **kw)
    if line == "filt":
        from target_gym.estimation import Estimator, ObservationOnly

        walk = kw.pop("walk", None)
        est = Estimator(
            env, params, W.FIELDS, model=plan,
            random_walk={"v_mean": float(walk)} if walk else None,
            known=W.known_events(float(params.P_rated)), **kw,
        )
        expert = as_policy(ref)

        class Driver:
            def reset(self):
                expert.reset()

            def __call__(self, obs, state):
                return expert(obs)

        return ObservationOnly(Driver(), est)
    raise SystemExit(f"unknown line {line}")


from target_gym.energy.wind_turbine.env import tower_base_moment  # noqa: E402

record = {
    "pitch_deg": lambda s, p, tr: s.pitch,
    "torque_nm": lambda s, p, tr: s.torque,
    "power_w": lambda s, p, tr: s.power,
    "v_hub": lambda s, p, tr: s.v_hub,
    "moment": lambda s, p, tr: tower_base_moment(s.x_tower, p),
    "v_wind": lambda s, p, tr: s.v_wind,
    "v_mean": lambda s, p, tr: s.v_mean,
    "omega": lambda s, p, tr: s.omega,
    "x_tower": lambda s, p, tr: s.x_tower,
}
HOSTED = ("expert", "s1", "damp", "shaved")
pol = build() if line not in HOSTED else None
for seed in seeds:
    t0 = time.perf_counter()
    if line in HOSTED:
        pol = build()
    if callable(getattr(pol, "reset", None)):
        pol.reset()
    est_log = []
    if line.startswith("obs") or line == "filt":
        inner = pol

        class Logged:
            def reset(self):
                inner.reset()

            def __call__(self, obs):
                a = inner(obs)
                if len(est_log) % 240 == 0:
                    print(f"step {len(est_log)} {time.perf_counter() - t0:.0f}s "
                          f"omega {float(inner.belief.state.omega):.4f}", file=sys.stderr, flush=True)
                b = inner.belief
                std = inner.estimator.std(b)
                est_log.append(
                    [float(b.state.v_mean), float(np.ravel(std["v_mean"])[0]),
                     float(b.state.v_wind), float(b.state.omega),
                     float(np.ravel(std["omega"])[0]), float(b.state.x_tower),
                     float(np.ravel(std["x_tower"])[0])]
                )
                return a

        run_pol = Logged()
    else:
        run_pol = pol
    ep = E.run_episode(spec, params, run_pol, seed=int(seed), record=record)
    cost = float(evaluation.episode_cost(spec, ep))
    terms = {k: float(np.mean(v)) for k, v in ep.terms.items() if np.ndim(v) == 1}
    res = {
        "line": label, "scenario": scen, "horizon": horizon, "tower_del": tower_del, "seed": seed, "cost": cost,
        "trips": int(np.any(ep.failed)), "terms": terms,
        "seconds": time.perf_counter() - t0, "read_state": bool(ep.read_state),
        "steps": steps, "speed_cap": speed_cap, "prices": prices, "channels": list(kw["channels"]) if "channels" in kw else None,
        "spread": {k: [float(np.std(ep.terms[k])), float(np.min(ep.terms[k])), float(np.max(ep.terms[k]))]
                   for k in ("omega", "pitch_deg", "torque_nm", "power_w", "moment", "x_tower") if k in ep.terms},
    }
    mpc_obj = getattr(getattr(pol, "policy", None), "certificates", None)
    if line.startswith("obs"):
        certs = pol.policy.certificates
    elif line.startswith("full"):
        certs = pol.certificates
    else:
        certs = None
    if certs:
        applied = [c for c in certs if c["applies"]]
        res["solves"] = len(applied)
        res["capped"] = int(sum(c["capped"] for c in applied))
        res["failed"] = int(sum(c["failed"] for c in applied))
        res["solve_seconds"] = float(np.mean([c["seconds"] for c in certs]))
        certs.clear()
    if line == "damp":
        dth = np.asarray(pol.dtheta)
        res["damper"] = {"k_v": pol.k_v, "phase_deg": pol.phase_deg, "dtheta_std_deg": float(dth.std()),
                         "dtheta_absmax_deg": float(np.abs(dth).max())}
    if est_log:
        L = np.array(est_log)
        true_vm = np.asarray(ep.terms["v_mean"]) if "v_mean" in ep.terms else None
        tw = np.asarray(ep.terms["v_wind"])
        om = np.asarray(ep.terms["omega"])
        xt = np.asarray(ep.terms["x_tower"])
        n = min(len(L), len(tw))
        # the belief after obs t is the state after step t-1: compare with the
        # true state the obs was read from (record is after each step)
        res["est"] = {
            "v_mean_err_rms": float(np.sqrt(np.mean((L[1:n, 0] - true_vm[: n - 1]) ** 2))) if true_vm is not None else None,
            "v_mean_std_mean": float(np.mean(L[1:n, 1])),
            "v_wind_err_rms": float(np.sqrt(np.mean((L[1:n, 2] - tw[: n - 1]) ** 2))),
            "omega_z_rms": float(np.sqrt(np.mean(((L[1:n, 3] - om[: n - 1]) / L[1:n, 4]) ** 2))),
            "omega_z_rms_same": float(np.sqrt(np.mean(((L[:n, 3] - om[:n]) / L[:n, 4]) ** 2))),
            "x_tower_z_rms": float(np.sqrt(np.mean(((L[1:n, 5] - xt[: n - 1]) / L[1:n, 6]) ** 2))),
            "x_tower_err_rms": float(np.sqrt(np.mean((L[1:n, 5] - xt[: n - 1]) ** 2))),
            "x_tower_std_mean": float(np.mean(L[1:n, 6])),
            "v_mean_z_rms": float(np.sqrt(np.mean(((L[1:n, 0] - true_vm[: n - 1]) / L[1:n, 1]) ** 2))),
            "v_mean_err_end": float(L[-1, 0] - true_vm[-1]),
        }
    print(json.dumps(res), flush=True)
    path = pathlib.Path(out)
    path.mkdir(parents=True, exist_ok=True)
    (path / f"{label}_{scen}_{seed}.json").write_text(json.dumps(res))
    np.savez_compressed(path / f"{label}_{scen}_{seed}.npz",
                        **{k: np.asarray(v) for k, v in ep.terms.items() if np.ndim(v) == 1})
