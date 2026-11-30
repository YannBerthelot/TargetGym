"""Timing probe: the registry's receding MPC on the rebuilt plant, full state,
one scenario, the first N steps of a scoring seed."""
import sys, time, json
import jax, numpy as np
from target_gym.registry import REGISTRY
from target_gym.experts import mpc
from target_gym import scenarios

scen, seed, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
spec = REGISTRY["wind_turbine"]
env = spec.make_env()
(sc,) = [x for x in scenarios.suite(spec) if x.name == scen]
params = scenarios.params_for(spec, sc, sensor_noise_scale=1.0)
t0 = time.perf_counter()
import sys as _s; _s.path.insert(0, "../probe")
import wind_obs_mpc as W
H = int(sys.argv[4]) if len(sys.argv) > 4 else None
rows = len(sys.argv) > 5 and sys.argv[5] == "rows"
wrapped = W.receding_mpc(env, mpc.plan_params(spec, params), params, rows=rows, horizon=H)
oracle = wrapped.o
print("build", time.perf_counter() - t0, "P", oracle.P, "tc", oracle.tc, flush=True)
key = jax.random.PRNGKey(seed)
k_reset, k_run = jax.random.split(key)
obs, s = env.reset_env(k_reset, params)
step = jax.jit(env.step_env)
cost = 0.0
for t in range(n):
    t1 = time.perf_counter()
    a = wrapped.step(obs, s)
    dt = time.perf_counter() - t1
    obs, s, r, d, info = step(jax.random.fold_in(k_run, t), s, np.asarray(a, np.float32), params)
    cost -= float(r)
    c = oracle.certificates[-1]
    print(t, f"{dt:.2f}s it={c['iterations']} capped={c['capped']} failed={c['failed']} "
          f"omega={float(s.omega):.4f} trip={bool(info['tripped'])}", flush=True)
print("cost/step", cost / n)
