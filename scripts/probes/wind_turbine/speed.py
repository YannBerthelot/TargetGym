"""Probe only: item 7, one window's share of a vmapped batch (the reference)."""
import time
import jax
from target_gym import charter

charter.FLAGSHIP = (*charter.FLAGSHIP, "wind_turbine")
from target_gym.api import make_reference
from target_gym.registry import REGISTRY
from target_gym.scorecard import rollouts

spec = REGISTRY["wind_turbine"]
ref = make_reference("wind_turbine")
params = ref.params("normal")
for n in (1, 256):
    seeds = list(range(1000, 1000 + n))
    out = rollouts(spec, params, ref, seeds)
    jax.block_until_ready(out["length"])
    t0 = time.perf_counter()
    out = rollouts(spec, params, ref, [s + 5000 for s in seeds])
    jax.block_until_ready(out["length"])
    dt = time.perf_counter() - t0
    print(f"batch {n}: {dt:.2f} s, {dt / n:.4f} s a window", flush=True)
print(jax.devices(), __import__("os").cpu_count())
