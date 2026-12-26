---
hide:
  - toc
---

# TargetGym

<p align="center">
  <b>Reach a setpoint. Hold it forever. Against disturbances.</b><br/>
  26 JAX environments for <i>target MDPs</i>, the control problems industry actually has.
</p>

<p align="center">
  <img src="videos/mosaic_flagship.webp" width="100%"/><br/>
  <sub>One example task from each family, under PID control.</sub>
</p>

**26 environments**: 11 aircraft, 6 process control, 7 industrial / energy, 2 renewable energy. Every one of them is in the
[gallery](environments.md) with its own page, and every one but `overhead_crane`
with its clip, which comes with that task's next version.

**Eleven of them are scored:** `reactor`, `hvac`, `cstr`, `wind_turbine`,
`distillation`, `glass_furnace`, `overhead_crane`, `plane3d_racetrack`,
`plane`, `cement_kiln` and `unstable_cstr`. Each ships a frozen reference
controller to beat,
the room an MPC reading only the observation found over it,
[certified values](certified-evaluation.md) with their standard error and a
[transfer record](transfer-track.md) on hidden plants. The other fifteen run
the same way with no published result: each is under review, kept as Extra
with its reason, or a test fixture, and its page says which.

Each scored task is frozen as `TargetGym/<task>-v1`, which `gymnasium.make`
finds once `target_gym` is imported, and has a task card that says what the job
is, what each trade-off costs and how each baseline did:
[reactor](cards/reactor.md), [hvac](cards/hvac.md), [cstr](cards/cstr.md),
[wind_turbine](cards/wind_turbine.md), [distillation](cards/distillation.md),
[glass_furnace](cards/glass_furnace.md),
[overhead_crane](cards/overhead_crane.md),
[plane3d_racetrack](cards/plane3d_racetrack.md), [plane](cards/plane.md),
[cement_kiln](cards/cement_kiln.md) and
[unstable_cstr](cards/unstable_cstr.md).
Read [Known limits](known-limits.md) before quoting a number.

---

```bash
pip install target-gym
```

!!! note "Releases and `main`"
    TargetGym is in active development: PyPI releases are the stable line, and
    `main` can change quickly between them. This site is versioned: the menu
    at the top switches between releases and `dev`, which follows `main` and
    installs with `pip install "git+https://github.com/YannBerthelot/TargetGym"`.

Or try it in the browser: [Colab quickstart](https://colab.research.google.com/github/YannBerthelot/TargetGym/blob/main/notebooks/quickstart.ipynb).

```python
import jax
import target_gym as tg

env, params = tg.make("plane")          # the scored configuration
expert = tg.make_expert("plane")        # the shipped expert
obs, state = env.reset(jax.random.PRNGKey(0), params)
memory = expert.reset()                 # carried like the env's state

for t in range(200):
    action, memory = expert.step(memory, obs)
    obs, state, reward, terminated, truncated, info = env.step(
        jax.random.PRNGKey(t), state, action, params
    )
    if terminated or truncated:
        break
```

[Browse the 26 environments →](environments.md){ .md-button .md-button--primary }
[Getting started →](getting-started.md){ .md-button }

---

## Why these environments

Holding a setpoint forever breaks differently than reaching a goal once, and
these are the failure modes that come with it:

| | |
|---|---|
| **Irrecoverable states** | A boiler drum that carries water into the turbine, a reactor past runaway, a kiln that has gone cold |
| **Partial observability** | The furnace hides 6 of 9 states, the reactor 7 of 11, the kiln 64 behind 8 measurements |
| **Non-minimum phase** | Drum level rises as mass *leaves*; the four-tank's obvious loop pairing is unstable |
| **Transport delay** | Half the kiln's response to a fuel change takes a full 25-minute residence time |
| **Multi-timescale** | Millisecond neutronics against hour-long xenon; sub-second flame gas against 30 h glass residence |
| **A trip the reward does not track** | A compressor trips when its flow margin to surge runs out. No reward term reads that margin, and the recycle valve that protects it has no tracked output of its own |

Every environment ships a tuned PID, and 20 of the 26 ship an MPC (on
`patrol_range_bearing` it reads the true state, a full-state bound), so a learned
policy has something real to beat. The six without one, `plane`, `plane_energy`,
`plane3d_heading`, `plane3d_racetrack`, `cstr` and `wake_surf`, say why on their
pages; cstr's card records an MPC that reads only the observation. Where a
baseline is weak, the docs say how weak.

## Documentation

<div class="grid cards" markdown>

- **Use it**

    [Getting started](getting-started.md) ·
    [Environments](environments.md) ·
    [API reference](api.md)

- **Beat the reference**

    [Comparing an agent with the reference](comparing.md) ·
    [Certified values](certified-evaluation.md) ·
    [Transfer track](transfer-track.md) ·
    [RL protocol](rl-protocol.md) ·
    [RL results](rl-baselines.md)

- **Trust the numbers**

    [Physics methodology](PHYSICS_METHODOLOGY.md) ·
    [Model review checklist](model-review-checklist.md) ·
    [Reward shaping](reward-shaping.md) ·
    [Testing](testing.md)

- **Contribute**

    [Contributing](https://github.com/YannBerthelot/TargetGym/blob/main/CONTRIBUTING.md) ·
    [Roadmap and known gaps](roadmap.md) ·
    [Functional structure](functional-structure.md)

</div>
