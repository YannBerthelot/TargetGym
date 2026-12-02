# Certified values

`tg.score` compares your policy with the reference on ten fixed seeds per
scenario. That is the charter's result, and it is cheap, but it is an estimate:
ten seeds say little about what the policy costs on average.
`target_gym.certified` gives that average, the policy's **value**, with a
standard error, to whatever precision you pay for. Use it to:

- check a learned critic, a value estimate or an off-policy evaluation against
  ground truth;
- compare two policies whose gap is smaller than ten seeds can resolve;
- measure the sim-to-real gap on [hidden plants](transfer-track.md).

## The value of a policy

```python
# doc: records -- builds a frozen reference
import target_gym as tg
from target_gym import certified

ref = tg.make_reference("cstr")
v = certified.value("cstr", ref, "normal", episodes=16, method="mc")
print(f"{v.mean:.4f} +- {v.se:.4f} over {v.episodes} episodes ({v.method})")
```

`value(task, policy, scenario)` is the expected cost per step that `tg.score`
reads on one seed: the scenario at the reference's parameters, read over the
task's scored window with its edge charge, and the reactor on its 7-day runs.
Leave out `scenario` for the whole suite, the scenarios weighted by their share
of operating time. `v.scenarios` then holds each scenario's own value. Lower is
better, as for `J` everywhere in TargetGym.

The policy takes the forms `tg.score` takes, `policy(obs) -> action` or the
experts' `reset` and `step`, and it runs compiled, every episode at once. A
policy that keeps Python state, or reads the simulator's state, is refused.

## How many episodes

The standard error falls as one over the square root of the episodes. Two
estimators are offered, both unbiased:

- `"mc"` runs independent episodes, each on a fresh seed, exactly as `tg.score`
  runs a seed. Given `seeds=`, it runs those, so on a task card's seeds it
  reproduces the card's numbers.
- `"rqmc"` places each episode's reset (its initial state, and on the reactor
  the whole run's world) on a scrambled Sobol point, and leaves each step's
  noise to the episode's key. Where the reset carries most of the variance, it
  reaches the same error with far fewer episodes. Its error comes from 8
  independent replicates.

`method="auto"`, the default, picks per task what was measured faster:

| Task | Method | Episodes MC needs per RQMC episode, per scenario |
|---|---|---|
| cstr | rqmc | 100 to 119 000 |
| reactor | rqmc | 9 to 107 (107 on baseload, 89 % of the weight) |
| distillation | rqmc | about 1 on its normal days (instrument noise), 20 to 11 000 on its feed steps |
| hvac | rqmc | 1.2 to 2.6 |
| wind_turbine | mc | not certifiable as frozen: see below |

The figures come from `scripts/certified_compare.py`: the reference, 1 024
episodes each way, per scenario. As a guide, 1 024 episodes of the reactor's
reference take about 3 minutes per scenario on two CPU cores, and of cstr a few
seconds.

## What it cannot tell you

- **Rare events.** A standard error is honest only if the episodes saw the
  events that carry the cost. A trip that happens once in ten thousand episodes
  but costs a thousand times an ordinary one is missed by a thousand episodes,
  and the error bar does not show it. Watch `v.trip_rate`, the share of
  episodes that tripped. wind_turbine as frozen is such a case: about one
  window in a thousand holds a cascade of overspeed trips that carries most of
  its value, so its value is not certifiable until that is fixed.
- **Slow policies.** An MPC that takes hours an episode is out of reach. Its
  lines stay on the task card's seeds.
