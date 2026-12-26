# GPU study: what a Warp-style rewrite would buy TargetGym

Status: study, 2026-11-30, kept as a record on the owner's decision of
2026-12-26. Nothing here ships. The prototype scripts this page names under
`scripts/gpu_warp_study/` are not in the repository: the scripts stay on the
branch `study/gpu-warp` (draft PR 353, closed). Nothing in `target_gym` imports
the scripts, and no plant, manifest or fingerprinted file changed.

The question (owner, via the pilot session): could TargetGym gain on GPU what
MuJoCo Warp (MJWarp) gained over MJX, for RL env stepping and for the MPC solver
behind the v1 records, and at what cost? The owner's follow-up: is there a
differentiable kernel that makes the MPC much faster, since it is the main
bottleneck; could MPPI do as well and faster; how can compiling be made
faster, after how many steps does a slower compile pay, and does domain
randomisation compile for ages? Sections 5 to 7 answer those.

**In short:** no Warp. The MPC's biggest waste is a restoration rollout it runs
on every iteration; running it only when needed makes a GPU iteration 2.0x
faster (1.1x on CPU, bit for bit), and the per-stage KKT linear algebra is the
next target. On the record path at its real 120-stage horizon, 8 episodes
batched on GPU with that fix run 16x faster per episode-step than a 4-core
CPU process (PR 347's figures were taken at a 12-stage horizon). With XLA's
deterministic flag (2 % slower) the GPU results repeat bit for bit, and with
or without the fix; whole wind episodes then cost within -2.9 to +4.2 % of the
CPU record's, so a GPU record would be a new record, not the CPU's values.
Derivative kernels work in Pallas but buy at most about 1.3x after that. MPPI is not as good, by two to three orders of magnitude. Domain
randomisation compiles once, and the persistent cache removes 89 to 94 % of
an env rollout's compile (about 60 % of the solver's).

## 1. What MJWarp did, and why it is faster

MJWarp is MuJoCo's pipeline rewritten as NVIDIA Warp kernels. MJX can call it
from JAX (`impl="warp"`) through XLA's FFI. The sources name these speed sources:

- **One thread per world, with real branches.** MJWarp kernels launch with
  `dim=nworld`, and a world that has finished returns early. The constraint
  solver stops once every world has converged, through `wp.capture_while`, a
  conditional node inside a CUDA graph ([mujoco_warp], `_src/solver.py`;
  [mjwarp docs]).
- **Dynamic work instead of padding.** MJX in JAX generates a fixed number of
  contacts and constraints per step, so every world pays for the worst case.
  MJWarp generates a dynamic number into one pool shared by all worlds
  ([mjx docs], [playground #197]).
- **Branchy collision code in kernels.** The MJX docs say accelerators handle
  branching code poorly, so MJX in JAX uses a branchless broadphase and a
  branchless SAT for meshes, which "suffers in both runtime and memory for larger
  meshes". MJWarp uses GJK/EPA and its own colliders ([mjx docs], [mjwarp docs]).
- **Tile ops and sparsity.** Active degrees of freedom are packed into a fixed
  workspace and factored with Warp's tile ops (blocked Cholesky), and sparse
  Jacobians skip the zeros ([mjwarp docs]).
- **CUDA graph capture**, "typically significantly faster" than plain kernel
  launches ([mjwarp docs]).

What it costs, in the same sources:

- **No gradients.** MJX-Warp "has no immediate plans" for autodiff ([mjx docs]);
  MJWarp is "considering" it ([mjwarp docs], issue #500).
- **Determinism is opt-in.** GPU runs are not deterministic by default; with
  `opt.deterministic=True` they are bitwise reproducible on the same GPU and
  `nworld` ([mjwarp docs]).
- **The JAX bridge has rough edges.** No `pmap`; `data.where` resets do not work
  out of the box; the default graph mode recaptures when XLA's buffer pointers
  move, and on Humanoid a recapture every step drops 2.96M steps/s to 0.80M
  (pure Warp 3.35M; hardware not stated) ([mjx docs]).

The gains depend on the scene. DeepMind's Playground thread reports 1.5 to 2x
more throughput with Warp on manipulation environments, and says JAX "is
performant for a small number of fixed collisions and primitive collisions"
([playground #197]). NVIDIA's posts report 152x (locomotion) and 313x
(manipulation) over MJX on an RTX 4090 ([nvidia isaac-lab]), without naming the
scenes or batch sizes. Each figure in this section was fetched twice.

**Which causes apply to TargetGym.** TargetGym has no contacts, no collision
detection and no constraint solver in its plants. Its steps are fixed-size ODE
integrations over a few to a few dozen states. So the big MJWarp causes (dynamic
contact pools, branchy collision, sparse constraint solves) have no counterpart.
Three causes can apply:

- **Both branches of every `where`.** The gymnax auto-reset and the trip
  restart (`base.failure_kernel`) compute a fresh plant on every step for every
  world. A per-world kernel only resets the worlds that need it.
- **Kernel launches and loops.** Small batches are launch-bound, and the
  plants' sub-step `lax.scan`s become nested `while` loops on GPU.
- **Memory traffic between fused kernels.** XLA splits a step into many
  kernels that pass intermediates through GPU memory; one kernel per step reads
  the state once and writes it once.

Section 2 measures each.

[mujoco_warp]: https://github.com/google-deepmind/mujoco_warp
[mjx docs]: https://mujoco.readthedocs.io/en/latest/mjx.html
[mjwarp docs]: https://mujoco.readthedocs.io/en/latest/mjwarp/index.html
[playground #197]: https://github.com/google-deepmind/mujoco_playground/discussions/197
[nvidia isaac-lab]: https://developer.nvidia.com/blog/train-a-quadruped-locomotion-policy-and-simulate-cloth-manipulation-with-nvidia-isaac-lab-and-newton
[warp jax]: https://nvidia.github.io/warp/v1.19/_sources/user_guide/interoperability/jax.rst.txt
[warp changelog]: https://raw.githubusercontent.com/NVIDIA/warp/main/CHANGELOG.md

## 2. Where TargetGym's GPU time goes today

### Set-up

- **GPU:** one NVIDIA L40S (bob's GPU 2, 46 GB, 96 MB L2), JAX 0.11.2 with
  CUDA 12 plugins, Python 3.12. Every GPU figure below comes from that GPU
  unless it says otherwise. GPU 3 ran correctness checks only.
- **CPU:** smithers, two Intel Xeon E5-2687W v4 (Broadwell, 2016; 24 cores,
  48 hardware threads), JAX 0.11.2, Python 3.14, idle at the time (load 1.2).
  "8 threads" is `taskset -c 0-7`; "48 threads" is the whole machine. bob's
  CPUs were too loaded to time (load 110 to 200 of 168 allowed). A newer CPU
  would be faster per core, so read the CPU columns as an order of magnitude.
- **The rollout** (`scripts/gpu_warp_study/bench_step.py`): a jitted
  `lax.scan` of 64 steps over a vmapped step, keys and uniform actions drawn
  inside the loop, and the observation, reward, done flag and measured reward
  summed per world so the compiler keeps them. Each rate is the best of three
  timed groups of at least one second, after the call that compiles.
- **Modes:** `step` is gymnax's `step`, what an RL loop pays. `step_env`
  skips gymnax's auto-reset. `plant` also skips the trip restart's fresh plant
  (`base.failure_kernel`), so it is the work a per-world kernel would do on a
  step with no reset.
- **Plants:** `cstr` (a small ODE, one RK4 step), `wind_turbine` (four RK4
  sub-steps over two tables, a rainflow count), `reactor` (six sub-steps, each a
  TR-BDF2 solve of the stiff block and RK4 on the rest), `plane` (four inner
  steps of the flight-control loop; its reset trims the aircraft by Newton).
- **Contamination check:** another session's PPO job used GPU 2 for a few
  minutes at the start of the first sweep. A recheck of the `step` rows matched
  within 3 % for `wind_turbine` and `reactor`, but the first `cstr` rows read up
  to 30 % low. The tables use the recheck for `cstr`'s `step` row.

### Throughput (millions of env steps per second)

GPU (L40S), by batch size:

| plant | mode | 1e2 | 1e3 | 1e4 | 1e5 | 1e6 |
| --- | --- | --- | --- | --- | --- | --- |
| `cstr` | step | 2.92 | 27.7 | 245 | 1360 | 636 |
| | plant | 3.95 | 34.0 | 303 | 1680 | 740 |
| `wind_turbine` | step | 0.627 | 5.67 | 50.0 | 201 | 138 |
| | step_env | 0.731 | 7.06 | 61.4 | 278 | 178 |
| | plant | 0.805 | 7.92 | 67.3 | 373 | 217 |
| `reactor` | step | 0.211 | 1.91 | 17.1 | 82.6 | 30.3 |
| | plant | 0.219 | 2.03 | 18.0 | 89.2 | 31.1 |
| `plane` | step | 0.054 | 0.691 | 6.64 | 34.8 | 19.7 |
| | step_env | 0.121 | 1.04 | 13.1 | 63.9 | 37.1 |
| | plant | 0.522 | 4.54 | 47.6 | 363 | 273 |

CPU (smithers), `step` mode:

| plant | 8 threads, 1e2 | 8 threads, 1e3 | 8 threads, 1e4 | 48 threads, 1e4 | 48 threads, 1e5 |
| --- | --- | --- | --- | --- | --- |
| `cstr` | 0.253 | 0.437 | 0.564 | 0.495 | 0.822 |
| `wind_turbine` | 0.038 | 0.078 | 0.125 | 0.143 | 0.222 |
| `reactor` | 0.051 | 0.064 | 0.104 | 0.093 | 0.165 |
| `plane` | 0.010 | 0.015 | 0.017 | 0.018 | 0.026 |

What the tables say:

- **The GPU already wins by two to three orders of magnitude.** At batch 1e3
  the L40S runs 30x (`reactor`) to 75x (`wind_turbine`) the CPU on 8 threads,
  and at its best batch 500x (`reactor`) to 1650x (`cstr`) the whole CPU at its
  best. XLA on CPU barely uses more threads: 48 at batch 1e4 run no faster
  than 8. At 1e5 worlds, `wind_turbine` steps 200 million times a second, so
  the protocol's largest budget of 1e7 steps takes 0.05 s of env time. In RL the
  policy network costs more than that.
- **Up to batch 1e4 the time per step is flat:** 34 to 41 us (`cstr`),
  160 to 200 us (`wind_turbine`), 470 to 590 us (`reactor`) and 1.5 to 1.9 ms
  (`plane`) whatever the batch. That is latency (kernel launches, loop
  control) rather than arithmetic, and it is where one kernel per step helps
  most (section 3).
- **From 1e5 to 1e6 every plant gets slower** per step: 1.5x to 2.7x. The
  L40S has a 96 MB L2 cache. A `wind_turbine` world holds about 300 bytes of
  state, so 1e5 worlds stay in cache between XLA's kernels and 1e6 do not. Past
  that point each kernel boundary costs a trip to GPU memory.
- **Both branches of every reset are paid on every step.** gymnax's auto-reset
  and the trip restart each compute a fresh plant for every world on every
  step, and keep it only where an episode ended or tripped. `step` against
  `plant` measures the bill: 1.2 to 1.35x on `cstr`, 1.3 to 1.9x on
  `wind_turbine`, under 1.1x on `reactor`, and 7 to 14x on `plane`, whose reset
  trims the aircraft with a Newton loop over a 3x3 `jnp.linalg.solve`. On GPU
  that solve becomes batched cuBLAS LU calls (`getrf`, `trsm`) on every step.
  The CPU pays it too: `plane` runs 6.7 to 8.4x faster in `plant` mode there.

### Profile (nsys, batch 1e3 unless stated, GPU 2)

Captured over the timed calls only (`cudaProfilerStart`/`Stop` around them,
`--cuda-graph-trace=node`), so compilation and autotuning stay out. Per env
step, `step` mode:

| plant | kernels | CUDA graph launches | other launches | GPU busy | what dominates |
| --- | --- | --- | --- | --- | --- |
| `cstr` | 20 | 1 | 0 | 26 us | 20 small fusions at 1 to 3 us each |
| `wind_turbine` | 99 | 6 | 0 | 145 us | about 100 fusions at 1 to 2 us; the 4 RK4 sub-steps are a loop |
| `wind_turbine`, plant mode | 71 | 6 | 0 | 105 us | the reset adds 28 kernels |
| `reactor` | 269 | 32 | 12 | 406 us | the 6 x TR-BDF2 sub-step loops, each a graph launch |
| `plane` | 528 | 31 | 312 | 1090 us | the reset's Newton trim: gathers (12 us each) and batched cuBLAS LU (`getrf`, `trsm`) that cannot join a graph |
| `plane`, plant mode | 98 | 6 | 0 | 193 us | the flight-control loop's fusions |
| `wind_turbine`, batch 1e6 | 112 | 6 | 0 | 6.9 ms | a few large memory-bound fusions (1.2 ms, 0.6 ms, 0.6 ms) |

So, against the MJWarp list:

- **Launch count.** XLA on JAX 0.11.2 already captures the step into CUDA
  graphs (command buffers), so host launch overhead is mostly gone. What is
  left is the number of kernels: each costs 1 to 3 us of GPU time even when it
  touches only 1e3 worlds, and a step runs 20 to 528 of them. One kernel per
  step removes that floor.
- **Loops.** Each `lax.scan` inside the step becomes a loop of graph launches.
  Unrolling the plants' short sub-step scans (`--unroll-inner`, a patch in the
  bench process only) cut the reactor's 32 graph launches to 1 and ran it 1.15
  to 1.4x faster, `wind_turbine` up to 1.2x, `cstr` within noise, and made
  `plane` 2.6x slower at small batch (its unrolled Newton multiplies the
  library calls).
- **Gathers.** No gather kernel appears among wind's costliest: the Cp/Ct
  lookups fuse into their neighbours. Only the plane's trim gathers stand out.
- **Both branches of `where`.** The resets (section 2, the `plant` rows) cost
  more than any single other cause on `plane` and `wind_turbine`.
- **Memory traffic.** At 1e6 worlds a step takes 6.9 ms, which at the L40S's
  864 GB/s is room for up to 6 KB of traffic per world: ten times what reading
  and writing a world's state (about 300 bytes) once would take.

### The MPC solver behind the v1 records

Draft PR 347 measured it (wind's v1 probe line, horizon 120, an L40S): a serial
GPU solve is about 1.7x the CPU on JAX 0.11.2, batching 4 to 16 episodes in
lockstep gives another 2.2 to 2.6x per episode, and JAX 0.11.2 is about 4x
faster than 0.6.2 per solver iteration on CPU. Those numbers stand; this study
did not rerun them. What the code says about where that GPU time goes
(`oracles/shooting.py`, `oracles/ipm.py`):

- Each IPM iteration differentiates every stage: `jax.vmap` over the stages of
  `jax.jacfwd(stage)`, and a Hessian of the Lagrangian as `grad` of `jvp` per
  row (`stage_derivatives`). A stage runs `block` plant steps in a `lax.scan`,
  and wind's plant step holds its own 4-step RK4 scan.
- The KKT system is factored and solved stage by stage (`stage_kkt_factor`,
  `stage_kkt_solve_factored`): `lax.scan`s of small dense Cholesky, `cho_solve`,
  `inv` and `solve` calls.
- Around those sit the IPM's own `while_loop`s (barrier update, inertia
  correction, second-order correction, backtracking).

That is the small-batch regime of section 2 at its worst: short dependent
chains of tiny kernels and library calls inside nested loops. Batching episodes
(PR 347) widens every kernel at no extra launch cost, which is why it pays on
GPU and not on CPU. Section 5 measures where a solve's time goes.

## 3. One Warp prototype: wind's plant step

**Why wind.** Among the four plants it has the most per-step work that one
kernel could keep in registers: four RK4 sub-steps, three table lookups per
right-hand side, and a 16-deep rainflow count with real early exits. Its v1
record is also the slowest. `reactor` was the other candidate, but part of its
time is in sub-step loops that plain unrolling already shortens (section 2).
`plane`'s biggest cost is its reset, which section 8 treats in JAX.

**What was ported.** `scripts/gpu_warp_study/warp_wind.py` ports
`energy/wind_turbine/env.compute_next_state` (the plant step: actuator ramps,
turbulence, gust and curtailment, the RK4 sub-steps with dynamic inflow, the
rainflow count, the mean wind) to one Warp thread per world, called from JAX
with `wp.jax_kernel` (warp-lang 1.17.0, from an existing scratch venv on bob;
nothing was added to `pyproject.toml` or the lockfile). The three normal draws
the JAX step makes from its key are drawn in JAX and passed in, so the two can
be compared number for number. The observation, reward and trip restart stay
in JAX. The state is packed into one `(48, B)` float array and one `(4, B)`
int array.

`scripts/gpu_warp_study/pallas_wind.py` writes the same step as vector code
over a block of worlds, where every branch is a select. It runs two ways: as
one Pallas (Triton) kernel per step, and as plain jitted XLA (`xla_vec`), which
separates "rewritten for the GPU" from "fused into one kernel".

**Size.** Budget stated before writing: 300 lines for the Warp port, 950 for
all study code. Measured after `ruff format`: 429 for the Warp port (29 of
them the gradient check's kernel), 1313 for all of it (`bench_step.py` 225,
`compare_wind.py` 289, `pallas_wind.py` 281, `grad_check.py` 89), so 43 % and
38 % over. The overrun is the gradient check, the bench's extra modes and the
Pallas comparison. The follow-up's probes (sections 5 to 7: `mpc_probe.py`,
`hlo_attrib.py`, `pallas_ad.py`, `mppi_probe.py`, `compile_probe.py`,
`hybrid_step.py`) add 1003 lines, with no budget set before writing them;
`record_path_probe.py` came in at 146 lines against a budget of 150, and
`full_episode_probe.py` at 76, with no budget set before writing it.

### Agreement

Oracle: the repository's `compute_next_state`, jitted and vmapped, float32, on
the same GPU, from 1000 varied states (200 warm-up steps of random actions,
then a third of the worlds in a gust, a third curtailed to 70 %, every tenth
tripped), with the same keys and actions.

Tolerance: 1e-4 of each field's RMS over the batch after one step. Both sides
are float32 (unit roundoff 6e-8) and a step chains 17 right-hand sides of
about 60 operations each, so a different but valid order of operations and
FMA contraction can move a result by up to about 1e3 roundoffs, 6e-5.
Discrete outcomes (rainflow depth, trips) must match exactly.

| | Warp | Pallas (batch 1024) | `xla_vec` |
| --- | --- | --- | --- |
| worst field after one step, relative to its RMS | 3.3e-5 (damage) | 1.9e-5 (damage) | 1.8e-5 (damage) |
| every other field | at most 1.8e-6 | under 1e-5 | under 1e-5 |
| rainflow depth and trips, one step | identical | identical | identical |
| 200-step window, largest gap on rotor speed | 9.1e-5 rad/s | 10 steps only: 6.2e-7 | 8.1e-5 rad/s |
| 200-step window, largest gap on power | 217 W of 5 MW | 10 steps only: 1.2 W | 193 W |
| window's trips and rainflow depths | identical | identical | identical |
| bitwise repeatable (same inputs, twice) | yes | yes | yes |

The damage term is a small difference of sums of fourth powers, so it carries
the most rounding; matching JAX's slot-by-slot summation brought the Warp
port's gap from 3.9e-3 to 3.3e-5. At batch 1000, which is not a multiple of its
128-world block, the Pallas kernel returned wrong values and NaNs in valid
worlds and was not repeatable; at 1024 it agreed. Not diagnosed further; a
real port would pad the batch.

### Throughput of the plant step alone (GPU 2, L40S)

Millions of plant steps per second, keys, actions and the three normal draws
included. The Pallas kernel needs a batch that is a multiple of its block, so
the second table runs every implementation at 1024, 102 400 and 1 024 000.

| implementation | 1e3 | 1e4 | 1e5 | 1e6 |
| --- | --- | --- | --- | --- |
| JAX, `compute_next_state` vmapped | 7.3 | 69 | 361 | 242 |
| `xla_vec`, the same step as vector code | 19 | 166 | 632 | 269 |
| Warp kernel | 22.4 | 209 | 795 | 531 |

| implementation | 1024 | 102 400 | 1 024 000 |
| --- | --- | --- | --- |
| JAX, `compute_next_state` vmapped | 7.4 | 407 | 244 |
| Warp kernel | 21.7 (2.9x) | 813 (2.0x) | 528 (2.2x) |
| Pallas kernel | 29.4 (4.0x) | 911 (2.2x) | 536 (2.2x) |

Compile time: Warp 1.7 to 2.4 s (kernel cached on disk after the first build),
JAX 4.6 to 6.5 s, `xla_vec` 14 to 21 s, Pallas 9.7 to 11.2 minutes per batch
size (the grid is part of the compiled program).

Read with section 2: at small batch most of the gain comes from rewriting the
step for the GPU (no inner scan, lookups by index arithmetic), which plain XLA
already gets (`xla_vec`); at 1e6 worlds only a single kernel keeps the gain,
because the state then no longer fits in L2 between XLA's kernels. The plant
step is 55 to 80 % of `wind_turbine`'s full `step` time, so these speedups
shrink in an RL loop unless the reset, the observation and the reward move into
the kernel too.

### What JAX transformations still work

| | Warp kernel | Pallas kernel | `xla_vec` |
| --- | --- | --- | --- |
| `jax.jit` | yes | yes | yes |
| `jax.vmap` over a further axis | runs, but returns wrong numbers (one lane off by 4e4, the other NaN), no error | yes, exact | yes, exact |
| `jax.grad` | no: "The FFI call ... cannot be differentiated" | no: "Linearization failed" | yes |
| `jax.jvp`, `jacfwd` | no, same error | no (internal error in `pallas_call`'s JVP) | yes |
| with `enable_backward=True` (RK4 part only) | `grad` works and matches JAX AD and a float64 central difference (median relative error about 1e-7 on most inputs); `jvp` fails, since it is a `custom_vjp`; the batch size is fixed when the wrapper is built | | |

At a non-smooth point (the `max(omega, 1e-3)` floor of a tripped world) Warp
and JAX AD pick different one-sided derivatives (1.0 against 45), as two
autodiff systems may.

Section 5 gets the derivatives another way: forward mode traced inside a
Pallas kernel's body, which works.

### The kernel inside a full RL step (the non-gradient route)

`hybrid_step.py` runs wind's whole RL step at batch level with the Warp
kernel as its plant: the actuator, the kernel, then reward, info and
observation in vmapped JAX. The trip restart's fresh plant is skipped, as in
the bench's `plant` mode, and `--compact` adds the bench's compacted resets.
Millions of full steps per second, GPU 2:

| | 1e3 | 1e4 | 1e5 | 1e6 |
| --- | --- | --- | --- | --- |
| JAX `step` today | 5.9 | 51 | 203 | 138 |
| JAX, no restart (`plant` mode) | 7.9 | 67 | 373 | 217 |
| Warp plant, no restart | 11.1 (1.41x) | 106 (1.57x) | 481 (1.29x) | 383 (1.77x) |
| JAX with compacted resets (`compact_cond`) | 6.2 | 58 | 302 | 201 |
| Warp plant with compacted resets | 8.6 (1.38x) | 68 (1.18x) | 368 (1.22x) | 291 (1.45x) |

The ratios compare like with like (the row above each). So in a real RL loop
the kernel adds 1.2 to 1.45x on top of the JAX-only reset fix, and the two
together give 1.3 to 2.1x over today's `step`. The Warp module's first build
took 68 s on bob (loaded by other jobs); phase 1's "about 2 s" was a load
from Warp's kernel cache, which is what every later run sees (10 ms here).

## 4. Pallas against Warp

Pallas is part of JAX (`jax.experimental.pallas`), so it is the JAX-native way
to write one kernel per step. On this step:

| | Warp | Pallas (Triton) |
| --- | --- | --- |
| speed over the JAX step | 2.0 to 3.1x | 2.2 to 4.0x |
| programming model | one thread per world, real branches and early exits | a block of 128 worlds as vectors, branches as selects |
| batch size | any | a multiple of the block, or padded (at 1000 it gave wrong values) |
| compile | 68 s on its first build, then about 2 s from its disk cache | 10 to 11 minutes per batch size as written; rolling its loops is the fix to try (section 5 cut a kernel's compile 62x that way) |
| `vmap` | wrong numbers, silently | exact |
| `grad`, `jvp` | none through the FFI; reverse mode only with `enable_backward`, fixed batch, no `output_dims` | none |
| new dependency | `warp-lang` (wheels about 150 MB; 1.18 removed the `warp.jax_experimental` namespace; 1.19 wheels need driver R580 or newer) | none |
| hardware | NVIDIA GPUs, and CPU through FFI since 1.16 | GPUs through Triton; TPU needs a separate Mosaic kernel |

Selects cost little here: the step's branches (gust, trip, induction formula,
rainflow passes) are cheap next to its 17 right-hand sides, so a branchless
block runs as fast as per-world threads. Warp's per-thread model would matter
more for long, data-dependent loops, such as an iterative solve whose
iteration count varies by world; no TargetGym plant step has one, but the
plane's reset trim and the reactor's TR-BDF2 come closest.

So Warp offers nothing on this workload that JAX cannot reach on its own. The
same speed comes from Pallas, or, below 1e5 worlds, mostly from plain JAX code
written for the GPU (`xla_vec`). Pallas's compile time is the obstacle, and it
was not worked on here (rolling the rainflow and sub-step loops into in-kernel
loops would be the first thing to try).

## 5. The MPC solver on GPU

`mpc_probe.py` builds wind's observing line as `observation_only_mpc` does,
on the true state and without the filter: `make_wind_turbine_mpc` with the
online rainflow rows and 120 one-step stages (`OBSERVING_HORIZON`), in float64,
JAX 0.11.2, GPU 2. It runs the first 12 (or 20) steps of seed 200 on the first
scored scenario, so the plan is warm, then re-solves the last state from the
same warm start.

### Solve time and compile, as the code stands

| | persistent cache cold | cache warm | inner scans unrolled |
| --- | --- | --- | --- |
| compile, each of the three solve programs | 129 to 133 s | 47 to 51 s | 294 to 297 s |
| warm solves along the episode | 0.50 to 4.3 s, 3 to 31 iterations | 0.37 to 3.8 s | about the same |
| re-solve of the last state | 4.10 to 4.13 s, 31 iterations | 3.82 to 3.86 s | 3.85 to 3.95 s, 30 iterations |
| per IPM iteration | about 133 ms | about 124 ms | about 129 ms |

### Where an iteration goes

nsys (`--cuda-graph-trace=node`) over 85 re-solve iterations, each kernel
joined to the source file that wrote it through the optimized HLO dump
(`hlo_attrib.py`). Tracing inflates the busy time; the shares stand.

| source | as the code stands | restoration under `lax.cond` |
| --- | --- | --- |
| plant model (`wind_turbine/`, `integration.py`, `base.py`) | 41.7 %, 22 278 kernels | 17.5 %, 4 005 kernels |
| the planner's cost and hinges (`controller.py`) | 28.5 %, 6 304 | 8.3 %, 496 |
| cuBLAS and cuSOLVER calls (the KKT's) | 19.2 %, 3 881 | 48.6 %, 3 881 |
| `ipm.py`: `stage_kkt_solve_factored` | 7.7 %, 5 474 | 18.8 %, 5 353 |
| `ipm.py`: `stage_kkt_factor` | 1.8 %, 1 470 | 4.5 %, 1 470 |
| `ipm.py` loop, `shooting.py`, other | 1.2 %, 768 | 2.2 %, 532 |
| GPU busy per iteration | 108 ms, 40 178 kernels | 43 ms, 15 737 kernels |

About 40 000 kernels of about 2.7 µs each: the solve is bound by its kernel
count, not its arithmetic. The plant and cost kernels added up to 28 582, which
is 238 for each of the 120 stages: a loop over the stages, not the stage
derivatives (those are vmapped over the stages, so their count does not grow
with the horizon).

### Fix 1: the restoration rollout runs on every iteration

`ipm.py` computes `z_r = restore(z)` on every iteration (line 416) and keeps
it only after a failed line search (`jnp.where(resto, z_r, z)`). `shooting.py`'s
`restore` re-simulates the states from the moves, a `lax.scan` over the 120
stages. So every iteration pays a sequential 120-stage rollout it almost never
uses: section 2's both-branches pattern again.

`mpc_probe.py --cond-restore` rebuilds `interior_point` from its own source
with that line as `jax.lax.cond(resto, restore, lambda q: q, z)` (the file is
not changed). Result, GPU 2:

- **Per iteration, 2.0x faster:** re-solves of 32 iterations take 2.02 to
  2.05 s (63 ms an iteration, from 124 to 133 ms). Solves along the episode
  take 1.9 to 2.6x less time at equal iteration counts (20 iterations: 1.22 s
  against 2.42 to 2.57 s).
- **Kernels per iteration** fall from 40 178 to 15 737, GPU busy time from
  108 to 43 ms (second column above).
- **Results:** the IPM's iteration path moves with any change to the
  compiled program, the profiler and HLO dump included: the plain solver took
  12, 19 and 18 iterations on the 6th to 8th solves without them and 10, 13
  and 15 with them. With them, the plain, unrolled and conditional solvers gave
  the same 20-step reward to every digit. Without them, the conditional
  solver's 12-step reward differs from the plain one's by 3e-4 relative. So the
  fix changes no more than recompiling already does. With XLA's deterministic
  flag it is bit for bit on GPU too (below, "Reproducible GPU results"): the
  default GPU kernels' summation order is what moves the path.
- **CPU** (smithers, 8 cores of a Xeon E5-2687W v4; the records run on
  CPU): 1.1x, and bit for bit. Re-solves of 26 iterations take 16.2 s
  against 17.8 s (622 against 685 ms an iteration), with the same iteration
  counts and the same reward to every digit. On CPU the rollout is a small
  part of an iteration; on GPU it was most of the kernels.
- **GPU against CPU, per iteration:** 63 ms on the L40S after the fix against
  685 ms on those 8 cores, about 11x (5x before the fix). The wind v1 record
  now running on bob uses CPU processes only.

`ipm.py` is in no plant fingerprint and no v1 manifest (`provenance.py`,
`v1.py`), so the change restamps no task.

### The record path on GPU, at the record's horizon

PR 347 timed wind's record path (`observation_only_mpc` with its filter,
through `run_policy`) on bob, but cut each episode to 12 steps by setting
`max_steps_in_episode` to 12. The Oracle never plans past the episode
(`self.P = min(P, n_ep)`, H12), so those runs planned 12 stages shrinking to 1,
not the record's 120, and its per-step times and record-cost table are 7 to
12 times lower than at 120 stages (0.56 s against 6.66 s on CPU, 0.29 s
against 2.11 s on GPU). `record_path_probe.py` reruns its harness (PR 347's
`lockstep.Batch`) with the episode left at 2400 steps, so the Oracle plans 120
stages, cut at 12 steps by `run_policy`. Fix 1 is applied as in the probe
above; under `lockstep`'s `vmap` its predicate is summed over the lanes with a
named axis, so it stays a `lax.cond` and the restoration runs for every lane
when any lane needs it. bob, 4 pinned cores each, under the wind record's
load, seed 200 on (seeds 200 to 207 when batched):

| run | s per episode-step | against the CPU today | peak memory of the process |
| --- | --- | --- | --- |
| CPU, as today | 6.66 | 1.0x | 3.9 GB |
| CPU, fix 1 | 6.18 | 1.08x | 3.9 GB |
| GPU 2, one episode | 2.11 | 3.2x | 3.7 GB |
| GPU 2, one episode, fix 1 | 1.21 | 5.5x | 3.7 GB |
| GPU 2, 8 episodes in lockstep (PR 347 as is) | 0.635 | 10.5x | 4.2 GB |
| GPU 2, 4 episodes in lockstep, fix 1 | 0.65 | 10x | 4.0 GB |
| GPU 2, 8 episodes in lockstep, fix 1 | 0.41 | 16x | 4.2 GB |

- **Batching alone** (PR 347 as is) gives 3.3x over one GPU episode at 120
  stages (2.11 s to 0.635 s), and fix 1, kept under the `vmap`, 1.55x more
  (0.41 s).
- **Results:** on CPU, fix 1 left every action and iteration count unchanged.
  On GPU, batched lanes matched the one-episode solve of the same program bit
  for bit (seed 200, with and without fix 1). Across programs the GPU moves:
  seed 200's 12-step reward was -2.0803e-4 on CPU, -2.0846e-4 on GPU (0.2 %
  off) and -2.1096e-4 on GPU with fix 1 (1.2 % off). Over the 8 seeds, fix 1
  moved the 12-step reward by under 3 % on six and by about 33 % on two
  (seed 201: -1.586e-4 against -1.194e-4; seed 206: -0.972e-4 against
  -1.487e-4), with different iteration counts: the solves stop at other points
  within tolerance and the episodes part. The next subsection traces that to
  the default GPU kernels and follows it over whole episodes.
- **A wind record** is 144 000 episode-steps (PR 347's count): about 266
  process-hours of 4 cores at 3.9 GB each on CPU as today, or about 16
  GPU-hours in one 4.2 GB process at 8 episodes with fix 1. These pinned
  runs are an upper bound on the CPU's rate; the live record's 54 unpinned
  processes contend for cores.

### Reproducible GPU results

XLA has a switch for this: `XLA_FLAGS=--xla_gpu_deterministic_ops=true`. It
makes XLA use deterministic kernels only, with no floating-point atomics in
scatters and reductions (the solver's scatter-adds among them). The promise is
the same bits from the same program on the same GPU model, JAX and CUDA, run
after run. It does not make two different programs agree. A code change such
as fix 1, another GPU model or another JAX version still rounds differently, as
two CPU programs do: the CPU records are bit for bit only for one program on
one CPU (`record_v1.host()`). The 12-step probe, 8 lanes with fix 1, on bob's
GPU 1:

- **Without the flag, not quite reproducible.** The same program run twice (on
  GPU 2, then GPU 1) gave the same bits on 7 lanes of 8. On seed 204 the IPM's
  iteration counts parted from the fifth solve and one action at step 9, by one
  float32 step (6e-8). The 12-step reward agreed to 10 digits.
- **With the flag, a different program.** Against the default, the 12-step
  reward moved 0.2 to 22 % (seed 201 22 %, seed 206 13 %), as with fix 1. It
  cost 2 % (3.46 s a lockstep step against 3.40 s).
- **With the flag, reproducible.** A second run, compiled afresh in its own
  process on the same GPU while two other jobs shared it, gave the same bits
  as the first on all 8 lanes: every action and every iteration count.

Whole episodes then tested whether the parting at 12 steps lasts.
`full_episode_probe.py` runs the record's own line (`observation_only_mpc` on
`scenario_params`, each episode through `scorecard.host_episode`, as the
record saves it) for normal seeds 203, 206 and 207, all 2400 steps, in
lockstep on GPU 1 with the flag. The code was the record's commit (681649b6)
plus PR 347's `lockstep.py`, and the CPU record's saved episodes were the
reference (bob's EPYC 9454):

| seed | CPU record | GPU, fix 1 | GPU, no fix | GPU against CPU |
| --- | --- | --- | --- | --- |
| 203 | 1.2130e-5 | 1.1775e-5 | 1.1775e-5 | -2.9 % |
| 206 | 1.2625e-5 | 1.3158e-5 | 1.3158e-5 | +4.2 % |
| 207 | 1.5316e-5 | 1.5385e-5 | 1.5385e-5 | +0.4 % |

- **Fix 1 changes nothing on GPU with the flag.** With and without it, the
  three episodes agree bit for bit: cost, travel, reversals and every term.
  So the 12-step gaps between the two (up to 33 %, earlier in this section)
  did not come from fix 1's arithmetic. They came from the default kernels,
  whose summation order shifts with the program around them.
- **GPU against CPU: the gap shrinks but does not vanish.** The 12-step
  rewards differed by up to 33 %. The episode costs differ by -2.9 to +4.2 %
  (+0.6 % on the mean of the three), and neither tripped. The paths stay
  apart: the terms differ by up to 18 % (seed 206's tower load) and the
  reversals by 2 to 19 of about 180. Seed to seed, the CPU record's 10 normal
  episodes spread with a standard deviation of 19.5 % of their mean (6.2 % on
  the mean of 10). A per-seed gap of about 4 % would move that mean by about
  1 %, well inside its own sampling error. So a GPU record would agree with
  the CPU record statistically, but not bit for bit. It would be a separate
  record, run whole on GPU, never mixed seed by seed with CPU episodes. Three
  seeds of one scenario are a small sample.
- **Pinning a GPU record** takes the same commit, GPU model, JAX, jaxlib and
  CUDA versions, and the flag. `record_v1.host()` saves the host's name and
  CPU today, so it would add the GPU model, the versions and `XLA_FLAGS`.

### Fix 2: the KKT recursion, which is what is left

With the restoration gone, the KKT recursion is 72 % of the GPU time: each of
the 121 stage blocks per iteration calls cuSOLVER's `getrf` (57 µs a call, 6.9
ms an iteration on its own), `potrf` and cuBLAS's `trsm` and `trsv`, one stage
after the other. Library calls cannot fuse, and their generic kernels pay full
latency on matrices this small. Three ways to cut it, none tried here:

- **Fused small-matrix code:** write each stage's Cholesky and triangular
  solves for the small blocks as plain `jnp` code, so XLA fuses a stage into a
  few kernels instead of a dozen library calls.
- **Parallel in time:** the KKT of one IPM iteration is a linear-quadratic
  problem, which an associative scan solves in log2(120) = 7 sequential levels
  instead of 120 (Särkkä and García-Fernández, "Temporal Parallelisation of
  Dynamic Programming and Linear Quadratic Control", arXiv:2104.03186, to
  appear in IEEE Transactions on Automatic Control). It does more arithmetic
  per level, which the GPU has to spare.
- **Batching episodes** (PR 347): every call widens at the same latency;
  measured there at 2.2 to 2.6x per episode.

### Derivatives inside one kernel: differentiable, and it works

Warp gives no forward mode (section 3). Pallas does, another way: `jax.jvp`
traced inside the kernel's body runs JAX's forward mode on the kernel's own
vector code. `pallas_ad.py` computes, in one launch for a block of 128 stages,
wind's step F (four RK4 sub-steps with dynamic inflow, the tables, the
converter's limit), its Jacobian J (`jvp` along the 8 input directions) and the
Hessian of λ'F (`jvp` of `jvp` along each pair). Oracle: JAX's `jacfwd` and
`hessian` of the same step written with the env's own `integrate_dynamics` and
`compute_velocity`, float32; tolerance 1e-4 of each entry's largest magnitude
over the batch, as section 3.

| | F | J | Hessian of λ'F |
| --- | --- | --- | --- |
| worst gap, relative to the entry's scale | 2.8e-6 to 4.1e-6 | 4.2e-7 to 6.1e-7 | 8.6e-6 (1920 stages), 4.3e-5 (128) |
| compile, loops unrolled | | 13.4 min | 46 min |
| compile, loops as `fori_loop` | 2.4 to 2.7 s | 14 s | 44 to 50 s; 1.7 s from the persistent cache |
| one call, 128 stages: kernel | 0.13 ms | 0.16 ms | 1.31 ms |
| JAX float32 | 0.19 ms | 0.24 ms | 2.19 ms |
| JAX float64, as the solver runs | 0.31 ms | 0.81 ms | 2.98 ms |
| one call, 1920 stages (16 episodes): kernel | 0.09 ms | 0.13 ms | 1.39 ms |
| JAX float64 | 0.36 ms | 0.86 ms | 3.34 ms |

So differentiable kernels are possible in JAX today, compile in under a minute
once their loops are rolled, and run 1.5 to 3x faster than JAX's float32 and
2.3 to 14x faster than its float64 per call. Their limits:

- **They do not attack the bottleneck.** After fix 1 the plant and cost
  kernels are about a quarter of an iteration, so a perfect derivative kernel
  would make a solve at most about 1.3x faster. The KKT recursion is the larger
  target.
- **The solver differentiates the planner's model, not the env's step:**
  `oracle.wind_model` with its smoothed table reads, the planner's cost and its
  hinges. A kernel would have to port that model, a second implementation to
  keep in step, as with Warp.
- **Float32 only, as tested.** Triton supports float64, but the L40S runs it
  at 1/64 of the float32 rate; the kernels here are latency-bound, so it may
  not matter. Not measured.

## 6. MPPI against the IPM

MPPI (Williams et al., ICRA 2016) plans by sampling: perturb the move
sequence, roll every sample out, average the samples weighted by their cost.
It needs no derivatives, so it can read the tables exactly and run in float32,
and every sample is one wide rollout, which suits a GPU. `mppi_probe.py` plans
wind's observing problem with it: the same 120 stages (30 s), the planner
model's step cost and hinges (surrogates included, as the IPM pays them), the
overspeed limit priced per unit at the trip cost. Along one episode the IPM
drives, every 4th step from step 4 to 36, it starts from the same shifted warm
plan the IPM starts from, and each plan is scored by the Oracle's own replay on
`step_env` from that state (K8's `reward_replay`, dollars over the window; a
window's energy at rated power is worth about $1.63).

The first version (softmax weights scaled by the cost's spread, white noise per
stage) made every plan far worse than its warm start: -$0.12 to -$0.52 per
window. The version scored below keeps the cheaper of the weighted mean and the
best sample, so its own cost never rises; scales the weights by the median
cost's distance from the best, so a few priced trips do not flatten them; and
draws the noise on 12 knots, linearly interpolated, instead of on all 240 moves.

| plan (samples, iterations, sigma, knots) | mean replay over 9 states | worst |
| --- | --- | --- |
| IPM (warm solve) | -$0.00003 | -$0.00006 |
| the warm start itself | -$0.0075 | -$0.036 |
| MPPI 4096, 16, 0.03, 12 knots | -$0.015 | -$0.024 |
| MPPI 16384, 8, 0.05, 12 knots | -$0.022 | -$0.040 |
| MPPI 1024, 8, 0.05, 12 knots | -$0.022 | -$0.052 |
| MPPI 4096, 8, 0.1, white noise | -$0.023 | -$0.048 |
| MPPI 4096, 8, 0.1, 12 knots | -$0.028 | -$0.094 |

So **MPPI is not as good, by two to three orders of magnitude**, and it fails
in two ways:

- **It cannot make the fine improvements.** Where the warm start was poor
  (-$0.015 at step 4, -$0.036 at step 16, -$0.013 at step 32) the IPM brought
  it to -$0.00001 or so; MPPI mostly left it where it was (its own cost fell by
  1e-4), once halfway. The IPM's optimum trades costs of $1e-5 along 240 moves
  pressed against the overspeed limit and the actuators' rate limits; random
  perturbations of 240 moves rarely find such a direction, and Newton steps
  with exact derivatives do.
- **Its objective disagrees with the replay away from the warm plan.** At
  steps 28 and 36 MPPI's model priced the IPM's own plan as tripping (cost 282
  and 207; most likely its exact tables put the plan a hair over the limit
  that the smoothed planner model rides, not checked), so it moved to a safer
  plan that loses $0.02 to $0.09 in the replay. Elsewhere its own cost fell
  while the replay got worse; a likely cause, not checked, is that the planner
  model's damage rows are frozen around the previous plan and misprice plans
  far from it. The IPM stays close to its warm plan, where the model holds.

**Faster, but not by enough to matter.** On GPU 2 one MPPI plan took 0.12 s
(256 samples, 4 iterations) to 0.79 s (4096, 16), measured on the first
version; the guard adds one rollout per iteration. A warm IPM solve after fix 1
takes 0.19 to 2.3 s. MPPI's time hardly grows with the samples (16 times more
samples cost 1.75 times as much per iteration): it is the 120-stage rollout
scan, so a fused rollout kernel would make it far faster still. But a faster
planner that loses $0.015 per 30 s where the IPM loses $0.00003 does not
replace the IPM for the records. MPPI fits problems the IPM cannot handle
(non-smooth or discrete moves), or a cheap rough baseline. A closed-loop run
was not done; the open-loop gap already decides it.

## 7. Compile time, when it pays, and domain randomisation

`compile_probe.py` compiles a 64-step rollout of gymnax `step` at 1e4 worlds
(GPU 2) with the params in three forms: closed over as constants (`const`),
one traced set for every world (`shared`), and one set per world with every
float field drawn within 10 % of its scored value (`world`, domain
randomisation). Each setting runs in a fresh process.

### What a compile costs, and what cuts it

Seconds; the rollout in `const` form unless stated.

| plant | trace and lower | XLA compile | XLA compile, warm persistent cache | XLA compile, autotuning off | CPU compile (smithers, 1e4) |
| --- | --- | --- | --- | --- | --- |
| `cstr` | 0.8 | 4.7 | 0.5 | 4.9 | 2.5 to 3.0 |
| `wind_turbine` | 1.2 | 18.7 | 1.3 | 17.2 | 9.8 to 10.6 |
| `reactor` | 1.2 | 18.1 | 1.2 | 21.1 | 10.7 to 11.1 |
| `plane` | 2.6 | 22.5 | 1.8 | 22.2 | 41.5 to 42.7 (247 at 1e5) |

- **The persistent cache** (`JAX_COMPILATION_CACHE_DIR`, with
  `JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=0` and
  `JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES=-1`) removes most of XLA's
  compile from the second run on (89 to 94 %); tracing and lowering remain.
  The test suite already uses it (`tests/conftest.py`); the v1 record runs do
  not (wind's 54 record processes on bob run with `JAX_PLATFORMS=cpu` and no
  cache, so each compiles the solver from scratch). The memory of a crash in
  the disk cache on smithers is a reason to try it on bob first.
- **Autotuning off** (`--xla_gpu_autotune_level=0`): no change. XLA's
  autotuner is not where the time goes.
- **The MPC solver is different.** Section 5: each of its three solve programs
  compiles in 129 to 133 s on GPU (72 to 88 s on smithers' CPU, so every
  record process pays about 4 minutes before its first solve); with a warm
  cache the GPU's falls to 47 to 51 s. What remains is JAX's tracing and
  lowering, which the cache does not skip (not split further; a warm solve
  itself takes under 4 s). Unrolling its inner scans takes the compile to 294
  to 297 s for no faster iteration. What would cut the rest, untested: one
  program instead of three (a cold solve, a re-solve and a warm solve compile
  separately today), and serialising the lowered program (`jax.export`) so a
  record process skips tracing.
- **Loops in a Pallas kernel:** written as `fori_loop` instead of unrolled
  Python, the Hessian kernel's compile fell from 46 minutes to 44 s and the
  Jacobian kernel's from 13.4 minutes to 14 s (section 5).

### When a slower compile pays

A variant that compiles in C_fast seconds and steps at R_fast pays over one
that compiles in C_base at R_base after N* = (C_fast - C_base) /
(1/R_base - 1/R_fast) steps, which is when the base run would have lasted
(C_fast - C_base) / (1 - R_base/R_fast) seconds.

| choice | extra compile | N* | the base run's length at N* |
| --- | --- | --- | --- |
| GPU over CPU, wind at 1e4 | about 10 s | 1.3e6 steps | 10 s of CPU |
| GPU over CPU, `plane` at 1e4 | none: the GPU compiles faster | 0 | 0 |
| `const` params over `shared` | none | 0 | 0 |
| Warp plant in the RL step, first build (1e5, compacted resets) | about 68 s | 1.1e11 steps | 6 minutes |
| the same with Warp's kernel cache warm | none | 0 | 0 |
| Pallas plant kernel as written, 1024 worlds | about 625 s | 6.2e9 steps | 14 minutes |
| Pallas plant kernel as written, 1e5 worlds | about 625 s | 4.6e11 steps | 19 minutes |
| unrolled inner scans, MPC solver | about 165 s per program | never | never (no faster iteration) |

An RL run of 1e8 to 1e10 env steps spends under a minute stepping at 1e5 worlds,
so a 10-minute compile never pays inside one run; it pays only when the
persistent cache spreads it over many runs of the same code and shapes. The
GPU itself pays almost at once.

### Domain randomisation does not recompile

| plant | `const` | `shared` | `world` (per-world params) |
| --- | --- | --- | --- |
| `cstr` | 199 | 83 | 164 |
| `wind_turbine` | 46 | 31 | 44 |
| `reactor` | 16.0 | 10.1 | 13.4 |
| `plane` | 5.5 | 4.1 | 3.3 |

Millions of steps per second. In both traced forms, calling again with new
values reused the compiled program (no recompile, the call took one rollout's
time), and every float field of all four plants' params could be drawn per
world without a tracer error. So randomising params compiles once, whatever
the number of variants, as long as they are passed in rather than closed over.
Closing over constants is 1.35 to 2.4x faster to run (XLA folds them) but
compiles once per value set. Per-world params ran faster than one shared set
on three plants, which was not diagnosed. Not tested: randomising integer
fields, and anything that changes a shape (an episode length used as a Python
int, a table size), which would compile once per distinct shape.

## 8. Recommendation

**Do not adopt Warp.** MJWarp's large gains come from dynamic contacts,
branchy collision and sparse constraint solves, and TargetGym's plants have
none of those. A Warp kernel buys 2 to 4x on wind's plant step and 1.2 to
1.45x on a full RL step on top of the JAX-only reset fix; it costs a second
implementation of every plant, records reproducible only to about 1e-5, and
`vmap`, `jvp` and `jacfwd`. Pallas reaches the same speed with no new
dependency, and it can carry forward-mode derivatives, which Warp cannot.

**For the MPC solver, the main bottleneck**, in order:

1. **Run the restoration only when it is needed** (fix 1, section 5): one line
   of `ipm.py`, `jax.lax.cond(resto, restore, lambda q: q, z)`. Each IPM
   iteration gets 2.0x faster on GPU and 1.1x on CPU, bit for bit on CPU. It
   restamps no task. On GPU it is bit for bit too with XLA's deterministic
   flag (three whole wind episodes); without the flag no GPU result is.
2. **Then the KKT recursion** (fix 2), now 72 % of a GPU iteration: per-stage
   cuSOLVER and cuBLAS calls on small blocks. Write the stage factor and solve
   as fused `jnp` code, or solve the recursion in parallel in time. Not yet
   built; it needs its own prototype and a test against today's solver.
3. **Solve on GPU, batched, if the records may leave one CPU.** At the
   record's 120-stage horizon, 8 episodes in lockstep on GPU 2 with fix 1 take
   0.41 s an episode-step against 6.66 s for a 4-core CPU process today (16x),
   in 4.2 GB for all 8 against 3.9 GB each: a wind record in about 16
   GPU-hours (batching alone, PR 347 as is: 10.5x). Run with
   `XLA_FLAGS=--xla_gpu_deterministic_ops=true` (2 % slower): GPU results are
   then reproducible run to run, as the CPU's are on one CPU. They still differ
   from the CPU's per episode (-2.9 to +4.2 % in cost on three wind seeds, a
   fifth of the seed-to-seed spread), so a GPU record is a new record, run
   whole on GPU. That is the owner's call.
4. **Share a persistent compile cache across record processes:** each one now
   compiles the solver for about 4 minutes (three programs) before its first
   solve. On bob first, given the cache crash seen on smithers.

**Not recommended for the MPC:**

- **Derivative kernels** (forward mode inside Pallas): they work, agree with
  JAX to 6e-7 (J) and 9e-6 (Hessian), compile in under a minute with their
  loops rolled, and run 2.3 to 14x faster per call than JAX's float64. But after
  fix 1 they could make a solve at most about 1.3x faster, and they would need
  the planner's model ported to a kernel and kept in step. Revisit after fix 2.
- **MPPI:** about as fast as a warm IPM solve after fix 1 or a few times
  faster (0.12 to 0.79 s against 0.19 to 2.3 s), and two to three orders of
  magnitude worse in the replay (-$0.015 against -$0.00003 per 30 s window at
  best). It does not replace the IPM for the records.

**For RL env stepping (the non-gradient route)**, after the v1 freezes and on
the owner's go:

3. **Pay for resets only where they happen, on the tasks whose reset is
   expensive.** Today every world computes two fresh plants every step
   (gymnax's auto-reset and the trip restart) and keeps them only where an
   episode ended or tripped. The bench's `compact_cond` mode tries the JAX-only
   fix: run the plant without either reset, then, inside a batch-level
   `lax.cond` that is skipped when no world needs it, reset at most 1/64 of the
   worlds, found with `jnp.nonzero` and scattered back. Speed-up over today's
   `step` (GPU 2):

   | plant | 1e2 | 1e3 | 1e4 | 1e5 | 1e6 | ceiling (`plant`) |
   | --- | --- | --- | --- | --- | --- | --- |
   | `plane` | 7.1x | 4.3x | 5.3x | 7.3x | 12.6x | 6.6 to 13.9x |
   | `wind_turbine` | 1.08x | 1.06x | 1.12x | 1.49x | 1.46x | 1.3 to 1.8x |
   | `cstr` | 0.80x | 0.70x | 0.61x | 0.79x | 1.09x | 1.2 to 1.35x |
   | `reactor` | 0.97x | 0.90x | 0.84x | 0.94x | 1.00x | 1.03 to 1.08x |

   It pays where the reset is expensive (the aircraft's Newton trim, wind's
   pitch search) and loses where the reset is cheap, because the compaction
   costs a cumulative sum and a scatter per state field, and the skip only
   helps on steps where no world ended or tripped (how often that happened
   under the bench's random actions was not counted). So a wrapper should be
   opt-in per task. The gymnax half needs only a vector wrapper in a new,
   unhashed module. The trip-restart half needs a switch in
   `base.failure_kernel`, and `base.py` is in every plant fingerprint
   (`provenance.py`), so it restamps every task. The bench's version resets a
   tripped world from scratch; a real one would carry the outside world over as
   `failure_kernel` does.
4. **Fewer kernels per step in the plants with inner loops.** Unrolling the
   reactor's sub-step scans gave 1.15 to 1.4x, wind's RK4 scan up to 1.2x.
   Replacing the plane trim's 3x3 `jnp.linalg.solve` by a closed form would take
   its cuBLAS calls off the reset path. These are plant edits, so each belongs
   in a task's next version, not in a frozen one.
5. **A fused plant kernel only after 3 and 4, and in Pallas.** It adds 1.2 to
   1.45x to a full step. Its compile must come down first: roll its loops, as
   the derivative kernels did (46 minutes to 44 s), and rely on the persistent
   cache, since a 10-minute compile never pays inside one RL run (section 7).

**For compile time and domain randomisation:** pass params in, never close
over them, when they vary: per-world params compile once for any number of
variants and run at 0.6 to 0.94x the speed of constants. Use the persistent
cache everywhere it is safe. Keep loops rolled in kernels and in the solver.

**Which tasks gain most:** from fix 1, every MPC record (2x per GPU iteration,
1.1x on CPU). From the reset fix, the aircraft family (`plane` 4 to 13x on GPU)
and `wind_turbine` (1.1 to 1.5x); not `cstr` or `reactor`. From unrolling,
the `reactor` (1.15 to 1.4x).

## 9. Decisions for the owner

1. **Fix 1 (restoration under `lax.cond`):** build it now as a one-line PR to
   `ipm.py` with a test that the CPU records do not move, or wait for the
   freezes. It touches no fingerprint.
2. **Records on GPU:** keep them on CPU (deterministic on one CPU), or move
   them to GPU batches after fix 1 (16x per episode-step at 8 episodes, in a
   seventh of the memory), with the deterministic flag, and re-record each
   task whole with GPU values (within a few % of the CPU's per episode).
3. **Fix 2 (the KKT recursion):** prototype the fused or parallel-in-time
   version next, or stop at fix 1.
4. **Warp:** not adopted (recommended), or adopted for named tasks with the
   costs above. Nothing was added to the lockfile.
5. **Resets where they happen:** build it after 0.8.0 as a vector wrapper plus
   a `failure_kernel` switch, accepting one restamp of every task fingerprint;
   or build only the wrapper half, which restamps nothing.
6. **Inner-loop unrolling and the plane's closed-form trim:** fold into each
   task's next version, or leave as is.
7. **Pallas:** keep as the route for any future fused kernel (plant or
   derivatives), or drop the idea.
8. **The prototype code:** merge `scripts/gpu_warp_study/` with this page as a
   record of the study, or keep it on the draft branch only. It is not tested
   in CI and imports `warp`, which the project does not install. Decided
   2026-12-26: the page lands as a record, and the scripts stay on the branch.

## Raw data

On bob in `~/scratch/2026-11-30-warp-study/out/`: env stepping (`gpu.jsonl`,
`gpu_recheck.jsonl`, `nsys2/`), the prototypes (`compare_rates*.jsonl`,
`grad_check.jsonl`, `hybrid.jsonl`), the solver (`mpc_time.jsonl`,
`mpc_runs.jsonl`, `mpc/`, `hlo_plain/`, `hlo_cond/`), derivative kernels
(`pallas_ad.jsonl`, `pallas_ad_time.jsonl`), MPPI (`mppi.jsonl`, the first
version; `mppi2.jsonl`), compile (`compile.jsonl`), the record path
(`record_path.jsonl`, its `setting` field naming the deterministic runs),
whole episodes (`full_episode.jsonl`). On smithers in
`~/scratch/2026-11-30-warp-study/out/` (`cpu.jsonl`, `mpc_cpu.jsonl`). All kept
until 2026-12-15.
