# GPU study: what a Warp-style rewrite would buy TargetGym

Status: study, 2026-11-30. Nothing here ships: the prototype lives in
`scripts/gpu_warp_study/`, nothing in `target_gym` imports it, and no plant,
manifest or fingerprinted file changed.

The question (owner, via the pilot session): could TargetGym gain on GPU what
MuJoCo Warp (MJWarp) gained over MJX, for RL env stepping and for the MPC solver
behind the v1 records, and at what cost?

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
GPU and not on CPU.

A kernel port does not fit here, for a reason of its own: the solver needs
forward-mode derivatives (`jacfwd`) and second derivatives (`grad` of `jvp`)
of the plant step. Section 3 shows that neither a Warp kernel nor a Pallas
kernel gives those inside JAX today.

## 3. One Warp prototype: wind's plant step

**Why wind.** Among the four plants it has the most per-step work that one
kernel could keep in registers: four RK4 sub-steps, three table lookups per
right-hand side, and a 16-deep rainflow count with real early exits. Its v1
record is also the slowest. `reactor` was the other candidate, but part of its
time is in sub-step loops that plain unrolling already shortens (section 2).
`plane`'s biggest cost is its reset, which section 5 treats in JAX.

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
Pallas comparison.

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

## 4. Pallas against Warp

Pallas is part of JAX (`jax.experimental.pallas`), so it is the JAX-native way
to write one kernel per step. On this step:

| | Warp | Pallas (Triton) |
| --- | --- | --- |
| speed over the JAX step | 2.0 to 3.1x | 2.2 to 4.0x |
| programming model | one thread per world, real branches and early exits | a block of 128 worlds as vectors, branches as selects |
| batch size | any | a multiple of the block, or padded (at 1000 it gave wrong values) |
| compile | about 2 s, cached on disk | 10 to 11 minutes per batch size |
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

## 5. Recommendation

**Do not adopt Warp.** MJWarp's large gains come from dynamic contacts,
branchy collision and sparse constraint solves, and TargetGym's plants have
none of those. Against this study's numbers:

- **The GPU is already far ahead.** At 1e5 worlds one L40S steps
  `wind_turbine` 200 million times a second, about 900 times the whole test CPU.
  An RL loop at that size is bound by its networks, not its environment.
- **A kernel buys 2 to 4x on the plant step.** The plant step is 55 to 80 %
  of wind's full `step`, so moving only it into a kernel would make `step`
  about 1.4 to 2.1x faster. Pallas gives the same without a new dependency.
- **It would cost** a second implementation of every plant to keep in step
  with the JAX one (wind's took about 400 lines), a conformance test per plant,
  records that a kernel can reproduce only to about 1e-5 and not bit for bit,
  and the loss of `vmap`, `jvp` and `jacfwd`. The planners need forward and
  second derivatives through the plant, so the JAX plant would stay as well.

**Do the JAX-only fixes the profile points to**, each after the v1 freezes and
on the owner's go:

1. **Pay for resets only where they happen, on the tasks whose reset is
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
2. **Fewer kernels per step in the plants with inner loops.** Unrolling the
   reactor's sub-step scans gave 1.15 to 1.4x, wind's RK4 scan up to 1.2x.
   Replacing the plane trim's 3x3 `jnp.linalg.solve` by a closed form would take
   its cuBLAS calls off the reset path. These are plant edits, so each belongs
   in a task's next version, not in a frozen one.
3. **MPC records: take PR 347's options.** Record on Python 3.14 (JAX 0.11.2),
   batch episodes in lockstep, and use GPUs 1 and 2. A kernel port cannot carry
   the solver's `jacfwd` and Hessians, so it offers the solver nothing.

**Which tasks gain most:** from fix 1, the aircraft family (`plane` 4 to 13x
on GPU; the same reset costs 6.7 to 8.4x on CPU) and `wind_turbine` (1.1 to
1.5x); not `cstr` or `reactor`. From fix 2, the `reactor` (1.15 to 1.4x).
From a fused kernel, wind's plant step by 2 to 4x (the only plant ported);
the plants with the most kernels per step, `reactor` (269) and `plane` (98 in
its plant alone), have the most launch floor to remove.

## 6. Decisions for the owner

1. **Warp:** not adopted (recommended), or adopted for named tasks with the
   costs above. Nothing was added to the lockfile.
2. **Resets where they happen (fix 1):** build it after 0.8.0 as a vector
   wrapper plus a `failure_kernel` switch, accepting one restamp of every task
   fingerprint; or build only the wrapper half, which restamps nothing.
3. **Inner-loop unrolling and the plane's closed-form trim (fix 2):** fold
   into each task's next version, or leave as is.
4. **Pallas:** keep as the route for any future fused plant kernel, with its
   compile time to solve first; or drop the idea.
5. **The prototype code:** merge `scripts/gpu_warp_study/` with this page as a
   record of the study, or keep it on the draft branch only. It is not tested
   in CI and imports `warp`, which the project does not install.

## Raw data

On bob in `~/scratch/2026-11-30-warp-study/out/` (`gpu.jsonl`,
`gpu_recheck.jsonl`, `compare_rates*.jsonl`, `grad_check.jsonl`, `nsys2/`) and
on smithers in `~/scratch/2026-11-30-warp-study/out/cpu.jsonl`, both kept until
2026-12-15.
