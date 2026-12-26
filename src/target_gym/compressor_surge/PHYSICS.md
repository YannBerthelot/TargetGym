# Compressor surge: physics model, provenance and validation

## Version 4 (charter Amendment 3)

The task is in the core pool. It represents the family of
centrifugal compressors with an anti-surge recycle (rule 19). Its 0.83 s
deep-surge cycle lies inside the family's 0.4 to 8 Hz (Almasi, Plant
Engineering 2014, which says "most often between 0.6 and 2.5 Hz"; a
compressor-control text gives 0.5 to 10 Hz and Pinelli 0.25 to 3.5 Hz,
verified in review), so the period is no reason for Extra. The
plant model below (sections 1 to 4) stands. Version 4 changes the limits,
the actuator, the episode and the score; where the older sections speak of
the line trip, the hidden surge line, the moving setpoint or the version-2
reward, this section replaces them.

**Job** [C3, pp. 1-2, 4; C5]: meet the header pressure while keeping right of
the surge line, with as little recycle as possible and no counted surge.

### Numbers changed or added

| Symbol | Value | Unit | Cited or ours |
|---|---|---|---|
| `surge_trip_count`, `surge_window` | 3, 15 | -, s | cited count [C5; C3, p. 3]; window ours inside C5's 10 to 20 s |
| `valve_lag` | 0.15 | s | ours, family: a dead time before the valve moves, inside C7's 150 to 300 ms (the lower end, rule 19) |
| `header_setpoint` | 24 | kPa | ours: constant, as the usual target is [C3, p. 4]; the middle of the header this plant supplies |
| `header_band` | 1.2 | kPa | ours: +-5 % of the setpoint; no band found |
| `energy_price` | 1 | per kJ | ours: the score's unit is kJ of recycle energy [C3, p. 1; C1] |
| `zone_price` | 1000 | kJ/s | ours: a second outside the zone costs about 16 s of the hold's recycle power |
| `surge_price` | 2000 | kJ | ours: each surge's wear [C3, p. 1], no price found |
| `reset_margin` | 0.10 | of surge flow at speed | ours, family: the control line the plant is established on at reset and after a trip; about 10 % [C6], 10 to 15 % [C1] (2026-11-23) |
| `line_shift_max` | 0.05 | of the map's surge flow | ours, family: the machine's true surge line against the map, drawn uniformly either side at the reset; 2.6 to 7 % at low suction pressure [C14] (2026-11-23) |
| `machine_stratum` | -1 | - | the evaluation's spread: -1 draws over the whole range; the protocol sets seed mod 10, one machine per tenth over ten seeds |
| flow and pressure reading lags | 0.15, 0.3 | s | read: flow dP transmitters at 100 to 150 ms, 200 ms at most; 300 to 400 ms acceptable on pressure [C10, pp. 29-30] (2026-11-23) |

The hidden surge-line offset, the moving setpoint
schedule (`p_ref_range`) and the travel, tracking and running terms are gone:
none had a source.

### The hidden line and the transmitters (2026-11-23)

Until this change the plant asked for no surge margin: its controller read the surge
line exactly and its readings had no lag, so the reference placed on the line itself
never surged on normal and slow days (`docs/proposals/compressor-surge-margin.md`).
The sources say what the margin is for [C10, p. 11]: the line's position and the
transmitters' response, with the disturbance's speed. The plant now has both.

- **The machine.** Each episode's machine has its true surge line a hidden fraction
  `line_shift` off the map, drawn uniformly within `line_shift_max` either side at
  the reset. The head peaks at Phi = 2W (1 + `line_shift`), at the map's peak head.
  The difference is local to the line (`on_the_map`): a plant
  cannot measure where its line has drifted [C10], so in normal operation the
  machine must read as its map. "Near the line" is inside the control margin: from
  the map's control line on, `reset_margin` (10 %) right of the map's surge line,
  the line the plant is established on and holds [C6; C1], the machine's head is
  the map's exactly. At and left of its true line it is the map moved by
  2W `line_shift`, and between the two the move fades by a smoothstep, so the head
  stays one-humped with no jump in slope while the shift is under the margin. The
  shape of the fade is ours: no source gives one. A first version stretched the
  whole map, and the speed that held 24 kPa at a given flow then gave the shift
  away (0.7 % for 5 %, seventy steps of the speed reading). The map
  (`surge_flow_per_speed`, the margin a controller reads off the observation) is
  unchanged, and no observation channel carries the shift. A trip's restart keeps
  the machine: the sources tie the line's position to the machine's condition and
  to the map's error [C10; C1], which a trip does not change.
- **Established operation** is on the map's 10 % line, the one the plant's control
  system knows. There every machine is its map, so the reset gives no machine
  away; one whose line is right of its map starts closer to its true line than its
  controller reads, 4.8 % from it at the largest shift.
- **The transmitters.** The flow and pressure readings lag first order, 0.15 s and
  0.3 s [C10, pp. 29-30]. The score reads the true state.
- **The ceiling** knows the machine: its limit is the true line. **The MPC** holds
  the reference's control line, 10 % right of the map's line, which reads no
  shift.

### Limits (rule 14)

| Limit | Kind | Model | Source |
|---|---|---|---|
| Surge | Trip | A surge is a flow reversal; 3 within 15 s trip the machine, which restarts after 15 min priced | [C5; C3, p. 3; C1; C4] |
| Each surge | Cost | Priced per surge, wear | [C3, p. 1] |
| Header pressure | Zone | Outside +-1.2 kPa of 24 kPa priced per second | [C3, p. 4] for the constant target; band ours |
| Recycle valve | Hardware | 0.15 s dead time, then 2 s to open, 10 s to close | [C7; C1; Mirsky et al.] |

The dead time is counted in whole 0.01 s substeps since each command, one command a
step (2026-11-23). Read off the clock, as it was, 0.15 s sat on float32's rounding
edge: over schedule clocks 0 to 1199 the valve moved a substep early on 959, so the
dead time was 0.14 s on four steps in five and differed between the float32 plant
and the float64 planner.

A short excursion left of the line that recovers no longer trips (deviation
D4, fixed; `test_a_short_excursion_does_not_trip` now passes).

### Observation (rule 16)

The seven channels of section 5 plus the surge counter over its window (obs 7),
which the surge detector keeps [C5; C4]. The setpoint channel is constant.

### Episode (rules 17 and 20)

The machine starts in established operation for its first demand
(`established_point`): at rest at 24 kPa on a control line 10 % right of the
surge line, the recycle where that line needs it and shut where the consumers
take more than the line's flow, as on most normal days [C3, p. 2]. A trip's
restart puts it back the same way for the demand it then meets
(`restart_plant`). Until 2026-11-23 the reset kept the recycle at 0.35 whatever
the demand. On a normal day the machine could not hold 24 kPa through it even at
its top speed, so 8 of 10 seeds started below the header zone (19.6 to 23.2 kPa),
every ladder rung then spent about 7 s outside it, and that zone charge was 63 %
of the reference's weighted cost. That start was a capture, which charter B5
rules out. Demand moves as the scenario says:

| Scenario | Demand | Source |
|---|---|---|
| `normal` | 0.7 to 0.95, 5 s ramps | [C3, p. 2]: right of the control line, recycle shut or nearly |
| `slow_approach` | 0.25 to 0.6, 15 s ramps | [C3, p. 2] |
| `fast_approach` | 0.2 to 0.6, 1 s ramps | [C3, p. 2] |

Sizes and rates are ours; the sources name the cases. A fourth scenario,
`load_swings` (0.35 to 0.95, 5 s ramps [C3, pp. 2-4]), was dropped in the
evaluation cut: it showed no behaviour of its own, since the
reference priced it like 43 % slow approach and 57 % normal, and without it no
line changed order. An emergency shutdown
[C6] needs a driver model and has no scenario yet.

### Score (rule 15)

```
reward = -(energy + zone + surge + failure)       in kJ per 0.1 s step
energy = recycle power x dt / 1000
zone   = 1000 x dt     while |dp - 24 kPa| > 1.2 kPa
surge  = 2000 per surge
failure = 9000 x 2200  on the third surge in 15 s
```

### Behaviour tests

`tests/compressor_surge/test_compressor_surge_reality.py`, the audit's tests
restated on the family's ranges:

| Test | Range and source | Result |
|---|---|---|
| 1. Deep-surge period | 0.125 to 2.5 s (0.4 to 8 Hz, Almasi) | pass (0.83 s) |
| 2. Flow reversal | within 0.06 s [C1, C2] | pass |
| 3. Swings about zero flow | negative every cycle, mean within half the half-amplitude [C8, Fig. 5] (50 % ours, the audit's 25 % widened) | pass |
| 4. Period rises with volume | direction [C8, p. 4] | pass |
| 5. Signal directions at onset | [C4, Table 1] | not tested: no suction volume, energy balance or drive inertia (Omitted, below) |
| 6. Valve stroke | T95 under 2.5 s [C1]; under 5 % at 0.15 s, more at 0.30 s [C7] | pass, with the dead time |
| 7. Surge counted before it trips | 1 surge no trip, 3 in the window trip [C5] | pass |
| Constant header setpoint | [C3, p. 4] | pass |
| In the zone, less recycle scores better | [C3, p. 1] | pass |
| Each scenario starts in established operation, and a trip restarts in it | charter B5; [C6; C1] for the line, [C3, p. 2] for the shut recycle | pass since 2026-11-23 (failed before: 31 of 32 normal-day resets off the setpoint) |

Tests 1 to 4 passed on the model before version 4; 6, 7 and the job tests
failed and pass now.

**Findings.**
- The valve's lag had to be a dead time: a first-order lag of 0.2 s still let
  the rate-limited stroke move at once, against C7's "lag" read as time to
  visible motion. 0.15 s is the family range's lower end.
- The anti-surge pair limit-cycles with the dead time, before and after its
  recipe was re-run (section 7, "Status");
  `test_functional_core_matches_the_class` runs without the dead time.

### What the reference ladder row needs

- Zone: the header pressure in 24 +- 1.2 kPa, two-sided, no cheap side for
  the pressure itself; the cost lever is the recycle, cheapest shut. The
  reference holds the setpoint (zone centre) and keeps the recycle as low as
  the surge line allows; its anti-surge rung backs off from the line by its
  control margin (10 to 15 % [C1], about 10 % [C6], 3 to 5 % of span [C7]).
- Scenarios: the three above.
- The pair (`experts.py`) is set by its recipe: speed on
  integrating SIMC with tau_c from the drive rate, the valve loop re-identified with
  the dead time, and rate action [C3, p. 2; C7]. It passes the schedule check and the
  battery's margin, and still limit-cycles under the dead time (the guard's xfail).

### Oracle needs

`oracle.py`'s model prices recycle energy and a smooth zone hinge, and keeps
Phi right of the machine's true line, 2W (1 + `line_shift`), as a limit, so it
never surges: a bound from the safe side. Its valve model carries the
positioner's dead time, `valve_lag`, counted in whole substeps as the plant
counts it (`oracle.history`). The oracle has been run and recorded; its records
predate the hidden line and wait for a re-record.

**The ceiling (2026-11-23).** `ceiling_margins` holds the ceiling's plans to the
same line, Phi at least 2W, where it had asked only for forward flow: left of the
line the model has no rotating stall (D1), and plans sat up to 8.5 % left of it.
It also holds each command inside its actuator's reach (`CEILING_ROWS`). Past the
reach a command changes nothing, its gradient is zero and the solver stalled: on
one normal-day seed the plain solve stopped after 20 iterations at 4.59 kJ per step
from the reference's moves, and with the reach charge reached 0.52 from them and
0.59 from the hold plan. `ceiling_start` clips a start into reach; the plant runs
it as it runs the start.

### Reward parameters (version 4)

| parameter | value | source |
| --- | --- | --- |
| `energy_price` | 1 per kJ | ours, the unit |
| `zone_price` | 1000 kJ/s | ours, above any recycle saving |
| `surge_price` | 2000 kJ | ours, wear per surge [C3, p. 1] |
| `failure_cost` | 2200 kJ per step | ours: above the worst surviving step (a surge, zone, full recycle) |
| `restart_steps` | 9000 (15 min) | ours, provisional; no restart time found |
| `e_floor` | 1.2 kPa | the header zone's half-width, for the time-in-band KPI only |
| `precision_floor` | 0.0275 kPa | version 1 only: the transmitter's reference accuracy (below) |

---

## 1. Model and provenance

Three ODEs, two rate-limited actuators, the consumers' demand and the trip:

```
dm_c/dt = (A_c / L_c) (rho01 U^2 Psi_c(Phi) - dp)
d dp/dt = (a01^2 / V_p) (m_c - m_d - m_r)
dN/dt   = (N_ramp - N) / tau_N

U = N U_r,   Phi = m_c / (rho01 A_c U)
Psi_c(Phi) = psi_c0 + H (1 + 1.5 y - 0.5 y^3),   y = Phi / W - 1,   for Phi <= phi_join
           = its tangent line at phi_join,                            for Phi >  phi_join

m_d = k_d u r(dp - dp_out),   m_r = k_r x r(dp),   r(z) = sqrt(s softplus(z / s)),  s = check_width
u   = clip(u_sched(t) + dev, 0.2, 1.0)

N_ramp and x move toward their commands by at most drive_rate h, and
valve_open_rate h opening or valve_close_rate h closing, at the start of each
substep of length h

dev[k+1] = a dev[k] + demand_sigma sqrt(1 - a^2) xi[k],   a = exp(-demand_theta dt),   xi[k] ~ N(0, 1)

trip when  -T log sum_j exp(-Phi_j / T) < 2W   over the step's substeps j,   T = soft_min_temperature
```

| symbol | quantity | unit |
|---|---|---|
| m_c | compressor (duct) mass flow | kg/s |
| dp | plenum (header) gauge pressure; observed in kPa | Pa |
| N | shaft speed, fraction of rated; observed in percent | 1 |
| N_ramp | drive setpoint after its rate limit; observed in percent | 1 |
| x | recycle valve opening; observed in percent | 1 |
| u | consumers' total opening | 1 |
| dev (`demand_dev`) | OU deviation of the consumers' opening | 1 |
| m_d, m_r | delivered and recycled flow | kg/s |
| Phi, Psi | flow coefficient, head coefficient dp / (rho01 U^2) | 1 |
| t | time; one step is `delta_t` = 0.1 s | s |

**Nondimensional form.** At fixed speed, with Psi = dp / (rho01 U^2) and
s = U t / L_c, the first two equations become

```
dPhi/ds = Psi_c(Phi) - Psi
dPsi/ds = (Phi - Phi_T(Psi)) / (4 B^2),   B = (U / 2 a01) sqrt(V_p / (A_c L_c)) = U / (2 omega_H L_c)
```

with Phi_T(Psi) the throttle's flow in Phi units. This is Gravdahl's (1998)
eq. (2.6), Greitzer's (1976) model with time rescaled, with s = xi / l_c in
the thesis' notation (read, thesis pp.14 to 15). The orbit depends only on B,
the characteristic and the throttle. At rated speed B = 1.80 (derived), the
value the thesis uses for surge (read, p.46), which is what makes its
figures 2.8 and 2.10 anchors for this plant (section 2).

**Provenance** (all URLs read unless marked citation only):

| source | what it gives | |
|---|---|---|
| Moore and Greitzer (1985), NASA CR-3878, https://ntrs.nasa.gov/api/citations/19850012807/downloads/19850012807.pdf | the cubic characteristic, eq. (3.13) p.16, with H 0.18 and W 0.25 (p.16, p.44); the peak at (0.5, 0.66) (p.53) | ✅ |
| Gravdahl (1998), dr.ing. thesis, NTNU, https://tomgra.folk.ntnu.no/papers/thesis.pdf | eq. (2.6) and B (2.3), pp.14 to 15; Table D.1 p.137 (psi_c0 0.3, H 0.18, W 0.25); B = 1.8 for surge, p.46; figures 2.8 and 2.10, p.47 | ✅ |
| Gravdahl, Egeland and Vatland (2002), Automatica 38(11), https://tomgra.folk.ntnu.no/papers/Gravdahl_Automatica_2002.pdf | a dimensional variable-speed model and the drive acceleration limit of Table 2, p.1892 (section 6, drive rate) | ⚠️ |
| Mirsky, McWhirter, Jacobson, Zaghloul and Tiscornia (2015), METS III tutorial, https://turbolab.tamu.edu/wp-content/uploads/2018/08/Tutorial_12.pdf | industrial anti-surge practice: a control line about 10 % in flow from the surge line (pp.11, 13), the open-loop line near the middle of the margin (p.13), recycle sizing 1.8 to 2.2 times the surge flow and stroke times, opening under 2 s and closing, under positioner control, in no more than 8 to 10 s (p.23) | ✅ |
| Wilson and Sheldon (2006), Hydrocarbon Processing, August 2006, reprint at https://prod-edam.honeywell.com/content/dam/honeywell-edam/pmt/hps/products/ccc/turbomachinery-automation-systems/ccc-control-software/antisurge-control/hon-ccc-antisurge-product-application-note.pdf | Table 1: anti-surge valve specification (full open within 2 s including dead time, full close in 3 s) | ✅ |
| U.S. Standard Atmosphere, 1976 (NASA-TM-X-74335), https://ntrs.nasa.gov/citations/19770009539 | sea-level density 1.2250 kg/m^3 and speed of sound 340.294 m/s, the table `test_suction_constants_are_isa` checks against | ✅ |
| Gravdahl, Willems, de Jager and Egeland (2000), IEEE CDC, https://tomgra.folk.ntnu.no/papers/Gravdahl_CDC00.pdf | a documented rig (TU/e); read and not used, since its 27.7 Hz Helmholtz frequency would need an 8 ms step | ⚠️ |
| Willems (1996), TU/e report WFW 96.151, https://pure.tue.nl/ws/files/4246406/669083.pdf | Greitzer's model reproduced (secondary) | ✅ |
| Greitzer (1976), Parts I and II, https://doi.org/10.1115/1.3446138 and https://doi.org/10.1115/1.3446139 | the lumped model and B (citation only) | |
| Moore and Greitzer (1986), https://doi.org/10.1115/1.3239887 and https://doi.org/10.1115/1.3239893; Gravdahl and Egeland (1999), https://doi.org/10.1007/978-1-4471-0827-6; Fink, Cumpsty and Greitzer (1992), J. Turbomachinery 114(2) | journal and book versions (citation only) | |

**Integration.** Each 0.1 s step runs 10 substeps of 10 ms
(`integration_method="rk4_10"`). A substep first moves `N_ramp` and `x`
toward the commands by at most one substep's reach, then takes one RK4 step
of `[m_c, dp, N, tau]` with the shared `integrate_dynamics`, where `tau` is
the schedule clock in seconds with dtau/dt = 1, so each RK4 stage reads the
demand ramp at its own time. The deviation is held over the step at its
start-of-step value. After the substeps the trip variable is the soft minimum
of Phi over them, computed max-shifted (the plain form underflows to inf in
float32 and never trips), and the deviation takes its exact OU update, with
the innovation drawn from the step key folded with the pre-increment `time`,
so a constant rollout key still gives a zero-mean process.

**Disturbance order.** The step integrates with the deviation it starts with
and draws the next one after, as `unstable_cstr` does. The NMPC then reads
the deviation the coming step uses, so its first predicted step is exact. For
a policy that does not observe the deviation, this order and the reverse one
(draw, then integrate) give the same stationary process.

Deliberately **not** modelled:

| Omitted | Rationale |
|---|---|
| Rotating stall (D1) | The trip at the peak keeps the plant on the unstalled branch; section 9. |
| Compressibility in the duct (D2) | Mach up to 0.48 in the duct; section 9. |
| Discharge temperature (D3) | The plenum's speed of sound is taken at suction temperature. |
| Time for surge to develop (D4, fixed) | A surge is counted, and three in 15 s trip [C5]; a short excursion that recovers does not trip. |
| A tight check valve (D5) | The smooth square root leaks 0.706 kg/s at zero drop and full opening. |
| Recycle-line volume and cooler | The recycle returns to suction at once, at suction conditions. |
| Drive torque and inertia | The speed follows a rate-limited setpoint through a first-order lag. |
| Efficiency and power balance | The running quantity is the ideal compression power of recycled gas. |
| Flow-element lag | Observations are immediate, with noise (section Readings). |
| Parallel machines, load sharing | One compressor. |

**Regime of validity.** The trip at the peak keeps every continuing state on
the right branch. The dead-head regime, speeds below 82.5 % with the recycle
shut, where the shutoff head is below the consumers' static head (derived,
`test_dead_head_speed`), is reached only after the plant has tripped. RK4 at
10 ms is stable wherever the plant goes. Along full travel high over 20
schedules the stiffest eigenvalue, the duct on the steep right branch, gives
h |lambda| = 1.94, under the real-axis limit 2.785, and every eigenvalue's
RK4 amplification is below 1 (derived, `test_rk4_is_stable_on_the_reachable_set`).
Ten substeps are converged. Over a 5 s ramp ending 2 % from the line, 40
substeps move dp by 4.6e-7 relative and the smallest step-end Phi by 1.2e-7,
float32 rounding (measured, `--section integrator`;
`test_integrator_is_converged` asserts 0.1 % and 0.2 %).

Over 361 right-branch equilibria across the action box the largest RK4
amplification is 0.978 (derived, `--section integrator`). Along a run
through a demand ramp to 2 % from the line, the soft minimum sits 1.5e-3 to
2.3e-3 below the substeps' hard minimum, within its bound T ln 10 = 2.3e-3,
with the substeps reproduced exactly by 10 ms steps of the same step
function (derived, `--section integrator`). The reset's Newton iteration
from Phi 0.70 reaches 1.2e-8 relative after four steps and 5.6e-16 after
five in float64, and float32 rounding (1.2e-7) after four, over openings 0.2
to 1.0; six are used (derived, `--section integrator`). Every state of zero
action and full travel high over 20 schedules is finite in float32
(measured, `--section reach`).

---

## 2. Validation targets

Computed with the env's own functions by the tests named. The closed forms
run with `xp=np` (float64); the velocity, its Jacobian and the step run under
`enable_x64` (float64) unless marked float32.

| Quantity | Target | Model | Test | |
|---|---|---|---|---|
| Suction constants | ISA 1.2250 kg/m^3, 340.294 m/s (read) | 1.22501 kg/m^3, 340.292 m/s (R 287.05 against the standard's 287.05287 puts the density 1.0e-5 high) | `test_suction_constants_are_isa` | ✅ |
| Characteristic | peak (0.5, 0.66) (read) | the cubic; value and slope continuous at the join 0.78 (slope -3.774), zero head at Phi 0.8316 (derived) | `test_characteristic_is_the_moore_greitzer_cubic` | ✅ |
| Gravdahl Fig. 2.8: B 1.8, throttle gain 0.61, from Phi = Psi = 0.6 | deep surge, Phi from the axis floor -0.2 to about 0.75, Psi about 0.21 to 0.67 (read, plot) | Phi -0.194 to 0.761, Psi 0.212 to 0.669 over 2.2 s, flow collapses at 0.52 and 1.63 s (derived, static head 0, recycle shut, opening 0.5626) | `test_gravdahl_fig_2_8_deep_surge_orbit` | ✅ |
| Gravdahl Fig. 2.10: throttle gain 0.65 | flat start at about Phi 0.53, Psi 0.66 (read, plot) | equilibrium (0.5268, 0.6568), eigenvalues -0.137 +- 0.257i in units of s; at gain 0.61 (0.4955, 0.6599), +0.0046 +- 0.276i (derived) | `test_gravdahl_fig_2_10_throttle_is_stable` | ✅ |
| Helmholtz pair on the peak | modulus omega_H, real part -(a01^2 / V_p) dm_out/d dp / 2 (closed form) | -1.058 +- 13.852i /s, modulus 13.8923 against omega_H 13.8924 (derived, rated speed, recycle shut, opening 0.683) | `test_helmholtz_pair_on_the_peak` | ✅ |
| Off-peak pair, 24 kPa, demand 0.8, recycle shut | | Phi 0.5358 at speed 86.53 %: zeta 0.567, damped 2.023 Hz (derived) | `test_off_peak_pair` | ✅ |
| Damping near the line, 24 kPa, recycle shut | falls as the margin shrinks | zeta 0.619 at an 8 % margin to 0.105 on the line, monotone over 41 margins (derived) | `test_damping_collapses_toward_the_line` | ✅ |
| Stability boundaries over the action box | none at or right of the line | 107 (speed, recycle) families reach the peak with opening in [0.2, 1]; the trace on the peak is at most -1.58 /s; the Hopf point sits 0.70 % (105 %, recycle 0.30) to 3.77 % (70 %, recycle shut) left of the peak in the 105 families that meet one (derived) | `test_boundaries_lie_left_of_the_peak` | ✅ |
| Fan laws | flow as N, pressure as N^2 (exact) | to 1e-5 at 70, 87.5 and 105 %, no static head, recycle shut | `test_fan_laws` | ✅ |
| Surge line | dp = K m^2, K = 215.51 Pa/(kg/s)^2 (derived) | Phi = 2W, the peak at every speed (`surge_constant`, derived) | no test of the parabola since version 4; `test_the_compressors_planned_surge_limit_is_the_references_control_line` checks the oracle's limit is the control line, Phi = 2W (1 + 0.10) | ⚠️ |
| Plenum mass balance | V_p / a01^2 (dp_end - dp_0) = integral of m_c | agrees to 0.1 % of the integral of \|m_c\| over a 2 s fill into deep surge, valves sealed, a01 from the ISA table | `test_plenum_mass_balance_closes` | ✅ |
| Reset | right of the line, converged | six Newton steps equal a bisection root to 1e-6 in float32; Phi 0.530 to 0.728 over openings 0.2 to 1.0 (derived) | `test_reset_is_surge_safe_and_converged` | ✅ |
| Integrator | `rk4_10` against `rk4_40` | section 1 | `test_integrator_is_converged` | ✅ |

The two figures' flow collapses at xi about 55 and 167 (read, plot) and the
model's at s 26.0 and 81.5 give xi / s of 2.1 and 2.05, one time scale; the
figure's l_c is not given, so this is stated and not asserted.

`--section params`, `--section linear` and `--section anchor` print every
row above from the env. Two more results come from them (derived):

- **No hysteresis of its own.** At rated speed with the recycle shut the
  Hopf point sits at Phi 0.4951, 0.98 % left of the peak. 0.1 % past it the
  plant runs in deep surge (Phi -0.196 to 0.743), and 0.3 % before it a run
  started on that deep-surge cycle returns to the equilibrium. The
  two-state model therefore has no bistable band next to the peak, and the
  trip at the peak stands in for stall (D1).
- **Deep surge in the task's own configuration.** At rated speed, recycle
  shut and opening 0.2, with the trip off, the plant cycles with flow
  reversal, m_c -6.44 to 17.75 kg/s, period 0.835 s, 1.85 Helmholtz
  periods. At 70 % the cycle dies within seconds and the plant parks near
  zero flow (m_c within 0.26 kg/s of it) at 7.07 to 7.37 kPa, the shutoff
  head 7.20 kPa, below the consumers' 10 kPa static head.

---

## 3. Parameter table

The reward's parameters (`e_floor`, `e_tol`, `tracking_exponent`,
`dp_error_max`, `failure_cost`, `restart_steps`, `c_hold`, `running_weight`,
`precision_floor`, `rho_floor_tracking`, `rho_floor`) are in the reward table
at the end, with their sources.

| Symbol | Value | Unit | Label | Source | |
|---|---|---|---|---|---|
| `P01`, `T01` | 101325, 288.15 | Pa, K | read | ISA sea level, as `src/target_gym/plane/PHYSICS.md` checks | ✅ |
| `R_gas`, `gamma` | 287.05, 1.4 | J/(kg K), 1 | read | same; with `T01` they set a01, so the plenum compliance V_p / a01^2, omega_H and B | ✅ |
| `A_c` | 0.10 | m^2 | ours | sets the flow scale rho01 A_c U_r that the valves, the static head and the setpoints are sized against; its dynamic effect is through omega_H and B, which the `V_p` and `L_c` rows of section 6 vary | ⚠️ |
| `L_c` | 4.0 | m | TUNED | moves omega_H and B together (both as L_c^-1/2); section 6 rows at 0.5x and 2x | ⚠️ |
| `V_p` | 15.0 | m^3 | TUNED | gives B = 1.80 at rated speed, the thesis' surge value (read, p.46); moves omega_H and B in opposite directions; section 6 rows at 0.5x and 2x | ⚠️ |
| `U_r` | 200 | m/s | ours | rated tip speed; sets the pressure scale rho01 U_r^2 (rated peak 32.34 kPa, pressure ratio 1.319, derived) | ⚠️ |
| `psi_c0`, `H`, `W` | 0.30, 0.18, 0.25 | 1 | read | CR-3878 pp.16, 44, 53; Gravdahl thesis Table D.1 p.137 | ✅ |
| `phi_join` | 0.78 | 1 | ours | tangent continuation just past the largest Phi the plant reaches, 0.777 (measured, `--section reach`; `test_full_travel_high_never_trips` asserts 0.7775) | ✅ |
| `k_d` | 0.12 | kg/(s Pa^0.5) | ours | consumer valve at opening 1 | ⚠️ |
| `dp_out` | 10.0e3 | Pa | ours | consumers' static head | ⚠️ |
| `k_r` | 0.15 | kg/(s Pa^0.5) | ours, read-consistent | at full opening it passes 2.20 times the surge flow at any pressure (derived, 0.15 sqrt(215.51)), the top of Mirsky et al.'s 1.8 to 2.2 (p.23) | ✅ |
| `check_width` | 50 | Pa | ours | width of the smooth one-sided square root (D5) | ⚠️ |
| `N_min`, `N_max` | 0.70, 1.05 | of rated | ours | speed command range; every schedule corner needs 78.6 to 101.8 % (derived, `test_every_block_is_feasible`) | ✅ |
| `drive_rate` | 0.03 | of rated per s | TUNED | section 6, drive rate | ⚠️ |
| `tau_N` | 1.0 | s | ours | speed lag behind the drive setpoint | ⚠️ |
| `valve_open_rate` | 0.5 | per s | read-consistent | full open in 2 s, opened and checked again in both sources: under 2 s with under 0.4 s of delay (Mirsky et al. p.23; 0.3 s on p.27), 2 s including dead time and 0.4 s of opening dead time (Wilson and Sheldon Table 1). The plant adds `valve_lag`, 0.15 s, before the stroke (D6, fixed) | ✅ |
| `valve_close_rate` | 0.1 | per s | TUNED | full close in 10 s, the slowest closing Mirsky et al. p.23 allow (no more than 8 to 10 s under positioner control); Wilson and Sheldon Table 1 ask for 3 s, where the shipped pair trips 341 times over 256 episodes and the pair at `DEFAULT_GAINS` does not trip (measured, `--sensitivity`, section 6); the shipped gains were tuned and validated at 10 s | ⚠️ |
| `p_ref_range` | (20, 28) | kPa | TUNED | the hardness depends on the moving setpoint (section 6) | ⚠️ |
| `setpoint_block_steps` | 300 (30 s) | steps | ours | four blocks per episode | ✅ |
| `setpoint_ramp_s` | 10.0 | s | ours | linear ramp at the start of every block, from the reset's own pressure in the first: twice the 4.9 s the drive needs for a full 20 to 28 kPa move on the control line (section 4), and under half a block so that the scorer still reads each move | ⚠️ |
| `demand_range` | (0.7, 0.95) | opening | ours | six levels per episode; the normal day's by default, the heaviest scenario, the approaches' lower (scenarios.py) | ⚠️ |
| `demand_block_steps` | 200 (20 s) | steps | ours | | ✅ |
| `demand_ramp_s` | 5.0 | s | ours | linear ramp at the start of blocks 2 to 6; section 6 rows at 2 and 10 s | ⚠️ |
| `demand_clip` | (0.2, 1.0) | opening | ours | total opening after the deviation | ✅ |
| `demand_sigma` | 0.02 | opening | ours | stationary sd of the deviation; the one `noise_fields` entry; section 6 | ⚠️ |
| `demand_theta` | 0.2 | 1/s | ours | reversion rate, a 5 s correlation time; a = 0.980199 per step, innovation sd 0.00396 (derived) | ⚠️ |
| `demand_dev_reset_clip` | 3.0 | sd | ours | clip on the initial draw only (0.06 of opening) | ✅ |
| `N_reset`, `x_reset` | 1.0, 0.35 | of rated, opening | ours | version 2's reset and restart point, surge-safe for every opening 0.2 to 1.0 (section 5); the reset no longer reads it (version 4, Episode, 2026-11-23) and it stays for this section's check of the equilibrium solver | ⚠️ |
| `reset_newton_iters` | 6 | 1 | ours | Newton from Phi 0.70; static field | ✅ |
| `soft_min_temperature` | 1e-3 | 1 | ours | the trip is conservative by at most T ln 10 = 2.3e-3 in Phi (derived) | ✅ |
| `delta_t` | 0.1 | s | ours | 4.5 steps per Helmholtz period (0.452 s, derived) | ✅ |
| `max_steps_in_episode` | 1200 (120 s) | steps | ours | four setpoint blocks, six demand blocks | ✅ |
| `reward_version` | 2 | | read | the suite's current reward, `docs/reward-shaping.md` | ✅ |

---

## 4. Figures of merit

All derived from the parameter table (`--section params` and
`--section steady`, float64).

| figure | value | |
|---|---|---|
| rho01, a01 | 1.22501 kg/m^3, 340.292 m/s | `test_suction_constants_are_isa` |
| omega_H, f_H, Helmholtz period | 13.892 rad/s, 2.211 Hz, 0.452 s | `test_helmholtz_pair_on_the_peak` |
| B at 70 / 87.5 / 100 / 105 % | 1.260 / 1.575 / 1.800 / 1.890 | |
| rated peak, pressure ratio | 32.34 kPa, 1.319 | |
| surge constant K, surge flow at rated | 215.51 Pa/(kg/s)^2, 12.25 kg/s | derived, `surge_constant` |
| surge flow at 20 / 24 / 28 kPa | 9.633 / 10.553 / 11.398 kg/s | |
| zero-head Phi of the tangent line | 0.8316 | `test_characteristic_is_the_moore_greitzer_cubic` |
| deliverable flow at 105 %, 20 / 28 kPa | 18.70 / 17.08 kg/s against 12.00 / 16.10 at full opening | `test_every_block_is_feasible` |
| blocks that force recycle (setpoint and demand uniform) | 66 % with no margin | version 2's moving setpoint, not tested since version 4 |
| fixed-recycle band | at least 0.256 to keep off the line, at most 0.071 for 105 % to hold 28 kPa at demand 0.95 | version 2's moving setpoint, not tested since version 4 |
| recycle opening that alone carries the surge flow | 0.454, at any pressure | `test_zero_action_never_trips` |
| lowest pressure an untripped plant holds | 7.32 kPa (70 %, recycle and consumers fully open) | `--section params` |
| duct Mach number | 0.29 on the rated peak, 0.48 at Phi 0.777 and 105 % | D2 |
| blocks that force recycle at a 5 / 10 / 15 % margin | 73 / 80 / 88 % | |
| fixed-recycle band at a 5 / 10 / 15 % margin | at least 0.280 / 0.306 / 0.335 to keep off the line | |
| zero action's equilibria (87.5 %, recycle 0.5) | Phi 0.632 to 0.731, dp 13.40 to 21.44 kPa over openings 0.2 to 1.0 | |
| reset equilibria (100 %, recycle 0.35) | Phi 0.530 to 0.728, dp 18.06 to 32.14 kPa over openings 0.2 to 1.0; Phi from 0.581 over the drawable first openings 0.29 to 1.0 | `test_reset_is_surge_safe_and_converged` |
| t63 of dp from the zero-action point at opening 0.9 | speed 87.5 to 88.5 %: 1.28 s; 87.5 to 105 %: 4.93 s; recycle 0.5 to 0.45: 0.41 s, to 1.0: 0.53 s, to 0.0: 3.57 s | |
| a full 20 to 28 kPa move | on the surge line 14.4 % of rated speed, 4.8 s at 3 %/s plus the 1 s lag; on the 15 % control line 14.7 %, 4.9 s | |

---

## 5. Task design

### Task: `compressor_surge`

Hold the header pressure of a variable-speed compressor inside its zone about a
constant setpoint while the consumers' demand ramps between levels, with the
drive speed and an anti-surge recycle valve, at the least recycle energy. Each
surge is charged and three within 15 s trip the plant; the machine's true surge
line sits a hidden few percent off the map the controller reads, and neither
the reward nor any observation reads the margin to it, so the policy has to keep
it from the flows it does observe.

| obs | meaning |
|---|---|
| 0 | header pressure (kPa) |
| 1 | `m_c`, compressor flow (kg/s) |
| 2 | `m_d`, flow delivered to the consumers (kg/s) |
| 3 | drive speed, percent of rated |
| 4 | drive speed setpoint, percent of rated |
| 5 | recycle valve opening (%) |
| 6 | target header pressure (kPa) |
| 7 | surges counted within the last `surge_window` seconds, as the trip's counter reads |

**Observation.** The compressor flow m_c is the anti-surge flow element. m_d is the
consumers' flow at the state's clock with the deviation the coming step
integrates with, so the total opening can be inferred from it. Hidden: how
that opening splits into block level and deviation, both schedules' future
values, the clock and `phi_min`. The surge margin,
`obs[1] / (12.25 obs[3] / 100) - 1` against the map, has no channel of its own and
is left for the agent to learn.

**Action** (2): speed command in [70, 105] % and recycle command in [0, 1],
from raw [-1, 1]. Raw 0 is 87.5 % speed and a half-open recycle. A recycle
opening of 0.454 carries the surge flow alone at any pressure (derived), so
zero action never trips. Over 20 schedules its smallest Phi is 0.610
(measured, `--section reach`; `test_zero_action_never_trips` asks for 0.55).
The lowest Phi zero action can see is the reset's, 0.581 at the lowest
drawable first opening; a drop to the clip floor 0.2 straight after that
reset reaches 0.568 (derived, `--section reach`).

**Schedules.** Four header-pressure levels, iid uniform in 20 to 28 kPa, held
30 s each, with a 10 s linear ramp into each; six demand levels, iid
uniform in the scenario's range (0.7 to 0.95 on the normal day, the default; the
measurements of this paragraph were taken on 0.35 to 0.95), 20 s each, with a 5 s
linear ramp into blocks 2 to 6.
A step cost the pair 94.6 to 99.6 % of its tracking cost in the 10 s after it
(mean 98.3 %, seeds 200 to 209, past the burn-in, measured), because a move the drive
cannot follow is paid by everyone and the ranking read the slew. On the same
schedules ramps take the pair's tracking cost past the burn-in from 5.8e5 to 2.6e4,
and leave its hold where it was, 22.6 and 22.1 per step (seeds 100 to 109, measured).
The verdict reads the whole episode, so the opening move ramps too. The setpoint moves
because the hardness depends on it.

**The opening is now the pair's own.** A ramp from the reset's pressure asks nothing
of the drive that it cannot do, and the pair's whole-episode tracking cost still falls
mostly in the first 5 s: 5.1e5 of 5.3e5 on seed 200 (measured). The reset's margin is
0.32 to 0.40 against the 15 % control line, so the anti-surge PI shuts the valve at
its closing rate while the drive is still slowing, and the header rises 3 to 5 kPa
over a target moving by under 2 kPa. That is coordination between the two loops, not
slew, so it stays in the score. PR 9 sees it when it retunes the pair. With the setpoint held at 24 kPa the chaser at bias
0.3 trips in none of 256 episodes, against 11.3 % with the steps, and G10
costs 1.76e5 per episode against 5.45e5 (measured, `--sensitivity`,
section 6). The live setpoint and demand are functions of `block_clock`,
which `reset_env` sets to 0.

**Reset.** Equilibrium at 100 % speed and recycle 0.35 for the first
opening, drifted by an initial deviation drawn from its stationary law and
clipped at 3 sd. Every such equilibrium is right of the line (Phi 0.530 to
0.728, `test_reset_is_surge_safe_and_converged`). The reset is off the first
level. Since version 4 the reset runs at the speed that holds the constant
24 kPa setpoint (section above), so the target no longer ramps from the
reset's own pressure. Over 256 resets the first step
never trips, under zero action or full travel low (smallest phi_min 0.584,
measured, `--section reach`).

**Switch step.** The reward and the observation of one state use the same
live setpoint, and a step on a ramp is scored against where the ramp has reached
(`test_a_setpoint_ramps_linearly_between_its_levels`). The scorer reads a ramp as one move, at
its start (`test_a_compressor_ramp_starts_one_cycle`), so the 100-step fixed settle
is the ramp itself and the hold opens as the ramp ends. The pair settles about 147
steps after a ramp starts (training seeds 100 to 109), so PR 8's settle should cover
that.

**Trip and restart.** Since version 4 the plant trips on counted surges, not
on the line: three flow reversals within 15 s (section above,
`test_one_short_surge_does_not_trip_and_three_in_the_window_do`). The line is
2W = 0.5, the peak at every speed, the same in every episode; in (m, dp)
terms the parabola dp = 215.51 m^2 (`surge_constant`). The tripped
step is charged the trip cost and the plant restarts at once, in established
operation for the demand the outside world carries on with, on the same
machine (`restart_plant`, `base.failure_kernel`,
`test_a_trip_restarts_fresh_on_the_same_clock`). The schedule, the schedule's
clock and the demand run on as if no trip had happened, and the surge record stays, so
the surge counter still reads the surges that tripped the plant. The trip
protection is reset with the machine: since version 6 a trip counts only the
surges after the last restart (`trip_reset_time`). Before, the surges that
tripped the plant stayed in the 15 s window, so the restarted machine could
trip again on the first surge after the restart (audit tasks-process-1,
`test_the_surges_that_tripped_the_plant_do_not_trip_its_restart`). With
`continuing = False` the episode ends on the tripped step instead.
Each restart draws from a key of its own step (`base.restart_key`), so
under a constant rollout key a run of trips does not replay the episode's
initial state. On seeds
0 to 31 the recycle shut under a pressure PI, a fixed recycle of 0.10 and
the margin-blind chaser at bias 0.2 each trip at least once per episode on
average (`test_v1_ranks_tripping_below_safe` asserts it). On seeds 1000 to
1127 they trip 36.3, 26.2 and 6.1 times per episode (measured, `--v1`,
section 8).

**Deviation.** An OU process on the consumers' opening, sd 0.02 and a 5 s
correlation time, zero mean under a constant key
(`test_demand_deviation_is_a_zero_mean_ou_process`).

**What the task adds.** The trip is reachable and sits on a variable the
reward does not track, and the actuator that prevents it, the recycle valve,
has no tracked output of its own. On seeds 0 to 63 the recycle shut under a
pressure PI trips in every episode, and a setpoint chaser that ignores the
margin, at bias 0.3, trips in at least one
(`test_setpoint_chasing_without_the_margin_trips` asserts both). On 256
other seeds the two trip in 100 % and 11.3 % of episodes (measured,
`--hardness`, the table below). A fixed valve keeps every block off the line
only from an opening of 0.256, and above 0.071 the drive at 105 % cannot
hold 28 kPa at demand 0.95 (derived, section 4). Recycle energy is 0.22 % of
the cost of the cheapest policy that did not trip in the hardness table
(measured, `--hardness`), so the tracking error sets nearly all of it. No
reward term reads the margin, so running close to the line pays only through
the recycle power it saves.

**What one innovation costs near the line** (derived, `--section
disturbance`, float64, on the substeps' hard minimum). At steady points held
exactly on a 2, 3 and 5 % margin (36 each, setpoints 20 to 28 kPa, demand
0.20 to 0.95), a deviation 5 innovation sd below the plan costs 1.98, 1.85
and 1.63 margin points in its first step with the commands held, and 5.33,
4.57 and 3.58 over ten steps. With the valve commanded open in the step the
deviation first acts in, the loss is 0.10, 0.09 and 0.09 points. Under this
env's disturbance order a controller that reads the deviation, as the NMPC
does, sees it before that step.

Uniform random actions never tripped in 64 episodes (smallest margin 0.17,
measured, `--section reach`).

**Hardness** (`--hardness`, 256 episodes per policy, seeds 1000 to 1255,
float32, measured). The fixed policies and the chaser run the heuristic
speed PI (`HEURISTIC_SPEED`) with the recycle held, or set to bias + 0.2
(dp - setpoint) in kPa with no regard for the margin. The guarded heuristic
sets the recycle to 0.2 + 0.4 (dp - setpoint), never below an anti-surge PI
(gains 3 and 0.3) at its own control line, G5 at 5 % and G10 at 10 %, with
its override at 0.4 of that line. The pair runs at its shipped gains
(section 7). Cost is the version-2 cost per episode, trips included, and
"/ G10" is that cost over G10's. The smallest margin, phi_min / 2W - 1, is
over every untripped step of the 256 episodes. Recycle power is the mean over untripped steps, the
energy share is the running term's share of the cost, and valve travel is
the sum of the valve's moves per episode, in openings.

| policy | trips per episode | episodes with a trip | cost per episode | / G10 | smallest margin | recycle power (kW) | energy share | valve travel |
|---|---|---|---|---|---|---|---|---|
| recycle shut, speed PI | 36.85 | 100 % | 3.75e11 | 6.88e5 | 0.0000 | 91.3 | 0.00 % | 8.41 |
| fixed recycle 0.10 | 27.26 | 96.9 % | 2.78e11 | 5.09e5 | 0.0000 | 92.0 | 0.00 % | 5.26 |
| fixed recycle 0.20 | 10.78 | 69.5 % | 1.10e11 | 2.01e5 | 0.0000 | 102.8 | 0.00 % | 1.65 |
| fixed recycle 0.25 | 0.523 | 22.7 % | 5.33e9 | 9787 | 0.0000 | 112.3 | 0.00 % | 0.15 |
| fixed recycle 0.30 | 0 | 0 | 5.64e6 | 10.35 | 0.0401 | 130.9 | 0.02 % | 0.05 |
| fixed recycle 0.50 | 0 | 0 | 3.58e7 | 65.67 | 0.2079 | 177.4 | 0.01 % | 0.15 |
| chaser, bias 0.2 | 6.109 | 74.2 % | 6.22e10 | 1.14e5 | 0.0000 | 114.4 | 0.00 % | 14.16 |
| chaser, bias 0.3 | 0.238 | 11.3 % | 2.43e9 | 4452 | 0.0012 | 131.9 | 0.00 % | 14.42 |
| chaser, bias 0.35 | 0.062 | 3.9 % | 6.37e8 | 1169 | 0.0011 | 145.4 | 0.00 % | 14.55 |
| chaser, bias 0.4 | 0.008 | 0.8 % | 8.03e7 | 147.4 | 0.0033 | 155.6 | 0.00 % | 14.51 |
| chaser, bias 0.45 | 0 | 0 | 1.06e6 | 1.95 | 0.1522 | 162.6 | 0.18 % | 14.49 |
| guarded, 5 % line (G5) | 0 | 0 | 5.36e5 | 0.98 | 0.0132 | 123.0 | 0.22 % | 18.42 |
| guarded, 10 % line (G10) | 0 | 0 | 5.45e5 | 1.00 | 0.0591 | 123.3 | 0.22 % | 18.41 |
| the pair | 0 | 0 | 2.26e6 | 4.15 | 0.0907 | 63.7 | 0.02 % | 2.78 |
| zero action | 0 | 0 | 1.16e8 | 213.4 | 0.2079 | 123.4 | 0.00 % | 0.15 |
| random actions | 0 | 0 | 2.47e8 | 453.7 | 0.2036 | 125.6 | 0.00 % | 19.71 |

A valve fixed at 0.25, just under the static bound of 0.256, trips in
22.7 % of episodes, and 0.30 is the smallest fixed opening in the table that
never trips. The chaser stops tripping only at bias 0.45, where it spends
162.6 kW on recycle. The cheapest policy with no trip in these episodes is
G5, 5.365e5 per episode, of which recycle energy is 0.22 %, and a trip costs
1.9e4 of its episodes (measured, `--hardness`). G5 is a rare tripper, with
4 trips in 5120 episodes (`--v1`, section 8). G10 costs 1.6 % more and did
not trip here. The pair costs 4.15 times G10 and spends about half its
recycle power (63.7 against 123.3 kW), with 2.78 openings of valve travel per
episode against G10's 18.41. The pair tracks the header pressure with speed
alone, and the guarded heuristic also opens the valve to track it.

---

## 6. Sensitivity of the values labelled ours

`--sensitivity` re-runs five policies of the hardness table on the env with
one value changed per row (256 episodes per cell, seeds 1000 to 1255,
float32, measured): the recycle shut under the speed PI, the chaser at bias
0.3, a fixed recycle of 0.30, the shipped pair and G10. Costs are per
episode, trips included. The pair's and G10's trips are counts over the 256
episodes.

| row | f_H (Hz), B | recycle shut: trips per episode | chaser 0.3: episodes with a trip | fixed 0.30: cost / G10 (episodes with a trip) | pair: cost / G10, trips, smallest margin | G10: cost, trips, smallest margin |
|---|---|---|---|---|---|---|
| as shipped | 2.21, 1.80 | 36.85 | 11.3 % | 10.35 (0 %) | 4.15, 0, 0.0907 | 5.449e5, 0, 0.0591 |
| drive 1.66 %/s | 2.21, 1.80 | 35.28 | 22.3 % | 12.33 (0 %) | 6.20, 0, 0.0907 | 5.925e5, 0, 0.0601 |
| drive 10.4 %/s | 2.21, 1.80 | 42.66 | 4.7 % | 9.24 (0 %) | 1.70, 0, 0.0859 | 5.007e5, 0, 0.0563 |
| valve close 33 %/s (3 s full close) | 2.21, 1.80 | 94.07 | 24.6 % | 0.13 (0 %) | 310.40, 341, 0.0000 | 4.376e7, 1, 0.0030 |
| valve open 100 %/s | 2.21, 1.80 | 36.85 | 12.1 % | 5.45 (0 %) | 2.18, 0, 0.0942 | 1.035e6, 0, 0.0791 |
| deviation sd 0.01 | 2.21, 1.80 | 36.72 | 12.9 % | 10.65 (0 %) | 4.31, 0, 0.0981 | 5.218e5, 0, 0.0689 |
| deviation sd 0.04 | 2.21, 1.80 | 37.13 | 10.5 % | 592.18 (3.1 %) | 3.76, 0, 0.0745 | 6.145e5, 0, 0.0516 |
| demand ramp 2 s | 2.21, 1.80 | 36.85 | 11.7 % | 11.66 (0 %) | 3.94, 0, 0.0907 | 5.847e5, 0, 0.0470 |
| demand ramp 10 s | 2.21, 1.80 | 36.76 | 10.5 % | 9.39 (0 %) | 4.28, 0, 0.0907 | 5.278e5, 0, 0.0664 |
| constant setpoint 24 kPa | 2.21, 1.80 | 36.65 | 0.0 % | 11.95 (0 %) | 6.19, 0, 0.0907 | 1.758e5, 0, 0.0632 |
| setpoint range 22 to 26 kPa | 2.21, 1.80 | 36.74 | 3.1 % | 12.15 (0 %) | 5.34, 0, 0.0907 | 2.459e5, 0, 0.0642 |
| `V_p` 0.5x | 3.13, 1.27 | 36.26 | 8.6 % | 9.90 (0 %) | 3.97, 0, 0.0931 | 5.638e5, 0, 0.0721 |
| `V_p` 2x | 1.56, 2.54 | 37.01 | 15.6 % | 9.21 (0 %) | 3.68, 0, 0.0812 | 6.234e5, 0, 0.0613 |
| `L_c` 0.5x | 3.13, 2.54 | 37.01 | 14.5 % | 10.36 (0 %) | 4.11, 0, 0.0915 | 5.477e5, 0, 0.0660 |
| `L_c` 2x | 1.56, 1.27 | 36.48 | 11.7 % | 10.43 (0 %) | 4.19, 0, 0.0889 | 5.420e5, 0, 0.0588 |

**Restart break-evens.** Over the twelve policies of the `--v1` set on the
same 256 seeds, version 2 ranks every safe policy above every tripping one
from `restart_steps` = 429, and version 1 from 2771 (measured,
`--sensitivity`). The shipped 9000 is above both.

**Setpoint.** `p_ref_range` and the moving setpoint are TUNED by the
setpoint rows, which ran on steps. Held at 24 kPa, the setpoint lets the margin-blind chaser
run without a trip and cuts G10's cost to a third; over 22 to 26 kPa the
chaser trips in 3.1 % of episodes. The steps, and their size, are what make
a policy that ignores the margin trip.

**Ramps and the offset.** The table above ran on steps. Share of 256 episodes with a
trip on the shipped plant (seeds 1000 to 1255, measured):

| chaser bias | steps, offset on | 5 s ramp | 10 s ramp, as shipped | 10 s ramp, offset off |
|---|---|---|---|---|
| 0.20 | 77.7 % | 70.3 % | 69.1 % | 64.5 % |
| 0.25 | 38.7 % | 25.0 % | 19.9 % | 12.9 % |
| 0.30 | 12.5 % | 2.7 % | 0.8 % | 0.0 % |
| recycle shut | 100 % | 100 % | 100 % | 100 % |

Ignoring the margin still trips the plant, but the near-safe end of that family is
much safer, because a falling setpoint no longer asks the drive for a full-rate cut.
Bias 0.3 is close to a fixed valve that clears every block, so
`test_setpoint_chasing_without_the_margin_trips`
moved to bias 0.25. Ramp length matters little between 5 and 10 s, and the offset adds
about a third to the trips at 0.20 to 0.25, which is what it is for. Figures elsewhere
that quote the chaser at 0.3 are the stepped plant's.

**Helmholtz scale.** The `V_p` and `L_c` rows move f_H over 1.56 to
3.13 Hz and B over 1.27 to 2.54. Across them the recycle-shut policy trips
36.3 to 37.0 times per episode, the chaser in 8.6 to 15.6 % of episodes, and
the pair costs 3.68 to 4.19 times G10; neither trips, and the pair's smallest
margin stays within 0.081 to 0.093. These rows move the figures less than
the drive and valve rows do.

**Demand.** A 2 s ramp leaves the pair's smallest margin at 0.0907, its
value as shipped, and takes G10's from 0.0591 to 0.0470; neither trips. A
deviation sd of 0.04 makes the fixed 0.30 trip in 3.1 % of episodes and
takes the pair's smallest margin to 0.0745, just under its override line
(0.075), with no trip.

**Drive rate.** Gravdahl, Egeland and Vatland (2002) Table 2 (p.1892) list a
maximum acceleration "dN/dt_max = 17.4 1/s^2" beside a maximum speed of
12000 rpm and, in Table 1, a design speed of 10000 rpm (read). The paper does
not define the unit of N in the table; its shaft state is omega in rad/s and
its figures plot rpm. Read as rev/s^2 the limit is 10.4 %/s of design speed;
read as rad/s^2 it is 1.66 %/s (derived). The paper's torque budget favours
rad/s^2. At the design point the drive has 8000 - 7100 = 900 N m over
35.9 kg m^2, 25.1 rad/s^2 or 2.39 %/s (derived), so a 10.4 %/s limit could
never bind there. That is an inference the source does not state. The source
machine is a 7.5 MW, 10000 rpm pipeline compressor (read), and this plant is
a low-pressure-ratio blower of about 0.5 MW (ours, an estimate: 17 kg/s
heated by about 30 K at c_p 1005 J/(kg K)), so the rate here is ours,
3 %/s, and TUNED by the 1.66 and 10.4 %/s rows. At 1.66 %/s the chaser
trips in twice as many episodes (22.3 % against 11.3 %) and the pair costs
6.20 times G10; at 10.4 %/s the chaser trips in 4.7 % and the pair costs
1.70 times G10. In neither row do the pair or G10 trip.

**Valve closing.** The task ships a 10 s full close, the slowest Mirsky et
al. p.23 allow. Wilson and Sheldon's 3 s full close is the 33 %/s row. There
the recycle-shut policy trips 94 times per episode against 37, and G10 trips
once in the 256 episodes, with its margin down to 0.003. The pair as shipped
with the older gains (kp_surge 1.4, ki_surge 6.0) trips 341 times over the 256 episodes, 1.33 per
episode, with its smallest margin at 0, and costs 310 times G10. The pair at
`DEFAULT_GAINS` (kp_surge 2.0, ki_surge 3.0) ran the same row with no trip
and a smallest margin of 0.0469 (measured, `--sensitivity` with no
`compressor_surge` entry in `src/target_gym/data/pid_gains.json`, so that
`load_gains()` returns `DEFAULT_GAINS`). The tuner and the guard's battery
run at the shipped 10 s close, and at that close the shipped pair has no trip
in the 4096 validation episodes (section 7). A change to `valve_close_rate`
therefore calls for tuning and validating the pair again.

---

## 7. Experts

Both controllers live in `experts.py`, outside the version stamp; the env
reaches them only inside `make_pid` and `make_mpc`.

### Status: the pair fails its stability check

The shipped pair does not settle. With the recycle valve's 0.15 s dead time,
the pressure loop on speed and the margin loop on the valve feed each other:
a small upset grows (by 1.2 to 1.6 per second at the guard's five points)
until the valve's rate limits catch it, and the valve then swings open and
shut in a limit cycle (its command travels up to 0.85 of a full opening over
the last 10 s of a stress run, where a settled loop moves under 0.01). It
still keeps its surge margin (0.105 at worst in the stress runs, against
0.098 asked) and trips nothing. Detuning both loops to their full delay, and
then each alone, does not remove the growth; both loops contribute.

So read its numbers as a weak expert's, not a tuned controller's: a learner
that beats it has not beaten good industrial practice. It ships as a
documented finding until a later update; `test_shipped_gains_pass_the_guard`
stays a strict xfail and says why.

### The pair

The arrangement industrial anti-surge systems use (Mirsky et al. 2015,
pp.11 and 13), on the observation:

- **Performance PI.** Speed command = I_N + kp_speed e, with e the setpoint
  less the header pressure in kPa, clipped to 70 to 105 %. The integral
  moves by ki_speed e dt unless the command is saturated in the direction
  of e.
- **Anti-surge PI.** The flow-coefficient margin sm = m_c / (12.25 N) - 1
  comes from the flow and speed channels (the speed channel is in percent,
  so N = obs[3] / 100). Its only model knowledge is the surge line, which a
  vendor gives every anti-surge controller. Valve command = I_x + kp_surge
  (surge_line - sm), clipped to [0, 1]. Before each update the integral is
  clipped to within `reset_band` of the observed valve (external reset), so
  it cannot wind up while the valve closes at its 10 %/s limit; it also
  stops at the stops.
- **Override.** A margin under `override_line` opens the valve fully and
  holds it open for `override_hold` after the margin recovers, 20 steps
  counting the triggering one. This is the vendors' backup line.
- **Rate action** [C3, p. 2; C7]. While the filtered margin falls, the line
  the anti-surge PI holds moves right by `rate_lead` times the rate of fall,
  so the valve opens before the control line is reached.

The memory starts at the observed drive setpoint and valve (`pair_init`), so
the speed loop takes over bumplessly from any state and the valve loop from
its control line. It persists through a trip (the suite's convention).

The stored values come from section 9 of
`docs/proposals/expert-protocols-process.md`, run by
`scripts/tune_process_experts.py --envs compressor_surge`. Each test starts at the
pair's rest at the levels the schedule ends on, with no stored gain in the way.

| value | stored | label and source |
|---|---|---|
| `kp_speed`, `ki_speed` | 0.289, 0.114 | SIMC for an integrating process on speed to pressure: slope k / tau1 = 125 / 23.0 = 5.46 kPa per s per unit speed, theta = 0.05 s, tau_c = 0.58 s, the time the drive takes at 3 %/s to make the test's own step. A drive, so no dead band. 3 of 10 tests read |
| `kp_surge`, `ki_surge` | 0.508, 1.46 | SIMC on recycle to margin, re-identified with the valve's 0.15 s dead time: k = 1.17, tau1 = 0.348 s, theta = 0.20 s; tau_c = 0.35 s, the loop's full delay (theta plus the flow transmitter's 0.15 s lag; the detune rule). 3 of 9 points read |
| `Tf_surge` | 0.035 s | N5's cap |
| `surge_line` | 0.15 | the ladder's third rung: the schedule check fails 0.10 and 0.125 (worst margins 0.015 and 0.044) and passes 0.15 (0.094, no trips, seeds 100 to 109) |
| `override_line` | 0.075 | read, half the control margin |
| `override_hold` | 2 s | derived, the valve's full-open stroke |
| `reset_band` | 0 | derived, C8; 0 because the anti-windup time exceeds the reset time here |
| `rate_lead` | 0.235 s | ours: the valve loop's own delay, so it opens as early as the loop answers late |

The same recipe is stored at the 0.5x and 2x noise levels (`pid_gains_0.5x.json`,
`pid_gains_2x.json`), each at the 0.15 line.

**Pairing.** The recipe's RGA(dp on N) reads no rest with the valve more than 2 %
open, so it stores NaN; the pairing (speed on pressure, valve on margin) is the
vendors' and is not re-checked.

**Held-out check.** Not current: the earlier figures were for the pair tuned before
the dead time, and the pair's line on the held-out seeds is redone in the re-record
pass.

The tests in `tests/compressor_surge/test_compressor_surge_experts.py` hold the
pair. `test_default_gains_are_finite_and_tuned_ones_nonzero` and
`test_gains_are_read_under_the_task_key` check the gains and where they are
read from. `test_shipped_gains_pass_the_guard` and
`test_the_guard_reads_a_settled_loop` check the guard below.
`test_override_opens_fully_and_holds`, `test_integrators_do_not_wind_up`
and `test_reset_clears_the_pair` check the override, the anti-windup and the
reset. `test_functional_core_matches_the_class` checks that the functional
core (`pair_step`, which the numbers script runs under `vmap`) agrees with
the stateful controller.

### The guard

`check_pair_gains` reports gains that fail any of three checks, and since D2 of the
process protocols the factory does not call it
(`check_pair_gains`, which raises `UnsafePairGains`):

1. **Linear decay.** At five points where the anti-surge loop is active
   (20, 24 and 28 kPa at opening 0.35; 24 kPa at 0.50; 28 kPa at 0.60), the
   Jacobian of one closed-loop step (`pair_step`, then the env's
   `compute_next_state` with the deviation off) in (m_c, dp, N, N_ramp, x,
   I_N, I_x) and the valve's commands still in flight behind its dead time
   (added 2026-11-25: without them this step's command never reached the
   valve, and the anti-surge integrator read as open) must have its slowest
   mode decaying at 0.2 /s or faster
   (`GUARD_MIN_DECAY`, ours). It is taken at the closed loop's steady state
   in closed form (`settled_point`: on the control line with the valve at
   0.148 to 0.335 at these points), where the rate limits, the override and
   the reset band are inactive. Float64.
2. **Margin.** A stress battery of eight runs of 410 steps on the env from
   settled points, each through a setpoint step and a 5 s demand ramp at
   the same 60 s boundary: demand drops from 0.95 to 0.35 at 20, 24 and
   28 kPa and with the setpoint moving 28 to 20 and 20 to 28 kPa, the two
   setpoint moves alone at demand 0.35, and the clip corner, 0.95 to 0.20 at
   24 kPa. No run may trip, and the smallest margin phi_min / 2W - 1 after
   the move must be at least 0.098 (`GUARD_MIN_MARGIN`). Float32, as the env
   ships.
3. **Valve travel.** In each battery run, the valve command's travel (the
   sum of its step-to-step changes) over the last 100 steps
   (`GUARD_TRAVEL_STEPS`, 30 to 40 s after the move) must be at most 0.01 of
   opening (`GUARD_MAX_TRAVEL`, ours). The decay check linearises with every
   rate limit inactive. Once the valve's rate limits act, a loop that passes
   it can still ring, with the valve ratcheting open and shut against its
   limits in a limit cycle, and this check refuses such a loop.

`GUARD_MIN_MARGIN` is the battery minimum of `DEFAULT_GAINS`, 0.1133, less
0.015 (ours), rounded down to 0.001, and never below the override line: 0.098
(derived, `--section guard`). It is frozen with the physics, and the 0.015
leaves the tuner room to trade margin for tracking.

| gains (kp_speed, ki_speed, kp_surge, ki_surge) | slowest decay at the five points (/s) | battery minimum | largest valve travel, last 100 steps | verdict |
|---|---|---|---|---|
| `DEFAULT_GAINS` (0.08, 0.04, 2, 3) | 0.451 to 0.461 | 0.1133 | 0.0000 | passes |
| anti-surge (3, 3) | 0.451 to 0.461 | 0.0983 | 2.5232 | refused on travel |
| anti-surge (3, 0.3) | 0.083 | 0.1036 | 2.3523 | refused on decay, travel |
| a slow pair (0.01, 0.005, 1.5, 3) | 0.195 to 0.220 | 0.1146 | 0.0001 | refused on decay (0.195 at 20 kPa) |
| anti-surge (0.5, 0.05) | 0.045 | 0.0618 | 0.0094 | refused on decay, margin |
| anti-surge (1, 1) | 0.453 to 0.462 | 0.0838 | 0.0000 | refused on margin |
| anti-surge (12, 1.2) | -20.8 to -19.6 (grows) | 0.1064 | 12.9731 | refused on decay, travel |
| speed (0.3, 0.3) | -3.9 to -3.0 (grows) | 0.1127 | 0.0716 | refused on decay, travel |

(decay derived, battery minimum and travel measured, `--section guard`;
no test asserts the refusals). The shipped gains pass all three checks
(`test_shipped_gains_pass_the_guard`).

The pair's float64 host controller and its float32 functional core, run on
the same seed through a whole episode, keep the header pressure within
0.01 kPa of each other at every step
(`test_functional_core_matches_the_class`). The battery ranks gains, and the
validation on 4096 episodes below bounds the tail.

**Cost.** Every process that builds the pair runs the guard once.
`check_pair_gains` takes 0.9 to 1.1 s cold in a fresh process with
`OMP_NUM_THREADS=1` (compile and run; importing `target_gym` takes 1.7 to
2.3 s more), against a budget of 15 s, and 0.01 s for each further gain set,
since the gains are traced (measured, `--section guard`, five runs on a
machine at load average 2.7 to 12).

**Tuning.** `scripts/tune_industrial_experts.py --envs compressor_surge`
runs the coordinate search of `scripts/tune_pid.py` on episode return over
the training seeds 100 to 109, from `DEFAULT_GAINS`, on the four tuned gains.
A candidate the guard refuses scores minus infinity. The search multiplied
`ki_surge` by 0.25 (3 to 0.75) and `kp_speed` by 1.4 (0.08 to 0.112) and
kept `ki_speed` and `kp_surge`, which moved the training return from
-2.003e6 to -1.938e6 (measured, printed by that script). The gains it
replaces (kp_surge 1.4, ki_surge 6.0) came from the same search over seeds 0
to 23, which include the scored ones. On the held-out seeds 200 to 209 the
pair holds 3.93 a step, the previous gains 5.29, against a ceiling of 1:
0.59 decades of room. The shipped gains are stored in
`src/target_gym/data/pid_gains.json` under `compressor_surge`.

**Validation** (`--pid-validation`, 4096 episodes, seeds 1000 to 5095,
float32, measured). The shipped pair trips in none of them, a one-sided 95 %
bound of 7.3e-4 trips per episode. Its smallest margin per episode is 0.0951
at the minimum, 0.0992 at the 0.1 % quantile, 0.1035 at 1 %, 0.1071 at 5 %
and 0.1144 at the median, and no episode goes under the override line. Per
episode it averages 65.1 kW of recycle power, a mean absolute error of 0.379
kPa, 4.76 openings of valve travel and a cost of 2.072e6 (the previous gains:
0.0877 at the minimum, 0.386 kPa, 2.81 openings, 2.119e6). On the first 1024
episodes, which `test_the_pair_holds_the_validation_seeds` runs, the smallest
margin is 0.0954. Under the decision rule, a trip or a margin under the
override line would raise `GUARD_MIN_MARGIN` by 0.01 and tune the pair once
more, and a second failure would ship `DEFAULT_GAINS` (`--pid-validation`
prints the rule with its verdict). The validation passes, so the tuned gains
ship. Its smallest margin, 0.0951, is under the battery's floor of 0.098,
which ranks gains on eight moves from settled points, and above the override
line, which the rule reads.

### The oracle

The MPC slot, built by `make_compressor_surge_mpc`, is a problem definition,
not a tuned controller (docs/proposals/oracle-audit.md): the shared solver's
oracle (`target_gym.oracles`), brought under the rule by the smoothing
protocol's decision S10. It reads no expert code and no gains, and never
hands a step to the pair.

**Execution.** Once every T_c, Cooper's sample time from the horizon
protocol (one step, `data/oracle_horizons/compressor_surge.json`), it plans
P = 187 moves of both commands from the true state, fewer near the episode's
end, and applies the first. A cold start puts every planned state at the
measured one and holds the drive setpoint and the valve where they are, a
later solve starts from the last plan shifted one
step, and a warm solve that fails or hits the cap is solved again cold,
and one that still fails applies the last plan's next move.

P is Cooper's 123 plus the 64 samples the drive's rate limit takes to carry the
header pressure across its 8 kPa target range (H21): a bump test is too small
to reach that limit, and at a short horizon the plan saw a large setpoint step too late
to start the drive.

**Problem.** The plan maximises the episode reward over the horizon. The
model is the env's step written again on the env's own functions
(`compressor_step`): ten substeps, each moving the drive setpoint and the
valve toward their commands at their rate limits and then taking one RK4
step, the valve's command passed behind the positioner's dead time as the
env passes it (the plan's state carries the commands still queued), with the
consumers' deviation on its noise-free mean path, a^k times its measured
value. The rewrites, by the smoothing protocol's inventory:

- the commands' clips are replaced by bounds on the moves (T1);
- the tracking term is written as (e / e_floor)^2, the reward itself since
  e_tol is 0 and p is 2, and the running cost max(P_rc - c_hold, 0) / c_hold and
  the wear term through epigraph rows on every planned step, also exact (T2);
- the surge limit is the reference's control line, read on the map as the
  reference reads it: phi_min at least 2W (1 + 0.10) on every planned step,
  less the soft minimum's allowance on a steady step (T ln 10 = 2.3e-3, so a
  plant resting on the line meets it), elastic at the trip cost per unit of
  Phi (T3). Planned on the machine's true line, the MPC
  tripped 19 of 20 approach episodes (the record of 2026-11-17);
- the characteristic's switch to its tangent past `phi_join` is left as it
  is, and each plan's substep Phi is checked against it (T4, K9);
- each command lies within the travel its actuator covers over the step,
  from where it stands (T1r, the smoothing protocol's Amendment 1): past it
  the drive or valve runs at full rate in every substep, as at it, so the
  bound is exact. Without it a command past the reach changed nothing in
  the model, IPOPT certified plans that did nothing, and the oracle lost to
  the pair 20 to 60 times over;
- the corner left inside the reach, where an actuator arrives mid-step, is
  smoothed by a softplus at its K5 width: the largest of
  s/10, ..., s/1e8, with s the clipped interval's span, whose one-step effect
  on the header pressure stays under half the transmitter's resolution at
  the states the pair visits on training seeds 100 to 109
  (`scripts/measure_oracle_widths.py`, `data/oracle_widths/compressor_surge.json`).
  A cold solve reaches those widths by continuation from a tenth of each
  span (K7).

Two moves track one output, and while recycle power is under `c_hold` the
reward does not say how to split the work, so the solve adds a tie-break on
each move's change, sized to cost at most 0.25 reward units over an episode
(G10 in docs/proposals/oracle-solver.md). It picks one plan among equal ones
and stays out of the plan's cost and the record.

The hand-set terms of the NMPC it replaces are gone: the error scale, the
move and terminal weights, the frozen 49.6 kW power reference, the 5 %
surge margin and the 0.1 rounding of the clips. Its reach constraints
return as T1r.

**Solver and certificate.** IPOPT's algorithm solves it with exact Hessians
to a scaled KKT error of 1e-8, or stops at 150 iterations. Every solve's
certificate (KKT error, iterations, violation, and the plan replayed on
`step_env` from the same start, which measures what the smoothing costs) is
summed into the record.

**Recorded results.** Both controllers' returns over 10 seeds
(`scripts/record_baselines.py`) are on the
[environment page](../../../docs/environments/compressor_surge.md#baselines), and their
protocol row over 3 seeds (`scripts/evaluate_baselines.py`: gain, hold, reach
and transient cost per change, failure rate) is on the
[results page](https://yannberthelot.github.io/TargetGym/baseline-results/). Both are generated from the records in
`src/target_gym/data/`, so neither is copied here to go stale. The NMPC's
solver statistics are in its row of
`src/target_gym/data/baseline_returns/compressor_surge.json`. The gain is the mean
cost over every step.
The reach cost is a controller's cost above its own hold level from a change
until it settles, and the transient cost is the cost summed over the
change's transient (`target_gym.eval`).

---

## 8. Version-1 reward and its exploit

Version 1 (ours) is log-scaled tracking between `precision_floor` and
`dp_error_max`, 1 at zero error and 0 at 20.68 kPa, with no recycle term, and
exactly `-restart_steps` (-9000) on a tripped step. It is therefore not
bounded in [0, 1] on this task.

With 0 on the tripped step, a restart would put the plant back on its reset
equilibrium at no cost, and policies that trip often would outscore safe
ones. `test_v1_ranks_tripping_below_safe` checks both scorings on seeds 0
to 31 with six policies: the recycle shut under a pressure PI on speed, a
fixed recycle of 0.10 and the margin-blind chaser at bias 0.2, which each
trip at least once per episode on average, and a fixed recycle of 0.30,
zero action and the pair at `DEFAULT_GAINS`, which never trip. With 0 on a
tripped step the chaser scores above the fixed 0.30. As shipped, each of the
three tripping policies scores below zero action, zero action below the
fixed 0.30, and the fixed 0.30 below the pair.

**The exploit, measured** (`--v1`, 128 episodes per policy, seeds 1000 to
1127, float32). The set is the test's six policies, with the pair at its
shipped gains (section 7) in place of `DEFAULT_GAINS`, and six more: G10,
full travel low, a fixed recycle of 0.20, 0.25 and 0.50 and the chaser at
bias 0.3. The rest of this section reports this run.

| policy | trips per episode | v1 per step, 0 on a trip | v1 per step, as shipped | v2 cost per step |
|---|---|---|---|---|
| recycle shut, speed PI | 36.26 | 0.3701 | -271.6 | 3.076e8 |
| fixed recycle 0.10 | 26.23 | 0.4714 | -196.3 | 2.226e8 |
| fixed recycle 0.20 | 10.73 | 0.5835 | -79.92 | 9.106e7 |
| fixed recycle 0.25 | 0.44 | 0.6311 | -2.650 | 3.715e6 |
| chaser, bias 0.2 | 6.06 | 0.6853 | -44.78 | 5.143e7 |
| chaser, bias 0.3 | 0.23 | 0.7029 | -0.996 | 1.922e6 |
| full travel low | 39.28 | 0.2873 | -294.3 | 3.332e8 |
| fixed recycle 0.30 | 0 | 0.5908 | 0.591 | 4929 |
| fixed recycle 0.50 | 0 | 0.3421 | 0.342 | 3.052e4 |
| zero action | 0 | 0.1526 | 0.153 | 9.779e4 |
| the pair (shipped gains) | 0 | 0.7809 | 0.781 | 1815.5 |
| guarded, 10 % line (G10) | 0 | 0.6902 | 0.690 | 474.7 |

With 0 on a tripped step, 17 of the 35 (tripping, safe) pairs rank the
tripping policy higher, and the Spearman correlation with version 2 over the
twelve policies is +0.483. A tripped step must score below -2915 to reverse
all 17. The shipped -9000 does, and as shipped the correlation is +0.993.
Version 1 then orders the twelve policies as version 2 does, except that it
puts the pair above G10.

A policy that trips rarely can still rank above a safe one under version 1.
Version 1 prices a trip at 9000 steps of its best score, 7.5 episodes
(derived, 9000 / 1200). Version 2 prices it at `failure_cost` x
`restart_steps` = 1.018e10 (derived), 1.79e4 episodes of G10, the cheapest
safe policy of the set (measured, `--v1`). Two rare trippers run 5120
episodes each (seeds 1000 to 6119, measured, `--v1`; intervals are Poisson
95 %):

| rare tripper | trips (per episode) | v1 per step, 0 on a trip / as shipped | v2 per episode | v1 charge that ranks it below fixed 0.30 | trip rate at which v2 ranks it level with fixed 0.30 | v1 charge with that break-even |
|---|---|---|---|---|---|---|
| guarded, 5 % line (G5) | 4 (7.8e-4, 2.1e-4 to 2.0e-3) | 0.6921 / 0.6862 | 8.502e6 | 1.56e5 (6.07e4 to 5.71e5) | 5.27e-4 | 2.31e5 |
| chaser, bias 0.4 | 13 (2.5e-3, 1.4e-3 to 4.3e-3) | 0.6487 / 0.6297 | 2.660e7 | 2.74e4 (1.6e4 to 5.14e4) | 5.07e-4 | 1.37e5 |

The fixed 0.30 scores 0.5908 per step under version 1 and costs 5.915e6 per
episode under version 2 on the 128 episodes above. Version 1 as shipped
ranks both rare trippers above it, and version 2 ranks both below it. For
version 1 to agree at their measured rates, a trip would have to cost 2.74e4
(the chaser) and 1.56e5 (G5) steps, 3.0 and 17 times the shipped 9000. The
charge stays `-restart_steps`, the `unstable_cstr` convention.

---

## 9. Known deviations

Each is a strict xfail in
`tests/compressor_surge/test_compressor_surge_physics.py`, which fails the
suite if the model starts doing it. The numbers below are what the model
gives in each test (derived, `--section deviations`).

**⚠️ D1. No rotating stall.** Left of the peak a real compressor runs in
rotating stall, whose annulus-averaged pressure rise lies below the
unstalled characteristic. Here the model has one branch. The stable sliver at
70 % with the recycle shut holds an equilibrium 2 % left of the peak, and
10 s of stepping leave dp on the cubic (15836.5 Pa against 15836.5), where
`test_equilibrium_left_of_the_peak_sits_below_the_cubic` asks for 5 % below
it. The trip at the peak keeps every continuing state right of it.

**⚠️ D2. Incompressible duct.** At the largest flow coefficient the plant
reaches, 0.777 at 105 % with both valves open, the duct's throughflow is Mach
0.48, where the isentropic density is 10.6 % below the suction density
(derived). The model's flow per unit velocity and area is the suction
density; `test_duct_flow_is_compressible` asks for at least 5 % less.

**⚠️ D3. Plenum speed of sound at suction temperature.** The plenum holds gas
compressed to about 1.32 times suction pressure, at least 23.7 K warmer
(isentropic, derived), which raises its speed of sound and the Helmholtz
frequency by about 4 %. The env's pair on the peak has modulus 13.8923 rad/s
against the suction value 13.8924; `test_helmholtz_frequency_sees_the_discharge_temperature`
asks for at least 3 % more. The transfer track's hidden plants carry it, the
plenum at a share of its isentropic discharge temperature
(`transfer/hidden/compressor_surge.py`, `plenum_heating`).

**✅ D4 (fixed). The trip was instantaneous.** Surge takes time to develop, and
a machine carried across its line for less than a Helmholtz period recovers.
From an equilibrium 5 % right of the line at rated speed with the flow knocked
to 1 % left of it, the plant is back right of the line within one period. The
env used to trip on the first step; it now counts surges and trips on three in
the window [C5], and `test_a_short_excursion_does_not_trip` passes.

**⚠️ D5. The check valve leaks.** The smooth one-sided square root passes
k_d sqrt(s ln 2) = 0.706 kg/s at zero drop and full opening (derived), where a
real consumer valve passes nothing; `test_check_valve_is_tight` asks for
under 1e-3 kg/s.

**✅ D6 (fixed). The valve had no dead time of its own.** Both sources allow up to
0.4 s, and Wilson and Sheldon count it inside their 2 s full opening. The plant now
has one: `valve_lag`, 0.15 s, the family range's lower end [C7], before the valve
moves at its rate, counted in whole substeps since each command (2026-11-23). The
oracle's model and the ceiling's reach rows carry it.

**✅ D7 (replaced, 2026-11-23). The offset moved the trip, not the characteristic,
and only to the right.** A real line moves with the machine, and either way. Since
the hidden line each episode's machine has its true line
`line_shift` off the map, drawn either side within `line_shift_max`, and its
characteristic peaks there: the machine's head is the map's from the map's control
line on and falls smoothly to its own line between them (`on_the_map`). The plant
is established on the map's control line, right of every machine's true line, so
no continuing state starts on the unstable branch. A controller no longer knows
which way the error runs.

---


### Scenario weights (charter J4)

`normal` 0.7855, `slow_approach` 0.1645, `fast_approach` 0.05: shares of operating time for the headline. They were 0.7, 0.1 and 0.05 with `load_swings` at 0.15; the cut (2026-11-24) gave its weight 57 % to normal and 43 % to slow approach. No source says how often each
window occurs (`REALITY.md`), so each is ours, the normal day in the family
range 0.5 to 0.9 and the rest split among the upsets; the family sweep (B7)
draws them.

### The stream (docs/proposals/long-strata.md, S1)

As a continuing plant (`target_gym.stream`) the normal day lasts 24 h on average
and each upset regime a shift, 8 h. No regime brings events of its own
(`events_per_h` 0): its demand moves are its 20 s blocks, and when the six blocks
have run the schedule renews (`renew_schedule`), five fresh levels drawn in the
scenario's range from the level it holds, so the demand keeps moving at the
scenario's own rate. The schedule carries the ramp it was drawn with
(`demand_ramp`), so a ramp in progress at a switch keeps its rate. The surge
counter reads the schedule's clock, which a renewal moves back with it, and the
valve's dead time counts substeps since each command, so no clock in the plant
grows without bound. `start_event`
moves the demand now, for a stream given event rates. The normal day is sourced: abnormal situations arise almost daily in large
process plants (`REALITY.md` [ST1]). That an upset regime lasts a shift is
ours; shifts run 8 to 12 h ([ST2], [ST3]). The regimes bring no event; the demand
ranges are ours, searched again on 2026-11-11 without a source (`REALITY.md`). In a window nothing changes: the schedule never runs out
inside it, its clock is the window's, and a scored window is bit-identical.

The surge record (`surge_times`, `surges`) is the plant's history, which the
policy writes: a trip's restart keeps it as a record (`RECORDS`), apart from the
outside world (`OUTSIDE_WORLD`), which depends on the seed and the time only.

<!-- BEGIN GENERATED FACTS -->

<!-- Written by scripts/generate_physics_facts.py. Do not edit by hand:
     `make ci-docs` fails if this block does not match the code. Prose
     about *why* these numbers are what they are belongs outside it. -->

### Facts, generated from the code

| environment | steps | step (s) | episode | action | obs | float state |
| --- | --- | --- | --- | --- | --- | --- |
| `compressor_surge` | 1200 | 0.1 | 2 min | 2 in [-1, 1] | 8 | 95 |

`float state` counts the scalar and array float fields the state carries,
`time` excluded; the gap between it and `obs` is what the controller cannot
see. Episode lengths are the scored configuration's (`env.default_params`),
which is what the recorded baselines use.

<!-- END GENERATED FACTS -->

## Reward (version 2, retired in version 4)

`compute_reward = -(tracking + running + wear + failure)`, see
docs/reward-shaping.md. Tracking is the header-pressure error in kPa over
`e_floor`, squared. Running is the ideal compression power spent on recycled
gas, m_r dp / rho01, the avoidable part of the drive's consumption, charged in
full as a share of `c_hold`, in the contract's dimensionless form. It is not
priced, since a header-pressure deviation has no tariff that would put tracking in
the same currency. With a scalar `c_hold` under a moving schedule, blocks where
recycle is forced pay a running cost no controller can avoid.

| parameter | value | source |
| --- | --- | --- |
| `dp_error_max` | 20.68 kPa (derived) | the 28 kPa top level against the 7.32 kPa lowest pressure an untripped plant holds (`--section params`); `test_the_error_envelope_is_certified` checks it against random bang-bang on both actuators over 512 episodes; the version-1 envelope and the base of `failure_cost` |
| `precision_floor` | 0.0275 kPa (derived) | the header-pressure transmitter's reference accuracy, 0.055 % of calibrated span (read: Yokogawa EJA530E gauge transmitter, GS 01C31F01-01EN, p.1, capsule A at spans of 20 kPa or more, https://web-material3.yokogawa.com/GS01C31F01-01EN.pdf; Siemens SITRANS P320, catalog FI 01 09/2026, p.1/14, 1 bar cell at a turn-down of 5 or less, https://support.industry.siemens.com/cs/attachments/109765052/sitransp_p320_p420_fi01_en.pdf), times a 0 to 50 kPa calibrated span (ours). It covers linearity, hysteresis and repeatability together, and the Yokogawa sheet states it as a 3-sigma bound, so an error below it is one the instrument cannot tell from a smaller one. Neither sheet gives a finer measuring resolution; the one resolution found, the current output's quantisation (Endress+Hauser Cerabar PMP71B, TI01509P, p.24, https://bdih-download.endress.com/file/11181feb66c9cd03e4256402f1eff641/TI01509PEN_1025-00.pdf), is finer than the repeatability and is not used. The value scales with the span. Version 1's floor and the clamp on `e_floor`, so while the clamp binds it sets the version-2 scale |
| `floor_is_documented_minimum` | False | the plant is disturbed |

**The hold window.** `scripts/measure_hold.py` scores this plant's hold
over 3 seeds of 1200 steps. The first 150 steps are burn-in, three of the
plant's slowest cost-bearing time constants of about 5 s (the deviation's
correlation time, and the 4.93 s t63 of the header pressure after a speed
step, section 4), which leaves out the approach from the off-target reset.
In each setpoint block the hold starts 100 steps (10 s, ours) after the
change and runs to the next one, less the steps in which a controller
already moves toward the next level (`target_gym.eval.anticipations`). The
demand ramps inside a block stay in the hold, since they are the
disturbance the task holds against. The NMPC's hold scores 2165 steps and
the pair's 2250. The per-seed NMPC holds are 2.07e-4, 2.89e-4 and 1.03e-4
kPa, 2.0e-4 pooled, and the pair's 0.043, 0.048 and 0.083 kPa, 0.058 pooled.
Over the hold the NMPC spends a mean recycle power of 62.27 kW and the pair
66.1 kW (measured, `src/target_gym/data/hold_measurements.json`).
No test checks these figures against the recorded hold since version 4,
where `e_floor` became the header zone's half-width.

`rho_floor_tracking` is the oracle's best hold for tracking: the lowest per-seed
hold the reference controller demonstrated, divided by `e_floor` and
squared, as the tracking term squares an error. It is 1.40e-5 here because
the floor is clamped at the transmitter accuracy, 267 times the NMPC's
lowest hold. `failure_cost` is unchanged by the measurement, since
`e_floor` is.

---

## Conformance notes

- **Check 3** (write-only fields). Every field is read: `phi_min` by the
  trip, `N_ramp` by the dynamics and the observation, `block_clock` and both
  level arrays by the schedules, `demand_dev` by the demand.
- **Check 5** (regimes join smoothly). Replayed as the conformance test runs
  it, from the PRNGKey(0) reset at zero action, every one of 847 next states
  is finite, and the largest one-sided Jacobian jump is 0.214 against the
  limit of 0.5, from `x` to `dp` at x = 0.503, where the recycle valve's
  rate limit reaches its command inside the step (measured, `--section
  invariance`). No `KNOWN_SEAMS` entry is needed.
- **Check 7** (the plant does not accelerate without input). Stable inside
  its envelope and zero action never trips; late-to-early increment ratios
  over 600 zero-action steps are at most 1.13 (the deviation, a stationary
  process) against the limit of 8 (measured, `--section invariance`).
- **Check 8** (the actuator moves the tracked variable). Full travel low
  (70 %, recycle shut) trips the plant from the PRNGKey(0) reset at every
  demand level from 0.20 to 0.95, in 3 steps at 0.20 to 117 at 0.95, and
  never at full opening; over 20 drawn schedules it trips in every one, first
  between 14 and 153 steps (measured, `--section reach`;
  `test_full_travel_low_trips` asserts the trips and their order). Full
  travel high never trips (`--section reach`,
  `test_full_travel_high_never_trips`).
- **Seeds.** Each trip restarts from a fresh draw keyed on its step, even
  under a constant rollout key (section 5). A valve loop that rings
  against the valve's rate limits amplifies float32 rounding: the battery's
  valve travel for the anti-surge sets (3, 3) and (3, 0.3) differs between
  float32 and float64 runs (measured, `--section guard`). Code that rounds
  differently can then differ in single trajectories and trip counts while
  it agrees on statistics over many episodes. The guard's travel check keeps
  such a loop out of the pair (section 7). This page takes every closed-loop
  figure from the numbers script, whose heuristic policies (`policy` and
  `_act`) the env tests also run.
- **The shared floor check cannot fail here.** It compares the protocol's
  whole-episode MPC tracking, 60.4 (measured), which includes up to
  (8 / 0.0275)^2 = 84628 per step (derived) while settling after a setpoint
  move, with a reference of 1.40e-5.

## Readings

The observation reports the plant through its instruments, and the live setpoint
and the drive's own rate-limited reference `N_ramp` exactly
(`docs/proposals/measurement-noise.md`). `sensor_noise_scale = 0` gives the
noise-free task, rounding included.

| reading | sigma | step | instrument | status | source |
| --- | --- | --- | --- | --- | --- |
| `dp` | 9.17 Pa | none | Smart gauge pressure transmitter | Confirmed | [EJA530E](https://web-material3.yokogawa.com/GS01C31F01-01EN.pdf) |
| `m_c` | 0.021 kg/s | none | Annubar DP flow meter with fast DP transmitter | Provisional | [Rosemount 485](https://core.instrumart.com/assets/product-data-sheet-rosemount-dp-flow-meters-primary-elements-en-87598.pdf) |
| `demand_dev`, carries `m_d` | 8.4e-4 opening | none | Delivered-flow DP meter | Provisional | [Rosemount 485](https://core.instrumart.com/assets/product-data-sheet-rosemount-dp-flow-meters-primary-elements-en-87598.pdf) |
| `N` | 5.8e-5 of rated | 1e-4 of rated (1 rpm) | Speed probe with machinery tachometer module | Confirmed | [3500/50M](https://core.instrumart.com/assets/3500-50M-Datasheet.pdf) |
| `x` | 1.5e-3 | none | Recycle valve travel feedback in digital positioner | Ceiling | [DVC6200](https://www.emerson.com/is/content/emerson/en/final-control/flow-controls/documents/d103415x012.pdf) |

The delivered flow has no state field: `m_d` is computed from `dp` and the
opening. Noise on `dp` alone gives 0.03 % of flow, so the meter reads through
`demand_dev`. 8.4e-4 is 0.14 % of flow at the nominal opening of 0.6, and the
measured copy computes `m_d` from both, so that channel's scatter scales with
the flow.

Three figures are weak. `m_c` and `demand_dev` split the sheet's ±0.80 % of flow
into ±0.75 % and a remainder of 0.28 %, taken as 2 sigma. That split is ours, the
sheet calls the ±0.75 % the primary's best accuracy and not a bias, and turbulence
in the DP signal, which is real short-term scatter, is left out. `x` is a ceiling:
±0.3 % of output span is where the positioner puts the valve, not the scatter of
its travel reading.

`dp` is an upper bound: ±0.055 % of the 50 kPa span is a 3-sigma conformance figure
covering linearity, hysteresis and repeatability. `N` is accuracy treated as a
uniform count error, 1e-4 / √3, and this repository has no rated speed, so the
1 rpm step assumes the source's 10,000 rpm.

The expert reads these readings, and so does every tuner. The oracle plans and
acts on the true state, so it stays a full-state bound. `reward`, trips and the
score read the true state. `info["measured_reward"]` is the same cost on the
readings, with any trip taken from the true state, and a learner can train on
it.

`phi_min` has no instrument, so the surge trip stays true. The surge margin the
pair reads comes from `m_c` and `N`, so it carries their noise, and it reads the map,
so it also carries the episode's hidden offset.

**Timing and actuators.** A status per figure, for the owner to accept the ones
marked ours. The tracked readings the noise proposal left Provisional keep that
status in the table above.

| figure | value | status |
| --- | --- | --- |
| Recycle valve, full open | 2 s, dead time included | read, twice: Mirsky et al. p.23, Wilson and Sheldon Table 1 |
| Recycle valve, full close | 10 s | TUNED, read: the limit of Mirsky et al. p.23. Wilson and Sheldon ask for 3 s and note 10 s is also specified (section 6) |
| Recycle valve, dead time | 0.15 s (`valve_lag`) | read, the family range's lower end [C7]; D6 fixed |
| Drive rate | 3 %/s | TUNED, section 6 |
| `tau_N` | 1 s | **ours** |
| Control step | 0.1 s | **ours** |
| Sensor dead time and sampling | none | **ours.** No source gives one for these signals, so readings arrive within the step |

A plant resting exactly on target pays 0.11 per step in measured tracking cost,
`(9.17 Pa / 27.5 Pa)^2`.

## Written exception to check 2

The credibility check on a sourced real figure has nothing to read here. The owner
accepted a class exception on 2026-11-06: no published figure could be found or opened
after two searches with a re-fetch check. The plan in docs/proposals/industrial-fixes.md
says what was tried.

## Code comment notes

Longer reasons behind values and steps in the code, moved out of comments.

- **scenarios.py: evaluation cut.** The evaluation cut: a scenario stays only if removing it
  would hide a named behaviour or change which controller looks better. Load
  swings (demand 0.35 to 0.95, 5 s ramps, weight 0.15) showed no behaviour of
  their own: the reference priced them like 43 % slow approach and 57 % normal,
  so their weight goes to those two in that split.
- **scenarios.py: stream dwells.** The stream's mean dwells (docs/proposals/long-strata.md, S1; REALITY.md "Stream
  numbers"). A normal day lasts a day: a large process plant meets an abnormal
  situation almost daily [ST1]. An upset regime lasts a shift, 8 h (ours, set once
  without tuning; shifts run 8 to 12 h [ST2, ST3]). No regime brings events of its
  own: its demand moves are its 20 s blocks, which keep coming as the schedule
  renews (``env.renew_schedule``).

- **experts.py: stress battery.** The stress battery (ours): (setpoint before, setpoint after, opening
  before, opening after). Demand drops from 0.95 put the anti-surge loop to
  work from a shut valve; two setpoint-only moves at low demand; and the
  corner of the demand clip, 0.20, below the drawable levels on purpose. For
  ``DEFAULT_GAINS`` the clip corner comes closest to the surge line, the
  drops next and the setpoint-only moves least (measured, --section guard).
- **experts.py: guard travel.** Largest valve-command travel, in openings, a battery run may show over its
  last ``GUARD_TRAVEL_STEPS`` steps, 30 to 40 s after the move (ours: the
  level --section guard uses to say the valve has stopped ringing). A loop
  that passes the decay check can still ring once the valve's rate limits
  act, which the linearisation leaves out: the valve then ratchets open at
  up to 0.05 and shut at up to 0.01 per step in a limit cycle. There
  ``DEFAULT_GAINS`` travel under 1e-4 and the anti-surge set (3, 3) up to
  2.52 (measured, --section guard).
- **experts.py: guard minimum margin.** Smallest margin over the surge line the stress battery may reach (derived:
  the battery minimum of ``DEFAULT_GAINS``, 0.1133, less 0.015 (ours) and
  rounded down to 0.001, never below the override line 0.075;
  scripts/compressor_surge_numbers.py --section guard). The 0.015 leaves the
  tuner room to trade margin for tracking. Frozen with the physics: moving it
  re-opens the tuning.
- **experts.py: rate_lead.** Rate action's lead, in s: the control line moves right by this times the
  margin's rate of fall [C3, p. 2; C7]. No source gives a size; the recipe
  sets it to the anti-surge loop's own dead time, the time the valve takes
  to answer, so it opens as early as the loop is late (ours). Off here, so
  the fallback is the PI pair with its backup line: the term divides a
  margin change by the step, which amplifies rounding tenfold.
- **experts.py: kp_surge.** Recycle opening per unit of flow-coefficient margin (ours). Above the
  nominal gain below 1 that Mirsky et al. (2015) p.13 call typical, which
  relies on open-loop steps that are modelled here only as the override.
  At 3.0, after the battery's demand drops, the command swings faster
  than the valve closes and the valve ratchets against its closing limit
  in a limit cycle, which the guard's travel check refuses
  (``GUARD_MAX_TRAVEL``; measured, scripts/compressor_surge_numbers.py
  --section guard).

- **env_jax.py: trip handling.** A trip is part of the kernel: the step is charged the trip cost and
  the plant restarts at once (``restart_plant``), or is lost
  (``terminated``) with ``params.continuing = False``
  (``base.finish_step``). Scored on the proposal, against the live
  setpoint of the advanced clock: the step that enters a block is
  scored against its level, which the returned observation also shows.

- **env.py: score prices.** Meet the header pressure, right of the surge line, with as little
  recycle as possible and no counted surge [C3, pp. 1-2; C5]. In kJ of
  recycle energy, the cost the margin trades against [C3, p. 1; C1]. No
  price was found for the rest, so each is in kJ, ours:
  - zone_price: a second outside the header zone costs 1,000 kJ, about 16 s
    of the hold's recycle power, so failing the consumers never pays;
  - surge_price: each surge costs service life and efficiency [C3, p. 1],
    priced at 2,000 kJ;
  - the trip (the counted surges) is 15 min of lost service at the worst
    surviving step's cost per step.
- **env.py: machine stratum.** Which tenth of the line-shift range the machine comes from: -1 draws it over the
  whole range, as a user's or a training run's reset does; 0 to 9 draws it
  inside tenth k, from -max up. The evaluation protocol sets it from the
  seed (``CompressorSurge.params_for_seed``), so any ten consecutive seeds
  hold one machine per tenth and every evaluation has machines on both
  sides of the map.
- **env.py: line shift.** The machine's true surge line against the map the controller reads
  (``surge_flow_per_speed``): each episode's machine has its line a hidden
  fraction left or right of the map's, drawn uniformly within `line_shift_max` at the
  reset. Field and shop curves differ, the line drifts with the machine's
  condition [C1; C10], and invariant coordinates leave 2.6 to 7 % at low
  suction pressure [C14]. Ours, inside the 2.6 to 7 % range. The machine differs
  from its map only between its true line and the map's control line
  (``on_the_map``), so it must stay under ``reset_margin``.
- **env.py: reset margin.** Established operation (charter B5): the plant starts, and restarts
  after a trip, on a control line this far right of the surge line, in
  flow at speed, at the header setpoint (``established_point``). Ours, the
  family's low end: about 10 % [C6], 10 to 15 % [C1].
