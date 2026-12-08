# Wind turbine: model, sources, limits and deviations

Version 5, 2026-11-08: the charter's Amendment 3 applied to the version 4 rebuild. The
task represents the family of utility-scale, pitch-regulated, three-bladed upwind
turbines; the NREL 5 MW is the member it is built on. Tags such as [S1] point to
`REALITY.md`. Every number is cited, or marked ours with the family range it sits in.
Nothing is anchored on an earlier version of the task (rule 11).

2026-11-23, after the task review (owner's choices of that day): the rotor sees the
hub's turbulence through its spatial filter, the converter holds electrical power at
the set point, the anemometer reads the hub's point wind (as the rotor sees it, since
2026-11-29), rotor speed stays free up to
the trip, the tower's fatigue is the rainflow count of its base moment, the design rates
are measured again on the plant as rebuilt, and the expert's gains are fitted with the
wake frozen.

## 1. The job

Above rated wind, pitch holds rated speed and torque holds rated power, within the
pitch, torque and speed limits, while the tower is damped (REALITY.md sec. 6, [S1 Sec.
7], [S5]). The named property is tower motion: thrust swings the tower, and pitching to
hold speed changes the thrust. Version 5 prices that trade: lost production against
the tower's fatigue and the pitch system's wear, all in dollars.

### Task: `wind_turbine`

Run a 5 MW wind turbine above rated wind with blade pitch and generator
torque: deliver the power the wind makes available, up to the rating, while
sparing the tower and the pitch system. Pitching to hold speed changes the
thrust, which swings the tower. The policy reads rotor speed, pitch, torque,
power, the current rating, the nacelle's fore-aft acceleration and the nacelle
wind speed, and the level of the overspeed supervisor. Each step is charged, in
dollars, the production lost against the available power, the tower's fatigue
damage and the pitch travel. Overspeed at 1.20 times rated speed trips the
turbine, which is charged as a restart and stays down for the rest of the window.
From about 1.10 times rated the control system's supervisor takes the pitch
toward feather, smoothly, so that no controller reaches the trip.

| obs | meaning |
|---|---|
| 0 | rotor speed (rpm) |
| 1 | blade pitch (deg) |
| 2 | generator torque, percent of its maximum |
| 3 | electrical power (MW) |
| 4 | the current rating's power (MW) |
| 5 | nacelle fore-aft acceleration (m/s^2) |
| 6 | nacelle anemometer wind speed (m/s) |
| 7 | the overspeed supervisor's level s, 0 to 1 |

## 2. Model

A rigid drivetrain on the tower's first fore-aft mode, both driven by the rotor in the
wind it sees, the free wind less the tower top's velocity:

    J dw/dt   = tau_aero - N tau_gen
    m x''     = F_thrust - c x' - k x
    v_rel     = v - x'
    v_eff     = v_rel - (w_i - w_qs)
    tau_aero  = 0.5 rho A v_eff^3 Cp(lambda, beta) / w,   lambda = w R / v_eff
    F_thrust  = 0.5 rho A v_eff^2 Ct(lambda, beta)
    dw_i/dt   = (w_qs - w_i) / tau1,   w_qs = a v_rel,   a from Ct by momentum theory
    tau1      = 1.1 / (1 - 1.3 min(a, 0.5)) R / v_rel                     (Oye, [S22])
    P_elec    = eta N tau_gen w
    v         = V + SF[u] + gust,   u the hub's turbulence about the mean V
    SF(s)     = (sqrt2 + b s) / ((sqrt2 + b sqrt(a) s)(1 + b s / sqrt(a))),  b = 1.3 R / V,  a = 0.55   ([S24])

**Dynamic inflow** (owner, 2026-11-08). The tables hold equilibrium induction, so
the rotor-average induced velocity w_i (the state's `w_induced`) is a state that lags its quasi-steady value
`w_qs` by Oye's tau1, as OpenFAST's DBEMT writes it [S22]. The tables are read at the
wind that gives the rotor plane its lagging inflow, so a wind or pitch step changes
the loads at once and then relaxes as the wake catches up. `a` comes from Ct by
momentum theory up to Ct 0.96 and by Buhl's correction above it, which joins it in
value and slope [S22]. One lumped lag: Oye's second filter tau2 and its radial split
are not modelled. tau1 is 9 s at rated wind (11.4 m/s) and 3 s at 25 m/s (ours from
the formula, family range 3 to 11 s over 11 to 25 m/s for a = 0.1 to 0.33).

The structure is S16's Eq. (1) without the blade's flap mode, with thrust from ROSCO's
Ct table [S18] and torque from its Cp table [S18] read bilinearly and held at their
edges up to 30 deg; past it, to 90 deg, Cp carries on along each row's slope over
its last 5 deg and Ct falls linearly to 0 (ours, D3), so a feathered rotor brakes.
`k = m (2 pi f)^2` places the mode at S1's frequency; `c = 2 zeta sqrt(k m)`.
The relative wind is what gives the tower its aerodynamic damping and couples pitch
to tower motion. Pitch and torque move toward their commands at their rate limits
and stop on them (S1's pitch actuator was set at 30 Hz "to be negligible" [S1 Sec. 7.4];
CART's torque loop is 500 rad/s [S3]). Integration: RK4, four sub-steps per 0.25 s step.
With two, the tower mode's phase error (omega h = 0.25) put the fatigue count 0.14 %
over LSODA's at 1e-10 on `tests/test_reference_solve.py`'s square wave, past its
0.1 %; with four it is 0.005 % over (2026-11-29).

Wind at the hub: an Ornstein-Uhlenbeck deviation about the episode's mean with IEC's
sigma1 = Iref (0.75 V + 5.6) [S13] and the Kaimal integral time scale L_u / V, L_u =
8.1 x 42 m [S13, S19] (23 s at 15 m/s; an OU process and the Kaimal spectrum share
their value at zero frequency, 4 sigma^2 T). A scenario may add one extreme operating
gust, with IEC's magnitude and shape over 10.5 s [S13], or a 10 % curtailment, each at a
time the seed draws.

**The wind the rotor sees** (owner, 2026-11-23). A 126 m rotor averages the turbulence
over its disc: the hub's deviation passes through the rotor's spatial filter SF [S24 Eq.
5.7], kept as two exact first-order lags (`v_lag_fast`, `v_lag_slow`; 2.4 s and 6.1 s at
18 m/s, blended 0.22 to 0.78). Its gain is 1 at rest, 0.52 at 0.05 Hz and 0.11 at the
tower's 0.324 Hz at 18 m/s, so the rotor's wind changes by 0.07 m/s a step where the
hub's changes by 0.43. The extreme operating gust is one coherent rise over the whole
disc and is not filtered. The reset draws the two lags from the law a long run leaves
them in, given the hub's turbulence (`established_lags`). `rotor_averaging = 0` gives
the rotor the hub's wind. Before this the hub's point wind acted on the whole rotor:
S1's controller then held speed to 2.8 to 4.8 % of rated and reached the trip in every
above-rated scenario, against 1.7 to 3.7 % and maxima of +7 to +16 % published [S25,
S26]; with the filter it holds 1.5 to 2.3 % and peaks at +7 to +10 % (+17 % in the
extreme gust).

Cost (rule 7): the tower adds two states and a second table lookup per evaluation,
and no sub-stepping of its own: 0.25 s is 12 steps per tower period, and RK4 at a
0.0625 s sub-step has omega h = 0.13 on the mode. Measured with `benchmark_speed`'s
`benchmark_env` (batch 256, CPU, 400 steps, best of 3, on a loaded machine), the
step runs at 0.052 of `cstr`'s rate against 0.057 for version 3, about 1.1 times the
old cost. Four sub-steps instead of two cost 10 % more a step: 0.105 of `cstr`'s
rate against 0.117 (bob, 8 cores, 2026-11-29). The planner's model integrates as the
plant does, and there it costs 1.85 times as much a solver iteration. The reset's balancing pitch is two short scans (0.1 deg, then 0.01 deg),
since every step's restart branch runs it; a single 0.01 deg scan made the step 8
times slower.

## 3. Numbers

| Name | Value | Source |
|---|---|---|
| `R`, `rho` | 63 m, 1.225 kg/m^3 | [S1 Table 1-1] |
| `J_rotor` | 38,759,228 kg m^2 | [S16 App. B] gives 38,759,227 |
| `J_gen`, `N_gear`, `eta_gen` | 534.116 kg m^2, 97, 0.944 | [S1 Table 5-1, p. 19] |
| `P_rated`, `v_rated`, `omega_rated_rpm`, `v_cut_out` | 5 MW, 11.4 m/s, 12.1 rpm, 25 m/s | [S1 Table 1-1] |
| `tower_frequency_hz` | 0.3240 Hz | [S1 Table 9-1], FAST |
| `tower_modal_mass` | 436,865 kg | [S16] rule, 110,000 + 240,000 + 0.25 x 347,460 kg [S1 Table 1-1] |
| `tower_damping_ratio` | 0.01 | [S1 Sec. 6] |
| `tower_height` | 87.6 m | [S1 Table 6-2] |
| Cp, Ct tables | 26 x 31 nodes, 0 to 30 deg | [S18] |
| Cp, Ct past 30 deg | to 90 deg | ours: every family table stops at 30 deg [S18 family] |
| `pitch_min`, `pitch_max` | 0, 90 deg | [S1 p. 26] |
| `pitch_rate_max` | 8 deg/s | [S1 Table 7-2] |
| `torque_max`, `torque_rate_max` | 47,402.91 N m, 15,000 N m/s | [S1 Table 7-2] |
| `v_mean_range` | 13 to 25 m/s | [S2 Table 2], the above-rated load cases |
| `turbulence_iref` | 0.14 | IEC class B [S13], a member of the family (class A, 0.16, is a scenario) |
| `turbulence_lambda1`, `kaimal_factor` | 42 m, 8.1 | [S13], [S19] |
| `v_ref` | 50 m/s | ours, class I of 37.5 to 50 m/s [S13]; the branch it feeds never binds |
| `gust`, `gust_window` | 0; 60 to 580 s | [S13]: a 1-year event; the window is ours (any time a whole gust fits after a minute) |
| `derate_to`, `derate_window` | 1.0; 60 to 300 s | [S11 Fig. ES-8]; the 10 % size of the scenario is S11's AGC de-rate (p. xix); the window is ours |
| `v_mean_tau` | 0 (window); 6 h (stream) | ours: the mean wind's correlation time in a stream, and the time over which a switch moves the range's ends (owner, 2026-11-11); inside the 4.5 to 19.5 h that measured one-hour autocorrelations of 0.80 to 0.95 give (REALITY.md [ST3]); 0 holds the window's draw |
| `derate_hold` | 1e9 s (window); 8 h (stream, curtailment) | ours: how long a curtailment holds before the rating returns, the shift its regime lasts; no source; a window never reaches it |
| `overspeed_factor` | 1.20 | [S17], "approximately 20 %" |
| `supervisor_speed` | 1.10 | [S29]: the control system takes the turbine out of operation past the highest permissible operating speed, "for instance 10% above the nominal value", before the safety system acts |
| `supervisor_width` | 0.005 | ours: eps, as a fraction of rated speed; s is 5e-5 at 1.05 times rated at zero acceleration and over 0.9999 at 1.15 |
| `supervisor_sensitivity` | 25.52e6 W/rad | [S1 Table 7-2, pp. 22-25]: S1's dP/dtheta at fine pitch, 2 I w0 zeta wn / (N KP(0)), the least along Region 3 |
| `rating` | 1.0 | [S1 Sec. 7], [S9 Ex. 29] |
| `delta_t` | 0.25 s | ours, family range 80 Hz [S1] to 100 Hz [S3] for controllers; 12 steps per tower period |
| `max_steps_in_episode` | 2400 | 10 min: a SCADA interval [S7], a load case [S2] |
| `reward_version` | 4 | the v5 score in dollars |
| `energy_price` | 39 $/MWh | [S27 slide 62], NREL's land-based LCOE for 2022; inside wind's 2023 market value, 13 to 60 $/MWh across regions (REALITY.md [S27]) (owner, 2026-11-30) |
| `capex_per_kw` | 1750 $/kW | [S27 slide 60] |
| `turbine_share` | 969/1750 = 0.5537 | [S27 slide 60] |
| `tower_share` | 245/969 = 0.2528 | [S27 slide 60]: the tower costs $1,225,000 |
| `pitch_share` | 12/969 = 0.01238 | [S27 slide 60]: the pitch system costs $60,000 |
| `design_life_years` | 20 | [S20]; [S25]'s DEL basis |
| `dynamic_inflow` | 1 | 1 the lag on, 0 the quasi-steady tables |
| `oye_k1`, `oye_k2` | 1.1, 1.3 | [S22], Oye's tau1 |
| `rotor_decay`, `rotor_filter_a` | 1.3, 0.55 | [S24 Eq. 5.7]: the decay factor over the disc and the filter's constant |
| `rotor_averaging` | 1 | 1 the spatial filter on, 0 the hub's wind over the whole rotor |
| `fatigue_exponent` | 4 | cited: the average slope of the two regimes, 3 and 5, of the DNV-RP-C203 type E curve (Eurocode 3 detail category 80) for welded tower joints, FLOAT's default [S23, sec. 3.5.1, 3.7.1]. The bilinear curve itself can't be used: the DEL is on the tower-top deflection's base moment, not on stress, so there is no stress level to place its knee at 1e7 cycles |
| `tower_damage_design` | 43,334 (MN m)^4 per step | [S25 Fig. 13]: a DEL of 86 MN m over 2e6 cycles at slope 4 in 20 years, 2e6 x 86^4 over the 20 years' steps (owner, 2026-11-29, "Published load, source all") |
| `pitch_travel_design` | 0.19 deg per step | [S25 Figs. 13 and 14]: the top of ROSCO's accumulated travel, 0.41 to 0.77 deg/s, read off the figures; no design travel is published (owner, 2026-11-30) |
| `restart_steps` | 28800 | 2 h: an overspeed trip waits for a manual reset [S21]; inside a fleet's 1.3 to 2.5 h mean downtime per event [S28 Table 1] |
| `reset_callout` | 1000 $ | ours: no figure found; accepted unsourced (owner, 2026-11-30) |
| `failure_cost` | 0.04826 $ per step | rated production at `energy_price`, 0.01354, plus `reset_callout` over `restart_steps`, 0.03472, derived from the same constants in `env.py` |
| `e_floor`, `precision_floor` | 1680 W, 1700 W | not read by the score |
| sensor sigmas | 5.2e-4 rad/s, 0.2 deg, 90 N m, 1 kW | ours, the Odgaard benchmark's inputs (not in REALITY.md) |
| anemometer sigma | 0.36 m/s | [S6] |

Design rates: priced on published figures since 2026-11-30 (owner, 2026-11-29,
"Published load, source all", and the brackets' picks of 2026-11-30). The tower's is a
20-year load [S25 Fig. 13]: a DEL of 86 MN m over 2e6 cycles at slope 4, 2e6 x 86^4
(MN m)^4 over the 20 years' 0.25 s steps, 43,334 a step. The pitch system's is the top
of ROSCO's accumulated travel on the same turbine, 0.19 deg a step [S25 Figs. 13 and
14]; no design travel is published, and the bracket's bottom, 0.10, would double the
pitch's price. 20 years at each rate cost the tower and the pitch system exactly.

S1's own duty on this plant, the design rates until then: running S1's baseline
controller (`experts.nrel_baseline_step` with Kp 0.01882681, Ki 0.008068634, theta_K
6.302336) through `compute_next_state` for 2400 steps on seeds 100 to 107 and averaging
`damage` and `pitch_travel` gives 1041 (MN m)^4 and 0.06644 deg a step
(`test_wind_turbine_reality.py` pins the recipe). What these are worth:
- The damage rate is an 8-seed mean of a fourth power: seeds run from 545 to 2,138. On
  seed 101 S1's region switch falls the other way on an x86 server than on the ARM
  machine the rate was measured on, one swing of about 40 MN m is counted or not, and
  the mean is 965 there.
- As a 20-year, 2e6-cycle load S1's rate is 34 MN m, under the published 86 (D4), so on
  the published load S1 uses up 2.4 % of its tower and 35 % of its pitch system in 20
  years of normal running.
- Repriced on scoring seeds 200 to 202 (2026-11-30), S1's weighted cost is 52 %
  lost production, 35 % tower and 13 % pitch. On its own damage as the price the tower
  was about nine tenths.

## 4. Limits (rule 14) and zones (rule 22)

| Limit | Kind | Model | Source |
|---|---|---|---|
| Overspeed, 1.20 x rated | Trip (safety system) | feather at 8 deg/s whatever the agent sends; down for the restart, `restart_steps` (2 h), priced once at `restart_steps` x `failure_cost` = $1,390; the steps down cost nothing more, and a window holds at most one trip | [S4], [S17], [S21], [S28] |
| Overspeed, from about 1.10 x rated | Protected (supervisor) | the commands blended toward feather and the set point's torque by s = sigmoid(h / eps), h on the speed and the acceleration (`env.supervisor_level`); no price of its own: it costs the production and pitch travel it takes | [S29] |
| Pitch, torque and their rates | Protected (actuator) | saturation, no cost | [S1 Table 7-2] |
| Electrical power above the set point (the rating, or a curtailment's level) | Protected (converter) | the converter loads the rotor with no more torque than delivers the set point at the speed it is at, whatever torque is asked; no cost (owner, 2026-11-23) | [S1 Sec. 7.2, Table 7-2] |
| Rated power | regulated set point | shortfall against what the wind makes available is lost production | [S1 p. 19] |
| Tower fatigue | cost | DEL priced at the tower's cost share | [S5 Sect. 1], [S20] |
| Pitch wear | cost | travel priced at the pitch system's cost share | [S20] |
| Low rotor speed, cut-out, grid frequency, ramp rates | not modelled | no source makes them trips here | REALITY.md sec. 3 |

Zones: the task has no quality or comfort zone. Its one controlled variable with a hard
edge is rotor speed, and its cheap side is high: speed held up keeps the rotor's energy
for lulls and costs no production, while the overspeed trip at 1.20 x rated is the
expensive edge. Since 2026-12-02 the supervisor holds the rotor off that edge, and the
band a controller can use ends where it starts acting, about 1.10 x rated less the
rotor's run-on (`env.supervisor_margin`): past it the supervisor feathers and the
production it sheds is charged as lost. The reference's speed setpoint under rule 22 is therefore at most
1.20 x rated less 2 sigma of the speed. S1's controller holds sigma at 3.1 to 6.2 % of
rated over the six scenarios (seeds 100 to 103), so the edge less 2 sigma is 1.08 to
1.14 x rated, above S1's rated setpoint: the recipe's rated setpoint already sits inside.

## 5. Observation, scenarios and score

Observation (rule 16): `[omega_rpm, pitch_deg, torque_pct, P_MW, rating_P_MW, a_fa,
v_nacelle, supervisor]`: S1's controller readings, the current rating's power [S9 Ex. 29], the
nacelle accelerometer [S3, S5] (noise not found, none) and the nacelle anemometer [S6].
The anemometer stands on the nacelle behind the hub [S6, PDF page 3], so it reads the
hub's point wind (`v_hub`: the mean, the hub's own turbulence and any gust), not the wind
the rotor averages over its disc (owner, 2026-11-23). A controller that wants the rotor's
wind has to infer it. Since 2026-11-29 (owner: no preview) the anemometer reads that
wind as the rotor sees it. It stands a few metres behind the rotor, so it sees the
rotor's wind within a fraction of a second; no source gives the distance, and at 0.25 s
steps the transport is not modelled. The spatial filter [S24] is a magnitude model of
the rotor-effective wind: its phase is that of a causal rational fit, not a delay the
rotor has, and it makes the rotor's wind trail the hub's turbulence by up to the
filter's group delay (5.3 s at 18 m/s). So the hub's turbulence as drawn leads the
rotor's wind (1.5 to 2.75 s at the cross-correlation's peak), and no single delay of it
lines up at every frequency (a 5.3 s delay trailed by 2.25 s). The anemometer therefore
reads the rotor's own turbulence plus the part of a point's turbulence the disc averages
away: a second, independent draw of the hub's process less what the rotor's filter
makes of it (`v_point`). The reading lines up with the rotor's wind at every frequency,
its coherence with it is the filter's |F|^2, and its spread is a point's, sigma
sqrt(int S (|F|^2 + |1 - F|^2) / int S), 1 % under the hub's sigma at every mean
wind; the part the disc averages away is 0.45 sigma (1.2 m/s at 18 m/s).
No other sensor delays (not found). A curtailment shows in channel 4 when it starts: advance notice
of a TSO set point is not sourced.

The supervisor's level s is the control system's own signal, read exactly: a
controller can tell when its commands are being taken over (target-mdp.md, A2).

Episode (rule 17): a 10 min window of established operation; the reset balances the
rotor at rated speed delivering the rating with the tower at its static deflection, in
whatever wind the reset draws: the rotor's wind reaches 36 m/s on 8,192 normal resets,
where the balancing pitch is past 30 deg on the carried tables (D3). Until 2026-12-02
the balance scanned only to 30 deg, so 7 of those 8,192 resets started at fine pitch
in a rotor wind over 32.5 m/s and tripped at once.

Scenarios (rule 20), `scenarios.py`, each with its source:

| Scenario | Overrides | Source |
|---|---|---|
| `normal` | none | REALITY.md sec. 5, [S1 Sec. 7], [S2 Table 2], [S13] |
| `gusty_class_a` | `turbulence_iref` 0.16 | [S13] |
| `extreme_gust` | `gust` 1, timed by the seed | [S13] |
| `near_rated` | `v_mean_range` 11.4 to 14 m/s | [S1 Table 1-1], [S2 Sects. 5.2, 5.3] |
| `near_cut_out` | `v_mean_range` 21 to 25 m/s | [S1 Table 1-1], [S2 Table 2] |
| `curtailment` | `derate_to` 0.9, timed by the seed | [S10 Art. 13(6)], [S11 Fig. ES-8, p. xix], [S9 Ex. 29] |

Score (rule 15), dollars per step, each term >= 0:
- `lost`: MWh short of the available power, min(rating, the wind's power at the
  table's peak Cp), at `energy_price`. Nothing is charged above the set point, and
  nothing is delivered there: the converter holds it (section 4). The wind's own lulls
  cost nothing a controller could save.
- `tower`: the tower's cost (245 $/kW x 5000 kW = $1,225,000 [S27]) times
  the step's damage over the design damage of 20 years. Damage is the rainflow count of
  the tower-base moment, `k x H` (owner, 2026-11-23; ASTM E1049's three-point rule):
  (range / 1 MN m)^4 a cycle, half that a half cycle. Each step is charged the increase
  of the record's count so far, with its open ranges as half cycles and the moment now
  as its last point (`env.rainflow_step`). That count never falls, so no step is
  charged less than 0, and the charges add up to the ASTM count of the whole record
  whenever it is read, with no window clock.
- `pitch`: the pitch system's cost (12 $/kW x 5000 kW = $60,000 [S27]) times the
  step's travel over the design travel of 20 years.
- `failure`: a trip, $1,390: 2 h of rated production at 39 $/MWh and the $1,000 callout.

At the prices of 2026-11-23, the expert at sensor noise 1 on seeds 100 to 109, per 10 min as scenario means: lost
$0.09 to $0.24, tower $3.0 to $6.3, pitch $0.14 to $0.21, and no trip in the 60 windows
(none in 180 on seeds 100 to 129). The extreme gust's window alone costs $205 of tower.
So the tower is the largest cost in every scenario, about nine tenths of it, by the
choice of its price (section 3). The floor of the score, in closed form: 0, at the
available power with the tower still and the pitch still; the measured reward adds the
meter's scatter on `lost`, at most E|N(0, 1 kW)| = 798 W, $3.3e-6 per step.

Before the rebuild of 2026-11-23 (the point wind, no electrical limit, the half-cycle
count and gains fitted on the steady table) the expert cost, on the same seeds, lost
$0.29 to $0.61, tower $3.6 to $11.1 and pitch $0.20 to $0.24, and tripped in 6 of the
60 windows.

## 6. Behaviour tests (charter step 3, Amendment 3)

`tests/energy/wind_turbine/test_wind_turbine_reality.py`. Tests 2, 4, 5 and 8 were
restated as family ranges or properties, written in the test before the rerun.

| Test | Result | Measured |
|---|---|---|
| 1 Rated torque | pass | |
| 2 Peak Cp in 0.45 to 0.49, at a TSR of 7 to 10.5 (five rotors) | pass | 0.466 at 7.5 |
| 3 Region 3 hold, published gains | pass | |
| 4 Wind-step peak time in 5.5 to 22 s (bandwidths 0.2 to 0.6 rad/s) | fail | 2.25 s with dynamic inflow (2.5 s without); overshoot passes |
| 5 Sensitivity to pitch grows along Region 3, at least doubling | pass | |
| 5b The wake-frozen sensitivity lies on S1's published line within 25 % | pass | 3 to 19 % |
| 6 Actuator saturations | pass | |
| 7 Tower mode 0.324 Hz | pass | 0.323 Hz |
| 8 A tower-velocity loop takes power out of the tower band, more with gain, half at 10 % | pass | |
| 9 Turbulence grows with wind | pass | |
| 10 EOG amplitude and duration | pass | |
| 11 Overspeed feathers and the rotor slows | pass | |
| 12 De-rate to 0.9 | pass | |

Test 4 still fails with dynamic inflow (owner, 2026-11-08): the speed peak comes at
2.25 s, against 2.5 s without it. Oye's lag makes the first response to a wind step
sharper, the loads overshooting before the wake catches up, so it cannot slow the
peak. What sets 2.25 s is S1's gains on this rigid drivetrain; the published
bandwidths that give 7.3 to 22 s assume a flexible drivetrain and the blade modes
(D2). A finding, kept failing.

The job tests (`test_wind_turbine_job.py`) cover the trip, the dollar score's terms, the
rainflow count on a sine, the converter's limit, the curtailment's timing, the
observation, the episode and the scenario suite. `test_wind_turbine_wind.py` covers the
rotor's spatial filter and `test_wind_turbine_fatigue.py` the rainflow count, against an
ASTM count written from the standard.

## 7. Deviations still in the model

- D1. Dynamic inflow is one lumped Oye lag (tau1 only, no radial split). The oracle's
  planner carries the same lag as its sixth state (`oracle.velocity`), and the expert's
  gain recipe reads the sensitivity with the wake frozen, as the speed loop meets it
  (`scripts/wind_turbine_gains.py`, since 2026-11-23; before, it fitted the steady table
  and stored gains 2.5 times S1's at 12 m/s). On this plant that sensitivity is within
  3 to 19 % of S1's published line (behaviour test 5b).
- D2. One tower mode: no side-side, second fore-aft, drivetrain or blade modes, no 1p or
  3p loading. So blade-root loads are not priced, and S5's trade of 2.1 % tower DEL for
  1.26 % blade DEL is only half in the score; pitch wear stands in for the rest.
- D3. Past 30 deg the tables are extrapolated (ours), so a feathered rotor brakes to a
  stop rather than idling. The reset's balance in winds over about 32.5 m/s, and the
  supervisor's feather, read them there.
- D4. One wind for the whole rotor: the hub's turbulence (an OU spectrum) through the
  spatial filter [S24], with its printed constants and nothing fitted (owner,
  2026-11-23). No rotational sampling, shear or tower shadow, so no 1p or 3p loading
  (D2). Effect on the score: the tower's load is under the published one, about 30 to
  45 MN m as a 20-year, 2e6-cycle, m = 4 figure against 70 to 125 MN m [S25, class A],
  and it is slow thrust swings, as on the M5000, where suppressing the tower's first
  mode took 2.1 % off the tower-bottom load [S5]. The tower is priced on
  the published load, 86 MN m (owner, 2026-11-29, "Published load, source all"; until
  then on the reference's own damage, 1041 (MN m)^4 a step, as chosen on 2026-11-23).
  So a real tower's life is what the score spends, and this plant's lighter loads make
  the tower a third of the reference's cost, not nine tenths (section 3).
- D5. The rainflow count keeps 16 open turning points. A 17th closes the innermost
  pair as a cycle: after a ring-down at the tower's 5 to 8 % damping that pair's range
  is under a tenth of the outer one, a ten-thousandth of its damage. A trip's restart
  starts a new record: the ranges then open are dropped. Before 2026-11-23 the plant
  counted each range between neighbouring turning points as a half cycle, which missed
  slow swings under ripples 3 to 9 times on the filtered wind.
- D6. The overspeed level is S17's general figure; the restart time and the callout are
  ours.
- D7. Cut-out at 25 m/s is not modelled.
- D8. The sensor sigmas other than the anemometer's are not in REALITY.md.
- D9. No sensor delays (not found).
- D13. The supervisor (owner, 2026-12-02, to make the task certifiable): the speed is
  [S29]'s; the blend, its width and the run-on terms are ours. A supervisor on speed alone
  at 1.10 lets a controller that drives the pitch to fine at 25 m/s reach 1.29 x rated:
  the rotor runs on while the pitch, rate-limited, takes its acceleration back. So h is
  the speed the rotor runs on to, past 1.10 x rated, the larger (smoothly) of two
  bounds, each of which alone let an adversary trip: speed plus a^2 / (2 alpha), with
  alpha the slowest braking the pitch gives at its rate (S1's sensitivity at fine
  pitch), which holds a gust rising while the pitch turns but misses that at a
  tip-speed ratio near 4 a turn toward feather first raises Cp (a rotor slowed by
  feathering and then sent to fine pitch at 20 to 25 m/s reached 1.21 to 1.37 x rated
  on it); and 4 s of the rotor's own torque balance under the feather (`env.run_on`),
  which reads that rise, in a wind rising as fast as the design gust can: the
  extreme operating gust of the turbine's class at the mean wind [S13], its rise
  envelope from any point of it (`env.gust_rise`, 8.7 m/s within 2.75 s at 21 m/s,
  class A). With the wind held instead, a rotor slowed and pitched fine as the gust
  began to rise ran on to 1.21 to 1.30 x rated. With both, no run of the adversarial
  grid trips (3,300 runs: fine pitch, a grid loss, random switching among the extremes,
  every mean wind, the class A turbulence pinned at +4 sigma, the gust at any time);
  the highest speed is 1.19 x rated. The supervisor costs the expert nothing: on
  2,048 windows a scenario its cost falls 1 % (normal), 4 % (gusty) and 35 %
  (extreme gust) against the plant without it, since an early, gentle feather swings
  the tower less than the late one the expert makes alone. Two other designs were
  dropped: a latch that holds s for 2 s or more (the expert's PI winds up while the
  plant ignores it: its extreme-gust cost rose twentyfold), and a speed of 1.08 (no
  run above 1.145, but it takes over half of the gusty windows).
  The supervisor reads the rotor in the free wind: its acceleration and its run-on
  hold the tower top still (owner, 2026-12-04). A turbine's controllers act on a speed
  with the structure's motion filtered out of it: S1 and ROSCO low-pass the generator
  speed at a quarter of the blade's first edgewise mode [S1 Sec. 7.1; S2 Sect. 2.1].
  Read through the tower top's velocity, the supervisor closed a loop through the
  tower: with the pitch held (doing nothing, normal, seed 209) it swept the pitch
  between 12 and 22 deg at the tower's 0.324 Hz mode and swung the base moment by
  +-300 MN m, 11.7 $ a step of fatigue. In the free wind that window costs 3e-6 $ a
  step of fatigue, no adversarial run trips (35,640, the highest speed 1.18 x rated),
  and the expert's cost falls 1.1 % (normal), 4.8 % (gusty) and 40 % (extreme gust)
  against the plant without the supervisor. With the pitch held the supervisor is
  still the only feedback on the rotor, so doing nothing stays sensitive to float
  rounding: it is checked to 1e-3 on the record's own stack only (owner, 2026-12-04). Real supervisors shut the turbine down there
  (a fault stop, [S29]); this one hands control back once the speed is down, which a
  window of established operation needs, and which ROSCO's and DTU's graded pitch
  actions also do [S29]. It acts on the true speed, as the safety system does.
- D12. Rotor speed is free up to the supervisor (owner, 2026-11-23; until 2026-12-02,
  up to the overspeed trip). The trip, at
  about 20 % over rated, is the only speed limit the sources give [S4, S17]. S1's
  operating range ends at rated speed [S1 Table 1-1] and published runs visit +7 to
  +16 % only as transients [S26]; what keeps a real rotor near rated (blade and
  drivetrain loads, tip-speed noise) is not modelled and no source prices it. So a
  controller may use the rotor as a flywheel, and the ceiling does. Effect on the room,
  one seed (`normal`, seed 100, on the filtered wind before the converter's limit was
  in the plant; S1's published controller costs 5.2e-5 a step there):

  | Ceiling's plan | cost a step | room | rotor speed, mean and range |
  |---|---|---|---|
  | no limit | 6.6e-6 | 7.8 | 1.10, 0.91 to 1.200 (power 5.43 MW on average) |
  | power held at the set point | 8.4e-6 | 6.2 | 1.08, 0.91 to 1.195, over 1.10 half the time |
  | power held, speed planned under 1.05 | 1.17e-5 | 4.4 | 0.99, 0.91 to 1.050 |

  Holding speed under 1.05 would raise the ceiling's cost 1.4 times. One seed, and
  the first two rows were not planned on the same margin to the trip: the first
  0.04 % inside the trip level, the second 0.57 % (at 0.04 % its plans tripped on
  replay). The third never nears it.
- D11. The converter's limit acts within the step: at a curtailment the generator
  torque falls 10 % in one step, past S1's 15 kN m/s, which is the limit on the
  controller's command (a converter's own loop is far faster: CART's is 500 rad/s
  [S3]). Before 2026-11-23 the plant had no electrical limit and the score charged
  nothing above the rating, so the ceiling ran the 5 MW turbine at 5.3 MW on average
  and 6.6 MW at its peak.
- D10. One violent tower half cycle (about 130 MN m under random bang-bang pitch)
  costs about $1.60 at the sourced prices ($94 at the price of 2026-11-23), against a
  step of trip downtime's $0.048. The owner restated the
  trip bound per episode on 2026-11-08 (`tests/test_failure_cost_bound.py`): an
  episode with a trip costs at least the $1,390 restart, more than the worst
  surviving 10 min, so tripping on purpose never pays. It passes.

**Cost (charter J6).** The lag adds one state. On bob, batch 256, 8 cores, in one
run of all 24 tasks: 0.31 M steps/s with it against 0.35 without (13 % slower),
and the median task runs 0.28 M steps/s, so the step is about the median's,
well inside 3 times it.

## 8. What the reference ladder's row needs

`scripts/reference_ladder.py`'s row (not edited here) needs: the dollar score
(`compute_reward_terms`: `lost`, `tower`, `pitch`, `failure`); the six scenarios from
`EnvSpec.scenarios`; bump tests that step the wind or the pitch (the rating is fixed
except in `curtailment`); speed setpoint at rated, inside the rule 22 back-off (section
4); the trip at 1.20 x rated; eight observation channels, 0 to 4 as before. Its cascade
rung can feed the accelerometer (channel 5) to collective pitch through a tower-velocity
loop of S5's form, which is what the score now pays for.

## 9. What the oracle needs

The oracle plans the env's own score: lost production against the available
power, the pitch travel and, for the ceiling, the tower's fatigue. The rainflow
count reads the turning points of the history, which a gradient planner can't plan
through, so the ceiling runs the count outside the solver on each plan
(`oracle.rainflow_rows`), which pairs up the record's turning points, and freezes the
pairs as rows: each pair's range is charged at its two ends, about the partner's
moment where the partner is past, and about the pair's midpoint where both ends are in
the plan (|a - b|^m <= 2^(m-1) (|a - c|^m + |b - c|^m), exact at the plan the rows were
counted on). It re-solves until the rows stop changing (online rainflow counting,
Loew and Bottasso, WES 7, 1605, 2022). The registry's receding slot doesn't plan the
tower. The converter's limit is not in the model: the plan pays for power above the set
point at ten times the energy price instead, so it stays under it. On the one seed
tried, a ceiling planned one sigma of the speed reading (0.04 %) inside the overspeed
level tripped on replay; the recorder's wider back-off, the widths file's 0.57 %, is
the remedy it already has for that. Since 2026-12-02 the limit is one row, the smooth
maximum of two: the speed under the trip less K11h's hold, and the supervisor's margin h
on the model's own acceleration (`env.supervisor_margin`) under the h at which its
level is 1e-3 (`oracle.SUPERVISOR_LEVEL`), about 1.06 x rated at rest. The row bounds
that margin term alone: the plant's level s is the smooth maximum of it and the gust
look-ahead (`env.run_on`), which the row leaves out. The model leaves the supervisor's
blend out, which moves a command s of the way to feather, so the model is the plant's
only while s is small. Run in closed loop on the plant (2026-12-08), normal turbulence
kept s under 4e-4 at 19 and 25 m/s; in the extreme operating gust the row held the
margin term under the level while the look-ahead took s to 1.6e-3 at 19 m/s and 0.015
at 25 m/s (Iref 0.14), 3.5e-3 and 0.11 at Iref 0.16. The hold is the trip's alone: on the supervisor's margin as well it put the
ceiling at 0.98 x rated on normal, and the first probe's MPC held the rotor under rated
and saved 50 % instead of 69 % (2026-12-03). The widths file still predates v5
(`measure_oracle_widths.py` marks the wind entry stale).

## Weights (charter J4)

Each scenario's real operating time, in hours a year (`scenarios.py`): normal
1800, near rated 1050, gusty class A 400, curtailment 260, near cut-out 130,
extreme gust 0.17 (one 10 min window a year, the gust being a one-year event
[S13]). The rest are ours, from a Rayleigh wind of mean 8.5 to 10 m/s, with the
family ranges in `scenarios.py`.

## The stream (docs/proposals/long-strata.md, S1)

As a continuing plant (`target_gym.stream`) a stream starts with neither of the
window's events, and the scenario's event starts through `start_event`:

- A normal day and a gusty day last a day on average; near rated and near
  cut-out a shift; none brings an event.
- The extreme gust's regime lasts its 10 min window and brings one gust a visit,
  so its 0.17 h a year make the one gust a year [S13]. The gust carries the
  size the mean wind gave it at its onset, so it runs its 10.5 s whatever the
  regime does meanwhile.
- A curtailment lasts a shift, brings one de-rate a visit, and carries its
  rating and its return (`derate_hold`, the shift) through a switch.
- The mean wind is no longer drawn once and held (E4): its score follows an
  Ornstein-Uhlenbeck process with a 6 h correlation time, and the mean wind is
  its quantile on the regime's `v_mean_range`, so in the long run it is uniform
  on the range, the law a window draws it from. A switch of regime keeps the
  score, and the range's ends (`v_mean_lo`, `v_mean_hi`) move to the new
  regime's as a first-order lag of the same 6 h (owner, 2026-11-11), so the
  mean wind does not jump. A linear lag keeps the long-run mean.
- Each event's clock counts from its own onset (`gust_c0`, `derate_c0`), so
  float32 keeps it exact however long the plant runs.

The gust's one a year is sourced [S13]. A curtailment's 8 h dwell and hold are
inside the 2 to 12 h curtailments last (`REALITY.md` [ST1]), near cut-out's 8 h
inside the 4 to 11.5 h of high-wind shutdowns ([ST2]), and the 6 h inside measured
autocorrelations ([ST3]). The normal, gusty and near-rated dwells are ours,
searched again on 2026-11-11 without a source. In a window nothing
changes: a scored window is bit-identical to what it was.

---

<!-- BEGIN GENERATED FACTS -->

<!-- Written by scripts/generate_physics_facts.py. Do not edit by hand:
     `make ci-docs` fails if this block does not match the code. Prose
     about *why* these numbers are what they are belongs outside it. -->

### Facts, generated from the code

| environment | steps | step (s) | episode | action | obs | float state |
| --- | --- | --- | --- | --- | --- | --- |
| `wind_turbine` | 2400 | 0.25 | 10 min | 2 in [-1, 1] | 8 | 52 |

`float state` counts the scalar and array float fields the state carries,
`time` excluded; the gap between it and `obs` is what the controller cannot
see. Episode lengths are the scored configuration's (`env.default_params`),
which is what the recorded baselines use.

<!-- END GENERATED FACTS -->
