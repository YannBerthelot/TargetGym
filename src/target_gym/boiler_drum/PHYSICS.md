# Boiler drum: model, sources, limits and deviations

Version 5, rebuilt on 2026-11-08 under charter Amendments 1 to 3. The plant
record is `REALITY.md`, and its cold review `COLD_REVIEW.md`. Source tags
[S1] to [S23] are REALITY.md's. Under Amendment 3 the task represents the drum
boiler family, not one unit: its numbers come from P16-G16 where S1 gives
them, and the rest are labelled "ours" with the family's range. Nothing here is compared with an earlier
version of the task (rule 11).

## Status: Extra, as solved (charter J5), 2026-11-24

The owner's decision: boiler_drum leaves the core pool as a solved task. It is
out of the headline (J4) and of the capability claims; its plant, expert,
oracle, scenarios and tests stay. In code it is `EnvSpec.extra` on the registry
entry, so `registry.benchmark_specs()` leaves it out, and its capability tags
are empty (`suite.CAPABILITIES`), as every Extra task's are. The reasons, all
measured in the review of 2026-11-23 (sections 5 and 7):

- **The reference pays nothing on a normal day.** The ladder's cascade rung
  costs zero on 64 of 64 `normal` and `low_load` seeds and never trips in any
  scenario.
- **The room is small in money.** 5.3 on `J`, beyond seed noise, and worth
  GBP 90 to 170 a year on this unit, under 1 % of one trip's GBP 19,203.
- **That room is not a control gain.** Five sixths of it is `id_fan_runback`,
  where the cost is the plan's steam that capped firing cannot make, and the
  ceiling's gain is the drum's water band spent as a heat store, half of it
  with the fan trip known ahead.
- **Two redesigns were measured and dropped.** A fuel and air loop gives a
  room of 1.0004, which is the reference's margin for its analyser's noise.
  The turbine valve as a third move has no trip to prevent within the delays
  the sources give for a standby feed pump.

What would bring it back: another member of the family where sources show the
classical controller losing, such as a fast-varying solid fuel or a heat
recovery boiler's low-pressure start-up swell. Neither has been searched.

## 1. The job

REALITY.md sec. 6: keep the drum water between the low trip that starves the
tubes and the high trip that floods the turbine while the load moves, using
feedwater and firing. The unit runs boiler-following [S10]: the turbine valve
follows the load plan, and the boiler holds steam pressure for it by firing.

Named property (rule 18): **shrink and swell**, the inverse response of the
level to steam and feedwater moves. It is in the model through the steam
distribution in the risers and under the water surface, Astrom and Bell's
fourth-order model.

### Task: `boiler_drum`

Keep a boiler's drum water level between its low and high trip levels while
the load moves, using the feedwater and the firing, and deliver the steam the
load plan asks for. The level first moves the wrong way after a steam or
feedwater change (shrink and swell). The policy reads the level, the pressure,
the steam flow, its two actuators, the load plan and the caps an upset puts on
firing and feedwater. Each step is charged, in GBP, the steam delivered off
the plan beyond the meter's resolution. A level past either trip level for
more than 10 s trips the unit, which is charged as a hot restart.

| obs | meaning |
|---|---|
| 0 | drum level, deviation from normal water level (m) |
| 1 | drum pressure (bar) |
| 2 | steam flow drawn by the turbine (kg/s) |
| 3 | firing, percent of its maximum |
| 4 | feedwater flow, percent of its maximum |
| 5 | level target, always 0 (m) |
| 6 | pressure setpoint (bar) |
| 7 | load now: the steam the turbine valve passes at nominal pressure (kg/s) |
| 8 | load the plan ramps to (kg/s); during an upset, the runback's load if lower |
| 9 | seconds until the ramp starts, 0 once it has |
| 10 | firing the plant can still deliver, percent of its maximum |
| 11 | feedwater the plant can still deliver, percent of its maximum |

## 2. Model

The plant is the four-state model of [S1], ported from the authors' own
simulation code (S1 Appendix B, `sfd302`) with the P16-G16 numbers in it.
States: drum pressure `p`, total water volume `V_wt`, riser outlet quality
`alpha_r`, steam volume under the water surface `V_sd`. The code solves
`e @ dx = b` for the four derivatives:

```
e11 dV_wt + e12 dp                     = q_f - q_s                       (mass)
e21 dV_wt + e22 dp                     = Q + q_f h_f - q_s h_s           (energy)
            e32 dp + e33 dalpha_r      = Q - alpha_r h_c q_dc            (risers)
            e42 dp + e43 dalpha_r + e44 dV_sd
                 = rho_s (V_sd0 - V_sd) / T_d + (h_f - h_w) q_f / h_c    (drum)
q_dc^2 = k_e (rho_w - rho_s) V_r alpha_v,   T_d = 600 / q_s
level  = (V_wd + V_sd) / A_d - 1 m,   V_wd = V_wt - V_dc - (1 - alpha_v) V_r
```

with `alpha_v` the mean void fraction for a linear quality profile, and the
`e` coefficients exactly as S1 Appendix B writes them (eq. (25) in the report's
text for `e42`). The steam through the turbine valve is proportional to drum
pressure, `q_s = q_demand p / p_nominal` (Bell and Astrom 1987, eq. 14), with
`q_demand` the valve's flow at `p_nominal` on the load plan.

Saturated steam properties are quadratic fits to IAPWS values over 60 to 110
bar (residuals under 0.5 %, asserted in `test_boiler_drum_env.py`), in place of
S1's own fits around 10 MPa, which the scan does not print legibly.

## 3. Numbers

| Symbol | Value | Unit | Source |
|---|---|---|---|
| `V_t`, `V_d`, `V_r`, `V_dc` | 85, 37, 37, 11 | m^3 | [S1] Appendix B, P16-G16 |
| `A_d` | 23 | m^2 | [S1] Appendix B |
| `m_metal`, `m_riser`, `m_drum` | 300 000, 100 000, 20 000 | kg | [S1] Appendix B |
| `C_metal` | 650 | J/(kg K) | [S1] Appendix B |
| `k_e` | 200 | - | [S1] Appendix B (`ke`) |
| `V_sd0` | 8 | m^3 | [S1] Appendix B (`Vsd0`) |
| `beta` | 0.3 | - | [S1] Appendix B |
| `T_d_flow` | 600 | kg | [S1] Appendix B, `Td = 600 / qs` |
| `normal_level_height` | 1.0 | m | [S1] Appendix B, `l = lw + ls - 1.0` |
| `p_nominal` | 85 | bar | [S1] Appendix B, the steam transducer's 8.5 MPa |
| property fits | see params | - | IAPWS saturation values, least squares |
| `h_feedwater` | 1.037 | MJ/kg | Ours: feedwater at 240 C; S1 reads it as an input |
| `Q_nominal`, `q_steam_nominal` | 160 MW, 93.35 kg/s | - | Ours: S1's 160 MW rating taken as the heat input; `Q = q_s (h_s - h_f)`. S1's high-load tests ran at 100 to 112 kg/s (Fig. 15), so this unit is the smaller |
| `Q_max` | 240 | MW | Bell and Astrom 1987: the fuel span is about 1.5 times nominal firing |
| `q_feed_max` | 200 | kg/s | Ours: Bell and Astrom's span is 140 kg/s; 200 leaves the feed pump headroom at the 112 kg/s of Fig. 15 |
| `load_range` | 0.40 to 1.0 | of nominal | [S17] Table 1, hard coal minimum load 25 to 40 %; three-element control holds above 20 to 30 % [S12] |
| `ramp_rate_range` | 1 to 6 | %/min | Family range: 1 to 2 typical [S10], 1.5 to 6 for coal [S17] |
| `event_time_range` | 300 to 900 | s | Ours: inside the window, with an hour after it |
| `runback_load` | 0.50 | of nominal | Ours, family range 0.40 to 0.60: "below the three-mill minimum" [S10], minimum load 25 to 40 % [S17]; inside the 37 to 56 % one plant's ID fan and feed pump derates ran to (REALITY.md [ST1]) |
| `runback_rate_range` | 12 to 25 | %/min | Ours, family range from [S10]: a runback from 75 % load "in just over two minutes" |
| `feed_trip_capacity` | 0.5 | of nominal steam | Ours, family range 0.5 to 0.6: the second of two 50 or 60 % pumps |
| `standby_delay_range` | 30 to 60 | s | Ours, from [S11]: "more than 30 seconds". A motor-driven backup pump reaches rated speed in about 15 s [S32]; no upper end was found (REALITY.md sec. 4) |
| `event_hold` | 9990 | s (stream, upsets) | 2.775 h, the median of six ID fan and feed pump forced derates at one plant, 0.35 to 67 h (REALITY.md [ST1]): how long a runback holds the unit back before it ramps up at its plan's rate; a window never sets it, so its runback holds to the end |
| `window_ramp` | on | - | The window's one planned ramp; a stream turns it off and plans each load change as an event |
| `steam_rate` | 3.5 | kg/kWh | Ours, family range 2.18 to 4.51 kg/kWh (ideal-cycle examples, [S23]) |
| `imbalance_price` | 80 | GBP/MWh | Ours, family range 30 to 156: 59 % of 2018's periods in 30 to 60, short-system mean 78.84 [S22]; annual means 44.61 (2017 to 2020) and 156.20 (2021 to 2022) [S22b] |
| `steam_resolution` | 0.047 | kg/s | The steam meter's scatter (Readings): off-plan steam it cannot see is not counted |
| `ramp_start_range` | 300 to 900 | s | Ours: the slowest full ramp, 60 % at 1 %/min, ends inside the hour |
| `max_steps_in_episode` | 1800 | steps | Ours: one hour around one planned load change; [S3] has setpoints "change several times during every 24 h" |
| `level_trip_low` | -0.330 | m | [S9], "Drum Level Low-low (-330 mm)" |
| `level_trip_high` | +0.254 | m | [S20], "Drum Level HH (+254 mm)" |
| `level_trip_delay` | 10 | s | [S9] items 23 and 24, "for more than ten seconds"; [S21] on why trips are delayed |
| `restart_steps` | 4500 | steps | [S17] Table 1, hard coal hot start 2.5 to 3 h, low end, at 2 s steps; one plant's trips came back in 0.87 to 11.3 h (REALITY.md [ST1]) |
| `restart_load` | 0.25 | of nominal steam | [S17] Table 1, hard coal minimum load 25 to 40 %, low end: the minimum fire a hot restart relights at (owner, 2026-11-11) |
| `failure_cost` | 4.267 | GBP per step | `q_steam_nominal` for one 2 s step, at `steam_rate` and `imbalance_price`: the generation a restart does not make |
| `e_floor_level`, `e_floor_pressure` | 2.67e-3 m, 0.05 bar | - | Ours, read only by the time-in-band KPI tables, never by the score |
| `delta_t` | 2 | s | Ours: S1 logged at 0.1 Hz and shows the swell within one or two samples, so 2 s resolves it |

Actuators (shared `actuate` stage, Bell and Astrom 1987, section 4 and
appendix E): fuel rate 0.007 of span per s, feedwater rate 0.05 of span per s,
feedwater lag 1 s. The firing lag of 20 s is **ours** (burners, furnace gas and
tube walls on oil); S1's fuel step test (Fig. 10, test 7) still shows its rapid
swell through it.

Readings: level 0.5 mm (Rosemount 5300), pressure 0.022 bar (Yokogawa
EJA530E), steam flow 0.047 kg/s (Rosemount 8800D, not checked); none has a dead
time. These are datasheet figures outside REALITY.md. With the score in steam
off the plan, resting on plan costs a learner `0.047 sqrt(2 / pi) * 2e-3 =
7.5e-5` t per step through the steam meter alone.

## 4. Limits (rule 14)

| Limit | Kind | Model |
|---|---|---|
| Low level, -330 mm [S9] | Trip | Past it for more than 10 s [S9]: master fuel trip, a hot restart |
| High level, +254 mm [S20] | Trip | Past it for more than 10 s [S9]: turbine trip against carryover [S12], a hot restart |
| Drum pressure | None | REALITY.md found no sourced trip value or safety valve setting, so none is modelled. Off 60 to 110 bar the property fits extrapolate |
| Firing and feedwater ranges | Actuator range | `Q_max`, `q_feed_max` |

A trip charges `restart_steps * failure_cost = GBP 19,203`, the generation of
840 t of nominal steam over a 2.5 h hot start. The unit restarts hot
(`restart_plant`; long-strata R8, owner 2026-11-11): purged and relit at nominal
pressure and normal water level, on minimum fire (`restart_load`, 25 % of
nominal steam), while the plan it tripped on carries on. The turbine then
reloads at the plan's ramp rate: the valve passes the smaller of the plan and
25 % plus the rate times the time since the restart (`pickup`), until it meets
the plan. The steam the valve does not pass is off plan, and the score charges
it; the policy holds pressure and level through the reload. The observation's
load now stays the plan's; the steam flow reading shows the valve's. The
boiler's expert reloads without a second trip from plan loads of 0.41 to 0.96,
its level within -0.09 to +0.12 m. Without the reload (the valve passing the
whole plan at once) the swell reached the high trip level above a 0.9 load.

**Zones and cheap side (rule 22).** The score prices no zone. The level window
between the trips, -330 to +254 mm, is a trip limit with no price inside it, so
the reference holds normal water level (0, inside the window's centre, 38 mm on
the high side) and has no cheap edge to back off from. Steam pressure is a
setpoint whose error is priced, not a zone.

**Where the pressure price is.** The score has one running term, `imbalance`,
and it is the pressure price. The turbine valve passes `q_demand p / p_nominal`
(section 2), so the steam off the plan is `q_demand (p / p_nominal - 1)`: a
pressure error and nothing else, as long as the valve passes the plan (it does
except while the turbine reloads after a trip). One bar of error at nominal
load is 1.098 kg/s off the plan, GBP 86.5 an hour past the meter's dead band.
The dead band forgives 0.043 bar at nominal load, 0.107 bar at 40 % and
0.171 bar at 25 %. The level has no price between the trips.

## 5. Observation, episode and score

**Observation** (rule 16): drum level, drum pressure, steam flow (the three
elements [S5, S12]), the two actuator positions, the level target (zero), the
pressure setpoint, and the load plan: the valve's load now, the load it ramps
to and the seconds until the ramp starts. The plan is known to the unit master
in coordinated operation [S10]. Riser quality and the steam under the surface
are hidden.

**Upsets.** The observation adds the firing and feedwater caps (channels 10,
11), as the fan and pump trip alarms tell the control room. An upset is read as
it strikes, not before; from then the plan shows the runback's load.

**Episode** (rule 17) and **scenarios** (rule 20): an hour of established
operation. The unit holds a planned load, balanced at normal water level, and
the plan ramps once to another load, 5 to 15 minutes in. The suite
(`scenarios.py`), each from REALITY.md:

| Scenario | What moves | Source |
|---|---|---|
| `normal` | one ramp at 1 to 6 %/min between 40 and 100 % load | [S10], [S17], [S3] |
| `industrial_swing` | one steam demand swing at 15 to 25 %/min | [S15], [S3] |
| `low_load` | one ramp at 1 to 6 %/min between 25 and 50 % load | [S11], [S1], [S2], [S16] |
| `id_fan_runback` | from 75 to 100 % load, the fans cap firing at the runback load's and the plan runs back at 12 to 25 %/min to 50 % | [S10] Figs. 5, 6 |
| `feed_pump_trip` | from 75 to 100 % load, feed falls to half the nominal flow until the standby pump delivers 30 to 60 s later, and the unit runs back | [S10] Fig. 7, [S11], [S9] |

**Weights (charter J4).** Each scenario's real operating time, in hours a year
(`scenarios.py`): normal 5600, low load 1600, industrial swing 800, ID fan
runback 1.4, feed pump trip 2.8. The normal, low-load and swing hours are ours,
with the family ranges in `scenarios.py`. The bad days are sourced (owner,
2026-11-11): one plant's event log shows 0.5 ID fan runbacks and about 1 feed
pump trip a unit-year, each holding 2.775 h (REALITY.md [ST1]; EPRI's 1978 survey
gives 0.75 to 1.25 feed pump failures a unit-year, [ST2]). One plant is a thin
base. The bad days weigh 0.06 % of the headline together, so it
is mostly a normal day's; the per-scenario savings and the worst scenario
show the rest.

**The stream** (docs/proposals/long-strata.md, S1). As a continuing plant
(`target_gym.stream`) a stream starts on a flat plan with neither of the
window's events, and the scenario's event starts through `start_event`:

- In normal load following (a day on average, four load changes in it) and in
  the industrial swing and low-load regimes (a shift on average, one load
  change a visit), the event is a planned load change, as the window's one
  ramp: announced 300 to 900 s ahead, from where the plan stands to a load in
  the regime's `load_range`, at a rate in its `ramp_rate_range`.
- In the ID fan runback and feed pump trip regimes (2.775 h on average, one
  upset a visit on average, as the weights count them), the event is the
  window's upset. It carries its kind and its return in the state, so it runs
  to its return through a switch: the runback holds `event_hold` (2.775 h),
  then the fans are back and the unit ramps up to its plan at the plan's rate.
- While a runback still holds the load down the unit master takes no new
  event (ours). An upset keeps it busy about 3 h, longer than a visit's mean,
  so a visit draws upsets at 1.06 an hour, the rate at which a visit that
  starts with none under way delivers one on average (owner, 2026-11-11;
  `scenarios.py`); one draw a visit delivered 0.6. A quarter of the visits
  then bring no upset and a fifth bring two or more.
- A scoring run pinned to an upset row keeps these draws and delivers 0.25
  upsets an hour, 0.71 of the stream's 0.36. A long upset regime hosts at most
  one upset per 3 h busy, so the stream's rate cannot be reached there. The
  owner kept this known gap on 2026-11-12; the rows are 0.05 % of operating
  time.
- Plan times count from `plan_t0`, the step the plan was last rebased at
  (each event), so float32 keeps them exact however long the plant runs.

[S3]'s "several times during every 24 h" is the only source for any of these
numbers; four a day, the dwells and the hold are ours, set once without
tuning and open for the owner. In a window nothing changes: a scored window is
bit-identical to what it was.

**Score** (rule 15), in GBP: each step charges the steam delivered off the plan
beyond the steam meter's resolution, as generation at `steam_rate`, at the
imbalance price; in boiler-following a pressure error is generation off
schedule [S10]. A trip charges GBP 19,203. Level precision inside the trips
earns nothing. The floor of the score, in closed form: steam within the
meter's resolution of the plan costs zero, so the floor is 0. The measured
ceiling and the room are under "Why the room is small" below.

**The shipped expert measured per scenario** (the three-element expert of
`experts.py`, which is not the charter's reference; seeds 100 to 109, sensor
noise on, measured again on 2026-11-23 through `benchmark.run_policy`): no
trip in any scenario.

| Scenario | Cost, GBP per hour (10 seeds) | Level, min and max |
|---|---|---|
| `normal` | 0.0 to 0.7 on eight seeds, 10.6 and 12.7 on two | -85 to +122 mm |
| `industrial_swing` | 0.0 to 2.2 on eight seeds, 15.4 and 15.7 on two | -71 to +168 mm |
| `low_load` | 12.0 to 16.7 | -141 to +207 mm |
| `id_fan_runback` | 39 to 108 | -83 to +110 mm |
| `feed_pump_trip` | 16.9 to 19.2 | -225 to +214 mm |

The shipped expert costs more than zero on 48 of 50 seeds. Below about half
load it does not hold: its level gain, 600 kg/s per m, was tuned at nominal
load, where the feed's inverse response lasts 18.5 s, and the ladder's bump
tests find 95 s at 25 % load. On `low_load` seed 101 (drawn on the seed's own
key, not the record's) a 4 % load change starts a cycle of about 250 s, the
level between -70 and +195 mm and the feed between 0 and 100 kg/s, to the end
of the hour. `low_load`, and the hold at 50 % after each upset, cost it GBP 12
to 19 an hour for that reason.

The charter's reference is the ladder's cascade rung, with a level gain of
58 kg/s per m. On 64 seeds per scenario it costs nothing on `normal` and
`low_load`, GBP 0.025 an hour on `industrial_swing`, 55.9 on `id_fan_runback`
and 0.57 on `feed_pump_trip`, and never trips. The feed pump trip is where it
comes nearest a trip: the level falls to 84 % of the low margin at worst
(-276 mm), which is S10's unit's own figure (6.5 in against 7.7 in), and stays
under +62 mm.

**Why the room is small (charter J5).** The ceiling (data/oracle_ceilings,
seeds 100 to 109) costs zero on four of the five scenarios. The charter's
reference, the ladder's cascade rung, costs zero on every `normal` and
`low_load` seed. So room on `J` (5.3) rests on `id_fan_runback`:

| Scenario | Reference, GBP per hour | Ceiling, GBP per hour | Paired gap, 95 % interval |
|---|---|---|---|
| `normal` | 0 | 0 | 0 |
| `industrial_swing` | 0.015 | 0 | 0.015 (0.00 to 0.03) |
| `low_load` | 0 | 0 | 0 |
| `id_fan_runback` | 65.4 | 13.2 | 52.2 (45.2 to 58.4) |
| `feed_pump_trip` | 0.66 | 0 | 0.66 (0.50 to 0.83) |

The gap is beyond seed noise where it exists (the ceiling is cheaper on ten
seeds of ten in both upsets; bootstrap over the paired seeds, review of
2026-11-23). It is small in money. The record of 2026-11-08 weighs the runback
3 h and the pump trip 2 h a year, the weights of that day: `J` is GBP 209 a
year for the reference and GBP 40 for the ceiling. With `scenarios.py`'s 1.4
and 2.8 h the same costs give GBP 105 and GBP 18 a year, room 5.7. Either
way the whole room is worth GBP 90 to 170 a year on this unit, under 1 % of
one trip's GBP 19,203. Two costs this family has and a level and firing
controller sets were looked for, and neither is priced:

- Wear per load follow. [S24] (Table 1-1, 2011 $) prices a "significant" load
  follow, a swing of more than 15 to 20 % of capacity, at a median $1.92 per
  MW of capacity for gas-fired steam units and $3.34 for small subcritical
  coal. An episode holds one ramp of the load plan, and the plan sets whether
  that ramp is significant. Every controller that follows the plan pays the
  same count, so the term would add a constant and no room. What a controller
  does change is how fast it ramps. [S24] gives that as a multiplier of 1.2
  to 6 for ramps 1.1 to 2 times faster than typical. But it marks those
  figures preliminary, and it states no typical rate to measure "faster"
  from, so the multiplier can't be priced without a number of ours.
- The drum's heating-rate limit. EN 12952-3 (formerly TRD 301) sets the
  allowed rate of change of the drum's saturation temperature. The standard's
  formula could not be fetched (it is sold, and the worked examples found
  were not reachable), so no limit is added.

A third cost was found on 2026-11-23, and it lies outside this plant: fuel
through excess air. [S3] holds that a boiler model for control testing "must
contain at the very least" the excess oxygen subsystem beside pressure and
level, and [S25]'s table puts a point of flue gas oxygen at 0.2 to 0.4 points
of combustion efficiency on natural gas (85.4 against 85.2 % at 2 and 3 %
oxygen with a 200 F stack rise, 80.8 against 80.4 % at 400 F). The model has
no air side: firing is heat, and in the long run the fuel is the steam's
enthalpy rise whatever the controller does. So this cost cannot be priced
here without adding that side of the plant (REALITY.md section 5).

That side was prototyped the same day, unregistered, on the reference's
firing traces: [S25]'s oxygen and efficiency tables, [S3]'s 6.492 s oxygen
lag, an air flow moving 1 % of span a second, an analyser reaching 90 % in 5 s
with 0.05 % oxygen of scatter, and the lowest oxygen held under automatic
control on natural gas, 1.8 % dry (REALITY.md section 5 for each). A reference
by the charter's recipe (the metered fuel sets the air, a PI by SIMC trims it
on the oxygen reading, the setpoint two standard deviations above the edge)
burns 0.037 % more fuel than a controller holding the edge: 0.36 GWh of 976 a
year, room 1.0004. That room is the reference's margin for its analyser's
noise: 0.004 % with a noise-free analyser, 0.09 % with 0.125 % of scatter. The
loop holds true oxygen to 0.015 %, and pipeline gas quality (ours: 0 to 2 %
of spread over 15 minutes to a day, or a 6 % front in 15 minutes) changes
nothing. Only a fuel moving by several percent within minutes does (5 % in 5
minutes: 0.14 %), and no source for such a member's variation was looked for.
The fuel loop was therefore not added.

Nothing unsourced is added. The boiler's room stays as measured: this family
is close to solved by a three-element controller on its normal days, and its
cost lies in rare upsets.

## 6. Behaviour tests (charter step 3, Amendment 3)

`tests/boiler_drum/test_boiler_drum_reality.py` runs the cold review's eight
tests. Under Amendment 3, tests 2, 6 and 8 are stated as family properties
with ranges from several units' sources, written in each test before its rerun
(after the earlier results were known, which the tests say). On the rebuilt
plant:

| Test | Source | Result |
|---|---|---|
| 1. Swell on a medium-load steam step | S1 Figs. 12, 16 | Pass |
| 2. Family: pressure ramps down through a dwell, 3 to 9 bar in 250 s, second half at least half the first | S1 Figs. 12, 15; S3 Figs. 3, 5 | Pass: 5.5 bar, ratio 0.69 |
| 3. Swell per kg/s larger at medium load | S1 p. 26 | Pass |
| 4. Swell for the same step (10 % of nominal) grows toward low load | S1 p. 16, S2, S11 | Pass: 39, 29, 24 mm at 50, 75, 100 % |
| 5. Shrink smaller and shorter than swell | S14 | **Finding** (strict xfail): shrink 27 mm, swell 24 mm |
| 6. Family: feedwater steps show the inverse response within +-0.18 m | S1 Fig. 11; S3 Fig. 5 | Pass |
| 7. Rapid swell on a fuel step | S1 Fig. 10 | Pass |
| 8. Family: a ramp moves the level at most 0.7 of a step's | S2 sec. 5.2; [S10] | Pass: 0.31 |

Tests 2 and 6 balance the plant at the middle of the figures' ranges, which
the figures' ramps both ways require; the review's challenger found both
moves sound. At the audit's 52 kg/s test 6's mean feed exceeds the steam by 8
kg/s and any drum climbs 0.5 m in 1000 s.

Test 4 was restated on 2026-11-12 with the owner's approval. S1's statement is
on printed p. 16, not p. 20 as first cited: "a given change in input power
gives a larger variation in average steam volume ratio at low power", and its
figures compare equal steps (p. 26: "The steam valve changes were almost the
same"). The test first stepped 10 % of the current load, which swells less at
low load (20, 22, 24 mm at 50, 75, 100 %); with the same step at every load
the plant passes unchanged.

Test 5 is a known deviation (rule 13), kept as a strict-xfail finding (owner,
2026-11-12). It rests on one source [S14]: the level drop on a load decrease
"is typically much smaller" and "of shorter duration" than swell, because
shrink "does not disrupt the natural convection circulation of the boiler as
completely". That circulation disruption on a pressure drop is not in S1's
model, whose circulation is a static momentum balance (eq. 16), and no source
gives its size. In the plant the shrink exceeds the swell at every load (26.6
against 23.6 mm at nominal, 31.2 against 26.9 mm at 59.5 kg/s, 49.3 against
39.0 mm at half load): S1 Appendix B's drum residence time `T_d = 600 / q_s`
returns the drum's steam faster at the higher flow. S1's own open-loop data
(Fig. 12, P16-G16 at medium load) show level jumps of similar size on steam
steps up and down (about 0.04 to 0.08 m up, 0.045 to 0.065 m down, read from
the figure), and of its high-load steps (Fig. 15) S1 says the model captures
"the swell and shrink effect very well". Effect: a load decrease or a feed pump trip brings the level nearer the
low trip than [S14] reports.

## 7. Deviations still in the model

- A trip's lump still prices a whole 2.5 h hot start [S17], while the restart
  now plays out the reload from minimum fire to the plan. If [S17]'s hot start
  runs to full load, the lump pays twice for part of that reload (long-strata
  R8); the dead time to light-off alone is not found yet. The reload's rate is
  the plan's (ours).
- The feedwater flow loop is perfect: the action is flow, as a cascade's
  setpoint, with no pump or valve characteristic (cold review 7).
- The firing reading (channel 3) is the heat after the 20 s lag, which this
  file attributes to burners, furnace gas and tube walls, and it carries no
  reading noise. The reference's cascade closes that lag in about a second
  (bump test: gain 50, lag 20 s, dead time 1 s; Kc 0.2, Ti 8 s). A plant reads
  fuel flow, ahead of the furnace and the walls. Effect: with that loop the
  reference costs nothing on any `normal` or `low_load` seed (64 of 64 each);
  without it, on the ladder's feedforward rung, it costs GBP 0.47 an hour on
  `normal`, 1.75 on `industrial_swing` and 0.07 on `low_load`, about
  GBP 4,300 a year (review of 2026-11-23).
- The level reading is white noise with no delay; S3 fits coloured noise from
  surface boiling and carries a delay whose units it does not state (cold
  review 6).
- Runbacks and feed pump trips are scenarios, one per window. Their frequency
  comes from one plant-year of four units (REALITY.md [ST1]), a thin base, and
  the headline weighs each scenario by its hours a year (section 5).
- A runback keeps the unit boiler-following on a plan. [S10] has it otherwise:
  "If you are in coordinated mode, the boiler should go to manual control and
  turbine-following mode for the steam turbine", and of the ID fan runback,
  "notice how the turbine pushes the throttle pressure back to the setpoint".
  Here the fans cap firing while the valve runs down an open plan, so the
  pressure sags (3.6 to 13.4 bar on 64 seeds) and the score charges it as steam
  off the plan. Effect: `id_fan_runback` carries five sixths of the room on
  `J` in money (above), for a pressure error that the real unit's turbine
  removes. With the plan's valve running back at 40 to 60, 100 to 120 and
  300 %/min in place of 12 to 25, the reference's cost on that scenario falls
  from GBP 58 an hour to 23, 13 and 7 (128 seeds; review of 2026-11-23). The
  cost is not a control error: it is the plan's steam that the capped firing
  cannot make, 2.1 t a window on average, GBP 48 of the reference's 56, and
  the two move together seed by seed (correlation 0.999 on 64 seeds).
- The turbine valve is the plan's, not the agent's, where REALITY.md's job
  sentence gives the operator "the boiler and turbine masters" (section 6).
  The standby pump's 30 to 60 s is ours above [S11]'s "more than 30 seconds".
  In that range the reference never trips (128 seeds); with 60 to 90, 90 to
  120 and 120 to 180 s it trips on 1, 23 and 35 seeds of 128, the level
  already at the trip when the pump delivers. No seed trips at any of those
  delays once the plan runs back at 40 %/min or faster. Effect: the upsets
  carry no trip risk as scored, and the move that would remove one, shedding
  load faster at the price of steam off the plan, is not the agent's.
  Giving the agent that move was looked at on 2026-11-23 and dropped. The
  sources put the standby's start at about 15 s to rated speed [S32] and at
  "more than 30 seconds" to deliver [S11], and [S11] has the drum's normal
  level set so that the unit rides through it; no source read gives a longer
  delay (one, not read on its page, has about 90 s allowed for the transfer,
  REALITY.md "For the owner to open by hand"). With the delay drawn in 15 to
  90 s the reference trips on no seed of 128. The move, emulated by the
  plan's rate with the steam it sheds charged at the imbalance price, costs
  GBP 33 an upset and is cheaper on no seed (paired gap -32.5, 95 % interval
  -35.0 to -30.1). Only with the delay in 60 to 90 s does it win, on the one
  seed of 128 that trips.
- The level has no price between the trips and the oracle reads it true, so
  the cheapest plan spends the drum's water: the ceiling's plan on
  `id_fan_runback` stays 0.5 mm inside a trip level, its back-off (the
  record's planned limit excess), where every other scenario's
  stays 176 mm or more away. Without foresight the same move is worth part of
  that room: the reference with its level setpoint moved to -250 mm while the
  fans cap firing costs 22 % less on that scenario (GBP 43.7 against 55.9 an
  hour, 64 seeds), its lowest level 51 mm from the low trip. REALITY.md found
  no alarm distance to price (section 3). The reason it pays: water already
  in the drum takes 1.41 MJ/kg to evaporate, feedwater 1.71. The band between
  the trips holds 9.6 t of water, so spending it in place of feedwater while
  firing is capped makes 1.7 t more steam, GBP 39 of the ceiling's gain of 52
  an hour, if the drum is filled to the high trip before the fan trips and
  emptied to the low one after. Half of that needs the fan trip known ahead.
- A trip's lump holds the lost generation only. [S24] Table 1-1 adds the wear
  of the hot start, a median $36 per MW of capacity for gas-fired steam units
  and $94 for small subcritical coal (2011 $), which the lump leaves out.
- Pressure is held at one setpoint; sliding pressure [S2] is not modelled.
- The feedwater enters at a fixed 240 C (`h_feedwater`), where [S1] reads its
  temperature as an input. A unit with its HP heaters isolated runs about
  26 K colder (Labbe, POWER, 2013). The hidden plants hold that deviation
  (`transfer.hidden.boiler_drum`, docs/transfer/boiler_drum.md).
- A restart is instant at a new load; a real one runs through single-element
  start-up with the level lowered for swell [S5, S19].

## 8. What the reference ladder's row needs

- Inputs: the load plan (channels 7 to 9) for the steady-state feedforward
  rung: steam feedforward to feedwater, `q_s (h_s - h_f)` to firing; the caps
  (channels 10, 11), which an override rung reads to stop winding up against a
  capped fan or pump.
- Bump tests at loads across 25 to 100 %, since the gains change with load and
  `low_load` costs the shipped expert most on a normal day.
- No zone to back off from (section 4): the level setpoint is normal water
  level.
- Cost in GBP; a rung that trips any nominal seed in any scenario is dropped.
  Seeds carry their own plan and upset.

## 9. What the oracle needs

- `oracle.py` is ported to v5 (plan, upset caps, GBP cost with the meter's dead
  band smoothed, a resting target for feedwater, G12). It has run: the ceiling
  record of 2026-11-08 (`data/oracle_ceilings/boiler_drum.json`) and the
  baseline of 2026-11-15. It knows the upset ahead, as a ceiling may. So does
  the receding slot: its horizon is 1926 steps (`data/oracle_horizons`), longer
  than the 1800-step window, and it plans on the same state, upset included.
  On the two upset scenarios it is therefore a second ceiling, not the
  charter's J3 line that knows the schedules but no future disturbance.
- Its horizon must cover a runback and the standby pump's delay (about 3 to 5
  min, 90 to 150 steps), and the trip's 10 s delay is not planned (the limit is
  held on every step, stricter than the plant).
- `scripts/measure_oracle_widths.py`'s boiler row is redone: no smoothed
  sites and no back-offs, since the plant draws nothing after the reset. Both
  the receding slot and the ceiling hold the steam under the water surface at
  or above 0.

---

<!-- BEGIN GENERATED FACTS -->

<!-- Written by scripts/generate_physics_facts.py. Do not edit by hand:
     `make ci-docs` fails if this block does not match the code. Prose
     about *why* these numbers are what they are belongs outside it. -->

### Facts, generated from the code

| environment | steps | step (s) | episode | action | obs | float state |
| --- | --- | --- | --- | --- | --- | --- |
| `boiler_drum` | 1800 | 2 | 60 min | 2 in [-1, 1] | 12 | 25 |

`float state` counts the scalar and array float fields the state carries,
`time` excluded; the gap between it and `obs` is what the controller cannot
see. Episode lengths are the scored configuration's (`env.default_params`),
which is what the recorded baselines use.

<!-- END GENERATED FACTS -->
