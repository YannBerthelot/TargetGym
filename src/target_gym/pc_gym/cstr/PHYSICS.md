# Jacketed CSTR: physics model, sources, limits and deviations

A PARSEX-like member of the jacketed exothermic CSTR family (charter Amendment
3, rule 19): a continuous stirred tank with a first-order exothermic reaction
A to B, cooled through a jacket by fresh cooling water. `REALITY.md` here is the
family's record, sources [S1] to [S12].

**Status.** Version 8: the reactor is run for what it makes.
With the feed as a second move, the cooling's limit and the interlock come into
play, and what practice does when the cooling saturates, cut the feed [S13],
becomes the job.

**Named property: a cooling limit the production runs against, on a reactor
whose first answer to a feed cut is to heat.** The jacket has its own energy
balance and holdup. The feed is colder than the reactor, so less of it cools
less at once and reacts less only later. Fouling is not modelled: it acts over
weeks and has no measured rate.

---

## 1. Model

```
dC_A/dt = (C_Af - C_A) q / V - k(T) C_A,             k = k0 exp(-E/R / T)
dT/dt   = (T_f - T) q / V + (-dH) k C_A / (rho cp) - UA (T - T_j) / (rho cp V)
dT_j/dt = [F_w cp_w (T_w,in - T_j) + UA (T - T_j)] / (M_j cp_w)
```

PARSEX's reactor recirculates through an external cooler with water on the
shell side [S1, p. 3, Fig. 1]; here the cooler is lumped as a jacket of its own
holdup. Its reaction is first order A to B [S1, p. 4]. The operator moves the
fresh cooling water [S1, p. 4], from S1's 40 g/s floor [S1, Table 1] to the
136 g/s S1 logs [S1, Fig. 2], and the feed, up to S1's 110 g/s [S1, Table 1]:
the feed is what practice cuts when the cooling saturates [S13, p. 436]. A high
reactor temperature trips an interlock that cuts the feed [S3, PDF p. 38].

---

## 2. Numbers: cited, derived or ours

| Symbol | Value | Unit | Cited or ours |
|---|---|---|---|
| `k0` | 1.2e13 | 1/min | cited: 2.0e11 1/s [S1, p. 4] |
| `EA_over_R` | 10700 | K | cited [S1, p. 4] |
| `deltaHr` | -2.0e5 | J/mol | cited: -200 kJ/mol [S1, p. 4] |
| `Caf` | 1.5 | mol/L | cited: 1.5 kmol/m3 [S1, p. 4] |
| `q` | 5.4 | L/min | cited: the design feed, 90 g/s [S1, Tables 3, 4], as water |
| `q_min`, `q_max` | 2.4, 6.6 | L/min | the top cited: 110 g/s [S1, Table 1]; the floor ours, 40 g/s: S1's range starts at 0 and no turndown was found |
| `V` | 183.6 | L | derived: q x the 34 min residence [S1, p. 5] |
| `rho`, `C` | 1000, 4.18 | g/L, J/(g K) | the aqueous feed as water, textbook |
| `UA` | 46717 | J/(min K) | derived: the duty S1's design point leaves (58 C, feed 24 C, CA 0.31 mol/L), 8.56 kW, over the 11 K to the cooler's 47 C [S1, Tables 3, 4] |
| `Fw_min`, `Fw_max` | 2400, 8160 | g/min | cited: the 40 g/s floor [S1, Table 1]; the top is the 136 g/s S1 logs [S1, Fig. 2], since the plant ran above Table 1's 110 g/s: "around 120 g/s" at the design point [S1, p. 6] |
| `Tw_in` | 303.08 | K | derived: the 8.56 kW of `UA`'s row at S1's 120 g/s with the cooler at 47 C [S1, p. 6; Tables 3, 4] is a 17.1 K rise, so water enters at 29.9 C; the design point then needs 112 to 128 g/s over the feed's range |
| `M_j` | 36720 | g | ours, family: 20 % of the reactor's mass, a jacket time constant of 2.2 min (derived), the scale of the 2 min jacket dead time of [S6] |
| `feed_T_range` | 296.25, 298.05 | K | cited: 23.1 and 24.9 C on two days [S1, Tables 3, 4]; the feed at room temperature swings across it |
| `feed_T_period` | 1440 | min | ours: room temperature cycles once a day; the phase is drawn per episode, so an episode sees up to about 0.9 K of drift |
| `T_setpoint` | 331.15 | K | cited: 58 C [S1, Tables 3, 4] |
| `T_band` | 1 | K | ours: product made further from the setpoint is off-spec; no tolerance found (REALITY.md, third and fourth searches); flat inside; the sweep draws it from 0.5 to 2 |
| `setpoint_ramp` | 60 | min | derived: S1's closed loop took about an hour to carry its 2 C move to its peak [S1, Fig. 2] |
| `valve_rest` | 0.95 | of span | cited: where [S13]'s example holds the cooling valve, short of its limit [S13, pp. 436, 438] |
| `T_trip` | 348.15 | K | ours: 75 C, 17 K over the setpoint and well short of the about 95 C an uncooled reactor heads to from the 24 C feed (adiabatic rise 2e5 x 1.5 / 4180 = 71.8 K at full conversion), so a runaway trips; the interlock is cited [S3], its setting for this chemistry is not found |
| `delta_t`, `max_steps_in_episode` | 0.25, 960 | min, steps | ours: 4 h, over twice the 110 min a 2 C step took to settle [S1, Fig. 2] |
| `event_window` | 30, 150 | min | ours |
| `setpoint_step` | 2 | K (scenario) | cited: a 2 C step [S1, Fig. 2] |
| `k0_drop` | 0.4 | - (scenario) | cited: a 40 % drop [S1, Fig. 3] |
| `k0_decay` | 90 | min (scenario) | ours: no source gives a rate inside hours; the slowest linear decay that ends inside the 240 min episode from the latest event, at 150 min |
| `feed_rise` | 0.1 | - (scenario) | ours: feed build-up is sourced [S3], its size is not; with the feed to cut it can be held (D6) |
| `cooling_loss` | 5 | min (scenario) | ours: cooling failures are sourced [S2; S3], their length is not |
| `event_hold` | 480, 1440, 120 | min (stream, per scenario) | ours: how long a setpoint move (a shift), a catalyst loss (until a catalyst change, a day) and a feed rise (until its batch runs out) last before they return; no source gives these; a window never sets it, so its events hold to the end |
| readings | 0.04 K; lag 13 s; dead time 2 min | - | Pt100 scatter as before; thin-walled well about 13 s [S10, Fig. 2]; jacket outlet about 2 min [S6] |

---

## 3. Limits (rule 14)

| Limit | Kind | Model | Source |
|---|---|---|---|
| High reactor temperature | Trip | The interlock cuts the feed at 75 C; restart priced as 4 h of nameplate production, inside the published 3 to 4.5 h (section 6) | [S3, PDF p. 38]; setting ours |
| Temperature band | Zone | Product made more than 1 K from the setpoint is off-spec and counts for nothing; flat inside | ours (no tolerance found) |
| Cooling water | Hardware | 40 to 136 g/s; none during a cooling loss | [S1, Table 1, Fig. 2]; [S2; S3] |
| Feed | Hardware | 40 to 110 g/s | top [S1, Table 1]; floor ours |

---

## 4. Observation (rule 16)

`[T, T_j, F_w_pct, q_pct, T_setpoint]`: the reactor temperature through its
thermowell [S4; S10], the jacket outlet temperature, 2 min late [S6; S8,
Fig. 6], the water and the feed flows as logged on PARSEX [S1, Fig. 2; Table 1],
and the setpoint. No composition: an online analyser on such a reactor was not
found, and Bayer sampled for the lab once a day [S3]. Pressure, level and
circulation flow [S3, Fig. 11] are not modelled (D2).

### Task: `cstr`

Run a jacketed exothermic reactor for what it makes, with two moves: the
cooling water and the feed. Each step is charged the production lost against
the reactor's nameplate, and all of it while the temperature is more than 1 K
from its setpoint, where the product is off spec. The policy reads the reactor
and jacket temperatures, its two flows and the setpoint, and never the
composition. A reactor that reaches 75 C trips its interlock, charged as 4 h of
lost production.
The reference keeps the band on the normal day and through a setpoint move,
but not in the three upsets (catalyst loss, a richer feed, a short loss of
cooling): there it leaves the band on every seed, and their rooms are reported
as measured.

| obs | meaning |
|---|---|
| 0 | `T`, reactor temperature (K) |
| 1 | `T_j`, jacket temperature (K), 2 min late |
| 2 | cooling water flow, percent of its 40 to 136 g/s range; -41.7 % in a cooling loss, when no water flows |
| 3 | feed flow, percent of its 40 to 110 g/s range |
| 4 | reactor temperature setpoint (K) |
| 5 | the lab's last sample of the reactor's C_a (mol/L), once a shift, held |
| 6 | the lab's last sample of the feed's strength (mol/L), once a shift, held |

---

## 5. Episode and scenarios (rules 17 and 20)

A window starts in established production: the reactor on its 58 C setpoint
for the day's feed temperature, the water valve at 95 % of its span [S13] and
the feed that takes, or, where the feed's top binds, the feed at its top and
the water that takes. A trip's restart is the same established production for
the world the plant then meets (`restart_plant`, cstr env version 9): the
setpoint now, the feed's temperature now, and a running event's feed strength
and rate constant. Until then a restart drew a fresh day and solved at the
nominal feed and catalyst (audit tasks-process-4). `scenarios.py`:

| Scenario | Event | Source |
|---|---|---|
| `normal` | the feed drifts with the room, 23 to 25 C over a day | [S1, Tables 3, 4] |
| `setpoint_move` | setpoint +2 K, as a ramp over an hour, the band with it | [S1, Fig. 2]; the ramp derived |
| `catalyst_loss` | activity -40 % over 90 min (rate ours) | [S1, Fig. 3; p. 6] |
| `feed_buildup` | feed reactant +10 % (ours) | [S3, PDF pp. 36-37, 46] |
| `cooling_loss` | no water for 5 min (ours) | [S2, PDF p. 17]; [S3, Fig. 11] |

Each event comes once, at a minute drawn in 30 to 150.

---

## 6. Score (rule 15)

The job [S13; S5; S6]: make product, inside the temperature band, and never run
away. The score is the production lost against the nameplate, the top feed fully
converted, as a fraction of it per step:

```
reward = -(1 - made / nameplate)             inside the band
       = -1                                  outside it (the product is off-spec)
       = -960 x 1                            on an interlock trip
made = q (C_Af - C_A),   nameplate = q_max C_Af
```

One unit throughout, so no price is needed. Nothing pulls toward the setpoint
inside the band.

| parameter | value | source |
| --- | --- | --- |
| `T_band` | 1 K | ours: no tolerance found (REALITY.md, third and fourth searches) |
| `e_floor` | 0.1 K | ours: a reactor probe's resolution, what the band's edge is read to |
| `failure_cost` | 1 | a step of nameplate production |
| `restart_steps` | 960 | 4 h of lost production, seven residence times, inside the published 3 to 4.5 h: a trip without depressurisation back to normal operation in 3 h (Ansari, Moonis and Sheikh, IChemE Hazards 31, Symposium Series 168, 2021, Table 4); a continuous nitrobenzene plant's startup in 4.5 h (US 11,136,285 B2, Example 1) |
| `rho_floor` | 0 | not measured on this plant |
| `precision_floor` | 0.1 K | version 1 only |

---

## 7. Behaviour tests

`tests/pc_gym/cstr/test_cstr_reality.py`, COLD_REVIEW.md's T1 to T8 with T6
restated on the family (Amendment 3):

| Test | Range and source | Result |
|---|---|---|
| Design point | 74 to 79 % conversion, cooler near 47 C, water from 10 % under 120 g/s to 136 g/s [S1, p. 6, Fig. 2] | pass |
| T1. Rate doubles per 10 C | 1.5 to 3.0 [S5] | pass |
| T2. 40 % activity loss | cools at least 1.7 K [S1, Fig. 3] | pass |
| T3. Jacket delay | at least 60 s to 10 % of the response [S6] | pass |
| T4. Thermowell | 4 to 45 s [S10] | pass |
| T5. Analyser | no composition reading (none found) | pass |
| T6. Loss of circulation | 0.75 to 8 K/min over 3 min, pooled: Morton's 1 to 2 C/min [S4], Bayer's over 2 C/min [S3], the audit's factor 4 on top and 25 % below | pass (0.81) |
| T7. 25 K rise | 3 to 48 min [S2; S3] | pass |
| T8. Open-loop settling | within 5 % of its final value from 1.6 to 6.4 residence times on [S1, Fig. 2], at the feed the reset holds | pass |
| A feed cut first heats, then cools | the balances; the feed is colder than the reactor [S1, Tables 3, 4] | pass |
| The feed build-up is past the cooling and inside a feed cut | [S3]; [S13, p. 436] | pass |
| The score is product inside the band | section 6 | pass |
| A setpoint move is a 2 K ramp the band follows | [S1, Fig. 2] | pass |
| A window starts in established production | [S13, pp. 436, 438] | pass |
| Runaway trips the interlock | [S3] | pass |
| Starts at rest on its setpoint | rule 17 | pass |

**T8, how it is read.** Open loop the design point is an
underdamped oscillator: poles at -0.0197 +- 0.0465i per min (a period of
135 min, damping 0.39) and the jacket's at -0.53 per min. A cooling step
overshoots its final value by 25 %, peaks at 58.5 min and stays within 5 % of
its final value from 126.5 min, 3.72 residence times. T8 reads that settling
time, as S1's own figure is one (a peak near 60 min, settled after about 110
[S1, Fig. 2]). The first crossing of 95 %, at 0.99 residence times, is a rise
time and is not what T8 measures.

---

## 8. Known deviations (rule 13)

**D1. A lumped jacket.** PARSEX cools through an external recirculating
cooler [S1]; here one well-mixed volume with no transport delay. The 2 min
dead time of [S6] is on the jacket reading, not the heat path.

**D2. No pressure, level or circulation flow.** At Bayer the first alarm acted
on was high pressure [S3, Fig. 11]. Effect: the runaway is seen on temperature
alone.

**D3. Two handles, the water and the feed.** PARSEX also moves feed
concentration [S1, p. 4]; HSE lists inhibitor, quench and dump [S5]. Effect: a
narrower job, with no last resort past a feed cut.

**D4. A simulated reaction.** PARSEX injects steam for the heat a reaction
would release [S1]; the model is that reaction.

**D5. The catalyst loss is a decay, not S1's step.** S1's 40 % loss was
instantaneous, which its authors say "is not likely to occur" in operation,
where activity "is always expected to decay throughout the operation"
[S1, p. 6]. The decay is linear: the same 40 % falls
linearly over 90 min. No source gives a rate inside a 4 h window (real
deactivation runs over a catalyst's life), so the rate is ours under the family
ruling: the slowest that ends inside the episode from the window's latest
event (240 - 150 min). S1 rode its step out on feed concentration, a handle
this task lacks (D3). With S1's 120 g/s design water the steady water after the
loss is 64 to 75 g/s, above the 40 g/s floor.

**D6. The feed build-up is past the cooling.** Holding 58 C under the 10 % rise
(ours) needs 179 g/s of water against the valve's 136. Bayer's cooler held its
temperature only while the feed stayed under a limit [S3, PDF pp. 36-37]. Past
it, practice cuts the feed [S13, p. 436], which this version can, so the
scenario is one a feed cut could hold. The reference does not (reported unheld). S13's high-temperature override on the feed (a
low select 0.1 K under the band's top, tuned by a bump test and SIMC) was tried
and held none of the three upsets: all 30 upset episodes still left the band
at every set point. It cost about 5 % less in this build-up and 43 % more in
cooling loss, so the ladder kept the PI. A feed cut first heats the reactor,
as less cold feed comes in, and acts too slowly for a 1 K band.

The upsets are not past what the plant can ride. On a quick check
(`scripts/prototypes/cstr_ceiling_upsets.py`, seeds 100 to 102, two solves per
start, not recorded), the foresight ceiling never leaves the band in any of the
three upsets. Its hottest point is 58.9 C. The shipped expert leaves the band
48 to 67 % of the time:

| scenario | reference off-band, J | ceiling off-band, J | ceiling's mean feed against the reference's |
|---|---|---|---|
| catalyst loss | 58 %, 0.700 | 0 %, 0.296 | about the same |
| feed build-up | 67 %, 0.758 | 0 %, 0.331 | 7 to 21 % lower |
| cooling loss | 48 %, 0.623 | 0 %, 0.251 | about the same |

Except in the build-up, the ceiling holds the band by timing its moves ahead of
the upset, not by running less feed. That is foresight no feedback structure
on the ladder has, so the room in the upsets is a gap in anticipation.

---

## 9. Expert

Valve position control [S13, section 2.3]: the reference ladder's rung of that
name, written out with its gains as leaves (`experts.py`; a test holds the two
laws equal move for move). A PI holds the reactor's temperature by the cooling
water, and a slow PI holds the water valve at a set point by the feed, never
past the throughput asked for. Both take the valves over where the reset left
them. A water reading below the valve's range is no valve position: in a
cooling loss no water flows, whatever the command, and the reading falls to
-41.7 %. The valve loop then holds the feed it last asked for, and its
integral, until the reading returns (audit tasks-process-5); before, the loop
read the lost water as a shut valve and drove the feed to the feed's top for the
whole loss.

Its recipe is `tune_cstr` in `scripts/tune_process_experts.py`, run on version 8
at the three noise levels:

1. The temperature loop. In manual with both valves held, the water at 80 % of
   its span so a bump has room and the feed's temperature at the middle of its
   day, a water bump read for 110 min [S1, Fig. 2], then the noise protocol's
   SIMC (N5 to N7).
2. The valve position loop. The same plant with that loop closed, a feed bump
   read on the water valve for three hours, and SIMC at 30 dead times, which
   its source asks for at least [S13].
3. The two set points, on the scored plant's normal day. On a grid fixed before
   any run (the valve at 99, 98, 95 and 90 %; the temperature in tenths of a
   kelvin under the band's top, down to its centre), the cheapest at which no
   deciding training seed leaves the band or trips.
4. Where no set point keeps the band, the valve position loop's closed-loop
   time doubles (60, then 120 dead times) and step 3 runs again. If none does,
   the last rung ships with the seeds it lost (C9). The project's own rule, a
   fixed step at every level. It matters at half the
   noise, where the loop's dead time, read off the noise band, is 1.9 min
   against 2.6 at the scored level, and 30 of them make a loop that swings
   with the temperature loop.

| noise | Kp (raw/K) | Ti (min) | Tf (min) | Kv | Tiv (min) | valve loop's time | under the top | valve |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.164 | 17.7 | 0.04 | 0.375 | 36.7 | 60 dead times, 112 min | 0.9 K | 99 % |
| 1 | 0.107 | 15.6 | 0.18 | 0.623 | 45.4 | 30 dead times, 79 min | 0.9 K | 95 % |
| 2 | 0.097 | 14.8 | 0.69 | 0.494 | 46.7 | 30 dead times, 101 min | 1.0 K | 98 % |

No seed was left out at any level. The expert is not the charter's reference,
which is the ladder's rung on its own tests (section 10).

## 10. What the reference ladder row needs

`src/target_gym/reference/rows/cstr.py`: the temperature on the water by SIMC, and the
water valve held short of its limit by the feed, the ladder's valve position
rung [S13]. Bump tests from a reset with both valves in mid-range, at the
middle and both ends of the feed's temperature range. The rungs start bumpless:
the reset stands on the day's feed temperature, which no reading shows. The
feedforward, the cascade and a second temperature loop on the feed were each
tried under the valve position loop and leave the band at every set point,
the last because a feed cut first heats the reactor.

**The reference does not hold the three upsets** (report
them as unheld). On the ladder's seeds every candidate set point leaves the
band on all ten seeds of `catalyst_loss`, `feed_buildup` and `cooling_loss`, on
both rungs, so they do not constrain the placement. The kept rung is the PI,
the feed held where the reset left it, 0.7 K above the setpoint (median J
0.3331 against 0.3334 for valve position). In the v1 record (`cstr-v8`, seeds
200 to 209), the observation-only MPC saves 14.1 % [10.2 %, 17.7 %] over this
reference: 0.7 % on the normal day, 7.8 % on the setpoint move, 48.9 % in the
catalyst loss, 28.4 % in the feed build-up and 27.2 % in the cooling loss. Neither
trips.

## 11. Oracle needs

No oracle on the shared solver ships with version 8: the
charter's MPC line reads "not measured", and room and saving do not use it.
The foresight ceiling's pieces are in `oracle.py`: the smooth term (the
production lost) and, as margins, the band's two edges and the interlock,
priced at a step's product.

---


### Scenario weights (charter J4)

`normal` 0.7, `setpoint_move` 0.1, `catalyst_loss` 0.1, `feed_buildup` 0.05, `cooling_loss` 0.05: shares of operating time for the headline. No source says how often each
window occurs (`REALITY.md`), so each is ours, the normal day in the family
range 0.5 to 0.9 and the rest split among the upsets; the family sweep (B7)
draws them.

### The stream (docs/proposals/long-strata.md, S1)

As a continuing plant (`target_gym.stream`) the normal day lasts 24 h on average
and each upset regime a shift, 8 h, with one event per visit on average
(`events_per_h` 1/8). Each event carries the size it started with, so it runs to
its return through a switch of regime, and the feed's day wraps on a step count.
The normal day is sourced: abnormal situations arise almost daily in large
process plants (`REALITY.md` [ST1]). That an upset regime lasts a shift is
ours; shifts run 8 to 12 h ([ST2], [ST3]). The events per visit and the holds
are ours, with no source found (`REALITY.md`). In a window `event_hold` is
never reached, so it changes nothing.

<!-- BEGIN GENERATED FACTS -->

<!-- Written by scripts/generate_physics_facts.py. Do not edit by hand:
     `make ci-docs` fails if this block does not match the code. Prose
     about *why* these numbers are what they are belongs outside it. -->

### Facts, generated from the code

| environment | steps | step (s) | episode | action | obs | float state |
| --- | --- | --- | --- | --- | --- | --- |
| `cstr` | 960 | 15 | 4.0 h | 2 in [-1, 1] | 7 | 37 |

`float state` counts the scalar and array float fields the state carries,
`time` excluded; the gap between it and `obs` is what the controller cannot
see. Episode lengths are the scored configuration's (`env.default_params`),
which is what the recorded baselines use.

<!-- END GENERATED FACTS -->

## Readings

The reactor temperature and the jacket outlet through their instruments, the
water and the setpoint exactly. `sensor_noise_scale = 0` removes the noise and
keeps the lag and the dead time.

| reading | sigma | lag | dead time | instrument | source |
| --- | --- | --- | --- | --- | --- |
| `T` | 0.04 K | 13 s | none | Pt100 RTD in a thin-walled thermowell | [S10, Fig. 2] |
| `T_j` | 0.04 K | none | 2 min | Pt100 at the jacket outlet | [S6] |
| `lab_C_a`, `lab_Caf` | 0.015 mol/L | none | none, held 8 h | lab sample of the reactor and of the feed | ours |

The lab (cstr env version 10; owner, 2026-12-26, "Once a shift, held"; audit
tasks-process-3) samples the reactor's C_a and the feed's strength at the
reset, at a restart and every 8 h of plant time after the reset
(`LAB_INTERVAL`), and the plant's state holds each sample until the next, with
the lab's noise held as long. A 4 h window therefore sees one sample, the
reset's. The 8 h interval and the 0.015 mol/L noise (1 % of the nominal feed
strength) are ours and unsourced: no sampling interval or lab repeatability
for such a reactor was found. The measured reward (`info["measured_reward"]`,
what a learner trains on) reads production from the lab's sample, while the
scored reward reads the plant's own C_a and feed strength. Until version 10
the measured reward read both hidden values every step.

## Written exception to check 2

The credibility check on a sourced real figure has nothing to read here. A class exception applies: no published figure could be
found or opened after two searches with a re-fetch check
(docs/proposals/industrial-fixes.md).

## The project's own numbers, the sweep and the cold review

Each number below is the project's, none from a source (REALITY.md, third
search, says what was looked for). The sweep (charter B7) draws them over the
ranges given.

| number | value | why it is ours | range the sweep draws |
|---|---|---|---|
| band on the temperature | 1 K either side of the setpoint; product made outside it counts for nothing | no tolerance found in [S1], [S9] or [S12] | 0.5 to 2 K |
| feed's floor | 40 g/s | S1's range starts at 0 [S1, Table 1]; no turndown found | 0 to 40 g/s |
| start of a window | the reactor on its setpoint, the water valve at 95 % of its span and the feed that takes (or the feed at its top and the water that takes) | sourced: [S13]'s example holds the valve at 95 %, short of its limit. A valve at its top left no cooling at the first step | none |
| setpoint move | S1's 2 C [S1, Fig. 2] as a ramp over 60 min | derived: S1's closed loop took about an hour to its peak, and a band that jumped 2 K could not be kept | 30 to 120 min |
| feed build-up | 10 % | sourced as an event [S3], its size ours; with a feed to cut it can be held | 3 to 10 % |
| cooling loss | 5 min | as section 2 | 2 to 8 min |
| weights | normal 0.7, setpoint move 0.1, catalyst loss 0.1, feed build-up 0.05, cooling loss 0.05 | no source says how often each occurs | normal 0.5 to 0.9, the rest in proportion |
| trip | 4 h of nameplate production | as section 2 | none |

Sourced: the feed's top, 110 g/s [S1, Table 1]; the structure of the reference
and its valve position loop's closed-loop time of 30 dead times [S13].

The prototype of version 8 is `scripts/prototypes/cstr_production.py`: this
plant with the feed as a second handle, scored in lost nameplate production. The
figures below are measured on it.

**The sweep and J2.** Eight
Latin-hypercube draws over the ranges above, seeds 100 to 109, with the
reference then the ladder's valve position rung (`scripts/reference_ladder.py`).
On every draw the ladder is rebuilt and placed with no seed left out, the
reference tripped on no seed and cost less than every null on the median over
seeds (0.276 to 0.397 against the best null's 0.323 to 0.709). On the two draws
at the ends of the band the ceiling cost less than the reference on the same
five seeds: 0.258 against 0.396 at 0.63 K, 0.225 against 0.314 at 1.89 K. J2's
runs, on 30 seeds hashed from commit ad3b60f: the reference trips on none, and
no null is ahead on more than half of them. The sweep runs no behaviour test of its own.

**Cold review (charter B8).** A fresh reader given REALITY.md, then the task
only, made 13 findings. The window starts with the water valve at 95 %, so
cooling is left at the first step [S13]. One finding stays open: the
band is a cliff with no pull to the setpoint inside it, so the score invites
riding its upper edge. The rest are deviations or numbers of ours stated above:
the trip's 4 h and instant restart, where the record's runaways end in rupture;
the 5 min cooling loss, the trip 17 K away; production scored on a composition
no analyser reads (the score reads the true state, the agent does not); a feed
that moves in one step, with a fixed volume and a 40 g/s floor; the daily feed
cycle's period; the setpoint ramp; the 90 min catalyst decay (D5); the feed
build-up's size and form; the water's 136 g/s top [S1, Fig. 2]; no circulation
loss or fouling in the suite; exact flow readings and a jacket holdup of ours.
