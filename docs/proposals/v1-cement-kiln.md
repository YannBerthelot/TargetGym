# cement_kiln to v1

The owner un-paused the kiln on 2026-12-05 ("Un-pause and build"), after a probe
found the only room of the four process and energy candidates: an
observation-only MPC 95 % under the expert on 4 seeds, in the old dimensionless
score (`scripts/prototypes/process_energy_probes/REPORT.md`). This page is the
build's contract: the job, the score and its prices, the owner's picks, and what
stays open.

## The job (item 1)

A kiln operator holds the clinker's free lime under the day's quality limit
while firing as little coal as the kiln allows, without stopping the kiln. The
agent sets the kiln burner's coal rate and the kiln speed every 30 s, reading
two pyrometers, the exhaust thermocouple, the feed weigher and the hourly lab
assay.

## The score (item 2): euros per 30 s step

| Term | Charges |
|---|---|
| `fuel` | the kiln burner's coal at its delivered price |
| `carbon` | the coal's CO2 at the EU allowance price |
| `off_spec` | the clinker made while discharge free lime is over the day's limit, at its whole value |
| `failure` | a trip: 24 h of the kiln's nominal clinker, once |
| edge charge | the heat the kiln ends the window without, at the coal's fuel and carbon cost per joule; a fuller kiln earns nothing |

The score reads every step after an hour's burn-in. Process CO2 and kiln speed
are not charged.

### Prices

Each figure was read by one agent and re-opened by a second on 2026-12-05.

| # | Price | Value | Source |
|---|---|---|---|
| P1 | coal | USD 113/t at 6,000 kcal/kg (25.1208 GJ/t), 2024 | IEA, Coal 2025, Prices and costs (ARA CIF) |
| P2 | exchange rate | 1.0824 USD per EUR, 2024 | ECB reference rate, EXR.A.USD.EUR.SP00.A |
| P3 | coal's CO2 | 94.6 t CO2/TJ (other bituminous coal) | EU 2018/2066, Annex VI, Table 1 (IPCC 2006) |
| P4 | EU allowance | EUR 64.8/t, 2024 average | EEA, use of auctioning revenues indicator |
| P5 | clinker | EUR 58.8/t, 2024 | Eurostat Comext DS-045409, extra-EU imports of CN 25231000 |
| P6 | free-lime limit | rejected above about 2 % ("for example"); 0.6 to 2.0 %, preferably 1.0 to 1.5 % | US 6,790,034 (Pretoria Portland Cement); US 5,650,005 (Lafarge) |
| P7 | free lime and strength | +1 % free lime, -2 % of 28-day strength | ZKG 1/2021 (N. Mahmud), from Alsop's handbook (2019) |
| P8 | a restart | preheating up to 30 h after long stops (re-bricking); restart heat up to 1,500 kcal/kg after a stop of 3 h or more | US 4,910,684 (FLSmidth) |

At the nominal rates a step's coal costs about EUR 5.8, its CO2 EUR 8.5, and the
step's clinker is worth about EUR 61.9.

### The owner's picks (2026-12-05)

1. Off-spec clinker: "Whole value if room holds both ends". Scored at EUR
   58.8/t. The task freezes only if the room holds at both ends of the bracket,
   EUR 1.2/t per % of free lime over the limit (P7, `off_spec_per_percent`) to
   EUR 58.8/t. The card's `unsourced_accepted` names the owner, 2026-12-05.
2. Free lime: "Drawn limit, agent's own margin". Each window draws its limit
   in 1.0 to 2.0 % (P6); the expert's setpoint is the limit less a margin from
   the zone rule ("Lowest with no exit", 2026-11-23, mirrored for an upper
   limit): `scripts/cement_kiln_margin.py`.
3. Restart: "Keep 24 h, noted unsourced". The card shows that tripping never
   pays at 3 h or at 30 h.
4. Chatter: "Sourced feeder rate limit". The search found no published rate
   limit for the coal feeder or the kiln drive in operation (the drive's 60 s is
   a start-up ramp; the 0.1 rpm a minute and "0.5 t/h" are controllers' own
   settings), so actuator wear stays unpriced and documented.

## Found while building, for the owner

- **Burn-in.** The reset lines the kiln out at its nominal fuel, 1.72 % free
  lime, whatever the day's limit. On about 72 % of windows any policy starts
  over the limit and needs 25 to 30 min to come under it. The score reads from
  step 120 (an hour, about two transport delays).
- **The zone rule's outcome.** At every margin from 0 to 0.5 % under the limit
  (the zone's centre), the expert makes off-spec clinker on at least 3 of the 10
  placement seeds (110, 115, 116) after the burn-in; the rule keeps the centre,
  0.5 %, with those three unheld.
- **The expert's scaling.** The two scaling factors of the fuzzy supervisor
  were picked by a grid on cost (audit of 2026-11-02), not by a written recipe.

## The rest of the build

| Item | State |
|---|---|
| 3 expert | Swain and Subudhi's rule base over the burning-zone PI, margin 0.5 %, frozen as the reference |
| 4 baselines | nothing, expert, observation-only MPC (4 seeds), PPO, SAC |
| 5 room | observation-only MPC re-planning every 10 steps (5 min), checked against every step on seeds 200 to 203 |
| 6 checks | published figure: specific heat about 3.3 GJ/t; tripping never pays; expert beats nothing; determinism; jit and vmap |
| 7 speed | 0.15 s an episode in a batch (probe) |
| certified | plain MC; the certified evaluator's RQMC cannot script the kiln's reset (its 4,000-step steady-profile march unrolls into 4.66 M equations) |
| catalogue | generic errors, sourced spreads, one or two PHYSICS.md deviations |
| gate, records | census, cross-stack canary, 1-seed MPC; labd jobs `tg-proc-kiln-*` |
| 8, 9 | card, Gymnasium ID, a plain-language page, the freeze as a draft PR held until the 0.8.0 tag |
