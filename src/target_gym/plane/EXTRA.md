# Aircraft tasks moved to Extra

Moved under charter rule 5 and Amendment 2, after the
reality audit ([REALITY.md](REALITY.md), [COLD_REVIEW.md](COLD_REVIEW.md)). Extra tasks
stay in the repository and the registry, are never scored, and are exempt from
Amendment 1. They get no second design.

| Task | Reason | Evidence |
|---|---|---|
| `plane_sine` | No real duty. | REALITY.md, missions: "No real duty found. Neither ATC, the RVSM rules nor the autopilot documents describe following a periodic altitude profile." Altitude is assigned and held, and changes are discrete level changes [RVSM, IFH ch. 7, ch. 10]. The task's own docstring calls it a bandwidth probe, a test of the controller rather than a mission (COLD_REVIEW C1). |
| `plane3d_circle` | No airliner duty. | REALITY.md, missions: ArduPlane LOITER circles at WP_LOITER_RAD [P409], but "for an airliner, a constant-radius orbit as a routine duty: not found". The radius (8 to 12 km when reviewed, 10.5 to 15 km since 2026-11-10) and the left-hand direction have no source (COLD_REVIEW G1). The airliner's real holding duty is `plane3d_racetrack`. |
| `plane3d_figure8` | No transport-aircraft duty, and no sourced manoeuvre matches it. | REALITY.md, missions: real "only as a training manoeuvre in light aircraft", eights on pylons with bank "not to exceed 40 deg" [ACS]; "for a transport aircraft: no duty found". The task is a 34 to 36 km lemniscate with a +-200 m altitude twist, which is not eights on pylons either (COLD_REVIEW I1). |
| `plane_energy` | Solved once its reference has its rates. The task flies ATC's level and speed clearances from FL112 to FL260, where the aircraft climbs 1 400 to 3 700 ft/min at full thrust, so holding the speed through a cleared climb costs nothing. | The shipped reference costs 127.4 per 30 min window (seeds 100 to 111), 125.8 of it for passing 1 500 ft/min within 1 000 ft of its level [AIM 4-4-10]; the same TECS with its climb and sink limits at 7 m/s costs 4.0, with the speed band and the altitude band at 0. The named trade, speed against height, is real only near the recommended maximum altitude, where the plant keeps 300 ft/min as Airbus's chart has it [SF21; PHYSICS.md, Amendment 5]. That is cruise, and `plane` carries it. The first reason, of 2026-11-08, was that thrust never runs out; it rested on a plant that kept 1 025 ft/min where the chart has 300, and its test went with it. The task was re-opened for a build on 2026-12-06, and the task's reference was given AIM 4-4-10's level-off (1 000 ft/min inside the last 1 000 ft). Measured on 2026-12-06 (4 seeds a scenario), that reference costs 0.0024 to 0.0039 a step, about 96 % less, and an observation-only MPC at half band saved 46 % [-2 %, +70 %] of it, about 0.001 a step. Measured again on 2026-12-15 on the retuned pitch loop (Ki_theta 0.0318, plane_energy-v11, seeds 200 to 203), the MPC saves 15.9 % [-17.5 %, +45.9 %] (`data/unscored_lines/plane_energy.json`). Both intervals reach below zero; the score has no fuel term and no sourced price on the level-off charge. The owner parked the task again on 2026-12-07, keeping the level-off reference. |

`plane_sine` shares the 2D plant, so the plant fixes of Amendment 2 (protected limits,
readings, turbulence zones, established start) reach it; its mission and score are left as
they were. The 3D Extra tasks kept the earlier 3D plant until 2026-11-10; since then
they fly the amended one (`PlaneParams3D.amended`; plane3d/PHYSICS.md, Amendment 4),
with their mission and score left as they were.
