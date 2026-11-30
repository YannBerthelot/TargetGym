# wind_turbine v1 probes (2026-11-28 to 2026-11-30)

Probe scripts behind `docs/proposals/v1-wind-turbine.md`. They ran on bob from a
tree at `~/scratch/2026-11-28-v1-wind/land/<tree>`, as `../probe/<script>`.

- `wind_obs_mpc.py`: the observation-only MPC. It is the receding oracle with
  the tower's rainflow rows counted online, fed the shared EKF's belief.
- `episode.py` and `batch.sh`: one line, one scenario, some seeds, the way
  `tg.score` runs them, with each episode's cost by term saved.
- `combine.py`: `tg.score`'s headline from two lines' episode files.
- `rescore.py`, `room_reprice.py` and `room.sh`: the same episodes repriced.
  Prices enter neither the dynamics nor the observations.
- `tower_damper.py`: S5's tower damper around the reference, a bound and not a
  rung.
- `diag_compare.py`, `speed.py`, `time_mpc.py` and `widen.sh`: diagnostics.

These are probes, not package code. The observation-only MPC moves into
`target_gym.energy.wind_turbine.oracle` for the record.
