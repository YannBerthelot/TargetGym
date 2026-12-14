"""The reference ladder's row for ``glass_furnace`` (docs/proposals/task-charter.md, J1).

What the plant's datasheet and balances say, and nothing read from a score. The plant's
section "The reference ladder's row" in ``glass_furnace/PHYSICS.md`` names the loop: the
fuel valve (raw in [-1, 1] for 0.25 to 0.75 kg/s) on the fining share read at the cold
end (observation 4), kept in the zone 0.5 to 1 with its cheap side low, since less fuel
fines less. The canal is held by the plant's own cooling loop and the crown by its own
override, so neither asks a rung here.

Sizes come from the plant's own figures:

- the fining share's step test on the registered plant (``pid_gains.json`` under
  ``glass_furnace``, its ``model``): 55.45 h of lag after 11.82 h of dead time;
- the crown's step on the fuel, 808 K per kg/s over a 4.1 h lag (``env_jax``, where the
  override is designed on it);
- the walks' spreads (``GlassFurnaceParams.walk_sd``): the gas's heating value wanders by
  2 % on a 24 h memory, which a bump reads against, and which the chromatograph's reading
  (observation 15) lets the balance hold the heat through;
- the design state (``design_state.npz``): the valve and the cooling that settled it, and
  its balance sheet from one plant step (``physical.plant_step``'s books).
"""

from __future__ import annotations

import math

from target_gym.reference.row import (
    Cv,
    Inner,
    Limit,
    Row,
)
from target_gym.registry import REGISTRY


def row() -> Row:
    import jax.numpy as jnp

    from target_gym.glass_furnace import env_jax as E
    from target_gym.glass_furnace import physical as P
    from target_gym.glass_furnace.physical_scenarios import GAS_STEP, PULL_STEP

    p = REGISTRY["glass_furnace"].make_test_params()
    pp = p.plant
    hour = 3600.0 / float(p.delta_t)  # steps
    span = float(p.fuel_max - p.fuel_min)  # kg/s over the raw action's 2
    per_raw = span / 2.0  # kg/s per unit of raw action

    # The design point: the valve and cooling that settled the plant at its pull and
    # cullet, and the stack's temperature in its balance sheet.
    fuel0, cooling0, fields = E.design_state()
    state0 = P.Fields(**{k: jnp.asarray(v) for k, v in fields.items()})
    _, books = P.plant_step(
        state0, fuel0, p.pull, p.cullet, p.thickness, cooling0, p.grid, pp
    )
    fired = float(P.mean_firing(pp))
    # Available heat: what a kg of fuel leaves inside the furnace once its flue gas
    # leaves the regenerators at the stack. The walls, the crown and the refiner lose
    # what their temperatures set, so a held fining state holds them, and only the
    # stack's share grows with the fuel.
    flue_per_fuel = 1.0 + float(pp.AFR) * (1.0 + float(pp.excess_air))
    stack = flue_per_fuel * float(pp.c_p_gas) * (float(books["T_stack"]) - pp.T_ambient)
    available = float(pp.LHV) * fired * (1.0 - stack / float(pp.LHV))  # J per kg valve
    # A kg of glass takes the batch's melting heat, less what its cullet saves
    # (``physical.plant_step``'s ``H_melt``), then is heated from the melt's 1450 K to
    # the middle of the fining band, where the pass mark sits (``fining_pass`` 0.5 of
    # Beerkens' 1420 to 1500 C). The refiner takes that heat back before the canal.
    t_pass = float(pp.T_fine_low + p.fining_pass * (pp.T_fine_high - pp.T_fine_low))
    lift = float(pp.c_glass) * (t_pass - float(pp.T_melt_K))
    pull0, cullet0 = float(p.pull), float(p.cullet)

    def need(pull, cullet):
        return pull * (pp.H_melt * (1.0 - pp.cullet_gain * cullet) + lift)

    base_need = float(need(pull0, cullet0))

    # The steady feedforward reads the pull and cullet charged (observations 8, 10) and
    # the gas's heating value from the plant's chromatograph (15). The heat is held as
    # practice holds it: the gas set point is the energy set point over the net heating
    # value measured (STG's energy-based control for glass furnaces, GWI/HVG
    # GasqualitaetGlas 2018, pp. 109-111). Not the pull planned ahead (9): moving on it
    # is a lead, dynamics a steady balance does not give. Nor the batch line (11), a
    # state of the blanket rather than a load.
    lhv = float(pp.LHV) / 1.0e6  # MJ/kg, the chromatograph's reading at nominal gas

    def fuel_for(o):
        """kg/s on the valve for the pull and cullet charged, at the gas read."""
        return (fuel0 + (need(o[8], o[10]) - base_need) / available) * lhv / o[15]

    # The levers of 2026-12-08 (docs/proposals/glass-furnace-levers.md, the recipe):
    # the boost off, raised only by its override below; the tilt held at its design
    # value, as a fixed ratio per port is changed by hand over weeks [S2; S4]; the
    # cullet drawn at the design share, trimmed by P-only averaging level control on
    # the silo (observation 14), its gain spanning 0.10 of share over the silo's
    # starting day of supply (ours).
    silo0 = float(p.silo_start) / 1000.0  # t
    level_gain = 0.10 / silo0  # share per t
    tilt_raw = float(E.to_action(fuel0, p)[2])

    def cullet_raw(o, xp):
        share = xp.clip(
            p.cullet + level_gain * (o[14] - silo0), p.cullet_min, p.cullet_max
        )
        return 2.0 * (share - p.cullet_min) / (p.cullet_max - p.cullet_min) - 1.0

    def raw(fuel, o, xp):
        valve = xp.clip((fuel - p.fuel_min) / per_raw - 1.0, -1.0, 1.0)
        return xp.stack(
            [valve, -1.0 + 0.0 * valve, tilt_raw + 0.0 * valve, cullet_raw(o, xp)]
        )

    def balance(o, xp):
        return raw(fuel_for(o), o, xp)

    # Each load range's ends, from the scenario suite, the event moved to the episode's
    # start so the plant holds it a whole episode before its test.
    start = {"pull_change_window_h": (0.0, 0.0)}
    points = (
        {"pull_change": PULL_STEP, **start},
        {"pull_change": -PULL_STEP, **start},
        {"gas_swing": GAS_STEP, **start},
        {"gas_swing": -GAS_STEP, **start},
    )

    # The step: the fuel worth two of the gas walk's spreads, so it stands out of the
    # wander it is read against, and never more than the crown's headroom under its
    # override at the design point, so the plant's protection does not cut it.
    gas_sd = float(p.walk_sd[E.WALKS.index("gas")])
    du = 2.0 * gas_sd * fuel0 / per_raw
    crown_k = 808.0  # K per kg/s, the hottest face's step (env_jax, the override)
    hot0 = float(P.sensors(state0, p.grid, pp)["hot"])
    headroom = (float(p.crown_high - p.override_margin) - hot0) / crown_k / per_raw
    # The fining share's response: its dead time and four lags.
    tau, theta = 55.45, 11.817  # h, the valve's step test (pid_gains.json, model)
    window = math.ceil((theta + 4.0 * tau) * hour)
    # The crown answers in its own 4.1 h lag: four of them.
    crown_window = math.ceil(4.0 * 4.1 * hour)

    fining = Cv(
        "fining on fuel",
        0,
        lambda o, xp: o[4],
        lambda o, xp: o[5],
        4,
        du,
        window,
        room=headroom,
        zone=(float(p.fining_pass), 1.0, "low"),
    )
    # Firing follows the crown below the operators' setpoints (REALITY.md section 2,
    # [S4]): the crown couple in bay 3 (observation 0) is the inner loop, its setpoint
    # moved by the fining loop. The outer test moves that setpoint by the crown change
    # the same fuel step makes.
    crown = Inner(
        0,
        "crown on fuel",
        lambda o, xp: o[0],
        None,
        0,
        du,
        crown_window,
        du * per_raw * crown_k,
        window,
    )
    # Boost, trimmed by bottom temperatures [S5]: on only when the floor couple under
    # bay 3 (observation 1, in the electrode zone) falls ``BOOST_DEADBAND`` under its
    # design value, an override on the boost (MV 1) from its rest, off. Its bump test
    # steps the boost by half its range and reads the floor over a day.
    floor0 = float(P.sensors(state0, p.grid, pp)["floor_bay"])
    boost = Limit(
        "floor on boost",
        lambda o, xp: o[1],
        floor0 - BOOST_DEADBAND,
        True,
        1,
        1,
        1.0,
        math.ceil(24.0 * hour),
    )
    return Row(
        int(p.max_steps_in_episode),
        balance,
        (fining,),
        points=points,
        balance=balance,
        cascades=(crown,),
        limits=(boost,),
        why={
            "decoupler": "one loop on the valve; the other levers are held or overridden",
        },
    )


#: K under the floor couple's design value before the boost comes on (ours: the crown
#: override's own margin).
BOOST_DEADBAND = 5.0
