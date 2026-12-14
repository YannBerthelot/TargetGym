"""The overhead crane's scenario suite: three kinds of move (all ours).

The rope lengths are the cable lengths Sorensen et al. tested the Logan crane
at, 3 to 10 m (IFAC 2008, PHYSICS.md [S08]); the moves and the shares are ours,
accepted unsourced by the owner on 2026-12-08:

- ``long_move``: a short rope over a long move, 6 to 12 m on 3 to 5 m of rope,
  the bay crossing where the move's time dominates;
- ``short_move``: a long rope over a short move, 2 to 5 m on 6 to 10 m of rope,
  the reposition where the swing's period dominates;
- ``off_centre``: a load picked off-centre, swinging 0.05 to 0.2 m as the move
  starts, on any rope and move. 0.2 m is the largest start the shipped expert
  rides out without tripping on every corner of the draw (a 0.3 m start on a
  10 m rope peaked at 0.498 m of the 0.5 m trip, 2026-12-08 census).

Weights: the off-centre pick 0.1 (owner, 2026-12-08, "0.1, noted ours"), the
two clean moves sharing the rest equally. A move is one window, and the
stream draws no event inside it.
"""


def overhead_crane_scenarios() -> tuple[dict, ...]:
    return (
        dict(
            name="long_move",
            overrides={"rope": (3.0, 5.0), "distance": (6.0, 12.0)},
            source="REALITY.md [S08] for the ropes; the moves are ours",
            description="a short rope carried across the bay",
            weight=0.45,
        ),
        dict(
            name="short_move",
            overrides={"rope": (6.0, 10.0), "distance": (2.0, 5.0)},
            source="REALITY.md [S08] for the ropes; the moves are ours",
            description="a long rope moved a few metres",
            weight=0.45,
        ),
        dict(
            name="off_centre",
            overrides={"swing": (0.05, 0.2)},
            source="ours, accepted by the owner on 2026-12-08",
            description="a load picked off-centre, already swinging",
            weight=0.1,
        ),
    )
