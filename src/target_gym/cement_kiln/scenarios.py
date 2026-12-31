"""The cement kiln's scenario suite: its one window, the normal kiln, as the
benchmark has always scored it (one scenario, weight 1).

It is declared only to give the stream its numbers (docs/proposals/long-strata.md,
draft 4, S1): a window draws the free-lime target once, a continuing plant changes
it. No source in this folder gives how often a kiln's free-lime target is revised,
so the rate is ours, set once without tuning: once a shift (8 h) on average,
each change a fresh draw over ``target_lime_range``. Clinker is sampled "every
2 h" (Ali, Tabares, McGinley, J. Advanced Manufacturing and Processing 4(4), 2022,
https://www.osti.gov/pages/biblio/1893173); no source gives target revisions.
"""

_SHIFT_H = 8.0


def cement_kiln_scenarios() -> tuple[dict, ...]:
    return (
        dict(
            name="normal",
            overrides={},
            source="PHYSICS.md, section 4",
            description="the kiln held under the day's free-lime limit as the raw meal swings",
            weight=1.0,
            events_per_h=1.0 / _SHIFT_H,
        ),
    )


def cement_kiln_evaluation() -> dict:
    """What the score reads of a window (v1 item 2): every
    step after an hour's burn-in, and the heat the kiln holds (``env.stored_value``,
    the coal's fuel and carbon cost per joule) charged once for what the window
    ends without against its start, and a fuller kiln credited at the same value
    (charged both ways, as pH's tanks). The kiln answers a fuel move over about
    30 min, so a fuel cut near the end would otherwise save coal and leave its
    off-spec clinker to the next window. Charged one way only, a window that ends
    fuller than it started would let a short cut burn the surplus for free (up to
    0.5 % of a window). Both ways, a cut keeps only the coal whose heat the kiln
    would not have stored, EUR 0.3 to 6.4 a window (under 0.1 %). The solids are
    valued at the design holdup, so a speed or feed move on the last step earns
    nothing; before cement_kiln env version 7 the holdup followed the last
    command, and a 3 to 2 rpm drop on the last step earned about EUR 314, 3.4 %
    of the expert's window (audit tasks-energy-1).

    The burn-in (120 steps, about two transport delays) is there because the
    reset lines the kiln out at its nominal fuel, 1.72 % free lime, whatever the
    day's limit: on about 72 % of windows any policy starts over the limit and
    needs 25 to 30 min to come under it (placement runs)."""
    return dict(unscored_steps=120, edge_charge="stored_value", edge_credit=True)
