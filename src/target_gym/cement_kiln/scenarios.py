"""The cement kiln's scenario suite: its one window, the normal kiln, as the
benchmark has always scored it (one scenario, weight 1).

It is declared only to give the stream its numbers (docs/proposals/long-strata.md,
draft 4, S1): a window draws the free-lime target once, a continuing plant changes
it. No source in this folder gives how often a kiln's free-lime target is revised,
so the rate is ours, set once without tuning and open for the owner: once a shift
(8 h) on average, each change a fresh draw over ``target_lime_range``.

A second search (2026-11-11) found how often a kiln's clinker is sampled, "every
2 h" (Ali, Tabares, McGinley, J. Advanced Manufacturing and Processing 4(4), 2022,
abstract, https://www.osti.gov/pages/biblio/1893173), but no source on how often
operators or quality control revise the free-lime target or change the clinker
type. Searched: free-lime target revisions, clinker type changes, kiln sampling
practice. The rate stays ours; it is slower than the lab's 2 h result.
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
    """What the score reads of a window (v1 item 2, owner 2026-12-05): every
    step after an hour's burn-in, and the heat the kiln holds (``env.stored_value``,
    the coal's fuel and carbon cost per joule) charged once for what the window
    ends without against its start, and a fuller kiln credited at the same value
    (owner, 2026-12-07, "Charge both ways", as pH's tanks). The kiln answers a
    fuel move over about 30 min, so a fuel cut near the end would otherwise save
    coal and leave its off-spec clinker to the next window. Charged one way only,
    a window the kiln ends fuller than it started let a cut of 1 to 3 min burn
    the surplus for free (up to 0.5 % of a window, the end probe of 2026-12-06);
    both ways, a cut keeps only the coal whose heat the kiln would not have
    stored, EUR 0.3 to 6.4 a window (under 0.1 %), and filling the kiln at the end
    loses that share.

    The burn-in (120 steps, about two transport delays) is there because the
    reset lines the kiln out at its nominal fuel, 1.72 % free lime, whatever the
    day's limit: on about 72 % of windows any policy starts over the limit and
    needs 25 to 30 min to come under it (placement runs, 2026-12-05)."""
    return dict(unscored_steps=120, edge_charge="stored_value", edge_credit=True)
