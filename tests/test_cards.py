"""Task cards (task protocol, item 8): one page per task, generated.

Contract, from the brief of 2026-11-28: a card says the job and the decision,
the score with its scenarios and their weights, the baselines' numbers, which
prices are sourced and where, what the task does not model, and that the room is
an upper bound. Its numbers come from the tree (the scoring definition, the v1
record, the scored configuration), its prose from the inputs the task's session
writes, and the Gymnasium ID appears once the task is frozen. Every card on disk
is the one its inputs and the tree give.
"""

import importlib
import json
import pathlib
import sys

import pytest

import target_gym as tg
from target_gym import reference, v1

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
cards = importlib.import_module("generate_cards")

TASK = "compressor_surge"
INPUTS = {
    "job": "A station operator holds the header pressure with the drive speed.",
    "decision": "Every 0.1 s, the speed command and the recycle command.",
    "unit": "kJ",
    "prices": [
        {"field": "zone_price", "trades": "a second outside the zone", "unit": "kJ/s"},
        {
            "field": "energy_price",
            "trades": "a kJ of the compressor's work",
            "unit": "-",
            "source": "the job's own unit",
        },
    ],
    "not_modelled": ["the drive's inertia", "a multistage map"],
}


def _line(saving, lo, hi, per, trips=0):
    """A line as ``scripts/record_v1.py`` writes it: ``per`` is each scenario's
    own saving, the ``saving`` of its row in ``tg.score``'s table."""
    rows = [
        {"scenario": s, "J_policy": 3.0 * (1 - x), "J_reference": 3.0, "saving": x}
        for s, x in per.items()
    ]
    for row, n in zip(rows, [trips, 0, 0]):
        row["policy_trips"] = n
    return {
        "J": 3.0 * (1 - saving),
        "saving": saving,
        "saving_ci": [lo, hi],
        "scenarios": rows,
    }


#: Each line's saving on each of the task's scenarios. The MPC's rows are written
#: in the reverse of the task's order, so a card that read them by position would
#: put each figure under another scenario's name.
PER = {
    "nothing": {"normal": -30.0, "slow_approach": -45.0, "fast_approach": -60.0},
    "expert": {"normal": 0.0, "slow_approach": 0.0, "fast_approach": 0.0},
    "mpc": {"fast_approach": -0.2, "slow_approach": 0.04, "normal": 0.15},
}


@pytest.fixture
def recorded(tmp_path):
    rec = {
        "task": TASK,
        "stamp": "compressor_surge-v5",
        "commit": "0123456789abcdef",
        "parts": v1.manifest(TASK)["parts"],
        "lines": {
            "nothing": _line(-36.0, -40.0, -32.0, PER["nothing"]),
            "expert": _line(0.0, 0.0, 0.0, PER["expert"]),
            "mpc": _line(0.123, 0.05, 0.2, PER["mpc"], trips=1),
        },
    }
    (tmp_path / f"{TASK}.json").write_text(json.dumps(rec))
    return tmp_path


def test_a_card_says_the_job_the_score_and_the_baselines(recorded, tmp_path):
    text = cards.card(TASK, INPUTS, records=recorded, manifests=tmp_path / "none")
    assert INPUTS["job"] in text and INPUTS["decision"] in text
    for name, weight in v1.scenario_names(TASK).items():
        assert f"| `{name}` | {weight:.3f} |" in text
    assert "seeds 200 to 209" in text
    # The MPC's saving of 0.123 within [0.05, 0.2], then its own on each scenario
    # in the task's order (0.15, 0.04, -0.2), and one trip, as percentages.
    assert (
        "| MPC on the observation | 2.631 | +12.3 % | [+5.0 %, +20.0 %] "
        "| +15.0 % | +4.0 % | -20.0 % | 1 |" in text
    )
    assert "| PPO, 30 runs | not recorded |" in text
    assert "upper bound" in text
    rung = reference.load(TASK)["rung"]
    assert f"the reference ladder's `{rung}` rung" in text
    for item in INPUTS["not_modelled"]:
        assert f"- {item}" in text


def test_a_card_says_the_seeds_of_a_line_run_on_fewer_and_its_mpc(recorded, tmp_path):
    path = recorded / f"{TASK}.json"
    rec = json.loads(path.read_text())
    rec["lines"]["mpc"]["seeds"] = [200, 201, 202, 203]
    path.write_text(json.dumps(rec))
    inputs = {**INPUTS, "mpc": "The MPC re-plans every second."}
    text = cards.card(TASK, inputs, records=recorded, manifests=tmp_path / "none")
    assert (
        "MPC on the observation ran on seeds 200 to 203 of each scenario alone, "
        "against the expert on the same windows." in text
    )
    assert "The MPC re-plans every second." in text
    plain = cards.card(TASK, INPUTS, records=recorded, manifests=tmp_path / "none")
    assert "MPC on the observation ran on" in plain
    assert "re-plans" not in plain


def test_a_card_says_which_prices_are_sourced(recorded, tmp_path):
    text = cards.card(TASK, INPUTS, records=recorded, manifests=tmp_path / "none")
    scored = tg.make(TASK)[1]
    assert f"| `zone_price` | {scored.zone_price:g} | kJ/s |" in text
    assert "a second outside the zone | ours, not sourced |" in text
    assert "| the job's own unit |" in text
    assert "1 of 2 prices have a published source." in text
    assert "A task waits until every one does" in text


def test_a_card_names_the_owner_who_let_a_price_stay_unsourced(recorded, tmp_path):
    """Contract: the owner may let a task freeze with a price unsourced; its card
    then says who decided and when, in place of saying the task waits."""
    inputs = {**INPUTS, "unsourced_accepted": "owner, 2026-11-29"}
    text = cards.card(TASK, inputs, records=recorded, manifests=tmp_path / "none")
    assert "1 of 2 prices have a published source." in text
    assert "The rest stay unsourced (owner, 2026-11-29)." in text
    assert "A task waits until every one does" not in text


def test_a_card_names_the_stack_its_lines_were_recorded_on(recorded, tmp_path):
    """Contract (owner, 2026-11-30): a record and its card name the Python and the
    JAX its lines ran on; a record that does not say gives no such sentence."""
    text = cards.card(TASK, INPUTS, records=recorded, manifests=tmp_path / "none")
    assert "recorded on Python" not in text
    rec = json.loads((recorded / f"{TASK}.json").read_text())
    for line in rec["lines"].values():
        line["stack"] = {"python": "3.14.10", "jax": "0.11.2"}
    (recorded / f"{TASK}.json").write_text(json.dumps(rec))
    text = cards.card(TASK, INPUTS, records=recorded, manifests=tmp_path / "none")
    assert "Every line was recorded on Python 3.14.10 and JAX 0.11.2." in text
    rec["lines"]["mpc"]["stack"] = {"python": "3.13.18", "jax": "0.6.2"}
    (recorded / f"{TASK}.json").write_text(json.dumps(rec))
    text = cards.card(TASK, INPUTS, records=recorded, manifests=tmp_path / "none")
    assert "The lines were recorded on Python 3.14.10 and JAX 0.11.2 (" in text
    assert "MPC on the observation: Python 3.13.18 and JAX 0.6.2" in text


def test_a_card_says_how_its_version_came_to_be_under_its_status(recorded, tmp_path):
    """Contract (owner, 2026-12-01): a version no release shipped keeps its
    number when it changes, and its card says so where it gives its status."""
    note = "Frozen again in place on 2026-12-01, on its measured noise floor."
    plain = cards.card(TASK, INPUTS, records=recorded, manifests=tmp_path / "none")
    text = cards.card(
        TASK, {**INPUTS, "history": note}, records=recorded, manifests=tmp_path / "none"
    )
    assert note not in plain
    assert note in text.split("## The job")[0]


def test_the_gymnasium_id_appears_once_frozen(recorded, tmp_path):
    before = cards.card(TASK, INPUTS, records=recorded, manifests=tmp_path / "none")
    assert "TargetGym/compressor_surge-v1" not in before
    manifests = tmp_path / "frozen"
    manifests.mkdir()
    entry = {**v1.manifest(TASK), "frozen": "2026-12-01", "commit": "fedcba9876"}
    (manifests / f"{TASK}.json").write_text(json.dumps(entry))
    after = cards.card(TASK, INPUTS, records=recorded, manifests=manifests)
    assert "Frozen as `TargetGym/compressor_surge-v1` on 2026-12-01" in after
    assert 'gymnasium.make("TargetGym/compressor_surge-v1")' in after


def test_the_baselines_give_each_scenario_a_column(recorded, tmp_path):
    """The task's scenarios in its order, beside the saving and its interval; a
    line not recorded leaves every cell empty."""
    text = cards.card(TASK, INPUTS, records=recorded, manifests=tmp_path / "none")
    assert (
        "| Baseline | J (kJ a step) | Saving | Interval | `normal` | `slow_approach` "
        "| `fast_approach` | Trips |\n|---|---|---|---|---|---|---|---|\n" in text
    )
    assert "| PPO, 30 runs | not recorded | | | | | | |\n" in text


@pytest.mark.parametrize(
    "drop",
    [lambda rows: rows[1].pop("saving"), lambda rows: rows.pop(1)],
    ids=["a row without its saving", "a scenario without its row"],
)
def test_a_line_lacking_a_scenarios_saving_is_refused(recorded, tmp_path, drop):
    """The card shows the saving the record holds and computes none itself,
    though the row's costs would give it."""
    path = recorded / f"{TASK}.json"
    rec = json.loads(path.read_text())
    drop(rec["lines"]["mpc"]["scenarios"])  # the MPC's slow_approach row
    path.write_text(json.dumps(rec))
    with pytest.raises(SystemExit, match="mpc on slow_approach"):
        cards.card(TASK, INPUTS, records=recorded, manifests=tmp_path / "none")


#: The fixture's record has the expert at J = 3 and the MPC at 3 (1 - 0.123) =
#: 2.631. These terms sum to both, and the MPC's saving of 0.369 is twice the
#: plan's 0.738 and minus the effluent's -0.369 (it pays more effluent).
BREAKDOWN = {
    "source": "a probe on four cores at 0123456789",
    "terms": {
        "Plan not taken": {"expert": 2.0, "mpc": 1.262},
        "Effluent": {"expert": 1.0, "mpc": 1.369},
    },
}


def test_a_breakdown_shows_each_terms_share_of_the_saving(recorded, tmp_path):
    plain = cards.card(TASK, INPUTS, records=recorded, manifests=tmp_path / "none")
    text = cards.card(
        TASK,
        {**INPUTS, "breakdown": BREAKDOWN},
        records=recorded,
        manifests=tmp_path / "none",
    )
    header = (
        "| Term | Expert (the frozen reference) | MPC on the observation "
        "| Share of the saving |"
    )
    rows = [
        header,
        "|---|---|---|---|",
        "| Plan not taken | 2 | 1.262 | +200.0 % |",
        "| Effluent | 1 | 1.369 | -100.0 % |",
        "| Total | 3 | 2.631 | +100.0 % |",
    ]
    assert "\n".join(rows) in text
    assert BREAKDOWN["source"] in text
    # Under the baselines, before the prices; a card without one has none.
    assert text.index("## Baselines") < text.index(header) < text.index("## Prices")
    assert "Share of the saving" not in plain


@pytest.mark.parametrize(
    "terms, says",
    [
        # The MPC's terms sum to 2.7, 2.6 % over its recorded J of 2.631.
        (
            {
                "Plan": {"expert": 2.0, "mpc": 1.262},
                "Effl": {"expert": 1.0, "mpc": 1.438},
            },
            "sum to 2.7",
        ),
        ({"Plan": {"expert": 3.0, "sac": 1.0}}, "sac"),  # SAC is not recorded
        ({"Plan": {"expert": 3.0, "mpc": 2.631, "nothing": 111.0}}, "one other line"),
    ],
    ids=["a total the record lacks", "a line the record lacks", "two lines"],
)
def test_a_breakdown_the_record_does_not_bear_out_is_refused(
    recorded, tmp_path, terms, says
):
    inputs = {**INPUTS, "breakdown": {"source": "a probe", "terms": terms}}
    with pytest.raises(SystemExit, match=says):
        cards.card(TASK, inputs, records=recorded, manifests=tmp_path / "none")


def test_a_breakdown_of_a_line_a_later_job_records_waits_for_it(recorded, tmp_path):
    # A record is made in steps (scripts/record_v1.py): nothing and expert
    # first, the MPC's episodes assembled later. A breakdown on the MPC is no
    # error before then; the card says it follows once the line is recorded.
    terms = {"Plan not taken": {"expert": 3.0, "sac": 1.0}}
    inputs = {**INPUTS, "breakdown": {"source": "a probe", "terms": terms}}
    text = cards.card(
        TASK, inputs, records=recorded, manifests=tmp_path / "none", pending={"sac"}
    )
    assert "follows once SAC, 30 runs is recorded" in text
    assert "Share of the saving" not in text


def test_the_records_card_step_waits_for_a_breakdown_line_still_to_come(
    recorded, tmp_path, monkeypatch
):
    # The lines step wrote no card on distillation, whose breakdown is the MPC's
    # (2026-12-29): it refused the MPC its later job records.
    record_v1 = importlib.import_module("record_v1")
    rec = json.loads((recorded / f"{TASK}.json").read_text())
    del rec["lines"]["mpc"]
    (recorded / f"{TASK}.json").write_text(json.dumps(rec))
    monkeypatch.setattr(cards, "CARDS", tmp_path / "cards")
    (tmp_path / "cards").mkdir()
    inputs = {**INPUTS, "breakdown": BREAKDOWN}
    (tmp_path / "cards" / f"{TASK}.json").write_text(json.dumps(inputs))
    path = record_v1.write_card(TASK, rec, root=recorded)
    assert "follows once MPC on the observation is recorded" in path.read_text()


def test_a_breakdown_of_a_line_run_on_fewer_seeds_takes_the_expert_on_them(
    recorded, tmp_path
):
    """A line run on fewer seeds (record_v1.LINE_SEEDS) is compared with the
    expert on its own windows, as its saving is: the expert's column sums to
    the line's J_reference there, not to the expert's J over every seed."""
    path = recorded / f"{TASK}.json"
    rec = json.loads(path.read_text())
    # On seeds 200 and 201 the expert costs 3.5; over every seed, 3.
    rec["lines"]["mpc"].update(seeds=[200, 201], J_reference=3.5)
    path.write_text(json.dumps(rec))
    on_its_seeds = {
        "Plan not taken": {"expert": 2.5, "mpc": 1.262},
        "Effluent": {"expert": 1.0, "mpc": 1.369},
    }
    inputs = {**INPUTS, "breakdown": {"source": "a probe", "terms": on_its_seeds}}
    text = cards.card(TASK, inputs, records=recorded, manifests=tmp_path / "none")
    assert "| Total | 3.5 | 2.631 | +100.0 % |" in text
    assert (
        "Both columns are on seeds 200 to 201, the ones MPC on the observation "
        "ran on." in text
    )
    with pytest.raises(SystemExit, match="sum to 3,"):
        cards.card(
            TASK,
            {**INPUTS, "breakdown": BREAKDOWN},
            records=recorded,
            manifests=tmp_path / "none",
        )


@pytest.mark.parametrize(
    "allotted, says",
    [
        ({}, "in 1234.5 s on 192 cores (cpu,"),
        ({"allotted": None}, "in 1234.5 s on 192 cores (cpu,"),
        (
            {"allotted": 8},
            "in 1234.5 s on 8 CPUs allotted by labd, of the 192 it could run on (cpu,",
        ),
    ],
)
def test_a_card_says_the_cpus_labd_allotted_a_training_run(
    recorded, tmp_path, allotted, says
):
    """Contract (pilot, 2026-12-07): a learned line's sentence gives the CPUs
    labd allotted its training job beside the CPUs it could run on; a run with no
    allotment, or recorded before runs said, gives the CPUs it could run on."""
    path = recorded / f"{TASK}.json"
    rec = json.loads(path.read_text())
    machine = {"cpu": "x86_64", "cores": 192, "jax": "0.11.2", "backend": "cpu"}
    training = {"algorithm": "PPO", "library": "ajax", "version": "0.4.0"}
    training |= {"runs": 30, "steps": 204_800, "training_seconds": 1234.5}
    training["machine"] = machine | allotted
    rec["lines"]["ppo"] = _line(-2.0, -3.0, -1.0, PER["nothing"])
    rec["lines"]["ppo"]["training"] = training
    path.write_text(json.dumps(rec))
    text = cards.card(TASK, INPUTS, records=recorded, manifests=tmp_path / "none")
    assert says in text


def test_a_price_that_is_no_parameter_is_refused(recorded, tmp_path):
    wrong = {**INPUTS, "prices": [{"field": "no_such", "trades": "-", "unit": "-"}]}
    with pytest.raises(SystemExit, match="no_such"):
        cards.card(TASK, wrong, records=recorded, manifests=tmp_path / "none")


@pytest.mark.parametrize("source", sorted(cards.CARDS.glob("*.json")), ids=str)
def test_every_card_is_current(source):
    text = cards.card(source.stem, json.loads(source.read_text()))
    assert source.with_suffix(".md").read_text() == text, (
        "run scripts/generate_cards.py"
    )


@pytest.mark.parametrize(
    "credit, says",
    [
        (False, "charged once for what the store lost (`stored_value`)"),
        (True, "charged once for what the store lost and credited for what it gained"),
    ],
)
def test_a_card_says_the_stores_charge_and_its_credit(
    recorded, tmp_path, monkeypatch, credit, says
):
    """A task whose evaluation charges a store's edges, crediting it or not."""
    from target_gym import evaluation

    charged = evaluation.Evaluation(edge_charge="stored_value", edge_credit=credit)
    monkeypatch.setattr(evaluation, "of", lambda spec: charged)
    text = cards.card(TASK, INPUTS, records=recorded, manifests=tmp_path / "none")
    assert says in text


def test_a_card_says_a_runs_end_charge(monkeypatch):
    """A task scored on runs whose protocol charges the run's end, crediting
    what it gained: the reactor's boron since PR 329, or not."""
    import dataclasses

    from target_gym import scoring_runs

    base = scoring_runs.PROTOCOLS["reactor"]
    for credit, says in ((True, "credited for what it gained"), (False, "lost (`")):
        charged = dataclasses.replace(
            base, edge_charge="stored_value", edge_credit=credit
        )
        monkeypatch.setitem(scoring_runs.PROTOCOLS, "reactor", charged)
        text = cards._scoring_text(v1.manifest("reactor")["scoring"], "$")
        assert "a 7-day run of 20160 steps" in text and says in text
        assert ("credited" in text) == credit


def test_a_card_says_which_steps_a_burn_in_leaves_unscored():
    """An evaluation that skips its first steps and reads the rest (the kiln's
    hour of burn-in, 120 of 700 steps) says so, and does not claim the whole
    episode; one that skips none reads the whole episode."""
    scoring = {
        "evaluation": {"unscored_steps": 120, "scored_steps": None},
        "run": None,
        "seeds": list(range(200, 210)),
    }
    text = cards._scoring_text(scoring, "EUR")
    assert "whole episode" not in text
    assert "after its first 120 steps" in text
    scoring["evaluation"]["unscored_steps"] = 0
    assert "each whole episode" in cards._scoring_text(scoring, "EUR")


# --- the docs audit of 2026-12-25 (docs-ux stream, approved by the owner) ----


def test_a_card_says_the_score_is_the_saving_over_the_reference(
    recorded, tmp_path, monkeypatch
):
    """Contract: ``tg.score`` divides by the reference's cost, so a card says the
    saving is over the reference; where the reference is a ladder rung (this
    task's), it says the rung differs from the shipped expert, and where it is
    the shipped expert it says that instead."""
    text = cards.card(TASK, INPUTS, records=recorded, manifests=tmp_path / "none")
    assert "the saving over the reference, 1 - J / J_reference" in text
    assert "saving over the expert" not in text
    assert "differs from the shipped expert" in text

    real = reference.load(TASK)
    monkeypatch.setattr(reference, "load", lambda task: {**real, "kind": "expert"})
    text = cards.card(TASK, INPUTS, records=recorded, manifests=tmp_path / "none")
    assert "The reference is the task's shipped expert" in text
    assert "differs from the shipped expert" not in text


def test_a_card_says_how_many_episodes_its_trips_are_counted_of(recorded, tmp_path):
    """Contract: the Trips column counts the episodes with a trip, over every
    scenario and seed a line ran, and over its runs for a learned line; the card
    gives each line's total. The fixture's task has 3 scenarios and the scoring
    seeds are 10, so a line on every seed ran 30 episodes; the MPC on 4 seeds,
    12; PPO's 30 runs on every seed, 900."""
    text = cards.card(TASK, INPUTS, records=recorded, manifests=tmp_path / "none")
    assert (
        "The Trips column counts the episodes in which a line tripped at least "
        "once, of 30 for a line on every seed (3 scenarios of 10 seeds)." in text
    )
    path = recorded / f"{TASK}.json"
    rec = json.loads(path.read_text())
    rec["lines"]["mpc"]["seeds"] = [200, 201, 202, 203]
    rec["lines"]["ppo"] = _line(-2.0, -3.0, -1.0, PER["nothing"])
    machine = {"cpu": "x86_64", "cores": 8, "jax": "0.11.2", "backend": "cpu"}
    rec["lines"]["ppo"]["training"] = {
        "algorithm": "PPO",
        "library": "ajax",
        "version": "0.5.0",
        "runs": 30,
        "steps": 204_800,
        "training_seconds": 375.0,
        "machine": machine,
    }
    path.write_text(json.dumps(rec))
    text = cards.card(TASK, INPUTS, records=recorded, manifests=tmp_path / "none")
    assert (
        "of 30 for a line on every seed (3 scenarios of 10 seeds), of 12 for MPC on "
        "the observation (its 4 seeds) and of 900 for PPO (30 runs on every seed)."
        in text
    )


def test_a_line_on_fewer_seeds_marks_its_cost_and_gives_the_experts_there(
    recorded, tmp_path
):
    """Contract: a line run on fewer seeds is compared with the expert on those
    seeds, so its J cell says which seeds it is on and the card gives the
    expert's J there, the cost its saving is taken against. Here the expert
    costs 3.5 on seeds 200 to 203, against 3 over every seed."""
    path = recorded / f"{TASK}.json"
    rec = json.loads(path.read_text())
    rec["lines"]["mpc"].update(seeds=[200, 201, 202, 203], J_reference=3.5)
    path.write_text(json.dumps(rec))
    text = cards.card(TASK, INPUTS, records=recorded, manifests=tmp_path / "none")
    assert "| MPC on the observation | 2.631 (seeds 200 to 203) | +12.3 % |" in text
    assert "There the expert's J is 3.5." in text
    assert "| Doing nothing (actuators held) | 111 | " in text


def test_a_frozen_card_lists_its_unsourced_prices_under_the_owners_reading(
    recorded, tmp_path
):
    """Contract (owner, 2026-12-25; docs/task-protocol.md): unsourced trade-off
    prices were accepted for the frozen tasks and are listed on each card, so a
    frozen card does not say its task waits for a source."""
    manifests = tmp_path / "frozen"
    manifests.mkdir()
    entry = {**v1.manifest(TASK), "frozen": "2026-12-01", "commit": "fedcba9876"}
    (manifests / f"{TASK}.json").write_text(json.dumps(entry))
    text = cards.card(TASK, INPUTS, records=recorded, manifests=manifests)
    assert "1 of 2 prices have a published source." in text
    assert "A task waits until every one does" not in text
    assert "the owner's reading of 2026-12-25" in text


def test_a_card_says_when_its_record_names_no_stack(recorded, tmp_path):
    """Contract (owner, 2026-11-30, and the audit): a card names the Python and
    the JAX its lines ran on, and says so where the record does not, for every
    line or for the lines that lack it."""
    text = cards.card(TASK, INPUTS, records=recorded, manifests=tmp_path / "none")
    assert "The record does not name the Python and the JAX its lines ran on." in text
    path = recorded / f"{TASK}.json"
    rec = json.loads(path.read_text())
    rec["lines"]["mpc"]["stack"] = {"python": "3.14.10", "jax": "0.11.2"}
    path.write_text(json.dumps(rec))
    text = cards.card(TASK, INPUTS, records=recorded, manifests=tmp_path / "none")
    assert "Every line was recorded" not in text
    assert (
        "The record does not name them for Doing nothing (actuators held) and "
        "Expert (the frozen reference)." in text
    )


def test_a_card_says_a_published_rung_is_the_shipped_expert(tmp_path):
    """Contract (``reference/frozen.py``): a published rung is built from the
    task's registry entry, so it is the controller ``tg.make_expert`` returns.
    The card of a task whose kept rung is published (``wind_turbine``'s, the
    NREL baseline controller) says its reference is the shipped expert, and only
    a recipe rung's card says the reference differs from it."""
    law = reference.load("wind_turbine")["law"]
    assert law.get("published"), "wind_turbine's kept rung is no longer published"
    inputs = {**INPUTS, "prices": []}
    none = tmp_path / "none"
    published = cards.card("wind_turbine", inputs, records=none, manifests=none)
    recipe = cards.card(TASK, inputs, records=none, manifests=none)
    assert "the reference ladder's `published` rung" in published
    assert "also the shipped expert, `tg.make_expert`" in published
    assert "differs from the shipped expert" not in published
    assert "differs from the shipped expert" in recipe


def _with_learned_lines(recorded, settings: dict) -> None:
    """``recorded``'s record with a PPO and a SAC line whose training records
    ``settings``, by algorithm, and stamps no recipe, as the 0.9.0 records do."""
    path = recorded / f"{TASK}.json"
    rec = json.loads(path.read_text())
    machine = {"cpu": "x86_64", "cores": 48, "jax": "0.11.2", "backend": "cpu"}
    for key, algorithm in (("ppo", "PPO"), ("sac", "SAC")):
        rec["lines"][key] = _line(-2.0, -3.0, -1.0, PER["nothing"])
        rec["lines"][key]["training"] = {
            "algorithm": algorithm, "library": "ajax", "version": "0.5.0",
            "runs": 30, "steps": 204_800, "training_seconds": 99.0,
            "machine": machine, "settings": settings[algorithm],
        }  # fmt: skip
    path.write_text(json.dumps(rec))


def test_a_card_says_how_an_unstamped_learned_line_was_trained(recorded, tmp_path):
    """Contract (audit rl-api-1 and rl-api-3, the owner's approval of the
    recommended answers, 2026-12-25): until the learned lines are recorded by
    the next recipe, a card says how they trained. A record that stamps no
    recipe ran target_gym.learned's 0.9.0 recipe: tg.make's single default
    configuration, whole episodes with no edge charge, gamma 0.99, agent seeds
    0 to 29. Each line's normalisation is its recorded settings, and Ajax
    0.5.0's defaults (neither) where the settings are empty."""
    plain = cards.card(TASK, INPUTS, records=recorded, manifests=tmp_path / "none")
    assert "preliminary slice" not in plain
    both = {"normalize_observations": True, "normalize_rewards": True}
    _with_learned_lines(recorded, {"PPO": both, "SAC": {}})
    text = cards.card(TASK, INPUTS, records=recorded, manifests=tmp_path / "none")
    assert "preliminary slice, not a protocol result" in text
    assert "`tg.make`'s single default configuration" in text
    assert "no edge charge" in text and "gamma 0.99" in text
    assert "agent seeds 0 to 29" in text
    assert "PPO normalised observations and rewards" in text
    assert "SAC normalised neither" in text


#: A learned run's recipe as ``learned.train`` stamps it from the next record
#: (rl-stream, 2026-12-26): the training environment in three strings, gamma in
#: the settings with where it came from, and the agent seeds.
RECIPE = {
    "environment": {
        "scenarios": "the score's weights, one draw per episode",
        "reward": "measured",
        "window": "scored, with its edge charge",
    },
    "gamma_basis": "fallback",
    "agent_seeds": list(range(10, 40)),
}


def test_a_card_says_the_recipe_a_learned_line_stamps(recorded, tmp_path):
    """Contract (rl-stream, 2026-12-26): a run that stamps its recipe has its
    environment, its gamma and where that gamma came from, and its agent seeds
    on the card, and is not called a preliminary slice. A fallback gamma says
    it is a fallback, so the card does not present it as a measured rule."""
    both = {"normalize_observations": True, "normalize_rewards": True}
    _with_learned_lines(
        recorded, {"PPO": both | {"gamma": 0.99}, "SAC": both | {"gamma": 0.99}}
    )
    path = recorded / f"{TASK}.json"
    rec = json.loads(path.read_text())
    for key in ("ppo", "sac"):
        rec["lines"][key]["training"] |= RECIPE
    path.write_text(json.dumps(rec))
    text = cards.card(TASK, INPUTS, records=recorded, manifests=tmp_path / "none")
    assert "preliminary slice" not in text
    assert "the score's weights, one draw per episode" in text
    assert "reward: measured" in text
    assert "window: scored, with its edge charge" in text
    assert "gamma is 0.99, a fallback" in text
    assert "agent seeds 10 to 39" in text
    assert "SAC normalised observations and rewards" in text


def _learned(recorded, **extra):
    """The fixture's record with a PPO line trained as ``learned.train`` says,
    its training dict carrying ``extra``, the line ``trip_split`` if given and
    the line's other kept keys from ``line``."""
    path = recorded / f"{TASK}.json"
    rec = json.loads(path.read_text())
    machine = {"cpu": "x86_64", "cores": 8, "jax": "0.11.2", "backend": "cpu"}
    training = {"algorithm": "PPO", "library": "ajax", "version": "0.9.0"}
    training |= {"runs": 30, "steps": 204_800, "training_seconds": 375.0}
    training["machine"] = machine
    split = extra.pop("trip_split", None)
    kept = extra.pop("line", {})
    training |= extra
    rec["lines"]["ppo"] = _line(-2.0, -3.0, -1.0, PER["nothing"]) | kept
    rec["lines"]["ppo"]["training"] = training
    if split is not None:
        rec["lines"]["ppo"]["trip_split"] = split
    path.write_text(json.dumps(rec))


# Contract (pilot, 2026-12-28, the card code agreed with post-tag-cleanup): beside
# a learned headline the card gives the saving on the seed pairs where neither
# side tripped (the record's ``trip_split.saving_trip_free``, labelled as chosen
# by the outcome) and which training runs diverged (``diverged_runs``). A record
# from before either was kept says neither.


def test_a_card_gives_a_learned_lines_trip_free_saving_and_its_diverged_runs(
    recorded, tmp_path
):
    _learned(
        recorded,
        diverged_runs=[3, 4, 24],
        trip_split={"saving_trip_free": -1.249, "policy_trip_share": 0.076},
    )
    text = cards.card(TASK, INPUTS, records=recorded, manifests=tmp_path / "none")
    assert (
        "On the seed pairs where neither PPO nor the reference tripped, PPO saves "
        "-124.9 % (descriptive: those pairs are chosen by the outcome)." in text
    )
    assert (
        "3 of PPO's 30 runs diverged (runs 3, 4 and 24): their actions went NaN."
        in text
    )


def test_a_card_says_when_no_learned_run_diverged(recorded, tmp_path):
    _learned(recorded, diverged_runs=[])
    text = cards.card(TASK, INPUTS, records=recorded, manifests=tmp_path / "none")
    assert "None of PPO's 30 runs diverged." in text


def test_a_card_from_an_older_record_says_neither(recorded, tmp_path):
    _learned(recorded)
    text = cards.card(TASK, INPUTS, records=recorded, manifests=tmp_path / "none")
    assert "diverged" not in text and "neither PPO nor the reference" not in text
    assert "times as far" not in text


# Contract (pilot, 2026-12-28): beside a learned line's actuator ratios
# (``travel_ratio``, ``reversal_ratio``) the card gives how many runs the ratios
# read, from ``ratio_runs_dropped``: the diverged runs left out of both ratios.
# A record from before that count, whose ratios a diverged run made NaN, says
# the ratios are not finite rather than printing nan.


def test_a_card_gives_the_actuator_ratios_and_the_runs_left_out(recorded, tmp_path):
    line = {"travel_ratio": 3.81, "reversal_ratio": 0.49, "ratio_runs_dropped": 2}
    _learned(recorded, line=line)
    text = cards.card(TASK, INPUTS, records=recorded, manifests=tmp_path / "none")
    assert (
        "PPO moved the actuators 3.81 times as far as the reference and changed "
        "direction 0.49 times as often, over 28 of the 30 runs: the 2 diverged runs "
        "are left out of both ratios." in text
    )


def test_a_card_says_the_ratios_read_every_run_when_none_is_left_out(
    recorded, tmp_path
):
    line = {"travel_ratio": 3.81, "reversal_ratio": 0.49, "ratio_runs_dropped": 0}
    _learned(recorded, line=line)
    text = cards.card(TASK, INPUTS, records=recorded, manifests=tmp_path / "none")
    assert "0.49 times as often, over all 30 runs." in text


def test_a_card_says_an_older_records_nan_ratios_are_not_finite(recorded, tmp_path):
    _learned(recorded, line={"travel_ratio": float("nan"), "reversal_ratio": 0.5})
    text = cards.card(TASK, INPUTS, records=recorded, manifests=tmp_path / "none")
    assert (
        "PPO's actuator ratios are not finite: a diverged run's NaN actions reach "
        "both ratios, and the record predates leaving diverged runs out." in text
    )
    assert "nan" not in text
