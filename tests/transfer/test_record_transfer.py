"""``scripts/record_transfer.py`` on tasks the lens program records.

Contract (pilot, lens program Rulings revised, items 2 and 3, 2026-12-07):

- with no v1 record, a record runs the reference, and adds the shipped expert
  as its own line only when the reference is not the expert (its rung is not
  ``"expert"``); the merged record leaves out ``v1_parts``;
- ``--method auto`` works where the task's AUTO picks a refined method
  (``rqmc+anti``, ``rqmc+kl``): each plant's gap is paired with the design on
  the same points, so per scenario the gap is the plant's value less the
  design's (a difference of means over common episodes);
- a merged record names the transfer parts it was run on (catalogue, hidden
  plants, frozen reference), so ``transfer.report.stale`` can tell when the
  tree moves past it, and refuses parts run on different settings (audit
  items s2r-23 and s2r-19, 2026-12-25);
- transfer v2 (audit items s2r-5, s2r-7, s2r-8, s2r-9 and s2r-17, owner's
  answer "Rebuild as transfer v2", 2026-12-25): each line other than the
  reference has, per split and level, each plant's saving over the reference
  on that plant from their aligned blocks, the family saving with a Student t
  interval over the plants, the interval conditional on these plants, the
  median plant's order-statistic interval and the worst of the plants; every
  line has its worst trip rate by plant and scenario; the trip gate reads the
  reference's worst plant in its worst scenario on the level 1 dev plants;
  the catalogue page prints the record's numbers;
- a line run on the host episode by episode (the observation-only MPC, audit
  item s2r-15) is a study apart from the record: ``episode`` runs one
  episode of a line on one plant, scenario and seed, the same cost the
  certified evaluator gives that episode; ``study`` pairs each plant's
  episodes with the reference's on the same seeds, per split, level and
  scenario, into ``data/transfer/studies/<line>/<task>.json``, labelled
  exploratory, and refuses a plant whose seeds the reference lacks.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]


@pytest.fixture
def script(tmp_path, monkeypatch):
    """The script, its data folder holding the package data but no v1 records."""
    spec = importlib.util.spec_from_file_location(
        "record_transfer", ROOT / "scripts" / "record_transfer.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    (tmp_path / "v1_records").mkdir()
    monkeypatch.setattr(mod, "DATA", tmp_path)
    return mod


@pytest.mark.parametrize("task, expert", [("cstr", True), ("reactor", False)])
def test_with_no_v1_record_the_expert_is_a_line_unless_it_is_the_reference(
    script, task, expert
):
    # cstr's reference is a frozen PI rung; the reactor's is its shipped expert.
    assert ("expert" in script.lines(task, nulls=False)) == expert
    assert "reference" in script.lines(task, nulls=False)


def _part(task):
    plant = {
        "index": 0,
        "value": {"mean": 2.0, "se": 0.1, "trip_rate": 0.0, "episodes": 8},
        "gap": {"mean": 1.0, "se": 0.05, "trip_rate": 0.0, "episodes": 8},
    }
    line = {"design": {"mean": 1.0, "se": 0.1, "trip_rate": 0.0}, "plants": [plant]}
    return {
        "task": task, "split": "dev", "level": 1, "method": "mc", "episodes": 8,
        "replicates": 8, "seed": 0, "lines": {"reference": line},
    }  # fmt: skip


def test_with_no_v1_record_the_merged_record_has_no_v1_parts(script, tmp_path):
    parts = tmp_path / "parts"
    parts.mkdir()
    (parts / "cstr__dev_1.json").write_text(json.dumps(_part("cstr")))
    script.merge(argparse.Namespace(task="cstr", parts=str(parts)))
    record = json.loads((tmp_path / "transfer" / "cstr.json").read_text())
    assert "v1_parts" not in record
    assert record["splits"]["dev"]["1"]["reference"]["gap_median"] == 1.0


def test_the_merged_record_names_the_transfer_parts_it_was_run_on(script, tmp_path):
    from target_gym.transfer import report

    parts = tmp_path / "parts"
    parts.mkdir()
    # four_tank: an Extra task with no v1 manifest, so only transfer parts count
    (parts / "four_tank__dev_1.json").write_text(json.dumps(_part("four_tank")))
    script.merge(argparse.Namespace(task="four_tank", parts=str(parts)))
    record = json.loads((tmp_path / "transfer" / "four_tank.json").read_text())
    assert record["transfer_parts"] == report.parts("four_tank")
    assert report.stale("four_tank", record) == []


def test_merge_refuses_parts_run_on_different_settings(script, tmp_path):
    parts = tmp_path / "parts"
    parts.mkdir()
    first, second = _part("cstr"), {**_part("cstr"), "level": 2, "episodes": 16}
    (parts / "cstr__dev_1.json").write_text(json.dumps(first))
    (parts / "cstr__dev_2.json").write_text(json.dumps(second))
    with pytest.raises(SystemExit, match="different settings"):
        script.merge(argparse.Namespace(task="cstr", parts=str(parts)))
    assert not (tmp_path / "transfer" / "cstr.json").exists()


@pytest.mark.medium
def test_auto_records_a_task_whose_auto_is_a_refined_method(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "record_transfer", ROOT / "scripts" / "record_transfer.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    args = argparse.Namespace(
        task="hvac", split="dev", level=1, method="auto", episodes=16,
        replicates=8, seed=0, out=str(tmp_path), lines="reference", tag="",
    )  # fmt: skip
    mod.run(args)
    part = json.loads((tmp_path / "hvac__dev_1.json").read_text())
    line = part["lines"]["reference"]
    assert len(line["plants"]) == 8
    for p in line["plants"]:
        for s, d in line["design"]["scenarios"].items():
            v, g = p["value"]["scenarios"][s]["mean"], p["gap"]["scenarios"][s]["mean"]
            # float32 sums over 16 episodes of up to ~3 000 steps each
            assert g == pytest.approx(v - d["mean"], rel=1e-4, abs=1e-6)


def _scenario_row(blocks, trip_rate=0.0):
    b = np.asarray(blocks, float)
    return {
        "mean": float(b.mean()), "se": float(b.std(ddof=1) / np.sqrt(b.size)),
        "trip_rate": trip_rate, "episodes": 64, "method": "rqmc",
        "df": b.size - 1, "blocks": b.tolist(),
    }  # fmt: skip


def _plant_row(task, blocks, trips=()):
    """A plant's value: the same blocks in every scenario of ``task``, so
    the suite's blocks are these too; ``trips`` maps scenarios to rates."""
    from target_gym import certified

    trips = dict(trips)
    shares = certified.weights(task)
    scenarios = {s: _scenario_row(blocks, trips.get(s, 0.0)) for s in shares}
    return {
        "mean": float(np.mean(blocks)), "se": 0.0, "episodes": 64 * len(shares),
        "trip_rate": sum(shares[s] * trips.get(s, 0.0) for s in shares),
        "method": "rqmc", "scenarios": scenarios,
    }  # fmt: skip


#: The expert costs c times the reference on plant i, block for block: its
#: saving there is 1 - c exactly, 0.5 down to -0.2 in steps of 0.1.
COSTS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2)
REFERENCE = (2.0, 2.0, 4.0, 4.0)


def _v2_part(task, trip_plant=3, trip_scenario="cooling_loss", rate=0.2):
    def line(scale, trips=lambda i: ()):
        plants = [{"index": i, "value": _plant_row(task, np.multiply(c, REFERENCE),
                                                   trips(i)),
                   "gap": _plant_row(task, (0.0, 0.0, 0.0, 0.0))}
                  for i, c in enumerate(scale)]  # fmt: skip
        return {"design": _plant_row(task, REFERENCE), "plants": plants}

    def ref_trips(i):
        return {trip_scenario: rate} if i == trip_plant else {}

    return {
        "task": task, "split": "dev", "level": 1, "method": "rqmc", "episodes": 64,
        "replicates": 4, "seed": 0,
        "lines": {"reference": line([1.0] * 8, ref_trips), "expert": line(COSTS)},
    }  # fmt: skip


@pytest.fixture
def merged(script, tmp_path):
    parts = tmp_path / "parts"
    parts.mkdir()
    (parts / "cstr__dev_1.json").write_text(json.dumps(_v2_part("cstr")))
    script.merge(argparse.Namespace(task="cstr", parts=str(parts)))
    return json.loads((tmp_path / "transfer" / "cstr.json").read_text())


def test_each_plants_saving_pairs_its_blocks_with_the_reference(merged):
    expert = merged["splits"]["dev"]["1"]["expert"]
    for plant, c in zip(expert["plants"], COSTS):
        assert plant["saving"]["saving"] == pytest.approx(1 - c)
        assert plant["saving"]["se"] == pytest.approx(0.0, abs=1e-12)
        assert plant["saving"]["df"] == 3  # four replicates


def test_the_family_saving_is_a_t_interval_over_the_eight_plants(merged):
    # Savings 0.5 down to -0.2: mean 0.15, sd 0.1 sqrt(6) = 0.244949, se
    # 0.0866025; t(0.975, 7) = 2.364624, half-width 0.204782.
    saving = merged["splits"]["dev"]["1"]["expert"]["saving"]
    assert saving["mean"] == pytest.approx(0.15)
    assert saving["df"] == 7
    assert saving["se"] == pytest.approx(0.1 * np.sqrt(6) / np.sqrt(8))
    assert saving["low"] == pytest.approx(0.15 - 0.204782, abs=1e-6)
    assert saving["high"] == pytest.approx(0.15 + 0.204782, abs=1e-6)
    # Each plant's saving is exact on its blocks: no Monte Carlo error.
    conditional = merged["splits"]["dev"]["1"]["expert"]["saving_conditional"]
    assert conditional["se"] == pytest.approx(0.0, abs=1e-12)


def test_the_median_and_worst_plants_savings(merged):
    expert = merged["splits"]["dev"]["1"]["expert"]
    # Sorted savings -0.2 ... 0.5: median 0.15, [x(2), x(7)] = [-0.1, 0.4]
    # covering the family's median with 1 - 18 / 256.
    assert expert["saving_median"] == pytest.approx(
        {"median": 0.15, "low": -0.1, "high": 0.4, "coverage": 1 - 18 / 256}
    )
    worst = expert["saving_worst"]
    assert (worst["saving"], worst["plant"]) == (pytest.approx(-0.2), 7)
    assert worst["confidence"] == 0.9
    assert worst["quantile"] == pytest.approx(1 - 0.1 ** (1 / 8))


def test_the_trip_gate_reads_the_worst_plant_in_its_worst_scenario(merged):
    # Plant 3 trips on 20 % of cooling_loss's episodes, 5 % of operating time:
    # a weighted rate of 1 %, under 1 in 30, yet the gate fails.
    reference = merged["splits"]["dev"]["1"]["reference"]
    want = {"worst": 0.2, "plant": 3, "scenario": "cooling_loss"}
    assert reference["trips"] == want
    assert merged["gates"]["reference_trips"] == want
    assert merged["gates"]["trips_pass"] is False
    assert merged["splits"]["dev"]["1"]["expert"]["trips"]["worst"] == 0.0


def test_the_page_prints_the_records_savings_and_trips(merged):
    from target_gym.transfer.report import section, share

    text = section("cstr", merged)
    saving = merged["splits"]["dev"]["1"]["expert"]["saving"]
    median = merged["splits"]["dev"]["1"]["expert"]["saving_median"]
    [row] = [x for x in text.splitlines() if x.startswith("| dev | 1 | `expert`")]
    for x in (saving["mean"], saving["low"], saving["high"], median["median"],
              median["low"], median["high"], -0.2):  # fmt: skip
        assert share(x) in row
    assert "20 % of `cooling_loss`'s episodes on plant 3" in text


def _episodes(
    folder, task, line, costs_by_plant, scenario="normal", seeds=(200, 201, 202, 203)
):
    for i, costs in enumerate(costs_by_plant):
        for seed, cost in zip(seeds, costs, strict=True):
            row = {"task": task, "line": line, "split": "dev", "level": 1,
                   "plant": i, "scenario": scenario, "seed": seed,
                   "cost": float(cost), "trip": 0}  # fmt: skip
            name = f"{task}__{line}__dev_1__p{i}__{scenario}__{seed}.json"
            (folder / name).write_text(json.dumps(row))


def test_a_study_pairs_each_plants_episodes_with_the_reference(script, tmp_path):
    # The MPC costs c times the reference on plant i, seed for seed: its
    # saving there is 1 - c, and over the plants the family figures of the
    # merge test (mean 0.15, t interval half-width 0.204782 on 7 df).
    folder = tmp_path / "episodes"
    folder.mkdir()
    _episodes(folder, "cstr", "reference", [REFERENCE] * 8)
    _episodes(folder, "cstr", "mpc", [np.multiply(c, REFERENCE) for c in COSTS])
    script.study(argparse.Namespace(task="cstr", line="mpc", episodes=str(folder)))
    study = json.loads(
        (tmp_path / "transfer" / "studies" / "mpc" / "cstr.json").read_text()
    )
    assert study["exploratory"] is True
    normal = study["splits"]["dev"]["1"]["normal"]
    assert normal["seeds"] == [200, 201, 202, 203]
    for plant, c in zip(normal["plants"], COSTS):
        assert plant["saving"]["saving"] == pytest.approx(1 - c)
        assert plant["saving"]["df"] == 3
    assert normal["saving"]["mean"] == pytest.approx(0.15)
    assert normal["saving"]["high"] == pytest.approx(0.15 + 0.204782, abs=1e-6)
    assert normal["saving_worst"]["plant"] == 7


def test_a_study_refuses_a_plant_whose_seeds_the_reference_lacks(script, tmp_path):
    folder = tmp_path / "episodes"
    folder.mkdir()
    _episodes(folder, "cstr", "reference", [REFERENCE] * 8)
    _episodes(folder, "cstr", "mpc", [REFERENCE] * 8)
    (folder / "cstr__reference__dev_1__p3__normal__203.json").unlink()
    with pytest.raises(SystemExit, match="plant 3"):
        script.study(argparse.Namespace(task="cstr", line="mpc", episodes=str(folder)))


@pytest.mark.medium  # one host episode and one compiled episode of cstr
def test_an_episode_costs_what_the_certified_evaluator_gives_it(script, tmp_path):
    import target_gym as tg
    from target_gym import certified, transfer

    a = argparse.Namespace(
        task="cstr", line="reference", split="dev", level=1, plant=2,
        scenario="normal", seed=200, out=str(tmp_path), checkpoints=None,
    )  # fmt: skip
    script.episode(a)
    [path] = tmp_path.glob("cstr__reference__dev_1__p2__normal__200.json")
    row = json.loads(path.read_text())
    plant = transfer.plant(transfer.list_plants("cstr", "dev", 1)[2])
    want = certified.value(
        "cstr", tg.make_reference("cstr"), "normal", plant=plant, seeds=[200]
    )
    # float32 rewards summed step by step and in a scan: a few ulps apart.
    assert row["cost"] == pytest.approx(want.mean, rel=1e-5)
    assert row["trip"] == want.trip_rate


def test_a_job_reports_its_progress_to_labd_where_it_has_a_file(
    script, tmp_path, monkeypatch
):
    # labd reads $LAB_PROGRESS, replaced whole, as {"done": k, "total": n}.
    path = tmp_path / "progress.json"
    monkeypatch.setenv("LAB_PROGRESS", str(path))
    script._progress(3, 8)
    assert json.loads(path.read_text()) == {"done": 3, "total": 8}
    monkeypatch.delenv("LAB_PROGRESS")
    script._progress(4, 8)  # no file to write: nothing happens
    assert json.loads(path.read_text()) == {"done": 3, "total": 8}


# The confirmation's shell (re-audit items reaudit-s2r-2 and -3). Contract:
# ``confirm`` judges nothing unless TEST_SEED is the beacon's seed, so test
# figures from any other seed cannot be judged as the confirmation; ``beacon``
# stores the seed the relays' round gives. Relays are an unmanaged boundary,
# so the test serves the round in place of the network.
def test_confirm_refuses_records_not_made_on_the_beacons_seed(
    script, tmp_path, monkeypatch
):
    path = tmp_path / "claims.json"
    path.write_text(
        json.dumps({"alpha": 0.05, "claims": [], "beacon": {"seed": 12345}})
    )
    monkeypatch.setattr(script, "_claims_path", lambda: path)
    with pytest.raises(SystemExit, match="beacon's seed is 12345"):
        script.confirm(None)


@pytest.mark.medium  # a git repository and its remote in tmp_path
def test_beacon_stores_the_seed_the_relays_round_gives(script, tmp_path, monkeypatch):
    # The round comes from the claims' pushed commit (owner, "Approve both",
    # re-audit round 3, item 2), so the claims are committed and pushed here.
    import hashlib
    import io
    import urllib.request

    from target_gym.transfer import confirmation

    sig = bytes(range(48))
    want = confirmation.beacon_round(1800000000)
    served = {
        "round": want,
        "signature": sig.hex(),
        "randomness": hashlib.sha256(sig).hexdigest(),
    }
    work, git = _repo(tmp_path, 1800000000)
    path = work / "claims.json"
    beacon = {"chain": "c", "round": None, "relays": ["https://a", "https://b"]}
    path.write_text(json.dumps({"beacon": beacon}))
    git("add", "claims.json")
    git("commit", "-q", "-m", "claims")
    git("push", "-q", "origin", "main")
    urls = []

    def fake_urlopen(url, timeout):
        urls.append(url)
        return io.BytesIO(json.dumps(served).encode())

    monkeypatch.setattr(script, "_claims_path", lambda: path)
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    script.beacon(None)
    assert urls == [f"https://a/c/public/{want}", f"https://b/c/public/{want}"]
    assert json.loads(path.read_text())["beacon"]["seed"] == int(
        served["randomness"][:8], 16
    )


# Item 5 on records and pages. Contract: a merged line carries ``shared``
# (c / s2, whether it is a bound, the flag) and ``saturated``, and its page
# row prints the fraction. In the fixture every plant's saving is exact on
# its blocks, so the plants share no noise: c = 0 against s2 = 0.06.
def test_records_and_pages_carry_the_shared_noise_and_saturation(merged):
    from target_gym.transfer.report import section

    expert = merged["splits"]["dev"]["1"]["expert"]
    assert expert["shared"] == {
        "fraction": pytest.approx(0.0, abs=1e-12),
        "bound": False,
        "flag": False,
    }
    assert expert["saturated"] is False
    [row] = [
        x
        for x in section("cstr", merged).splitlines()
        if x.startswith("| dev | 1 | `expert`")
    ]
    assert row.rstrip(" |").endswith("0.00")


# Contract (owner, "Yes, replace for confirmation", 2026-12-26): the claims
# file keeps the test seed the exploratory figures were run on and every one
# of those figures, claimed or not, so they stay traceable once the beacon's
# seed replaces TEST_SEED.
def test_the_claims_file_keeps_the_current_seed_and_every_exploratory_figure(
    script, tmp_path, monkeypatch
):
    from target_gym.transfer.plants import TEST_SEED

    figures = {("cstr", 1, "expert"): {"mean": 0.1, "se": 0.02, "df": 7, "low": 0.05, "high": 0.15},
               ("cstr", 2, "expert"): {"mean": 0.0, "se": 0.02, "df": 7, "low": -0.05, "high": 0.05}}  # fmt: skip
    records = {"cstr": {"transfer_parts": {"catalogue": "x"}}}
    path = tmp_path / "claims.json"
    monkeypatch.setattr(script, "_claims_path", lambda: path)
    monkeypatch.setattr(script, "_current_figures", lambda: (figures, records))
    script.claims(None)
    out = json.loads(path.read_text())
    assert out["test_seed"] == TEST_SEED
    assert [c["key"] for c in out["claims"]] == [["cstr", 1, "expert"]]
    assert sorted(tuple(f["key"]) for f in out["exploratory"]) == sorted(figures)


# Re-audit round 2, item 3 (2026-12-26). Contract: under RQMC each split and
# level's design run sits on draws joint over that split's plants, so the
# record keeps each split and level's design (``designs``) beside the dev
# level-1 one the page reads (``design``).
def test_the_record_keeps_each_split_and_levels_design(script, tmp_path):
    parts = tmp_path / "parts"
    parts.mkdir()
    dev = _v2_part("cstr")
    test = dict(_v2_part("cstr"), split="test")
    for line in test["lines"].values():
        line["design"] = _plant_row("cstr", (3.0, 3.0, 5.0, 5.0))  # mean 4
    (parts / "cstr__dev_1.json").write_text(json.dumps(dev))
    (parts / "cstr__test_1.json").write_text(json.dumps(test))
    script.merge(argparse.Namespace(task="cstr", parts=str(parts)))
    out = json.loads((tmp_path / "transfer" / "cstr.json").read_text())
    assert out["designs"]["dev"]["1"]["reference"]["mean"] == pytest.approx(3.0)
    assert out["designs"]["test"]["1"]["reference"]["mean"] == pytest.approx(4.0)
    assert out["design"]["reference"]["mean"] == pytest.approx(3.0)  # dev, level 1


# Re-audit round 3 (2026-12-26), items 1 and 3. Contract: the confirmation
# judges only data made on the tree as it is: a study, like a record, is
# refused when its transfer parts are stale; and ``confirm`` refuses claims
# whose stored parts differ from the current ones in anything but the test
# seed, which the beacon replaced.
_SAVING = {"mean": 0.1, "se": 0.01, "df": 7, "low": 0.08, "high": 0.12}


@pytest.fixture
def current(tmp_path, monkeypatch):
    """A package data folder holding one current cstr record."""
    from target_gym.transfer import report

    data = tmp_path / "pkg"
    (data / "transfer").mkdir(parents=True)
    monkeypatch.setattr(report, "DATA", data)
    rec = {"task": "cstr", "transfer_parts": report.parts("cstr"),
           "splits": {"test": {"1": {"reference": {}, "expert": {"saving": _SAVING}}}}}  # fmt: skip
    (data / "transfer" / "cstr.json").write_text(json.dumps(rec))
    return data


def test_the_confirmation_refuses_a_stale_study(script, current):
    from target_gym.transfer import report

    study = {"task": "cstr", "line": "mpc",
             "transfer_parts": dict(report.parts("cstr"), operators="old"),
             "splits": {"test": {"1": {"suite": {"saving": _SAVING}}}}}  # fmt: skip
    path = current / "transfer" / "studies" / "mpc" / "cstr.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(study))
    with pytest.raises(SystemExit, match="stale studies"):
        script._current_figures()


def _claims(current, monkeypatch, parts):
    from target_gym.transfer import plants

    monkeypatch.setattr(plants, "TEST_SEED", 99)
    path = current / "transfer" / "confirmation" / "claims.json"
    path.parent.mkdir(parents=True)
    claims = [{"key": ["cstr", 1, "expert"], "low": 0.08, "high": 0.12}]
    path.write_text(json.dumps({"alpha": 0.05, "beacon": {"seed": 99},
                                "parts": {"cstr": parts}, "claims": claims}))  # fmt: skip
    return path


def test_confirm_refuses_claims_made_on_other_parts(script, current, monkeypatch):
    from target_gym.transfer import report

    now = report.parts("cstr")
    _claims(current, monkeypatch, dict(now, hidden="old", test_seed=1))
    (current / "transfer" / "cstr.json").write_text(json.dumps(
        {"task": "cstr", "transfer_parts": report.parts("cstr"),
         "splits": {"test": {"1": {"expert": {"saving": _SAVING}}}}}))  # fmt: skip
    with pytest.raises(SystemExit, match="hidden"):
        script.confirm(None)


def test_confirm_judges_claims_whose_parts_differ_only_by_the_test_seed(
    script, current, monkeypatch
):
    from target_gym.transfer import report

    path = _claims(current, monkeypatch, None)
    fixed = json.loads(path.read_text())
    fixed["parts"]["cstr"] = dict(report.parts("cstr"), test_seed=1)
    path.write_text(json.dumps(fixed))
    (current / "transfer" / "cstr.json").write_text(json.dumps(
        {"task": "cstr", "transfer_parts": report.parts("cstr"),
         "splits": {"test": {"1": {"expert": {"saving": _SAVING}}}}}))  # fmt: skip
    script.confirm(None)
    [r] = json.loads(path.with_name("results.json").read_text())["results"]
    assert r["holds"] is True  # t = 10 on 7 df: p ~ 1e-5, below 0.05


# Re-audit round 3, item 4. Contract: a study pairs plants block by block, by
# seed, so a cell whose plants ran on different seeds is refused.
def test_a_study_refuses_plants_run_on_different_seeds(script, tmp_path):
    eps = tmp_path / "episodes"
    eps.mkdir()
    for plant, seeds in ((0, (0, 1)), (1, (0, 2))):
        for line in ("mpc", "reference"):
            for seed in seeds:
                row = {"line": line, "split": "test", "level": 1, "scenario": "normal",
                       "plant": plant, "seed": seed, "cost": 1.0 + seed, "trip": 0}  # fmt: skip
                (eps / f"cstr__{line}_{plant}_{seed}.json").write_text(json.dumps(row))
    with pytest.raises(SystemExit, match="seeds"):
        script.study(argparse.Namespace(task="cstr", line="mpc", episodes=str(eps)))


# Re-audit round 3, item 6. Contract (transfer-track.md's confirmation plan):
# a study's claim is one per task and level, so a study keeps, beside each
# scenario's cell, a ``suite`` cell: each plant's saving over the task's
# suite, then the family figures over the plants, and the confirmation reads
# that cell alone as (task, level, line). Here the MPC line costs ``c`` times
# the reference on plant i in every scenario and episode, so each plant's
# suite saving is 1 - c exactly, and the family mean is that of 0.5 down to
# -0.2: 0.15.
def test_a_study_keeps_a_suite_cell_the_confirmation_reads(script, tmp_path):
    from target_gym import certified
    from target_gym.transfer import confirmation

    eps = tmp_path / "episodes"
    eps.mkdir()
    for k, scenario in enumerate(certified.weights("cstr")):
        for plant, c in enumerate(COSTS):
            for seed in range(4):
                ref = 1.0 + seed + k
                for line, cost in (("mpc", c * ref), ("reference", ref)):
                    row = {"line": line, "split": "test", "level": 1,
                           "scenario": scenario, "plant": plant, "seed": seed,
                           "cost": cost, "trip": 0}  # fmt: skip
                    name = f"cstr__{line}_{scenario}_{plant}_{seed}.json"
                    (eps / name).write_text(json.dumps(row))
    script.study(argparse.Namespace(task="cstr", line="mpc", episodes=str(eps)))
    out = json.loads(
        (tmp_path / "transfer" / "studies" / "mpc" / "cstr.json").read_text()
    )
    suite = out["splits"]["test"]["1"]["suite"]
    assert suite["saving"]["mean"] == pytest.approx(0.15)
    figures = confirmation.test_figures({}, {("mpc", "cstr"): out})
    assert list(figures) == [("cstr", 1, "mpc")]


# Re-audit round 3, item 2. Contract: the beacon round is fixed by the
# public commit of the claims, not by the claims' author: ``beacon`` takes
# the first round published more than a day after the commit that added
# claims.json, and refuses claims that are not committed, whose commit is on
# no remote, or that changed since that commit (the beacon's own fields
# aside), so no one can make claims again for a round of their choosing.
# git is a managed dependency here: a repository in tmp_path, with a bare one
# as its remote.
def _repo(tmp_path, when):
    import subprocess

    def git(*args, cwd):
        env = {**os.environ, "GIT_AUTHOR_DATE": f"{when} +0000",
               "GIT_COMMITTER_DATE": f"{when} +0000", "GIT_AUTHOR_NAME": "t",
               "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
               "GIT_COMMITTER_EMAIL": "t@t"}  # fmt: skip
        subprocess.run(
            ["git", *args], cwd=cwd, env=env, check=True, capture_output=True
        )

    origin, work = tmp_path / "origin.git", tmp_path / "work"
    git("init", "-q", "--bare", str(origin), cwd=tmp_path)
    git("init", "-q", "-b", "main", str(work), cwd=tmp_path)
    git("remote", "add", "origin", str(origin), cwd=work)
    return work, lambda *a: git(*a, cwd=work)


def _relay_round(urls):
    import hashlib
    import io

    sig = bytes(range(48))

    def fake_urlopen(url, timeout):
        urls.append(url)
        r = int(url.rsplit("/", 1)[1])
        return io.BytesIO(json.dumps({"round": r, "signature": sig.hex(),
                                      "randomness": hashlib.sha256(sig).hexdigest()}).encode())  # fmt: skip

    return fake_urlopen


@pytest.mark.medium  # a git repository and its remote in tmp_path
def test_the_beacon_round_comes_from_the_pushed_commit_of_the_claims(
    script, tmp_path, monkeypatch
):
    import urllib.request

    from target_gym.transfer import confirmation

    work, git = _repo(tmp_path, 1800000000)
    path = work / "claims.json"
    beacon = {"chain": "c", "round": None, "relays": ["https://a", "https://b"]}
    path.write_text(json.dumps({"claims": [], "beacon": beacon}))
    monkeypatch.setattr(script, "_claims_path", lambda: path)
    urls = []
    monkeypatch.setattr(urllib.request, "urlopen", _relay_round(urls))
    with pytest.raises(SystemExit, match="not committed"):
        script.beacon(None)
    git("add", "claims.json")
    git("commit", "-q", "-m", "claims")
    with pytest.raises(SystemExit, match="no remote"):
        script.beacon(None)
    git("push", "-q", "origin", "main")
    script.beacon(None)
    want = confirmation.beacon_round(1800000000)
    assert urls == [f"https://a/c/public/{want}", f"https://b/c/public/{want}"]
    assert json.loads(path.read_text())["beacon"]["round"] == want


@pytest.mark.medium  # a git repository and its remote in tmp_path
def test_the_beacon_refuses_claims_changed_since_their_commit(
    script, tmp_path, monkeypatch
):
    work, git = _repo(tmp_path, 1800000000)
    path = work / "claims.json"
    beacon = {"chain": "c", "round": None, "relays": ["https://a", "https://b"]}
    path.write_text(json.dumps({"claims": [], "beacon": beacon}))
    git("add", "claims.json")
    git("commit", "-q", "-m", "claims")
    git("push", "-q", "origin", "main")
    path.write_text(
        json.dumps({"claims": [{"key": ["cstr", 1, "expert"]}], "beacon": beacon})
    )
    monkeypatch.setattr(script, "_claims_path", lambda: path)
    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", _relay_round([]))
    with pytest.raises(SystemExit, match="changed since"):
        script.beacon(None)


# Contract (labd's progress rule): an episode job that checkpoints reports
# its progress in steps as it saves, {"done": t, "total": T} with T the
# episode's steps, so a long episode shows how far it is, and ends at T of T.
# With the save interval at 0.2 s the episode saves many times over.
@pytest.mark.medium  # one host episode of overhead_crane
def test_a_checkpointed_episode_reports_its_steps_as_progress(
    script, tmp_path, monkeypatch
):
    from target_gym import checkpoint

    monkeypatch.setattr(checkpoint, "EVERY_S", 0.2)
    seen = []
    monkeypatch.setattr(script, "_progress", lambda d, t: seen.append((d, t)))
    a = argparse.Namespace(task="overhead_crane", line="reference", split="dev", level=1,
                           plant=0, scenario="long_move", seed=200,
                           out=str(tmp_path / "eps"), checkpoints=str(tmp_path / "ck"))  # fmt: skip
    script.episode(a)
    assert seen[-1] == (1200, 1200)  # overhead_crane's long_move: 1200 steps
    assert {t for _, t in seen[1:]} == {1200}
    assert len(seen) > 3 and [d for d, _ in seen] == sorted(d for d, _ in seen)


# Contract: a study's transfer parts are those its episodes ran on, not the
# tree's when ``study`` runs, so the confirmation's stale check sees the
# episodes' code; episodes run on different parts are refused.
def _episodes_on(eps, parts_of):
    for plant in range(8):
        for line in ("mpc", "reference"):
            for seed in range(2):
                row = {"line": line, "split": "test", "level": 1, "scenario": "normal",
                       "plant": plant, "seed": seed, "cost": 1.0 + seed + plant,
                       "trip": 0, "parts": parts_of(plant)}  # fmt: skip
                (eps / f"cstr__{line}_{plant}_{seed}.json").write_text(json.dumps(row))


def test_a_study_keeps_the_parts_its_episodes_ran_on(script, tmp_path):
    eps = tmp_path / "episodes"
    eps.mkdir()
    _episodes_on(eps, lambda plant: {"operators": "then"})
    script.study(argparse.Namespace(task="cstr", line="mpc", episodes=str(eps)))
    out = json.loads(
        (tmp_path / "transfer" / "studies" / "mpc" / "cstr.json").read_text()
    )
    assert out["transfer_parts"] == {"operators": "then"}


def test_a_study_refuses_episodes_run_on_different_parts(script, tmp_path):
    eps = tmp_path / "episodes"
    eps.mkdir()
    _episodes_on(eps, lambda plant: {"operators": "then" if plant else "before"})
    with pytest.raises(SystemExit, match="different transfer parts"):
        script.study(argparse.Namespace(task="cstr", line="mpc", episodes=str(eps)))
