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
    monkeypatch.setattr(mod, "_github", lambda: LocalGitHub(mod))
    return mod


class LocalGitHub:
    """A fake of the script's GitHub adapter, over the claims' local remote:
    one push entry per branch on the remote, at ``when``, and each commit's
    files by local git (None for a commit git does not know). Tests that need
    other activity give it in ``pushes``."""

    def __init__(self, mod, when=1800000000, pushes=None):
        self.mod, self.when, self.given = mod, when, pushes

    def _git(self, *args):
        import subprocess

        out = subprocess.run(["git", *args], capture_output=True, text=True,
                             cwd=self.mod._claims_path().parent)  # fmt: skip
        return out

    def activity(self):
        import datetime

        if self.given is not None:
            return self.given
        heads = self._git("ls-remote", "origin").stdout.split("\n")
        at = datetime.datetime.fromtimestamp(self.when, datetime.UTC)
        return [{"after": h.split()[0], "ref": h.split()[1],
                 "timestamp": at.strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "activity_type": "push"}
                for h in heads if h.strip()]  # fmt: skip

    def files(self, shas, path):
        out = {}
        for sha in shas:
            if self._git("cat-file", "-e", f"{sha}^{{commit}}").returncode:
                out[sha] = None
                continue
            shown = self._git("show", f"{sha}:{path}")
            out[sha] = shown.stdout if shown.returncode == 0 else False
        return out


#: A real quicknet round as both relays served it (2026-12-27): a published
#: test vector for the relays' fake and the signature check.
QUICKNET_ROUND = {
    "round": 35199393,
    "signature": "81b0217464208b975ed35e26263244c241590a9955e6f00b47562e6523a9a4c1"
    "5681d4d56b747442acef388f262ccbb8",
    "randomness": "b5da9551d5fec3e6e9337acf97a0c57591ff2227e2ca40daafbf77bd5f0d76cd",
}


def _when_for(round_):
    """A push time whose beacon round is ``round_``."""
    from target_gym.transfer import confirmation as c

    return c.GENESIS + (round_ - 2) * c.PERIOD - c.DELAY


@pytest.mark.parametrize("task, expert", [("cstr", True), ("reactor", False)])
def test_with_no_v1_record_the_expert_is_a_line_unless_it_is_the_reference(
    script, task, expert
):
    # cstr's reference is a frozen PI rung; the reactor's is its shipped expert.
    assert ("expert" in script.lines(task, nulls=False)) == expert
    assert "reference" in script.lines(task, nulls=False)


def _part(task):
    """A part as ``run`` writes it, stamped with the parts it ran on."""
    from target_gym.transfer import report

    plant = {
        "index": 0,
        "value": {"mean": 2.0, "se": 0.1, "trip_rate": 0.0, "episodes": 8},
        "gap": {"mean": 1.0, "se": 0.05, "trip_rate": 0.0, "episodes": 8},
    }
    line = {"design": {"mean": 1.0, "se": 0.1, "trip_rate": 0.0}, "plants": [plant]}
    return {
        "task": task, "split": "dev", "level": 1, "method": "mc", "episodes": 8,
        "replicates": 8, "seed": 0, "parts": report.parts(task),
        "lines": {"reference": line},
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
    from target_gym.transfer import report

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
        "replicates": 4, "seed": 0, "parts": report.parts(task),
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
    folder, task, line, costs_by_plant, scenario="normal", seeds=(200, 201, 202, 203),
    stamped=True,
):  # fmt: skip
    """Episodes as ``episode`` writes them, stamped with their parts unless
    ``stamped`` is false."""
    from target_gym.transfer import report

    stamp = {"parts": report.parts(task)} if stamped else {}
    for i, costs in enumerate(costs_by_plant):
        for seed, cost in zip(seeds, costs, strict=True):
            row = {"task": task, "line": line, "split": "dev", "level": 1,
                   "plant": i, "scenario": scenario, "seed": seed,
                   "cost": float(cost), "trip": 0, **stamp}  # fmt: skip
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


@pytest.mark.medium  # a git repository and its remote in tmp_path
def test_confirm_judges_claims_whose_parts_differ_only_by_the_test_seed(
    script, current, monkeypatch, tmp_path
):
    # Setup through committed, pushed claims (owner, "Approve both", re-audit
    # round 4, edit (e)): confirm now checks the commit, push, round and seed.
    from target_gym.transfer import report

    claims = _fixed_claims()
    claims["parts"]["cstr"] = dict(report.parts("cstr"), test_seed=1)
    path = _committed(script, tmp_path, monkeypatch, current, claims)
    _record(current)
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
                       "plant": plant, "seed": seed, "cost": 1.0 + seed, "trip": 0,
                       "parts": {"operators": "x"}}  # fmt: skip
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
                           "cost": cost, "trip": 0, "parts": {"operators": "x"}}  # fmt: skip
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
def _repo(tmp_path, when, work=None):
    import subprocess

    def git(*args, cwd):
        env = {**os.environ, "GIT_AUTHOR_DATE": f"{when} +0000",
               "GIT_COMMITTER_DATE": f"{when} +0000", "GIT_AUTHOR_NAME": "t",
               "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
               "GIT_COMMITTER_EMAIL": "t@t"}  # fmt: skip
        subprocess.run(
            ["git", *args], cwd=cwd, env=env, check=True, capture_output=True
        )

    origin, work = tmp_path / "origin.git", work or tmp_path / "work"
    git("init", "-q", "--bare", str(origin), cwd=tmp_path)
    git("init", "-q", "-b", "main", str(work), cwd=tmp_path)
    git("remote", "add", "origin", str(origin), cwd=work)
    return work, lambda *a: git(*a, cwd=work)


def _relay_round(urls):
    """The relays' fake: the real quicknet round where asked for it, else a
    round signed by bytes(range(48)), whose randomness is still SHA-256 of
    its signature."""
    import hashlib
    import io

    sig = bytes(range(48))

    def fake_urlopen(url, timeout):
        urls.append(url)
        r = int(url.rsplit("/", 1)[1])
        if r == QUICKNET_ROUND["round"]:
            return io.BytesIO(json.dumps(QUICKNET_ROUND).encode())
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


# Re-audit round 4, item 8. Contract: a study reads the parts of its own
# line's and the reference's episodes only, so another line's episodes in
# the folder change nothing; episodes of which some carry parts and some do
# not are refused (the tree's parts stand in only where none carries any).
def test_a_study_ignores_another_lines_episodes_parts(script, tmp_path):
    eps = tmp_path / "episodes"
    eps.mkdir()
    _episodes_on(eps, lambda plant: {"operators": "then"})
    other = {"line": "other", "split": "test", "level": 1, "scenario": "normal",
             "plant": 0, "seed": 0, "cost": 1.0, "trip": 0, "parts": {"operators": "x"}}  # fmt: skip
    (eps / "cstr__other_0_0.json").write_text(json.dumps(other))
    script.study(argparse.Namespace(task="cstr", line="mpc", episodes=str(eps)))
    out = json.loads(
        (tmp_path / "transfer" / "studies" / "mpc" / "cstr.json").read_text()
    )
    assert out["transfer_parts"] == {"operators": "then"}


def test_a_study_refuses_episodes_some_of_which_carry_no_parts(script, tmp_path):
    eps = tmp_path / "episodes"
    eps.mkdir()
    _episodes_on(eps, lambda plant: {"operators": "then"})
    path = eps / "cstr__mpc_0_0.json"
    row = json.loads(path.read_text())
    del row["parts"]
    path.write_text(json.dumps(row))
    with pytest.raises(SystemExit, match="carry no parts"):
        script.study(argparse.Namespace(task="cstr", line="mpc", episodes=str(eps)))


# The ``nothing`` line holds the env's initial action, so a task whose env
# has none (battery) records no such line, as its shipped record shows.
def test_the_nothing_line_runs_only_where_the_env_has_an_initial_action(script):
    assert "nothing" not in script.lines("battery", nulls=True)
    assert "nothing" in script.lines("boiler_drum", nulls=True)


# Re-audit round 4, item 2. Contract: a record keeps the parts of the tree
# its runs used: ``run`` stamps them into each part, and ``merge`` takes them
# from the parts, refusing parts run on different trees.
def test_merge_keeps_the_parts_its_runs_stamped(script, tmp_path):
    parts = tmp_path / "parts"
    parts.mkdir()
    part = dict(_v2_part("cstr"), parts={"operators": "then"})
    (parts / "cstr__dev_1.json").write_text(json.dumps(part))
    script.merge(argparse.Namespace(task="cstr", parts=str(parts), commit=None))
    out = json.loads((tmp_path / "transfer" / "cstr.json").read_text())
    assert out["transfer_parts"] == {"operators": "then"}


def test_merge_refuses_parts_run_on_different_trees(script, tmp_path):
    parts = tmp_path / "parts"
    parts.mkdir()
    for split, ran in (("dev", "then"), ("test", "before")):
        part = dict(_v2_part("cstr"), split=split, parts={"operators": ran})
        (parts / f"cstr__{split}_1.json").write_text(json.dumps(part))
    with pytest.raises(SystemExit, match="different transfer parts"):
        script.merge(argparse.Namespace(task="cstr", parts=str(parts), commit=None))


# Re-audit round 4, items 1, 3 and 5. Contract: ``confirm`` judges only the
# claims as committed, on the seed the stored round gives, from the chain and
# relays the code names, on records and studies run on the settings the
# claims fixed (method, episodes, replicates, seed; each study cell's seeds).
def _committed(script, tmp_path, monkeypatch, current, claims, served_ok=True,
               edit=None):  # fmt: skip
    """Claims made from the records in ``current``, committed beside them and
    pushed, then filled by the beacon from the relays' fake, which serves a
    real quicknet round: confirm rebuilds the claims from the commit's records
    and the round from the relays (re-audit round 5). ``claims`` may give the
    records' ``parts``."""
    import urllib.request

    from target_gym.transfer import confirmation, plants, report

    when = _when_for(QUICKNET_ROUND["round"])
    work, git = _repo(tmp_path, when, work=current)
    path = current / "transfer" / "confirmation" / "claims.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(script, "_claims_path", lambda: path)
    monkeypatch.setattr(script, "_github", lambda: LocalGitHub(script, when=when))
    monkeypatch.setattr(urllib.request, "urlopen", _relay_round([]))
    _record(current, transfer_parts=claims.get("parts", {}).get(
        "cstr", report.parts("cstr")))  # fmt: skip
    records = {"cstr": json.loads((current / "transfer" / "cstr.json").read_text())}
    beacon = {"chain": confirmation.QUICKNET, "round": None,
              "relays": list(confirmation.RELAYS)}  # fmt: skip
    body = script._claims_body(records, script._studies())
    if edit:
        edit(body)
    path.write_text(script.dumps({"beacon": beacon, **body}))
    git("add", ".")
    git("commit", "-q", "-m", "claims")
    git("push", "-q", "origin", "main")
    script.beacon(None)
    monkeypatch.setattr(
        plants, "TEST_SEED", json.loads(path.read_text())["beacon"]["seed"]
    )
    return path


def _record(current, **settings):
    from target_gym.transfer import report

    rec = {"task": "cstr", "transfer_parts": report.parts("cstr"),
           "method": "rqmc", "episodes": 256, "replicates": 8, "seed": 0, **settings,
           "splits": {"test": {"1": {"expert": {"saving": _SAVING}}}}}  # fmt: skip
    (current / "transfer" / "cstr.json").write_text(json.dumps(rec))


def _fixed_claims():
    from target_gym.transfer import report

    return {"alpha": 0.05, "parts": {"cstr": report.parts("cstr")},
            "settings": {"cstr": {"method": "rqmc", "episodes": 256, "replicates": 8,
                                  "seed": 0}},
            "claims": [{"key": ["cstr", 1, "expert"], "low": 0.08, "high": 0.12}]}  # fmt: skip


@pytest.mark.medium  # a git repository and its remote in tmp_path
def test_confirm_judges_the_committed_claims(script, tmp_path, monkeypatch, current):
    path = _committed(script, tmp_path, monkeypatch, current, _fixed_claims())
    _record(current)
    script.confirm(None)
    [r] = json.loads(path.with_name("results.json").read_text())["results"]
    assert r["holds"] is True


@pytest.mark.medium  # a git repository and its remote in tmp_path
def test_confirm_refuses_claims_changed_since_their_commit(
    script, tmp_path, monkeypatch, current
):
    path = _committed(script, tmp_path, monkeypatch, current, _fixed_claims())
    _record(current)
    fixed = json.loads(path.read_text())
    fixed["claims"] = []
    path.write_text(json.dumps(fixed))
    with pytest.raises(SystemExit, match="changed since"):
        script.confirm(None)


@pytest.mark.medium  # a git repository and its remote in tmp_path
def test_confirm_refuses_a_seed_the_served_round_does_not_give(
    script, tmp_path, monkeypatch, current
):
    from target_gym.transfer import plants

    path = _committed(script, tmp_path, monkeypatch, current, _fixed_claims())
    fixed = json.loads(path.read_text())
    fixed["beacon"]["seed"] = 12345
    path.write_text(json.dumps(fixed))
    monkeypatch.setattr(plants, "TEST_SEED", 12345)
    _record(current)
    with pytest.raises(SystemExit, match="the round gives"):
        script.confirm(None)


@pytest.mark.medium  # a git repository and its remote in tmp_path
def test_confirm_refuses_records_run_on_other_settings(
    script, tmp_path, monkeypatch, current
):
    _committed(script, tmp_path, monkeypatch, current, _fixed_claims())
    _record(current, seed=7)
    with pytest.raises(SystemExit, match="settings"):
        script.confirm(None)


@pytest.mark.medium  # a git repository and its remote in tmp_path
def test_confirm_refuses_a_study_on_other_seeds(script, tmp_path, monkeypatch, current):
    from target_gym.transfer import report

    # the study committed with the claims ran on seeds 0 and 1, which the
    # claims fix; the study on the new seed ran on 0 and 2
    claims = _fixed_claims()
    study = {"task": "cstr", "line": "mpc", "transfer_parts": claims["parts"]["cstr"],
             "splits": {"test": {"1": {"normal": {"seeds": [0, 1]},
                                       "suite": {"saving": _SAVING}}}}}  # fmt: skip
    p = current / "transfer" / "studies" / "mpc" / "cstr.json"
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps(study))
    _committed(script, tmp_path, monkeypatch, current, claims)
    _record(current)
    study["transfer_parts"] = report.parts("cstr")
    study["splits"]["test"]["1"]["normal"]["seeds"] = [0, 2]
    p.write_text(json.dumps(study))
    with pytest.raises(SystemExit, match="seeds"):
        script.confirm(None)


def test_the_claims_fix_the_records_settings_and_the_studies_seeds(
    script, tmp_path, monkeypatch
):
    figures = {("cstr", 1, "expert"): {"mean": 0.1, "se": 0.02, "df": 7,
                                       "low": 0.05, "high": 0.15}}  # fmt: skip
    records = {"cstr": {"transfer_parts": {"catalogue": "x"}, "method": "rqmc",
                        "episodes": 256, "replicates": 8, "seed": 0,
                        "splits": {"test": {}}}}  # fmt: skip
    studies = {("mpc", "cstr"): {"splits": {"test": {"1": {"normal": {"seeds": [0, 1]},
                                                          "suite": {}}}}}}  # fmt: skip
    path = tmp_path / "claims.json"
    monkeypatch.setattr(script, "_claims_path", lambda: path)
    monkeypatch.setattr(script, "_current_figures", lambda: (figures, records))
    monkeypatch.setattr(script, "_studies", lambda: studies)
    script.claims(None)
    out = json.loads(path.read_text())
    assert out["settings"] == {"cstr": {"method": "rqmc", "episodes": 256,
                                        "replicates": 8, "seed": 0}}  # fmt: skip
    assert out["study_seeds"] == {"mpc/cstr": {"1": {"normal": [0, 1]}}}


@pytest.mark.medium  # a git repository and its remote in tmp_path
@pytest.mark.parametrize("beacon, why", [
    ({"chain": "other"}, "chain"),
    ({"relays": ["https://api.drand.sh", "https://api.drand.sh"]}, "relays"),
])  # fmt: skip
def test_confirm_refuses_another_chain_or_a_relay_listed_twice(
    script, tmp_path, monkeypatch, current, beacon, why
):
    path = _committed(script, tmp_path, monkeypatch, current, _fixed_claims())
    _record(current)
    fixed = json.loads(path.read_text())
    fixed["beacon"] |= beacon
    path.write_text(json.dumps(fixed))
    with pytest.raises(SystemExit, match=why):
        script.confirm(None)


# Contract: ``parts_at(tasks, commit)`` gives the parts ``report.parts`` gives
# on that commit's tree, so records run on an archived tree can be stamped
# with its parts. Checked on HEAD, whose tree is the checkout's when clean.
@pytest.mark.medium  # archives HEAD and builds one catalogue in a subprocess
def test_the_parts_at_a_commit_are_its_trees_parts(script):
    import subprocess

    from target_gym.transfer import report

    dirty = subprocess.run(["git", "status", "--porcelain", "src", "scripts"],
                           capture_output=True, text=True, cwd=ROOT).stdout  # fmt: skip
    if dirty.strip():
        pytest.skip("the checkout differs from HEAD")
    assert script.parts_at(["four_tank"], "HEAD")["four_tank"] == report.parts(
        "four_tank"
    )


# Contract: ``stamp --fill PART...`` adds to a record the named parts it
# lacks, as the record's commit had them, and keeps the parts it has.
@pytest.mark.medium  # archives HEAD and builds one catalogue in a subprocess
def test_stamp_fill_adds_the_parts_a_record_lacks_as_of_its_commit(script, tmp_path):
    (tmp_path / "transfer").mkdir()
    path = tmp_path / "transfer" / "four_tank.json"
    path.write_text(json.dumps({"task": "four_tank", "commit": "HEAD",
                                "transfer_parts": {"catalogue": "then"}}))  # fmt: skip
    script.stamp(argparse.Namespace(tasks=["four_tank"], fill=["expert", "mpc"]))
    out = json.loads(path.read_text())["transfer_parts"]
    then = script.parts_at(["four_tank"], "HEAD")["four_tank"]
    assert out == {"catalogue": "then", "expert": then["expert"], "mpc": then["mpc"]}


# Re-audit round 4, item 4 (owner, "GitHub push time (Recommended)"). Contract:
# the round comes from the first GitHub push whose head contains the claims'
# commit, as GitHub's activity API dates it, whatever the commit's own date;
# the push is stored with the round; a claims commit in no listed push is
# refused, with the reason.
def _push(after, when, ref="refs/heads/main"):
    import datetime

    at = datetime.datetime.fromtimestamp(when, datetime.UTC)
    return {"after": after, "ref": ref, "timestamp": at.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "activity_type": "push"}  # fmt: skip


def _pushed_claims(tmp_path, monkeypatch, script):
    import subprocess
    import urllib.request

    work, git = _repo(tmp_path, 1700000000)  # the commit's own date, ignored
    path = work / "claims.json"
    beacon = {"chain": "c", "round": None, "relays": ["https://a", "https://b"]}
    path.write_text(json.dumps({"claims": [], "beacon": beacon}))
    git("add", "claims.json")
    git("commit", "-q", "-m", "claims")
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=work, capture_output=True,
                         text=True).stdout.strip()  # fmt: skip
    monkeypatch.setattr(script, "_claims_path", lambda: path)
    monkeypatch.setattr(urllib.request, "urlopen", _relay_round([]))
    return path, git, sha


@pytest.mark.medium  # a git repository in tmp_path
def test_the_round_comes_from_the_first_push_that_contains_the_claims(
    script, tmp_path, monkeypatch
):
    from target_gym.transfer import confirmation

    path, git, sha = _pushed_claims(tmp_path, monkeypatch, script)
    git("commit", "-q", "--allow-empty", "-m", "after")
    later = __import__("subprocess").run(["git", "rev-parse", "HEAD"], cwd=path.parent,
                                         capture_output=True, text=True).stdout.strip()  # fmt: skip
    pushes = [_push(later, 1800900000), _push("0" * 40, 1800000000),
              _push(sha, 1800500000)]  # fmt: skip
    monkeypatch.setattr(script, "_github", lambda: LocalGitHub(script, pushes=pushes))
    script.beacon(None)
    b = json.loads(path.read_text())["beacon"]
    assert b["round"] == confirmation.beacon_round(1800500000)
    assert b["push"] == _push(sha, 1800500000)


@pytest.mark.medium  # a git repository in tmp_path
def test_the_beacon_refuses_claims_in_no_listed_push(script, tmp_path, monkeypatch):
    path, git, sha = _pushed_claims(tmp_path, monkeypatch, script)
    pushes = [_push("0" * 40, 1800000000)]
    monkeypatch.setattr(script, "_github", lambda: LocalGitHub(script, pushes=pushes))
    with pytest.raises(SystemExit, match="not pushed yet, or older than"):
        script.beacon(None)


@pytest.mark.medium  # a git repository and its remote in tmp_path
def test_confirm_refuses_a_stored_push_that_does_not_give_the_round(
    script, tmp_path, monkeypatch, current
):
    path = _committed(script, tmp_path, monkeypatch, current, _fixed_claims())
    _record(current)
    fixed = json.loads(path.read_text())
    fixed["beacon"]["push"]["timestamp"] = "2027-01-15T00:00:00Z"
    path.write_text(json.dumps(fixed))
    with pytest.raises(SystemExit, match="push"):
        script.confirm(None)


# Contract: ``study --commit`` fills the parts its episodes' stamps lack
# (episodes run before the ``expert`` and ``mpc`` parts existed) from that
# commit, and refuses a commit whose parts disagree with the stamps.
@pytest.mark.medium  # archives HEAD and builds one catalogue in a subprocess
def test_a_study_fills_the_parts_its_episodes_lack_from_their_commit(script, tmp_path):
    then = script.parts_at(["cstr"], "HEAD")["cstr"]
    old = {k: v for k, v in then.items() if k not in ("expert", "mpc")}
    eps = tmp_path / "episodes"
    eps.mkdir()
    _episodes_on(eps, lambda plant: old)
    script.study(argparse.Namespace(task="cstr", line="mpc", episodes=str(eps),
                                    commit="HEAD"))  # fmt: skip
    path = tmp_path / "transfer" / "studies" / "mpc" / "cstr.json"
    assert json.loads(path.read_text())["transfer_parts"] == then
    other = tmp_path / "other"
    other.mkdir()
    _episodes_on(other, lambda plant: dict(old, operators="moved"))
    with pytest.raises(SystemExit, match="disagree"):
        script.study(argparse.Namespace(task="cstr", line="mpc", episodes=str(other),
                                        commit="HEAD"))  # fmt: skip


# Re-audit round 5 (owner, "Adopt it" and "Optional extra"). Threat model:
# the claims' author controls the repository and claims.json, but no drand
# relay and none of GitHub's own records. Contract: confirm rebuilds what it
# trusts from public data, the randomness from the relays, the round from
# GitHub's activity record of the claims' first push on any branch, the
# claims from that commit's records; claims.json only caches them.
@pytest.mark.medium  # a git repository and its remote in tmp_path
def test_confirm_refuses_a_round_the_relays_do_not_serve(
    script, tmp_path, monkeypatch, current
):
    # item 1: two copies of a forged {signature X, randomness sha256(X)}
    import hashlib

    from target_gym.transfer import plants

    path = _committed(script, tmp_path, monkeypatch, current, _fixed_claims())
    fixed = json.loads(path.read_text())
    sig = hashlib.sha256(b"mine").digest() + bytes(16)
    rnd = hashlib.sha256(sig).hexdigest()
    fixed["beacon"]["served"] = [{"round": fixed["beacon"]["round"],
                                  "signature": sig.hex(), "randomness": rnd}] * 2  # fmt: skip
    fixed["beacon"]["seed"] = int(rnd[:8], 16)
    path.write_text(json.dumps(fixed))
    monkeypatch.setattr(plants, "TEST_SEED", int(rnd[:8], 16))
    _record(current)
    with pytest.raises(SystemExit, match="not what the relays serve"):
        script.confirm(None)


@pytest.mark.medium  # a git repository in tmp_path
def test_a_later_branch_with_the_same_claims_does_not_move_the_round(
    script, tmp_path, monkeypatch
):
    # item 2: the same claims committed again on a new branch, pushed later
    import subprocess

    from target_gym.transfer import confirmation

    path, git, first = _pushed_claims(tmp_path, monkeypatch, script)
    git("checkout", "-q", "-b", "alt")
    git("commit", "-q", "--allow-empty", "-m", "claims again")
    again = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path.parent,
                           capture_output=True, text=True).stdout.strip()  # fmt: skip
    pushes = [_push(again, 1800900000, "refs/heads/alt"), _push(first, 1800500000)]
    monkeypatch.setattr(script, "_github", lambda: LocalGitHub(script, pushes=pushes))
    script.beacon(None)
    assert json.loads(path.read_text())["beacon"]["round"] == confirmation.beacon_round(
        1800500000
    )


@pytest.mark.medium  # a git repository and its remote in tmp_path
def test_confirm_refuses_when_github_lists_no_claims_push(
    script, tmp_path, monkeypatch, current
):
    # item 3: a stored push GitHub no longer lists cannot be checked, so a
    # moved push time would otherwise pass
    _committed(script, tmp_path, monkeypatch, current, _fixed_claims())
    _record(current)
    monkeypatch.setattr(script, "_github", lambda: LocalGitHub(script, pushes=[]))
    with pytest.raises(SystemExit, match="verifiable only while"):
        script.confirm(None)


@pytest.mark.medium  # a git repository in tmp_path
def test_the_beacon_refuses_a_branch_deleted_before_any_listed_push(
    script, tmp_path, monkeypatch
):
    path, git, sha = _pushed_claims(tmp_path, monkeypatch, script)
    gone = dict(_push("0" * 40, 1800400000, "refs/heads/old"),
                activity_type="branch_deletion")  # fmt: skip
    pushes = [gone, _push(sha, 1800500000)]
    monkeypatch.setattr(script, "_github", lambda: LocalGitHub(script, pushes=pushes))
    with pytest.raises(SystemExit, match="lost an entry"):
        script.beacon(None)


@pytest.mark.medium  # a git repository in tmp_path
def test_the_beacon_refuses_a_later_push_holding_other_claims(
    script, tmp_path, monkeypatch
):
    import subprocess

    path, git, sha = _pushed_claims(tmp_path, monkeypatch, script)
    first = path.read_text()
    path.write_text(json.dumps({"claims": [{"key": ["cstr", 1, "expert"]}],
                                "beacon": json.loads(first)["beacon"]}))  # fmt: skip
    git("commit", "-q", "-am", "other claims")
    other = subprocess.run(["git", "rev-parse", "HEAD"], cwd=path.parent,
                           capture_output=True, text=True).stdout.strip()  # fmt: skip
    path.write_text(first)
    pushes = [_push(sha, 1800500000), _push(other, 1800600000)]
    monkeypatch.setattr(script, "_github", lambda: LocalGitHub(script, pushes=pushes))
    with pytest.raises(SystemExit, match="holds other claims"):
        script.beacon(None)


@pytest.mark.medium  # a git repository and its remote in tmp_path
def test_confirm_refuses_claims_their_commits_records_do_not_give(
    script, tmp_path, monkeypatch, current
):
    # item 7: claims hand-edited before their first commit
    def hand(body):
        body["claims"][0]["low"] = 0.5

    _committed(script, tmp_path, monkeypatch, current, _fixed_claims(), edit=hand)
    _record(current)
    with pytest.raises(SystemExit, match=r"\['claims'\] are not what the records"):
        script.confirm(None)


@pytest.mark.medium  # a git repository and its remote in tmp_path
def test_confirm_says_whether_it_checked_the_signature(
    script, tmp_path, monkeypatch, current, capsys
):
    import sys

    path = _committed(script, tmp_path, monkeypatch, current, _fixed_claims())
    _record(current)
    monkeypatch.setitem(sys.modules, "py_ecc", None)  # the extra not installed
    script.confirm(None)
    assert "install target-gym[confirm]" in capsys.readouterr().out
    assert (
        json.loads(path.with_name("results.json").read_text())["signature_checked"]
        is None
    )


# Item 5. Contract: parts with no stamp are refused unless --commit names the
# commit their code ran on; the tree's own parts are never taken for them.
def test_merge_refuses_unstamped_parts_without_a_commit(script, tmp_path):
    p = tmp_path / "part.json"
    p.write_text(json.dumps({"task": "cstr"}))
    a = argparse.Namespace(task="cstr", commit=None)
    with pytest.raises(SystemExit, match="--commit"):
        script._ran_on(a, [p])


def test_a_study_refuses_unstamped_episodes_without_a_commit(script, tmp_path):
    folder = tmp_path / "episodes"
    folder.mkdir()
    _episodes(folder, "cstr", "reference", [REFERENCE] * 8, stamped=False)
    _episodes(folder, "cstr", "mpc", [REFERENCE] * 8, stamped=False)
    a = argparse.Namespace(task="cstr", line="mpc", episodes=str(folder), commit=None)
    with pytest.raises(SystemExit, match="--commit"):
        script.study(a)
