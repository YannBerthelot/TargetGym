"""Prove that a refactor left each task's computation unchanged, then re-stamp it.

Stamps are taken over source (``target_gym.provenance``), so a pure refactor
moves them though no number changes. Under the freeze rule as amended on
2026-12-25 (docs/task-protocol.md, "Re-stamping a refactor in place"), such a
task keeps its version and its records when this proof passes, and the
re-stamp then updates its stamps in place. A task the proof refuses is bumped
and re-recorded, as before.

What is compared, at a base commit and at the working tree, on this
interpreter (so on one JAX and one XLA):

- traced programs, as jaxprs with their constants: the plant's ``reset_env``
  and ``step_env`` on the scored configuration and on each scenario's, the
  expert's step at each gains level, the reference's step, and a task scored on
  runs, its stream's reset and step. Each is traced twice, with the params as
  inputs and closed over as constants, since XLA folds constants and the two
  can round differently. The same jaxpr and constants compile to the same
  program, so equal digests mean bit-identical results;
- bit-identical episodes, from the reset, for what runs outside one traced
  program: the expert's host loop, the oracle and the observation-only MPC
  (a cold solve, then warm ones), and the scored runs' two runners;
- where a plant's or a scored stream's traced program changed, its rollouts
  (owner, by picker, 2026-12-26: "Accept bit-identical"): whole episodes
  through gymnax's ``step`` and its auto-reset, half an episode past the end,
  random actions, from each scoring seed and from drawn keys, on every
  configuration, params traced and constant. Bit-identical rollouts prove the
  changed program; they never prove a changed episode or controller program.
  The rollouts run with XLA's default flags, as the records did, so a change
  that only fuses the step differently can fail on fused multiply-adds.

A task is proven when each of its stamps that moved was moved only by changed
files that a compared part runs (``cover``), and those parts are identical.
A stamp moved by a file no part runs (a recorder script, data) is refused. A
change to the hasher (``provenance.py``) moves every stamp with no code edit;
the task is then compared on every part it has, and any other changed module
must be one a compared part runs.

    python scripts/prove_identity.py prove --base int/amendment3 --label NAME
    python scripts/prove_identity.py restamp NAME

``prove`` writes ``src/target_gym/data/identity_proofs/NAME.json``. ``restamp``
reads it and, for each proven task, replaces each moved stamp in the records,
prepends a note naming the proof to the version's entry, and lists the proof in
the v1 manifest's ``restamps``. Run ``prove`` on bob through labd: the oracle
episodes compile every planner.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "src" / "target_gym" / "data"
PROOFS = DATA / "identity_proofs"
#: Steps of the host episodes: the expert's, and a planner's or a run's.
EXPERT_STEPS, PLANNER_STEPS = 16, 3
_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")
_PROOF_NAME = re.compile(r"by proof ([0-9A-Za-z._-]+)")

#: The part a stamp's own code belongs to: a moved primary stamp needs its part
#: proven whatever moved it. A derived stamp (charter, v1) moves with the
#: primaries it hashes, or with the files it reads, which ``cover`` maps.
PRIMARY = {"env": "plant", "expert": "expert", "oracle": "oracle"}
PRIMARY |= {"mpc_line": "mpc_line"}
#: The part each program or episode belongs to, by its name's first word.
PART_OF = {"reset": "plant", "step": "plant", "expert": "expert"}
PART_OF |= {"reference": "reference", "oracle": "oracle", "mpc_line": "mpc_line"}
PART_OF |= {"runs": "runs", "plant-rollout": "plant", "runs-rollout": "runs"}
#: The rollouts that can prove a part's changed traced programs.
ROLLED = {"plant": "plant-rollout", "runs": "runs-rollout"}
#: Drawn rollout keys beside the scoring seeds, and the salt they come from.
RANDOM_KEYS, KEY_SALT = 4, 20261226
#: Parts compared on episodes, compiled and run, so only where needed.
EPISODES = ("expert", "oracle", "mpc_line", "runs")
_SHARED = {
    ("experts", "pid.py"): "expert",
    ("experts", "ladder.py"): "reference",
    ("experts", "mpc.py"): "oracle",
    ("estimation.py",): "oracle",
    ("scoring_runs.py",): "runs",
}
_SHARED_DIRS = {"oracles": "oracle", "observing": "mpc_line", "reference": "reference"}
_PHYSICS = {"base.py", "utils.py", "integration.py", "reward.py", "tables.py"}
_PHYSICS |= {"scenarios.py"}
_NOT_TASKS = {"data", "experts", "runners", "transfer"}
#: The module that computes every stamp: a change to it moves them all with no
#: code edit, so a task is then compared on every part it has.
HASHER = "src/target_gym/provenance.py"


def cover(path: str) -> str | None:
    """The part whose programs or episodes run the file at ``path`` (relative
    to the repository), or None for a file no part runs."""
    p = pathlib.PurePosixPath(path)
    if p.suffix != ".py" or p.parts[:2] != ("src", "target_gym"):
        return None
    rel = p.parts[2:]
    if rel in _SHARED:
        return _SHARED[rel]
    if len(rel) == 1:
        return "plant" if rel[0] in _PHYSICS else None
    if rel[0] in _SHARED_DIRS:
        return _SHARED_DIRS[rel[0]]
    if rel[0] in _NOT_TASKS or p.name.startswith("rendering"):
        return None
    if p.name.startswith("oracle"):
        return "oracle"
    return "expert" if p.name.startswith("experts") else "plant"


# --- what is compared --------------------------------------------------------


def _bytes(x):
    import jax
    import numpy as np

    if hasattr(x, "dtype") and jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key):
        x = jax.random.key_data(x)
    a = np.asarray(x)
    return f"{a.dtype}{a.shape}".encode() + a.tobytes()


def program_digest(fn, *args) -> str:
    """The jaxpr of ``fn`` on ``args``, with its constants' values: the text
    holds no source positions, and object addresses are dropped."""
    import jax

    closed = jax.make_jaxpr(fn)(*args)
    h = hashlib.sha256(_ADDRESS.sub("", str(closed.jaxpr)).encode())
    for const in closed.consts:
        h.update(_bytes(const))
    return h.hexdigest()[:16]


def _guarded(out: dict, name: str, make) -> None:
    try:
        out[name] = make()
    except Exception as err:  # recorded, and never proves a part
        out[name] = f"error: {type(err).__name__}: {str(err)[:160]}"


def _abstract(env, params):
    import jax

    key = jax.random.PRNGKey(0)
    obs, state = jax.eval_shape(env.reset_env, key, params)
    action = jax.ShapeDtypeStruct(env.action_space(params).shape, "float32")
    return key, obs, state, action


def plant_programs(spec, params_by_name: dict) -> dict:
    """``reset`` and ``step`` on each named configuration, params traced and
    constant."""
    env, out = spec.make_env(), {}
    for name, p in params_by_name.items():
        key, _, state, action = _abstract(env, p)
        for mode, reset, step in (
            ("traced", lambda k, p: env.reset_env(k, p), env.step_env),
            ("constant", lambda k, p=p: env.reset_env(k, p),
             lambda k, s, a, p=p: env.step_env(k, s, a, p)),
        ):  # fmt: skip
            extra = (p,) if mode == "traced" else ()
            _guarded(
                out, f"reset/{name}/{mode}", lambda: program_digest(reset, key, *extra)
            )
            _guarded(out, f"step/{name}/{mode}",
                     lambda: program_digest(step, key, state, action, *extra))  # fmt: skip
    return out


def _controller_programs(out, label, ctrl, obs) -> None:
    _guarded(out, f"{label}/traced",
             lambda: program_digest(lambda c, m, o: c.act(m, o), ctrl, ctrl.init_state, obs))  # fmt: skip
    _guarded(out, f"{label}/constant",
             lambda: program_digest(lambda m, o: ctrl.act(m, o), ctrl.init_state, obs))  # fmt: skip


def _reference(spec):
    """The reference controller, rebuilt without the staleness check (its
    stamp has moved at the head by design); the expert where it is one."""
    from target_gym import reference

    frozen = reference.load(spec.name)
    if frozen is None or frozen["kind"] == "expert":
        return spec.make_pid_controller() if spec.has_pid else None
    return reference.assemble(reference._row(spec.name), frozen["law"], spec)


def _params_by_name(spec) -> dict:
    from target_gym import scenarios

    out = {"test": spec.make_test_params()}
    out |= {s.name: scenarios.params_for(spec, s) for s in scenarios.suite(spec)}
    return out


def programs(spec) -> dict:
    """Every traced program of task ``spec``."""
    from target_gym import provenance, scoring_runs

    out = plant_programs(spec, _params_by_name(spec))
    env, params = spec.make_env(), spec.make_test_params()
    obs = _abstract(env, params)[1]
    if spec.has_pid:
        for level in provenance.GAIN_LEVELS:
            try:
                ctrl = spec.make_pid_controller(level)
            except KeyError:
                continue
            _controller_programs(out, f"expert/{level:g}", ctrl, obs)
    try:
        ref = _reference(spec)
    except Exception as err:  # as _guarded records it
        ref, out["reference/traced"] = None, f"error: {type(err).__name__}: {err}"
    if ref is not None:
        _controller_programs(out, "reference", ref, obs)
    if spec.name in scoring_runs.PROTOCOLS:
        for scenario in scoring_runs.weights(spec.name):
            s, p = scoring_runs.stream(spec.name, scenario)
            for name, digest in plant_programs_of(s, p).items():
                out[f"runs/{scenario}/{name}"] = digest
    return out


def plant_programs_of(env, params) -> dict:
    class _Spec:
        def make_env(self):
            return env

    return plant_programs(_Spec(), {"run": params})


def _episode(env, params, act, steps: int, seed: int = 0) -> str:
    """``steps`` steps from the reset on ``PRNGKey(seed)``: every action,
    observation and reward, as bytes."""
    import jax
    import jax.numpy as jnp

    reset, step = jax.jit(env.reset_env), jax.jit(env.step_env)
    key = jax.random.PRNGKey(seed)
    obs, state = reset(key, params)
    shape = env.action_space(params).shape
    h = hashlib.sha256()
    for t in range(steps):
        a = act(obs, state)
        h.update(_bytes(a))
        u = jnp.reshape(jnp.asarray(a, jnp.float32), shape)
        obs, state, reward, _, _ = step(jax.random.fold_in(key, t), state, u, params)
        h.update(_bytes(obs) + _bytes(reward))
    return h.hexdigest()[:16]


def rollout_keys():
    """Each scoring seed's key, then ``RANDOM_KEYS`` keys drawn from a fixed
    salt, so both trees roll out from the same keys."""
    import jax
    import jax.numpy as jnp

    from target_gym import charter

    fixed = [jax.random.PRNGKey(seed) for seed in charter.ANCHOR_SEEDS]
    drawn = jax.random.split(jax.random.PRNGKey(KEY_SALT), RANDOM_KEYS)
    return jnp.concatenate([jnp.stack(fixed), drawn])


def rollout_steps(params) -> int:
    """An episode and a half: every rollout passes an episode's end."""
    return int(params.max_steps_in_episode) * 3 // 2


def rollout_outputs(env, params, keys, traced: bool) -> dict:
    """Rollouts from each of ``keys`` through gymnax's own ``step``, with its
    auto-reset and random actions (gymnax's, so a faster ``step`` on the env
    changes no rollout and the rollouts test the plant alone): each step's observation, reward, end flags
    (``done`` when the auto-reset ran) and info, and the last state; params as
    an input or closed over."""
    import jax
    import jax.numpy as jnp
    from gymnax.environments.environment import Environment

    space, steps = env.action_space(params), rollout_steps(params)

    def run(key, p):
        k_reset, k_act, k_step = jax.random.split(key, 3)
        obs, state = env.reset(k_reset, p)

        def body(carry, t):
            a = space.sample(jax.random.fold_in(k_act, t))
            k = jax.random.fold_in(k_step, t)
            obs, state, r, term, trunc, info = Environment.step(env, k, carry, a, p)
            out = {"obs": obs, "reward": r, "terminated": term, "truncated": trunc}
            return state, {**out, "done": term | trunc, "info": info}

        state, out = jax.lax.scan(body, state, jnp.arange(steps))
        return {**out, "state": state}

    if traced:
        return jax.jit(jax.vmap(run, in_axes=(0, None)))(keys, params)
    return jax.jit(jax.vmap(lambda k: run(k, params)))(keys)


def rollout_digest(env, params, keys, traced: bool) -> str:
    """The rollouts' bytes, then how many steps tripped and how many ran the
    auto-reset, so a proof shows what its rollouts went through."""
    import jax

    out, h = rollout_outputs(env, params, keys, traced), hashlib.sha256()
    for leaf in jax.tree_util.tree_leaves(out):
        h.update(_bytes(leaf))
    trips, resets = int(out["terminated"].sum()), int(out["done"].sum())
    return f"{h.hexdigest()[:16]} trips={trips} resets={resets}"


def _rollouts(out: dict, prefix: str, configs: dict, env) -> None:
    keys = rollout_keys()
    n = len(keys) - RANDOM_KEYS
    for name, p in configs.items():
        for mode in ("traced", "constant"):
            for keyset, ks in (("fixed", keys[:n]), ("random", keys[n:])):
                _guarded(out, f"{prefix}/{name}/{mode}/{keyset}",
                         lambda: rollout_digest(env, p, ks, mode == "traced"))  # fmt: skip


def _builder(spec):
    """``observation_only_mpc``, where ``scripts/record_v1.py`` finds it."""
    import importlib

    package = type(spec.make_env()).__module__.rsplit(".", 1)[0]
    for name in (f"target_gym.observing.{spec.name}", f"{package}.oracle"):
        try:
            module = importlib.import_module(name)
        except ModuleNotFoundError:
            continue
        if getattr(module, "observation_only_mpc", None) is not None:
            return module.observation_only_mpc
    return None


def episodes(spec, parts) -> dict:
    """The episodes of ``parts`` (``EPISODES``) for task ``spec``."""
    from target_gym import api, scenarios, scoring_runs
    from target_gym.experts.mpc import plan_params
    from target_gym.runners.runners import reads_state

    env, params, out = spec.make_env(), spec.make_test_params(), {}
    if "expert" in parts and spec.has_pid:
        host = spec.make_pid()
        _guarded(out, "expert/host",
                 lambda: _episode(env, params, lambda o, s: host(o), EXPERT_STEPS))  # fmt: skip
    if "oracle" in parts and spec.has_mpc:
        oracle = api.make_oracle(spec.name)
        _guarded(out, "oracle/episode",
                 lambda: _episode(env, params, oracle.step, PLANNER_STEPS))  # fmt: skip
    build = _builder(spec)
    if "mpc_line" in parts and build is not None:
        heaviest = max(scenarios.suite(spec), key=lambda s: s.weight)
        p = scenarios.params_for(spec, heaviest)
        line = build(env, p, plan_params(spec, p))
        if callable(getattr(line, "reset", None)):
            line.reset()
        act = line if reads_state(line) else (lambda o, s: line(o))
        _guarded(out, "mpc_line/episode", lambda: _episode(env, p, act, PLANNER_STEPS))
    if "plant-rollout" in parts:
        _rollouts(out, "plant-rollout", _params_by_name(spec), env)
    if "runs-rollout" in parts and spec.name in scoring_runs.PROTOCOLS:
        for scenario in scoring_runs.weights(spec.name):
            s, p = scoring_runs.stream(spec.name, scenario)
            _rollouts(out, "runs-rollout", {scenario: p}, s)
    if "runs" in parts and spec.name in scoring_runs.PROTOCOLS:
        scenario = next(iter(scoring_runs.weights(spec.name)))
        ctrl = spec.make_pid_controller()
        for name, run in (
            ("functional", lambda: scoring_runs.run_functional(
                spec.name, scenario, ctrl.act, ctrl.init_state, [0, 1], steps=PLANNER_STEPS)),
            ("host", lambda: scoring_runs.run(spec.name, scenario, "pid", [0, 1], steps=PLANNER_STEPS)),
        ):  # fmt: skip
            _guarded(out, f"runs/{name}",
                     lambda run=run: hashlib.sha256(json.dumps(run(), sort_keys=True,
                         default=float.hex).encode()).hexdigest()[:16])  # fmt: skip
    return out


# --- stamps ------------------------------------------------------------------


def stamps(task: str, tree: pathlib.Path) -> tuple[dict, dict]:
    """``({kind: stamp}, {kind: files it hashed})`` for ``task`` as the tree
    stands; the files relative to ``tree``."""
    from target_gym import charter, provenance, registry, v1

    spec = registry.get(task)
    kinds = {"env": lambda: provenance.environment_fingerprint(spec)}
    kinds["expert"] = lambda: provenance.expert_fingerprint(spec)
    for level in provenance.GAIN_LEVELS:
        if level != provenance.SHIPPED_LEVEL and spec.has_pid:
            kinds[f"expert@{level:g}"] = lambda level=level: (
                provenance.expert_fingerprint(spec, level)
            )
    if spec.make_mpc is not None:
        kinds["oracle"] = lambda: provenance.oracle_fingerprint(spec)
    if _builder(spec) is not None:  # with or without an oracle (plane, cstr)
        kinds["mpc_line"] = lambda: provenance.mpc_line_fingerprint(spec)
    kinds["charter"] = lambda: charter.current(task)["fingerprints"]
    if task in v1.frozen():
        kinds["v1"] = lambda: v1.manifest(task)["parts"]
    original, fed = provenance._digest_paths, set()

    def recording(paths):
        paths = list(paths)
        fed.update(str(pathlib.Path(p).resolve().relative_to(tree)) for p in paths)
        return original(paths)

    values, feeds = {}, {}
    provenance._digest_paths = recording
    try:
        for kind, make in kinds.items():
            fed.clear()
            try:
                value = make()
            except KeyError:  # no gains at that level: no stamp
                continue
            except Exception as err:  # recorded: one that moves is refused
                value = f"error: {type(err).__name__}: {str(err)[:160]}"
            got = value if isinstance(value, dict) else {"": value}
            for sub, v in got.items():
                name = f"{kind}.{sub}" if sub else kind
                values[name], feeds[name] = v, sorted(fed)
    finally:
        provenance._digest_paths = original
    return values, feeds


def _progress(done: int) -> None:
    """Tell labd how far the proof has come, when it runs there: ``PROVE_AT``
    holds this dump's offset and the proof's total."""
    path, at = os.environ.get("LAB_PROGRESS"), os.environ.get("PROVE_AT")
    if path and at:
        offset, total = map(int, at.split(","))
        tmp = pathlib.Path(f"{path}.tmp")
        tmp.write_text(json.dumps({"done": offset + done, "total": total}))
        os.replace(tmp, path)


def dump(tasks, parts: dict) -> dict:
    """Stamps and programs by task; with ``parts``, only the episodes
    ``parts[task]`` asks for."""
    import jax

    import target_gym
    from target_gym import registry

    tree = pathlib.Path(target_gym.__file__).resolve().parents[2]
    out = {"meta": {"jax": jax.__version__, "python": sys.version.split()[0]}}
    out["tasks"] = {}
    for done, task in enumerate(tasks):
        spec = registry.get(task)
        if parts:
            row = {"programs": episodes(spec, set(parts.get(task, ())))}
        else:
            values, feeds = stamps(task, tree)
            row = {"stamps": values, "feeds": feeds, "programs": programs(spec)}
        out["tasks"][task] = row
        _progress(done + 1)
    return out


# --- the verdict ---------------------------------------------------------------


def verdict(base: dict, head: dict, changed) -> dict:
    """``{task: result}``: which stamps moved, the parts they need, whether
    those parts are identical, and why a task is refused."""
    out, hasher = {}, HASHER in changed
    # With every stamp moved, a stamp moved for another reason cannot be told
    # apart, so each other changed module must be one a compared part runs.
    loose = [
        f
        for f in changed
        if hasher
        and f != HASHER
        and f.startswith("src/")
        and f.endswith(".py")
        and cover(f) is None
    ]
    for task, b in base["tasks"].items():
        h = head["tasks"].get(task, {"stamps": {}, "feeds": {}, "programs": {}})
        kinds = sorted(set(b["stamps"]) | set(h["stamps"]))
        moved = {
            k: [b["stamps"].get(k), h["stamps"].get(k)]
            for k in kinds
            if b["stamps"].get(k) != h["stamps"].get(k)
        }
        reasons, parts = [], set()
        for kind in moved:
            root = kind.split("@")[0].split(".")[0]
            if root in PRIMARY:
                parts.add(PRIMARY[root])
            feeds = set(b["feeds"].get(kind, ())) | set(h["feeds"].get(kind, ()))
            hit = [f for f in changed if f in feeds]
            if not hit and not hasher:
                reasons.append(f"{kind} moved, but no changed file feeds it")
            for f in hit:
                if cover(f) is None:
                    reasons.append(f"{kind} is fed by {f}, which no part runs")
                else:
                    parts.add(cover(f))
        if moved:
            reasons += [
                f"{f} changed beside the hasher, and no part runs it" for f in loose
            ]
        if hasher and moved:
            names = set(b["programs"]) | set(h["programs"])
            parts |= {
                PART_OF[n.split("/")[0]] for n in names if n.split("/")[0] in PART_OF
            }
        compared, differs = {}, []
        for part in sorted(parts):
            names = sorted(
                n
                for n in set(b["programs"]) | set(h["programs"])
                if PART_OF.get(n.split("/")[0]) == part
            )
            values = [b["programs"].get(n) for n in names]
            values += [h["programs"].get(n) for n in names]
            if not names or any(v is None or v.startswith("error") for v in values):
                reasons.append(f"no clean {part} programs or episodes to compare")
            differs += [
                n for n in names if b["programs"].get(n) != h["programs"].get(n)
            ]
            compared |= {n: h["programs"].get(n) for n in names}
        differs, by_rollouts = _proven_by_rollouts(
            b["programs"], h["programs"], differs
        )
        if differs:
            reasons.append(f"{len(differs)} programs or episodes differ")
        out[task] = {
            "stamps": b["stamps"],
            "moved": moved,
            "parts": sorted(parts),
            "differs": differs,
            "by_rollouts": by_rollouts,
            "compared": compared,
            "proven": not reasons,
            "reason": "; ".join(reasons) or None,
        }
    return out


def _is_program(name: str) -> bool:
    return name.endswith(("/traced", "/constant"))


def _proven_by_rollouts(b: dict, h: dict, differs: list) -> tuple[list, list]:
    """``differs`` less each part's changed traced programs that the part's rollouts
    prove, and those programs: a part with rollouts whose only differences are
    traced programs. A rollout that differs stays in ``differs``, since a rollout is
    no traced program, and one missing or failed at either tree refuses the
    part in ``verdict``."""
    kept, proven = list(differs), []
    for part, prefix in ROLLED.items():
        mine = [n for n in differs if PART_OF.get(n.split("/")[0]) == part]
        rolled = any(n.split("/")[0] == prefix for n in set(b) | set(h))
        if mine and rolled and all(_is_program(n) for n in mine):
            kept = [n for n in kept if n not in mine]
            proven += mine
    return kept, sorted(proven)


def second_round(first: dict) -> dict:
    """``{task: parts}`` the second round runs: the episodes of each part the
    first verdict asks for, and the rollouts of a plant or a stream whose
    traced programs differ."""
    out = {}
    for task, r in first.items():
        need = [p for p in r["parts"] if p in EPISODES]
        roots = {PART_OF.get(n.split("/")[0]) for n in r["differs"] if _is_program(n)}
        need += [ROLLED[p] for p in sorted(ROLLED) if p in r["parts"] and p in roots]
        if need:
            out[task] = need
    return out


# --- the re-stamp ----------------------------------------------------------------


def substitute(root: pathlib.Path, mapping: dict) -> list[pathlib.Path]:
    """Replace each stamp of ``mapping``, as a whole JSON string, in every
    record under ``root``; returns the files changed. The identity proofs keep
    the stamps they compared."""
    changed = []
    for path in sorted(pathlib.Path(root).rglob("*.json")):
        if PROOFS.name in path.relative_to(root).parts:
            continue
        text = path.read_text()
        new = text
        for old, value in mapping.items():
            new = new.replace(f'"{old}"', f'"{value}"')
        if new != text:
            path.write_text(new)
            changed.append(path)
    return changed


def restamp_note(
    label: str, base: str, head: str, earlier: str, rollouts: bool = False
) -> str:
    note = (
        f"Re-stamped in place on {_dt.date.today().isoformat()} by proof {label} "
        f"(scripts/prove_identity.py, {base[:8]} to {head[:8]}): the traced "
        "programs and host episodes its stamps cover are identical, params "
        "traced and constant."
    )
    if rollouts:
        note += (
            " The plant's traced programs changed, and its rollouts are "
            "bit-identical: whole episodes through the auto-reset, every "
            "scenario, the scoring seeds and drawn keys, params traced and "
            "constant."
        )
    return f"{note} Earlier note: {earlier}" if earlier else note


def named_proofs(note: str) -> list[str]:
    return _PROOF_NAME.findall(note)


def proven_task(proof: dict, task: str) -> dict:
    if task not in proof["tasks"]:
        raise AssertionError(f"proof {proof['label']} does not cover {task}")
    return proof["tasks"][task]


def restamp(label: str) -> list[str]:
    """Apply proof ``label`` to the records of every task it proves."""
    from target_gym import records, registry, v1

    proof = json.loads((PROOFS / f"{label}.json").read_text())
    tasks = {t: r for t, r in proof["tasks"].items() if r["proven"] and r["moved"]}
    held = {t: dict(r["stamps"]) for t, r in tasks.items()}
    parts = {t: dict(m["parts"]) for t, m in v1.frozen().items() if t in tasks}
    for task, r in tasks.items():
        now = stamps(task, ROOT)[0]
        stale = [k for k, (_, new) in r["moved"].items() if now.get(k) != new]
        if stale:
            raise SystemExit(f"{task}: the tree moved since proof {label}: {stale}")
    # Stamps that hash records move again once the records they read are
    # re-stamped: follow them until none moves.
    for _ in range(6):
        mapping = {}
        for task in tasks:
            now = stamps(task, ROOT)[0]
            for kind, old in held[task].items():
                if kind in now and now[kind] != old:
                    mapping[old], held[task][kind] = now[kind], now[kind]
        if not mapping:
            break
        substitute(DATA, mapping)
    for task, r in tasks.items():
        spec = registry.get(task)
        entry = records.load("env_versions")[spec.versioned_name]
        if "env" in r["moved"]:
            entry["note"] = restamp_note(
                label,
                proof["base"],
                proof["head"],
                entry.get("note", ""),
                rollouts=bool(r.get("by_rollouts")),
            )
            entry["stamped"] = _dt.datetime.now(_dt.timezone.utc).isoformat(
                timespec="seconds"
            )
            records.write("env_versions", spec.versioned_name, entry)
        if task in v1.frozen():
            path = v1.path(task)
            manifest = json.loads(path.read_text())
            was = {k: v for k, v in parts[task].items() if manifest["parts"][k] != v}
            manifest.setdefault("restamps", []).append(
                {"on": _dt.date.today().isoformat(), "proof": label, "parts": was}
            )
            path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
            if v1.changes(task):
                raise SystemExit(f"{task}: parts still moved: {v1.changes(task)}")
    return sorted(tasks)


# --- the command line ----------------------------------------------------------


def _changed(base: str) -> list[str]:
    def git(*args):
        out = subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True)
        return out.stdout.decode().split()

    files = git("diff", "--name-only", base) + git(
        "ls-files", "--others", "--exclude-standard"
    )
    return sorted(set(files))


def _run_dump(src: pathlib.Path, out: pathlib.Path, tasks, parts, at) -> dict:
    cmd = [sys.executable, __file__, "dump", "--src", str(src), "--out", str(out)]
    cmd += ["--tasks", *tasks, "--parts", json.dumps(parts)]
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "PROVE_AT": "%d,%d" % at}
    subprocess.run(cmd, check=True, env=env)
    return json.loads(out.read_text())


def prove(base: str, label: str, tasks) -> dict:
    """Compare ``base`` with the working tree, and write proof ``label``."""
    sha = subprocess.run(["git", "rev-parse", base], cwd=ROOT, check=True,
                         capture_output=True).stdout.decode().strip()  # fmt: skip
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
                          capture_output=True).stdout.decode().strip()  # fmt: skip
    changed = _changed(sha)
    data = [f for f in changed if f.startswith("src/target_gym/data/")]
    data = [f for f in data if not f.startswith("src/target_gym/data/identity_proofs/")]
    if data:
        raise SystemExit(
            f"a re-stamp proves code only, and these records changed: {data}"
        )
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)
        tar = subprocess.run(["git", "archive", sha, "src", "scripts"], cwd=ROOT,
                             check=True, capture_output=True).stdout  # fmt: skip
        (tmp / "base").mkdir()
        subprocess.run(["tar", "-x", "-C", str(tmp / "base")], input=tar, check=True)
        n = len(tasks)
        b = _run_dump(tmp / "base" / "src", tmp / "b.json", tasks, {}, (0, 2 * n))
        h = _run_dump(ROOT / "src", tmp / "h.json", tasks, {}, (n, 2 * n))
        need = second_round(verdict(b, h, changed))
        if need:
            more, m = list(need), len(need)
            for row, src, name, offset in (
                (b, tmp / "base" / "src", "b2", 2 * n),
                (h, ROOT / "src", "h2", 2 * n + m),
            ):
                at = (offset, 2 * n + 2 * m)
                extra = _run_dump(src, tmp / f"{name}.json", more, need, at)
                for t in more:
                    row["tasks"][t]["programs"] |= extra["tasks"][t]["programs"]
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=ROOT,
                                capture_output=True).stdout.strip())  # fmt: skip
    proof = {"label": label, "base": sha, "head": head, "dirty": dirty}
    proof |= {"date": _dt.date.today().isoformat(), "changed": changed, **h["meta"]}
    proof["tasks"] = verdict(b, h, changed)
    PROOFS.mkdir(parents=True, exist_ok=True)
    (PROOFS / f"{label}.json").write_text(
        json.dumps(proof, indent=1, sort_keys=True) + "\n"
    )
    return proof


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dump", help="one tree's stamps, programs and episodes")
    d.add_argument("--src", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--tasks", nargs="+", required=True)
    d.add_argument("--parts", default="{}", help="JSON {task: [episode parts]}")
    p = sub.add_parser("prove", help="compare a base commit with the working tree")
    p.add_argument("--base", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--tasks", nargs="*")
    r = sub.add_parser("restamp", help="apply a proof to the records")
    r.add_argument("label")
    args = ap.parse_args()
    if args.cmd == "dump":
        sys.path.insert(0, str(pathlib.Path(args.src).resolve()))
        import target_gym

        if (
            not pathlib.Path(target_gym.__file__)
            .resolve()
            .is_relative_to(pathlib.Path(args.src).resolve())
        ):
            raise SystemExit(
                f"target_gym resolved to {target_gym.__file__}, not {args.src}"
            )
        out = dump(args.tasks, json.loads(args.parts))
        pathlib.Path(args.out).write_text(json.dumps(out, sort_keys=True))
        return 0
    sys.path.insert(0, str(ROOT / "src"))
    if args.cmd == "prove":
        from target_gym.registry import REGISTRY

        proof = prove(args.base, args.label, args.tasks or sorted(REGISTRY))
        for task, r in sorted(proof["tasks"].items()):
            if r["moved"]:
                state = "proven" if r["proven"] else f"refused: {r['reason']}"
                print(f"{task}: {len(r['moved'])} stamps moved, {state}")
        print(f"wrote {PROOFS / (args.label + '.json')}")
        return 0
    print("re-stamped:", ", ".join(restamp(args.label)) or "none")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
