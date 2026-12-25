"""Observation-only MPCs built outside their task's package.

A finished task has an observation-only MPC line (owner, 2026-12-08), which
``scripts/record_v1.py`` builds with ``observation_only_mpc(env, params, plan)``
from ``observing/<task>.py`` here, else from the task's package's ``oracle``
module, which may serve several tasks: a task's own builder wins. Every module in a task's package is hashed (``provenance._env_sources``):
into the plant stamp, unless its name gives it to the oracle's or the expert's
part. A builder added there would move a stamp, and with it every record and a
frozen task's manifest. Nothing here is in any part; the MPC line's own stamp
covers the task's module and every module here it imports, transitively, such as
a helper several builders share (``_<name>.py``, by convention), so changing a
helper moves the stamp of each task importing it and of no other
(``provenance.mpc_line_fingerprint``).
"""
