"""The machinery every task's oracle shares: one constrained solver (``ipm``),
one multiple-shooting problem builder (``shooting``), and the receding-horizon
controller that runs a task's problem (``controller``). The oracles declare
their data in ``EnvSpec.oracle_data``, and their oracle fingerprint covers
these modules.
"""
