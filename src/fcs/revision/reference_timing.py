"""Instance-local observational timers; no edits/patches to historical globals."""
from __future__ import annotations

import time
import types


SCOPES = {
    "reference_construction_seconds": "actual build_reference_archive call; resource-only feasible reference pool, not GA persistent memory",
    "reference_solver_seconds": "actual solve_archive_mixture call, with unchanged inputs and output",
    "reference_other_seconds": "outer total minus disjoint construction/solver intervals: reservations, service matrix, requests, clipping and assignment plus timer overhead",
    "reference_total_seconds": "entire existing capacity_limited_arrivals call, including all return/failure paths",
    "reference_seconds": "alias of reference_total_seconds; legacy ABC search_module.reference_seconds remains its slightly enclosing native timer",
}


def clone_with_globals(function, replacements):
    """Identical bytecode/defaults/closures; replace only named call boundaries."""
    namespace = dict(function.__globals__)
    namespace.update(replacements)
    cloned = types.FunctionType(function.__code__, namespace, function.__name__, function.__defaults__, function.__closure__)
    cloned.__kwdefaults__ = function.__kwdefaults__
    return cloned


def validate_timings(record, tolerance=1e-9):
    import math
    keys = ("reference_construction_seconds", "reference_solver_seconds", "reference_other_seconds", "reference_total_seconds")
    if any(not math.isfinite(record[k]) or record[k] < 0 for k in keys):
        raise RuntimeError("nonfinite/negative reference timing")
    if abs(sum(record[k] for k in keys[:3]) - record[keys[3]]) > tolerance:
        raise RuntimeError("reference component timers do not reconcile")
    if record["reference_seconds"] != record["reference_total_seconds"]:
        raise RuntimeError("reference_seconds alias differs from total")


def instrument_policy(policy, *, clock=time.perf_counter_ns):
    """Attach local call proxies, keeping algorithm functions and module globals intact."""
    if getattr(policy, "_split_timing_installed", False):
        raise ValueError("timing already installed")
    original = policy.capacity_limited_arrivals.__func__
    active = {}

    def stage(name):
        function = original.__globals__[name]
        key = "construction_ns" if name == "build_reference_archive" else "solver_ns"
        def measured(*args, **kwargs):
            started = clock()
            try:
                return function(*args, **kwargs)
            finally:
                active[key] += clock() - started
        return measured

    timed = clone_with_globals(original, {n: stage(n) for n in ("build_reference_archive", "solve_archive_mixture")})

    def reference(self, *args, **kwargs):
        active.clear()
        active.update(construction_ns=0, solver_ns=0)
        started, failure = clock(), None
        try:
            return timed(self, *args, **kwargs)
        except BaseException as error:
            failure = type(error).__name__
            raise
        finally:
            total = clock() - started
            other = total - active["construction_ns"] - active["solver_ns"]
            self._reference_timing = {
                "reference_construction_seconds": active["construction_ns"] / 1e9,
                "reference_solver_seconds": active["solver_ns"] / 1e9,
                "reference_other_seconds": other / 1e9,
                "reference_total_seconds": total / 1e9, "reference_seconds": total / 1e9,
                "state": "failed" if failure else "ok", "failure_type": failure,
                "scopes": SCOPES}

    policy.capacity_limited_arrivals = types.MethodType(reference, policy)
    prepare = policy.prepare_selection.__func__
    if policy.search == "ga":
        search = prepare.__globals__["genetic_search"]
        def ga(*args, **kwargs):
            started = clock()
            try:
                return search(*args, **kwargs)
            finally:
                policy._ga_search_seconds = (clock() - started) / 1e9
        prepare = clone_with_globals(prepare, {"genetic_search": ga})

    def selection(self, *args, **kwargs):
        self._ga_search_seconds = None
        return prepare(self, *args, **kwargs)

    policy.prepare_selection = types.MethodType(selection, policy)
    policy._split_timing_installed = True
    return policy
