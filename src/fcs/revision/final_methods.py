"""Separately named final component variants; original candidate files untouched."""
from __future__ import annotations

import types

import numpy as np

from .bee_search import BeePolicy, CountedProblem
from .coverage_information import InformationPolicy, make_policy, Pipeline, ARMS, POLICY_DOMAIN
from .policies import create_policy
from ..reproducibility import keyed_seed
from .reference_timing import clone_with_globals, instrument_policy


class RejectingProblem(CountedProblem):
    """Reject an infeasible proposal to empty, never repair its member set.

    Empty is the safe proposal fallback; the feasible greedy incumbent is retained.
    Greedy itself still checks feasibility. This does NOT remove all enforcement.
    """
    def repair(self, group):
        self.rejected_proposals = getattr(self, "rejected_proposals", 0) + 1
        self.calls[self.phase]["rejected_infeasible_proposals"] = self.calls[self.phase].get("rejected_infeasible_proposals",0)+1
        return (), 0


class RejectingInformationPolicy(InformationPolicy):
    def prepare_selection(self, round_id, candidates, reports, deadline, metadata_seconds):
        self.cache_before = self.cache.before(round_id)
        self.decision_vectors = self.cache.vectors(tuple(sorted(candidates)))
        self.last_receipt = {}
        original = clone_with_globals(BeePolicy.prepare_selection, {"CountedProblem": RejectingProblem})
        result = original(self, round_id, candidates, self.decision_vectors, deadline, metadata_seconds)
        result.evidence["proposal_rule"] = "infeasible proposals replaced by feasible empty proposal; native feasible greedy incumbent retained; no density repair"
        return result


class ZeroCoverageInformationPolicy(InformationPolicy):
    """Only remove coverage from scoring; retain probes/cache/payload costs."""
    def prepare_selection(self, round_id, candidates, reports, deadline, metadata_seconds):
        self.cache_before = self.cache.before(round_id)
        self.decision_vectors = {c: np.zeros(1) for c in sorted(candidates)}
        self.last_receipt = {}
        zero = lambda vectors: np.zeros((len(vectors), len(vectors)))
        original = clone_with_globals(BeePolicy.prepare_selection, {"similarity_matrix": zero})
        return original(self, round_id, candidates, self.decision_vectors, deadline, metadata_seconds)


def information_mode(method):
    if method == "abc_fresh":
        return "abc_fresh"
    if method in ("abc_cached", "abc_zero_coverage", "cached_greedy", "cached_invitation", "cached_reject"):
        return "abc_cached"
    return method


def policy_factory(method, population, root, *, context=None, **kwargs):
    # Root is common across methods. The existing factory adds its original
    # arm-domain isolation; component arms own separate instances with a common
    # full-candidate starting seed for a matched component intervention.
    if method in ARMS and method!="abc_fresh":
        return make_policy(method, population, root, context=context, **kwargs)
    if method in ("fedcs", "oort", "powd", "fedfair3", "longfed", "divfl"):
        # The pilot factory deliberately whitelisted only its six arms. Route
        # other already-supported adapters through the SAME existing factory,
        # preserving the pilot's arm-isolated seed convention, not adding code
        # to or changing any baseline implementation.
        p = create_policy(method, population, keyed_seed(POLICY_DOMAIN, root, method), **kwargs)
        if context is not None:context.policy=p
        return p
    mode = information_mode(method)
    # Component contrasts use separate RNG instances with the full candidate's
    # starting search seed (common random numbers), not an extra seed change.
    independent = keyed_seed(POLICY_DOMAIN, root, "abc_cached")
    options = dict(kwargs.pop("options", None) or {})
    kwargs.pop("clients_per_round")
    cls = RejectingInformationPolicy if method == "cached_reject" else ZeroCoverageInformationPolicy if method == "abc_zero_coverage" else InformationPolicy
    p = cls(population, independent, mode=mode, **kwargs, **options)
    if method == "cached_greedy":
        p.enabled = False
    if method == "cached_invitation":
        p.credit = "selection"
    p.policy_name="CACHED_COMPONENT_"+method.upper()
    p = instrument_policy(p)
    if context is not None:
        context.policy = p
    return p


def pipeline(method, base):
    """Reuse exact probe/cache/training call boundaries for the canonical mode."""
    p = Pipeline(information_mode(method), base)
    def factory(self, name, population, root, **kwargs):
        return policy_factory(method, population, root, context=self, **kwargs)
    p.factory = types.MethodType(factory, p)
    return p
