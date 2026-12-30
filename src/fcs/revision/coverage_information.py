"""Isolated coverage-information intervention; native ABC/search/queues unchanged.

The runner binds these objects locally. Historical run_one and policy globals are
never patched. Unknown cache entries are masked in a candidate-sized coverage
matrix, not fabricated gradient reports or imputed cache entries.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import replace

import numpy as np

from ..baselines import ReportRequest
from ..reproducibility import keyed_seed
from . import run
from .bee_search import BeePolicy
from .policies import create_policy
from .reference_timing import instrument_policy, clone_with_globals


ARMS = ("abc_fresh", "abc_cached", "abc_no_coverage", "random", "fedcsga", "rbcsf")
POLICY_DOMAIN = "coverage-information-development-v1"


class GradientCache:
    def __init__(self):
        self.entries = {}

    def vectors(self, ids):
        dimension = next(iter(self.entries.values()))["dimension"] if self.entries else 1
        # These zeros implement a mask only. They are never stored as reports.
        return {c: self.entries[c]["vector"] if c in self.entries else np.zeros(dimension) for c in ids}

    def receive(self, pending, accepted, round_id):
        if not set(accepted) <= set(pending):
            raise RuntimeError("accepted payload lacks dispatched probe")
        first = []
        for c in accepted:
            value = pending[c]
            if value["computed_round"] != round_id:
                raise RuntimeError("pending representation from wrong round")
            if c not in self.entries:
                first.append(c)
            self.entries[c] = {**value, "received_round": round_id, "vector": value["vector"].copy()}
        return sorted(first)

    def before(self, round_id):
        if any(v["received_round"] >= round_id for v in self.entries.values()):
            raise RuntimeError("cache exposes information received after decision boundary")
        return {c: {k: v for k, v in x.items() if k != "vector"} for c, x in self.entries.items()}


class InformationPolicy(BeePolicy):
    def __init__(self, *args, mode, **kwargs):
        super().__init__(*args, enabled=True, **kwargs)
        if mode not in ARMS[:3]:
            raise ValueError("unknown coverage information mode")
        self.mode, self.cache = mode, GradientCache()
        self.pending, self.last_receipt = {}, {}

    def declare_reports(self, round_id, available, k):
        if self.mode == "abc_fresh":
            return super().declare_reports(round_id, available, k)
        self._online = tuple(sorted(available))
        return ReportRequest("resource", self._online, 16, False,
                             "two float64 compute/upload reservations; no pre-round gradients")

    def prepare_selection(self, round_id, candidates, reports, deadline, metadata_seconds):
        self.cache_before = self.cache.before(round_id)
        ids = tuple(sorted(candidates))
        self.decision_vectors = reports if self.mode == "abc_fresh" else self.cache.vectors(ids)
        if self.mode == "abc_no_coverage":
            self.decision_vectors = {c: np.zeros(1) for c in ids}
        self.last_receipt = {}
        if self.mode != "abc_no_coverage":
            # The fresh arm executes the original BeePolicy body with no changes.
            return super().prepare_selection(round_id, candidates, self.decision_vectors, deadline, metadata_seconds)
        # Same body and original coefficient; replace only similarity with a zero
        # matrix. Thus effective coverage is exactly zero, including repair scores.
        zero = lambda vectors: np.zeros((len(vectors), len(vectors)))
        native = clone_with_globals(BeePolicy.prepare_selection, {"similarity_matrix": zero})
        return native(self, round_id, candidates, self.decision_vectors, deadline, metadata_seconds)

    def receive_feedback(self, round_id, feedback):
        super().receive_feedback(round_id, feedback)
        if self.mode == "abc_cached":
            accepted = sorted(f.client_id for f in feedback if f.accepted)
            first = self.cache.receive(self.pending, accepted, round_id)
            self.last_receipt = {"received": accepted, "first_time": first,
                "provenance": {c: {k: v for k, v in self.cache.entries[c].items() if k != "vector"} for c in accepted}}
            self.pending = {}


def adjusted_clients(block, task, mode):
    if mode != "abc_cached":
        return block.clients
    # The SAME combined reservation is consumed by candidates, reference, repair,
    # dispatch and realised completion. Deadline/window/reserve are not changed.
    return {c: replace(v, compute_seconds=v.compute_seconds + task.probe_seconds * v.computation_multiplier,
                       upload_seconds=block.environment.upload_seconds(c, block.payload + block.head_payload))
            for c, v in block.clients.items()}


def make_policy(arm, population, seed, *, context=None, **kwargs):
    if arm not in ARMS:
        raise ValueError("unfrozen arm")
    seed = keyed_seed(POLICY_DOMAIN, seed, arm)
    if arm in ARMS[:3]:
        options = dict(kwargs.pop("options", None) or {})
        kwargs.pop("clients_per_round")
        policy = instrument_policy(InformationPolicy(population, seed, mode=arm, **kwargs, **options))
    else:
        policy = create_policy(arm, population, seed, **kwargs)
    if context is not None:
        context.policy = policy
    return policy


def model_digest(state):
    digest = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        digest.update(key.encode() + tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


class Pipeline:
    """Local call bindings around unchanged run_one, no extra evaluation/probes.

    Cached probes occur for ALL dispatched clients before outcomes are inspected.
    Rejected updates are still not trained, as in the existing simulator; their
    probe CPU work IS performed and their modeled reservation IS incurred.
    """
    def __init__(self, arm, base_block):
        self.arm, self.base_block = arm, base_block
        self.policy, self.learner, self.state = None, None, None
        self.round_id = 0
        self.probe_host_seconds = 0.0
        self.provenance_seconds = 0.0
        self.probe_clients = []

    def learner_factory(self, *args, **kwargs):
        real = run.Learner(*args, **kwargs)
        self.learner = real
        owner = self
        class View:
            def __getattr__(self, name):
                return getattr(real, name)

            def state(self):
                owner.state = real.state()
                return owner.state

            def head_gradients(self, clients, state):
                if owner.arm in ("abc_cached", "abc_no_coverage"):
                    raise RuntimeError("forbidden pre-round gradient request")
                started = time.perf_counter()
                result = real.head_gradients(clients, state)
                owner.probe_host_seconds += time.perf_counter() - started
                owner.probe_clients = list(clients)
                return result
        return View()

    def outcome(self, **kwargs):
        if self.arm == "abc_cached":
            group = kwargs["group"]
            started = time.perf_counter()
            vectors = self.learner.head_gradients(group, self.state)
            self.probe_host_seconds += time.perf_counter() - started
            self.probe_clients = list(group)
            provenance_started = time.perf_counter()
            model_sha = model_digest(self.state)
            pending = {}
            for c in group:
                v = np.asarray(vectors[c])
                if v.ndim != 1 or v.dtype != np.float32 or v.nbytes != self.base_block.head_payload or not np.all(np.isfinite(v)):
                    raise RuntimeError("probe representation dtype/payload/finite mismatch")
                indices = self.learner.probes[c].detach().cpu().numpy().astype("<i8")
                pending[c] = dict(vector=v.copy(), client=c, computed_round=self.round_id,
                    model_round=self.round_id - 1, model_sha256=model_sha,
                    probe_indices_sha256=hashlib.sha256(indices.tobytes()).hexdigest(),
                    probe_examples=len(indices), dimension=v.size, dtype=str(v.dtype), bytes=v.nbytes,
                    representation_sha256=hashlib.sha256(v.tobytes()).hexdigest(),
                    computation_charge_seconds=self.learner.data.spec.probe_seconds * self.base_block.clients[c].computation_multiplier)
            self.policy.pending = pending
            self.provenance_seconds += time.perf_counter() - provenance_started
        return run.evaluate_update_outcomes(**kwargs)

    def aggregate(self, values):
        self.state = run.fedavg(values)
        return self.state

    def factory(self, *args, **kwargs):
        return make_policy(*args, context=self, **kwargs)

    def execute(self, *args, **kwargs):
        body = clone_with_globals(run.run_one, {"Learner": self.learner_factory,
            "fedavg": self.aggregate, "evaluate_update_outcomes": self.outcome})
        return body(*args, **kwargs, policy_factory=self.factory, evaluate_test=False)
