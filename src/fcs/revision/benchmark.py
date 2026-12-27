"""Scheduler-only runtime against the number of clients (no training).

Measure every method on ONE machine with nothing else running.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from pathlib import Path

import numpy as np

from ..baselines import PolicyFeedback
from ..deadlines import ResourceReservation, evaluate_deadline_group
from ..reproducibility import keyed_seed
from .policies import LABELS, create_policy
from .run import Study, build_block
from .tasks import TASKS, head_payload_bytes

METHODS = ("random", "fedcs", "oort", "powd", "fedfair3", "fedcsga", "rbcsf", "longfed", "divfl", "greedy", "ga")


def measure(clients: int, methods, rounds: int, repeats: int, availability: str, warmup: int = 3) -> list[dict]:
    spec = TASKS["cifar10"]
    labels = np.random.default_rng(0).integers(0, 10, size=45000)
    rows = []
    for repeat in range(1, repeats + 1):
        study = Study("benchmark", "", {"cifar10": {}}, list(methods), [0.5], [repeat], clients=clients,
                      rounds=rounds + warmup, test_last_rounds=1)
        block = build_block(study, {"task": "cifar10", "pressure": "moderate", "alpha": 0.5,
                                    "partition": repeat}, spec, labels)
        ids, deadline = block.partition.client_ids, block.deadline
        dimension = head_payload_bytes(spec.factory()) // 4
        order = np.random.default_rng(repeat).permutation(len(methods))
        for method in (methods[i] for i in order):
            policy = create_policy(method, tuple(block.clients.values()), 7,
                                   clients_per_round=study.clients_per_round, request_rate=study.request_rate)
            for round_id in range(1, rounds + warmup + 1):
                now = (round_id - 1) * study.round_seconds
                online = tuple(c for c in ids if availability == "all"
                               or block.environment.current_status(c, now) == "eligible")
                candidates = {c: block.clients[c] for c in online if evaluate_deadline_group(
                    (c,), {c: ResourceReservation(c, True, block.clients[c].compute_seconds,
                                                  block.clients[c].upload_seconds)},
                    deadline, metadata_seconds=0.0).feasible}
                rng = np.random.default_rng(keyed_seed("benchmark-report", repeat, round_id))
                vectors = dict(zip(ids, rng.normal(0.02, 0.1, size=(clients, dimension))))
                losses = dict(zip(ids, rng.random(clients) + 1))
                clock = time.perf_counter()
                request = policy.declare_reports(round_id, online, study.clients_per_round)
                reports = vectors if request.kind == "gradient_probe" else {
                    c: losses[c] for c in request.client_ids}
                decision = policy.prepare_selection(round_id, candidates, reports, deadline, 0.0)
                elapsed = time.perf_counter() - clock
                feedback = [PolicyFeedback(c, True, True, "success", block.clients[c].duration,
                                           losses[c] ** 2 * 10, 10, losses[c]) for c in decision.final_group]
                clock = time.perf_counter()
                policy.receive_feedback(round_id, feedback)
                elapsed += time.perf_counter() - clock
                if round_id > warmup:
                    rows.append({"clients": clients, "availability": availability, "method": method,
                                 "repeat": repeat, "round": round_id - warmup,
                                 "candidates": len(candidates), "seconds": elapsed})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clients", default="50,100,200,300,500")
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--availability", choices=("traces", "all"), default="traces",
                        help="'all' keeps every client online: the worst case")
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.output.exists():
        parser.error(f"{arguments.output} exists; choose a new file")
    rows = []
    for count in (int(v) for v in arguments.clients.split(",")):
        rows += measure(count, tuple(arguments.methods.split(",")), arguments.rounds, arguments.repeats,
                        arguments.availability)
        for method in arguments.methods.split(","):
            chosen = [r["seconds"] for r in rows if r["clients"] == count and r["method"] == method]
            print(f"N={count:<4} {LABELS[method]:34} median {1000 * np.median(chosen):8.2f} ms", flush=True)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    arguments.output.with_suffix(".machine.json").write_text(json.dumps({
        "processor": platform.processor(), "system": platform.platform(), "python": platform.python_version(),
        "numpy": np.__version__, "rounds": arguments.rounds, "repeats": arguments.repeats}, indent=2) + "\n")


if __name__ == "__main__":
    main()
