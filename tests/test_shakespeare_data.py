from pathlib import Path

import numpy as np
import torch

from fcs.gradient_coverage import build_similarity
from fcs.deadlines import ResourceReservation, evaluate_update_outcomes
from fcs.dropout import ControlledTierDropout
from fcs.shakespeare_data import (
    RevisionShakespeareData,
    collect_shakespeare_gradient_probe,
    load_shakespeare_partition,
    prepare_shakespeare_partition,
)
from fcs.shakespeare import ShakespeareCNN


def test_shakespeare_revision_partitions_are_training_only_and_conservative(tmp_path):
    data = RevisionShakespeareData(Path("data/shakespeare-50"))
    partition = prepare_shakespeare_partition(
        data, tmp_path / "partition", alpha=0.5, partition_seed=58102,
        client_count=5, minimum_examples=2, maximum_attempts=20,
    )
    reloaded = load_shakespeare_partition(partition.root, data)
    assigned = np.concatenate([reloaded.sources_for(client) for client in reloaded.client_ids])
    assert set(assigned) == set(data.train_positions)
    assert len(assigned) == len(np.unique(assigned))
    assert set(assigned).isdisjoint(set(data.protected_positions))
    assert reloaded.manifest["client_semantics"].startswith("synthetic training-only")


def test_shakespeare_probe_is_finite_and_does_not_mutate_model(tmp_path):
    data = RevisionShakespeareData(Path("data/shakespeare-50"))
    partition = prepare_shakespeare_partition(
        data, tmp_path / "partition", alpha=0.5, partition_seed=58102,
        client_count=5, minimum_examples=2, maximum_attempts=20,
    )
    torch.manual_seed(58201)
    model = ShakespeareCNN(data.class_count)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    reports = [
        collect_shakespeare_gradient_probe(
            model=model, prepared=data, partition=partition, client_id=client,
            probe_seed=58206, maximum_examples=4, configuration_sha256="fixture",
        )
        for client in partition.client_ids[:2]
    ]
    assert reports[0].dimension == data.class_count * 128 + data.class_count
    assert reports[0].tensor_payload_bytes == reports[0].dimension * 4
    assert np.all(np.isfinite(reports[0].normalized))
    assert all(torch.equal(before[key], value) for key, value in model.state_dict().items())
    similarity = build_similarity(reports)
    assert similarity.values.shape == (2, 2)


def test_shakespeare_real_outcome_path_applies_controlled_dropout():
    """The workload adapter cannot bypass post-selection controlled outcomes."""
    clients = [f"shakespeare_revision_client_{index:03d}" for index in range(50)]
    provider = ControlledTierDropout.create(
        clients, delta=0.3, assignment_seed=58303, outcome_seed=58304)
    group = ("shakespeare_revision_client_002", "shakespeare_revision_client_000")
    assert [provider.dropped(1, client) for client in group] == [True, False]
    outcomes = evaluate_update_outcomes(
        group=group,
        reservations={client: ResourceReservation(client, True, 0.01, 0.01) for client in group},
        metadata_seconds=0.01,
        scheduler_seconds=0.01,
        deadline_seconds=5.0,
        dropped={client: provider.dropped(1, client) for client in group},
        interval_available=lambda _client, _left, _right: True,
    )
    assert [(item.status, item.accepted, item.dropout) for item in outcomes] == [
        ("dropout", False, True),
        ("success", True, False),
    ]
