from pathlib import Path

from fcs.reproducibility import keyed_seed
from fcs.evaluation_config import load_phase3b_config
from fcs.evaluation_methods import ROWS, ablation_switch_contract


CONFIG = Path("configs/evaluation_methods_pilot.yaml")


def test_phase3b_frozen_config_and_seed_domains_are_strict():
    config = load_phase3b_config(CONFIG)
    assert config.rounds == 8
    assert config.alpha == 0.5
    assert config.controlled_dropout_delta == 0.3
    roots = [
        config.model_seed, config.environment_mapping_seed,
        config.dropout_assignment_seed, config.dropout_outcome_seed,
        config.local_shuffle_seed, config.probe_seed,
        config.reference_archive_seed, *config.method_policy_seeds.values(),
    ]
    assert len(roots) == len(set(roots))
    assert min(roots) == 46001
    assert max(roots) == 46016


def test_phase3b_ablation_rows_differ_only_by_declared_switches():
    config = load_phase3b_config(CONFIG)
    contract = ablation_switch_contract(config)
    switch_keys = {"credit_mode", "repair_enabled", "memory_enabled"}
    common_keys = set(contract["row_a"]) - switch_keys
    common = {key: contract["row_a"][key] for key in common_keys}
    for method, switches in ROWS.items():
        assert {key: contract[method][key] for key in common_keys} == common
        assert tuple(contract[method][key] for key in (
            "credit_mode", "repair_enabled", "memory_enabled")) == switches


def test_phase3b_pairing_stream_is_shared_but_policy_streams_are_isolated():
    config = load_phase3b_config(CONFIG)
    shared_left = keyed_seed(
        "revision-phase3b-local-shuffle", config.local_shuffle_seed, 3,
        "revision_client_007")
    shared_right = keyed_seed(
        "revision-phase3b-local-shuffle", config.local_shuffle_seed, 3,
        "revision_client_007")
    assert shared_left == shared_right
    policy_values = {
        keyed_seed("revision-phase3b-policy", seed, 3)
        for seed in config.method_policy_seeds.values()
    }
    assert len(policy_values) == 9
