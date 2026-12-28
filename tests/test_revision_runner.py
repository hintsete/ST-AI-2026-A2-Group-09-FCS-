import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from fcs.dropout import ControlledTierDropout
from fcs.femnist_evaluation_statistics import exact_wilcoxon
from fcs.revision import ablation, analyse, pilot, run
from fcs.revision.environment import VariableUploadEnvironment, tiered_dropout, verify_traces
from fcs.revision.tasks import Learner, dirichlet_partition, load_task

CPU = torch.device("cpu")
IDS = tuple(f"client_{i:03d}" for i in range(50))


def study(root, **changes):
    values = dict(study_id="t", output_root=str(root), tasks={"synthetic": {"learning_rate": 0.1}},
                  methods=["random", "greedy", "ga"], alphas=[0.5], partitions=[1, 2], clients=140,
                  clients_per_round=3, rounds=5, minimum_client_examples=8, test_last_rounds=2)
    return run.Study(**{**values, **changes}).validate()


def test_tiers_equal_the_published_ones_at_fifty_clients():
    ours = tiered_dropout(IDS, delta=0.3, assignment_seed=9, outcome_seed=4)
    theirs = ControlledTierDropout.create(IDS, delta=0.3, assignment_seed=9, outcome_seed=4)
    assert ours.tiers == theirs.tiers
    sizes = [list(tiered_dropout([str(i) for i in range(n)], delta=.3, assignment_seed=1, outcome_seed=1)
                  .tiers.values()) for n in (100, 300)]
    assert [[s.count(t) for t in ("low", "medium", "high")] for s in sizes] == [[33, 34, 33], [100, 100, 100]]


def test_upload_variation_is_keyed_and_centred():
    path = run.ENVIRONMENT
    make = lambda seed: VariableUploadEnvironment(path, IDS, mapping_seed=1, outcome_seed=seed,
                                                  variation_path=path.with_name("upload_variation.npz"))
    one, same, other = make(1), make(1), make(2)
    draws = [one.upload_slowdown(c, r) for c in IDS for r in range(40)]
    assert draws == [same.upload_slowdown(c, r) for c in IDS for r in range(40)]
    assert draws != [other.upload_slowdown(c, r) for c in IDS for r in range(40)]
    assert 0.9 < np.median(draws) < 1.1 and min(draws) > 0


def test_partition_is_complete_and_meets_minimum():
    labels = np.random.default_rng(0).integers(0, 10, 6000)
    part = dirichlet_partition(labels, clients=100, alpha=0.1, seed=3, minimum=20)
    joined = np.concatenate(list(part.indices.values()))
    assert np.array_equal(np.sort(joined), np.arange(6000))
    assert min(map(len, part.indices.values())) >= 20 and part.moved_examples > 0
    assert part.sha256 == dirichlet_partition(labels, clients=100, alpha=0.1, seed=3, minimum=20).sha256
    assert part.sha256 != dirichlet_partition(labels, clients=100, alpha=0.1, seed=4, minimum=20).sha256


def test_head_gradient_equals_autograd():
    data = load_task("synthetic", None, CPU)
    part = dirichlet_partition(data.labels, clients=10, alpha=0.5, seed=1, minimum=20)
    learner = Learner(data, part, batch_size=32, local_epochs=1, learning_rate=0.1, probe_examples=16,
                      probe_seed=1, model_seed=1)
    state = learner.state()
    fast = learner.head_gradients(part.client_ids[:3], state)
    for client in part.client_ids[:3]:
        learner.model.zero_grad()
        x, y = data.batch("train", learner.probes[client])
        F.cross_entropy(learner.model(x), y).backward()
        exact = torch.cat([learner.head.weight.grad.reshape(-1), learner.head.bias.grad]).numpy()
        assert np.allclose(fast[client], exact, atol=1e-6)


def test_run_resume_and_analysis(tmp_path, capsys):
    plan = study(tmp_path / "out")
    runs = run.plan(plan)
    assert run.execute(plan, runs[:4], CPU, None) == 4
    first = json.loads((tmp_path / "out/runs" / runs[0]["run_id"] / "summary.json").read_text())
    assert run.execute(plan, runs, CPU, None) == 2  # only the missing runs
    again, _ = run.run_one(plan, runs[0], load_task("synthetic", None, CPU))
    timing = {"host_seconds", "scheduler_seconds_total", "scheduler_seconds_median",
              "scheduler_runtime_ms_total", "scheduler_runtime_ms_median", "software",
              "reserve_exceeded_rounds"}
    assert ({k: v for k, v in first.items() if k not in timing}
            == {k: v for k, v in again.items() if k not in timing})
    rows = analyse.load_runs(plan)
    for row in rows:
        assert row["invited"] == (row["accepted"] + row["dropout"] + row["availability_failed"] + row["late"])
        assert sum(row["accepted_counts"].values()) == row["accepted"]
    for partition in (1, 2):
        block = [r for r in rows if r["partition"] == partition]
        for key in ("partition_sha256", "initial_val", "initial_model_sha256", "seeds", "eligible_counts", "deadline"):
            assert all(r[key] == block[0][key] for r in block)
        assert len({json.dumps(r["accepted_counts"], sort_keys=True) for r in block}) == 3  # methods differ
    blocks, skipped = analyse.complete_blocks(plan, rows)
    assert skipped == 0 and len(analyse.comparisons(plan, blocks, ["ga"])) > 0
    with pytest.raises(RuntimeError, match="left untouched"):
        run.execute(study(tmp_path / "out", request_rate=0.5), runs[:1], CPU, None)
    (tmp_path / "out/runs" / runs[5]["run_id"]).rename(tmp_path / "gone")
    assert analyse.complete_blocks(plan, analyse.load_runs(plan))[1] == 1


def test_ausr_round_telemetry(tmp_path):
    plan = study(tmp_path, methods=["ga"], upload_variation=False)
    summary, rounds = run.run_one(plan, run.plan(plan)[0], load_task("synthetic", None, CPU))
    assert sum(r["selected_count"] for r in rounds) == summary["invited"] > 0
    assert sum(r["accepted_count"] for r in rounds) == summary["accepted"] > 0
    assert sum(r["deadline_misses"] for r in rounds) == summary["deadline_misses"]
    assert sum(r["dropout"] for r in rounds) == summary["dropout"]
    assert summary["dropout_rate"] == summary["dropout"] / summary["invited"]
    for key in ("jain_accepted", "jain_eligibility_normalised"):
        assert rounds[-1][key] == summary[key]
    assert all(r["test"] is None for r in rounds[:-2])
    assert summary["test_accuracy"] == np.mean([r["test"]["accuracy"] for r in rounds[-2:]])
    assert summary["scheduler_runtime_ms_median"] == pytest.approx(1000 * summary["scheduler_seconds_median"])
    assert summary["queue_backlog_total_final"] == rounds[-1]["search"]["queue_backlog_total"]
    assert summary["fitness_requests_total"] == sum(r["search"]["fitness_requests"] for r in rounds)
    assert summary["objective_evaluations_total"] == sum(r["search"]["objective_evaluations"] for r in rounds)
    assert summary["repair_count_total"] == sum(r["search"]["repair_count"] for r in rounds)
    assert summary["gradient_report_attempted_bytes_total"] > 0
    for r in rounds:
        assert 0 <= r["gradient_report_upload_seconds"] <= r["report_seconds"]
        assert 0 <= r["gradient_report_valid_bytes"] <= r["gradient_report_attempted_bytes"]
        assert r["search"]["fitness_requests"] == (504 if r["candidates"] >= 2 else r["candidates"])
        for count, rate in (("deadline_misses", "deadline_miss_rate"), ("dropout", "dropout_rate")):
            assert r[rate] == (r[count] / r["selected_count"] if r["selected_count"] else None)
    rows = analyse.describe(plan, {("synthetic", "moderate", 0.5): {1: {"ga": summary}}})
    assert rows[0]["objective_evaluations_total_mean"] == summary["objective_evaluations_total"]


def test_shards_cover_the_plan_once():
    partitions = list(range(1, 21))
    shards = [{p for i, p in enumerate(partitions) if i % 5 == s} for s in range(5)]
    assert sorted(p for s in shards for p in s) == partitions and {len(s) for s in shards} == {4}


def test_all_configs_load():
    folder = Path("experimental-revision/configs")
    sizes = {p.stem: len(run.plan(run.load_study(p))) for p in folder.glob("*.yaml")}
    assert sizes["main"] == 880 and sizes["deadlines"] == 220
    for name in ("pilot", "main", "deadlines"):
        loaded = run.load_study(folder / f"{name}.yaml")
        assert (loaded.clients, loaded.clients_per_round, loaded.rounds) == (300, 10, 300)
    assert len(run.load_study(folder / "main.yaml").partitions) == 20
    short = run.load_study(folder / "main_short.yaml")
    assert (short.clients, short.clients_per_round, short.rounds, len(short.partitions)) == (300, 10, 100, 12)
    planned = run.plan(short)
    assert len(planned) == 396 and {r["alpha"] for r in planned if r["task"] == "femnist"} == {0.1}
    full = run.load_study(folder / "main.yaml")
    assert run.setting_conflicts(short, full) == ["rounds: 100 / 300"]
    halves = [run.worker_share(planned, i, 2) for i in (1, 2)]
    assert [len(h) for h in halves] == [198, 198]
    assert sorted(r["run_id"] for h in halves for r in h) == sorted(r["run_id"] for r in planned)
    keys = [{(r["task"], r["alpha"], r["partition"]) for r in h} for h in halves]
    assert not keys[0] & keys[1]
    pilot, main = (set(run.load_study(folder / f"{n}.yaml").partitions) for n in ("pilot", "main"))
    assert not pilot & main


def test_ausr_femnist_presets_share_partition_and_settings():
    folder = Path("experimental-revision/configs")
    smoke, pilot, extended = [run.load_study(folder / f"ausr_femnist_{name}.yaml")
                              for name in ("smoke", "pilot", "extended")]
    assert [(s.rounds, s.partitions) for s in (smoke, pilot, extended)] == [
        (10, [101]), (100, [101]), (100, [101, 102, 103])]
    assert len({s.output_root for s in (smoke, pilot, extended)}) == 3
    assert smoke.tasks == pilot.tasks == extended.tasks
    assert run.setting_conflicts(smoke, pilot) == ["rounds: 10 / 100"]
    assert not run.setting_conflicts(pilot, extended)
    assert run.plan(smoke)[0] == run.plan(pilot)[0] == run.plan(extended)[0]
    for item in run.plan(extended):
        assert (item["task"], item["alpha"], item["method"]) == ("femnist", 0.1, "ga")


@pytest.mark.parametrize("preset, pairs", [("smoke", 1), ("pilot", 1), ("extended", 3)])
def test_archive_presets_match_original_experiment_settings(preset, pairs):
    folder = Path("experimental-revision/configs")
    original = run.load_study(folder / f"ausr_femnist_{preset}.yaml")
    paired = run.load_study(folder / f"ausr_archive_{preset}.yaml")
    planned = run.plan(paired)
    assert not run.setting_conflicts(original, paired)
    assert original.tasks == paired.tasks and original.output_root != paired.output_root
    assert [r for r in planned if r["method"] == "ga"] == run.plan(original)
    assert [r["method"] for r in planned] == ["ga", "ga_no_archive"] * pairs


def test_archive_paired_runner_and_comparison(tmp_path, monkeypatch):
    paired = study(tmp_path / "runs_out", methods=["ga", "ga_no_archive"], rounds=2)
    assert run.execute(paired, run.plan(paired), CPU, None) == 4
    rows = analyse.load_runs(paired)
    blocks, skipped = analyse.complete_blocks(paired, rows)
    assert skipped == 0
    table = analyse.archive_comparison(blocks)
    assert [r["partition"] for r in table] == [1, 2, "mean"]
    assert table[-1]["pairs"] == 2
    for row in table:
        assert row["speedup"] == pytest.approx(row["scheduler_runtime_ms_median_original"] /
                                             row["scheduler_runtime_ms_median_no_archive"])
    for metric in analyse.ARCHIVE_ENDPOINTS:
        for arm in ("original", "no_archive"):
            column = f"{metric}_{arm}"
            values = [r[column] for r in table[:-1] if r[f"{metric}_original"] is not None and
                      r[f"{metric}_no_archive"] is not None]
            assert table[-1][column] == (pytest.approx(np.mean(values)) if values else None)

    folder = tmp_path / "analysis"
    monkeypatch.setattr(analyse, "load_study", lambda path: paired)
    monkeypatch.setattr("sys.argv", ["analyse", "--config", "synthetic.yaml", "--output", str(folder),
                                    "--references", ""])
    analyse.main()
    assert (folder / "archive_comparison.csv").read_text().count("\n") == 4


def test_statistics_match_scipy():
    from scipy.stats import wilcoxon
    rng = np.random.default_rng(1)
    for _ in range(5):
        values = rng.normal(0.3, 1, 20)
        assert exact_wilcoxon(values.tolist(), 1e-12)["p_two_sided"] == pytest.approx(
            wilcoxon(values, method="exact").pvalue)
    assert analyse.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_changed_traces_are_refused(tmp_path):
    folder = run.ENVIRONMENT.parent
    assert len(verify_traces(folder)) == 2
    for name in ("environment.json", "upload_variation.npz"):
        (tmp_path / name).write_bytes((folder / name).read_bytes())
    with (tmp_path / "environment.json").open("ab") as stream:
        stream.write(b" ")
    with pytest.raises(RuntimeError, match="pinned"):
        verify_traces(tmp_path)


def test_equivalent_upload_archive_is_accepted_but_changed_samples_are_refused(tmp_path):
    folder = run.ENVIRONMENT.parent
    (tmp_path / "environment.json").write_bytes(run.ENVIRONMENT.read_bytes())
    with np.load(folder / "upload_variation.npz", allow_pickle=False) as archive:
        arrays = dict(archive)
    rebuilt = tmp_path / "upload_variation.npz"
    np.savez(rebuilt, **arrays)
    assert verify_traces(tmp_path) == verify_traces(folder)
    arrays["speed_ratio"][0] *= 2
    np.savez(rebuilt, **arrays)
    with pytest.raises(RuntimeError, match="pinned"):
        verify_traces(tmp_path)


def test_every_imported_module_is_part_of_the_code_identity():
    import subprocess, sys
    program = ("import sys, fcs.revision.run as r; from pathlib import Path; "
               "print([m.__file__ for n, m in sys.modules.items() if n.startswith('fcs') and m.__file__ "
               "and not m.__file__.endswith('__init__.py') "
               "and Path(m.__file__).relative_to(r.PACKAGE).as_posix() not in r.CODE_FILES])")
    assert subprocess.run([sys.executable, "-c", program], capture_output=True, text=True).stdout.strip() == "[]"


def test_learning_rates_cannot_be_mixed(tmp_path):
    plan = study(tmp_path / "out", methods=["random"], rounds=2)
    run.execute(plan, run.plan(plan)[:1], CPU, None)
    other = study(tmp_path / "out", methods=["random"], rounds=2, tasks={"synthetic": {"learning_rate": 0.05}})
    assert run.setting_conflicts(plan, other) == ["synthetic learning_rate: 0.1 / 0.05"]
    run.execute(other, run.plan(other)[1:], CPU, None)
    for mixed in (plan, other):
        with pytest.raises(RuntimeError, match="learning rate"):
            analyse.load_runs(mixed)


def test_unexpected_data_is_refused(tmp_path):
    plan = study(tmp_path, tasks={"synthetic": {"learning_rate": 0.1, "expect_data": "000000000000"}})
    with pytest.raises(RuntimeError, match="not the pilot's"):
        run.execute(plan, run.plan(plan)[:1], CPU, None)


def test_main_studies_agree_and_stay_locked(monkeypatch):
    main, deadlines = (run.load_study(pilot.CONFIGS / f"{n}.yaml") for n in ("main", "deadlines"))
    assert run.setting_conflicts(main, deadlines) == []
    if not main.ready:
        monkeypatch.setattr("sys.argv", ["run", "--config", str(pilot.CONFIGS / "main.yaml")])
        with pytest.raises(SystemExit):
            run.main()


def test_pilot_runs_resumes_and_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "LEARNING_RATES", (0.05, 0.1, 1e6))
    monkeypatch.setattr(pilot, "REQUEST_RATES", (0.5,))
    base = study(tmp_path / "pilot", methods=["random", "longfed", "greedy", "ga"], partitions=[101],
                 rounds=4, round_seconds=3600.0)
    assert not pilot.run_pilot(base, "synthetic", CPU, 0.0)
    assert "not finished" in pilot.report(base)
    assert pilot.run_pilot(base, "synthetic", CPU, None)
    text = pilot.report(base)
    assert "of rounds a method took every candidate" in text
    early = pilot.report(base, horizon=2)
    assert "Accuracy is read at round 2" in early and "main_short" in early
    assert "diverged" in text and "**(chosen)**" in text and "similar pairs raw" in text and "GPU time:" in text
    assert pilot.choose_learning_rate({0.01: 0.5, 0.03: 0.6, 0.1: 0.6, 0.3: None}) == 0.03


@pytest.mark.parametrize("alpha", [0.1, 0.5])
def test_main_size_blocks(alpha):
    labels = np.random.default_rng(0).integers(0, 10, 45000)
    seen, phones = set(), set()
    for partition in (1, 2, 101):
        plan = study("", clients=300, clients_per_round=10, rounds=300, partitions=[partition], alphas=[alpha],
                     minimum_client_examples=20)
        spec = {"task": "cifar10", "pressure": "moderate", "alpha": alpha, "partition": partition}
        block = run.build_block(plan, spec, run.load_task("synthetic", None, CPU).spec, labels)
        sizes = [len(v) for v in block.partition.indices.values()]
        assert len(sizes) == 300 and sum(sizes) == 45000 and min(sizes) >= 20
        profiles = block.environment.clients.values()
        assert len({c.availability_source_id for c in profiles}) == 300
        assert len({(c.upload_source_id, c.upload_kib_per_second) for c in profiles}) == 300
        assert (block.deadline.upload_window_seconds, block.deadline.service_deadline_seconds) == (2.635, 5.142)
        seen.add(block.partition.sha256)
        phones.add(tuple(c.availability_source_id for c in profiles))
    assert len(seen) == len(phones) == 3


def test_ablation_plan_repeat_check_and_analysis(tmp_path):
    follow, main = (run.load_study(pilot.CONFIGS / f"{n}.yaml") for n in ("ablation", "main"))
    assert run.setting_conflicts(follow, main) == []
    planned = run.plan(follow)
    assert len([r for r in planned if r["method"] not in ablation.REPEATED]) == 160 and len(planned) == 240
    stored = json.loads(ablation.REFERENCE.read_text(encoding="utf-8"))
    assert set(stored) == {r["run_id"] for r in planned if r["partition"] == 1 and r["method"] in ablation.REPEATED}
    assert set(stored) <= {r["run_id"] for r in run.plan(main)}

    old = study(tmp_path / "main", methods=["greedy", "ga"], partitions=[1, 2], rounds=3)
    new = study(tmp_path / "new", methods=["row_a", "row_b", "row_c", "greedy_cost", "greedy", "ga"],
                partitions=[1, 2], rounds=3)
    run.execute(old, run.plan(old), CPU, None)
    todo = [r for r in run.plan(new) if r["method"] not in ablation.REPEATED or r["partition"] == 1]
    run.execute(new, todo, CPU, None)
    repeats = [r["run_id"] for r in todo if r["method"] in ablation.REPEATED]
    reference = {i: ablation.fingerprint(tmp_path / "main" / "runs" / i) for i in repeats}
    assert ablation.differences(new, reference) == []
    rows, source = ablation.collect(new, old, reference)
    assert "matched exactly" in source and len(rows) == 6 * 2
    records = ablation.contrasts(rows)
    assert {r["part"] for r in records} == {c[0] for c in ablation.CONTRASTS} and all(r["pairs"] == 2 for r in records)

    changed = {k: {**v, "schedule_sha256": "0"} for k, v in reference.items()}
    with pytest.raises(RuntimeError, match="cannot be reused"):
        ablation.collect(new, old, changed)
    run.execute(new, run.plan(new), CPU, None)
    assert "repeated in this study" in ablation.collect(new, old, changed)[1]
