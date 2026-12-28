# AUSR implementation and experiment guide

The attached *Accepted-Update Fairness for Federated Client Scheduling* manuscript is the reference for the comparison below. The manuscript expands AUSR as **Accepted-Update Scheduling with Repair**. The revision study calls the full policy `ga`.

## Implementation map

| Responsibility | Active paper-study implementation |
| --- | --- |
| Plan and execute a study | [`revision/run.py`](../src/fcs/revision/run.py) `Study`, `load_study`, `plan`, `build_block`, `run_one`, `execute`, and `main`. `build_block` prepares the data split, environment, dropout process, resource estimates, eligibility denominators, and seed streams. |
| Enter AUSR | [`revision/policies.py`](../src/fcs/revision/policies.py) `OWN["ga"]`, `create_policy`, `AcceptedQueuePolicy`. The same class implements the matched `greedy` and the `row_a` through `row_c` ablations. |
| Eligibility and candidate construction | [`revision/environment.py`](../src/fcs/revision/environment.py) `eligibility_counts` defines the method-independent fairness opportunity. [`revision/run.py`](../src/fcs/revision/run.py) `run_one` constructs the subset used by the scheduler. [`environment.py`](../src/fcs/environment.py) `PublishedReplayEnvironment.current_status` and `interval_available` replay availability. |
| Accepted-service queues and acceptance probability | [`revision/policies.py`](../src/fcs/revision/policies.py) `AcceptedQueuePolicy.__init__` and `receive_feedback`. The initial queue is 0 and acceptance estimate is 0.5. Each invited client receives an EWMA observation with weight 0.2. Queues update as `max(0, Q + arrivals - accepted)` for the full policy. |
| Capacity-aware request generation | `AcceptedQueuePolicy.capacity_limited_arrivals` uses [`capacity_reference.py`](../src/fcs/capacity_reference.py) `build_reference_archive` and [`planner.py`](../src/fcs/planner.py) `solve_archive_mixture`. The temporary reference holds the empty group, feasible singletons, and up to eight distinct groups from randomized resource-feasible greedy passes. Expected accepted service is the group-inclusion share times the acceptance estimate. Projected gradient descent minimizes squared positive shortfall from the request rate of 0.1, then candidate arrivals are clipped to that rate. |
| Gradient reports | `GradientPolicy.declare_reports` requests a report from every online client. [`revision/tasks.py`](../src/fcs/revision/tasks.py) `Learner.__init__` fixes a seeded training probe per client, `Learner.head_gradients` calculates the cross-entropy gradient for the final layer's weight and bias, and `head_payload_bytes` computes the payload. [`deadlines.py`](../src/fcs/deadlines.py) `evaluate_metadata_phase` models their collection. |
| Similarity, coverage, and Equation (9) | `revision.policies.similarity_matrix` clips cosine similarity to `[0, 1]` and handles zero vectors. [`revision/search.py`](../src/fcs/revision/search.py) `GroupProblem.__init__` and `score` compute `coverage_weight * mean_i(max_j similarity[i,j]) + sum_j(Q[j] * p[j])`, with `i` over candidates and `j` over the selected group. The empty group's coverage is 0. Each round has a fresh objective cache. |
| Upload time and deadlines | `environment.parse_mobiperf` prepares median positive upload speeds. `PublishedReplayEnvironment.upload_seconds` converts bytes to KiB and divides by speed. `revision.environment.deadline_from_traces` sets the common window and deadline. `GroupProblem.feasible` and `deadlines.evaluate_deadline_group` enforce `|S| <= K`, `sum(upload) <= W`, and `metadata + reserve + max(compute) + sum(upload) <= D`. `VariableUploadEnvironment.upload_slowdown` and `deadlines.evaluate_update_outcomes` replay realized service. |
| Greedy initializer | `GroupProblem.greedy` adds the feasible candidate with the largest positive marginal gain. Ties use shorter group duration, then client ID. |
| Population initialization | `revision.search.genetic_search` inserts the greedy incumbent, seeds half the slots if revalidated archive groups are available, and fills the remaining slots with random bit strings. An archive with fewer than 12 groups is cycled to fill 12 slots. |
| Tournament selection, crossover, and mutation | `genetic_search` keeps two elite chromosomes. It draws each parent using a size-three tournament sampled with replacement, applies uniform crossover to the pair with probability 0.9, and flips each child bit independently with probability `1/m`. |
| Feasibility repair | `GroupProblem.priority` ranks singletons using Equation (10), with a small denominator stabilizer and deterministic tie-breaks. `GroupProblem.repair` removes clients in ascending priority until the group fits. `genetic_search.evaluate` scores the feasible phenotype and retains the original chromosome for breeding. |
| Archive maintenance and seeding | `GroupArchive.revalidate` prunes unavailable candidates from old groups, repairs and deduplicates the survivors, then re-scores them. `_retain` keeps the Pareto front on coverage, queue service, and shorter duration, using crowding distance to break an over-capacity front. `update` combines the current evaluated groups and revalidated archive. `genetic_search` takes seeds in fitness order, breaking ties by duration and group IDs. |
| Training and aggregation | `revision.tasks.Learner.train`, `fedavg`, and `Learner.evaluate`. Accepted clients start from the same global state and run local SGD with a client-round shuffle seed. FedAvg weights parameters by the accepted clients' local training-set sizes. If the round accepts no updates, the global state is carried forward. |
| Configs, metrics, and results | [`experimental-revision/configs/`](../experimental-revision/configs/) has the paper-study configs. [`revision/metrics.py`](../src/fcs/revision/metrics.py) defines Jain fairness and telemetry aggregation. `revision.run.execute` writes the run files, and [`revision/analyse.py`](../src/fcs/revision/analyse.py) reads complete blocks and writes descriptive and paired analysis. |
| Smoke and benchmark entry points | `fcs.revision.run --config experimental-revision/configs/smoke.yaml --device cpu` is the existing 12-round, two-partition synthetic check. [`fcs.revision.benchmark`](../src/fcs/revision/benchmark.py) `measure`/`main` is the scheduler-only scaling benchmark using synthetic reports and optional availability replay. [`fcs.revision.pilot`](../src/fcs/revision/pilot.py) is the existing learning-rate/request-rate calibration workflow. |

The repository also has the earlier FEMNIST and Shakespeare experiment entry points `fcs-run-femnist` and `fcs-run-shakespeare`, and the legacy assignment benchmark `fcs-benchmark`. The earlier scheduler path is in [`direct_scheduler.py`](../src/fcs/direct_scheduler.py) `RevisionScheduler.plan_round` and [`direct_ga.py`](../src/fcs/direct_ga.py) `run_direct_ga`. The `ga` command in this guide follows the current paper-study path above.

## One AUSR round

1. At simulated time `(round - 1) * 600 s`, the runner checks trace availability and requests final-layer gradient reports. Probe computation is modeled in parallel, followed by serial report uploads at each client's median speed. The simulator generates gradient vectors for the candidates that survive the resource and availability checks.
2. The runner keeps clients that were online at round start, returned a valid current report, remain online at dispatch, and fit both resource limits alone with the round's metadata time. The separate fairness opportunity uses start-of-round availability and singleton feasibility with zero metadata time.
3. AUSR computes admitted request arrivals using its feasible reference mixture. It forms a problem from the current candidate similarity matrix and **pre-feedback** queue and acceptance state. That round's new arrivals enter the queues after dispatch.
4. The implementation builds the greedy incumbent, revalidates the archive, seeds the initial population, and evolves it. It scores repaired groups and keeps the best group seen, with the greedy incumbent as a lower bound. It stores current Pareto trade-offs for the next round. The runner independently checks the chosen group's planned feasibility.
5. The simulator starts update service after the report phase, the fixed 0.74 s scheduler reserve, and the slowest planned training time of the selected group. It serializes uploads in sorted client-ID order using realized durations keyed by client and round. A client is accepted if the dropout draw passes, the client stays available through its upload, and its completion is within the deadline.
6. The runner computes local training for accepted clients, aggregates their updates, and delivers success or failure feedback for all invitations. AUSR then updates acceptance estimates and queues. The runner records round metrics, evaluates validation accuracy every round, and evaluates the test split in the final ten rounds.

## Paper and implementation comparison

| Reported setting | Current revision implementation |
| --- | --- |
| Population 24, 20 generations, two elites, tournament size 3 | Confirmed by `SearchConfig` and `genetic_search`. |
| Uniform crossover probability 0.9 and per-bit mutation `1/m` | Confirmed. The crossover mask swaps each locus with probability 0.5 conditional on crossover. |
| Archive capacity 128 | Confirmed. Up to 128 Pareto entries persist, and a nonempty revalidated archive fills 12 of 24 starting slots, with repeats if needed. |
| 504 objective evaluations per round | 504 **fitness requests** for rounds with at least two candidates under default settings, `24 * (20 + 1)`. Zero candidates make zero requests and one candidate makes one. Requests can reuse cached chromosomes or repaired group scores. Actual group-score computations also include cache misses from greedy, repair priority, and archive work outside the request counter. Incremental greedy marginal calculations have their own arithmetic and are outside both counts. |
| Median upload-time estimation | Confirmed for scheduling and report transfer estimates. The client estimate is payload divided by the median positive speed of its assigned test. Taking the median after converting each speed to a duration can produce a different estimate. The default realized update samples an individual speed from that test. The moderate shared window is `K` times the median of predicted upload durations across profiles. |
| Equal coverage and queue weights | Confirmed. Coverage has coefficient `coverage_weight = 1.0` by default, and the queue term has coefficient 1. The term scales differ because coverage is bounded and queues can accumulate. |

Implementation details that affect interpretation or reproduction:

- The legacy `run_direct_ga` evaluates the initial population twice and leaves its final offspring unscored. The revision default scores the initial population once and the final offspring. The parity tests cover the legacy behavior through `SearchConfig(score_last_generation=False)`.
- Algorithm 1 lists archive revalidation before greedy initialization. The code builds the greedy incumbent first. Both use the same fixed round problem. The code also adds stable client IDs after the duration tie-break.
- The paper describes a 1.5 s report allowance in the deadline formula. The implementation includes it when constructing the deadline and allows the report phase to run up to `service_deadline - scheduler_reserve`. That can leave too little time for any candidate to fit. Realized outcomes enforce the absolute service deadline. `W` is enforced on estimated group uploads at selection time.
- For modeled report collection, the simulator charges requested reports on the serial link before filtering by availability and cutoff. Training and probing are simulated for time and communication, while the host computes only candidate gradient vectors and accepted local updates. Failed invitations can still contribute to the counterfactual completion times used for deadline-miss measurement.
- In this checkout the pinned raw MobiPerf source generated an NPZ with a different file checksum from the published archive fingerprint. Trace verification accepts the historical archive or an archive whose two uncompressed NumPy members match the pinned raw-derived entries byte for byte. Both use the same replay identity.

## Run the original AUSR presets

Run the commands from the repository root in the project's Python environment. `python -m pip install -r requirements.txt` installs the project and its test dependencies if needed.

The training presets require the 300-writer revision FEMNIST data under `experimental-revision/data/femnist/`. The checked-in `data/femnist-50/` belongs to the earlier experiment setup. Prepare the revision inputs once if missing:

```bash
PYTHONPATH=src python -m fcs.revision.tasks femnist \
  --writers 300 --output experimental-revision/data/femnist

PYTHONPATH=src python -m fcs.revision.environment \
  data/environment/raw/flhetbench/mobiperf_tcp_up_2018.json
```

FEMNIST preparation writes `data.npz` and `manifest.json`. The run checks that the content hash starts with `4ce5974dcf74`. The environment preparation command uses the raw file already present in this checkout and writes `data/experiment/processed/flhetbench/upload_variation.npz` beside `environment.json`. If the raw file is absent in another checkout, use the pinned source and download command in the [repository setup instructions](../README.md#2-prepare-upload-variation).

**Unit and integration tests**

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src python -m pytest -q
```

**10-round FEMNIST smoke, partition 101**

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src python -m fcs.revision.run \
  --config experimental-revision/configs/ausr_femnist_smoke.yaml --device cpu
```

**100-round fast pilot, partition 101**

```bash
PYTHONPATH=src python -m fcs.revision.run \
  --config experimental-revision/configs/ausr_femnist_pilot.yaml --device auto
```

**100-round extended pilot, partitions 101–103**

```bash
PYTHONPATH=src python -m fcs.revision.run \
  --config experimental-revision/configs/ausr_femnist_extended.yaml --device auto
```

Append `--list` to any runner command to inspect its plan without training or loading the prepared data. `--device auto` uses CUDA when available and otherwise uses CPU. Tests, dataset and trace preparation, analysis, and scheduler-only benchmarking run on CPU. Only an explicit `--device cuda` requires GPU access. Keep the device and thread settings consistent across methods when comparing accuracy or scheduler timings.

**Summarize and inspect the fast pilot**

```bash
config=experimental-revision/configs/ausr_femnist_pilot.yaml
root=outputs/ausr/femnist-pilot-original
analysis_dir=$(mktemp -d "$root/analysis.XXXXXX")
PYTHONPATH=src python -m fcs.revision.analyse \
  --config "$config" --output-root "$root" --output "$analysis_dir"
cat "$analysis_dir/status.json" "$analysis_dir/methods.csv"
python -m json.tool "$root/runs/femnist-moderate-a0.1-p101-ga/summary.json"
head -n 2 "$root/runs/femnist-moderate-a0.1-p101-ga/rounds.jsonl"
```

For the smoke or extended study, replace `config` and `root` with the corresponding config and output root below. For later variants retain the partition IDs, `master_seed`, prepared input files, resource settings, and training settings, and give each configuration a distinct `output_root` or pass `--output-root`. The runner skips an identical existing result and refuses to replace a run with a different identity. Runs from older code revisions can be inspected in place or repeated in a new root.

| Preset | Output root | Completed run directories under `runs/` |
| --- | --- | --- |
| Smoke | `outputs/ausr/femnist-smoke-original/` | `femnist-moderate-a0.1-p101-ga/` |
| Fast pilot | `outputs/ausr/femnist-pilot-original/` | `femnist-moderate-a0.1-p101-ga/` |
| Extended pilot | `outputs/ausr/femnist-extended-original/` | `femnist-moderate-a0.1-p101-ga/`, `femnist-moderate-a0.1-p102-ga/`, `femnist-moderate-a0.1-p103-ga/` |

Each completed run contains `identity.json` with the config and code/data/trace fingerprints, `rounds.jsonl` with one record per round, and `summary.json` with run-level statistics, seeds, and the initial parameter checksum. Diverged runs record `identity.json` and `diverged.json`. The analysis command produces `status.json`, `methods.csv`, and `learning_femnist_moderate_a0.1.{pdf,png}` for a completed preset. `ga_versus_greedy.csv` contains gain-over-greedy diagnostics when there are rounds with at least two candidates. The one-method configs have no between-method paired tests.

## Paired archive ablation

The paired YAML configs use `methods: [ga, ga_no_archive]`. The `ga` arm uses the original persistent Pareto archive. The `ga_no_archive` arm uses the same policy with `memory: false`. A single-arm config can also set `method_options: {ga: {memory: false}}`. With memory off, the GA initializes the full population with the greedy incumbent and random bit strings. The temporary capacity reference still supplies admitted-request estimates, and feasibility repair still applies to GA proposals.

The commands below use the prepared FEMNIST data and upload replay inputs described above. Use the same device and thread settings across arms. `--device auto` uses CUDA when present and also supports CPU.

```bash
# Archive-related tests and regression checks
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src python -m pytest -q \
  tests/test_revision_search.py tests/test_revision_policies.py tests/test_revision_runner.py \
  -k 'archive or search or deterministic'

# Two 10-round runs on partition 101
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src python -m fcs.revision.run \
  --config experimental-revision/configs/ausr_archive_smoke.yaml --device cpu

# Two 100-round runs on partition 101
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src python -m fcs.revision.run \
  --config experimental-revision/configs/ausr_archive_pilot.yaml --device auto

# Six 100-round runs across partitions 101–103
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src python -m fcs.revision.run \
  --config experimental-revision/configs/ausr_archive_extended.yaml --device auto
```

Generate the side-by-side table after both arms finish. Set `preset=smoke` or `preset=extended` for those runs.

```bash
preset=pilot
root="outputs/ausr/archive-$preset"
analysis_dir=$(mktemp -d "$root/analysis.XXXXXX")
PYTHONPATH=src python -m fcs.revision.analyse \
  --config "experimental-revision/configs/ausr_archive_$preset.yaml" \
  --output "$analysis_dir" --references ''
cat "$analysis_dir/status.json" "$analysis_dir/archive_comparison.csv"
```

Each partition has distinct `-ga` and `-ga_no_archive` run directories under `$root/runs/`. The table uses complete pairs and shows each arm's median scheduler time in milliseconds, both Jain fairness measures, final-ten-round mean test accuracy, deadline-miss count and rate, and total selected clients and accepted updates. Speedup is original median time divided by archive-free median time. With multiple complete pairs, the `mean` row averages each metric over partitions with values for both arms, and its speedup uses the ratio of the two mean runtimes. The paired pilot estimates the size and direction of changes under these partitions.

## Metric definitions and output checks

| Metric | Per-round and aggregate interpretation |
| --- | --- |
| Raw Jain `jain_accepted` | Jain on cumulative accepted counts `A_i` across all 300 clients, including clients with zero accepted updates. The summary uses all rounds. Jain is `(sum(x_i))² / (n * sum(x_i²))` and is `null` when undefined. |
| Eligibility-normalised Jain `jain_eligibility_normalised` | Jain on cumulative `A_i/E_i` over clients with `E_i > 0` through that round. `E_i` counts rounds when the client was online at the start and could meet both resource limits alone using planned times, the scheduler reserve, and zero report time. The summary records both per-client count dictionaries. |
| Accuracy | `val.accuracy` is the fraction of validation examples correctly classified after aggregation each round. `test.accuracy` is populated for the final ten rounds. Summary `test_accuracy` is the arithmetic mean of those ten test accuracies and `final_test` is the last one. |
| Deadline misses and dropouts | `deadline_misses`/`dropout` are counts among invitations. Per-round rates divide by invitations that round, and summary rates divide total counts by total invitations. A zero denominator yields `null`. Deadline misses use the unconstrained upload completion and can overlap dropout or unavailability. Status is mutually exclusive, in order `dropout`, `availability_failed`, `late_return`, `success`. |
| Scheduler runtime | `scheduler_runtime_ms` is measured host time for selection plus feedback, including capacity-aware arrivals, similarity/search, and queue updates. Its run total and median are reported in milliseconds. Report collection, probing, and training are outside that timer. The simulated service clock uses the fixed scheduler reserve. |
| Selected and accepted | `selected_count` and `accepted_count` give the per-round client counts alongside IDs. Summary `invited`/`accepted` are totals and `selected_count_mean`/`accepted_count_mean` average all rounds, including empty rounds. |
| Gradient report transfer | `gradient_report_upload_seconds` is modeled serial link time within the report phase, excluding the parallel probe compute portion and clipped at the metadata cutoff. `gradient_report_attempted_bytes` is attempted reports times head payload. `gradient_report_valid_bytes` counts full reports valid at decision time and can include reports from clients later excluded at dispatch. The time metric can include link time reserved for failed reports. The byte counts use whole payloads. FEMNIST's head payload is 31,992 bytes. `report_seconds` is the existing broader metadata-phase duration. Report totals sum across rounds. |
| Queue backlog | `search.queue_total` is the existing pre-feedback total. `queue_backlog_total`, `queue_backlog_mean`, and `queue_backlog_max` in `search` are post-feedback statistics across all clients. The summary records the time-average and final total backlog, and the largest post-feedback client backlog seen. |
| Objective, repair, and evaluation counts | `search.final_fitness` is the selected group's Equation (9) value, averaged over all AUSR rounds in `objective_value_mean`. `search.repair_count` counts repair calls that remove at least one client across archive and GA work. `repair_removals` counts those removals. `objective_evaluations` counts full group-score cache misses. `fitness_requests` counts population requests, including cache hits. The summary sums all four counts. |

Check that `rounds.jsonl` has 10 or 100 sequential records and that `status.json` reports the expected finished runs. For each run, the final round's two Jain values must match the summary. All `A_i` should be at most `E_i`. The accepted IDs must be a subset of the selected IDs, and each selected group must fit the estimated count, upload-window, and deadline constraints. `accepted + dropout + availability_failed + late` must equal `invited`. `search.final_fitness` should be at least the greedy incumbent's value within numerical tolerance. `repair_count` cannot exceed `repair_removals`. With the fixed settings, `fitness_requests` should be 504, 1, or 0 according to the candidate count.

For each paired block, verify the same `partition_sha256`, `initial_model_sha256`, external seed streams, trace identity, and `eligible_counts` at the same horizon. Availability and device profiles are assigned per partition. Upload variation, dropout draws, and shuffle permutations are keyed by client and round. The GA uses local, round-keyed random generators for initialization and operators, and the reference mixture and probes each have their own streams. Different selections can expose different subsets of the same underlying draws.

## Test coverage

- Existing revision tests cover deterministic and feasible policy choices, legacy/new GA parity, archive behavior, exact-search bounds, gradient agreement with autograd, seeded upload and dropout replay, data partitions, result resumption, complete-block analysis, and the frozen full-study configurations.
- Added checks cover the three FEMNIST preset plans and shared settings, per-round telemetry and summary reconciliation, archive-independent replay identity across ZIP encodings with modified data rejected, actual scoring and repair counters, and matching initial model and seed evidence across policies.
