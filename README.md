# Capacity-Aware Federated Client Scheduling via Genetic Archive Search

CAGAS schedules federated clients under limited computation, upload capacity, and uncertain participation. It distinguishes invitations from accepted updates, combining gradient coverage with accepted-service queues and genetic archive search. We evaluate nine methods on prepared 50-client FEMNIST and Shakespeare cohorts.

## Group 09

| Name                | Student ID  | Contribution                                                |
|---------------------|-------------|-------------------------------------------------------------|
| Hintsete Hilawe     | UGR/6054/15 | Scheduling, genetic search, and accepted-service accounting |
| Mahider Nardos      | UGR/4445/15 | Experiment integration, local training, and reproduction    |
| Mekdelawit Andualem | UGR/0663/15 | Data preparation, partitions, and split checks              |
| Mekdelawit Gebre    | UGR/1386/15 | Replay mapping, availability, and resource checks            |
| Zufan Gebrehiwot    | UGR/7674/16 | Verification, paired analysis, and figures                  |

## Main Results

The completed evaluation contains **20 paired blocks × 2 partitions × 3 dropout conditions × 9 methods = 1,080 runs per dataset**, each with 48 scheduling opportunities.

- **Accepted-update fairness:** CAGAS improves Jain’s index over the FedFair³ selection-only adapter in **5/6 FEMNIST** and **6/6 Shakespeare** conditions after paired Wilcoxon testing and Holm correction.
- **Capacity Repair:** Feasible-offspring yield increases by **9.09–9.20 percentage points** on FEMNIST and **9.32–9.48 points** on Shakespeare, with adjusted statistical support in every condition.
- **Deadline compliance:** All methods record zero modeled deadline misses and nonempty-round overruns.

Benefits are condition- and baseline-specific. The study does not establish general accuracy or convergence-speed superiority. Full tables, figures, and baseline adaptation details are in the [paper evidence package](docs/paper_evidence/PAPER_EVIDENCE_INDEX.md).

## Repository Layout

| Path                   | Contents                                                                         |
|------------------------|----------------------------------------------------------------------------------|
| `configs/`             | FEMNIST, Shakespeare, and exploratory ACO evaluation settings                    |
| `data/`                | Prepared cohorts, fixed training-only partitions, and processed resource replay |
| `src/fcs/`             | Schedulers, training, aggregation, resource checks, and evaluation runners       |
| `tests/`               | Correctness and integration checks                                               |
| `docs/paper_evidence/` | Method documentation, result tables, paired statistics, and SVG figures          |
| `outputs/`             | Generated local runs; large historical artifacts are not checked in              |

## Install

Use Python 3.10 or newer. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The recorded final-study environment used Python 3.10.12, PyTorch 2.0.1+cpu, NumPy 1.26.4, and PyYAML 6.0.4. Prepared data are included. These cohorts are subsets of the original datasets.

## Run

First inspect the plans without training:

```bash
fcs-run-femnist --config configs/femnist_evaluation.yaml --plan
fcs-run-shakespeare --config configs/shakespeare_evaluation.yaml --plan
```

Run all nine methods for two opportunities, with test evaluation disabled:

```bash
fcs-run-femnist --config configs/femnist_evaluation.yaml --smoke
fcs-run-shakespeare --config configs/shakespeare_evaluation.yaml --smoke
```

To save a fresh FEMNIST smoke run, give it its own output directory.

```bash
fcs-run-femnist --config configs/femnist_evaluation.yaml --smoke \
  --output-root "outputs/femnist-evaluation/smoke-$(date +%Y%m%d-%H%M%S)"
```

Launch the full matrices:

```bash
fcs-run-femnist --config configs/femnist_evaluation.yaml --execute
fcs-run-shakespeare --config configs/shakespeare_evaluation.yaml --execute
```

Each full command executes **1,080 runs**. Runs are sequential on CPU. Use fresh output roots for new reproductions and preserve existing evidence. To resume an interrupted matrix, repeat its command with `--resume`:

```bash
fcs-run-femnist --config configs/femnist_evaluation.yaml --execute --resume
fcs-run-shakespeare --config configs/shakespeare_evaluation.yaml --execute --resume
```

Aggregate saved local results without training:

```bash
fcs-run-femnist --config configs/femnist_evaluation.yaml \
  --aggregate outputs/femnist-evaluation/femnist-final-50client-v1

fcs-run-shakespeare --config configs/shakespeare_evaluation.yaml \
  --aggregate outputs/shakespeare-evaluation/shakespeare-final-50client-v1
```

Add `--aggregation-output path/to/new-aggregation.json` to the FEMNIST aggregation command to save the recalculated report alongside the archived results. The report lists the planned replicate IDs and missing pairs for each contrast.

The equivalent module commands are `python -m fcs.femnist_evaluation` and `python -m fcs.shakespeare_evaluation`. For artifact identities and historical reproduction details, see [Reproducibility](docs/paper_evidence/REPRODUCIBILITY.md).

## Greedy-only ablation

Use `--greedy-ablation` to run the two greedy arms and Rows B, C, and D on matched blocks. Both greedy arms use the coverage and queue objective, capacity reference, and dispatch checks from Row C. They differ in the events credited to the queue.

```bash
stamp=$(date +%Y%m%d-%H%M%S)
fcs-run-femnist --config configs/femnist_evaluation.yaml --greedy-ablation --smoke \
  --output-root "outputs/greedy-ablation/femnist-smoke-$stamp"
fcs-run-shakespeare --config configs/shakespeare_evaluation.yaml --greedy-ablation --smoke \
  --output-root "outputs/greedy-ablation/shakespeare-smoke-$stamp"
```

The smoke runs two opportunities per arm on one paired block and saves descriptive comparisons in `aggregation.json`. Replace `--smoke` with `--execute` and use a fresh output directory to run 600 study runs per dataset. The full plan uses the existing 50-client cohorts, 48 opportunities, and 20 paired blocks in each of six conditions. Paired comparisons report accepted counts, Jain fairness over counts and over accepted updates per eligible opportunity, accuracy, and scheduler time. Clients with positive round-start eligibility and zero accepted updates are included in the eligibility-adjusted metric. Row C versus B also reports feasible-offspring yield.

## Extended baselines

Use `--extended-baselines` to compare FedCSGA, DivFL, RBCS-F, and LongFed with Pow-d, FedFair3-S, Row D, and accepted-credit greedy.

```bash
stamp=$(date +%Y%m%d-%H%M%S)
for dataset in femnist shakespeare; do
  PYTHONPATH=src python -m "fcs.${dataset}_evaluation" \
    --config "configs/${dataset}_evaluation.yaml" --extended-baselines --smoke \
    --output-root "outputs/extended-baselines/${dataset}-smoke-$stamp"
done
```

The smoke saves eight matched two-opportunity runs per dataset. In `aggregation.json`, `paired_analysis` contains descriptive comparisons, and each new baseline's `admission_audit` records the proposed group, admitted group, excluded clients, and report bytes. Replace `--smoke` with `--execute` and choose a fresh output directory for 960 runs per dataset. [Baseline fidelity and sources](docs/paper_evidence/BASELINES_AND_FIDELITY.md#extended-baseline-comparison)

## Learning pilot and independent partitions

This validation-only pilot compares a training-majority predictor, pooled SGD, full-participation FedAvg, and Random under finite resource replay. It uses 100 synthetic clients with up to 10 invitations. The smoke uses two independent partitions at α = 0.1 from each existing prepared cohort and runs two opportunities per method.

```bash
stamp=$(date +%Y%m%d-%H%M%S)
for dataset in femnist shakespeare; do
  PYTHONPATH=src python -m fcs.learning_pilot --dataset "$dataset" --smoke \
    --output-root "outputs/learning-pilot/${dataset}-smoke-$stamp"
done
```

For the larger pilot, use a fresh output directory with `--prepare-only` to prepare a 200-writer or 200-role cohort from the pinned local raw data and save 20 independent training partitions at each α. Use `--execute` against that same directory to validate the replay and run the study. This mode freezes the longest supported horizon among 120, 96, and 72 opportunities at 15-minute intervals. Each contrast averages repeated differences within a partition before testing across partitions. The validation-only analytical plan and local raw-data paths are in [learning_pilot.yaml](configs/learning_pilot.yaml).

Each output root includes `partitions.json` with seeds and realized hashes, `replay_support.json` with eligible and exhausted client counts, and `aggregation.json` with paired validation trajectories and per-round accepted updates, examples, and label exposure. Pooled SGD reports examples and label exposure because it has no client updates. Full FedAvg is an unconstrained learning control. The pilot uses no test outcomes.

## Deadline pressure

The pressure study compares Random, Pow-d, accepted-credit greedy, and Row D at α = 0.5 and mean dropout 0.3. It keeps initial models, partitions, replay, and keyed dropout paired across limits and methods. The full grid uses service deadlines of 5, 3.5, and 2.5 seconds and upload windows of 1.5, 1, and 0.75 seconds. Each setting has a nominal case and a paired reservation-error case. The smoke uses five selected cases and two opportunities per method.

```bash
stamp=$(date +%Y%m%d-%H%M%S)
for dataset in femnist shakespeare; do
  PYTHONPATH=src python -m fcs.deadline_study --dataset "$dataset" --smoke \
    --output-root "outputs/deadline-pressure/${dataset}-smoke-$stamp" || break
done
```

For the full design use `--execute` and a fresh output root. The report includes group size, empty rounds, fallbacks, deadline slack, upload-window overruns, late returns, accepted service, and both Jain measures. The eligibility-adjusted index includes every client with positive round-start eligibility, including those with zero accepted updates. An undefined index or rate is saved as `null`.

Each run's `metrics.jsonl` records planned, rechecked, and realized timings in seconds relative to the opportunity start. Planning uses nominal reservations and the scheduler reserve. Dispatch rechecks nominal resources and eligibility with the reserve or the measured scheduler time plus dispatch allowance, whichever is larger. Realized dispatch uses the later of that check time and measured completion of scheduling. The reservation-error scenario then multiplies compute and upload times by independent factors between 1.5 and 4, keyed by block, opportunity, and client. The model executes parallel client compute followed by serial uploads. The upload window is an admission budget, and realized violations are reported. The service deadline determines the acceptance cutoff. Dropout and availability failures are distinguished from late returns using the existing outcome rules.

To derive the fairness metrics from a historical run, use `python -m fcs.deadline_study --eligibility-from path/to/run --output-root path/to/new-report` with `PYTHONPATH=src`. The source run needs `summary.json` and `metrics.jsonl`.

## Scheduler overhead and scaling

The archived 48-opportunity studies recorded **3.37–4.93 s** per run for Row D and **0.002–0.020 s** for the external adapters. Matched condition means put Row D at **208–274×** the selection-only FedFair3 adapter. These numbers use the historical timing boundaries. [Archived timing results](docs/paper_evidence/RESULTS_AND_ABLATIONS.md#compliance-and-descriptive-performance)

```bash
stamp=$(date +%Y%m%d-%H%M%S)
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src \
  python -m fcs.scheduler_scaling --smoke \
  --output-root "outputs/scheduler-scaling/smoke-$stamp"
```

The smoke uses two trials per cell with 50 and 100 configured clients and short synthetic gradients. Switch to `--execute` for the 50, 100, 250, and 500 client sweep, 20 measured trials per cell, and 7,998-value synthetic gradient reports. Greedy, memory-free GA, full GA, Random, FedCS, Oort, Pow-d and FedFair3-S use the same resource and eligibility fixtures. Each plot shows median or p95 time in milliseconds against the common eligible pool. Pow-d's actual sampled pool size is recorded with its measurements.

The server timer covers input processing, similarity construction where applicable, capacity planning and solving, selection and repair, dispatch rechecks, and post-outcome accounting and archive maintenance. The benchmark excludes training, client-side report computation and transfer, diagnostic group enumeration, fixture setup, and disk output. The scheduler watchdog stays enabled, and its stops are recorded. Each fresh output root saves the raw samples, `aggregation.json`, and the `scheduler_median` and `scheduler_p95` plots as SVG and PNG. Smoke p95 values are descriptive with two samples per cell.

## Tests

```bash
python -m pytest -q
```
