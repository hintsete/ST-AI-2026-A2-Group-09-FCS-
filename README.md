# Accepted-Update Fairness for Federated Client Scheduling under Shared Capacity and Dropout

This repository contains the implementation and evaluation artifact for a
capacity-aware federated client scheduler. The scheduler tracks **accepted
updates**, rather than treating every invitation as successful, and selects a
feasible client group using gradient coverage, accepted-service queues, and a
bounded genetic search. Count, upload-window, reporting-time, and service-deadline
constraints are checked before dispatch.

The evaluated full method is named `ga` in configurations and result files and is
labelled **Full method (ours, GA + archive)** in the tables. The implementation is
in [`src/fcs/revision/`](src/fcs/revision/).

## Key result

Across all four CIFAR-10/FEMNIST heterogeneity conditions, the full method
improved accepted-update Jain fairness over FedCS by **0.050--0.060** and
eligibility-normalized Jain fairness by **0.121--0.158**; every comparison
remained supported after Holm correction (`p <= 0.00058`). Genetic search also
improved its greedy incumbent's scheduling objective in **70.8%--77.5% of
rounds**. These gains were not universal across every baseline or endpoint, and
they came with higher scheduling overhead; the detailed tables below retain both
the advantages and tradeoffs.

## What this artifact evaluates

The main study compares 11 schedulers:

- Random, FedCS, Oort, Pow-d, and the FedFair3 selection adapter;
- FedCSGA, RBCS-F, LongFed, and DivFL adaptations;
- our coverage-and-queue greedy scheduler; and
- our full genetic-search scheduler.

Each paired block shares its data partition, model initialization, availability
mapping, realized upload samples, dropout outcomes, and local shuffles across all
methods. The study uses 300 clients, admits at most 10 clients per round, and runs
for 300 rounds. CIFAR-10 and FEMNIST are evaluated with Dirichlet parameters 0.1
and 0.5 over 20 predetermined partitions.

Baseline implementations use a common feasibility and execution interface.
Several are adaptations rather than exact reproductions of their original
systems; the relevant behavior is documented in the source and tests.

## Results at a glance

### Full-method outcomes

| Dataset | Dirichlet alpha | Paired blocks used | Accepted-update Jain | Eligibility-normalized Jain | Final test accuracy | Accepted updates | Median scheduler time per round |
|---|---:|---:|---:|---:|---:|---:|---:|
| CIFAR-10 | 0.1 | 18 | 0.223 | 0.670 | 41.02% | 1,705 | 42.45 ms |
| CIFAR-10 | 0.5 | 19 | 0.221 | 0.669 | 51.56% | 1,694 | 44.88 ms |
| FEMNIST | 0.1 | 20 | 0.211 | 0.632 | 62.20% | 1,541 | 50.65 ms |
| FEMNIST | 0.5 | 19 | 0.210 | 0.629 | 70.57% | 1,548 | 48.52 ms |

### Supported advantages over baselines

The table below reports only comparisons that remained significant after the
frozen Holm correction. Fairness differences are Jain-index units; accuracy and
deadline differences are percentage points. Positive values favour the full
method except for deadline misses, where a negative value is better.

| Endpoint | Baseline beaten | Supported conditions | Paired mean difference | Holm-adjusted p-value |
|---|---|---|---:|---:|
| Accepted-update Jain | FedCS | All four dataset/alpha conditions | +0.050 to +0.060 | <= 0.00024 |
| Accepted-update Jain | RBCS-F | CIFAR-10/0.1; FEMNIST/0.1 and 0.5 | +0.017 to +0.019 | 0.0103--0.0232 |
| Accepted-update Jain | Oort | CIFAR-10/0.1 | +0.011 | 0.0386 |
| Accepted-update Jain | LongFed | CIFAR-10/0.1 | +0.009 | 0.0240 |
| Accepted-update Jain | DivFL | CIFAR-10/0.1 | +0.011 | 0.0240 |
| Eligibility-normalized Jain | FedCS | All four conditions | +0.121 to +0.158 | <= 0.00058 |
| Eligibility-normalized Jain | LongFed | All four conditions | +0.064 to +0.088 | <= 0.00111 |
| Eligibility-normalized Jain | DivFL | All four conditions | +0.073 to +0.094 | <= 0.00026 |
| Eligibility-normalized Jain | FedFair3-S | CIFAR-10/0.1 | +0.040 | 0.0041 |
| Eligibility-normalized Jain | Random | CIFAR-10/0.5 | +0.029 | 0.0072 |
| Final test accuracy | Greedy counterpart | CIFAR-10/0.1; FEMNIST/0.1 | +3.29; +15.96 pp | 0.0128; 0.0033 |
| Final test accuracy | LongFed | FEMNIST/0.1 | +6.49 pp | 0.0223 |
| Deadline-miss rate | Greedy counterpart | FEMNIST/0.1 | -1.70 pp | 0.0170 |

The mean relative objective gain over the greedy incumbent was 15.3%--23.2%.
The full method was not uniformly fairest: Random, Pow-d, and the FedFair3
selection adapter were better in some conditions. Accuracy gains were also
condition-specific; the study does not establish general accuracy, convergence,
or state-of-the-art superiority.

The component study contains 240 analysis inputs. Accepted-update credit, repair,
and persistent memory changed different parts of the mechanism. Repair improved
eligibility-normalized fairness in both alpha-0.1 datasets, while persistent
memory did not produce a multiplicity-adjusted downstream improvement. See the
frozen tables for effect sizes, confidence intervals, and Holm-adjusted tests:

- [main method summaries](experimental-revision/results/main/analysis/methods.csv)
- [paired tests](experimental-revision/results/main/analysis/paired_tests.csv)
- [GA versus greedy](experimental-revision/results/main/analysis/ga_versus_greedy.csv)
- [component contrasts](experimental-revision/results/ablation/analysis/contrasts.csv)

### Scheduler scaling

The scheduler-only benchmark contains 5,500 observations: 11 methods at 50, 100,
200, 300, and 500 clients, with five repeats and 20 measured rounds after three
warm-up rounds. It measures `declare_reports + prepare_selection +
receive_feedback`; it excludes model training, candidate construction, and
synthetic report generation.

At 500 clients, the full method's median scheduler time was 79.18 ms per round,
compared with 40.02 ms for its greedy counterpart and 0.70--2.10 ms for the
most lightweight external baselines. These measurements were below the configured 0.740-second
scheduler reserve, but they show the cost of genetic search clearly.

Raw measurements, machine metadata, the frozen summary, and the optional
[scheduler-scaling figure](experimental-revision/results/benchmark-analysis/scheduler_runtime.png)
are available under
[`experimental-revision/results/`](experimental-revision/results/).

### Capacity-pressure pilot

The repository also contains a descriptive CIFAR-10 pilot with one fixed
partition, five methods, and loose, moderate, and tight capacity settings. It has
15 completed runs. It is a sensitivity check, not a multi-partition statistical
comparison, and no significance claim should be made from it. The completed
records are in
[`experimental-revision/results/deadlines-paired-be8556c/`](experimental-revision/results/deadlines-paired-be8556c/).

## Repository structure

| Path | Purpose |
|---|---|
| `src/fcs/revision/` | Current runner, policies, genetic search, environment, metrics, and analysis |
| `experimental-revision/configs/` | Frozen main, component, smoke, pilot, and pressure configurations |
| `experimental-revision/results/main/analysis/` | Main-study summaries, paired tests, audits, and learning curves |
| `experimental-revision/results/ablation/analysis/` | Frozen component contrasts and completion status |
| `experimental-revision/results/benchmark-analysis/` | Scheduler-scaling summary, metadata, and figures |
| `experimental-revision/results/deadlines-paired-be8556c/` | Completed one-partition pressure pilot |
| `src/fcs/` | Shared models, baselines, deadlines, accounting, and reproducibility utilities |
| `tests/` | Unit and integration tests |
| `configs/flhetbench_environment_sources.json` | Pinned environment-source URLs and checksums |

Prepared 300-client datasets, raw third-party traces, checkpoints, and newly
generated runs are intentionally excluded from Git.

## Installation

Python 3.10 or newer is required. The recorded scheduler-scaling environment used
Python 3.10.12 and NumPy 1.26.4.

```bash
git clone https://github.com/hintsete/ST-AI-2026-A2-Group-09-FCS.git
cd ST-AI-2026-A2-Group-09-FCS

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

CUDA can be used for the training matrix, but the implementation also supports
CPU execution. Do not compare scheduler wall times collected on different hosts.

## Prepare the reproducibility inputs

### 1. Prepare CIFAR-10 and FEMNIST

Download the CIFAR-10 Python archive from its official source, then run:

```bash
PYTHONPATH=src python -m fcs.revision.tasks cifar10 \
  --source /path/to/cifar-10-python.tar.gz \
  --output experimental-revision/data/cifar10

PYTHONPATH=src python -m fcs.revision.tasks femnist \
  --writers 300 \
  --output experimental-revision/data/femnist
```

The FEMNIST preparation command downloads the pinned `flwrlabs/femnist`
revision. Each output directory contains a manifest. The runner checks its hash
against the expected value in the study configuration and refuses incompatible
data.

### 2. Prepare upload variation

The processed environment description is included, but the upstream MobiPerf
upload file is not redistributed. Its URL, Git revision, byte count, and SHA-256
are recorded in
[`configs/flhetbench_environment_sources.json`](configs/flhetbench_environment_sources.json).
Review the upstream terms before downloading it.

```bash
curl -L \
  https://raw.githubusercontent.com/Carkham/FLHetBench/633c07138b0cfb1dc2e65c5c8462993a5a7bfb14/data/mobiperf_tcp_up_2018.json \
  -o /tmp/mobiperf_tcp_up_2018.json

sha256sum /tmp/mobiperf_tcp_up_2018.json
# Expected: b4a3b685a598a9b3c81c4079eab9f47381b56eb18a830b49a76b77c1a8e36ef1

PYTHONPATH=src python -m fcs.revision.environment \
  /tmp/mobiperf_tcp_up_2018.json
```

The final command creates
`data/experiment/processed/flhetbench/upload_variation.npz` and verifies the
pinned raw input before processing it.

## Reproduce the experiments

The [AUSR experiment guide](docs/AUSR_PHASE_1_2.md) covers the 10-round FEMNIST smoke test, the one- and three-partition pilots, and their round metrics.

### Check the plan without training

```bash
PYTHONPATH=src python -m fcs.revision.run \
  --config experimental-revision/configs/main.yaml --list
```

### Run the synthetic integration check

```bash
PYTHONPATH=src python -m fcs.revision.run \
  --config experimental-revision/configs/smoke.yaml --device cpu
```

The smoke study uses synthetic images and is only a software check. Its metrics
must not be reported as experimental results.

### Run or resume the 880-run main matrix

```bash
PYTHONPATH=src python -m fcs.revision.run \
  --config experimental-revision/configs/main.yaml \
  --device auto
```

The runner is resumable: repeat the same command and completed run directories
are skipped. For multiple machines, split work by partition so every paired block
stays on one shard:

```bash
PYTHONPATH=src python -m fcs.revision.run \
  --config experimental-revision/configs/main.yaml \
  --shard 1/5 --device auto
```

Use shard values `1/5` through `5/5` on five workers. Do not change code,
prepared data, or configuration between shards.

### Aggregate the main study

```bash
PYTHONPATH=src python -m fcs.revision.analyse \
  --config experimental-revision/configs/main.yaml \
  --output experimental-revision/results/main/analysis \
  --benchmark experimental-revision/results/benchmark.csv
```

The analysis uses only all-method-complete blocks. It writes method summaries,
paired tests, GA-versus-greedy statistics, figures, and a completion record.

### Run and evaluate the component study

```bash
PYTHONPATH=src python -m fcs.revision.run \
  --config experimental-revision/configs/ablation.yaml \
  --device auto

PYTHONPATH=src python -m fcs.revision.ablation check

PYTHONPATH=src python -m fcs.revision.ablation analyse \
  --output experimental-revision/results/ablation/analysis
```

### Reproduce the 15-run pressure pilot

The saved pressure YAML describes a larger possible matrix. The reported pilot
uses only partition 1 and five methods, so reproduce exactly that subset:

```bash
PYTHONPATH=src python -m fcs.revision.run \
  --config experimental-revision/configs/deadlines_paired.yaml \
  --partitions 1 \
  --methods random,fedcs,oort,rbcsf,ga \
  --device cpu
```

Do not interpret this one-partition pilot as an inferential comparison.

### Reproduce scheduler scaling

This command performs no model training:

```bash
PYTHONPATH=src python -m fcs.revision.benchmark \
  --clients 50,100,200,300,500 \
  --rounds 20 \
  --repeats 5 \
  --availability traces \
  --output outputs/reproduction/scheduler-benchmark.csv
```

Choose a new output path because the benchmark refuses to overwrite an existing
file. Run it on an otherwise idle machine and report the generated machine
metadata alongside timings.

## Evaluation and statistics

The main analysis reports:

- accepted-update Jain fairness over all clients;
- eligibility-normalized Jain fairness, excluding clients that were never
  individually feasible;
- final test accuracy and loss, averaged over the final ten rounds;
- accepted updates, acceptance rate, deadline-miss rate, and scheduler time.

Within each condition, comparisons are paired by partition. The frozen analysis
uses the exact Wilcoxon signed-rank implementation in the repository, paired
bootstrap confidence intervals, and Holm correction within its predefined test
families. Different datasets and conditions are not pooled as independent
replicates.

Four runs produced nonfinite local-training values. They are preserved in the
[completion audit](experimental-revision/results/main/analysis/divergence_audit.json),
and the primary table excludes the corresponding full paired blocks. They were
not silently replaced or rerun.

## Tests

After preparing the pinned environment inputs:

```bash
PYTHONPATH=src python -m pytest -q
```

Tests that exercise environment replay require both `environment.json` and the
generated `upload_variation.npz`. Data-independent policy, search, and evaluation
tests can be run with:

```bash
PYTHONPATH=src python -m pytest -q \
  tests/test_revision_policies.py \
  tests/test_revision_search.py \
  tests/test_femnist_evaluation.py
```

## License and third-party data

This repository currently does **not** contain a project-level license file.
Making a repository public does not by itself grant permission to reuse its
source. Add an explicit project license before asking others to redistribute or
modify the code.

CIFAR-10, FEMNIST, FLHetBench, MobiPerf-derived records, and baseline
implementations retain their own upstream terms. Raw FLHetBench resources are not
redistributed because the pinned repository revision did not contain a license
file. The repository records provenance and checksums so users can obtain and
verify permitted copies independently.

## Scope of the evidence

The artifact supports claims about deterministic paired execution, accepted-update
accounting, feasibility repair, bounded genetic search, and measured scheduler
overhead under the implemented simulator. It does not establish universal
fairness, general learning superiority, hard real-device deadline guarantees, or
state-of-the-art performance.
