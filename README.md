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

The equivalent module commands are `python -m fcs.femnist_evaluation` and `python -m fcs.shakespeare_evaluation`. For artifact identities and historical reproduction details, see [Reproducibility](docs/paper_evidence/REPRODUCIBILITY.md).

## Tests

```bash
python -m pytest -q
```
