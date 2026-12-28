# AUSR Equation (9) weight study

The six arms start from archive-free AUSR B0. The presets use full final-layer gradient reports, the original median upload estimator, original hard admission constraints, and the same GA operators, population of 24, and 20 generations. They share FEMNIST α = 0.1, partition 101, the initial model, trace and dropout streams, and local training settings.

Equation (9) is \(w_{\mathrm{coverage}} F(S) + w_{\mathrm{queue}}\sum_{i \in S} Q_i\hat p_i\). The YAML keys are `coverage_weight` and `queue_weight`, both defaulting to `1.0` at study level and overridable in `method_options`. Each weight must be finite and non-negative, with at least one positive. `GroupProblem.score` applies both weights. Greedy marginal gains use the same weights. Repair ranks singletons by weighted fitness per unit resource cost, and tournament and final selection rank feasible scored groups by weighted fitness. The coverage calculation, capacity reference, and queue update equation are shared with B0. The weights multiply the original quantities directly.

| Run ID | Coverage weight | Queue weight | Role |
| --- | ---: | ---: | --- |
| `b0_wq1` | 1.0 | 1.0 | B0 reference |
| `b0_wq05` | 1.0 | 0.5 | Lower queue emphasis |
| `b0_wq2` | 1.0 | 2.0 | Higher queue emphasis |
| `b0_wq025` | 1.0 | 0.25 | Lower queue emphasis |
| `b0_coverage_only` | 1.0 | 0.0 | Coverage-only diagnostic |
| `b0_queue_only` | 0.0 | 1.0 | Queue-only diagnostic |

The queue-only diagnostic can select an empty group when all backlogs are zero, including the first round. The usual capacity-based arrivals still apply. The two single-term arms diagnose behavior when one contribution is absent.

## Observed baseline component magnitudes

I read the saved equal-weight archive-free runs from the 100-round extended pilot on partitions 101–103 in Track 0 commit `d7bfd4f`. Each row summarises the selected cohorts, including empty rounds. Equal weights make the weighted and raw columns identical for these runs.

| Partition | Mean coverage | Mean queue service | Median coverage | Median queue service | Rounds where queue service is larger |
| --- | ---: | ---: | ---: | ---: | ---: |
| 101 | 0.688 | 0.909 | 0.734 | 0.950 | 76 / 100 |
| 102 | 0.676 | 1.140 | 0.679 | 1.137 | 93 / 100 |
| 103 | 0.665 | 1.157 | 0.660 | 1.144 | 96 / 100 |
| All three | 0.677 | 1.069 | 0.687 | 1.084 | 265 / 300 |

Queue service supplied 61.2% of summed fitness and was about 1.58 times coverage on average. Coverage was larger in 28 rounds and the terms tied in 7. The observed maxima were 0.925 for coverage and 1.859 for queue service. This quantifies the scale imbalance at equal coefficients for these cohorts. It does not determine how often a term changed the winning cohort, or predict the accuracy or fairness of other weights. The sweep measures those outcomes directly.

## Commands

Run from the repository root with your project Python environment active and the [prepared FEMNIST and replay inputs](AUSR_PHASE_1_2.md#run-the-original-ausr-presets).

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
smoke=experimental-revision/configs/ausr_objective_smoke.yaml
pilot=experimental-revision/configs/ausr_objective_pilot.yaml

python -m pytest -q tests/test_revision_objective_weights.py \
  tests/test_revision_search.py tests/test_revision_policies.py \
  tests/test_revision_runner.py::test_ausr_round_telemetry \
  tests/test_revision_runner.py::test_run_resume_and_analysis \
  tests/test_revision_runner.py::test_all_configs_load
```

Individual 10-round smoke tests:

```bash
python -m fcs.revision.run --config "$smoke" --methods b0_wq1 --device cpu
python -m fcs.revision.run --config "$smoke" --methods b0_wq05 --device cpu
python -m fcs.revision.run --config "$smoke" --methods b0_wq2 --device cpu
python -m fcs.revision.run --config "$smoke" --methods b0_wq025 --device cpu
python -m fcs.revision.run --config "$smoke" --methods b0_coverage_only --device cpu
python -m fcs.revision.run --config "$smoke" --methods b0_queue_only --device cpu
```

Individual 100-round pilots:

```bash
python -m fcs.revision.run --config "$pilot" --methods b0_wq1 --device auto
python -m fcs.revision.run --config "$pilot" --methods b0_wq05 --device auto
python -m fcs.revision.run --config "$pilot" --methods b0_wq2 --device auto
python -m fcs.revision.run --config "$pilot" --methods b0_wq025 --device auto
python -m fcs.revision.run --config "$pilot" --methods b0_coverage_only --device auto
python -m fcs.revision.run --config "$pilot" --methods b0_queue_only --device auto
```

Run the four primary arms sequentially. Omitting `--methods` includes the two optional diagnostics.

```bash
methods=b0_wq1,b0_wq05,b0_wq2,b0_wq025
python -m fcs.revision.run --config "$pilot" --methods "$methods" --device auto
```

Summarize all requested arms after they finish. Set `preset=smoke` for smoke results. Add the optional diagnostic method names to `methods` if you ran them and want them included.

```bash
preset=pilot
methods=b0_wq1,b0_wq05,b0_wq2,b0_wq025
root="outputs/ausr/objective-weights-$preset"
analysis_dir=$(mktemp -d "$root/analysis.XXXXXX") &&
python -m fcs.revision.analyse \
  --config "experimental-revision/configs/ausr_objective_$preset.yaml" \
  --methods "$methods" --references '' --output "$analysis_dir" &&
cat "$analysis_dir/status.json" "$analysis_dir/methods.csv"
```

## Outputs and interpretation

Runs write `identity.json`, `rounds.jsonl`, and `summary.json` under `outputs/ausr/objective-weights-{smoke,pilot}/runs/`. Each round preserves the raw `search.coverage` and `search.queue_service` and adds `search.weighted_coverage` and `search.weighted_queue_service`. The two weighted values sum to `search.final_fitness`. The summaries include the effective weights, mean, median, and maximum of each raw and weighted term, the number of rounds each weighted term was larger, ties, and the queue share of summed fitness. Empty rounds contribute zeros. The share is null if summed fitness is zero.

`methods.csv` shows both Jain indices, mean test accuracy over the final ten rounds, deadline-miss count and rate, accepted-update count, median scheduler time, and the component statistics. Across-partition means in this study are the values of partition 101. Interpret accuracy alongside eligibility-normalised Jain, deadline misses, and accepted throughput. The pilot gives descriptive paired results for one partition.
