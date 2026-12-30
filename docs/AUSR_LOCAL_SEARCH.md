# Track 4 · Bounded local search

The six arms use archive-free AUSR, full gradient reports, the original coverage and queue weights, and the same upload estimates and feasibility checks. The runner pairs them on FEMNIST partition 101 with Dirichlet α = 0.1. They share the data split, initial model, availability traces, training settings, and keyed network and dropout draws.

| Method | Search |
| --- | --- |
| `b0_greedy` | Original Greedy |
| `b0_ga20` | Uniform crossover and bit-flip mutation, 20 generations |
| `b0_local10` | Greedy plus at most 10 proposed exchanges |
| `b0_local30` | Greedy plus at most 30 proposed exchanges |
| `b0_local50` | Greedy plus at most 50 proposed exchanges |
| `b0_ga_optimized5` | Feasible crossover and guided swap, 5 generations |

Arm F uses the fastest of the Track 3 pilot arms that combined feasible crossover with guided swap. It also had fewer deadline misses than the 10- and 20-generation arms in that operator family. Original GA-20 had the highest pilot test accuracy.

## Search and accounting

Local search starts with the existing Greedy cohort. It shuffles candidate indices once using a seed keyed to the scheduler and round, then considers outgoing and incoming clients in that order. Each proposal swaps one selected client for one excluded candidate. The scheduler checks the exact shared upload window, service deadline, and client count before scoring the proposal with Equation (9). It accepts the first feasible strict improvement and restarts from that cohort. It stops after a full pass without improvement or when it uses the budget. The search preserves cohort size and returns Greedy when it finds no improvement.

Every proposed exchange spends one unit of the round budget, including infeasible proposals, ties, and repeats after a restart. The algorithm streams pairs. It does not score or enumerate the full neighborhood to prioritize candidates. Full objective evaluations are cache misses, including scores computed during Greedy initialization. The two counts measure different work.

In `rounds.jsonl`, `search.incumbent_fitness` is the starting Greedy objective, `search.final_fitness` is the selected cohort's objective, and `search.gain_over_greedy` is the difference on that round's own queue and gradient state. Local arms also record `proposed_swaps`, `feasible_swaps`, and `accepted_swaps` under `search`. The existing round and summary data record scheduler time, fairness, accuracy, accepted updates, and deadline misses. Deadline-miss rates use selected clients as the denominator. The comparison shows mean test accuracy over the configured final test rounds and eligibility-normalised Jain fairness.

## Unit tests and runs

Run from the repository root using the project Python environment and the [prepared FEMNIST and replay inputs](AUSR_PHASE_1_2.md#run-the-original-ausr-presets).

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
smoke=experimental-revision/configs/ausr_local_search_smoke.yaml
pilot=experimental-revision/configs/ausr_local_search_pilot.yaml

python -m pytest -q tests/test_revision_local_search.py tests/test_revision_search.py tests/test_revision_policies.py
```

Individual 10-round smoke runs

```bash
python -m fcs.revision.run --config "$smoke" --methods b0_greedy --device cpu
python -m fcs.revision.run --config "$smoke" --methods b0_ga20 --device cpu
python -m fcs.revision.run --config "$smoke" --methods b0_local10 --device cpu
python -m fcs.revision.run --config "$smoke" --methods b0_local30 --device cpu
python -m fcs.revision.run --config "$smoke" --methods b0_local50 --device cpu
python -m fcs.revision.run --config "$smoke" --methods b0_ga_optimized5 --device cpu
```

Individual 100-round pilots

```bash
python -m fcs.revision.run --config "$pilot" --methods b0_greedy --device auto
python -m fcs.revision.run --config "$pilot" --methods b0_ga20 --device auto
python -m fcs.revision.run --config "$pilot" --methods b0_local10 --device auto
python -m fcs.revision.run --config "$pilot" --methods b0_local30 --device auto
python -m fcs.revision.run --config "$pilot" --methods b0_local50 --device auto
python -m fcs.revision.run --config "$pilot" --methods b0_ga_optimized5 --device auto
```

Omit `--methods` to run all six arms sequentially. CPU works for both presets. Use the same host and device for timing comparisons.

For a custom AUSR run, use `--search-mode greedy`, `--search-mode ga`, or `--search-mode local-search`. Pass `--local-search-budget 10`, `30`, or `50` when using local search, which defaults to 30 proposals. The equivalent YAML options are `method_options.<method>.search` and `method_options.<method>.local_search_budget`. Use a distinct output root for overrides, since the selected method ID still determines the run's folder name.

```bash
python -m fcs.revision.run --config "$smoke" --methods b0_local30 \
  --search-mode local-search --local-search-budget 30 --device cpu \
  --output-root outputs/ausr/local-search-custom30
```

## Compare

Run the comparison once all six arms of a preset finish. Set `preset=pilot` for the 100-round results.

```bash
preset=smoke
root="outputs/ausr/local-search-${preset}"
analysis_dir=$(mktemp -d "$root/analysis.XXXXXX") &&
python -m fcs.revision.analyse \
  --config "experimental-revision/configs/ausr_local_search_${preset}.yaml" \
  --search-comparison --references '' --output "$analysis_dir" &&
cat "$analysis_dir/status.json" "$analysis_dir/search_comparison.csv"
```

The runner saves `identity.json`, `rounds.jsonl`, and `summary.json` for each arm under `outputs/ausr/local-search-{smoke,pilot}/runs/`. The analysis directory contains `search_comparison.csv` and `search_tradeoffs_femnist_moderate_a0.1.{png,pdf}`. The two chart panels show median scheduler runtime against fairness and mean objective gain over the same-round Greedy solution. The CSV also includes total scheduler time, test accuracy, deadline-miss rate, accepted updates, counts of full objective evaluations, and swap counts.
