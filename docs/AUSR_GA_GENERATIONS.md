# Track 3C · GA generation budget

The two presets compare archive-free AUSR on FEMNIST, Dirichlet α = 0.1, partition 101. Uniform crossover with bit-flip mutation is the primary baseline because it led the Track 3B smoke test on scheduler time, fairness and accepted updates. The second operator family pairs feasible crossover with guided swap so both families get the same 20, 10 and 5 generation budgets.

Each arm uses the same population of 24, two elites, greedy incumbent, coverage and queue objective, full gradient reports, upload estimates, and training settings. The runner shares the partition, initial model, availability trace and keyed network and dropout draws within each block. At a fixed search state, the shorter budgets replay the prefix of the longer budget for the same operators. End-to-end trajectories can diverge as different cohorts update the model and queues.

## Run the study

Use the project Python environment from the repository root and the [prepared FEMNIST and replay inputs](AUSR_PHASE_1_2.md#run-the-original-ausr-presets).

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
smoke=experimental-revision/configs/ausr_generations_smoke.yaml
pilot=experimental-revision/configs/ausr_generations_pilot.yaml

python -m pytest -q tests/test_revision_generations.py tests/test_revision_search.py \
  tests/test_revision_crossover.py tests/test_revision_guided_mutation.py \
  tests/test_revision_runner.py::test_all_configs_load \
  tests/test_revision_runner.py::test_every_imported_module_is_part_of_the_code_identity
```

Individual 10-round smoke runs

```bash
python -m fcs.revision.run --config "$smoke" --methods b0_uniform_g20 --device cpu
python -m fcs.revision.run --config "$smoke" --methods b0_uniform_g10 --device cpu
python -m fcs.revision.run --config "$smoke" --methods b0_uniform_g5 --device cpu
python -m fcs.revision.run --config "$smoke" --methods b0_feasible_swap_g20 --device cpu
python -m fcs.revision.run --config "$smoke" --methods b0_feasible_swap_g10 --device cpu
python -m fcs.revision.run --config "$smoke" --methods b0_feasible_swap_g5 --device cpu
```

Individual 100-round pilot runs

```bash
python -m fcs.revision.run --config "$pilot" --methods b0_uniform_g20 --device auto
python -m fcs.revision.run --config "$pilot" --methods b0_uniform_g10 --device auto
python -m fcs.revision.run --config "$pilot" --methods b0_uniform_g5 --device auto
python -m fcs.revision.run --config "$pilot" --methods b0_feasible_swap_g20 --device auto
python -m fcs.revision.run --config "$pilot" --methods b0_feasible_swap_g10 --device auto
python -m fcs.revision.run --config "$pilot" --methods b0_feasible_swap_g5 --device auto
```

Omit `--methods` to run all six sequentially. Run either preset with CPU if appropriate. Keep the host and device settings consistent when comparing timing.

```bash
python -m fcs.revision.run --config "$smoke" --device cpu
python -m fcs.revision.run --config "$pilot" --device auto
```

The regular AUSR GA defaults to 20 generations. For custom runs, set `method_options.<method>.ga_generations` in YAML or pass `--ga-generations`. This also enables generation logging. Use the six named methods above for the sweep so results have distinct run identities. For example, the regular B0 arm from Track 3B can use an explicit budget in a separate output root.

```bash
python -m fcs.revision.run --config experimental-revision/configs/ausr_mutation_smoke.yaml \
  --methods b0_uniform --ga-generations 5 --device cpu \
  --output-root outputs/ausr/ga-generations-custom-g5
```

The existing `--crossover-mode` and `--mutation-mode` overrides can also be used with this custom command. Give each custom operator and budget combination its own output root.

## Compare and plot

Set `preset=smoke` for the 10-round results or `preset=pilot` for the 100-round results. Analysis reads complete matched blocks and writes its files to a fresh directory.

```bash
preset=smoke
root="outputs/ausr/ga-generations-${preset}"
analysis_dir=$(mktemp -d "$root/analysis.XXXXXX") &&
python -m fcs.revision.analyse \
  --config "experimental-revision/configs/ausr_generations_${preset}.yaml" \
  --references '' --output "$analysis_dir" &&
cat "$analysis_dir/status.json" "$analysis_dir/ga_generation_comparison.csv"
```

| Output | Contents |
| --- | --- |
| `runs/<run-id>/identity.json` | Run settings, code, data and trace identity |
| `runs/<run-id>/rounds.jsonl` | Round metrics and `search.generation_trace` |
| `runs/<run-id>/summary.json` | Run metrics including accepted updates, accuracy, fairness, deadline misses and scheduler time |
| `analysis.*/ga_generation_comparison.csv` | Metrics versus uniform G20 and, for the feasible + guided family, versus its own G20 |
| `analysis.*/ga_convergence.csv` | Per-generation means and contributing round counts |
| `analysis.*/ga_convergence_femnist_moderate_a0.1.{png,pdf}` | Best objective and gain over Greedy by generation |
| `analysis.*/ga_scheduler_runtime_femnist_moderate_a0.1.{png,pdf}` | Median per-round scheduler time averaged across partitions |

Generation 0 is the initial scored population and generation G is the last scored offspring population. Best and mean objective use the scored population, including repeated chromosomes. Improvement is best minus the previous population's best. Gain over Greedy subtracts the same round's greedy incumbent. Diversity is the fraction of distinct raw chromosomes before repair. Repair counts are actual invocations that removed at least one client. Objective evaluations are new full group scores, including full scores during greedy initialization and repair. Cached fitness requests and guided swap's marginal calculations do not increment this counter. Initial work belongs to generation 0. Cumulative time starts on entry to scheduler selection, before capacity and similarity setup, and ends at the population snapshot. The full-round scheduler timer also includes the existing feedback time. Rounds with fewer than two candidates have an empty generation trace. A partially scored generation at the fitness-request cap has no snapshot.

Runtime speedup is reference total scheduler time divided by variant total scheduler time, using the mean total over matched partitions. Evaluation reduction is 100 × (1 − variant evaluations / reference evaluations), using full run totals averaged over the same partitions. Fairness, accuracy and deadline-miss changes are variant minus reference in percentage points. Test accuracy averages the configured final test rounds. The table also includes final validation accuracy for comparing settings, accepted updates and actual selected-cohort objective gain over Greedy. Deadline misses use selected clients as their denominator. Objective levels can change with the model and queues, so the same-round Greedy comparison complements the raw objective curves.
