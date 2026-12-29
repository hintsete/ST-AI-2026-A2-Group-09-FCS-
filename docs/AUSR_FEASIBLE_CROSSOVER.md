# AUSR B0 feasible crossover

The paired presets compare `b0_uniform` and `b0_feasible` on FEMNIST α = 0.1, partition 101. Both use archive-free B0, the original Equation (9), full gradient reports, median upload estimates, a population of 24, and 20 generations. Uniform remains the default for the existing scheduler. A YAML method option or `--crossover-mode {uniform,feasible}` can override it. For an override experiment, use a distinct `--output-root` to keep its identity separate from the paired presets.

## Recombination and feasibility

The original tournament ranks raw chromosomes using their feasible scored cohorts. Uniform crossover still exchanges loci between the raw chromosomes. When feasible crossover fires, it uses the two winning **scored cohorts** as parents. Elites and pairs that bypass crossover keep the original chromosomes in either mode. Both modes apply the same crossover probability of 0.9 and bit-flip mutation probability of `1 / candidate_count`.

Each feasible child starts with the verified intersection of its parents. The first child considers the symmetric difference in random order, and the second traverses that order in reverse. The operator draws one random priority per candidate, the same draw cadence as the uniform mask. It maintains cardinality, the sum of serial uploads, and maximum compute time as it extends each child. An addition must satisfy the existing client-count limit, shared upload window, and service deadline including report time and scheduler reserve. Near a numeric boundary, the operator uses the original feasibility check on the canonically ordered cohort. It also checks each completed child with that predicate before it is used. The repair path remains available, including for offspring made infeasible by mutation. Objective scoring and greedy fallback are shared across the arms.

## What the counters measure

| Field | Definition |
| --- | --- |
| `crossover_operations`, `crossover_offspring` | Parent pairs for which crossover fired, and crossed children passed on to mutation. |
| `infeasible_after_crossover` | Crossed children that failed the planned group constraints before mutation. Run-level rate divides by `crossover_offspring`. |
| `mutated_offspring`, `infeasible_after_mutation` | Number of offspring passed through the original bit-flip operator, and number infeasible afterward. This stage includes pairs that bypassed crossover, and excludes elites. |
| `repair_calls`, `repair_seconds` | Actual repair invocations and their measured host time. Repeated chromosomes can reuse a cached score. The existing `repair_count` counts repairs that removed one or more clients. |
| `crossover_seconds` | Host time spent applying crossover, including feasible-child construction and verification. |
| `population_unique_fraction_mean`, `population_unique_fraction_final` | Distinct raw chromosomes divided by population size, averaged over generated populations and measured at the last generated population. Each population includes elites and mutated offspring. The summary averages the round-level values over rounds that generated offspring. |
| `objective_evaluations`, `fitness_requests` | Uncached full objective scores and population scoring requests, respectively. Both retain their original definitions. |

Both comparison arms collect the same telemetry. Scheduler time includes this instrumentation, capacity requests, similarity, the GA, and policy feedback, using the existing host timer. Report collection and gradient generation stay outside that timer. An absent stage yields a null rate or diversity value. Compare both the pre- and post-mutation rates, since changing crossover alone leaves mutation free to introduce infeasibility.

## Commands

Run from the repository root with your project Python environment active and the [prepared FEMNIST and replay inputs](AUSR_PHASE_1_2.md#run-the-original-ausr-presets).

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

python -m pytest -q tests/test_revision_crossover.py \
  tests/test_revision_search.py tests/test_revision_policies.py \
  tests/test_revision_runner.py::test_ausr_round_telemetry \
  tests/test_revision_runner.py::test_run_resume_and_analysis \
  tests/test_revision_runner.py::test_all_configs_load

python -m fcs.revision.run --config experimental-revision/configs/ausr_crossover_smoke.yaml --device cpu
python -m fcs.revision.run --config experimental-revision/configs/ausr_crossover_pilot.yaml --device auto
```

Each runner command executes both arms in order. After both runs finish, generate the comparison. Use `preset=smoke` for the ten-round experiment.

```bash
preset=pilot
root="outputs/ausr/crossover-$preset"
analysis_dir=$(mktemp -d "$root/analysis.XXXXXX") &&
PYTHONPATH=src python -m fcs.revision.analyse \
  --config "experimental-revision/configs/ausr_crossover_${preset}.yaml" \
  --output "$analysis_dir" --references '' &&
cat "$analysis_dir/status.json" "$analysis_dir/methods.csv"
```

Runs save `identity.json`, `summary.json`, and `rounds.jsonl` under `outputs/ausr/crossover-{smoke,pilot}/runs/`. `methods.csv` reports crossover and mutation counts and rates, repair and crossover time, diversity, objective scores and evaluation counts, total and median scheduler time, both Jain indices, test accuracy, deadline misses, and accepted updates. The paired pilot compares one partition. Use the same host and device settings for timing comparisons.
