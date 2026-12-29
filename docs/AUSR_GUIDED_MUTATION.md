# Track 3B · Guided swap mutation

All four methods use archive-free B0 with Equation (9), full gradient reports, the original upload estimates, population 24, and 20 generations. The factors are independent, so compare each guided arm with the bit-flip arm at the same crossover setting. The smoke and pilot pair all methods on FEMNIST α = 0.1, partition 101.

| Method | Crossover | Mutation |
| --- | --- | --- |
| `b0_uniform` | Uniform | Bit flip |
| `b0_feasible` | Feasibility-aware | Bit flip |
| `b0_uniform_swap` | Uniform | Guided swap |
| `b0_feasible_swap` | Feasibility-aware | Guided swap |

`--mutation-mode bitflip` is the default. `--mutation-mode guided-swap` enables swaps. `--crossover-mode` still selects either crossover independently. `--mutation-exploration 0.10` controls exploration, and the same setting is available under per-method `mutation_exploration` in YAML. An override can use a separate `--output-root` to keep its run identity separate from the supplied presets.

## Scoring and rate

With \(m>1\) candidate genes, B0 flips each independently with probability \(1/m\). Its chance of at least one flip is \(1-(1-1/m)^m\), which approaches 63.2% as \(m\) grows. Guided mutation draws the same Bernoulli mask and attempts a single swap if any bit would have flipped. A separate round-keyed generator handles exploration, so its draws do not consume tournament or crossover randomness. Elites bypass mutation. The existing small-candidate bypass handles rounds with fewer than two candidates.

Write the unchanged Equation (9) as \(f(S)=wF(S)+\sum_{i\in S}Q_i\hat p_i\). For each selected client, the removal priority is the exact marginal loss divided by the existing resource-cost proxy:

\[
\rho_i = \frac{f(S)-f(S\setminus\{i\})}{u_i+c_i/K+\varepsilon}.
\]

For exploitation, use the two lowest \(\rho_i\) values. Interleave excluded-client shortlists ranked by higher queue service \(Q_j\hat p_j\), shorter upload duration, and higher singleton fitness per resource cost. Check at most eight distinct proposed exchanges. For a feasible exchange, compute the exact objective change:

\[
\Delta_{ij}=w\,[F((S\setminus\{i\})\cup\{j\})-F(S)] + Q_j\hat p_j-Q_i\hat p_i.
\]

Keep the best improving feasible exchange. When the input is infeasible, accept the best feasible exchange found even if fitness decreases. A proposal must pass the original shared upload window, service deadline, and count constraints. The exploration path samples at most eight different exchanges and accepts the first feasible one, including a possible downhill move. Empty and full chromosomes, or chromosomes above the cardinality limit, bypass swaps. If no acceptable exchange is found, keep the original chromosome. The usual GA repair can still handle infeasible chromosomes during scoring.

The guide computes its ranking lists once per round in \(O(m^2+m\log m)\), using the existing similarity matrix. For a chromosome of size \(k\), the two highest similarities for every candidate give all removal losses in \(O(mk)\). The outgoing list takes \(O(k\log k)\) to rank. Bounded feasibility and marginal scoring cost at most \(O(B(m+k\log k))\) with \(B=8\). Exploration samples pair indices directly and checks at most \(B\) exchanges. The guide does not enumerate all selected–excluded pairs. It works with marginal terms directly, while the existing GA score cache counts full objective evaluations.

## Commands

Run from the repository root with your project Python environment active and the [prepared FEMNIST and replay inputs](AUSR_PHASE_1_2.md#run-the-original-ausr-presets).

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
smoke=experimental-revision/configs/ausr_mutation_smoke.yaml
pilot=experimental-revision/configs/ausr_mutation_pilot.yaml

python -m pytest -q tests/test_revision_guided_mutation.py \
  tests/test_revision_crossover.py tests/test_revision_search.py tests/test_revision_policies.py \
  tests/test_revision_runner.py::test_run_resume_and_analysis \
  tests/test_revision_runner.py::test_every_imported_module_is_part_of_the_code_identity \
  tests/test_revision_runner.py::test_all_configs_load
```

Individual 10-round smoke tests:

```bash
python -m fcs.revision.run --config "$smoke" --methods b0_uniform --device cpu
python -m fcs.revision.run --config "$smoke" --methods b0_feasible --device cpu
python -m fcs.revision.run --config "$smoke" --methods b0_uniform_swap --device cpu
python -m fcs.revision.run --config "$smoke" --methods b0_feasible_swap --device cpu
```

Individual 100-round pilots:

```bash
python -m fcs.revision.run --config "$pilot" --methods b0_uniform --device auto
python -m fcs.revision.run --config "$pilot" --methods b0_feasible --device auto
python -m fcs.revision.run --config "$pilot" --methods b0_uniform_swap --device auto
python -m fcs.revision.run --config "$pilot" --methods b0_feasible_swap --device auto
```

Run all four sequentially by omitting `--methods`:

```bash
python -m fcs.revision.run --config "$pilot" --device auto
```

After the four runs finish, generate a comparison. Set `preset=smoke` to analyse the 10-round runs.

```bash
preset=pilot
root="outputs/ausr/guided-mutation-$preset"
analysis_dir=$(mktemp -d "$root/analysis.XXXXXX") &&
PYTHONPATH=src python -m fcs.revision.analyse \
  --config "experimental-revision/configs/ausr_mutation_${preset}.yaml" \
  --output "$analysis_dir" --references '' &&
cat "$analysis_dir/status.json" "$analysis_dir/methods.csv"
```

## Metrics and saved results

Each method writes `identity.json`, `rounds.jsonl`, and `summary.json` under `outputs/ausr/guided-mutation-{smoke,pilot}/runs/`. `mutation_attempts` counts nonempty masks in both modes, including guided attempts that find no eligible swap. `swap_proposals` counts checked exchanges. `successful_swaps` counts applied exchanges, and `rejected_swaps` counts checked exchanges that were unused, including infeasible, non-improving, and outranked proposals. Mutation time includes guide preparation when first used and the active operator. The repair rate is the fraction of scoring requests that needed repair, including requests satisfied from the repaired-score cache. `repair_calls` records actual invocations.

The comparison also reports post-mutation infeasibility, population diversity, objective evaluations and value, scheduler time, Jain fairness, accuracy, deadlines, and accepted updates. Keep the same host and device settings for timing comparisons. The probe, training, and communication model are shared across arms.

## Smoke-test decision

The four CPU runs completed on FEMNIST partition 101 with \(\alpha=0.1\) over 10 rounds. Scheduler time is summed across rounds. Fairness is eligibility-normalised Jain.

| Crossover + mutation | Repair calls | Scheduler time (ms) | Mean population uniqueness | Jain fairness | Mean test accuracy | Accepted updates | Deadline-miss rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Uniform + bit-flip (B0) | 3,305 | 295.76 | 87.5% | 0.605 | 5.60% | 61 | 18.0% |
| Feasible + bit-flip | 1,483 | 328.60 | 76.2% | 0.472 | 5.12% | 52 | 29.0% |
| Uniform + guided swap | 1,063 | 444.34 | 39.2% | 0.498 | 5.32% | 54 | 28.0% |
| Feasible + guided swap | 211 | 598.06 | 25.1% | 0.527 | 5.18% | 46 | 34.3% |

Deprioritize guided swap and retain uniform crossover with bit-flip mutation for subsequent experiments. With uniform crossover, guided swap cut repair calls by 67.8% while increasing total scheduler time by 50.2%. It also reduced population diversity, fairness, and accepted updates. Combining both operators cut repair calls further and had the highest scheduler cost. This single-partition smoke test informs where to spend the available compute.

[Comparison CSV](../outputs/ausr/guided-mutation-smoke/analysis.GQ7ziw/methods.csv) · [Completion status](../outputs/ausr/guided-mutation-smoke/analysis.GQ7ziw/status.json) · [Learning curves](../outputs/ausr/guided-mutation-smoke/analysis.GQ7ziw/learning_femnist_moderate_a0.1.pdf) · [Per-round logs](../outputs/ausr/guided-mutation-smoke/runs)
