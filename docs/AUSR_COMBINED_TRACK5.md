# Track 5 · Combined AUSR

The [individual-results CSV](track5/individual_results.csv) records all 75 saved runs from Tracks 0–4 with the original branch, commit, and summary path. It includes both Jain indices, mean test accuracy, final validation accuracy, deadline-miss rate, accepted updates per round, median scheduler time, report bytes, full objective evaluations, and elapsed host time. The [IEEE tables](track5) summarize the individual experiments. An asterisk marks older attempted-payload byte counts. Other communication entries are modeled wire bytes, including partial transmissions. Compare scheduler wall times within the same study and host.

Only INT8 and Cache 5 have saved reporting pilots. The matched full B0 reference is archived under Track 0 with an older report-byte definition. Tracks 2A and 3B have smoke-only evidence. Track 3C supplies follow-up pilot evidence for the joint optimized operators. The archive pilot and its extension share partition 101, so their rows are recorded with separate source identities and are not pooled as independent observations. The two pasted notes were identical.

## Hypotheses and selection

| Component | Saved evidence | Track 5 decision |
| --- | --- | --- |
| Remove archive | Over three partitions, median scheduler time averaged 64.37 → 57.33 ms and accepted service rose from 5.60 to 5.75 per round. Normalised Jain moved from 0.585 to 0.580 and raw Jain from 0.155 to 0.154. Mean test accuracy fell from 25.13% to 18.06%. | Use archive-free B0 and test archive restoration. The evidence supports lower cost and similar fairness, with a learning trade-off. |
| Cache 5 | Modeled report traffic was 19.09 MB, about 74% below the earlier full-report estimate. Normalised Jain was 0.606 versus 0.597, accepted service 5.69 versus 5.62, misses 12.26% versus 13.12%, and final validation 28.83% versus 25.74%. | Include five-round refreshing and ablate with fresh reports. |
| INT8 and other report modes | INT8 cost about as little as Cache 5 and accepted 6.08 updates per round, with lower final validation at 10.76%. Top-K and Cache 3 have smoke evidence. | Use the Cache 5 choice recorded in Track 1A. |
| P75 prediction | From median to P75, misses fell from 13.12% to 5.89%, accepted service rose from 5.62 to 5.93 per round, and final validation rose from 25.74% to 37.57%. Normalised Jain fell from 0.597 to 0.555, and slow-client accepted updates fell from 57 to 41. P90 had a larger fairness decline. | Include the preferred P75 candidate as a hypothesis. Compare with median and audit slow-client service before adopting it. |
| Reliability reserve | Risk alone increased misses to 14.88%. With P75, it reduced normalised Jain to 0.522 and yielded slightly more misses than P75 alone. | Keep the original admission rules. |
| Queue and coverage weights | Only a 10-round sweep is archived. Smoke outcomes varied and the notes marked this track as abandoned. | Keep both weights at 1.0. |
| Loss utility | All tested positive weights lowered final validation against their corresponding zero-loss arm. | Keep the original objective. |
| Feasible crossover and guided swap | Feasible crossover lowered repair work but increased scheduler cost. The guided-swap smoke lost diversity. The combined operator arms in Track 3C had much lower validation accuracy than uniform GA-20. | Use uniform crossover and bit-flip mutation. |
| GA budget | Uniform GA-5 used 44.3% fewer full evaluations, cut median time from 25.09 to 18.41 ms and moved normalised Jain from 0.597 to 0.602. Final validation and accepted service fell from 25.74% to 14.42% and from 5.62 to 5.42 per round. | Carry GA-5 as the speed candidate, with a GA-20 ablation. |
| Bounded local search | Local-30 had the best final validation among local arms at 21.09% and missed 11.85% of invitations. It accepted 4.80 updates per round versus GA-20's 5.62, and normalised Jain fell from 0.597 to 0.573. | Use Local-30 as the local-search comparator based on validation and deadline performance. |

The combined hypothesis is that archive-free uniform GA-5 with Cache 5 and P75 can reduce cost and deadline misses while retaining accepted-update fairness. The individual pilots establish trade-offs. Their interactions remain unmeasured. Review eligibility-normalised Jain first alongside accepted updates per round, slow-client acceptance per eligible opportunity, and validation accuracy. Partition 101 was used to select candidates. Partitions 102 and 103 add checks for the combined settings. Freeze the configuration before the benchmark on partitions 1–20. Use test metrics for reporting after selection.

## Commands

Activate the project Python environment at the repository root and follow the [README input preparation](../README.md#prepare-the-reproducibility-inputs). The full benchmark uses the pinned FEMNIST and CIFAR-10 datasets. Append `--list` to any run command to inspect the plan without loading the datasets. The first command below prepares the ignored upload cache from the raw file when it is already available locally.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m fcs.revision.environment data/environment/raw/flhetbench/mobiperf_tcp_up_2018.json
python -m pytest -q tests/test_revision_combined.py tests/test_revision_local_search.py \
  tests/test_revision_search.py tests/test_revision_policies.py tests/test_revision_runner.py \
  -k 'not statistics_match_scipy'
```

The smoke and pilot compare original AUSR, B0, Combined, uniform GA-5 without Cache 5 or P75, Local-30, and the existing Greedy baseline.

```bash
python -m fcs.revision.run --config experimental-revision/configs/ausr_combined_smoke.yaml --device cpu
python -m fcs.revision.run --config experimental-revision/configs/ausr_combined_pilot.yaml --device auto
python -m fcs.revision.run --config experimental-revision/configs/ausr_combined_ablation.yaml --device auto
```

The leave-one-out study repeats Combined in a separate output root. Its four single changes are fresh reports, median upload prediction, 20 generations, and archive restoration. Reliability reserve, adjusted weights, loss, feasible crossover and guided mutation are inactive in Combined and therefore have no off-ablation.

The full benchmark retains the eleven methods in `main.yaml` and adds B0, Combined P75, Combined median, uniform GA-5, and Local-30. Combined median uses the same Cache 5 and GA-5 settings as Combined P75. Both prediction arms are included because the pilot showed a deadline benefit for P75 alongside a loss of slow-client service. The benchmark keeps both tasks, α ∈ {0.1, 0.5}, 300 rounds, 20 original partitions per setting, the original validation split, and mean test accuracy over the final ten rounds.

```bash
python -m fcs.revision.run --config experimental-revision/configs/ausr_combined_full.yaml --device auto
```

Repeat the command to resume. Checkpoints are atomic completed-run directories with input and code identities. An interrupted run restarts from its first round. The optional time limit is checked before starting another run. Use the same device, root, and shard assignment to resume.

```bash
python -m fcs.revision.run --config experimental-revision/configs/ausr_combined_full.yaml \
  --device auto --max-hours 6
```

For parallel execution, use `--shard 1/5` through `--shard 5/5` with a shared output directory and one worker per shard. A shard keeps each partition's paired methods together. `--device auto` uses CUDA when available. Data preparation, unit tests and analysis run on CPU.

## Analysis and reporting

Set `phase` to `smoke`, `pilot`, `ablation` or `full`. The command uses Combined as the reference and writes to a fresh directory.

```bash
phase=pilot
root="outputs/ausr/combined-${phase}"
analysis_dir=$(mktemp -d "$root/analysis.XXXXXX") &&
python -m fcs.revision.analyse \
  --config "experimental-revision/configs/ausr_combined_${phase}.yaml" \
  --output "$analysis_dir" --references ausr_combined --ieee &&
cat "$analysis_dir/status.json" "$analysis_dir/methods.csv" "$analysis_dir/paired_tests.csv"
```

The runner writes `identity.json`, `summary.json`, and `rounds.jsonl` separately under `outputs/ausr/combined-<phase>/runs/`. The analysis reports means and partition standard deviations in `methods.csv`. The IEEE method tables report modeled pre-selection gradient traffic in decimal MB per run. `service_groups.csv` includes eligible opportunities, invitations, accepted updates, and queue debt for upload-speed and reliability groups.

The inference files contain the underlying partition pairs, mean paired differences (Combined minus comparator), 95% partition-bootstrap intervals, paired Cohen's \(d_z\), exact signed-rank tests, and Holm-adjusted p-values within each reference and endpoint across its planned comparisons. \(d_z\) is undefined for fewer than two pairs or zero variance in their differences. The IEEE paired tables show the primary fairness endpoint, and the CSV keeps all prespecified endpoints. Interpret the three-partition pilot descriptively. Rounds within a run do not increase the number of independent replicates.

## Counts and elapsed-time estimates

| Stage | Runs | Sequential CPU estimate |
| --- | ---: | ---: |
| Combined smoke | 6 | 3–6 min |
| Combined pilot | 18 | 40–85 min |
| Leave-one-out | 15 | 33–71 min |
| Combined full benchmark | 1,280 | 159–250 hours |

Smoke estimates use 31–64 s per archived 10-round run. Pilot and ablation estimates use 132–285 s per archived 100-round FEMNIST run. The full estimate extrapolates FEMNIST to 300 rounds for 640 runs and uses 499–551 s per run from saved moderate-pressure 300-round CIFAR-10 results for the other 640 runs. This is a planning range from historical CPU measurements. Full-benchmark CUDA runtime has yet to be measured. The matrix contains 384,000 training rounds.
