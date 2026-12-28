# Track 1B · Variance-aware upload admission

These experiments use archive-free AUSR B0, full final-layer gradient reports, the original objective weights, and the original GA operators, population, and generation count. The smoke and pilot use FEMNIST α = 0.1 and partition 101. The shared uplink window, absolute deadline, gradient-report timing, and simulated network and dropout streams are the same across arms.

## Upload-time prediction

The original `PublishedReplayEnvironment.upload_seconds` divides the model-update payload by the client's assigned MobiPerf test's median positive speed. Denote that duration by \(u_i^{\mathrm{B0}}\). The `0.50` arm uses it for the whole run, preserving the existing baseline. Taking a quantile of upload durations after converting speeds is important because a larger duration quantile should reserve more time.

For `0.75` and `0.90`, initialize an independent per-run history from the client's pinned pre-experiment calibration samples. Convert finite, positive speed ratios to durations using \(u_i^{\mathrm{B0}} / \text{speed ratio}\). For each round, compute \(u_i = \max(u_i^{\mathrm{B0}}, Q_q(H_i))\) once per ready client, where \(H_i\) contains that calibration and completed uploads from past rounds. With fewer than five valid observations, use \(u_i^{\mathrm{B0}}\). Missing, nonpositive, and nonfinite observations add nothing to the history. A returning client retains its past observations. At the end of a round, record complete accepted uploads and complete late returns available by the next round boundary. Dropouts, availability failures, and completions after that boundary supply no observation. Calibration supplies a distribution before the experiment starts. The round-specific replay draw is still used only after dispatch.

The quantile estimate drives singleton feasibility, the capacity reference, greedy construction, GA candidate evaluation and repair, and final planned-group validation. Report transmission timing keeps the original per-client rate. Realized model-update duration is always the original median-based duration times the same keyed trace slowdown, independent of either mechanism. Eligibility-normalised Jain continues to use B0's median-based eligibility definition so all arms share the denominator.

## Reliability-aware reservation

B0 already scores \(F(S) + \sum_{i\in S} Q_i\hat p_i\) at unit weights. It also uses \(\hat p_i\) in the accepted-service capacity reference. The estimate starts at 0.5 and updates after an invitation as \(\hat p_i \gets 0.8\hat p_i + 0.2y_i\), where \(y_i\) indicates an accepted update. The new mechanism reads pre-feedback queue and acceptance estimates.

Let \(D\) be the service deadline, \(W\) the upload window, \(T\) the report phase, \(B\) the fixed scheduler reserve, and \(c_i\) the predicted compute duration. The singleton upload budget is \(L_i = \min(W, D-T-B-c_i)\). Given quantile estimate \(u_i\) and configurable `reliability_risk` \(\lambda\), reserve

\[
u_i^{\mathrm{reserved}} = u_i + \min\left(
\frac{\lambda u_i \max(0,1-\hat p_i/0.5)}{1+Q_i},
\;0.5\max(0,L_i-u_i)\right).
\]

The default is \(\lambda=0\). The risk arms use \(\lambda=0.10\), capping the buffer at 10% of the predicted upload duration. Clients at or above the cold-start estimate of 0.5 receive zero buffer. As service debt grows, the buffer shrinks. The singleton-slack cap keeps every feasible singleton feasible, and the original count, window, and deadline constraints apply to the resulting reserved group. The capacity reference uses the unbuffered quantile durations. Consequently, enabling risk at the same state leaves admitted queue arrivals and objective terms alone, while reducing group capacity for some combinations. The queue equation and acceptance feedback remain shared with B0.

## Experiment commands

Use the project Python environment from the repository root with the [prepared FEMNIST and replay inputs](AUSR_PHASE_1_2.md#run-the-original-ausr-presets).

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
smoke=experimental-revision/configs/ausr_upload_smoke.yaml
pilot=experimental-revision/configs/ausr_upload_pilot.yaml

python -m pytest -q tests/test_revision_upload_admission.py \
  tests/test_revision_search.py tests/test_revision_policies.py tests/test_capacity_reference.py \
  tests/test_revision_runner.py::test_ausr_round_telemetry \
  tests/test_revision_runner.py::test_every_imported_module_is_part_of_the_code_identity \
  tests/test_revision_runner.py::test_all_configs_load
```

10-round smoke tests:

```bash
python -m fcs.revision.run --config "$smoke" --methods b0_median --device cpu
python -m fcs.revision.run --config "$smoke" --methods b0_p75 --device cpu
python -m fcs.revision.run --config "$smoke" --methods b0_risk --device cpu
python -m fcs.revision.run --config "$smoke" --methods b0_p75_risk --device cpu
python -m fcs.revision.run --config "$smoke" --methods b0_p90 --device cpu
```

100-round pilots:

```bash
python -m fcs.revision.run --config "$pilot" --methods b0_median --device auto
python -m fcs.revision.run --config "$pilot" --methods b0_p75 --device auto
python -m fcs.revision.run --config "$pilot" --methods b0_risk --device auto
python -m fcs.revision.run --config "$pilot" --methods b0_p75_risk --device auto
python -m fcs.revision.run --config "$pilot" --methods b0_p90 --device auto
```

Run the four primary arms sequentially with one command. Omitting `--methods` includes the optional P90 arm.

```bash
python -m fcs.revision.run --config "$pilot" --methods b0_median,b0_p75,b0_risk,b0_p75_risk --device auto
```

Results go to `outputs/ausr/upload-admission-smoke/` or `outputs/ausr/upload-admission-pilot/` under `runs/`. Each arm writes `identity.json`, `summary.json`, and `rounds.jsonl`. Summarize after the requested arms finish. Set `preset=smoke` for the smoke study. Append `,b0_p90` to `methods` if you ran the sensitivity arm.

```bash
preset=pilot
methods=b0_median,b0_p75,b0_risk,b0_p75_risk
root="outputs/ausr/upload-admission-$preset"
analysis_dir=$(mktemp -d "$root/analysis.XXXXXX") &&
python -m fcs.revision.analyse \
  --config "experimental-revision/configs/ausr_upload_$preset.yaml" \
  --methods "$methods" --references '' --output "$analysis_dir" &&
cat "$analysis_dir/status.json" "$analysis_dir/methods.csv" "$analysis_dir/upload_groups.csv"
```

## Timing and starvation checks

Each round logs selected and accepted client IDs, statuses and miss rates, Jain fairness, post-feedback queue backlog, scheduler time, and accuracy. Each selected client's `upload_predictions` record separates the unbuffered prediction, reserved time, realized replay duration, signed error (`realized - predicted`), and pre-feedback acceptance estimate. For dropped or unavailable invitations the realized duration is the simulator's unconstrained draw and is excluded from estimator history. Run-level prediction means, MAE, and underprediction rates describe the selected clients of each arm. Scheduler time includes the quantile predictions and updates when enabled, the search and reservation, and policy feedback.

For every round, `service_groups` splits the common eligible client opportunities by pre-decision estimated reliability (`low` below 0.4, `medium` from 0.4 to below 0.6, `high` from 0.6) and, independently, into fixed speed buckets using tertiles of the partition's B0 upload durations. The per-group summary and `upload_groups.csv` show eligible opportunities, candidates, invitations, accepted updates, invitation and acceptance rates per eligible opportunity, mean pre-decision eligible backlog, and distinct eligible clients who were never invited or accepted while in the group. Reliability buckets can change during a run. Check low-reliability and slow-client invitation rates alongside accepted service and backlog. An arm with fewer deadline misses can still underserve those groups. `methods.csv` gives the overall paired comparison. The one-partition pilot provides descriptive results.
