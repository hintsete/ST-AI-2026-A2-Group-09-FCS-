# Evaluation and statistics

## Frozen design

Each dataset has six conditions: Dirichlet alpha in `{0.1,0.5}` crossed with mean
controlled dropout in `{0.1,0.3,0.5}`. Every run has 50 synthetic clients, 48 hourly
opportunities, and nine methods (five external adapters and Rows A--D).

- FEMNIST: 20 paired blocks/condition, 1,080 runs. Blocks 1--8 are the original
  outcome-inspected study; blocks 9--20 are a fixed, no-significance-stopping
  extension. Combined inference is therefore not an entirely outcome-blind
  confirmation. Extension-only statistics remain in the frozen aggregate.
- Shakespeare: 20 paired blocks/condition, 1,080 runs, separately frozen.

Never pool conditions, datasets, or p-values. The sustained validation target is 10%
for FEMNIST and 25% for Shakespeare. Target success requires the threshold to remain
met for the frozen sustaining window. Nonreach is encoded as opportunity 49 only in
the prespecified restricted endpoint; conditional observed reaching time is reported
only together with its reach count.

## Endpoints and denominators

- weighted accuracy: correct test predictions / test examples;
- macro-original-role accuracy: unweighted mean of natural writer/role accuracies;
- accepted-count Jain: `(sum_i c_i)^2/(50 sum_i c_i^2)`, including zero-count clients;
- successful-participation coverage: clients with >=1 acceptance / 50;
- accepted examples: sum of genuine example counts over accepted updates;
- controlled-dropout or reason-specific failure rate: that failures / invited full updates;
- invited deadline-miss rate: modeled late returns / invited full updates;
- nonempty-round overrun: nonempty attempted rounds ending after D / nonempty attempted rounds;
- scheduler time: measured planning/reference/accounting/search/recheck seconds per run.

Zero denominators are null, not silently zero. Selection fairness, accepted-count
fairness and predictive fairness are different constructs.

## Frozen paired inference

Effects are left minus right. Higher is favorable for accuracy, Jain fairness,
accepted yield, feasible-offspring yield and fitness gain; lower is favorable for
restricted target opportunity, overrun and positive shortfall. W/T/L follows that
preferred direction even when the numeric effect is left-minus-right.

The two-sided exact Wilcoxon signed-rank implementation removes exact zeros, assigns
average ranks to tied absolute differences, enumerates sign assignments, and returns
`p=1` for all-zero pairs. It does not use Pratt zeros or silently switch to an
asymptotic test. Deterministic paired bootstrap with 10,000 resamples gives the
percentile interval for the paired mean. Holm correction retains every predeclared
hypothesis, including ties, in separate per-dataset families: 60 learning, 60
fairness/deadline, and 36 ablation hypotheses. A raw `p<.05` is not adjusted support.
Nonsignificance is not equivalence.

## Validity audit

Both 1,080-run matrices are complete with finite final tests, compatible paired
identities, accepted-only aggregation and no intermediate test evaluation. No
infeasible direct dispatch, deadline miss, nonempty-round overrun, accounting error or
reserve excess was recorded.

Shakespeare has 24 reference-witness invalidations: Rows A--D, replicate 13,
opportunity 33, across six conditions. A witness client left the valid candidate set
between reference freeze and dispatch (invalid support mass 0.4). Directly selected
groups remained feasible and successful, but the already frozen operational arrival
was retained. Consequently, do not claim universal dispatch-time witness validity or
that every operational arrival retained a dispatch-time-valid witness.

The 24 invalidations do not change the direct dispatch-learning records, but they
limit the accounting-reference claim. The two datasets differ in workload, model,
payload, target and natural evaluation population; their analyses remain separate.
