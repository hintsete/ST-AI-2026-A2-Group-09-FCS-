# Frozen observational queue and dropout diagnostic

Prepared 2026-12-28 on `queue-audit`; no diagnostic or training has been run.
The initial worktree was clean at HEAD
`c965e5dc50a065f8a3dd1ead12609edb8d59a26f`.
The verified imported package is `/home/hintsete_hilawe/FCS/src/fcs/__init__.py`.
No applicable AGENTS.md was found in the checkout or its ancestor directories.

## Implementation and historical identity

Reuse `fcs.revision.run.run_one`, `AcceptedQueuePolicy` (`ga`), native Random,
`revision.search`, and `experimental-revision/configs/main.yaml`.
These are the current 300-client CIFAR-10/FEMNIST implementations, not the earlier
50-client experiments. Before diagnostic edits, production CODE_FILES hashed to
`ed05f62222d1254fab6352ef0cc43ec5141e3c01b15e466db19d59df4b1030e2`.
That matches the saved paired pressure-study identity. The sampled main-study
identity instead records
`c55e3f1d8b2a4e951a9ce514cc77507db78c34461ba1ebac13e04c8fcf7c3c9f`.
Do not attribute the main artifact to the current commit or claim identical source.
Reconstructing CODE_FILES from git commit `5450008` reproduces that main-study
hash. The intervening production diff adds the optional gain-per-upload greedy
arm and its default-false per-second argument; it leaves the `ga`/Random paths,
runner, environment, models and settings unchanged. Thus the source snapshots
differ, while the relevant default policy paths remain compatible by inspection;
the new synthetic checks additionally compare observer-on/off policy states.
This diagnostic observes the current implementation requested by the user, with
the main configuration and its ordinary accepted-only FedAvg learning recipe.
No historical artifact is modified or reanalyzed.

Each plan/execution manifest records current branch, HEAD, dirty paths, package
path, exact behavior-file hashes, resolved configuration, and available data IDs.
The execution manifest also records software/device information. Each paired run
records all seed domains, client IDs, partition hash, payloads and deadline settings.

## Four-run plan fixed before outcomes

Exactly two datasets × alpha 0.1 × development partition 29001 × {random, ga}.
Each run has 300 clients, K=10, 300 rounds, moderate capacity pressure, dropout
tiers 0.15/0.30/0.45, and the unchanged main configuration/defaults. All production
method options, GA limits, coverage weight, request rate, archive, reporting,
resource calibration, model, learning rate, epochs and batch size are inherited
without edits. The base-config SHA-256 is checked against queue_audit.yaml.

Partition ID 29001 was absent from the inspected source/configuration and saved
run identities before reservation; saved identity partition IDs were 1–20.
The master seed remains 20261224. Production seeds remain
`keyed_seed("revision-block", master_seed, domain, partition, *parts)`;
the training partition adds the task name, and the partition routine also keys on
alpha. Both methods share initialization, partition, trace mapping, upload,
dropout-tier and keyed outcome roots, training shuffle, probe and reference roots.
Policy objects and RNG states stay independent; native policy RNG domains remain
unchanged. No seed or partition replacement is permitted after observing results.
Training partitions use only the existing prepared training labels and production
Dirichlet/minimum-size procedure. Validation boundaries remain fixed.

Test arrays are never decoded or tensorized. The wrapper verifies the full NPZ
byte hash and prepared manifest identity, loads only train/validation arrays, and
calls run_one with evaluate_test=False. Existing per-round validation is secondary
execution evidence and cannot determine settings, stopping success, or seed choice.

## Definitions and instrumentation

Q is sampled before selection/feedback; the arrival vector is captured immediately
after production capacity_limited_arrivals returns. The optional sink also retains
the actual reference solution/groups already computed by production. Full vectors
of Q_before, a, r, p_hat and Q_after are exported in each AUSR round.
The transition checked is `Q_after=max(0,Q_before+a-accepted_indicator)`.

Queue-zero checks use exact equality; activity and capping use epsilon=1e-12.
Queue summaries refer to decision candidates C_t, whose current reports and
singleton feasibility have passed production filtering. Empty C_t has null queue
fractions/all-zero flags, and is counted separately. Full-population all-zero is
also logged. End summaries give round-weighted queue means and a separate
candidate-observation-weighted mean. All-zero/capping percentages use nonempty
candidate rounds; mean online/candidate/accepted counts use every completed round.
Candidate capping compares a_i with r_i-epsilon only within C_t. Withholding from
online non-candidates is logged separately; it is not called capacity capping.
Offline clients have zero requests by production definition.

The candidate funnel distinguishes online, requested reports, received reports
(production receipt_status=valid_report_received), valid-at-decision reports,
decision candidates, invitations and accepted updates. A missing report is not
established evidence of a resource rejection. Production metadata states and
exclusive update status reasons are preserved. Independent feasible opportunities
use the exact production E_i definition: round-start online plus singleton
feasibility under planned compute/upload and scheduler reserve, with zero metadata.
Candidate opportunities depend on the policy's reporting burden and are labeled
method-dependent. The two opportunity counts must not be interchanged.

Tiers and probabilities are first read by the observer after selection and feedback.
No diagnostic reference, tier, shadow result or outcome is supplied to a selector.
Terminal statuses success/dropout/availability_failed/late_return are exclusive;
deadline-miss/dropout/availability-failure flags can overlap. Per-client and tier
rates retain numerators/denominators and use null for zero denominators. Tier
summaries include population and opportunity counts, invitations, accepted updates
and example exposures, terminal failures, overlapping flags, and per-client
distributions. High-minus-low gaps are descriptive, not universal fairness metrics.

## Same-state shadow calculation

Cap: 10,000 nonempty subsets of size at most K, counted before feasibility checks.
If their total exceeds the cap, exact influence is unknown; no heuristic substitutes.
Otherwise a new GroupProblem/cache enumerates subsets with the production
feasibility predicate. Full objective and coverage-only optima use native score,
then duration and canonical client-index tie-breaking. Both optima retain full and
coverage cross-scores, and the executed group retains its full-objective gap.
The empty group is included as a comparator but not charged against the cap.
This analysis runs after feedback on frozen pre-decision state, outside native
scheduling timers, and cannot change dispatch or memory. A positive queue term
alone does not prove a changed decision or a long-run causal effect.

## Timing, limits and outputs

Native timer boundaries are unchanged: prepare_selection plus receive_feedback.
Dictionary assignments retaining already-computed arrival/reference objects occur
inside prepare_selection when enabled. All array copies, statistics, shadow
enumeration and file exports happen outside native timers. Diagnostic overhead is
reported separately; it cannot perfectly isolate those in-timer assignments or
cache/CPU perturbations, so no bitwise/timing equivalence is claimed. Tests compare
deterministic synthetic decisions/state with observation on/off and verify no RNG
advance during analysis. No watchdog or native fallback is disabled or added.

Fixed limits: 900 seconds per run, 3600 seconds total, 4096 MiB process RSS/peak RSS.
CPU, two intra-op threads, one inter-op thread, sequential training, no loaders.
A supervising process enforces wall time/current RSS, including setup and initial
validation. Child checks peak RSS at round boundaries. GPU is not selected in this
frozen configuration. On failure/limit stop the suite and retain flushed partial
rounds, client/tier CSVs and statuses. No automatic retry, shortening or seed change.
Resume is deliberately unsupported: any existing output root is protected.

Existing main-study run records span 40.8–52.2 s (CIFAR Random), 58.8–74.8 s
(CIFAR AUSR), 31.6–40.9 s (FEMNIST Random), 48.7–62.8 s (FEMNIST AUSR).
These are historical timings on other hardware, not a local runtime prediction.
Local runtime and extra exact-shadow cost are unknown. The safety limits are
prospective limits, not promises that all 300 rounds will fit.

At preparation, both prepared dataset folders and the pinned upload_variation.npz
were absent. Plan reports missing paths; execute refuses to start until all required
prepared inputs and their pinned identities are present. Do not substitute the
older FEMNIST-50 data or regenerate outcomes to fill missing inputs.

Fresh root: outputs/queue-audit/queue-activity-dropout-p29001-v1.
Root has manifest/config/status and, after four successes, descriptive summary/report.
Each run has manifest, resolved_config, pairing, incremental rounds.jsonl,
client_summary.csv, tier_summary.csv, summary.json, report.md, status.json.
Partial records remain available after stopping. Reports explicitly distinguish
observations, plausible explanations, unestablished explanations and missing evidence.

## Manual commands (repository root)

Read-only validation (no model construction, partition generation or training):

```sh
PYTHONPATH=src .venv/bin/python -m fcs.revision.queue_audit plan
```

Manual four-run execution, only once required inputs are available:

```sh
PYTHONPATH=src .venv/bin/python -m fcs.revision.queue_audit execute
```

Send back root manifest.json, resolved_config.yaml, status.json, summary.json and
report.md; all four per-run summary.json, report.md, pairing.json, client_summary.csv,
tier_summary.csv and status.json. Include rounds.jsonl for detailed interpretation
or any stopped/invariant-failure run. Do not send checkpoints or raw datasets.

H1 and H2 can be unsupported or inconclusive. No superiority test, statistical
family change, parameter recommendation or follow-up experiment is part of this plan.
