# Frozen search-simplification development pilot

Prepared prospectively on 2026-12-28 after inspecting the completed queue audit.
No new training, model evaluation or probes are authorized during preparation.
This is a development comparison on a previously observed partition; it is not
an independent confirmation or an extension of either final statistical study.

## Scope and compatibility

Use the current revision framework: CIFAR-10/FEMNIST, 300 clients, K=10,
300 opportunities, alpha=0.1, moderate pressure, partition 29001. Four NEW runs:
CIFAR Greedy, CIFAR Greedy+ABC, FEMNIST Greedy, FEMNIST Greedy+ABC.
Reuse the two completed AUSR (`ga`) controls under
`outputs/queue-audit/queue-activity-dropout-p29001-v1`; never rerun them implicitly.
The earlier Random runs are historical context, not additional arms or reruns.

Before edits, HEAD was 75441e8adbb3b0f2cd0f26e998c076a6aaa8b388 on queue-audit;
the only untracked input was the verified upload_variation.npz. No applicable
AGENTS.md or active experiment job was found. That input and all historical
outputs remain untouched. The original policies.py, search.py and queue_audit.py
are not changed. run_one adds only an optional policy_factory keyword whose
default uses exactly the original factory. Compatibility normalizes those two
specific textual additions and requires equality to recorded control hashes.
All other recorded production/source file hashes must match exactly.

The prepared compatibility report verifies status/invariants, all 300 round
records, invitations/acceptances, artifact hashes, original data manifest/full
NPZ byte hashes, actual training-label partition hash/client IDs, software/device,
dropout assignments, shared settings, pinned traces and seed domains. It does
not regenerate gradients or initialize/evaluate a model. Initial-model hash,
payload, deadlines and seed identities are checked again by exact pairing.json
comparison in each new run before its first dispatch. Architecture, probe,
environment, keyed-outcome and shuffle compatibility follows identical source,
data and deterministic seed recipes. Git HEAD equality is not the reuse test.
Any incompatibility blocks execution; no control rerun or seed replacement follows.
Control artifact hashes are calculated and locked at this preparation. Their
presence does not imply the previous runner recorded historical output checksums.

## Shared method

Reuse both prepared datasets and their train/validation boundaries, production
training-only partition procedure and ordinary accepted-only example-weighted
FedAvg. CNN, SGD recipe, learning rate, epochs, batch size, probe examples,
opportunity clock, mapping, upload uncertainty, dropout tiers, resources,
metadata costs and fixed 0.740 s scheduler reserve all remain unchanged.
Only train/validation arrays are loaded. No test arrays are decoded or evaluated.
Validation remains secondary execution evidence, never a tuning/stopping signal.

All arms keep accepted-service queues and EWMA estimates across rounds, with
the original initial conditions, capacity reference, operational arrivals and
queue update. Fresh final-layer reports and nonnegative cosine coverage retain
the original coefficient. The exact same GroupProblem objective, rank,
feasibility and density-based repair are used. There is no probability removal,
cost-aware Greedy, stale reporting, changed request rate or relaxed deadline.

Arm A is original GA+repair+archive. B is plain Greedy under that same objective,
without GA or persistent search archive. C uses that Greedy result to initialize
discrete ABC, without GA or persistent search archive. B and C inherit the same
queue/estimator state updates. Their unused inherited archive stays empty.
A versus B changes the complete search/memory module, not GA alone. C versus B
adds ABC. State and models are independent between arms. Existing paired roots
remain `keyed_seed("revision-block",20261224,domain,29001,...)`; only the
partition root includes task. Local training shuffles and latent dropout/upload
outcomes remain keyed by round/client as before. ABC uses the isolated domain
`ausr-discrete-abc-search-v1` applied to policy seed and round. Logging consumes
no policy random numbers and no selector receives hidden tiers or outcomes.

## Discrete ABC definition

Reference: Karaboga and Basturk, “On the performance of artificial bee colony
(ABC) algorithm,” Applied Soft Computing 8 (2008), 687–697,
doi:10.1016/j.asoc.2007.05.007. The authors' publication page confirms the
bibliography; their detailed pseudocode defines employed/onlooker/scout roles:
https://abc.erciyes.edu.tr/publ.htm and
https://abc.erciyes.edu.tr/pub/PsuedoCode.pdf . The DOI resolver was unavailable
when checked; the author-hosted procedure was consulted. This is our discrete
adaptation, not a claim to reproduce numerical-coordinate ABC exactly.

Each food source is a canonical subset. Nectar is original nonnegative AUSR F.
Use min(8,2^n) food sources, starting with native plain Greedy; each remaining
slot uses ONE Bernoulli(0.5)-membership proposal and native repair. Duplicates
are allowed; no uniqueness loop or refill is used. With n=0 return Greedy/empty
immediately. With n=1 there are at most two slots; duplicates remain possible.

Each of at most six complete cycles has one employed proposal per source,
then min(8,active_source_count) onlookers. A peer slot is uniform among other
slots, even if memberships coincide; with one slot it peers with itself.
Choose add/remove/swap with probabilities 1/3 each. Adds prefer peer-minus-self,
else any complement; removals prefer self-minus-peer, else any member; swaps
combine those choices. Members are sampled uniformly from sorted eligible lists.
If the chosen move is impossible, try the next type cyclically, at most three
types; if all are impossible score the unchanged group. Run native feasibility
and, when needed, native repair, with no extra fill. Onlookers use proportional
positive monotone quality 1+F, uniform at all-zero F. Probabilities are frozen
after that cycle's employed phase; source membership may then improve in place.

Replace a source only when its native rank improves: larger F, then shorter
duration, then canonical group. Reset its trial counter to zero on such an
improvement; otherwise increment by one, including duplicates and rank ties.
Log ranked and strict-fitness improvements separately. At a cycle's end, sources
with at least three failed trials are abandoned candidates. Replace at most one:
largest trial count, then worst native rank, then lowest slot index. Scouts use
one Bernoulli-membership proposal plus native repair and reset that slot's trials.
A separate best-so-far feasible incumbent cannot be erased by a scout. Return
the best retained native rank, which is never worse than the same-state Greedy
incumbent. This is not a long-run participation or learning guarantee.

## Accounting and timing

Hard cap: 128 actual GroupProblem.score calls AFTER Greedy. Initialization,
employed/onlooker/scout scoring, duplicates/cache hits and lazy singleton scores
inside repair ALL count. A cap during repair aborts search without dispatching
that unfinished proposal; return the retained feasible incumbent. Log incomplete
repair explicitly. Native repair's formula/priorities are unchanged. Greedy's
score requests, cache misses and feasibility checks are separate and also included
in total scheduler work. No hidden objective calls may be made by helpers.
Original GA's fitness_requests counts candidate requests differently and does
not expose every Greedy/helper call; those raw counts are not matched budgets.

Record capacity-reference/solver wall time (whole inherited call), Greedy time,
ABC time, native selection-plus-feedback time, diagnostics and whole-run time.
Objective/feasibility counters and phase timers add instrumentation cost inside
the native timer. Control component timings are unavailable and remain null.
ABC proposal/recruitment/trial logs are written after feedback outside that timer.
No promise of a 2–3 ms scheduler or a particular speedup is made. Simulated
service always charges the original reserve. The reused run_one checks dispatch
feasibility and records reserve exceedances; it has no additional measured-time
fallback. This pilot preserves that behavior and explicitly logs it rather than
claiming a fallback was exercised. Fresh report costs remain charged, so faster
host search does not automatically improve deadline outcomes.

## Artifacts, limits and interpretation

Fresh deterministic root: outputs/search-simplification/greedy-abc-p29001-v1.
Prepare creates protocol.md, resolved_config.yaml, plan.json,
compatibility_report.json, manifest.json and status.json before execution.
Execution requires that frozen source/config/data/control identities still match.
HEAD/dirty metadata may differ after the preparation commit; behavior hashes may
not. Each new run incrementally writes rounds/client/tier/status and finishes
with summary/report/pairing/manifest/config. Client and tier CSVs include run ID,
task, alpha, partition, pressure and method. Derived reporting uses null for
Random's unavailable queue measurements and distinguishes nonempty candidate
rounds from queue-observed candidate rounds; historical exports are not rewritten.
Missing control search/timing fields remain unavailable with original provenance.

Limits fixed now: CPU, two intra-op threads, one inter-op thread, sequential
execution, 1200 s per run, 4800 s whole job, 4096 MiB RSS/peak RSS. The previous
CIFAR/FEMNIST AUSR runs took about 804/342 s and the four prior audit runs about
36.5 min. Twice the two AUSR times is about 38 min as a rough planning anchor;
new search cost, training histories and host contention make runtime uncertain.
The 80-minute whole-job bound and 20-minute per-run bound are safety limits,
not scheduled durations or permission to shorten any run. Reserve roughly
0.5 GiB for new logs; the measured footprint will be reported afterward.
Failures or limit breaches preserve partial artifacts and stop all remaining runs.
Resume/retry is intentionally unsupported: existing attempts cannot be overwritten.

Final A/B/C output retains raw/eligibility-normalised Jain, accepted counts,
examples, contributors, tier opportunity/rate gaps, validation, queue/arrival
activity, objective changes and overhead. All are descriptive on one observed
development partition. Distinguish observations from possible explanations;
do not infer significance, equivalence, superiority or automatic tuning.

Read-only plan: `PYTHONPATH=src .venv/bin/python -m fcs.revision.bee_pilot plan`.
Prepare only: `PYTHONPATH=src .venv/bin/python -m fcs.revision.bee_pilot prepare`.
Manual execution AFTER review:
`PYTHONPATH=src .venv/bin/python -m fcs.revision.bee_pilot execute`.
Do not execute that last command during implementation/testing.
