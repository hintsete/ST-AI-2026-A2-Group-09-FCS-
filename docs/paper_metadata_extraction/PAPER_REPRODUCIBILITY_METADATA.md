# Paper reproducibility metadata

Extraction date: 2026-12-21 (Africa/Nairobi). This is a read-only reconstruction
from completed artifacts, their frozen configurations, and hash-matched historical
source. It does not report a new experiment or a new analysis of outcomes.

## Provenance vocabulary

- **execution-recorded**: stored in a historical manifest, plan, or run record.
- **source-matched**: recovered from source whose SHA-256 matches the execution
  record, or from a Git object named by that record.
- **documented-only**: stated in a frozen protocol/audit but not independently
  encoded by the execution record.
- **not recorded**: absent from the inspected historical records.

## Study identities

| Study | Artifact identity | Source identity and imported package | Configuration identity | Environment consistency |
| --- | --- | --- | --- | --- |
| FEMNIST original, blocks 1--8 | `outputs/revision-final-evaluation/revision-final-50client-v1`; 432 planned runs; plan `29e030af4a64eca8882ff5de78000ce83e6b1cdd5b2247f2fbc6fb49becb7481` | Recorded branch `revision/phase2a`, HEAD `1b4ded11fdf75d39f200ecd893276762da069d23`, package `/home/hintsete_hilawe/FCS/src/fcs/__init__.py`; dirty path: `requirements.txt` | `configs/revision_final_evaluation.yaml`, file SHA-256 `63c69b0bd9fc627cd8f3b936ab713f43aa0f63d6a20e80ed343841795079e7c1`; expanded run configuration `036a7c8bf0f938f2c655efdd11427c47db55dff2f4f14d5c263002bf8140c475` | Every run records processed replay SHA-256 `4edbe6990ec92703dd57935ecc436456d9d4da6a2a9b0d66c35fe8723813db5c`. Mapping is identical across the nine paired methods within a block/condition and varies with the eight environment seeds. |
| FEMNIST extension, blocks 9--20 | `outputs/revision-final-evaluation/revision-final-femnist-extension-12block-v1`; 648 planned runs; plan `7d0bf052fe13a746fc4ce452c5bcfd951a8df5c8c045930e62711b3189e77d3b` | Recorded HEAD `1f89b397b0ed2c134a0bb30fb187780922235165`, same package path. Dirty paths were `requirements.txt` plus the then-untracked extension config, protocol/preparation docs, runner, and test listed verbatim in its manifest. | `configs/revision_final_extension_12block.yaml`, file SHA-256 `83cef4d1d4e9d71e6ad30c0326792e7675ebaa4afb23283121841c0b5097a5bf`; expanded configuration `d981b9deee1426afc75596c79da460a9352082c8b152144717de5b3f3e7ebb07`; extension runner `d11eb12cbcbd0876355979ff28ea47aa077c912585f6d9a962186841b08c2dae` | Same processed replay hash as the original. Paired methods share mappings; mappings vary with the twelve fresh environment seeds. |
| FEMNIST combined, 20 blocks | `outputs/revision-final-evaluation/revision-final-femnist-combined-20block-v1`; 1,080 expected runs | No new execution snapshot: it references hash-verified observations in the two component roots. | References extension config file hash `83cef4…`; aggregation rule is individual paired observations, not averaging aggregates or p-values. | Inherits the two component studies. The manifest explicitly records `post_inspection_extension=true`. |
| Shakespeare, 20 blocks | `outputs/revision-shakespeare-final-evaluation/revision-shakespeare-final-50client-v1`; 1,080 planned runs; plan `df9b2dbf0a63ab06a7eeb2693fb3e3da010ed5dfb0e92e6a47d660f3386639da` | Recorded HEAD `1f89b397b0ed2c134a0bb30fb187780922235165`, package `/home/hintsete_hilawe/FCS/src/fcs/__init__.py`; dirty path: `requirements.txt` | `configs/revision_shakespeare_final_evaluation.yaml`, file SHA-256 `c02be7d08d3209a4f1f2750340f7c420c88410c72456ddc2c78cc66f2787a7c8`; expanded configuration `bb5850915e8a569cc7f32076c5fef8cf13699539ced19a144d8dce310171cdee` | Plan records the same processed replay SHA-256 `4edbe699…`; mappings vary by the 20 environment seeds and are paired across methods. |
| ACO--GA exploratory pilot | `outputs/revision-aco-ga-pilot/revision-aco-ga-exploratory-pilot-v1`; 12 runs; plan `71bf7981e919c46f247c5e4f69aa98f98cfcde48c78709fbfd162894c1831ceb` | Manifest records package `/home/hintsete_hilawe/FCS/.worktrees/aco-ga-pilot/src/fcs/__init__.py` and four file hashes, but no Git HEAD/dirty state. Those hashes match clean worktree commit `719fcda` (and later documentation-only `fbcc4ea`). This commit association is reconstructed, not execution-recorded. | `.worktrees/aco-ga-pilot/configs/revision_aco_ga_pilot.yaml`, SHA-256 `957f3760977a9a42ed939c2337409f644172d3eda12f862a004c12acc7bf29a8` | All runs name the same environment path and paired arms share a mapping. The pilot does not record the processed environment file hash; mappings vary by dataset and the two environment seeds. |

All behavior files listed by the final-study manifests match both the present copies
and the named historical Git objects. One dependency is less completely manifested:
`revision_capacity.py` imports `planner.py`; that file's SHA-256 is
`59483ea303a8a4bed89113ef819223bacdd5740f156a14de11e99417b5059d27`
in both recorded final-study commits, but `planner.py` was not included in the
manifest behavior-hash list. Its association is therefore source-matched through the
recorded Git objects, not directly execution-recorded.

## Historical execution environment

| Field | FEMNIST original | FEMNIST extension | Shakespeare | ACO pilot |
| --- | --- | --- | --- | --- |
| Python | 3.10.12 | 3.10.12 | 3.10.12 | not recorded |
| PyTorch | 2.0.1+cpu | 2.0.1+cpu | 2.0.1+cpu | not recorded |
| NumPy | 1.26.4 | 1.26.4 | 1.26.4 | not recorded |
| PyYAML | 6.0.4 | 6.0.4 | 6.0.4 | not recorded |
| Intra-op / inter-op threads | 2 / 1 | 2 / 1 | 2 / 1 | 2 / 1, source-matched runner and run configuration |
| DataLoader workers | 0 | 0 | 0 | 0, run configuration |
| Execution ordering | Runner iterates the plan sequentially | Extension uses the same sequential base runner | Runner iterates the plan sequentially | Runner iterates its 12-run plan sequentially |
| CPU maker/model | not recorded | not recorded | not recorded | not recorded |
| OS / architecture | not recorded | not recorded | not recorded | not recorded |

The combined FEMNIST artifact has no separate runtime environment; it aggregates the
original and extension observations. No current-host `lscpu`, `platform`, or package
output was substituted for missing historical metadata.

## Capacity reference and solver

The executed solver is the capacity-reference mechanism, not the later direct-GA
fitness. For clients `i`, reference groups `g`, membership `m_ig`, acceptance
estimate `p_i`, raw request `r_i`, and simplex weights `w`, it uses

`A_ig = p_i m_ig`, `s=Aw`, and
`J(w)=N^{-1} sum_i max(r_i-s_i,0)^2`.

`lambda_service=0` and exploration `epsilon=0`; there is no extra regularization.
Operational arrival is frozen as `a_i=min(r_i,s_i)`, except explicitly excluded
clients receive zero. With epsilon zero, the exploration vector (implemented as a
point mass on the empty group) has no effect.

Exact effective settings:

| Setting | Effective value | Origin |
| --- | --- | --- |
| Reference family | Empty group; every feasible singleton; eight independently keyed, shuffled resource-greedy maximal groups; deduplicated and sorted by `(size, IDs)` | `revision_capacity.build_reference_archive`, source default `random_passes=8` |
| Arithmetic | NumPy `float64`; seconds for timing, probabilities/service dimensionless | matched source |
| Initialization | Uniform exploitation weights over all reference groups | `planner.solve_archive_mixture` default |
| Iteration limit | 1,000 | `solve_capacity_reference` source default |
| Stop rule | simplex first-order gap `max(0, grad(J)^T w - min_g grad(J)_g) <= 1e-8` | source defaults and matched solver |
| Initial step | 100 | matched source constructor |
| Line search | projected-gradient Armijo; shrink 0.5; Armijo coefficient `1e-4`; accept with additive `1e-15`; minimum step `1e-14` | matched source |
| Backtracking limit | no integer cap; repeatedly halves while step is at least `1e-14` (at most 54 tried steps starting at 100); failure raises and aborts the run | matched source |
| Simplex projection | sort descending, find last positive active component, subtract threshold, clip at zero, renormalize | `planner.project_probability_simplex` |
| Nonconvergence | returns the finite retained iterate with `converged=false`; records iterations and the final first-order gap as `first_order_residual`; an objective increase over initialization by more than `1e-10` raises | matched source |
| Simplex checks | component floor `-1e-10`; absolute sum tolerance `1e-9` | matched source |
| Dispatch feasibility tolerance | `1e-12` seconds for upload-window and service-deadline comparisons | `revision_deadline.TOLERANCE` |
| Witness numerical tolerance | `1e-9` | `verify_reference_witness` source default |
| Positive-support threshold | probability `>1e-12` | `verify_reference_witness` source default |
| Deadline resources | horizon 3,600 s; deadline 5 s; serial-upload window 1.5 s; count limit 3 | all three final configs |
| Scheduler reserve / post-search allowance | 0.740 s / 0.005 s | final configs and run records |
| Search watchdog | `max(0, reserve - elapsed_before_search - allowance)` | matched scheduler source |

Reference feasibility includes candidate membership, count, serial upload, and
`metadata + scheduler + max(compute) + sum(upload) <= 5 s`. The scheduler uses the
whole 0.740-s reserve while within budget; after an overrun its verification time is
the measured elapsed time plus the 0.005-s allowance. These solver, feasibility, and
witness tolerances are distinct and should not be collapsed into one “epsilon.”

## Baseline implementations

Every native proposal passes through the same deterministic, priority-preserving
feasibility scan. It considers each proposed client once and keeps an extension only
if the canonical group satisfies membership, count, 1.5-s upload, and 5-s completion
constraints. It does not apply random repair or a second admission procedure.

### Random feasible

The policy sorts current candidates, applies a domain-keyed per-round NumPy shuffle,
then performs the shared scan. It is stateless except for its root seed and decision
counter, requests no reports, and is not uniform sampling over feasible subsets.

### FedCS adaptation

It requests current compute and upload duration from every nominally available
client: two float64 values, 16 bytes plus the common zero-byte header. Starting with
`theta=0`, it repeatedly minimizes `upload_i + max(0, compute_i-theta)`, breaking
ties by client ID, and updates `theta=max(theta,compute_i)`. Downlink distribution
and server aggregation are zero because the common replay has no downstream profile
and the simulator models immediate server aggregation. There is no cross-round
reward state; failure does not affect later priority. This is a source-equation
adaptation, not the older local `FedCSGreedyPlanner` and not an exact reproduction.

### Oort/FedScale port

Effective constructor defaults in the hash-matched final source are: initial
exploration 0.9, decay 0.98 per decision, floor 0.3, round threshold 30, duration
penalty exponent 2, reward clipping quantile 0.9, cutoff multiplier 0.05, sample
window 5, pacer step 20, and pacer delta 5. No blacklist is implemented in the
executed class. Thus the audit's “blacklist disabled (maximum fraction 0.3 if
enabled)” describes the pinned upstream/default audit, not an executable local
parameter.

Cold reward is client example count and cold duration is declared compute plus
upload. Played-client exploitation score is normalized clipped reward plus
`sqrt(0.1 log(round)/timestamp)` and, beyond the preferred duration percentile, is
multiplied by `(preferred/duration)^2`. Exploitation samples without replacement
proportional to scores from the cutoff pool. Exploration samples without replacement
from the top `5*explore_len` cold candidates, proportional to duration-adjusted cold
reward; explored clients precede exploited clients in the proposal. Accepted
feedback sets reward to `n*RMS(loss)`, duration, count, and timestamp. A failed
invitation receives the current round's mean accepted reward (zero if none), advances
count/timestamp, and leaves the unexplored set. No pre-decision report is charged;
accepted second-moment loss/duration or failure status is post-outcome feedback.
The port replaces global RNG/string assumptions and uses upload-only communication.

### Power-of-Choice (`pow-d`)

With `K=3`, `d=min(2K, available)=min(6,available)`. Candidates are drawn without
replacement using probabilities proportional to genuine local training-example
count. Each sampled client performs a forward-only pass over all local training
examples and uploads one float64 (8 bytes plus the zero-byte header) containing the
current full empirical mean loss under the round-start model. The policy proposes
the highest losses; exact loss ties preserve the seeded draw order. It has no
outcome-feedback state. The downstream model payload is recorded but has no charged
duration because downstream bandwidth is unavailable. This is a paper-equation
adaptation.

### FedFair3 selection-only adapter

The implemented base is `n_i * cached_RMS_i`, with cold RMS 1. If declared duration
exceeds 5 s it is multiplied by `(5/duration)^beta`, `beta=2`. Otherwise the local
resource proxy is `(1/computation_multiplier)*n_i/(1*(compute+upload))`, applied only
after a prior dispatched invitation; cold clients use factor 1. Utilities are
normalized and `K` clients are sampled without replacement with an isolated keyed
RNG. Exact sampling ties follow sorted client-ID construction and the RNG draw.
Every invitation increments history; only accepted genuine reports refresh RMS.
There is no fresh pre-decision report.

The audit also discusses the paper's `q=2` aggregation exponent. That coefficient is
not an executed selector coefficient: paper q-fair aggregation was deliberately
omitted, and every arm used accepted-only example-weighted FedAvg. The code's
`energy_proxy=1` is a separate resource proxy. The arm is therefore a selection-only
adapter, not a complete FedFair3 reproduction. Baseline numeric settings are the
same on FEMNIST and Shakespeare; dataset-specific example counts, losses, compute,
uploads, model/report payloads, and calibration values naturally differ.

## ACO--GA exploratory pilot

This post-study pilot used alpha 0.5, controlled dropout mean 0.3, 48 opportunities,
two paired blocks (`720xx`, `721xx` seed families), and both FEMNIST and Shakespeare.
Its three arms were original direct GA, constructive offspring without pheromone,
and ACO--GA. Test evaluation was disabled.

- Pheromone is stored for every unordered **client pair**, initialized to 0.5 at the
  start of every opportunity. It does not persist across rounds. Bounds are [0.1,1].
- The code has no separately configurable textbook pheromone or heuristic exponents;
  both enter multiplicatively to the first power. Reporting other exponents would be
  invented.
- A constructive extension must be feasible and have positive marginal gain above
  `1e-12`. Its heuristic is `marginal/(upload + compute/K + 1e-12)`. A positive-gain
  zero-cost limit receives the weighted mass equally among zero-cost choices.
- With a nonempty prefix, the trail factor is the mean pair pheromone between the
  candidate and prefix. Choice probability mixes 90% normalized trail-times-
  heuristic with 10% uniform mass over positive feasible candidates. Construction
  stops at K or when no positive feasible extension remains.
- Population is 24 with two elites. Each of 20 generations produces 11 ordinary-GA
  and 11 constructive offspring: exactly 50% of the 22 nonelite offspring are
  constructive. Original GA uses tournament size 3, uniform crossover probability
  0.9, per-bit mutation `1/m`, feasibility repair, persistent Pareto memory, and the
  mandatory greedy incumbent.
- After each completed generation, the three best distinct feasible population
  groups deposit. A group's deposit is its clipped fitness divided by
  `coverage_weight + sum(top K queue_i*p_i)`; a pair gets that value only if both
  endpoints are members, and deposits are averaged across the groups. Update is
  `tau <- clip(0.8*tau + 0.2*mean_deposit,0.1,1)`.
- The no-pheromone control keeps construction enabled but fixes its trail factor at
  one and performs no trail updates. It is therefore a heuristic constructive
  control, not “no ACO code.”
- Every declared fitness request counts, including cache hits; rejected raw GA
  proposals also consume a request. Cached groups avoid recomputation. Constructive
  feasibility probes are separately counted, while scored empty/extensions/final
  groups consume fitness requests. Limit is 1,500 requests, 20 generations, and the
  remaining 0.740-s scheduler watchdog. The final choice cannot rank worse than the
  greedy incumbent.
- Request budgets are equal but computation is not perfectly matched: construction
  adds feasibility checks and changes cache-hit/request patterns. Runtime is measured
  rather than forced equal. This limits causal attribution to pheromone alone.

The ACO manifest records source hashes `afbd08bf…` (ACO implementation),
`92e3e356…` (pilot runner), `9e74eb58…` (direct GA), and `c8cbd934…`
(scheduler). They match clean commit `719fcda`; the manifest did not itself store
that commit, software versions, CPU, OS, or architecture.

## Conflicts and unavailable fields

1. Historical CPU manufacturer/model, OS, and architecture are unavailable for all
   five artifact identities. ACO software versions are also unavailable.
2. The final manifests omitted the imported `planner.py` hash. Its exact content is
   recoverable from both recorded final-study Git objects, but public release should
   hash it explicitly.
3. The Oort audit mentions a disabled blacklist and an upstream maximum fraction of
   0.3. The executed local constructor has no blacklist parameter or logic; “disabled”
   is accurate operationally, but 0.3 is not an executed setting.
4. The FedFair3 audit's paper `q=2` pertains to omitted aggregation. It must not be
   presented as an implemented selector coefficient. The executed duration exponent
   is `beta=2`; the resource denominator proxy is fixed to one.
5. The ACO worktree commit is a hash-based reconstruction, not a commit recorded at
   execution. The pilot also did not hash its environment input.
6. The combined FEMNIST root is an aggregation reference, not a third execution and
   not a duplicate set of run directories.

## Paper-ready supported text

**Execution environment.** The original and extension FEMNIST studies and the
Shakespeare study recorded Python 3.10.12, PyTorch 2.0.1+cpu, NumPy 1.26.4, and
PyYAML 6.0.4. Runs used two PyTorch intra-op threads, one inter-op thread, zero
DataLoader workers, and sequential plan execution. The historical CPU model,
operating system, and architecture were not recorded and therefore cannot be stated
as verified final-run metadata. The ACO pilot recorded the same thread/worker
configuration through its run configuration and hash-matched runner, but did not
record package versions or host hardware/OS.

**Capacity reference.** The operational target reference minimized the mean squared
positive shortfall over a bounded family containing the empty group, feasible
singletons, and eight seeded resource-greedy groups. A float64 projected-gradient
solver used uniform initialization, at most 1,000 iterations, Armijo backtracking
from step 100, and a simplex first-order residual tolerance of `1e-8`. This reference
used neither service regularization nor exploration mixing. Operational arrivals
were capped by predicted reference service; this witness is a bounded-family
feasibility construction, not a guarantee that the direct GA attains the target.

**Baseline fidelity.** All baselines used one shared priority-preserving feasibility
adapter, but they are labeled adaptations rather than exact reproductions. Random
used a seeded feasible scan; FedCS used its incremental compute/upload priority with
zero downlink and aggregation time; Oort ported the audited FedScale selector and its
failure imputation; Pow-d sampled up to six clients proportional to examples and
queried current full empirical loss; and FedFair3 implemented only resource/history-
aware selection while retaining common accepted-only FedAvg.

**ACO pilot.** The exploratory hybrid replaced half of each generation's nonelite
offspring with feasible constructive groups. Within each opportunity it maintained
bounded pair pheromones and mixed pheromone-weighted resource-normalized marginal
gain with 10% uniform construction. Pheromones reset every opportunity, the three
best distinct groups reinforced pairs after each completed generation, and the
original greedy incumbent was retained. Because construction changes feasibility-
check and cache behavior even under an equal request cap, the pilot does not isolate
trail influence under exactly equal computation.
