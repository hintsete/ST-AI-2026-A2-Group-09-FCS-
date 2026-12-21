# Executable-artifact release checklist

This checklist concerns a reproducible code/data/configuration release. A manuscript
or Overleaf ZIP is not the executable artifact release.

## Preserve exactly

- [ ] Tag or archive the final common behavior snapshot represented by Git objects
  `1b4ded11fdf75d39f200ecd893276762da069d23` and
  `1f89b397b0ed2c134a0bb30fb187780922235165`.
- [ ] Preserve every behavior file named in the original/extension/Shakespeare
  manifests and its SHA-256. Include the omitted imported dependency
  `src/fcs/planner.py` with SHA-256
  `59483ea303a8a4bed89113ef819223bacdd5740f156a14de11e99417b5059d27`.
- [ ] Preserve the ACO worktree source represented by reconstructed commit
  `719fcda`, including:
  - `revision_aco_ga.py` `afbd08bfa1ec9d12fef6e553f5e5146a75325f47edb1e000e4d963eaf7514465`
  - `revision_aco_ga_pilot.py` `92e3e3560ffce8626aedf1bab42c50690128160a2b55d770e3e8afcd3dd66973`
  - `revision_ga.py` `9e74eb586918c40e4cf652b8b9ef0370afbc90ad0917fa5636ca630c4af9a796`
  - `revision_scheduler.py` `c8cbd934f40e86a04f0766404c6aa36a16bc99c32b9f79dca2397026d2c01786`
- [ ] State that the ACO commit association was reconstructed from hashes; the
  execution manifest itself did not record a Git HEAD.

## Frozen configurations and protocols

- [ ] `configs/revision_final_evaluation.yaml`, SHA-256
  `63c69b0bd9fc627cd8f3b936ab713f43aa0f63d6a20e80ed343841795079e7c1`.
- [ ] `configs/revision_final_extension_12block.yaml`, SHA-256
  `83cef4d1d4e9d71e6ad30c0326792e7675ebaa4afb23283121841c0b5097a5bf`.
- [ ] `configs/revision_shakespeare_final_evaluation.yaml`, SHA-256
  `c02be7d08d3209a4f1f2750340f7c420c88410c72456ddc2c78cc66f2787a7c8`.
- [ ] `.worktrees/aco-ga-pilot/configs/revision_aco_ga_pilot.yaml`, SHA-256
  `957f3760977a9a42ed939c2337409f644172d3eda12f862a004c12acc7bf29a8`.
- [ ] Original final protocol, SHA-256
  `0cb30bb4a8784971b574e3fceb77ed744c6bf4ce20b6b9ec64985327996d23fe`.
- [ ] Extension protocol, SHA-256
  `3d176ff7a72c000210c2252dd0e8e232804e31718cacb135d75191a70353297b`.
- [ ] Shakespeare protocol, SHA-256
  `f09a9777273b3f1c9bdec602bb6451d23d711cb9a215d0c18fc1381ef503ef9a`.
- [ ] ACO protocol, SHA-256
  `9b7f553c4fa16e3412338ca9a68ebd8e26c089a73bac587b9a1205bdd88f309a`.
- [ ] Preserve `docs/REVISION_BASELINE_SOURCE_AUDIT.md` and
  `docs/REVISION_ACO_GA_ADAPTATION.md`, clearly labeled as documentation rather
  than execution identity.

## Data and environment identity

- [ ] Release or provide acquisition/preparation instructions for the processed
  FLHetBench replay with SHA-256
  `4edbe6990ec92703dd57935ecc436456d9d4da6a2a9b0d66c35fe8723813db5c`.
- [ ] Preserve the upstream revision
  `633c07138b0cfb1dc2e65c5c8462993a5a7bfb14` and the four raw-input hashes stored
  in FEMNIST `run.json` files. Respect the existing licensing caveat; do not
  redistribute raw files without authority.
- [ ] Preserve prepared FEMNIST manifest/payload, both partition manifests, and
  their exact hashes from the final plans.
- [ ] Preserve prepared Shakespeare manifest/payload, both partition manifests,
  and readiness manifest with hashes from Shakespeare `plan.json`.
- [ ] Preserve every seed block and per-run environment mapping. The replay input
  is constant, but mappings intentionally vary by paired block.
- [ ] Add the environment input SHA-256 to any public ACO manifest supplement. The
  historical ACO manifest recorded only its path and mappings, so label a later hash
  as supplementary rather than historically recorded.

## Imported defaults that must ship

- [ ] `revision_capacity.py` plus `planner.py`: objective, float64 projected-gradient
  solver, 1,000 iterations, `1e-8` gap, line-search constants, eight random-greedy
  reference passes.
- [ ] `revision_deadline.py`: 1e-12-second feasibility tolerance and payload-rate
  convention.
- [ ] `revision_scheduler.py`: witness tolerances, support threshold, scheduler
  budget, dispatch fallback, and persistence switches.
- [ ] `revision_baselines.py`: all baseline constructor defaults and report/feedback
  semantics. Do not rely on YAML alone; Oort, Pow-d, and FedFair3 settings are source
  defaults.
- [ ] `revision_ga.py`: population 24, generations 20, tournament 3, crossover 0.9,
  elites 2, request cap 1,500, mutation `1/m`, repair and incumbent rules.
- [ ] `revision_accounting.py`, `gradient_coverage.py`, `revision_outcomes.py`, and
  dataset-specific runners/loaders named in the manifests.

## Execution records and outcomes

- [ ] Preserve original FEMNIST `manifest.json`, `plan.json`, `aggregation.json`, and
  all 432 run directories.
- [ ] Preserve extension FEMNIST equivalents and all 648 run directories.
- [ ] Preserve combined FEMNIST manifest/aggregate as a referencing aggregate; do
  not copy or relabel it as a third 1,080-run execution.
- [ ] Preserve Shakespeare manifest/plan/dropout audit/aggregate and all 1,080 runs.
- [ ] Preserve ACO manifest/plan/aggregate and all 12 runs, including the six
  byte-for-byte copied, preexisting verified FEMNIST completions identified by the
  pilot manifest.
- [ ] Retain final-test semantics: once at the completed final checkpoint for the
  final studies; disabled for the ACO pilot.
- [ ] Publish hash manifests for large artifacts, plus a verifier that detects
  missing, changed, duplicate, and incompatible run identities.

## Runtime environment

- [x] Final-study software versions are recorded: Python 3.10.12, PyTorch 2.0.1+cpu,
  NumPy 1.26.4, PyYAML 6.0.4.
- [x] Thread/worker settings are recorded or source-matched: intra-op 2, inter-op 1,
  workers 0, sequential plan iteration.
- [ ] ACO software versions were not historically recorded. Do not fill them from
  another study; mark them unavailable.
- [ ] CPU manufacturer/model, OS, and architecture were not historically recorded.
  Do not substitute current-host values. If a future reproduction records them,
  label those values as reproduction-host metadata, not original-run metadata.
- [ ] Freeze a public dependency lock/environment export compatible with the
  recorded versions. This would support future reproduction but cannot retroactively
  prove unrecorded host details.

## Baseline disclosure

- [ ] Use “adaptation” or “port/adaptation,” never exact reproduction.
- [ ] Oort: report executed defaults; say blacklist logic was absent. Keep upstream
  maximum-blacklist fraction 0.3 in an audit note only.
- [ ] Pow-d: disclose `d=min(2K,pool)`, example-weighted sampling, full empirical
  loss report, and uncharged downstream bandwidth.
- [ ] FedFair3: label selection-only; disclose prior-invitation proxy, cold RMS 1,
  beta 2, and omitted q-fair aggregation. Do not present paper `q=2` as an executed
  selector coefficient.
- [ ] State that all native proposals pass through the common feasibility scan.

## Reproduction entry points

Before public release, document commands that consume the frozen configs and write
to fresh output roots. Never suggest overwriting the historical roots. Include a
read-only identity-check command before execution and a separate aggregation command
after verified completion. Commands should set `PYTHONPATH=src` (or install the exact
package) and verify the imported `fcs` path. The release must explain that methods
and seeds are run sequentially by these runners while PyTorch may use two intra-op
threads.

## Remaining preservation gaps

- [ ] Historical CPU/OS/architecture: irrecoverable from inspected records unless an
  independently timestamped, study-specific log is found.
- [ ] ACO historical package versions and environment input hash: not recorded.
- [ ] Direct manifest hash for `planner.py`: absent; preserve reconstructed Git-object
  hash with the limitation stated.
- [ ] ACO execution-recorded commit/dirty status: absent; preserve the hash-matched
  Git object association as a reconstruction.
