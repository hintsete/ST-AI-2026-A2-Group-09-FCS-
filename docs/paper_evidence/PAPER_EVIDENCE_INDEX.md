# Final paper-drafting evidence package

This non-destructive package was assembled from authoritative source/specifications,
frozen protocols, the combined 20-block FEMNIST artifact and the completed 20-block
Shakespeare artifact. It ran no training or model evaluation, changed no method or
statistical family, and did not alter historical artifacts.

## Modular package

- [`METHOD_AND_MATHEMATICS.md`](METHOD_AND_MATHEMATICS.md): event order, equations,
  direct GA, accounting, timing, information boundary, complexity, proof limits.
- [`DATA_MODELS_AND_RESOURCES.md`](DATA_MODELS_AND_RESOURCES.md): provenance,
  preprocessing, partitions, architectures, calibration and leakage controls.
- [`BASELINES_AND_FIDELITY.md`](BASELINES_AND_FIDELITY.md): exact local adapters and
  fidelity limitations.
- [`EVALUATION_AND_STATISTICS.md`](EVALUATION_AND_STATISTICS.md): frozen designs,
  endpoints, denominators, tests, correction and validity audit.
- [`RESULTS_AND_ABLATIONS.md`](RESULTS_AND_ABLATIONS.md): interpretation, ablations,
  paper-ready Results/Conclusion language.
- [`CLAIMS_AND_LIMITATIONS.md`](CLAIMS_AND_LIMITATIONS.md): claim-to-evidence checklist
  and unresolved facts.
- [`OPTIONAL_ACO_PILOT.md`](OPTIONAL_ACO_PILOT.md): separately labelled negative,
  validation-only post-study pilot.
- [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md): identities and read-only commands.
- [`VERIFIED_REFERENCES.bib`](VERIFIED_REFERENCES.bib): verified/flagged BibTeX.
- [`tables/`](tables/): complete Markdown and CSV tables.
- [`figures/`](figures/): editable SVG plots and Mermaid scheduling source.

## One-sentence evidence summary

Across separate 20-block matrices, deterministic repair consistently improved GA
feasible-offspring yield and Row D improved accepted-count Jain fairness over a
selection-only FedFair3 adapter in five of six FEMNIST and all six Shakespeare
conditions, but Pow-d was fairer in two conditions per dataset, no adjusted learning
advantage was established, and direct-GA scheduler overhead was much higher.

## Drafting rules

Do not invent a composite score, pool datasets/conditions, treat raw p-values as
Holm-adjusted support, infer equivalence from nonsignificance, or conceal the
post-inspection FEMNIST extension. Report the 24 Shakespeare reference-witness
invalidations and baseline-adaptation limits. The ACO pilot is optional exploratory
negative evidence, not part of the evaluated main method.

The public package is maintained with the implementation. Historical execution
identity must be taken from each run manifest, not inferred from the current commit.
