# Reproducibility and identities

This package formats existing artifacts; it does not train, reevaluate test data or
recompute frozen statistical tests. `generate_assets.py` reads recorded observations,
computes requested descriptive means/sample SDs, and copies stored paired statistics.

## Completed artifacts

|Study|Completion|Manifest SHA-256|Aggregation SHA-256|
|---|---:|---|---|
|FEMNIST combined 20 blocks|1080/1080|`d0b043fc19972eed595c86fe3ce12a6c870b19d64691cbd0ab02a5db9325c7b3`|`ce276be1c485387589f94820e51887d6ee42f104dc752dc3ae75567916cc07de`|
|Shakespeare 20 blocks|1080/1080|`9948c2b380d1141aeff69bd4bb79ad25a0a759f2f9ce20f57492ea91dc43768f`|`0ebb7912c5610fa6b2e0cd5dcfbb18b0c367af9a54b97a31558f43d4a57c9dfe`|

FEMNIST original 8-block manifest/plan/aggregation:
`71ee44c...d9cd`, `19626640...f11c`, `9ea7efed...f38`. Extension 12-block:
`4b64f544...6e8`, `832987c4...ae0`, `05a98985...8c9`. The combined manifest records
`post_inspection_extension=true`, fixed total 20 and individual-observation
aggregation with duplicate/incompatibility rejection.

Frozen protocol/config hashes:

- method specification: `f6de0268...df7fe`;
- FEMNIST final protocol: `0cb30bb4...23fe`;
- Shakespeare final protocol: `f09a9777...ef9a`;
- FEMNIST config: `63c69b0b...e7c1` (original); combined manifest separately
  records its combination configuration identity;
- Shakespeare config: `c02be7d0...7a7c8`.

Artifacts embed imported package paths, source-file hashes, data hashes, seeds and
canonical configuration. Historical artifacts did not all claim the current commit;
use their embedded hashes rather than retroactively assigning repository HEAD.

## Read-only table regeneration from preserved artifacts

The checked-in CSV, Markdown, and SVG assets are the compact public evidence. If the
larger ignored historical artifact roots are also present locally, they can be
regenerated read-only with:

```bash
cd /home/hintsete_hilawe/FCS
PAPER_EVIDENCE_CACHE=/tmp/fcs-final-paper-cache MPLCONFIGDIR=/tmp/fcs-paper-mpl \
  .venv/bin/python docs/paper_evidence/generate_assets.py
sha256sum \
  outputs/revision-final-evaluation/revision-final-femnist-combined-20block-v1/{manifest.json,aggregation.json} \
  outputs/revision-shakespeare-final-evaluation/revision-shakespeare-final-50client-v1/{manifest.json,plan.json,aggregation.json}
```

Original training commands remain in the frozen protocols/manifests and are not
required to draft from this package. Do not rerun into existing roots. Package source
identity is the local documentation commit reported in `PAPER_EVIDENCE_INDEX.md`.
