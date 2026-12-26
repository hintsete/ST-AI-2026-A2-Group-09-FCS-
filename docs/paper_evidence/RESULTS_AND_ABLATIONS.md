# Results and ablations

The full numbers—not selected examples—are in:

- `tables/all_methods_femnist.md`: nine methods x six conditions, 20 blocks;
- `tables/all_methods_shakespeare.md`: the corresponding Shakespeare matrix;
- `tables/paired_comparisons_femnist.md` and
  `tables/paired_comparisons_shakespeare.md`: every frozen external and ablation
  contrast with effect, interval, W/T/L, raw exact Wilcoxon p and frozen Holm p.

## Compliance and descriptive performance

Both matrices completed 1,080/1,080 runs. All direct dispatches passed implemented
count, upload and modeled-deadline checks; all invited deadline-miss and nonempty-round
overrun rates were zero for every method. Row D's mean recorded scheduler time across
conditions was **3.37–3.49 s per 48-opportunity FEMNIST run** and **4.58–4.93 s per
Shakespeare run**. The external adapters' condition means ranged from **0.002–0.020 s**.
Within matched conditions, Row D took **208–216×** as long as the selection-only
FedFair3 adapter on FEMNIST and **263–274×** on Shakespeare. These ratios divide
condition means from Tables IX–XII. The historical GA timer started after similarity
construction and ended before archive maintenance. Baseline timing covered the policy
decision. [FEMNIST table](tables/all_methods_femnist.csv) · [Shakespeare table](tables/all_methods_shakespeare.csv)

FEMNIST never reached sustained 10% validation accuracy in any method/condition/block
(all 0/20; restricted endpoint 49). Therefore it supplies neither faster-target nor
reach-rate evidence. Shakespeare target results are preserved in its all-method table;
conditional times must always be read together with reach counts.

## Row D versus external baselines

No Row-D final-test-accuracy or restricted-target contrast survived the frozen Holm
correction on either dataset. Favorable means and raw p-values remain descriptive.
There is no supported general improvement in accepted updates, examples, participation
coverage, convergence or accuracy.

Accepted-count Jain fairness is baseline- and condition-specific:

- **FEMNIST combined 20 blocks:** Row D exceeded the selection-only FedFair3 adapter
  at alpha/dropout 0.1/0.1 (+0.0270), 0.1/0.5 (+0.0175), 0.5/0.1 (+0.0236),
  0.5/0.3 (+0.0247), and 0.5/0.5 (+0.0219), all Holm-supported. The 0.1/0.3
  contrast (+0.0204) was not adjusted-supported (`p_Holm=0.0621`). Pow-d exceeded
  Row D at 0.1/0.3 (Row-D-minus-Pow-d -0.0198) and 0.1/0.5 (-0.0160), both supported.
- **Shakespeare 20 blocks:** Row D exceeded the selection-only FedFair3 adapter in
  all six conditions, effects +0.0231 to +0.0368, all Holm-supported. Pow-d exceeded
  Row D at 0.1/0.3 (-0.0239) and 0.1/0.5 (-0.0234), both supported.

These claims concern accepted-update Jain fairness including zero-count clients, not
selection fairness or full FedFair3. They do not establish that Row D is generally
fairest.

## Original FEMNIST, extension and combined interpretation

The original eight-block result was inspected before extending. Its exact signed-rank
resolution and the 60/60/36 families yielded no adjusted support. Twelve fresh blocks
were then fixed in advance with no significance-dependent stopping. The combined
20-block individual-observation analysis yielded the limited fairness and repair
findings above. It is valid as the disclosed combined study, but must not be presented
as an entirely outcome-blind confirmation. The frozen aggregate retains
extension-only analysis for readers who require the post-inspection component
separately; existing aggregate statistics and p-values were never averaged.

## Ablations

- **B-A (accepted versus invitation credit):** accounting mechanics changed, but no
  consistent Holm-supported downstream learning advantage emerged.
- **C-B (repair versus rejecting infeasible offspring):** feasible-offspring yield
  rose in all six FEMNIST conditions by 0.0909--0.0920 and all six Shakespeare
  conditions by 0.0932--0.0948; every block favored repair and every contrast was
  Holm-supported. This is strong search-mechanics evidence, not learning evidence.
- **D-C (persistent memory):** memory changed initialization and added overhead, but
  produced no adjusted downstream advantage. On Shakespeare C/D executed the same
  groups throughout the matrix; the observed memory-fitness effects do not justify a
  learning claim.

## Paper-ready result paragraph

Across separate 20-block FEMNIST and Shakespeare evaluations (1,080 completed runs
per dataset), all methods recorded zero modeled invited deadline misses and zero
nonempty-round overruns. The full direct-GA scheduler improved accepted-count Jain
fairness relative to a selection-only FedFair3 adapter in five of six FEMNIST and all
six Shakespeare conditions after the frozen Holm correction, but Pow-d was fairer in
two high-heterogeneity Shakespeare and two corresponding FEMNIST conditions. Repair
reliably increased feasible-offspring yield in every condition on both datasets,
whereas persistent memory did not yield an adjusted downstream gain. No final-test
accuracy or sustained-target advantage survived multiplicity correction. Row D's
historical scheduler timer recorded 3.37–4.93 seconds per 48-opportunity run, about
208–274× the corresponding FedFair3 selection-only condition means.

## Balanced conclusion

The evidence supports a bounded implementation claim: fresh final-head gradient
coverage, accepted-service accounting, feasibility repair and persistent search can
be combined in a directly dispatched, resource-audited scheduler. The clearest
benefits are repair's search feasibility and condition-specific fairness over a
selection-only adapter; neither establishes universal fairness or learning
superiority. Accuracy, convergence and successful-contribution gains remain
unsupported, while scheduler cost and witness-validity limitations are real. The
study therefore motivates independent future work but does not support novelty,
hard-real-time, queue-stability, convergence, or general state-of-the-art claims.
