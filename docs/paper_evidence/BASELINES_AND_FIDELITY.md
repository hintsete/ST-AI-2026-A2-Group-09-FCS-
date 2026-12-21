# Baselines and fidelity

Every method uses the same physical feasibility adapter, canonical upload order,
hidden outcomes, accepted-only example-weighted FedAvg and paired exogenous state.
The adapter consumes the method's proposal order and admits only count/upload/deadline
feasible extensions. None is claimed to be a byte-for-byte reproduction.

|Method|Implemented behavior|Reports/feedback|Fidelity limit|
|---|---|---|---|
|Random|Isolated random permutation and one-pass feasible scan; not uniform over feasible subsets.|None.|Exact project control under this contract.|
|FedCS|Paper incremental finish-time/resource ordering, stopped by common constraints.|Two float64 resource values plus header; no learning feedback.|Source-equation adaptation; no verified author repository, downlink unavailable, server aggregation compute set to zero.|
|Oort|Port of FedScale/Oort utility and exploration controls; cold start by examples/duration.|Accepted reward `n_i*sqrt(mean loss^2)`; failed invitations get round mean duration; accepted outcomes update state.|Port/adaptation of FedScale `7ec441...` and Oort `05a3...` (Apache-2.0), not native deployment.|
|Pow-d|Sample `d=min(2K,pool)` and rank sampled candidates by current full local loss.|Full training-partition loss report from eligible clients; no cross-round feedback.|Paper-equation adaptation; report cost is explicitly charged.|
|FedFair3 adapter|Selection score from the paper's resource/fairness equations, cold RMS 1 and invitation history.|Resource/fairness report; history updates on invitations.|**Selection-only** adaptation: no q-fair aggregation and no verified official code. Do not claim comparison against full FedFair3.|
|Rows A--D|Fresh final-head coverage plus queue/completion service, direct GA.|All method reports and hidden outcome updates described in the method file.|Proposed implementation, not historical Phase 4/5 mixture.|

Rows isolate mechanisms: A uses invitation credit, no repair, no memory; B changes to
accepted credit; C adds deterministic capacity repair; D adds persistent Pareto
memory. The same direct GA/greedy incumbent otherwise applies.

Primary provenance: FedCS (Nishio and Yonetani, arXiv:1804.08333), Oort (Lai et al.,
OSDI 2021), Pow-d (Cho et al., AISTATS 2022), FedFair3 (Javaherian et al.,
arXiv:2401.16350). Exact citations and verification flags are in
`VERIFIED_REFERENCES.bib`. The frozen detailed implementation audit had SHA-256
`a1a87d7a8b6bd14a4f711a2fe14a8d52bf19dcaf1aae9863983de72d51ed265b`;
the development audit document is intentionally not part of the public tree.
