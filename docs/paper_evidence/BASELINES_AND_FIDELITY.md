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

## Extended baseline comparison

The `--extended-baselines` study pairs the four adapters below, Pow-d, FedFair3-S, Row D and accepted-credit greedy on the existing FEMNIST and Shakespeare conditions. Each block shares the training partition, initial model, replay mapping, resource limits, client shuffle and hidden dropout outcomes. Method-specific report and feedback costs are charged to the shared uplink. The proposal comes from each selector's own objective. The simulator scans that proposal in order and records the resulting invitations and rejection reasons. All arms use accepted-update, example-weighted FedAvg.

| Method | Behavior retained | Reports and replay adaptation |
|---|---|---|
| FedCSGA | Max-normalized sample count × previous loss and inverse computation time, equally weighted. Fixed-size genetic search with 30 chromosomes, 30 generations, tournament size 3, and group fitness multiplied by mean invitation-history decay with gamma 0.03. | 24 report bytes for sample count, cached training loss, and replay compute time. Mean loss is returned in 8 additional bytes on accepted updates. Admission determines invitation history. The replay and common optimizer replace native Flower and per-client training tiers. [Author source](https://github.com/nclabteam/FedCSGA/blob/7e3563993513e809e9be521fe2b1d2dc908f6f9f/fedcsga/selection.py) |
| DivFL | Greedy Euclidean facility location on cached client gradients. A client's cache refreshes after its accepted local training, including distances to other cached clients. | Clients entering without a cached report send a raw final-classifier gradient probe. Accepted clients return another probe at the locally trained model. The adapter uses deterministic eager greedy for the author's lazy greedy objective, the common optimizer, and final-layer probes in place of full gradients. [Author source](https://github.com/melodi-lab/divfl/blob/4a5b80df85a72b97751ce1130ee5c7d76a2c1540/flearn/trainers/fedbase.py) |
| RBCS-F | Per-client contextual ridge estimates with optimistic lower confidence bounds, invitation-debt queues, and the threshold search over maximum predicted exchange time. | One float64 CPU-capacity proxy is charged per available client. Replay provides upload time and the server derives cold start from the preceding invitations. The time observation for accepted clients is modeled compute plus own upload. Ridge and exploration are 1 and 0.1. The replay uses a target of half the nominal per-client invitation share and timing weight 1. [Algorithms 1–2](https://arxiv.org/html/2011.01783v5) |
| LongFed | Greedy squared-Euclidean coverage with paired invitation queues for the similarly distributed client with the largest selection-rate gap. The coverage weight is 0.8, the neighbor threshold is 0.3, and the allowed selection-rate difference is 0.01. | Available clients bootstrap missing final-layer gradient proxies with charged reports. Later, pairwise distances refresh only for pairs whose round-start probes return with accepted updates. This replaces the all-client training warm-up. Aggregation uses the common example weights in place of gradient-coverage weights. [Equations 3–5, 13, 19 and 22](https://arxiv.org/pdf/2405.13584) |

The gradient adapters charge the initial probes as metadata and include feedback-probe compute and tensor bytes in each invited client's reservation. Their raw float32 reports contain 31,992 bytes for FEMNIST and 34,056 bytes for Shakespeare. Published model and probe calibrations are held fixed across arms in this study. RBCS-F and LongFed are paper-based replay adaptations. Any conclusions apply to these implementations and the shared resource protocol.

The source-based ports reference MIT-licensed code. Copyright (c) 2026 Ghani Haider, Majid Kundroo, Leo Zhang, Jinchul Choi, Taehong Kim. Copyright (c) 2022 Melodi Lab @ The University of Washington. [FedCSGA license](https://github.com/nclabteam/FedCSGA/blob/7e3563993513e809e9be521fe2b1d2dc908f6f9f/LICENSE) · [DivFL license](https://github.com/melodi-lab/divfl/blob/4a5b80df85a72b97751ce1130ee5c7d76a2c1540/LICENSE)

> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.
