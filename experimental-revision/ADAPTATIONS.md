# Adaptations and corrections

## Rules shared by every method

- Same clients, data split, initial model, traces, actual uploads, dropout and local shuffles within a block.
- Each method ranks the online clients. One pass over that ranking admits every client that still fits K, the upload
  window and the deadline. A method's own choice comes first, then the rest by its own score.
- Reports needed before selection cost simulated time on the shared uplink.
- The full 0.74 s scheduler reserve is always charged, so results do not depend on the computer. Actual scheduler
  time is stored separately, and rounds that exceed the reserve are counted.
- Updates that would be rejected are not trained, because they are never used.

## Added baselines

| Method | Kept from the source | Changed here |
|---|---|---|
| FedCSGA (official code, MIT) | fitness, population 30, 30 generations, tournament 3, gamma 0.03, equal weights, initial loss 20 | GA picks among online clients; system score uses planned compute time; ranking completed for the shared pass |
| RBCS-F (arXiv 2011.01783) | bandit time estimate, exploration 0.1, queue rule, Algorithm 1, credit for *selection* | guaranteed rate is 0.75 K/N, the source's ratio (0.15 with 8 of 40); V = 20, the middle of its tested values; a failed client's time is not observed |
| LongFed (arXiv 2405.13584) | greedy objective, both queues, V = 0.8, epsilon = 0.3, delta = 0.01 | final-layer probe gradients instead of full gradients; sums run over online clients; no full-participation first round |
| DivFL (ICLR 2022) | greedy facility location on gradient distance | fresh final-layer probe gradients, as for our method, instead of stale full gradients; ordinary FedAvg weights |

LongFed's epsilon bounds a squared distance between full gradients. Final-layer gradients have another scale, which also
changes during training. Every LongFed run now records how many client pairs fall below epsilon and how many clients have a
reference client, for raw and for unit-length gradients. `method_options: {longfed: {unit_similarity: true}}` applies
epsilon to unit-length gradients. The default is the literal reading; the choice is made once, from the pilot.

## Corrections

| Issue in the current code | Handling |
|---|---|
| FEMNIST analysis read blocks 1-8 of 20 | Fixed in `femnist_evaluation.py`. The published tables came from a removed script that used all 20. |
| Oort never exploited clients again after a round in which every invited client failed | Corrected in the new variant; the original class keeps its behaviour |
| FedFair3-S boosted clients that had *already* been invited (literal Eq. 5) | New default boosts clients not yet invited, as its text says; the Eq. 5 reading is available as `fedfair3_eq5` |
| Pow-d could leave capacity unused | All polled clients stay in the ranking |
| FEMNIST probe time was measured on the running computer | Fixed documented value |
| GA's last generation was created but never scored | Scored in the new search; without that change it returns the original's groups (tested) |

## New modelling choices

- **Deadlines.** Upload window = K x a quantile of trace upload times: 75% loose, 50% moderate, 25% tight.
  Deadline = window + training time on a 90th-percentile device + 0.74 s + 1.5 s for reports.
- **Miss rates can be higher under the loose level.** It admits slower clients and more uploads, whose times vary more,
  while the fixed allowances stay the same. Report this as found; do not present "loose" as "fewer misses".
- **Number of clients.** 300. A 100-client version was considered before any real run and rejected, because it left the methods no real
  choice in about half of the rounds (README.md). The runtime benchmark uses 50, 100, 200, 300 and 500.
- **FEMNIST size.** 300 natural writers for 300 simulated clients, the published study's one-to-one ratio.
- **Trace mapping.** Each partition assigns 300 different availability traces, upload tests and devices, drawn again per partition.
  About 120 of 300 clients are never eligible: never online at a round start, or too slow alone.
- **Partitions.** Per-class Dirichlet split. Clients below 20 examples are topped up from the largest client, because
  redrawing until all are large enough does not work at alpha 0.1. Moved examples are recorded.
- **CIFAR-10 timing** is the FEMNIST reference time scaled by the models' multiply-accumulate counts.
- **Compute time does not vary between rounds**; the trace source gives no within-device variation.
- **Dropout tiers** are thirds of the clients and equal the published tiers at 50 clients.
