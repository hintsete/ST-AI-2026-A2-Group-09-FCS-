# Authoritative method and mathematics

This package describes the evaluated **revised direct-GA scheduler**. It must not be
described as the historical Phase 4/5 execution-mixture method: the resource-reference
simplex is a nonexecuted accounting witness, while one GA-selected group is dispatched
directly. The frozen method contract had SHA-256
`f6de02687073b79485d91a19c618b9e3ab8ea94ce77215d17a0050e4fdfdf7fe`;
the development guideline itself is intentionally not part of the public tree.

## One-opportunity protocol

```text
snapshot model/state/replay; observe current eligibility e
add raw arrivals r_i = rho e_i
collect fresh training-only final-head probes and charge metadata time/bytes
normalize valid probes; freeze candidates C and similarity k
build resource-only feasible reference family; solve q_ref; freeze a_i=min(r_i,(Aq_ref)_i)
revalidate memory; construct deterministic greedy incumbent; run bounded direct GA
stop scheduler timer; recheck winner with measured time; fall back to best feasible incumbent/empty
dispatch one group; reveal hidden dropout/availability and train from identical model copies
accept finite on-time updates; apply example-weighted accepted-only FedAvg
atomically update ledgers, queue, completion estimator and memory; validate; log
```

The editable scheduling diagram is in `figures/server_scheduling_diagram.mmd`.

## Gradient representation and coverage

Client `i` evaluates the current model on a fixed training-only subset of
`min(16,n_i)` examples. If `h_i` is the flattened mean-cross-entropy gradient of the
final affine weight and bias, `v_i=h_i/||h_i||_2` for a finite nonzero gradient; a
finite zero gradient maps to zero and a nonfinite report is excluded. Similarity is

`k_ij = clip(max(0, v_i^T v_j), 0, 1)`.

For frozen valid candidate set `C` and group `S`,

`F(S)=|C|^{-1} sum_{i in C} max_{j in S} k_ij`, with `F(empty)=0`.

The outer client average is unweighted: example count and completion probability do
not appear in coverage. On a frozen matrix, `F` is normalized, nonnegative, monotone,
and submodular. This is final-head—not full-model—gradient coverage and is not a
learning-convergence guarantee.

## Accounting, operational reference, and estimator

With invitation `x`, acceptance `y`, and eligibility `e`, `y<=x<=e`. Raw requests,
accepted contributions and raw balance are

`r_i,t=rho e_i,t`, `R_i(T)=sum_t r_i,t`, `Y_i(T)=sum_t y_i,t`,
`B_raw,i(T)=R_i(T)-Y_i(T)`.

The resource-only reference family contains empty, feasible singletons, and eight
domain-seeded random-greedy feasible groups. It uses no gradient, queue, GA, or memory
score. With membership `M` and predecision estimate `p_hat`, `A_ig=p_hat_i M_ig`; the
deterministic projected-gradient/simplex solver minimizes

`N^{-1} sum_i max(r_i-(Aq)_i,0)^2` over `q` on the simplex.

It defines operational arrivals only:

`a_i,t=min(r_i,t,(Aq_ref)_i)`, `O_i(T)=sum_t a_i,t`,
`B_op,i(T)=O_i(T)-Y_i(T)`, `W_i(T)=R_i(T)-O_i(T)`.

The accepted-service queue is `Q_i(t+1)=max(0,Q_i(t)+a_i,t-y_i,t)`. Row A credits
invitations; Rows B--D credit acceptances. The completion estimator starts at `0.5`
and updates after a valid attempted outcome as
`p_hat_i <- 0.8 p_hat_i + 0.2 z_i`; acceptance has `z=1`, while controlled dropout,
availability failure and modeled deadline miss have `z=0`. Uninvited/probe-only
clients are excluded, and software/numerical failures abort rather than train the
estimator.

## Direct fitness, GA, repair and memory

The frozen direct objective is

`f_t(S)=V F_t(S)+sum_{i in S} Q_i(t) p_hat_i,t`, with `V=1`.

The GA uses sorted binary client genes, population 24, 20 generations, tournament 3,
uniform crossover probability 0.9, mutation probability `1/m`, two elites, and at
most 1,500 fitness requests. A deterministic feasible marginal-greedy incumbent is
always retained. Exact score ties prefer shorter modeled duration and then canonical
client-ID tuple.

Rows A/B reject infeasible offspring; Rows C/D repair them. Repair defines
`pi_i=V F({i})+Q_i p_hat_i` and density
`pi_i/(upload_i+compute_i/K+1e-12)`, then removes clients until feasible by ascending
density, ascending importance, descending upload, descending compute, and client ID;
it never refills. Row D additionally maintains a 128-group Pareto archive under
coverage, expected queue service and duration. Groups are intersected with current
candidates, repaired/rejected, revalidated and rescored; prior scores are never
reused. Twelve of 24 initial slots use valid memory when available.

## Feasibility, timing and information boundary

For canonical serial-upload order,
`d(S)=max_{i in S} T_compute,i + sum_{i in S} T_upload,i`. Planned feasibility
requires current candidates, `|S|<=K=3`, upload sum `<=W=1.5 s`, and

`T_meta + T_sched,reserve + d(S) <= D=5 s`,

where `T_meta=max_i T_probe_compute,i + sum_i T_probe_upload,i`. After planning, the
measured scheduler time replaces its `0.740 s` reserve and the group is checked again.
The reserve was frozen as the next 0.005 s above `1.25` times a five-state calibration
maximum (`0.589865 s`); three held-out states had maximum `0.462250 s`. It is a host
calibration, not a hard-real-time guarantee.

Available before selection: current eligibility, fresh valid training probes,
declared examples/resources, ledgers, queue, pre-outcome `p_hat`, model state and
revalidated memory identities. Hidden until dispatch: controlled dropout, future
availability, acceptance, trained updates/losses, validation/test outcomes and future
states. Only accepted genuine updates enter FedAvg; validation/test data never enter
selection.

## Complexity and proof boundary

For `m=|C|`, probe dimension `d`, population `P`, generations `G`, GA request budget
`B_GA`, distinct groups `U`, group cap `K`, memory size `L`, reference groups `M`,
clients `N`, reference iterations `I`, and line-search bound `B_ls`:

- representation/similarity: `O(md+m^2d)` time, `O(md+m^2)` memory;
- one cached group score: `O(mK+K)`; naive greedy: `O(m^2K^2)`;
- conservative GA: `O(B_GA m^2 + U mK + GP(m+log P))`, cache `O(Um)`;
- memory revalidation/Pareto/crowding: `O(LmK+U^2+U log U)`;
- reference solve: `O(I B_ls(NM+M log M))`, memory `O(NM)`.

The code establishes frozen-round coverage properties, terminating removal repair,
modeled dispatch feasibility and accepted-only aggregation. It does **not** prove
queue stability, estimator calibration, GA global optimality, hard real-time service,
accuracy improvement, convergence speed, novelty, or state-of-the-art superiority.
