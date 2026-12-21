# Optional post-study ACO--GA pilot

This section is exploratory and optional; it must not be merged into the frozen main
method or its confirmatory families. The pilot used alpha 0.5/dropout 0.3, two frozen
blocks per dataset, 48 opportunities, and three arms: original GA, constructive
sampling without pheromone, and ACO--GA. It evaluated validation only; reserved test
data were never constructed/evaluated. All 12 genuine runs completed.

All three arms executed exactly the same groups in all 192 matched opportunities.
Thus accepted updates/examples, coverage, Jain fairness, failures, accounting,
validation trajectories, final loss and accuracy were exact within-block ties.
Constructive arms requested about three times as many fitness evaluations. Pheromones
changed limited construction summaries but never the winner; they added 0.131, 0.222,
0.293 and 0.157 scheduler seconds over the no-pheromone control in the four paired
dataset-block cases. With only two blocks, host timing is descriptive.

The bounded conclusion is negative: constructive sampling and pheromone learning did
not alter execution or downstream behavior in this unchanged search space. This is
not proof they can never help elsewhere and is not a reason to claim an ACO extension
in the main paper. Artifact:
`outputs/revision-aco-ga-pilot/revision-aco-ga-exploratory-pilot-v1/`; config SHA-256
`957f3760977a9a42ed939c2337409f644172d3eda12f862a004c12acc7bf29a8`.
