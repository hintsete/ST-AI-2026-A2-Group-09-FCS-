# FEMNIST assignment benchmark

Mode **assignment**. 30 independent paired seeds, 48 rounds per run. Validation target **10.0%** across 3 consecutive validations.

## Genuine FEMNIST training

| Method | Reached target | Mean final accuracy | Mean restricted hours | Median scheduled hours among hits | Median active seconds among hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| random_fedavg | 1/30 | 5.944% | 47.833 | 43.000 | 39.215 |
| fedcs_greedy | 5/30 | 5.804% | 46.167 | 38.000 | 27.248 |
| archive_no_ga | 1/30 | 5.838% | 47.833 | 43.000 | 38.734 |
| archive_ga | 1/30 | 5.860% | 47.833 | 43.000 | 39.186 |
| capacity_utility | 2/30 | 5.888% | 47.500 | 40.500 | 34.311 |
| capacity_fixed_probability | 2/30 | 5.626% | 47.567 | 41.500 | 39.551 |
| capacity_invitation_history | 1/30 | 5.757% | 47.833 | 43.000 | 39.022 |

Timing medians describe the runs that reached the target. Misses are retained in the run records.
Restricted time caps follow-up at 48 scheduled hours. A miss contributes the cap.
GA improved its starting archive objective in 64 of 1440 genuine replay rounds.

## Participation

| Method | Eligible | Individually feasible | Invited | Accepted | Attempt Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| random_fedavg | 4618 | 3421 | 2719 | 1695 | 0.2108 |
| fedcs_greedy | 4618 | 3421 | 2748 | 1709 | — |
| archive_no_ga | 4618 | 3421 | 2581 | 1621 | 0.2055 |
| archive_ga | 4618 | 3421 | 2579 | 1635 | 0.2053 |
| capacity_utility | 4618 | 3421 | 2512 | 1584 | 0.2073 |
| capacity_fixed_probability | 4618 | 3421 | 2499 | 1547 | 0.2500 |
| capacity_invitation_history | 4618 | 3421 | 2466 | 1542 | 0.2096 |

### Operational targets

| Method | Raw demand per seed | Operational demand per seed | Withheld per seed | Mean worst operational shortfall | Exact rounds |
| --- | ---: | ---: | ---: | ---: | ---: |
| capacity_utility | 15.393 | 11.084 | 4.309 | 0.499 | 1440 |
| capacity_fixed_probability | 15.393 | 11.077 | 4.316 | 0.518 | 1440 |
| capacity_invitation_history | 15.393 | 11.009 | 4.384 | 0.506 | 1440 |

## Exact pricing benchmark

| Method | Mean best fitness | Sample SD | Best across seeds | Mean exact gap |
| --- | ---: | ---: | ---: | ---: |
| density_greedy | 0.20010 | 0.02680 | 0.24890 | 13.54% |
| ga | 0.23126 | 0.02035 | 0.26242 | 0.06% |
| no_crossover | 0.23109 | 0.02007 | 0.26242 | 0.12% |
| no_elitism | 0.23107 | 0.02053 | 0.26242 | 0.14% |
| no_mutation | 0.22692 | 0.02181 | 0.25258 | 1.97% |
| random_search | 0.23109 | 0.02066 | 0.26242 | 0.14% |

## Restricted time to target (hours) paired Wilcoxon tests

Differences subtract the comparator from the reference.

| Reference | Comparator | Negative / positive pairs | Mean difference | Median difference | Holm-adjusted p |
| --- | --- | ---: | ---: | ---: | ---: |
| capacity_utility | random_fedavg | 1 / 1 | -0.333331 | 0 | 1 |
| capacity_utility | fedcs_greedy | 0 / 5 | 1.33333 | 0 | 0.375 |
| capacity_utility | archive_no_ga | 1 / 1 | -0.333332 | 0 | 1 |
| capacity_utility | archive_ga | 2 / 0 | -0.333336 | 0 | 1 |
| capacity_utility | capacity_fixed_probability | 1 / 2 | -0.0666673 | 0 | 1 |
| capacity_utility | capacity_invitation_history | 2 / 0 | -0.333332 | 0 | 1 |

## Final validation accuracy paired Wilcoxon tests

Differences subtract the comparator from the reference.

| Reference | Comparator | Negative / positive pairs | Mean difference | Median difference | Holm-adjusted p |
| --- | --- | ---: | ---: | ---: | ---: |
| capacity_utility | random_fedavg | 7 / 6 | -0.000560748 | 0 | 1 |
| capacity_utility | fedcs_greedy | 8 / 6 | 0.000841121 | 0 | 1 |
| capacity_utility | archive_no_ga | 9 / 7 | 0.000498442 | 0 | 1 |
| capacity_utility | archive_ga | 10 / 6 | 0.000280374 | 0 | 1 |
| capacity_utility | capacity_fixed_probability | 7 / 7 | 0.00261682 | 0 | 1 |
| capacity_utility | capacity_invitation_history | 3 / 5 | 0.00130841 | 0 | 1 |

## Pricing fitness paired Wilcoxon tests

Differences subtract the comparator from the reference.

| Reference | Comparator | Negative / positive pairs | Mean difference | Median difference | Holm-adjusted p |
| --- | --- | ---: | ---: | ---: | ---: |
| ga | density_greedy | 0 / 29 | 0.0311615 | 0.0321098 | 1.8626e-08 |
| ga | no_crossover | 1 / 3 | 0.000170572 | 0 | 1 |
| ga | no_elitism | 0 / 1 | 0.000190309 | 0 | 1 |
| ga | no_mutation | 0 / 14 | 0.00434291 | 0 | 0.00048828 |
| ga | random_search | 1 / 2 | 0.000167429 | 0 | 1 |
