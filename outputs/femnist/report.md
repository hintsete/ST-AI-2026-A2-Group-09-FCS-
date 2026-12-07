# FEMNIST assignment benchmark

Mode **assignment**. 30 independent paired seeds, 48 rounds per run. Validation target **10.0%** across 3 consecutive validations.

## Genuine FEMNIST training

| Method | Reached target | Mean final accuracy | Mean restricted hours | Median scheduled hours among hits | Median active seconds among hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| random_fedavg | 6/30 | 6.804% | 46.700 | 44.000 | 35.473 |
| fedcs_greedy | 3/30 | 6.361% | 47.400 | 45.000 | 26.282 |
| archive_no_ga | 5/30 | 6.340% | 47.100 | 45.000 | 30.591 |
| archive_ga | 4/30 | 6.411% | 47.133 | 43.500 | 31.161 |
| capacity_utility | 5/30 | 6.355% | 46.867 | 43.000 | 30.406 |
| capacity_fixed_probability | 5/30 | 6.324% | 47.333 | 45.000 | 30.542 |
| capacity_invitation_history | 4/30 | 6.227% | 47.400 | 45.000 | 30.575 |

Timing medians describe the runs that reached the target. Misses are retained in the run records.
Restricted time caps follow-up at 48 scheduled hours. A miss contributes the cap.
GA improved its starting archive objective in 82 of 1440 genuine replay rounds.

## Participation

| Method | Eligible | Individually feasible | Invited | Accepted | Attempt Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| random_fedavg | 4618 | 3421 | 2719 | 2718 | 0.1064 |
| fedcs_greedy | 4618 | 3421 | 2748 | 2747 | — |
| archive_no_ga | 4618 | 3421 | 2581 | 2580 | 0.1050 |
| archive_ga | 4618 | 3421 | 2580 | 2579 | 0.1046 |
| capacity_utility | 4618 | 3421 | 2536 | 2535 | 0.1054 |
| capacity_fixed_probability | 4618 | 3421 | 2495 | 2494 | 0.2500 |
| capacity_invitation_history | 4618 | 3421 | 2523 | 2522 | 0.1052 |

### Operational targets

| Method | Raw demand per seed | Operational demand per seed | Withheld per seed | Mean worst operational shortfall | Exact rounds |
| --- | ---: | ---: | ---: | ---: | ---: |
| capacity_utility | 15.393 | 11.112 | 4.281 | 0.152 | 1440 |
| capacity_fixed_probability | 15.393 | 11.059 | 4.335 | 0.122 | 1440 |
| capacity_invitation_history | 15.393 | 11.049 | 4.344 | 0.172 | 1440 |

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
| capacity_utility | random_fedavg | 1 / 6 | 0.166658 | 0 | 1 |
| capacity_utility | fedcs_greedy | 2 / 3 | -0.533336 | 0 | 1 |
| capacity_utility | archive_no_ga | 2 / 4 | -0.233341 | 0 | 1 |
| capacity_utility | archive_ga | 4 / 1 | -0.266682 | 0 | 1 |
| capacity_utility | capacity_fixed_probability | 5 / 2 | -0.466674 | 0 | 1 |
| capacity_utility | capacity_invitation_history | 5 / 1 | -0.53334 | 0 | 1 |

## Final validation accuracy paired Wilcoxon tests

Differences subtract the comparator from the reference.

| Reference | Comparator | Negative / positive pairs | Mean difference | Median difference | Holm-adjusted p |
| --- | --- | ---: | ---: | ---: | ---: |
| capacity_utility | random_fedavg | 15 / 4 | -0.00448598 | -0.00140187 | 0.25957 |
| capacity_utility | fedcs_greedy | 7 / 11 | -6.23053e-05 | 0 | 1 |
| capacity_utility | archive_no_ga | 9 / 9 | 0.000155763 | 0 | 1 |
| capacity_utility | archive_ga | 10 / 8 | -0.000560748 | 0 | 1 |
| capacity_utility | capacity_fixed_probability | 7 / 11 | 0.000311526 | 0 | 1 |
| capacity_utility | capacity_invitation_history | 7 / 11 | 0.00127726 | 0 | 1 |

## Pricing fitness paired Wilcoxon tests

Differences subtract the comparator from the reference.

| Reference | Comparator | Negative / positive pairs | Mean difference | Median difference | Holm-adjusted p |
| --- | --- | ---: | ---: | ---: | ---: |
| ga | density_greedy | 0 / 29 | 0.0311615 | 0.0321098 | 1.8626e-08 |
| ga | no_crossover | 1 / 3 | 0.000170572 | 0 | 1 |
| ga | no_elitism | 0 / 1 | 0.000190309 | 0 | 1 |
| ga | no_mutation | 0 / 14 | 0.00434291 | 0 | 0.00048828 |
| ga | random_search | 1 / 2 | 0.000167429 | 0 | 1 |
