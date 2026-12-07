# Shakespeare assignment benchmark

Mode **assignment**. 30 independent paired seeds, 48 rounds per run. Validation target **25.0%** across 3 consecutive validations.

Condition **published_replay**. Scheduled time combines replay timing, modeled service, and measured scheduler overhead.

## Genuine Shakespeare training

The next-character model uses 66 output tokens. Measured reference compute was 11.111 ms per 32-example optimizer batch. Each upload models a 165,896-byte tensor payload.

Predicting the most frequent character in the training data achieves 19.222% validation accuracy.

| Method | Reached target | Mean final accuracy | Mean restricted hours | Median scheduled hours among hits | Median active seconds among hits |
| --- | ---: | ---: | ---: | ---: | ---: |
| random_fedavg | 30/30 | 27.726% | 29.167 | 28.500 | 20.067 |
| fedcs_greedy | 30/30 | 27.691% | 29.633 | 29.000 | 13.623 |
| archive_no_ga | 29/30 | 27.606% | 30.534 | 30.000 | 19.659 |
| archive_ga | 29/30 | 27.424% | 30.667 | 30.001 | 21.305 |
| capacity_utility | 30/30 | 27.191% | 31.267 | 30.500 | 18.437 |
| capacity_fixed_probability | 30/30 | 27.059% | 31.467 | 30.500 | 17.454 |
| capacity_invitation_history | 30/30 | 27.169% | 30.967 | 30.000 | 18.268 |

Timing medians describe the runs that reached the target. Misses are retained in the run records.
Restricted time caps follow-up at 48 scheduled hours. A miss contributes the cap.
GA improved its starting archive objective in 270 of 1440 genuine replay rounds.

### Final character prediction

Perplexity is the exponential of each seed's sample-weighted validation loss, averaged across seeds.

| Method | Mean cross-entropy | Mean perplexity |
| --- | ---: | ---: |
| random_fedavg | 2.7502 | 15.675 |
| fedcs_greedy | 2.7578 | 15.794 |
| archive_no_ga | 2.7641 | 15.894 |
| archive_ga | 2.7651 | 15.911 |
| capacity_utility | 2.7872 | 16.287 |
| capacity_fixed_probability | 2.7802 | 16.173 |
| capacity_invitation_history | 2.7880 | 16.304 |

## Participation

| Method | Eligible | Individually feasible | Invited | Accepted | Attempt Brier |
| --- | ---: | ---: | ---: | ---: | ---: |
| random_fedavg | 5013 | 4743 | 3426 | 3426 | 0.1053 |
| fedcs_greedy | 5013 | 4743 | 3431 | 3431 | — |
| archive_no_ga | 5013 | 4743 | 3238 | 3238 | 0.1015 |
| archive_ga | 5013 | 4743 | 3237 | 3236 | 0.0999 |
| capacity_utility | 5013 | 4743 | 3123 | 3122 | 0.1052 |
| capacity_fixed_probability | 5013 | 4743 | 3064 | 3064 | 0.2500 |
| capacity_invitation_history | 5013 | 4743 | 3090 | 3090 | 0.1031 |

### Operational targets

| Method | Raw demand per seed | Operational demand per seed | Withheld per seed | Mean worst operational shortfall | Exact rounds |
| --- | ---: | ---: | ---: | ---: | ---: |
| capacity_utility | 16.710 | 15.355 | 1.355 | 0.166 | 1437 |
| capacity_fixed_probability | 16.710 | 15.108 | 1.602 | 0.132 | 1437 |
| capacity_invitation_history | 16.710 | 15.221 | 1.489 | 0.249 | 1437 |

## Exact pricing benchmark

| Method | Mean best fitness | Sample SD | Best across seeds | Mean exact gap |
| --- | ---: | ---: | ---: | ---: |
| density_greedy | 0.19563 | 0.02859 | 0.23876 | 11.54% |
| ga | 0.22177 | 0.02558 | 0.25669 | 0.00% |
| no_crossover | 0.22163 | 0.02543 | 0.25669 | 0.05% |
| no_elitism | 0.22160 | 0.02544 | 0.25669 | 0.07% |
| no_mutation | 0.21870 | 0.02535 | 0.25108 | 1.35% |
| random_search | 0.22161 | 0.02544 | 0.25669 | 0.07% |

## Restricted time to target (hours) paired Wilcoxon tests

Differences subtract the comparator from the reference.

| Reference | Comparator | Negative / positive pairs | Mean difference | Median difference | Holm-adjusted p |
| --- | --- | ---: | ---: | ---: | ---: |
| capacity_utility | random_fedavg | 4 / 26 | 2.10007 | 0.000167779 | 0.0056573 |
| capacity_utility | fedcs_greedy | 4 / 26 | 1.63344 | 0.000123752 | 0.0043776 |
| capacity_utility | archive_no_ga | 9 / 21 | 0.733388 | 4.95031e-05 | 0.67748 |
| capacity_utility | archive_ga | 22 / 8 | 0.599717 | -0.000263488 | 0.67748 |
| capacity_utility | capacity_fixed_probability | 21 / 9 | -0.200039 | -2.81832e-05 | 0.2522 |
| capacity_utility | capacity_invitation_history | 26 / 4 | 0.299893 | -0.000105691 | 0.0056573 |

## Final validation accuracy paired Wilcoxon tests

Differences subtract the comparator from the reference.

| Reference | Comparator | Negative / positive pairs | Mean difference | Median difference | Holm-adjusted p |
| --- | --- | ---: | ---: | ---: | ---: |
| capacity_utility | random_fedavg | 23 / 7 | -0.00535185 | -0.00305556 | 0.070823 |
| capacity_utility | fedcs_greedy | 20 / 10 | -0.005 | -0.0025 | 0.11165 |
| capacity_utility | archive_no_ga | 21 / 9 | -0.00414815 | -0.00166667 | 0.2497 |
| capacity_utility | archive_ga | 18 / 12 | -0.00233333 | -0.00138889 | 1 |
| capacity_utility | capacity_fixed_probability | 14 / 15 | 0.00131481 | 0.000277778 | 1 |
| capacity_utility | capacity_invitation_history | 13 / 16 | 0.000222222 | 0.000555556 | 1 |

## Pricing fitness paired Wilcoxon tests

Differences subtract the comparator from the reference.

| Reference | Comparator | Negative / positive pairs | Mean difference | Median difference | Holm-adjusted p |
| --- | --- | ---: | ---: | ---: | ---: |
| ga | density_greedy | 0 / 22 | 0.0261379 | 0.0240468 | 2.3842e-06 |
| ga | no_crossover | 0 / 1 | 0.000135558 | 0 | 1 |
| ga | no_elitism | 0 / 1 | 0.000171581 | 0 | 1 |
| ga | no_mutation | 0 / 10 | 0.00306388 | 0 | 0.0078125 |
| ga | random_search | 0 / 1 | 0.000162072 | 0 | 1 |
