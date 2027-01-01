
# Accepted-Update Federated Client Scheduling

This project evaluates **Cached ABC**, a federated client scheduler that tracks updates actually accepted by the server. Experiments on FEMNIST and CIFAR-10 examine accuracy, participation fairness, deadline misses and scheduling cost.

## Main results

| Dataset, α = 0.1 | Cached ABC accuracy | Paired improvement | Holm-adjusted p |
|---|---:|---|---:|
| FEMNIST | 60.13% | +15.41 percentage points over Pow-d | 0.0010 |
| CIFAR-10 | 42.37% | +3.41 percentage points over RBCS-F | 0.0291 |

Additional findings:

- **Fairness:** raw accepted-update Jain improves by **0.0396–0.0510 over FedCS** in complete-pair comparisons, alongside lower accepted-update volume.
- **Deadlines:** FEMNIST invitation-level deadline misses are **5.32–7.03 percentage points lower than LongFed and DivFL**.
- **Greedy comparison:** the ten-block ablation shows **2.95–8.37 points higher mean accuracy** with ABC, at an additional **3.12–3.85 seconds of scheduling per run**. These findings are descriptive.
- **Scheduling:** approximately **43–46 ms per decision**, or **79–85 times Random’s scheduling time**.

Benefits vary by baseline and setting. Both favourable and unfavourable comparisons are retained in the results.

## Experimental setup

| Setting | Value |
|---|---|
| Datasets | FEMNIST and CIFAR-10 |
| Clients / rounds | 300 clients, 300 rounds |
| Selection limit | Up to 10 clients per round |
| Data heterogeneity | Dirichlet α = 0.1 and 0.5 |
| Independent partitions | 30 per dataset and α |
| Mean controlled dropout | 30% |
| Local training | One epoch, batch size 32, learning rate 0.1 |
| Main study | 1,200 planned; 1,198 completed; two recorded failures |

Baselines are **Random, FedCS, Oort, Pow-d, FedFair3-S, FedCSGA, RBCS-F, LongFed and DivFL**. All use the shared training framework. FedFair3-S is selection-only; implementation details are documented in the frozen bundle.

A separate synthetic CPU benchmark measures scheduling at **50–500 clients**, with **10% acting as candidates**. It does not measure training latency.

## Repository layout

| Path | Contents |
|---|---|
| `src/fcs/` | Scheduling, training and analysis |
| `experimental-revision/configs/` | Experiment configurations |
| `notebooks/` | Execution notebooks |
| `scripts/` | Packaging, export and analysis tools |
| `tests/` | Verification tests |
| `outputs/` | Generated results, kept locally |

## Install locally

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The reported Kaggle runs used **Python 3.12.3, PyTorch 2.6.0+cu124, NumPy 1.26.4 and a Tesla T4 GPU**.

## Run the experiments

Use the matching frozen offline bundle and notebooks:

- `femnist_automatic.ipynb`
- `cifar10_automatic.ipynb`

For each dataset:

1. Import the notebook into Kaggle and attach the frozen input dataset.
2. Select a T4 GPU.
3. Set `STUDY_SHARD = "1/3"` and run setup with execution disabled.
4. Set `RUN_EXPERIMENTS = True`, run execution, and save the exported outputs.
5. Repeat with `"2/3"` and `"3/3"`.

Each piece contains **200 main runs**. To resume, attach the latest saved output and retain the same shard selection.

For the reported greedy-only ablation, use `cached_greedy_both.ipynb` with `"1/3"`: **40 runs, ten per dataset/α condition**.


## License

See `LICENSE_NOTICE.txt`, `THIRD_PARTY_NOTICES.md` and `HISTORICAL_DATA_LICENSE_NOTES.md` in the frozen distribution. Code, dependencies, datasets and resource traces may have different terms; third-party redistribution rights remain unchanged.
