# Capacity-aware federated client scheduling

This project benchmarks federated client scheduling on FEMNIST and Shakespeare. The seven schedulers share the same FedAvg implementation and replay resource rules. The comparison measures learning, elapsed convergence time, accepted participation, and the GA's fitness on exact pricing instances.

| Path | Contents |
| --- | --- |
| configs/ | Shared CPU benchmark settings, workload profiles, and replay provenance |
| data/ | Prepared FEMNIST and Shakespeare cohorts, plus the processed FLHetBench replay |
| outputs/ | Completed benchmark snapshots and Matplotlib figures |
| src/fcs/ | Data loaders, local training, round execution, schedulers, and reporting |
| tests/ | Tests for the retained workloads and scheduling code |

## Install and run

Use Python 3.10–3.13. From the repository root:

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

fcs-benchmark
fcs-benchmark --shakespeare data/shakespeare-50
fcs-benchmark --stress
~~~

These commands run the full FEMNIST replay, Shakespeare replay, and FEMNIST completion-stress comparisons. Each uses 30 paired seeds, seven policies, and 48 rounds per policy. Use the default single worker to compare host timings. Add **--smoke** for a two-seed, two-round execution check. New runs land under **outputs/runs/**. The equivalent module command is **python -m fcs.assignment_benchmark**.

The prepared data are included. The **fcs-prepare**, **fcs-prepare-shakespeare**, and **fcs-prepare-environment** commands can rebuild them from the upstream sources. The pinned FEMNIST distribution is [Flower FEMNIST](https://huggingface.co/datasets/flwrlabs/femnist/tree/df739a2b09df2b5cc1ec93107659b9a9a8566487). Shakespeare preparation expects the two Parquet shards from the [pinned Flower Shakespeare revision](https://huggingface.co/datasets/flwrlabs/shakespeare/tree/ebff01653848dd49e292f18e7f9ffbb21dd49b00/default/train) in **data/raw/shakespeare/**. For replay preparation, **configs/flhetbench_environment_sources.json** specifies the upstream files, paths, and hashes.

## Completed benchmarks

| Complete comparison | Report |
| --- | --- |
| FEMNIST replay | [Report](outputs/femnist/report.md) |
| Shakespeare replay | [Report](outputs/shakespeare/report.md) |
| FEMNIST completion stress | [Report](outputs/femnist-stress/report.md) |

Each comparison contains its original run ID, manifests, figures, aggregate analysis, exact pricing records, and a **trials.tar.zst** archive with all 210 trial logs. To inspect the original per-round metrics, extract the relevant archive with **tar --zstd -xf**. The aggregate report can be regenerated from the archived manifest and pricing file via **fcs-benchmark --analyze** against a copy of the result folder.

The figures compare validation convergence, final accuracy, scheduled wall-clock time to target, GA pricing convergence, and exact pricing gaps. Benchmark and analysis commands generate SVG and PDF figures. To regenerate them from the saved results without training, run:

~~~bash
fcs-plot outputs/femnist
fcs-plot outputs/shakespeare
fcs-plot outputs/femnist-stress
~~~

Use the equivalent **python -m fcs.plotting** command when running from a Python environment. Pass **--output-dir** to save elsewhere or **--format png** for a 300 dpi image. The wall-clock figure uses scheduled replay time with modeled service and measured scheduler overhead.

~~~bash
python -m pytest -q
~~~
