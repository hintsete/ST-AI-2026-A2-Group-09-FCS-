# Revision experiments

New experiments for the pre-submission review. The published 50-client study and its results are unchanged.
Code: `src/fcs/revision/`. Every choice that departs from a source paper: [ADAPTATIONS.md](ADAPTATIONS.md).

**The full plan below is the study being run: see [MAIN_KAGGLE.md](MAIN_KAGGLE.md).** The pilot took under a minute per run, so the
shorter fallback ([MAIN_SHORT_KAGGLE.md](MAIN_SHORT_KAGGLE.md)) is not needed and stays locked.

**Status: software only. No result in this folder may be reported until the pilot and main runs are done.**

## Setup (proposed; confirm before the main runs)

| | |
|---|---|
| Clients / per round / rounds | 300 / at most 10 / 300, one round every 10 minutes |
| Data | CIFAR-10 and 300-writer FEMNIST; Dirichlet 0.1 and 0.5 |
| Repeats | 20 partitions per alpha, shared by all methods |
| Main | 2 x 2 x 20 x 11 methods = 880 runs (`configs/main.yaml`) |
| Deadlines | loose and tight, 220 runs (`configs/deadlines.yaml`); moderate comes from main |

`learning_rate` and `request_rate` are placeholders until the pilot fixes them. The pilot uses partition 101,
which is never used in the main study; [PILOT_KAGGLE.md](PILOT_KAGGLE.md) has its exact steps. `main.yaml` and
`deadlines.yaml` are locked (`ready: false`) until then.
Fix them once, for all methods, and do not change them after a main run starts.

### Why 300 clients

Only 6-7% of clients are online and fast enough in a round. Checked on the 20 main partitions (CIFAR-10, alpha 0.1, moderate
deadline, no training):

| Clients / per round | Rounds in which everyone available fits |
|---|---|
| 100 / 10 | 54% |
| 200 / 10 | 11% |
| **300 / 10** | **1%** |

When everyone fits, every method can select the same clients, so the comparison says little. Fewer clients would not save CIFAR-10
time either: in three partitions simulated without training, Random used 1.4-2.0 times as many training images with 100 clients
as with 300. Every run stores the share of such rounds as `took_everyone_share`.

## 1. Prepare data once, share the same files

The pilot notebook already does this: its `pilot-output.zip` contains the prepared `data` folder. Otherwise one person
runs the commands below and shares the output folders. Do not prepare separately: the analysis refuses mixed data.

```
PYTHONPATH=src python -m fcs.revision.tasks cifar10 --source cifar-10-python.tar.gz --output experimental-revision/data/cifar10
PYTHONPATH=src python -m fcs.revision.tasks femnist --output experimental-revision/data/femnist
```

`femnist` downloads `flwrlabs/femnist` and needs the `datasets` package. The commit used is stored in `manifest.json`.

## 2. Check a machine

```
PYTHONPATH=src python -m fcs.revision.run --config experimental-revision/configs/smoke.yaml
```

Synthetic images, a few minutes. It checks the software; its numbers mean nothing.

## 3. Run on Kaggle (one member, one shard)

1. Put the repository at this commit and the two data folders in a private Kaggle dataset.
2. New notebook: turn the GPU on, attach the dataset, copy the repository to `/kaggle/working`.
3. Use the module directly. Do not `pip install` the project: it would replace Kaggle's NumPy.
4. Member 2 of 5 runs:

```
!cd /kaggle/working/repo && PYTHONPATH=src python -m fcs.revision.run --config experimental-revision/configs/main.yaml --shard 2/5 --max-hours 8
```

5. Save the notebook version so `experimental-revision/results/` is kept. Next session, copy that folder back and
   run the same command. Finished runs are skipped; an interrupted run starts again.

Shards split by partition, so all methods of a comparison run on one member's machine. `--list` shows what is left.
A run made with different code, data or settings stops with an error and is left untouched.
So do not change code between members or sessions; if code must change, start a new `output_root`.

## 4. Analyse

Collect every `results/main/runs/` folder in one place, then:

```
PYTHONPATH=src python -m fcs.revision.analyse --config experimental-revision/configs/main.yaml --output experimental-revision/results/main/analysis
```

- `methods.csv`: mean and SD per method
- `paired_tests.csv`: exact Wilcoxon, Holm-adjusted p, bootstrap interval; full method and greedy against every other method
- `ga_versus_greedy.csv`: how often, and by how much, the GA improves the greedy group
- `status.json`: missing runs. Do not report a table while `complete` is false.

## 5. Scheduler runtime

Run on one idle computer. No training is involved.

```
PYTHONPATH=src python -m fcs.revision.benchmark --output experimental-revision/results/benchmark.csv
```

Add `--availability all` for the worst case, with every client online.

## Reading the measures

- **Raw Jain** covers all clients. **Eligibility-normalised Jain** uses accepted updates / eligible rounds.
  A client is eligible in a round if it is online at the start and could meet the limits alone, using planned
  times. Clients that are never eligible are left out of the second index and counted in `never_eligible_clients`.
  Report both.
- **Deadline misses** come from measured upload fluctuation. The scheduler plans with a client's median speed; the
  actual upload uses one sample from the same MobiPerf test. No failure is forced.
- **Test accuracy** is the mean over the last 10 rounds. Validation accuracy and loss are saved every round.
