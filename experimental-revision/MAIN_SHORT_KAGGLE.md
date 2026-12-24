# Short main study on Kaggle

| | Short study (`main_short.yaml`) | Full plan (`main.yaml`, kept) |
|---|---|---|
| Clients / per round / rounds | 300 / 10 / **100** | 300 / 10 / 300 |
| Partitions per condition | **12** | 20 |
| Conditions | CIFAR-10 at alpha 0.1 and 0.5, FEMNIST at **0.1 only** | both at 0.1 and 0.5 |
| Methods | 11 | 11 |
| Runs | **396** | 880 |

The paper must state these numbers, and that the separate deadline study was not run. 100 rounds cover about 17 simulated hours, not 50.
Twelve partitions is the minimum: with 30 corrected comparisons per measure, 10 partitions could not reach p < 0.05 even if
one method won every time.

## After the pilot, once

1. Unpack `pilot-output.zip` in the repository folder. Read the pilot at round 100, the length of this study:

```powershell
$env:PYTHONPATH="src"; python -m fcs.revision.pilot report --at-round 100
```

2. Write both learning rates (and the request rate or LongFed option, if changed) into `main_short.yaml` **and** `main.yaml`,
   and the CIFAR-10 rate into `deadlines.yaml`. Set `ready: true` in `main_short.yaml` only.
3. Build the zip:

```powershell
$env:PYTHONPATH="src"; python -m fcs.revision.pilot bundle
```

## On Kaggle

1. Create a **Private** dataset from `experimental-revision/kaggle/fcs-main-code.zip`.
2. Import `experimental-revision/kaggle/main_short.ipynb`. Add as inputs that dataset and the pilot notebook's output.
3. Accelerator **GPU T4 x2**, Internet **On**.
4. With one account keep `SHARD = "1/1"`. With three, use `"1/3"`, `"2/3"`, `"3/3"`: four partitions each.
5. Run cells 1-3. Cell 3 must not say `NOT READY`.
6. **Save Version > Save & Run All**. Progress is printed every 10 minutes.
7. Download `main-output-….zip`. If runs are missing, add the notebook's own output as an input and repeat step 6.

Both GPUs work at once. Each takes whole comparisons, so the methods compared in one always share a GPU type. Runs finish partition by
partition. If time runs out, stop at the last complete partition, for that reason only and never because of the results, and say so.

## Analyse

Unpack every `main-output-….zip` in the repository folder, then:

```powershell
$env:PYTHONPATH="src"; python -m fcs.revision.analyse --config experimental-revision/configs/main_short.yaml --output experimental-revision/results/main_short/analysis
```

Look at `status.json` first: `finished_runs` should be 396, `diverged_runs` empty and `complete` true.
