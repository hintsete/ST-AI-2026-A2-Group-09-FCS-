# Main study on Kaggle

880 runs: 2 datasets x 2 alphas x 20 partitions x 11 methods, 300 clients, at most 10 per round, 300 rounds.
Pilot times on a T4 were 0.9 (CIFAR-10) and 0.7 (FEMNIST) minutes per run, so expect about 6 to 8 hours with two GPUs.

## Settings fixed from the pilot (validation data, partition 101)

| Setting | Value | Reason |
|---|---|---|
| Learning rate, both datasets | 0.1 | best of 0.01, 0.03, 0.1, 0.3; at 0.3 CIFAR-10 diverged and FEMNIST did not learn |
| Request rate | 0.1 | published value; 0.3 and 0.5 gave no consistent gain |
| LongFed threshold | published version | its fairness term rarely acts (about 2% of clients have a similar client); unit scaling leaves 0.3% similar pairs on FEMNIST. Report this |

## Steps

1. Create a **Private** dataset from `experimental-revision/kaggle/fcs-main-code.zip`.
2. Import `experimental-revision/kaggle/main.ipynb`, add the dataset, choose **GPU T4 x2** and Internet **On**.
3. Run cells 1-3. Cell 3 must not say `NOT READY`.
4. **Save Version > Save & Run All**. The number of finished runs is printed every 10 minutes.
5. Download `main-output-1of1.zip` and both `main-gpu` logs. If fewer than 880 runs finished, add the notebook's own output as an input and repeat step 4.

Do not change settings or code once a run has started, and do not stop because of results.

## Analyse

Unpack `main-output-1of1.zip` in the repository folder, then:

```powershell
$env:PYTHONPATH="src"; python -m fcs.revision.analyse --config experimental-revision/configs/main.yaml --output experimental-revision/results/main/analysis
```

`status.json` should show 880 finished runs, no diverged runs and `complete` true.
