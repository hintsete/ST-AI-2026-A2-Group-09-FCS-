# Running the real-data pilot on Kaggle

46 runs, 23 per dataset. One person runs it; nothing here starts the main study.
Settings, the same as in the main study: **300 clients, at most 10 per round, 300 rounds**.

| Stage | Runs per dataset | Purpose |
|---|---|---|
| Learning rate | 4 rates x 2 alphas, Random only = 8 | fix one rate per dataset for every method |
| Methods | 11 methods, alpha 0.1 = 11 | running time, misses, LongFed threshold |
| Request rate | 0.3 and 0.5 x greedy and GA = 4 | compare with the published value, 0.1 |

Partition 101 only, which the main study never uses. The GPU running time is not known yet; measuring it is part of the pilot.

## Before you start

- A Kaggle account that can use a GPU and Internet in notebooks. Kaggle may ask you to verify it.
- `experimental-revision/kaggle/fcs-pilot-code.zip`. It is a copy of the working files, so no commit or push is needed.
  Do not rebuild it: a pilot can only be continued with the code it started with. The main study has its own zip.

## Steps

1. Kaggle > **Create > New Dataset**. Upload `fcs-pilot-code.zip` (replace any earlier upload), title it `fcs-pilot-code`, keep it **Private**.
2. **Create > New Notebook**, then **File > Import Notebook** and choose `experimental-revision/kaggle/pilot.ipynb`.
3. **Add Input** > your datasets > `fcs-pilot-code`.
4. Settings: Accelerator **GPU T4 x2**, Internet **On**. Prefer T4 to P100: recent PyTorch builds may not support the P100.
5. Run the first three code cells by hand. The third must end without `NOT READY`.
   They download CIFAR-10 (163 MB) and the full FEMNIST dataset.
   To see the time of one real run first, add a cell with the lines below. Each line trains exactly one run and prints `done in ...s`.
   Multiply by 23 for a rough length of that dataset's pilot; other methods can be slower than Random.

```python
run("fcs.revision.pilot", "run", "--task", "cifar10", "--max-hours", "0.001")
run("fcs.revision.pilot", "run", "--task", "femnist", "--max-hours", "0.001")
```

   Delete that cell before the next step.
6. **Save Version > Save & Run All**. It runs in the background; you can close the browser.
   It starts from a clean state, so it prepares the data again.
7. When it ends, open that version's **Output** and download `report.md` and `pilot-output.zip`.

If `report.md` says the pilot is not finished, open the notebook, **Add Input** > your notebook's own output, and repeat step 6.
Finished runs are skipped. Never attach output made with another code zip. Do not upload a new code zip in between: results made with different code are refused.

## Measuring GPU hours

- `report.md` gives, per dataset, the GPU hours used, the minutes per run, and the projected hours of the main and deadline studies.
  Diverged learning-rate runs are not counted.
- These are hours of **one** GPU. The notebook uses two at once, so its session is roughly as long as the slower dataset.
- Before and after the pilot, note the GPU hours shown in your Kaggle account settings. The difference is what Kaggle really
  charged, including data preparation.
- Projected session hours for the group = projected GPU hours / 2, if both GPUs are kept busy. Add some reserve: the projection comes
  from one partition at alpha 0.1.

## Reading the report

Decide once, before any main run. Do not look at test results to decide.

| Report says | Do |
|---|---|
| Learning rate marked "chosen" | use it for all methods. The rule is the highest validation accuracy with Random selection, mean of the last 10 rounds and both alphas |
| "edge of the grid" | extend the grid first |
| "barely learns" | stop. Do not start the main study |
| "a method took every candidate" above 25% | not expected with 300 clients (about 1% in the rehearsal). Stop and find out why |
| LongFed: about 0 clients with a reference | the literal threshold is inactive. Compare "similar pairs unit" and decide on `unit_similarity` |
| LongFed: similar pairs near 1 | the threshold separates nobody; same decision |
| Request rate | keep 0.1, the published value, unless there is a clear reason to change. One partition is weak evidence |
| Projected hours | compare with the GPU hours your group has |

Then write the learning rates (and request rate) into **both** `main.yaml` and `deadlines.yaml`, and only then set
`ready: true`. `python -m fcs.revision.pilot check` reports any setting on which the two files disagree.
