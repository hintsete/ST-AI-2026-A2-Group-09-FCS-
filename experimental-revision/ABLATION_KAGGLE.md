# Follow-up study on Kaggle

It answers two questions the main study leaves open, at alpha 0.1 on both datasets with the same 20 partitions:

1. Does each part of the method help: accepted credit, repair, archive?
2. Is genetic search needed, or is a greedy rule that considers upload time enough?

| Arm | What it is |
|---|---|
| `row_a` | GA, queue credit for being invited, no repair, no archive |
| `row_b` | as `row_a`, but credit only for accepted updates |
| `row_c` | as `row_b`, plus repair |
| `ga` | as `row_c`, plus the archive (full method, main study) |
| `greedy_cost` | greedy by gain per second of upload, no GA (new) |
| `greedy` | greedy by gain alone (main study) |

**Why `greedy_cost`.** The main study's greedy already adds clients until no useful one fits, but it ignores upload time, so a few slow clients use up the
window. Dividing the gain by upload time gives groups as large as the GA's without any genetic search.

**Planned comparisons, fixed before the runs:** `row_b`-`row_a` (accepted credit), `row_c`-`row_b` (repair), `ga`-`row_c` (archive), `ga`-`greedy_cost`
(genetic search), `greedy_cost`-`greedy` (upload cost). Paired Wilcoxon tests, Holm over the ten tests of each measure. Report all of them, whatever they show.

**Reuse of main-study runs.** The code changed, so four main-study runs are repeated first. Only if schedule and results match exactly are the main study's
greedy and GA runs reused (160 new runs). Otherwise both are repeated for all partitions (240 runs).

## Steps

1. Create a **Private** dataset from `experimental-revision/kaggle/fcs-ablation-code.zip`.
2. Import `experimental-revision/kaggle/ablation.ipynb`. Add that dataset and the pilot notebook's output. Choose **GPU T4 x2** and Internet **On**.
3. Run cells 1-3. Cell 3 must not report a problem.
4. **Save Version > Save & Run All**. Expect about 1.5 hours on two GPUs, or about 2 if everything is repeated.
5. Download `ablation-output.zip`.

Do not change settings or code once a run has started, and do not stop because of results.

## Analyse

Unpack `ablation-output.zip` in the repository folder, where the main-study results already are, then:

```powershell
$env:PYTHONPATH="src"; python -m fcs.revision.ablation analyse --output experimental-revision/results/ablation/analysis
```
