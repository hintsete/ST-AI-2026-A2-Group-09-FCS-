# Track 2B · Training-probe loss utility

All arms use archive-free B0, full gradient reports, the median upload estimator, and the original GA and hard admission rules. Equation (9) gains a third term, \(w_{\mathrm{loss}}\sum_{i\in S} \ell_i^{\mathrm{norm}}\hat p_i\). Greedy marginal gains, repair priority, and GA ranking use the same weighted objective. The accepted-update queue and acceptance estimator retain their original update rules.

| Method | Coverage weight | Queue weight | Loss weight |
| --- | ---: | ---: | ---: |
| `b0_loss0` | 1.0 | 1.0 | 0.0 |
| `b0_loss01` | 1.0 | 1.0 | 0.1 |
| `b0_loss05` | 1.0 | 1.0 | 0.5 |
| `b0_loss1` | 1.0 | 1.0 | 1.0 |
| `b0_q05_loss05` | 1.0 | 0.5 | 0.5 |
| `b0_wq05` | 1.0 | 0.5 | 0.0 |

`b0_wq05` reruns the Track 2A half-queue B0 configuration on the same revision as the loss sweep. Compare `b0_q05_loss05` directly with that control to isolate the loss term. Compare the three unit-queue loss arms with `b0_loss0`.

## Loss source, timing, and normalization

When `loss_weight` is positive, the client reports mean cross-entropy on its existing fixed local **training probe**, evaluated on the global model at the start of the round. The existing gradient probe provides the logits and labels. Computing loss adds cross-entropy and a mean to that forward pass. It requires no additional forward or backward pass. The scheduler uses values from the current round’s valid reports. Local training, aggregation, and validation or test evaluation occur after selection. The simulated probe compute reservation remains the baseline reference.

The scalar adds **4 bytes** as a float32 value at the end of each full gradient report. Those bytes participate in the existing serial uplink timing and the deadline feasibility check. The logs distinguish attempted scalar bytes, bytes on valid complete reports, and modeled transmitted bytes up to cutoff, including whole bytes in a partial scalar transfer. `loss_report_upload_seconds` gives the occupied time of those scalar bytes. At `loss_weight: 0.0` the runner computes and transmits the original gradient report alone.

`loss_clip_quantiles` is `[0.1, 0.9]` by default. The bounds are empirical quantiles (`inverted_cdf`) of finite, non-negative losses among the current candidates. Clip each valid loss to those bounds and linearly map it to `[0, 1]`. This caps the utility contributed by each client at its current \(\hat p_i\) before applying `loss_weight`. If the bounds coincide, assign zero utility to the whole set. Missing, negative, or nonfinite losses are stored as null and contribute zero. Losses expire at the end of the round. A previously unseen or returning client with a valid current report participates in the same normalization.

## Commands

Run from the repository root with the project Python environment active and the [prepared FEMNIST and replay inputs](AUSR_PHASE_1_2.md#run-the-original-ausr-presets). Both presets pair methods at FEMNIST α = 0.1, partition 101, with matching seeds and traces.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
smoke=experimental-revision/configs/ausr_loss_smoke.yaml
pilot=experimental-revision/configs/ausr_loss_pilot.yaml

python -m pytest -q tests/test_revision_loss_utility.py \
  tests/test_revision_objective_weights.py tests/test_revision_search.py tests/test_revision_policies.py \
  tests/test_revision_runner.py::test_head_gradient_equals_autograd \
  tests/test_revision_runner.py::test_run_resume_and_analysis \
  tests/test_revision_runner.py::test_every_imported_module_is_part_of_the_code_identity
```

Individual 10-round smoke tests:

```bash
python -m fcs.revision.run --config "$smoke" --methods b0_loss0 --device cpu
python -m fcs.revision.run --config "$smoke" --methods b0_loss01 --device cpu
python -m fcs.revision.run --config "$smoke" --methods b0_loss05 --device cpu
python -m fcs.revision.run --config "$smoke" --methods b0_loss1 --device cpu
python -m fcs.revision.run --config "$smoke" --methods b0_q05_loss05 --device cpu
python -m fcs.revision.run --config "$smoke" --methods b0_wq05 --device cpu
```

Individual 100-round pilots:

```bash
python -m fcs.revision.run --config "$pilot" --methods b0_loss0 --device auto
python -m fcs.revision.run --config "$pilot" --methods b0_loss01 --device auto
python -m fcs.revision.run --config "$pilot" --methods b0_loss05 --device auto
python -m fcs.revision.run --config "$pilot" --methods b0_loss1 --device auto
python -m fcs.revision.run --config "$pilot" --methods b0_q05_loss05 --device auto
python -m fcs.revision.run --config "$pilot" --methods b0_wq05 --device auto
```

Run all six arms sequentially with one command:

```bash
python -m fcs.revision.run --config "$pilot" --device auto
```

Generate the accuracy and fairness comparison after the six runs finish. Use `preset=smoke` for the 10-round results.

```bash
preset=pilot
root="outputs/ausr/loss-utility-$preset"
analysis_dir=$(mktemp -d "$root/analysis.XXXXXX") &&
python -m fcs.revision.analyse \
  --config "experimental-revision/configs/ausr_loss_${preset}.yaml" \
  --output "$analysis_dir" --references '' &&
cat "$analysis_dir/status.json" "$analysis_dir/methods.csv"
```

## Inspect learning curves and objective components

Analysis writes `learning_femnist_moderate_a0.1.png` and `.pdf` under the analysis directory, with validation accuracy and validation loss by round. Use the validation curves and `validation_accuracy_tail_mean_mean` in `methods.csv` to compare weights, alongside eligibility-normalised Jain and accepted updates. The tail is the final ten validation rounds in both presets. Use test accuracy for reporting after choosing any weights. This pilot provides descriptive paired results from one partition.

Each `summary.json` contains mean, median, and maximum values for the raw and weighted coverage, queue service, and loss utility. `loss_objective_share` is summed weighted loss divided by the sum of all three weighted contributions. For the per-round contributions of the half-queue loss arm:

```bash
python - <<'PY'
import json
from pathlib import Path

path = Path('outputs/ausr/loss-utility-pilot/runs/femnist-moderate-a0.1-p101-b0_q05_loss05/rounds.jsonl')
print('round coverage queue loss fitness extra_wire_bytes val_accuracy')
for line in path.read_text().splitlines():
    row = json.loads(line)
    score = row['search']
    print(row['round'], *(f'{score[k]:.4f}' for k in ('weighted_coverage', 'weighted_queue_service',
                                                     'weighted_loss', 'final_fitness')),
          row['loss_report_wire_bytes'], f"{row['val']['accuracy']:.4f}")
PY
```

The same round records contain `search.raw_probe_loss` and `search.normalized_probe_loss`, keyed by candidate ID, whenever the loss term is enabled. `identity.json`, `summary.json`, and `rounds.jsonl` are kept per arm under `outputs/ausr/loss-utility-{smoke,pilot}/runs/`.
