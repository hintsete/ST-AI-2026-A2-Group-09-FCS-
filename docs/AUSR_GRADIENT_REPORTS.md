# B0 gradient-report experiment

All five methods use archive-free AUSR with accepted-update credit and feasibility repair. The methods share the scheduler, model and partition seeds, availability and upload traces, dropout draws, and local-training settings. Both presets use FEMNIST, Dirichlet α = 0.1, and partition 101. Only the gradient-report policy varies across methods. Set the method's `gradient_reports` entry in the YAML to select its mode and options.

| Method | Report used for similarity | FEMNIST bytes per fresh report |
| --- | --- | ---: |
| `b0_full` | Final-layer float32 values | 31,992 |
| `b0_int8` | Reconstructed signed 8-bit values with a symmetric per-report scale | 8,006 |
| `b0_topk` | Largest 10% by absolute magnitude, with the other components set to zero | 4,808 |
| `b0_cache3` | Full reports reused for up to two rounds after receipt | 31,992 |
| `b0_cache5` | Full reports reused for up to four rounds after receipt | 31,992 |

INT8 encodes the dimension and a float32 scale in an 8-byte header. Top-K encodes dimension and retained count in an 8-byte header, followed by indices and signed float32 values. The receiver derives the index width from the dimension, using 16 bits up to 65,536 components and 32 bits above that. Retained count rounds up, and equal magnitudes prefer the lower index. `topk_fraction` defaults to `0.1`. Cache age is the current global round minus the receipt round. At age `refresh_rounds`, an online client needs a fresh report. A client returning before expiry can reuse its report. Only valid received reports are cached, and a new run starts with an empty cache. Each YAML entry selects a single mode.

The runner schedules fresh probes and serialized report uploads through the existing metadata phase, with each client's planned upload rate and any fixed report framing applied to the mode's payload. The full metadata phase still constrains update feasibility. `gradient_report_bytes` counts modeled link bytes, including whole bytes of a partial transfer at the metadata cutoff. The model continues to reserve link time for attempted reports that subsequently fail the availability check. The existing attempted and valid byte counters track complete payloads offered and valid full reports received. Cached candidates incur no fresh probe or report-upload time. The reference probe compute and scheduler reserve stay fixed. Measured host scheduler time includes decompression on the server. Client encoding has no extra simulated compute charge.

## Commands

Use the project Python environment from the repository root, with the [prepared FEMNIST and replay inputs](AUSR_PHASE_1_2.md#run-the-original-ausr-presets).

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src
python -m pytest -q tests/test_revision_gradient_reports.py \
  tests/test_revision_search.py tests/test_revision_policies.py \
  tests/test_revision_runner.py::test_ausr_round_telemetry \
  tests/test_revision_runner.py::test_every_imported_module_is_part_of_the_code_identity \
  tests/test_revision_runner.py::test_all_configs_load \
  tests/test_revision_runner.py::test_run_resume_and_analysis
```

Run individual 10-round smoke tests:

```bash
python -m fcs.revision.run --config experimental-revision/configs/ausr_reports_smoke.yaml --methods b0_full --device cpu
python -m fcs.revision.run --config experimental-revision/configs/ausr_reports_smoke.yaml --methods b0_int8 --device cpu
python -m fcs.revision.run --config experimental-revision/configs/ausr_reports_smoke.yaml --methods b0_topk --device cpu
python -m fcs.revision.run --config experimental-revision/configs/ausr_reports_smoke.yaml --methods b0_cache3 --device cpu
python -m fcs.revision.run --config experimental-revision/configs/ausr_reports_smoke.yaml --methods b0_cache5 --device cpu
```

Run individual 100-round pilots:

```bash
python -m fcs.revision.run --config experimental-revision/configs/ausr_reports_pilot.yaml --methods b0_full --device auto
python -m fcs.revision.run --config experimental-revision/configs/ausr_reports_pilot.yaml --methods b0_int8 --device auto
python -m fcs.revision.run --config experimental-revision/configs/ausr_reports_pilot.yaml --methods b0_topk --device auto
python -m fcs.revision.run --config experimental-revision/configs/ausr_reports_pilot.yaml --methods b0_cache3 --device auto
python -m fcs.revision.run --config experimental-revision/configs/ausr_reports_pilot.yaml --methods b0_cache5 --device auto
```

Run all five sequentially by omitting `--methods`:

```bash
python -m fcs.revision.run --config experimental-revision/configs/ausr_reports_pilot.yaml --device auto
```

Generate the comparison table after all five arms finish. Set `preset=smoke` to analyse the smoke matrix.

```bash
preset=pilot
root="outputs/ausr/gradient-reports-$preset"
analysis_dir=$(mktemp -d "$root/analysis.XXXXXX")
python -m fcs.revision.analyse --config "experimental-revision/configs/ausr_reports_$preset.yaml" \
  --output "$analysis_dir" --references ''
cat "$analysis_dir/status.json" "$analysis_dir/methods.csv"
```

## Outputs

Smoke and pilot runs write to `outputs/ausr/gradient-reports-smoke/` and `outputs/ausr/gradient-reports-pilot/`. Each method writes `identity.json`, `rounds.jsonl`, and `summary.json` in `runs/femnist-moderate-a0.1-p101-<method>/`. Runs produced by other experiments use separate result roots. Keep device and host settings consistent within an experiment. `--device auto` chooses CUDA when available and otherwise uses CPU.

Each round has `gradient_report_bytes`, `gradient_report_upload_seconds`, and `gradient_report_phase_seconds`. `fresh_report_attempts` counts requested uploads. `fresh_report_count` and `cached_report_count` count candidate reports used for similarity, and `gradient_report_age_rounds` maps those candidates to their ages (zero for fresh reports). `search.coverage` is the selected team's coverage. Existing fairness, accuracy, deadline, acceptance and scheduler fields retain their definitions.

The summary totals bytes, reporting time, and fresh and cached counts. It reports mean and maximum age across candidate reports and mean coverage across rounds. `methods.csv` compares these values, both Jain fairness scores, test accuracy, deadline misses, accepted updates, and median scheduler time. With one partition, each mean is that partition's value and sample standard deviations are blank. `status.json` should show five finished runs and one complete partition. This pilot gives descriptive comparisons for one shared partition.
