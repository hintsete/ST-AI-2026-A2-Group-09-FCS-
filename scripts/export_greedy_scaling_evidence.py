"""Copy already-measured scaling assets into a compact handoff; no new timings."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import zipfile


def main():
    root=Path('outputs/cached-greedy-delivery')
    measured=root/'scaling-current-abc-verified'
    ready=root/'ready'
    assert (ready/'cached_greedy_both.ipynb').is_file(), 'Build the notebook first'
    source_manifest=json.loads((measured/'MANIFEST.json').read_text())
    for name,digest in source_manifest.items():
        assert hashlib.sha256((measured/name).read_bytes()).hexdigest()==digest, name
    dest=ready/'scaling'
    dest.mkdir(exist_ok=False)
    for path in measured.iterdir():
        if path.is_file():shutil.copyfile(path,dest/path.name)
    shutil.copyfile('scripts/cached_scheduler_scaling.py',dest/'cached_scheduler_scaling.py')
    rows=list(csv.DictReader((measured/'scheduler_scalability.csv').open()))
    raw=list(csv.DictReader((measured/'raw_timings.csv').open()))
    assert len(rows)==20 and len(raw)==200
    assert all(int(r['observations'])==10 for r in rows)
    environment=json.loads((measured/'environment.json').read_text())
    text=['# Evidence for the greedy-only completion and scheduler scaling figure', '',
        '## What is ready', '',
        '- `cached_greedy_both.ipynb`: one notebook, both datasets sequentially, original `cached_greedy` arm only. Training and optional scaling are disabled by default. Attach the SAME working v4 offline dataset; no large new upload.',
        '- 120 additional genuine runs are PREPARED, NOT executed locally: one arm × two datasets × two alphas × 30 original blocks. Pieces 1/3, 2/3, 3/3 contain 40 runs each (20 per dataset). Existing MAIN cached ABC runs are the full-method reference and are not repeated.',
        '- `scaling/scheduler_runtime.pdf` and `.svg`: vector figures generated from a completed new NO-TRAINING computational benchmark. PNG preview, summary CSV, all 200 raw timing observations, protocol, environment and source hashes are included.', '',
        '## Important paper distinction', '',
        'The old saved scheduler-scaling figures belong to a historical GA implementation. They were NOT reused or relabelled as cached ABC. The enclosed new plot measures the frozen cached ABC implementation and its existing cached-greedy switch. It is a synthetic decision-time microbenchmark, not a replay-based timing experiment, not a training experiment, and not evidence of better learning or fairness. Dataset names describe vector dimensions only. Do not present these CPU measurements as Kaggle GPU training times or as the main-study end-to-end overhead.', '',
        'The greedy arm was in the original five-arm plan but was omitted from the executed reduced ablations. Its preparation now follows inspection of main/two-arm results; disclose that timing. Retain original seeds, block identities, ordinary FedAvg, resource settings and statistical families. No performance result for the newly prepared greedy genuine runs is yet available. There is no basis yet for saying ABC improves final accuracy relative to greedy.', '',
        '## Scaling protocol', '',
        '- Client populations: 50, 100, 200, 300 and 500. Exactly 10% are candidates: 5, 10, 20, 30 and 50. This is NOT a 500-simultaneously-eligible-client stress test.',
        '- Two workloads: synthetic float32 cached vectors of length 650 (CIFAR-head sized) and 7,998 (FEMNIST-head sized). All current candidate caches are populated; standard-normal vectors are generated outside the timer, never described as genuine gradient observations. No losses or trained reports are fabricated.',
        '- Queue values Uniform(0,2), estimated completion probabilities Uniform(0.45,0.85); compute reservations Uniform(0.05,0.8) s and upload reservations Uniform(0.04,0.55) s. These are artificial timing inputs, not measured device traces. Every paired method receives identical state and seeds. No dropout outcomes enter decisions.',
        '- Three warm-up snapshots per dataset/population/method, followed by ten measured snapshots. Method order alternates within each matched snapshot. Seed 20270101 with fixed task/population/observation offsets. Both methods use production defaults and the frozen policy factory; only `cached_greedy` disables ABC search.',
        '- Timer: `perf_counter_ns` around `declare_reports` plus `prepare_selection`, including cache handling, capacity-reference construction/solver, similarity, greedy initialization and ABC when enabled. Excludes workload/cache/policy construction, model/probe work, feedback, serialization and training. Do NOT equate it to the main study\'s broader scheduler timer.',
        '- Resources: K=10, upload window=2.635 s, service deadline=5.142 s, scheduler reserve=0.740 s, opportunity period=600 s; modeled metadata duration=0.00001 × candidate count. Every dispatched group was checked against production feasibility after timing. These are fixed synthetic microbenchmark inputs, not changes to any genuine run.',
        f'- Host: {environment.get("cpu_model")}; Python {environment["python"]}, NumPy {environment["numpy"]}, PyTorch {environment["torch"]}; two intra-op threads, one inter-op thread. CPU only for scheduling. Scientific imports resolve to the frozen offline-v4 source tree, not the working checkout.',
        '- No CNN construction, forward/backward pass, probe generation, training or model evaluation was permitted; model construction/call guards were active. Raw data and observed p95/max/exceedance counts are retained. Ten observations per point do not establish tail guarantees. No new statistical test or significance claim.', '',
        '## Decision-time results', '',
        'Units: milliseconds. Median [Q25, Q75]; p95 is an empirical percentile of ten timings, not a confidence bound. Threshold count denominator is ten per row.', '',
        '| Vector workload | Total clients | Candidates | Method | Median [Q25, Q75] ms | p95 ms | Maximum ms | >740 ms / observations |',
        '|---|---:|---:|---|---:|---:|---:|---:|']
    for r in rows:
        text.append(f'| {r["task"]} | {r["clients"]} | {r["candidates"]} | {r["method"]} | {float(r["median_ms"]):.2f} [{float(r["q25_ms"]):.2f}, {float(r["q75_ms"]):.2f}] | {float(r["p95_ms"]):.2f} | {float(r["maximum_ms"]):.2f} | {r["exceeds_0740_seconds"]}/{r["observations"]} |')
    exceed=sum(int(r['exceeds_0740_seconds']) for r in rows)
    text+=['',f'Across the 200 measured decisions, {exceed}/200 exceeded 0.740 s. This is descriptive observed timing, not a guarantee or a new estimate of the genuine run deadline-miss rate.', '',
        '## Suggested figure caption', '',(measured/'FIGURE_CAPTION.txt').read_text().strip(), '',
        '## Conservative Results wording', '',
        'In a separate CPU microbenchmark with synthetic cached representations, increasing the total population from 50 to 500 clients (with 10% candidates) increased median cached-ABC decision time from 7.39 to 34.00 ms for CIFAR-sized representations and from 6.70 to 42.09 ms for FEMNIST-sized representations. At 500 clients the corresponding greedy medians were 25.75 and 34.33 ms. No measured decision exceeded the 740 ms reserve. These measurements characterize the computational cost of the tested decision workloads, not worst-case latency, real-device replay latency, or learning improvement.', '',
        '## Reproduction and integrity', '',
        'The exact protocol was saved before the timing loops. The first local preparation check stopped at a result-field lookup before any timing table was produced; its folder remains preserved separately. The corrected check uses the production `final_group` field; no workload seed, algorithm, hyperparameter or numerical setting was tuned from timing outcomes.', '',
        'Notebook checks cover all 120 unique original greedy run specs, per-piece counts, disabled-by-default guards, embedded controller hashes, empty export/restore for both datasets, shared wall-time budget, and accepted-credit/cached-mode equivalence. No actual GPU training was used to validate this newly combined notebook. Fresh genuine outputs must still be checked before reporting results.', '',
        'Frozen scientific bundle identity: `0a0e52dd3b329c92f88c1e451ba05ec2d7f4db4822cc81a3a496f6fc2e142c29`.', '',
        'To repeat ONLY the no-training timing check locally, use a fresh output path and the frozen source root:', '',
        '```bash',
        'PYTHONPATH=outputs/offline-environment-repair/final/cached-abc-offline-v4/src .venv/bin/python scripts/cached_scheduler_scaling.py --source-root outputs/offline-environment-repair/final/cached-abc-offline-v4/src --output outputs/cached-scaling-new-host',
        '```', '',
        'The notebook also contains an optional RUN_SCALABILITY guard for a new Kaggle-host timing export; leave it False if using the already supplied CPU figure. Do not pool those hardware-specific timings. Original experiment results and old scaling plots were not modified.']
    (ready/'EVIDENCE_FOR_CHAT.md').write_text('\n'.join(text)+'\n')
    manifest={p.relative_to(ready).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(ready.rglob('*')) if p.is_file()}
    (ready/'DELIVERY_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
    target=root/'greedy-notebook-and-scaling-evidence.zip'
    if target.exists():raise FileExistsError(target)
    with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(ready.rglob('*')):
            if path.is_file():z.write(path,path.relative_to(ready).as_posix())
    print(target)
    print(ready/'EVIDENCE_FOR_CHAT.md')


if __name__=='__main__':main()
