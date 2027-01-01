"""Export cached-ABC-only figures from existing measurements; never rebenchmark."""
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import zipfile


def main():
    source=Path('outputs/cached-greedy-delivery/ready/scaling')
    target=Path('outputs/cached-abc-only-scalability')
    target.mkdir(exist_ok=False)
    os.environ['MPLBACKEND']='Agg'
    os.environ['MPLCONFIGDIR']=str(target/'mpl-cache')
    import matplotlib.pyplot as plt
    def select(name):
        with (source/name).open() as f:
            reader=csv.DictReader(f)
            fields=reader.fieldnames
            rows=[r for r in reader if r['method']=='abc_cached']
        with (target/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
        return rows
    summary=select('scheduler_scalability.csv')
    raw=select('raw_timings.csv')
    assert len(summary)==10 and len(raw)==100
    fig,ax=plt.subplots(figsize=(6.3,3.7),constrained_layout=True)
    for task,label,color,marker in [('cifar10','CIFAR-10-sized vectors','#2166ac','o'),
                                     ('femnist','FEMNIST-sized vectors','#b35806','s')]:
        rows=sorted([r for r in summary if r['task']==task],key=lambda r:int(r['clients']))
        x=[int(r['clients']) for r in rows]
        ax.plot(x,[float(r['median_ms']) for r in rows],'-'+marker,color=color,label=label,markersize=4)
        ax.fill_between(x,[float(r['q25_ms']) for r in rows],[float(r['q75_ms']) for r in rows],color=color,alpha=.15)
    ax.set_xlabel('Total clients (10% candidates)')
    ax.set_ylabel('Cached-ABC decision time (ms)')
    ax.set_xticks([50,100,200,300,500]);ax.set_ylim(bottom=0)
    ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=9)
    for suffix in ('pdf','svg','png'):
        fig.savefig(target/f'cached_abc_scalability.{suffix}',dpi=200)
    plt.close(fig)
    for name in ('environment.json','protocol.json','cached_scheduler_scaling.py'):
        shutil.copyfile(source/name,target/name)
    text=['# Cached ABC only: scheduler scaling evidence', '',
          'This figure contains **only cached ABC**. Greedy training is a separate ablation and is not shown. The existing greedy-only Kaggle notebook is unchanged.', '',
          'The plot is an export-only filtering of the already completed synthetic CPU timing benchmark. No additional timing, training, model construction, probes, or evaluation was run for this export. The original measurements (including the greedy timing comparison) remain intact. `protocol.json` records that original two-method measurement protocol; only rows with `method=abc_cached` are included in this export.', '',
          '## Results', '',
          '| Cached-vector workload | Total clients | Candidates | Observations | Median ms | Q25–Q75 ms | p95 ms | Maximum ms | >740 ms |',
          '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in summary:
        text.append(f'| {r["task"]} | {r["clients"]} | {r["candidates"]} | {r["observations"]} | {float(r["median_ms"]):.2f} | {float(r["q25_ms"]):.2f}–{float(r["q75_ms"]):.2f} | {float(r["p95_ms"]):.2f} | {float(r["maximum_ms"]):.2f} | {r["exceeds_0740_seconds"]}/10 |')
    text+=['', '## Caption for the paper', '',
           'Cached-ABC scheduler decision time versus total client population in a separate CPU computational microbenchmark. Lines show medians and shading shows interquartile ranges across ten measured synthetic snapshots after three warm-ups per workload and client count. Exactly 10% of clients are candidates. Synthetic cached vectors have the final-head dimensions of the CIFAR-10 (650) and FEMNIST (7,998) models; no models are trained or evaluated. The timer includes report declaration, cache handling, capacity-reference construction/optimization, similarity and search. It excludes policy/workload setup, feedback, probes, serialization and training.', '',
           '## Scope and limitations', '',
           '- These are synthetic decision-time measurements, not genuine training/replay latency or a worst-case bound. A population of 500 means 50 candidates, not 500 simultaneous candidates.',
           '- All candidate caches are populated. The source protocol specifies artificial queues, probability estimates and reservations. Do not describe those vectors or costs as empirical gradient/device observations.',
           '- CPU: AMD Ryzen 7 7730U; two intra-op threads and one inter-op thread. The exact recorded software/host identity is in environment.json. These are not Kaggle GPU end-to-end timings.',
           '- There are 100 measured cached-ABC decisions in this export. None exceeded 740 ms; that is an observation, not a deadline guarantee or the main experiment deadline-miss rate.',
           '- Model/dataset names label vector sizes only. No fairness, accuracy, or learning-convergence claim follows from this figure.',
           '- This computational benchmark was added after main-result inspection. No new statistical tests or changes to frozen comparisons were made.', '',
           '## Suggested brief result statement', '',
           'With 10% of clients treated as candidates, median cached-ABC decision time increased from 7.39 to 34.00 ms for CIFAR-sized cached representations and from 6.70 to 42.09 ms for FEMNIST-sized representations as the population grew from 50 to 500 clients. These results describe the tested synthetic CPU workloads, not an end-to-end training or worst-case latency guarantee.', '',
           '## Provenance', '',
           f'Original measurement source: `{source}`.',
           'Original scientific bundle: `0a0e52dd3b329c92f88c1e451ba05ec2d7f4db4822cc81a3a496f6fc2e142c29`.',
           'The original protocol is copied unchanged; the export operation selects cached ABC only.', '']
    (target/'EVIDENCE_FOR_CHAT.md').write_text('\n'.join(text))
    manifest=dict(export='cached-abc-only-export-v1',measurements_rerun=False,
        source_files={n:hashlib.sha256((source/n).read_bytes()).hexdigest()
                      for n in ('scheduler_scalability.csv','raw_timings.csv','protocol.json','environment.json')},
        files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in target.iterdir() if p.is_file()})
    (target/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
    archive=target.parent/'cached-abc-only-scalability.zip'
    if archive.exists():raise FileExistsError(archive)
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(target.iterdir()):
            if p.is_file():z.write(p,p.name)
    print(archive)


if __name__=='__main__':main()
