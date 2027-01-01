"""No-training synthetic decision-time benchmark of the frozen cached policies.

This is a computational microbenchmark, not published replay or learning evidence.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--source-root', type=Path, required=True)
    p.add_argument('--warmups', type=int, default=3)
    p.add_argument('--repeats', type=int, default=10)
    p.add_argument('--clients', type=int, nargs='+', default=[50, 100, 200, 300, 500])
    args = p.parse_args()
    assert args.warmups >= 0 and args.repeats >= 2
    assert args.clients and all(n >= 10 for n in args.clients)
    assert not args.output.exists(), 'Use a fresh output folder; never overwrite timing evidence'
    args.output.mkdir(parents=True)
    for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
        os.environ[name] = '2'
    os.environ['MPLBACKEND'] = 'Agg'
    protocol = dict(kind='synthetic-cached-policy-decision-scaling-v1',
        client_counts=args.clients, candidates='exactly floor(N/10), chosen without replacement',
        tasks={'cifar10': {'cached_vector_dimension': 650}, 'femnist': {'cached_vector_dimension': 7998}},
        methods=['abc_cached', 'cached_greedy'], warmups=args.warmups, repeats=args.repeats,
        seed=20270101, threads=2, interop_threads=1,
        timing='perf_counter_ns around declare_reports plus prepare_selection only',
        excluded='policy/cache/workload setup, feedback, probes, CNN operations, training, evaluation, serialization',
        synthetic_state='all current candidates cached; independent standard-normal float32 vectors; Q~Uniform(0,2); p_hat~Uniform(0.45,0.85)',
        resources='examples integer [50,201); compute~Uniform(0.05,0.8); upload~Uniform(0.04,0.55) seconds',
        deadline=dict(opportunity_period_seconds=600., service_deadline_seconds=5.142,
                      upload_window_seconds=2.635, scheduler_reserve_seconds=.74, client_count_limit=10),
        metadata_seconds='0.00001 * candidate count',
        config='frozen default request_rate=0.1, coverage_weight=1.0, original estimator/reference/ABC settings',
        order='method order alternates within every matched observation',
        scope='new computational benchmark after inspection of main results; not an original frozen endpoint; no inferential tests')
    (args.output/'protocol.json').write_text(json.dumps(protocol, indent=2)+'\n')
    import numpy as np
    import torch
    import fcs
    expected = args.source_root.resolve()
    assert Path(fcs.__file__).resolve().is_relative_to(expected), (fcs.__file__, expected)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    def forbidden(*a, **kw):
        raise AssertionError('No model construction, forward passes, training or evaluation permitted')
    torch.nn.Module.__init__ = forbidden
    torch.nn.Module.__call__ = forbidden
    from fcs.baselines import BaselineClient
    from fcs.deadlines import DeadlineConfig, ResourceReservation, evaluate_deadline_group
    from fcs.revision.final_methods import policy_factory
    deadline = DeadlineConfig(**protocol['deadline'])
    rows = []
    for task_index, (task, description) in enumerate(protocol['tasks'].items()):
        for n in args.clients:
            for observation in range(-args.warmups, args.repeats):
                seed = protocol['seed'] + task_index*1_000_000 + n*1000 + observation + args.warmups
                rng = np.random.default_rng(seed)
                ids = tuple(f'client_{i:04d}' for i in range(n))
                population = tuple(BaselineClient(c, int(rng.integers(50, 201)),
                    float(rng.uniform(.05,.8)), float(rng.uniform(.04,.55))) for c in ids)
                positions = sorted(rng.choice(n, n//10, replace=False))
                candidates = {ids[i]: population[i] for i in positions}
                vectors = {c: rng.standard_normal(description['cached_vector_dimension']).astype(np.float32) for c in candidates}
                queue, acceptance = rng.uniform(0,2,n), rng.uniform(.45,.85,n)
                methods = protocol['methods'][::1 if observation % 2 == 0 else -1]
                for method in methods:
                    policy = policy_factory(method, population, seed, clients_per_round=10,
                        request_rate=.1, coverage_weight=1., reference_seed=seed % 2**32, options={})
                    policy.queue[:] = queue
                    policy.acceptance[:] = acceptance
                    policy.cache.entries = {c: dict(vector=v, dimension=len(v),
                        received_round=0, computed_round=0, synthetic=True) for c,v in vectors.items()}
                    metadata = .00001*len(candidates)
                    began = time.perf_counter_ns()
                    policy.declare_reports(1, tuple(candidates), 10)
                    decision = policy.prepare_selection(1, candidates, {}, deadline, metadata)
                    elapsed = (time.perf_counter_ns()-began)/1e9
                    reservations = {c: ResourceReservation(c, True, v.compute_seconds, v.upload_seconds) for c,v in candidates.items()}
                    group = decision.final_group
                    assert evaluate_deadline_group(group, reservations, deadline, metadata_seconds=metadata).feasible
                    if observation >= 0:
                        rows.append(dict(task=task, clients=n, candidates=len(candidates), method=method,
                            observation=observation, workload_seed=seed, seconds=elapsed,
                            selected=len(group), exceeds_0740_seconds=elapsed > .740))
            print(f'{task}: {n} clients finished (no model operations)', flush=True)
    def csv_file(name, values):
        with (args.output/name).open('w', newline='') as f:
            w=csv.DictWriter(f, fieldnames=list(values[0]));w.writeheader();w.writerows(values)
    csv_file('raw_timings.csv', rows)
    summaries=[]
    for task in protocol['tasks']:
        for n in args.clients:
            for method in protocol['methods']:
                values=[r['seconds'] for r in rows if (r['task'],r['clients'],r['method'])==(task,n,method)]
                summaries.append(dict(task=task, clients=n, candidates=n//10, method=method,
                    observations=len(values), median_ms=1000*statistics.median(values),
                    q25_ms=1000*float(np.percentile(values,25)), q75_ms=1000*float(np.percentile(values,75)),
                    p95_ms=1000*float(np.percentile(values,95)), maximum_ms=1000*max(values),
                    mean_ms=1000*statistics.mean(values), sample_sd_ms=1000*statistics.stdev(values),
                    exceeds_0740_seconds=sum(v > .740 for v in values)))
    csv_file('scheduler_scalability.csv', summaries)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes=plt.subplots(1,2, figsize=(8.4,3.3), sharey=True, constrained_layout=True)
    for ax, task in zip(axes, protocol['tasks']):
        for method,label,color in [('abc_cached','Cached ABC','#2166ac'),('cached_greedy','Cached greedy','#b35806')]:
            records=[r for r in summaries if r['task']==task and r['method']==method]
            x=[r['clients'] for r in records]
            ax.plot(x,[r['median_ms'] for r in records],'-o',label=label,color=color,markersize=4)
            ax.fill_between(x,[r['q25_ms'] for r in records],[r['q75_ms'] for r in records],color=color,alpha=.16)
        ax.set_title(task.upper()+'-sized cached vectors')
        ax.set_xlabel('Total clients (10% candidates)')
        ax.set_xticks(args.clients);ax.grid(alpha=.2);ax.legend(frameon=False,fontsize=8)
    axes[0].set_ylabel('Decision time (ms), median and IQR')
    for suffix in ('pdf','svg','png'):
        fig.savefig(args.output/f'scheduler_runtime.{suffix}', dpi=180)
    plt.close(fig)
    metadata=dict(python=platform.python_version(), platform=platform.platform(),
        processor=platform.processor(), cpu_count=os.cpu_count(), numpy=np.__version__, torch=torch.__version__,
        matplotlib=matplotlib.__version__, imported_fcs=fcs.__file__, device='CPU scheduler only',
        model_constructions=0, model_evaluations=0, training_runs=0,
        source_files={str(p.relative_to(expected)):hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in sorted((expected/'fcs').rglob('*.py'))})
    if Path('/proc/cpuinfo').exists():
        metadata['cpu_model']=next((l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')), 'unavailable')
    (args.output/'environment.json').write_text(json.dumps(metadata,indent=2)+'\n')
    caption='Scheduler decision time versus total client population for cached ABC and its matched greedy-only arm. Each point is the median of 10 synthetic snapshots after three warm-ups; shading is the interquartile range. Exactly 10% of clients are candidates and all candidate cache entries are populated with synthetic vectors of the corresponding model-head dimension. The timer includes report declaration, cache handling, capacity reference construction/optimization, similarity, and search. It excludes gradient generation, feedback, training, evaluation and serialization. This CPU computational benchmark is not replay-based end-to-end runtime or learning evidence; model names indicate vector dimensions, not trained model execution.'
    (args.output/'FIGURE_CAPTION.txt').write_text(caption+'\n')
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(args.output.iterdir()) if p.is_file()}
    (args.output/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(args.output/'scheduler_runtime.pdf')


if __name__ == '__main__':
    main()
