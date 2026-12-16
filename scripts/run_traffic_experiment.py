"""Run paired experiments based on the official standalone FEMNIST YAML."""

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter

from traffic_dependencies import use_workspace_dependencies


ROOT = Path(__file__).resolve().parents[1]
MODES = ('fifo', 'strict', 'fixed', 'adaptive', 'fedavg')
THRESHOLDS = {'adaptive': (0.1, 0.3), 'adaptive_1_3': (1., 3.),
              'adaptive_3_10': (3., 10.), 'adaptive_5_15': (5., 15.)}
SEEDS = (12345, 12346, 12347)


def scheduler_settings(mode):
    low, high = THRESHOLDS.get(mode, THRESHOLDS['adaptive'])
    policy = {'fedavg': 'fifo', 'fixed05': 'fixed'}.get(mode, mode)
    return {'policy': 'adaptive' if mode in THRESHOLDS else policy,
            'low_s': low, 'high_s': high,
            'rho': .05 if mode == 'fixed05' else .30}


def toy_femnist(root):
    """Write a small, deterministic LEAF fixture for the standalone test."""
    import torch

    generator = torch.Generator().manual_seed(1234)
    processed = root / 'femnist' / 'processed'
    for client in range(12):
        folder = processed / f'task_{client}'
        folder.mkdir(parents=True, exist_ok=True)
        for split, count in [('train', 20), ('val', 5), ('test', 5)]:
            images = torch.randint(0, 256, (count, 784), generator=generator,
                                   dtype=torch.uint8)
            labels = torch.arange(count) % 62
            torch.save((images, labels), folder / f'{split}.pt')


def verified_runs(directory, rounds, mode):
    """Ignore unfinished writes or runs that the training process failed to finish."""
    paths = directory.rglob('traffic_metrics.json')
    for path in sorted(paths, key=lambda item: item.stat().st_mtime, reverse=True):
        try:
            report = json.loads(path.read_text(encoding='utf-8'))
            if 'experiment_options' not in report:
                continue
            verify(report, rounds, mode)
        except (json.JSONDecodeError, KeyError, RuntimeError) as error:
            print(f'Skipping invalid result {path}: {error}', file=sys.stderr)
            continue
        yield path, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('pilot', 'compare', 'full', 'smoke', 'study'))
    parser.add_argument('--rounds', type=int)
    parser.add_argument('--seeds', type=int, nargs='+')
    parser.add_argument('--profiles', choices=('H', 'X', 'D'), nargs='+')
    parser.add_argument('--mbps', choices=(10, 30, 100), type=int, nargs='+')
    parser.add_argument('--target', type=float, default=0.70)
    parser.add_argument('--drop-start', type=float, help='Absolute simulated seconds')
    parser.add_argument('--drop-end', type=float, help='Absolute simulated seconds')
    parser.add_argument('--jobs', type=int, default=1, help='Concurrent training runs')
    parser.add_argument('--resume', action='store_true', help='Reuse verified runs of this study')
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()
    use_workspace_dependencies()
    full = args.stage == 'full'
    smoke = args.stage == 'smoke'
    study = args.stage == 'study'
    default_rounds = {'full': 500, 'study': 50}.get(args.stage, 10)
    rounds = args.rounds if args.rounds is not None else default_rounds
    if rounds < 9:
        parser.error('At least 9 rounds are needed for speculative aggregation')
    if args.drop_start is not None or args.drop_end is not None:
        # Preserve the old absolute interval for callers overriding just one end.
        if args.drop_start is None:
            args.drop_start = 15.0
        if args.drop_end is None:
            args.drop_end = 45.0
    if args.drop_start is not None and not 0 <= args.drop_start < args.drop_end:
        parser.error('Expected 0 <= drop-start < drop-end')
    if args.jobs < 1:
        parser.error('Expected at least one job')
    if args.resume and not study:
        parser.error('--resume requires the study stage')
    if study and (args.profiles or args.mbps):
        parser.error('The study pairs X at 30 Mbps with a D probe at 100 Mbps')
    modes = ('adaptive',) if args.stage in ('pilot', 'smoke') else MODES
    seeds = args.seeds or (SEEDS if full or study else [12345])
    profiles = args.profiles or (['H', 'X', 'D'] if full else ['H'])
    rates = args.mbps or ([10, 30, 100] if full else [30])
    data_root = 'data/traffic_synthetic' if smoke else 'data/traffic_femnist'
    if smoke:
        toy_femnist(ROOT / data_root)

    if study:
        runs = list(product(seeds, ['X'], [30], modes))
        runs.extend((seeds[0], 'X', 30, name)
                    for name in THRESHOLDS if name != 'adaptive')
        runs.extend([(seeds[0], 'X', 30, 'fixed05'), (seeds[0], 'D', 100, 'adaptive')])
    else:
        runs = list(product(seeds, profiles, rates, modes))
    runs = list(dict.fromkeys(runs))

    def train(run):
        return train_one(args, rounds, data_root, *run)

    # LEAF creates all split files on first use. Only one writer may run then.
    if args.jobs > 1 and not (ROOT / data_root / 'femnist/processed/task_99/val.pt').exists():
        train(runs.pop(0))
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for path in pool.map(train, runs):
            print(path, flush=True)


def train_one(args, rounds, data_root, seed, profile, rate, mode):
    smoke = args.stage == 'smoke'
    label = f'{mode}_{profile}_{rate}mbps_s{seed}_r{rounds}'
    outdir = f'exp/traffic/{args.stage}'
    expected = ROOT / outdir / 'femnist' / label
    relative = args.drop_start is None
    options = {
        'outdir': outdir, 'expname': label, 'seed': seed,
        'use_gpu': not (args.cpu or smoke),
        'federate.total_round_num': rounds,
        'federate.merge_val_data': True,
        'data.root': data_root, 'data.splits': [0.7, 0.1, 0.2],
        'eval.split': ['val', 'test'],
        'eval.freq': 1 if rounds <= 10 else 10,
        'traffic.enabled': True, 'traffic.profile': profile,
        'traffic.shared_mbps': rate, 'traffic.target_val_acc': args.target,
        **{f'traffic.{key}': value for key, value in scheduler_settings(mode).items()},
        'traffic.drop_after_warmup': relative and profile == 'D',
        'traffic.drop_start_s': 30.0 if relative else args.drop_start,
        'traffic.drop_end_s': 100.0 if relative else args.drop_end,
        'spec.sample_client_num': 3,
    }
    if mode == 'fedavg':
        options.update({'federate.method': 'fedavg', 'spec.use': False,
                        'spec.start_spec_round': 6})
    if smoke:
        options.update({'federate.client_num': 12, 'federate.sample_client_num': 4,
                        'spec.predictor.epochs': 1})
    command = [sys.executable, '-m', 'federatedscope.main', '--cfg',
               'scripts/example/swiftfl_convnet2_on_femnist.yaml']
    for key, value in options.items():
        command.extend((key, value if isinstance(value, str) else repr(value)))
    if args.resume:
        for path, report in verified_runs(expected, rounds, mode):
            if report.get('experiment_options') == options:
                return path
    before = set(expected.glob('**/traffic_metrics.json'))
    print(f'Running {label}', flush=True)
    env = os.environ.copy()
    if args.jobs > 1 and args.cpu:
        env.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    start = perf_counter()
    if args.jobs > 1:
        log = ROOT / outdir / f'{label}.log'
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open('w', encoding='utf-8') as stream:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream,
                                    stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'Training failed, see {log}')
    else:
        subprocess.run(command, cwd=ROOT, env=env, check=True)
    wall = perf_counter() - start
    paths = set(expected.glob('**/traffic_metrics.json')) - before
    if len(paths) != 1:
        raise RuntimeError(f'Expected one new result under {expected}')
    path = paths.pop()
    report = json.loads(path.read_text(encoding='utf-8'))
    verify(report, rounds, mode, normal_quota=4 if smoke else 10)
    report['experiment_options'] = options
    report['experiment_wall_s'] = wall
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(report, indent=2), encoding='utf-8')
    tmp.replace(path)
    return path


def verify(report, rounds, mode, normal_quota=10):
    for key, value in scheduler_settings(mode).items():
        if report['initial_rho' if key == 'rho' else key] != value:
            raise RuntimeError(f'Unexpected {key} setting for {mode}')
    if report['completed_rounds'] != rounds or report['final_test_acc'] is None \
            or report['tta_status'] == 'no_validation':
        raise RuntimeError('Missing completed rounds or evaluation')
    received = report['updates']
    ids = [item['payload_id'] for item in received]
    if len(ids) != len(set(ids)) or not received or not report['bytes']['download']:
        raise RuntimeError('Unexpected network delivery trace')
    if report['bytes']['access'] != report['bytes']['normal'] + report['bytes']['spec']:
        raise RuntimeError('The access and shared links transferred different byte counts')
    if [r['round'] for r in report['rounds']] != list(range(rounds)):
        raise RuntimeError('Incomplete or duplicated aggregation rounds')
    # The official YAML predicts every round after the first eight.
    active = [] if mode == 'fedavg' else list(range(8, rounds))
    if report['spec_active']['rounds'] != active:
        raise RuntimeError('Unexpected speculative aggregation rounds')
    if not (report['spec_jobs_executed'] == report['spec_unique_updates_applied']
            == 3 * len(active)):
        raise RuntimeError('Inconsistent speculative execution and application counts')
    arrivals = defaultdict(list)
    for item in received:
        arrivals[item['version'], item['kind']].append(item)
    for row in report['rounds']:
        rnd = row['round']
        spec_quota = 3 if mode != 'fedavg' and rnd >= 8 else None
        if row['normal_required'] != normal_quota or row['spec_required'] != spec_quota:
            raise RuntimeError(f'Unexpected aggregation quota in round {rnd}')
        for kind, clients, quota in [('normal', row['normal_clients'], normal_quota),
                                     ('spec', row['applied_spec_clients'], spec_quota or 0)]:
            group = arrivals.pop((rnd, kind), [])
            if (len(group) != quota or len(set(clients)) != quota
                    or sorted(item['client'] for item in group) != clients):
                raise RuntimeError(f'Received and applied {kind} updates differ in round {rnd}')
            last = max((item['received_s'] for item in group), default=None)
            if row[f'{kind}_ready_s'] != last:
                raise RuntimeError(f'Invalid {kind} completion time in round {rnd}')
        if row['aggregate_s'] != max(row['normal_ready_s'], row['spec_ready_s'] or 0):
            raise RuntimeError(f'Invalid aggregation time in round {rnd}')
    if arrivals:
        raise RuntimeError('Unexpected updates outside the experiment')


if __name__ == '__main__':
    main()
