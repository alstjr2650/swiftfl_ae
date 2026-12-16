"""Paired FEMNIST comparisons and a separate one-seed controller experiment."""

import json
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator

from run_traffic_experiment import MODES, SEEDS, THRESHOLDS, verified_runs


SWIFT = MODES[:-1]
NAMES = {'fifo': 'FIFO', 'strict': 'Strict', 'fixed': 'Fixed 30%',
         'adaptive': 'Adaptive', 'fedavg': 'FedAvg', 'fixed05': 'Fixed 5%'}
INK = '#182e42'
MUTED = '#4d6577'
TEAL = '#00786f'
ORANGE = '#c35b28'
BLUE = '#48769a'
GRID = '#dce5eb'


def load_run(root, mode, seed, rounds, profile='X', rate=30):
    folder = root / 'femnist' / f'{mode}_{profile}_{rate}mbps_s{seed}_r{rounds}'
    for path, data in verified_runs(folder, rounds, mode):
        if data['seed'] != seed or data['profile'] != profile or data['shared_mbps'] != rate:
            raise ValueError(f'Mismatched study conditions in {path}')
        data['source'] = path.relative_to(root).as_posix()
        return data
    raise SystemExit(f'No verified study result under {folder}. Resume the study first.')


def check_pair(reference, other):
    for key in ('seed', 'slow_clients', 'target_val_acc', 'round_budget', 'chunk_bytes'):
        if reference[key] != other[key]:
            raise ValueError(f'Unmatched {key} in {other["source"]}')
    for base, row in zip(reference['rounds'], other['rounds']):
        if base['normal_clients'] != row['normal_clients']:
            raise ValueError(f'Normal selection differs at round {row["round"] + 1} '
                             f'in {other["source"]}')
        if (other['method'].lower() != 'fedavg'
                and base['applied_spec_clients'] != row['applied_spec_clients']):
            raise ValueError(f'Applied speculative clients differ in {other["source"]}')


def collect(root, rounds, seeds):
    runs = {mode: [load_run(root, mode, seed, rounds) for seed in seeds]
            for mode in MODES}
    for group in runs.values():
        for base, other in zip(runs['fifo'], group):
            check_pair(base, other)
    extras = ['fixed05'] + [name for name in THRESHOLDS if name != 'adaptive']
    controls = {name: load_run(root, name, seeds[0], rounds) for name in extras}
    for run in controls.values():
        check_pair(runs['fifo'][0], run)
    controls.update(fixed=runs['fixed'][0], adaptive=runs['adaptive'][0])
    dynamic = load_run(root, 'adaptive', seeds[0], rounds, 'D', 100)
    if not dynamic['drop_normal_delay_samples']:
        raise ValueError('The D run contains no samples near the capacity drop')
    return runs, controls, dynamic


def compact(run):
    return {key: run[key] for key in (
        'source', 'seed', 'policy', 'profile', 'shared_mbps', 'initial_rho',
        'normal_chunk_queue_mean_s', 'normal_chunk_queue_p95_s',
        'update_latency', 'spec_active', 'min_rho_fraction_when_contested',
        'contested_dispatches', 'simulation_s', 'experiment_wall_s', 'final_test_acc',
        'spec_jobs_executed', 'spec_unique_updates_applied', 'bytes',
        'target_val_acc', 'tta_status', 'tta_s', 'low_s', 'high_s', 'drop_window_s')}


def round_times(run):
    """Measure both readiness times from the previous aggregation in this run."""
    start = 0.
    result = []
    for row in run['rounds']:
        result.append({
            'normal': row['normal_ready_s'] - start,
            'spec': None if row['spec_ready_s'] is None else row['spec_ready_s'] - start,
            'aggregate': row['aggregate_s'] - start,
        })
        start = row['aggregate_s']
    return result


def write_explorer(output, runs):
    data = [{'seed': base['seed'], 'fifo': round_times(base),
             'adaptive': round_times(adaptive)}
            for base, adaptive in zip(runs['fifo'], runs['adaptive'])]
    template = Path(__file__).with_name('traffic_study.html').read_text(encoding='utf-8')
    page = template.replace('__ROUND_DATA__', json.dumps(data, allow_nan=False))
    (output / 'rounds.html').write_text(page, encoding='utf-8')


def figure(title, subtitle):
    fig = plt.figure(figsize=(15, 8.8), facecolor='white')
    fig.text(.055, .922, title, fontsize=23, weight='bold', color=INK)
    fig.text(.055, .872, subtitle, fontsize=12, color=MUTED)
    return fig


def caption(fig, y, text):
    fig.text(.055, y, text, size=11, color=MUTED)


def style_axis(axis, heading, grid='x'):
    axis.set_title(heading, loc='left', color=INK, fontsize=14, pad=13, weight='bold')
    axis.set_axisbelow(True)
    axis.grid(axis=grid, color=GRID, linewidth=.7)
    axis.tick_params(length=0, pad=7, labelsize=10, colors=MUTED)
    for spine in axis.spines.values():
        spine.set_visible(False)


def bars(axis, heading, names, values, highlight, show_names=True):
    style_axis(axis, heading)
    means = [mean(series) for series in values]
    limit = max(max(series) for series in values) or 1
    for y, (value, series) in enumerate(zip(means, values)):
        color = TEAL if y == highlight else '#84a3bc'
        axis.barh(y, value, color=color, height=.50)
        if len(series) > 1:
            axis.plot([min(series), max(series)], [y, y], color=INK, lw=1.3,
                      marker='|', markersize=8)
        axis.text(max(series) + limit * .035, y, f'{value:.2f}', va='center',
                  size=10.5, color=INK, weight='bold')
    axis.set_yticks(range(len(names)), names if show_names else [''] * len(names))
    axis.invert_yaxis()
    axis.set_xlim(0, limit * 1.29)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=2))


def summary_figure(runs):
    ref = runs['fifo'][0]
    active = ref['spec_active']['rounds']
    n = len(runs['fifo'])
    fig = figure('공유 업링크에서 어느 트래픽이 더 빨리 도착했을까?',
                 f'FEMNIST   /   X 환경   /   공유 30 Mbps   /   100명 중 20명의 접속 속도 5 Mbps'
                 f'   /   동일 조건의 시드 {n}개')
    note = '막대는 시드별 지표의 평균, 가는 선은 최솟값~최댓값    ·    ' if n > 1 else ''
    caption(fig, .807, f'두 종류가 모두 필요한 {active[0]+1}~{active[-1]+1}라운드'
            f'    ·    {note}짧을수록 빠름')
    names = [NAMES[key] for key in SWIFT]
    measures = [
        ('Normal  큐 대기 p95 (초)', lambda d: d['normal_chunk_queue_p95_s']),
        ('Normal  업데이트 평균 (초)', lambda d: d['update_latency']['normal']['mean_s']),
        ('Speculative  업데이트 평균 (초)', lambda d: d['update_latency']['spec']['mean_s']),
    ]
    for i, (heading, metric) in enumerate(measures):
        values = [[metric(run['spec_active']) for run in runs[key]] for key in SWIFT]
        axis = fig.add_axes([.129 + .288*i, .485, .245, .244])
        bars(axis, heading, names, values, 3, show_names=i == 0)
    target = ref['target_val_acc'] * 100
    fig.text(.055, .385, f'전체 {ref["round_budget"]}라운드 성과', color=INK,
             size=15, weight='bold')
    delta = mean(a['rounds'][-1]['aggregate_s'] - f['rounds'][-1]['aggregate_s']
                 for a, f in zip(runs['adaptive'], runs['fifo']))
    fig.text(.268, .387, f'Adaptive와 FIFO의 평균 최종 집계 시각 차이    {abs(delta):,.2f}초'
             '    ·    시뮬레이션 기준', size=11, color=MUTED)
    table = fig.add_axes([.055, .097, .89, .267])
    table.axis('off')
    headers = ['방식', 'Normal 큐 p95', 'Normal 전송 평균', '최종 집계 시각',
               '최종 테스트 정확도', f'검증 {target:g}% 도달']
    cells = []
    for mode, group in runs.items():
        hits = sum(r['tta_s'] is not None for r in group)
        cells.append([NAMES[mode],
                      f"{mean(r['normal_chunk_queue_p95_s'] for r in group):.2f}초",
                      f"{mean(r['update_latency']['normal']['mean_s'] for r in group):.2f}초",
                      f"{mean(r['rounds'][-1]['aggregate_s'] for r in group):,.2f}초",
                      f"{100*mean(r['final_test_acc'] for r in group):.2f}%",
                      f'{hits} / {n}'])
    artist = table.table(cellText=cells, colLabels=headers, cellLoc='center', bbox=[0, 0, 1, 1])
    artist.auto_set_font_size(False)
    artist.set_fontsize(11)
    for (row, _), cell in artist.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_facecolor('#eef3f8' if row % 2 else '#f8fafc')
        cell.set_text_props(color=INK)
        if row == 0:
            cell.set_facecolor(INK)
            cell.set_text_props(color='white', weight='bold')
        if row == 4:
            cell.set_facecolor('#d7efea')
            cell.set_text_props(color=TEAL, weight='bold')
    caption(fig, .044, '전송 시간은 업데이트 준비부터 서버가 전부 받을 때까지 잰다. '
            '큐 p95가 20초면 Normal 조각의 95%가 게이트웨이 도착 후 20초 안에 전송을 시작했다는 뜻이다.')
    return fig


def timing_figure(runs):
    first = runs['fifo'][0]
    rnd = first['spec_active']['rounds'][0]
    fig = figure('서버는 두 종류의 필수 결과가 모두 모이면 집계한다',
                 f'X 환경   /   공유 30 Mbps   /   시드 {first["seed"]}'
                 f'   /   첫 공동 집계인 {rnd+1}라운드를 예로 든 시뮬레이션 시간')
    axis = fig.add_axes([.136, .533, .793, .228])
    style_axis(axis, f'{rnd+1}라운드 시작부터 필수 결과가 모일 때까지 (초)')
    names = [NAMES[mode] for mode in SWIFT]
    for i, mode in enumerate(SWIFT):
        row = round_times(runs[mode][0])[rnd]
        end = row['aggregate']
        for offset, key, color in [(-.175, 'normal', BLUE), (.175, 'spec', ORANGE)]:
            duration = row[key]
            axis.barh(i + offset, duration, .305, color=color)
            axis.text(duration - 1, i + offset, f'{duration:.2f}', color='white',
                      ha='right', va='center', size=9, weight='bold')
        axis.vlines(end, i-.32, i+.32, color=INK, lw=2.2)
        axis.annotate(f'집계 {end:.2f}초', (end, i), xytext=(8, 0),
                      textcoords='offset points', va='center', size=10, color=INK)
    axis.set_yticks(range(4), names)
    axis.invert_yaxis()
    axis.set_xlim(0, axis.get_xlim()[1] * 1.11)
    fig.text(.677, .783, '■  Normal 10명', color=BLUE, weight='bold')
    fig.text(.80, .783, '■  Speculative 3명', color=ORANGE, weight='bold')
    dots = fig.add_axes([.106, .129, .348, .265])
    style_axis(dots, '시드별 Normal 큐 대기 p95 (초)', grid='y')
    for j, run in enumerate(runs['fifo']):
        values = [runs[key][j]['spec_active']['normal_chunk_queue_p95_s'] for key in SWIFT]
        dots.plot(names, values, marker='o', label=str(run['seed']), lw=1.8)
    dots.legend(frameon=False, loc='upper left', ncol=3, fontsize=9)
    dots.margins(x=.09, y=.36)
    acc = fig.add_axes([.58, .129, .352, .265])
    style_axis(acc, f'검증 정확도 (%)   ·   시드 {first["seed"]}', grid='y')
    for key in MODES:
        series = runs[key][0]['evaluations']
        acc.plot([item['time_s'] for item in series], [item['val_acc']*100 for item in series],
                 marker='.', label=NAMES[key])
    acc.axhline(first['target_val_acc'] * 100, color=MUTED, lw=1.2, ls='--')
    acc.legend(frameon=False, fontsize=8, loc='lower right', ncol=2)
    acc.set_xlabel('학습 시작부터 경과한 시뮬레이션 시간 (초)', labelpad=7, color=MUTED)
    caption(fig, .035, '왼쪽은 두 종류가 모두 필요한 라운드에서 계산했다. '
            '오른쪽 점선은 검증 목표이며, 평가 시각과 정확도가 같은 선은 겹쳐 보인다.')
    return fig


def feedback_figure(controls, dynamic):
    fig = figure('혼잡 판단 기준에 따라 대기시간이 어떻게 달라질까?',
                 f'보조 실험   /   시드 {dynamic["seed"]}   /   상단은 X 환경 30 Mbps의 공동 집계 라운드'
                 '   /   하단은 D 환경에서 일시적으로 회선 속도를 낮춘 구간')
    order = ['fixed', 'fixed05', *THRESHOLDS]
    names = [NAMES['fixed'], NAMES['fixed05']]
    names += [f'{low:g}초 / {high:g}초' for low, high in THRESHOLDS.values()]
    metrics = [
        ('Normal  큐 p95 (초)', lambda row: row['normal_chunk_queue_p95_s']),
        ('Normal  전송 평균 (초)', lambda row: row['update_latency']['normal']['mean_s']),
        ('Speculative  전송 평균 (초)', lambda row: row['update_latency']['spec']['mean_s']),
    ]
    for i, (heading, metric) in enumerate(metrics):
        values = [[metric(controls[key]['spec_active'])] for key in order]
        bars(fig.add_axes([.15 + .28*i, .545, .236, .235]),
             heading, names, values, 2, show_names=i == 0)
    floor_fraction = controls['adaptive']['min_rho_fraction_when_contested']
    note = (f'두 큐가 경쟁한 시점의 {floor_fraction:.1%}에서 5%를 사용했다.'
            if floor_fraction is not None else '두 큐가 동시에 대기한 시점이 없었다.')
    caption(fig, .477, '아래 네 줄은 Adaptive의 낮은 기준 / 높은 기준이다. '
            '청록색은 기본 설정이다. ' + note)
    start, end = dynamic['drop_window_s']
    rate = dynamic['shared_mbps']
    fig.text(.055, .414, f'D 환경   ·   공유 회선 {rate:g} → {rate / 3:.1f} → {rate:g} Mbps',
             fontsize=15, weight='bold', color=INK)
    fig.text(.655, .414, f'주황색 영역은 용량 감소 구간  {start:.1f}~{end:.1f}초',
             size=11, color=ORANGE)
    delay = fig.add_axes([.146, .265, .78, .115])
    share = fig.add_axes([.146, .114, .78, .115], sharex=delay)
    samples = dynamic['drop_normal_delay_samples']
    for axis in [delay, share]:
        axis.set_axisbelow(True)
        axis.grid(axis='y', color=GRID)
        axis.axvspan(start, end, color='#fce7d6', zorder=-1)
        axis.tick_params(colors=MUTED, length=0, pad=5)
        for spine in axis.spines.values():
            spine.set_visible(False)
    delay.plot([t for t, _ in samples], [value or 0 for _, value in samples],
               color=BLUE, lw=1.8)
    delay.axhline(dynamic['high_s'], color=MUTED, ls='--', lw=1)
    delay.set_ylim(bottom=0)
    delay.yaxis.set_major_locator(MaxNLocator(nbins=3))
    delay.tick_params(labelbottom=False)
    delay.set_ylabel('Normal 선두\n대기시간 (초)', rotation=0, va='center', labelpad=48, color=INK)
    changes = dynamic['rho_history']
    # Include the value already in effect at the left edge of this time window.
    initial = next(v for t, v in reversed(changes) if t <= samples[0][0])
    changes = ([(samples[0][0], initial)] +
               [(t, v) for t, v in changes if samples[0][0] < t <= samples[-1][0]])
    changes.append((samples[-1][0], changes[-1][1]))
    share.step([t for t, _ in changes], [100 * rho for _, rho in changes],
               where='post', lw=2.1, color=TEAL)
    share.set_xlim(samples[0][0], samples[-1][0])
    peak = max(value for _, value in changes)
    if peak <= .20:
        share.set_ylim(0, 21)
        share.set_yticks([5, 10, 15, 20])
    else:
        share.set_ylim(0, 85)
        share.set_yticks([5, 30, 55, 80])
    share.set_ylabel('Speculative\n설정 비율 (%)', rotation=0, va='center', labelpad=48, color=INK)
    share.set_xlabel('시뮬레이션 시간 (초)', color=MUTED)
    caption(fig, .029, f'점선은 높은 기준({dynamic["high_s"]:g}초)이다. 빈 Normal 큐는 0초로 그렸고, '
            '제어기는 빈 큐를 낮은 지연으로 세지 않는다. 설정 비율은 두 큐가 모두 찬 순간에만 적용된다.')
    return fig


def plot_study(root, rounds, seeds=None):
    seeds = list(dict.fromkeys(seeds or SEEDS))
    runs, controls, dynamic = collect(root, rounds, seeds)
    output = root / ('figures_r' + str(rounds) + '_s' + '_'.join(map(str, seeds)))
    output.mkdir(parents=True, exist_ok=True)
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    font = next((name for name in ('Malgun Gothic', 'AppleGothic', 'Noto Sans CJK KR',
                                   'NanumGothic') if name in fonts), None)
    if not font:
        raise SystemExit('Install a Korean font such as Malgun Gothic or NanumGothic.')
    with plt.rc_context({'font.family': font, 'font.size': 11, 'axes.unicode_minus': False}):
        for name, draw, arguments in [('summary', summary_figure, (runs,)),
                                      ('timing', timing_figure, (runs,)),
                                      ('feedback', feedback_figure, (controls, dynamic))]:
            fig = draw(*arguments)
            fig.savefig(output / f'{name}.png', dpi=150)
            plt.close(fig)
    report = {
        'paired': {name: [compact(run) for run in group] for name, group in runs.items()},
        'sensitivity': {name: compact(run) for name, run in controls.items()},
        'dynamic': compact(dynamic),
    }
    (output / 'results.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    write_explorer(output, runs)
    return output
