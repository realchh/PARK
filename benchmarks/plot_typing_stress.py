#!/usr/bin/env python3
"""Plot the five policy/scenario outcomes from the typing stress replay."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator


INK = '#17293b'
MUTED = '#4e6173'
GRID = '#dbe4ed'
OUTCOMES = [
    ('ttl', 'clean', 'TTL (32 s)', '#7253a2'),
    ('park_no_signals', 'clean', 'PARK (no signals)', '#527286'),
    ('park', 'clean', 'PARK (with signals)', '#007d78'),
    ('lru', 'clean', 'LRU', '#2f58a3'),
    ('park', 'abandoned_with_discard', 'PARK (interrupted + discard)', '#b55323'),
]
METRICS = ['gpu_average_mib', 'mean_extra_recovery_ms',
           'requests_with_recovery_delay', 'migration_gib']


def read_outcomes(source):
    metadata = json.loads((source / 'metadata.json').read_text())
    if metadata['config']['ttl_s'] != 32:
        raise ValueError('This comparison expects the tuned 32-second TTL baseline.')
    with (source / 'summary.csv').open(newline='') as handle:
        rows = [row for row in csv.DictReader(handle) if not row['expiry_s']]
    outcomes = []
    request_counts = set()
    for policy, scenario, label, color in OUTCOMES:
        selected = [row for row in rows if (row['policy'], row['scenario']) == (policy, scenario)]
        expected = 1 if scenario == 'clean' else len(metadata['seeds'])
        if len(selected) != expected:
            raise ValueError(f'Expected {expected} records for {label}, got {len(selected)}.')
        request_counts.update(int(row['requests']) for row in selected)
        outcomes.append({'label': label, 'color': color,
                         **{metric: mean(float(row[metric]) for row in selected) for metric in METRICS}})
    if len(request_counts) != 1 or any(row['gpu_average_mib'] <= 0 for row in outcomes):
        raise ValueError('Comparison requires matching request counts and positive cache occupancy.')
    return outcomes, request_counts.pop(), len(metadata['seeds']), metadata['discard_after_s']


def frontier(outcomes):
    def dominates(a, b):
        x, y = 'gpu_average_mib', 'mean_extra_recovery_ms'
        return a[x] <= b[x] and a[y] <= b[y] and (a[x] < b[x] or a[y] < b[y])

    return sorted((b for b in outcomes if not any(dominates(a, b) for a in outcomes)),
                  key=lambda row: row['gpu_average_mib'])


def style_axes(ax, grid_axis):
    ax.spines[['top', 'right', 'left', 'bottom']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis=grid_axis, color=GRID, linewidth=.8)
    ax.tick_params(axis='both', which='both', colors=MUTED, length=0, pad=8)


def save(fig, output, name):
    fig.savefig(output / f'{name}.png', dpi=240, facecolor='white')
    fig.savefig(output / f'{name}.pdf', facecolor='white')
    plt.close(fig)


def plot_frontier(outcomes, requests, seeds, discard_after_s, output):
    fig, ax = plt.subplots(figsize=(9.6, 5.7))
    fig.subplots_adjust(left=.125, right=.95, bottom=.22, top=.79)
    fig.text(.125, .93, 'Recovery delay vs. GPU cache held', fontsize=22, weight='bold', color=INK)
    fig.text(.125, .865, f'PARK policy replay  ·  {requests:,} held-out requests  ·  lower is better on both axes',
             color=MUTED, fontsize=11)
    style_axes(ax, 'both')
    ax.set_xscale('log')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:g}'))
    ax.yaxis.set_major_locator(MultipleLocator(1))
    ax.set_xlim(.095, 640)
    ax.set_ylim(0, 4.85)
    ax.set_xlabel('Average GPU cache held (MiB, log scale)', color=INK, labelpad=10)
    ax.set_ylabel('Mean extra recovery delay (ms/request)', color=INK, labelpad=12)

    edge = frontier(outcomes)
    ax.plot([p['gpu_average_mib'] for p in edge], [p['mean_extra_recovery_ms'] for p in edge],
            color='#91a4b6', linestyle='--', linewidth=1.5, zorder=2)
    marker_scale = 14
    offsets = [(16, 5), (17, 1), (16, -13), (-12, 12), (16, 8)]
    for row, (dx, dy) in zip(outcomes, offsets):
        point = row['gpu_average_mib'], row['mean_extra_recovery_ms']
        ax.scatter(*point, s=marker_scale * row['requests_with_recovery_delay'],
                   color=row['color'], linewidth=1.5, edgecolor='white', zorder=4)
        ax.annotate(row['label'], point, xytext=(dx, dy), textcoords='offset points',
                    ha='right' if dx < 0 else 'left', va='center', color=INK, fontsize=10,
                    bbox={'facecolor': 'white', 'edgecolor': 'none', 'pad': 2}, zorder=5)

    handles = [ax.scatter([], [], s=marker_scale * count, facecolor='#e1e8ef', edgecolor='#7890a6',
                          label=str(count)) for count in (5, 15, 35)]
    legend = ax.legend(handles=handles, title='Delayed requests', loc='upper right', ncol=3,
                       frameon=True, facecolor='white', edgecolor=GRID, framealpha=1,
                       labelspacing=1.2, handletextpad=.65, columnspacing=1.25, borderpad=1)
    legend.get_title().set_color(INK)
    for label in legend.get_texts():
        label.set_color(MUTED)
    fig.text(.125, .083, 'The dashed line connects nondominated outcomes. Average cache held includes idle gaps.',
             color=MUTED, fontsize=9)
    fig.text(.125, .05, f'Injected starts get a discard event after {discard_after_s:g} s. Results average {seeds} seeds.',
             color=MUTED, fontsize=9)
    save(fig, output, 'recovery-cache-pareto')


def plot_migration(outcomes, requests, seeds, discard_after_s, output):
    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    fig.subplots_adjust(left=.33, right=.94, bottom=.23, top=.78)
    fig.text(.08, .93, 'Data moved by cache policy', fontsize=22, weight='bold', color=INK)
    fig.text(.08, .865, f'PARK policy replay  ·  {requests:,} held-out requests', color=MUTED, fontsize=11)
    style_axes(ax, 'x')
    values = [row['migration_gib'] for row in outcomes]
    bars = ax.barh([row['label'] for row in outcomes], values,
                   color=[row['color'] for row in outcomes], height=.55)
    ax.invert_yaxis()
    ax.set_xlim(0, 132)
    ax.xaxis.set_major_locator(MultipleLocator(20))
    ax.set_xlabel('Total modeled KV migration (GiB)', color=INK, labelpad=10)
    ax.bar_label(bars, fmt='%.1f', color=INK, padding=6)
    fig.text(.08, .069, 'Migration sums modeled transfers across tiers and charges launched prefetches their full payload.',
             color=MUTED, fontsize=9)
    fig.text(.08, .036, f'Injected starts get a discard event after {discard_after_s:g} s. Results average {seeds} seeds.',
             color=MUTED, fontsize=9)
    save(fig, output, 'kv-migration-by-policy')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=Path('results/typing-stress-01'))
    args = parser.parse_args()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'pdf.fonttype': 42})
    outcomes, requests, seeds, discard_after_s = read_outcomes(args.results)
    plot_frontier(outcomes, requests, seeds, discard_after_s, args.results)
    plot_migration(outcomes, requests, seeds, discard_after_s, args.results)


if __name__ == '__main__':
    main()
