"""Plot live TTFT, readiness, and transfer bytes from the lead sweep aggregate."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


TIERS = ('CPU', 'SSD')
PREFIXES = (('8K', '#1368A0', 'o'), ('36K', '#B54129', 's'))


def groups(summary, tier, prefix, case):
    sweep = summary[f'{tier.lower()}_{prefix.lower()}']
    if not sweep['complete']:
        raise ValueError(f'Incomplete sweep for {tier} {prefix}.')
    return sorted((row for row in sweep['groups'] if row['case'] == case), key=lambda row: row['offset_ms'])


def style(axis):
    axis.spines[['top', 'right']].set_visible(False)
    axis.spines[['bottom', 'left']].set_color('#8995A1')
    axis.grid(axis='y', color='#E2E7ED', linewidth=0.8)
    axis.set_axisbelow(True)


def plot_lead(summary):
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.7), sharex='col', layout='constrained')
    fig.suptitle('Live prefetch readiness and time to first token', fontsize=17, fontweight='bold')
    for col, tier in enumerate(TIERS):
        latency, readiness = axes[:, col]
        latency.set_title(f'{tier} restoration', loc='left', fontweight='bold')
        for prefix, color, marker in PREFIXES:
            data = groups(summary, tier, prefix, 'lead')
            control, = groups(summary, tier, prefix, 'no_signal')
            offsets = [row['offset_ms'] for row in data]
            label = f"{prefix} ({control['trials']} trials per point)"
            latency.plot(offsets, [row['median_ttft_ms'] for row in data], color=color, marker=marker, label=label)
            latency.axhline(control['median_ttft_ms'], color=color, linestyle='--', linewidth=1, alpha=.75)
            readiness.plot(offsets, [row['gpu_ready'] / row['trials'] for row in data], color=color, marker=marker)
        latency.set_ylim(bottom=0)
        latency.legend(loc='best', frameon=False, fontsize=9)
        readiness.set_ylim(-.06, 1.06)
        readiness.set_yticks([0, .25, .5, .75, 1])
        readiness.yaxis.set_major_formatter(PercentFormatter(1))
        readiness.set_xlabel('Typing lead (ms)')
    axes[0, 0].set_ylabel('Median TTFT (ms)')
    axes[1, 0].set_ylabel('Prefix ready at request')
    fig.supxlabel('Dashed lines show the matching on-demand controls. RTX A6000, vLLM 0.35.0.', fontsize=10)
    for axis in axes.flat:
        style(axis)
    return fig


def plot_withdrawals(summary):
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.4), layout='constrained')
    fig.suptitle('KV transfers for withdrawn typing hints', fontsize=17, fontweight='bold')
    for row_index, tier in enumerate(TIERS):
        for col, (prefix, _, _) in enumerate(PREFIXES):
            axis = axes[row_index, col]
            data = groups(summary, tier, prefix, 'abandoned')
            offsets = [row['offset_ms'] for row in data]
            for field, label, color, marker in (
                ('mean_disk_read_bytes', 'SSD read', '#7D4196', 's'),
                ('mean_gpu_load_bytes', 'GPU upload', '#1368A0', 'o'),
            ):
                axis.plot(offsets, [row[field] / 2**20 for row in data], color=color, marker=marker,
                          markerfacecolor='white' if field == 'mean_gpu_load_bytes' else color,
                          linestyle='--' if field == 'mean_gpu_load_bytes' else '-', label=label)
            axis.set_title(f"{tier}, {prefix} ({data[0]['trials']} trials per point)", loc='left', fontweight='bold')
            axis.set_xlabel('Time from typing to withdrawal (ms)')
            axis.set_ylim(bottom=-22 if prefix == '8K' else -105)
            axis.legend(loc='best', frameon=False, fontsize=9)
            style(axis)
        axes[row_index, 0].set_ylabel('Mean bytes per trial (MiB)')
    fig.supxlabel('No foreground request was sent. The two lines measure separate legs of the same restore.', fontsize=10)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, default=Path('results/overnight-2026-12-15/lead-sweeps-summary.json'))
    parser.add_argument('--out', type=Path, default=Path('figures'))
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    for name, plot in (('live-prefetch-lead', plot_lead), ('live-prefetch-withdrawal', plot_withdrawals)):
        figure = plot(summary)
        figure.savefig(args.out / f'{name}.png', dpi=220, facecolor='white')
        plt.close(figure)


if __name__ == '__main__':
    main()
