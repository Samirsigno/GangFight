"""Render the full V1 learning history and the benchmark before and after resuming."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.titleweight': 'bold', 'axes.edgecolor': '#cbd5e1',
    'axes.axisbelow': True, 'text.color': '#172338',
})
BLUE, GREY, PURPLE, TEAL = '#2259b8', '#75859d', '#782eb6', '#087f73'
BOT_LABELS = ['Muñeco\npassive', 'Aleatorio\nrandom', 'Perseguidor\nchase', 'Expulsor\nedge']


def save(fig, stem):
    fig.savefig(ROOT / f'{stem}.png', dpi=175, bbox_inches='tight', facecolor='white')
    fig.savefig(ROOT / f'{stem}.svg', bbox_inches='tight', facecolor='white')
    plt.close(fig)


def trace(axis, points, color, label, factor=1):
    for phase in ('original', 'continuation'):
        rows = [p for p in points if p['phase'] == phase and np.isfinite(p['value'])]
        x = [p['minutes'] for p in rows]
        y = np.array([p['value'] * factor for p in rows])
        axis.plot(x, y, color=color, alpha=.16, linewidth=.8)
        smooth = [np.mean(y[max(0, i - 9):i + 1]) for i in range(len(y))]
        axis.plot(x, smooth, color=color, linewidth=2,
                  label=label if phase == 'continuation' else None)


def learning_plot(data, summary):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.1), layout='constrained')
    fig.suptitle('GangFight · Evolución del entrenamiento de la V1', fontsize=16,
                 fontweight='bold')
    trace(axes[0, 0], data['Environment/Cumulative Reward'], TEAL, 'Recompensa')
    axes[0, 0].axhline(0, color=GREY, lw=.8, alpha=.5)
    axes[0, 0].set(title='Recompensa media por episodio', ylabel='Recompensa')
    trace(axes[0, 1], data['GangFight/LearnerWin'], BLUE, 'Victorias', 100)
    trace(axes[0, 1], data['GangFight/Timeout'], PURPLE, 'Tiempo agotado', 100)
    axes[0, 1].set(title='Resultados contra la mezcla de rivales', ylim=(-2, 102))
    axes[0, 1].yaxis.set_major_formatter(PercentFormatter(100))
    axes[0, 1].legend(frameon=False, loc='upper left')
    trace(axes[1, 0], data['GangFight/RoundSeconds'], TEAL, 'Duración')
    axes[1, 0].set(title='Duración media de la ronda', ylabel='Segundos simulados')
    timeline = [(0, 0), *[(p['minutes'], p['step'] / 1e6) for p in data['Policy/Entropy']],
                (summary['combined_minutes'], summary['final_step'] / 1e6)]
    axes[1, 1].plot(*zip(*timeline), color=BLUE, linewidth=2)
    axes[1, 1].set(title='Experiencia acumulada', ylabel='Millones de decisiones')
    resume_minute = summary['combined_minutes'] - summary['timing']['learning_seconds'] / 60
    for ax in axes.flat:
        ax.axvline(resume_minute, linestyle='--', color=GREY, linewidth=1)
        ax.set(xlim=(0, summary['combined_minutes'] + .2), xlabel='Minutos de entrenamiento')
        ax.grid(axis='y', color='#e6ebf2')
    fig.supxlabel('La línea vertical marca la reanudación · las líneas gruesas promedian 10 registros',
                  fontsize=9, color=GREY)
    save(fig, 'evolucion-entrenamiento')


def combat_plot(combats):
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 8.4), layout='constrained')
    fig.suptitle('GangFight · Evaluación contra los cuatro bots', fontsize=16,
                 fontweight='bold')
    positions = np.arange(len(combats))
    width = .32
    for phase, shift, label, color in (('before', -width / 2, 'A los 25 min', GREY),
                                        ('after', width / 2, 'Tras la continuación', BLUE)):
        sample = [item[phase] for item in combats]
        values = np.array([r['wins'] for r in sample])
        bounds = 100 * np.array([r['wilson'] for r in sample])
        bars = axes[0].bar(positions + shift, values, width, label=label, color=color)
        axes[0].errorbar(positions + shift, values,
                         yerr=[np.maximum(0, values - bounds[:, 0]),
                               np.maximum(0, bounds[:, 1] - values)],
                         fmt='none', color='#253346', lw=1, capsize=4)
        for bar, value, upper in zip(bars, values, bounds[:, 1]):
            axes[0].text(bar.get_x() + width / 2, upper + 2.5, f'{value} %',
                         ha='center', color=color, fontweight='bold')
    axes[0].set(title='Victorias por modelo · 100 rondas por rival', ylim=(0, 115))
    axes[0].legend(frameon=False, ncols=2, loc='upper right')
    categories = [('wins', 'Victorias', BLUE), ('losses', 'Derrotas', '#c84b25'),
                  ('timeouts', 'Tiempo agotado', PURPLE), ('draws', 'Empates', GREY)]
    bottom = np.zeros(len(combats))
    for key, label, color in categories:
        values = np.array([item['after'][key] for item in combats])
        axes[1].bar(positions, values, .58, bottom=bottom, label=label, color=color)
        for x, y, value in zip(positions, bottom, values):
            if value >= 8:
                axes[1].text(x, y + value / 2, f'{value} %', ha='center', va='center',
                             color='white', fontweight='bold')
        bottom += values
    axes[1].set(title='Desglose del checkpoint final', ylim=(0, 100))
    axes[1].legend(frameon=False, ncols=2, loc='upper center', bbox_to_anchor=(.5, -.2))
    for ax in axes:
        ax.set_xticks(positions, BOT_LABELS)
        ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.grid(axis='y', color='#e6ebf2')
    fig.supxlabel('Semilla de evaluación 9001 · intervalos descriptivos de Wilson del 95 %',
                  fontsize=9, color=GREY)
    save(fig, 'desempeno-contra-bots')


if __name__ == '__main__':
    summary = json.loads((ROOT / 'summary.json').read_text())
    learning_plot(json.loads((ROOT / 'training-curves.json').read_text()), summary)
    combat_plot(summary['combats'])
