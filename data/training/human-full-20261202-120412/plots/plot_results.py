"""Render saved human training metrics. Requires matplotlib and numpy.

Usage: python plot_results.py [report.json]
Outputs a summary PNG/PDF and six individual PNGs beside this script;
never loads model checkpoints.
"""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np

out = Path(__file__).resolve().parent
source = Path(sys.argv[1]) if len(sys.argv) > 1 else out.parent / 'report.json'
r = json.loads(source.read_text())
history, test = r['history'], r['test']
actions = test['action_order']
names = {'f': 'Fold', 'cc': 'Check / call', 'cbr': 'Bet / raise'}
labels = [names[a] for a in actions]
epochs = [h['epoch'] for h in history]
colors = ['#2563eb', '#d97706', '#059669']
cm = np.array(test['confusion_matrix'])
assert cm.sum() == test['decision_count']
assert np.isclose(np.trace(cm) / cm.sum(), test['accuracy'])
for i, action in enumerate(actions):
    assert cm[i].sum() == test['per_action'][action]['support']
row_totals = cm.sum(axis=1, keepdims=True)
normalized = np.divide(cm * 100.0, row_totals, out=np.full(cm.shape, np.nan), where=row_totals != 0)
plt.rcParams.update({'font.size': 10, 'axes.titlesize': 13, 'axes.titleweight': 'bold',
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.facecolor': 'white', 'savefig.facecolor': 'white'})
fig, axes = plt.subplots(3, 2, figsize=(15, 15))
fig.subplots_adjust(top=.90, bottom=.08, hspace=.46, wspace=.28)
fig.suptitle('Human full — training and held-out evaluation', fontsize=22, weight='bold', y=.97)
fig.text(.5, .935, f"{out.parent.name}  |  {len(history)} epochs  |  Test: {test['decision_count']:,} decisions  |  Accuracy: {test['accuracy']:.2%}", ha='center', fontsize=11)

def learning(ax, train_key, val_key, title, ylabel, percent=False):
    ax.plot(epochs, [h[train_key] for h in history], color=colors[0], label='Training', linewidth=2)
    ax.plot(epochs, [h['validation'][val_key] for h in history], color=colors[1], label='Validation', linewidth=2)
    ax.axvline(r['best_epoch'], color='#64748b', linestyle=':', label=f"Selected epoch {r['best_epoch']}")
    ax.set(title=title, xlabel='Epoch', ylabel=ylabel)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if percent:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=.18)
    ax.legend(fontsize=9)

learning(axes[0, 0], 'train_loss', 'loss', 'Loss across training', 'Loss (lower is better)')
learning(axes[0, 1], 'train_accuracy', 'accuracy', 'Action accuracy across training', 'Accuracy', True)
ax = axes[1, 0]
cmap = plt.get_cmap('Blues').copy()
cmap.set_bad('#eeeeee')
ax.imshow(normalized, vmin=0, vmax=100, cmap=cmap, aspect='auto')
for i in range(len(actions)):
    for j in range(len(actions)):
        ax.text(j, i, (f'{normalized[i,j]:.1f}%\n({cm[i,j]:,})' if row_totals[i, 0] else 'N/A\n(no examples)'), ha='center', va='center', color='white' if normalized[i,j] > 55 else '#172554', fontsize=11)
ax.set(xticks=range(len(actions)), yticks=range(len(actions)), xticklabels=labels, yticklabels=labels,
       xlabel='Predicted action', ylabel='Recorded action', title='Test confusion matrix — % of recorded action')
ax = axes[1, 1]
x = np.arange(len(actions))
for k, metric in enumerate(['precision', 'recall', 'f1']):
    vals = [test['per_action'][a][metric] if test['per_action'][a]['support'] else np.nan for a in actions]
    bars = ax.bar(x + (k-1)*.25, vals, .25, label=metric.capitalize(), color=colors[k])
    ax.bar_label(bars, labels=[f'{v:.1%}' if np.isfinite(v) else '' for v in vals], fontsize=8, padding=3)
ax.set(xticks=x, xticklabels=labels, xlim=(-0.6, len(actions)-0.4), ylim=(0, 1), title='Test precision, recall and F1', ylabel='Score')
for i, a in enumerate(actions):
    if not test['per_action'][a]['support']:
        ax.text(i, .15, 'Not evaluated\n(no examples)', ha='center', color='#475569', fontsize=9)
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.legend(fontsize=9, loc='upper right')
ax.grid(axis='y', alpha=.18)
ax = axes[2, 0]
for a, color in zip(actions, colors):
    if not any(h['validation']['per_action'][a]['support'] for h in history):
        continue
    ax.plot(epochs, [h['validation']['per_action'][a]['f1'] for h in history], label=names[a], color=color, linewidth=2)
ax.set(title='Validation F1 by action (fold has no examples)', xlabel='Epoch', ylabel='F1 score')
ax.xaxis.set_major_locator(MaxNLocator(integer=True))
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.grid(alpha=.18)
ax.legend(fontsize=9)
ax = axes[2, 1]
splits = ['train', 'validation', 'test']
bottom = np.zeros(3)
for a, color in zip(actions, colors):
    vals = np.array([r['dataset']['splits'][s]['action_counts'][a] / r['dataset']['splits'][s]['decision_count'] for s in splits])
    ax.bar(splits, vals, bottom=bottom, color=color, label=names[a], width=.6)
    for i, val in enumerate(vals):
        if val == 0:
            continue
        ax.text(i, bottom[i]+val/2, f'{val:.1%}', ha='center', va='center', color='white', weight='bold')
    bottom += vals
ax.set(title='Recorded action distribution by split', ylabel='Share of decisions', ylim=(0,1))
ax.yaxis.set_major_formatter(PercentFormatter(1))
ax.legend(loc='upper center', bbox_to_anchor=(.5,-.12), ncol=3, fontsize=9)
fig.text(.05, .025, f'Accuracy measures agreement with recorded human actions, not poker win rate. No fold examples occur in any split.\nConfusion matrix and test scores use the checkpoint selected by minimum validation loss (epoch {r["best_epoch"]}).', fontsize=10, color='#475569')
for ext in ['png', 'pdf']:
    dest = out / f'training-summary.{ext}'
    fig.savefig(dest, dpi=180)
    print(dest)
# Include each axis title, tick labels, and legend in its standalone export.
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
plot_names = [
    'training-loss', 'training-accuracy', 'test-confusion-matrix',
    'test-precision-recall-f1', 'validation-f1-by-action', 'action-distribution',
]
for text in fig.texts:
    text.set_visible(False)
for ax, name in zip(axes.flat, plot_names):
    for other in axes.flat:
        other.set_visible(other is ax)
    bounds = ax.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted())
    dest = out / f'{name}.png'
    fig.savefig(dest, dpi=180, bbox_inches=bounds.padded(0.12))
    print(dest)
plt.close(fig)
