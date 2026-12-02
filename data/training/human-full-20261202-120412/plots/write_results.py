"""Create results.txt from the adjacent run's report.json using only saved metrics."""
import json
from pathlib import Path

run = Path(__file__).resolve().parent.parent
r = json.loads((run / 'report.json').read_text())
lines = [
    'POKERBOT TRAINING RESULTS', f'Run: {run.name}', 'Source: report.json',
    'Converted from saved metrics; this is not the original console log.',
    'Phase timings and console warnings are not available in the saved report.',
    'See training.txt for the original console log.', '', 'SUMMARY',
    f"Epochs completed: {r['epochs_trained']}",
    f"Best epoch (selected by validation loss): {r['best_epoch']}",
    f"Validation loss: {r['validation']['loss']:.6f}",
    f"Validation accuracy: {r['validation']['accuracy']:.4%}",
    f"Test loss: {r['test']['loss']:.6f}",
    f"Test accuracy: {r['test']['accuracy']:.4%}",
    f"Checkpoint: {r['checkpoint']}", '', 'COVERAGE AND INTERPRETATION',
    'There are zero recorded fold examples in training, validation, and test.',
    'Fold performance is not evaluated. Reported zero fold scores are the',
    'evaluation code\'s convention for undefined metrics, not measured failure rates.',
    'Charts show these unsupported fold metrics as N/A or omit the fold curve.',
    'Accuracy measures agreement with eligible recorded human actions, not win rate.',
    'Human and robot accuracy are not directly comparable across different datasets',
    'and action coverage.', '', 'TRAINING SETTINGS',
]
def value(v):
    return json.dumps(v) if isinstance(v, (dict, list)) else str(v)
lines.extend(f'{k}: {value(v)}' for k, v in r['training'].items())
lines.extend(['', 'DATASET'])
lines.extend(f'{k}: {value(v)}' for k, v in r['dataset'].items() if k != 'splits')
lines.extend(['', 'DATASET SPLITS', 'Actions: f = fold; cc = check/call; cbr = bet/raise.'])
for name, split in r['dataset']['splits'].items():
    lines.append(f"{name}: {split['hand_count']:,} hands; {split['decision_count']:,} decisions")
    lines.append('  Action counts: ' + ', '.join(f'{a}={n:,}' for a, n in split['action_counts'].items()))
lines.extend(['', 'EPOCH HISTORY', 'Epoch  Train loss  Train accuracy  Validation loss  Validation accuracy'])
for h in r['history']:
    lines.append(f"{h['epoch']:5d}  {h['train_loss']:10.6f}  {h['train_accuracy']:14.4%}  {h['validation']['loss']:15.6f}  {h['validation']['accuracy']:19.4%}")
def evaluation(title, metrics):
    order = metrics['action_order']
    cm = metrics['confusion_matrix']
    assert sum(map(sum, cm)) == metrics['decision_count']
    assert abs(sum(cm[i][i] for i in range(len(order))) / metrics['decision_count'] - metrics['accuracy']) < 1e-12
    lines.extend(['', title, f"Loss: {metrics['loss']:.6f}", f"Accuracy: {metrics['accuracy']:.4%}",
                  f"Decisions: {metrics['decision_count']:,}", '', 'Action       Precision      Recall          F1         Support'])
    for i, a in enumerate(order):
        m = metrics['per_action'][a]
        assert sum(cm[i]) == m['support']
        lines.append(f"{a:<10}{m['precision']:10.4%}  {m['recall']:10.4%}  {m['f1']:10.4%}  {m['support']:14,}")
    lines.extend(['', 'Confusion matrix (rows = actual, columns = predicted)', f"{'Actual':<10}" + ''.join(f'{a:>14}' for a in order)])
    for a, row in zip(order, cm):
        lines.append(f'{a:<10}' + ''.join(f'{n:14,}' for n in row))
evaluation('FINAL VALIDATION (BEST CHECKPOINT)', r['validation'])
evaluation('FINAL TEST (BEST CHECKPOINT)', r['test'])
for h in r['history']:
    evaluation(f"EPOCH {h['epoch']} VALIDATION DETAILS", h['validation'])
assert len(r['history']) == r['epochs_trained']
assert min(r['history'], key=lambda h: h['validation']['loss'])['epoch'] == r['best_epoch']
(run / 'results.txt').write_text('\n'.join(lines) + '\n')
print(run / 'results.txt')
