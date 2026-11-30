"""Standard-library verification of the public snapshot (not a retraining)."""
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'reference_results'


def load(name):
    return json.loads((RESULTS / name).read_text(encoding='utf-8'))


def table(name):
    with (RESULTS / 'tables' / name).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def close(actual, expected):
    assert math.isclose(float(actual), expected, abs_tol=1e-12, rel_tol=0), (actual, expected)


def main():
    entries = {}
    for line in (RESULTS / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        digest, name = line.split('  ', 1)
        path = (ROOT / name).resolve()
        assert path.is_relative_to(ROOT) and name not in entries, name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
        entries[name] = digest
    info = load('run_info.json')['signature']
    for name, digest in info['source'].items():
        assert entries['src/' + name] == digest, name
    assert json.loads((ROOT / 'config/data_sha256.json').read_text()) == info['files']
    assert json.loads((ROOT / 'config/protocol.json').read_text()) == info['config']
    status, launcher = load('status.json'), load('launcher_status.json')
    assert status['status'] == launcher['status'] == 'COMPLETE'
    assert launcher['exit_code'] == 0 and not info['smoke']
    assert status['reused_compact_or_baseline_blocks'] == 0
    assert not load('reuse_status.json')['enabled']
    counts = load('pooled_counts.json')
    assert counts['n'] == counts['ham'] + counts['spam'] == status['pooled_n'] == 8886
    metrics = {r['method']: r for r in table('all_outer_metrics.csv')}
    confusion = {r['method']: r for r in table('18_confusion_matrices.csv')}
    assert metrics.keys() == confusion.keys() and len(metrics) == 31
    for name, r in metrics.items():
        tn, fp, fn, tp = (int(confusion[name][k]) for k in ('TN', 'FP', 'FN', 'TP'))
        assert tn + fp == counts['ham'] and tp + fn == counts['spam']
        assert int(r['n']) == counts['n'] and int(r['fp']) == fp and int(r['fn']) == fn
        close(r['f1'], 2*tp/(2*tp+fp+fn))
        close(r['macro_f1'], (2*tp/(2*tp+fp+fn) + 2*tn/(2*tn+fp+fn))/2)
        close(r['accuracy'], (tp+tn)/counts['n'])
        close(r['precision'], tp/(tp+fp))
        close(r['recall'], tp/(tp+fn))
        close(r['fpr'], fp/(fp+tn))
        close(r['balanced_accuracy'], (tp/(tp+fn)+tn/(tn+fp))/2)
        close(r['mcc'], (tp*tn-fp*fn)/math.sqrt((tp+fp)*(tp+fn)*(tn+fp)*(tn+fn)))
        assert 0 <= float(r['auc']) <= 1 and 0 <= float(r['auprc']) <= 1
    workers = status['workers_measured']
    rows = table('17_parallel_equivalence.csv')
    assert {(int(r['repeat']), int(r['workers'])) for r in rows} == {(r,w) for r in range(info['config']['training_repeats']) for w in workers}
    assert all(int(r['different_labels']) == 0 and float(r['max_abs_delta']) <= 1e-10 for r in rows)
    # Every row in the display tables must agree with the all-method aggregate.
    for filename in ('01_model_comparison.csv', '02_feature_ablation.csv', '03_imbalance_ablation.csv'):
        for row in table(filename):
            for key in ('f1', 'auc', 'auprc', 'accuracy', 'fp', 'fn'):
                if key in row:
                    close(row[key], float(metrics[row['method']][key]))
    assert len(list((RESULTS / 'tables').glob('*.csv'))) == 27
    assert len(list((RESULTS / 'figures').glob('*.png'))) == 16
    assert len(list((RESULTS / 'figures').glob('*.pdf'))) == 16
    print(f'PASS: {len(entries)} SHA-256 entries, 7 scientific source files, 31 aggregate confusion/metric rows, parallel-equivalence records, and completed-run metadata.')
    print('Scope: aggregate consistency only; ROC-AUC/AP and paired tests require the full private predictions or a rerun.')


if __name__ == '__main__':
    if not __debug__: raise RuntimeError('Run verification without Python -O.')
    main()
