"""Exercise the executed Run.evaluate path on fabricated SMS, without real data.

This deliberately bypasses only the production input/signature constructor. It
uses temporary local checkpoints, reduced estimators and no POS model. Not a
scientific experiment, not a substitute for the exact-data full run.
"""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import experiment as E
import r3 as R
import numpy as np
import pandas as pd


def main():
    if not __debug__:
        raise RuntimeError('Run verification without Python -O.')
    # 60 two-message groups; distinct group identifiers and intentionally
    # imbalanced labels. All message text is fabricated, not sampled from SMS.
    topics = ['garden', 'library', 'music', 'museum', 'science', 'station',
              'office', 'forest', 'kitchen', 'market', 'school', 'studio']
    records = []
    for group in range(60):
        spam = int(group % 3 == 0)
        topic = topics[group % len(topics)]
        for offset in range(2):
            text = (f'claim reward free bonus {group + 101} {topic} now!' if spam
                    else f'please discuss {topic} meeting {group + 101} tomorrow')
            text += ' thanks' if offset else ' today'
            records.append(dict(id=len(records), group=group, y=spam,
                                source='Synthetic', text=text))
    data = pd.DataFrame(records)
    raw = R.raw_compute(data.text.tolist(), network=True, workers=1, smoke=True)
    with TemporaryDirectory(prefix='sms-research-test-') as tmp:
        run = E.Run.__new__(E.Run)
        run.smoke = True
        run.workers = 1
        run.cfg = json.loads((ROOT / 'config/protocol.json').read_text(encoding='utf-8'))
        run.cfg.update(stack_folds=3, branch_tuning_folds=3)
        run.ck = Path(tmp)
        run.reuse = None
        run.reuse_log = []
        run.done = {}
        run.manifest = []
        run.bind(data, raw, 'Synthetic')
        tr, te = R.folds(run.y, run.g, 3)[0]
        run.add_manifest('synthetic_outer', tr, te)
        result = run.evaluate('synthetic_outer', tr, te, primary=True)
        oof = np.asarray(result['oof'])
        test = np.asarray(result['test_matrix'])
        assert oof.shape == (len(tr), 7) and test.shape == (len(te), 7)
        assert np.isfinite(oof).all() and np.isfinite(test).all()
        assert ((0 <= oof) & (oof <= 1)).all()
        assert ((0 <= test) & (test <= 1)).all()
        ref = np.asarray(result['predictions'][E.PROPOSED])
        assert ref.shape == (len(te),) and np.isfinite(ref).all()
        np.testing.assert_allclose(test[:, R.BASES.index('LR')], result['predictions'][E.WORDCHAR])
        np.testing.assert_allclose(test[:, R.BASES.index('SVM')], result['predictions'][E.FIXED_SVM])
        seen = []
        manifest = pd.DataFrame(run.manifest)
        for name, block in manifest.groupby('split'):
            train = block[block.role == 'train']; valid = block[block.role == 'test']
            assert not set(train.group) & set(valid.group), name
            if name != 'synthetic_outer':
                assert set(train.id) | set(valid.id) == set(tr)
                seen.extend(valid.id)
        assert sorted(seen) == sorted(tr.tolist())
        # Resume the exact same calculation from temporary numerical blocks.
        replay = run.evaluate('synthetic_outer', tr, te, primary=True)
        np.testing.assert_array_equal(ref, replay['predictions'][E.PROPOSED])
        np.testing.assert_array_equal(oof, replay['oof'])
    print('PASS: actual outer evaluation, inner OOF coverage, seven-score fusion, group separation, shared branch scores and checkpoint replay.')
    print('Synthetic data, one outer fold, reduced estimators, no POS: software integration check only.')


if __name__ == '__main__':
    main()
