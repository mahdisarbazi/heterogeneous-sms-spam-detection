"""Quick data-free smoke checks on synthetic text and structural inputs."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import r3 as R
from experiment import fixed_svm, matrix, pair_predict, text_only_groups, vectorizer
from sklearn.linear_model import LogisticRegression


def main():
    toy = pd.DataFrame({'source': ['ExAIS','ExAIS','UCI','UCI','UCI'],
                        'text': ['free prize 123','meeting today','free prize 456','free prize 456','see you soon'],
                        'y': [1,0,1,0,0]})
    a, _ = text_only_groups(toy, .9)
    toy.loc[3, 'y'] = 1
    b, _ = text_only_groups(toy, .9)
    cols = ['id','norm','group','y']
    pd.testing.assert_frame_equal(a[a.source=='ExAIS'][cols].reset_index(drop=True), b[b.source=='ExAIS'][cols].reset_index(drop=True))
    text = ['free prize claim now','free prize claim today','claim free reward now','claim free reward today',
            'team meeting tomorrow','team meeting today','team meeting soon','team meeting later']
    y = np.array([1,1,1,1,0,0,0,0]); v = vectorizer()
    X = v.fit_transform(text).tocsr(); assert sparse.issparse(X)
    vocab_before = tuple(v.get_feature_names_out())
    Z = v.transform(['free prize qzxunique','team meeting qzxunique'])
    assert Z.shape[1] == X.shape[1] and tuple(v.get_feature_names_out()) == vocab_before
    lr = LogisticRegression(random_state=42).fit(X,y); svm = fixed_svm().fit(X,y)
    p = pair_predict((v,lr,{},svm), ['free prize qzxunique','team meeting qzxunique'])
    np.testing.assert_allclose(p[:,0],lr.predict_proba(Z)[:,1]); np.testing.assert_allclose(p[:,1],expit(svm.decision_function(Z)))
    scores = {n: np.array([.2,.7]) for n in R.BASES if n not in ('LR','SVM')}
    meta = matrix(scores,p); assert meta.shape == (2,7)
    np.testing.assert_allclose(meta[:,R.BASES.index('LR')],p[:,0]); np.testing.assert_allclose(meta[:,R.BASES.index('SVM')],p[:,1])
    # Evaluate the retained equations directly using an independent scalar formulation.
    raw = np.array([[10,2,0,0,0],[20,3,1,0,1],[15,3,0,1,0],[30,5,2,2,1],
                    [12,2,0,1,1],[22,4,1,1,0],[32,5,3,2,2],[27,4,2,3,1]],dtype=float)
    lex = [s for s in text]; data = (lex,raw,np.zeros((8,4)),np.zeros((8,0)))
    rep = R.Representation('both',500).fit(data,y)
    assert np.isclose(rep.w.sum(),1) and np.all(rep.w>=0)
    values = []
    for row in rep.mm.transform(raw):
        dh = sum((w*(x-h))**2 for x,w,h in zip(row,rep.w,rep.h))**.5
        ds = sum((w*(x-s))**2 for x,w,s in zip(row,rep.w,rep.s))**.5
        regret = [w*abs(x-s)/max(abs(h-s),1e-8) for w,x,h,s in zip(rep.w,row,rep.h,rep.s)]
        sr = [sum(regret),max(regret)]
        q = 1-sum((x-lo)/(hi-lo+1e-12) for x,lo,hi in zip(sr,rep.lo,rep.hi))/2
        values.append([dh/(dh+ds+1e-12),min(1,max(0,q))])
    np.testing.assert_allclose(rep.scores(raw),values,atol=1e-12)
    print('PASS: synthetic cross-source label isolation, sparse shared vocabulary, two linear scores, seven-score matrix, retained TOPSIS/VIKOR arithmetic.')
    print('No real SMS data used; this is not a scientific evaluation.')


if __name__ == '__main__':
    if not __debug__: raise RuntimeError('Run verification without Python -O.')
    main()
