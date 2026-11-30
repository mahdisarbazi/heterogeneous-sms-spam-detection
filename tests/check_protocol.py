"""Verify full corpus identity and group isolation, without fitting classifiers."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import numpy as np
import pandas as pd
import r3 as R
from experiment import text_only_groups,vectorizer

def main():
    exp=json.loads((ROOT/'config/data_sha256.json').read_text())
    for name,sha in exp.items(): assert R.digest(ROOT/'data'/name)==sha,name
    raw=pd.concat([R.load(ROOT/'data/ExAIS_SMS_SPAM_DATA.csv','ExAIS'),R.load(ROOT/'data/spam.csv','UCI')],ignore_index=True)
    assert len(raw)==10553
    d,a=R.group_data(raw,.9); d['text_sha256']=d.norm.map(lambda s:__import__('hashlib').sha256(s.encode()).hexdigest())
    old=ROOT/'docs/previous_dataset_manifest.csv'
    if old.exists(): pd.testing.assert_frame_equal(d[['id','group','source','y','text_sha256']],pd.read_csv(old),check_dtype=False)
    pooled=d.drop_duplicates('norm'); assert len(pooled)==8886; y=pooled.y.to_numpy(); g=pooled.group.to_numpy(); seen=np.zeros(len(pooled),int)
    for tr,te in R.folds(y,g,5): R.split_check(tr,te,g); seen[te]+=1; print('Pooled fold:',len(tr),len(te),np.bincount(y[te]).tolist())
    assert np.all(seen==1)
    cross,ca=text_only_groups(raw,.9); g=cross.group.to_numpy(); src=cross.source.to_numpy()
    for a,b in [('ExAIS','UCI'),('UCI','ExAIS')]:
        tr=np.flatnonzero(src==a); target=np.flatnonzero(src==b); te=target[~np.isin(g[target],g[tr])]; R.split_check(tr,te,g); print('Cross-source:',a,b,len(tr),len(target),len(te))
    toy=pd.DataFrame({'source':['ExAIS','ExAIS','UCI','UCI','UCI'],'text':['free prize 123','meeting today','free prize 456','free prize 456','see you soon'],'y':[1,0,1,0,0]})
    x,_=text_only_groups(toy,.9); toy.loc[3,'y']=1; z,_=text_only_groups(toy,.9)
    pd.testing.assert_frame_equal(x[x.source=='ExAIS'][['id','norm','group','y']].reset_index(drop=True),z[z.source=='ExAIS'][['id','norm','group','y']].reset_index(drop=True))
    v=vectorizer(); x=v.fit_transform(['win free prize','win free prize now','meeting this morning','meeting this morning now']); assert hasattr(x,'nnz') and x.shape[0]==4
    print('PASS: full corpus identity, pooled outer coverage, group isolation, cross-source isolation and sparse representation.')
if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run verification without Python -O.')
    main()
