"""Verify a completed local run without refitting; use --smoke for software outputs."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from r3 import metrics
from report import MODELS, FEATURES, BALANCING, PROPOSED, WORDCHAR, CONVENTIONAL, PREVIOUS, FIXED_SVM

def check(out,smoke):
    marker='SMOKE_COMPLETE' if smoke else 'COMPLETE'
    assert json.loads((out/'status.json').read_text(encoding='utf-8'))['status']==marker
    launch=json.loads((out/'launcher_status.json').read_text(encoding='utf-8'))
    assert launch['status']==marker and launch['exit_code']==0
    p=pd.read_csv(out/'predictions.csv'); m=pd.read_csv(out/'split_manifest.csv'); n=int(json.loads((out/'pooled_counts.json').read_text())['n'])
    q=p[(p.scope=='Pooled')&(p.role=='outer')]; ref=q[q.method==PROPOSED].sort_values('id')
    assert len(ref)==n and ref.id.is_unique
    assert set(q.method)==set(MODELS+FEATURES+BALANCING)
    for name,z in q.groupby('method'):
        assert np.array_equal(z.sort_values('id')[['id','group','y','split']].to_numpy(),ref[['id','group','y','split']].to_numpy()),name
    for key,z in m.groupby(['scope','split']):
        assert not z.duplicated(['role','id']).any(),key
        a=z[z.role=='train']; b=z[z.role=='test']; assert len(a)>0 and len(b)>0 and not set(a.id)&set(b.id) and not set(a.group)&set(b.group),key
    cfg=json.loads((ROOT/'config/protocol.json').read_text())
    if smoke: cfg.update(outer_folds=3,stack_folds=3,training_workers=[1,2],training_repeats=1,inference_repeats=1,single_message_samples=4)
    assert ref.split.nunique()==cfg['outer_folds']
    assert np.isfinite(p.score).all() and p.score.between(0,1).all()
    assert set(p.y.unique())=={0,1} and set(p.pred.unique())<= {0,1}
    primary=m[(m.scope=='Pooled')&m.split.str.fullmatch(r'fold_\d\d') | (m.scope=='Cross-source')&m.split.isin(['ExAIS_to_UCI','UCI_to_ExAIS'])]
    oo=pd.read_csv(out/'meta_training_OOF.csv'); tt=pd.read_csv(out/'meta_test_scores.csv')
    columns=['RF','Word–character SVM (fixed)','GB','KNN','GNB','Word–character LR','MLP']
    for frame in (oo,tt):
        assert np.isfinite(frame[columns]).all().all() and ((frame[columns]>=0)&(frame[columns]<=1)).all().all()
    for (scope,split),part in primary.groupby(['scope','split']):
        train=part[part.role=='train']; test=part[part.role=='test'];
        a=oo[(oo.scope==scope)&(oo.split==split)]; b=tt[(tt.scope==scope)&(tt.split==split)]
        for x,y in [(a,train),(b,test)]:
            assert x.id.is_unique and np.array_equal(x[['id','group','y']].sort_values('id').to_numpy(),y[['id','group','y']].sort_values('id').to_numpy()),(scope,split)
        inn=m[(m.scope==scope)&m.split.str.startswith(split+'_stack_')]
        assert inn.split.nunique()==cfg['stack_folds']
        held=inn[inn.role=='test']; assert held.id.is_unique and set(held.id)==set(train.id),(scope,split)
        assert set(inn.id)<=set(train.id)
        rows=p[(p.scope==scope)&(p.split==split)&(p.role==('outer' if scope=='Pooled' else 'cross_source'))]
        for method,z in rows.groupby('method'):
            assert z.id.is_unique and np.array_equal(z[['id','group','y']].sort_values('id').to_numpy(),test[['id','group','y']].sort_values('id').to_numpy()),(scope,split,method)
    assert set(primary[primary.scope=='Cross-source'].split)=={'ExAIS_to_UCI','UCI_to_ExAIS'}
    summary=pd.read_csv(out/'tables/all_outer_metrics.csv').set_index('method')
    for method,z in q.groupby('method'):
        calc=metrics(z.y.to_numpy(),z.score.to_numpy())
        for key in ('f1','auc','auprc','mcc'):
            assert np.isclose(summary.loc[method,key],calc[key],atol=1e-12,rtol=0),(method,key)
    thresholds=p[p.role=='threshold']; cal=pd.read_csv(out/'threshold_calibration.csv')
    for s,z in thresholds.groupby('split'):
        a=m[(m.scope=='Pooled')&(m.split==s+'_calibration')]; b=m[(m.scope=='Pooled')&(m.split==s+'_threshold_test')]
        assert set(a[a.role=='train'].id)==set(b[b.role=='train'].id)
        assert not set(a[a.role=='test'].group)&set(b[b.role=='test'].group)
        assert set(z.id)==set(b[b.role=='test'].id)
        for policy,w in z.groupby('method'):
            c=cal[(cal.split==s)&(cal.policy==policy)]; assert len(c)==1
            assert np.allclose(w.threshold,c.threshold.iloc[0],atol=1e-12,rtol=0)
            assert np.array_equal(w.pred,(w.score>=w.threshold).astype(int)) or np.all(np.abs(w.score[w.pred!=(w.score>=w.threshold).astype(int)]-w.threshold[w.pred!=(w.score>=w.threshold).astype(int)])<1e-14)
    e=pd.read_csv(out/'parallel_equivalence.csv'); assert (e.different_labels==0).all() and (e.max_abs_delta<=1e-10).all()
    t=pd.read_csv(out/'timing.csv'); assert set(t[(t.kind=='Single-message latency')].method)=={PROPOSED,CONVENTIONAL,WORDCHAR,FIXED_SVM}
    assert set(t[(t.kind=='Batch inference')&(t.workers==1)].method)=={PROPOSED,CONVENTIONAL,WORDCHAR,FIXED_SVM}
    info=json.loads((out/'status.json').read_text()); sig=json.loads((out/'run_info.json').read_text())['signature']
    expected_workers=[w for w in cfg['training_workers'] if w<=sig['logical_cores']]; assert info['workers_measured']==expected_workers
    expected={(w,r) for w in expected_workers for r in range(cfg['training_repeats'])}
    assert set(zip(e.workers,e.repeat))==expected and len(e)==len(expected)
    t0=t[(t.kind=='End-to-end training and testing')&(t.method==PROPOSED)]
    assert set(zip(t0.workers,t0.repeat))==expected and len(t0)==len(expected)
    assert (t0[['raw_train_seconds','train_seconds','raw_test_seconds','transform_predict_seconds','total_seconds','test_e2e_seconds','throughput']]>0).all().all()
    assert np.allclose(t0.total_seconds,t0.raw_train_seconds+t0.train_seconds+t0.raw_test_seconds+t0.transform_predict_seconds)
    assert np.allclose(t0.throughput,t0.n_test/t0.test_e2e_seconds)
    inf=t[(t.kind=='Batch inference')&(t.method==PROPOSED)]
    assert len(inf)==len(expected)*cfg['inference_repeats'] and set(zip(inf.workers,inf.repeat))==expected
    assert not inf.duplicated(['workers','repeat','inference_repeat']).any()
    assert (inf[['throughput','test_e2e_seconds']]>0).all().all()
    lat=t[t.kind=='Single-message latency']; assert (lat.p50_ms<=lat.p95_ms).all() and (lat.p95_ms<=lat.p99_ms).all()
    assert (lat.p50_ms>0).all()
    for method in [PROPOSED,CONVENTIONAL,WORDCHAR,FIXED_SVM]:
        assert len(lat[lat.method==method])==cfg['training_repeats']
        assert len(t[(t.method==method)&(t.kind=='Batch inference')&(t.workers==1)])==cfg['training_repeats']*cfg['inference_repeats']
    assert len(pd.read_csv(out/'tables/07_paired_tests.csv'))==len(set(q.method))-1
    assert len(pd.read_csv(out/'tables/21_fold_intervals.csv'))==ref.split.nunique()*len(set([CONVENTIONAL,PREVIOUS,WORDCHAR,FIXED_SVM]+FEATURES[1:]+BALANCING[1:]))
    assert len(pd.read_csv(out/'tables/26_cross_source_paired_intervals.csv'))==8
    print(f'PASS: {n} pooled predictions per method, {q.method.nunique()} methods, {m.groupby(["scope","split"]).ngroups} leakage-checked split blocks, thresholds, timing, equivalence and paired statistics.')

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run verification without Python -O.')
    ap=argparse.ArgumentParser(); ap.add_argument('--smoke',action='store_true'); ap.add_argument('--results',type=Path); a=ap.parse_args(); check(a.results or ROOT/('smoke_results' if a.smoke else 'results'),a.smoke)
