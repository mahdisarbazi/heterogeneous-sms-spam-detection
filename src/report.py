"""Regenerate manuscript tables and figures from saved predictions, without fitting."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import f1_score,average_precision_score,roc_curve,precision_recall_curve
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import r3 as R

PROPOSED='Proposed framework'; CONVENTIONAL='Conventional stacking'; WORDCHAR='Word–character LR'; PREVIOUS='Stacking with sparse LR only'; FIXED_SVM='Word–character SVM (fixed)'
FEATURES=[PROPOSED,'TOPSIS only','VIKOR only','Without MCDM','Structural LR score','Structural LDA score','Without engineered features','With network features','Network features without MCDM']
BALANCING=[PROPOSED,'Class weighting (compact branch)','No balancing (compact branch)']
MODELS=[PROPOSED,PREVIOUS,CONVENTIONAL,WORDCHAR,FIXED_SVM,'Word LR','Word–character SVM','Word SVM','Random forest','Linear SVM','Gradient boosting','K-nearest neighbors','Gaussian naive Bayes','Conventional LR','Multilayer perceptron','Soft voting','Hard voting','Blending','Word TF-IDF RF','Word TF-IDF + network RF','Word TF-IDF RF + SVM voting']
COLORS=['#24587B','#5C8295','#D28B40','#748A75']

def grouped_ci(a,b,n):
    y=a.y.to_numpy(); pa=a.pred.to_numpy(); pb=b.pred.to_numpy(); sa=a.score.to_numpy(); sb=b.score.to_numpy(); _,g=np.unique(a.group,return_inverse=True); ng=g.max()+1; rng=np.random.default_rng(42); vals=[]
    for _ in range(n):
        w=np.bincount(rng.integers(0,ng,ng),minlength=ng)[g]
        if w[y==0].sum()==0 or w[y==1].sum()==0: continue
        vals.append((f1_score(y,pa,sample_weight=w,zero_division=0)-f1_score(y,pb,sample_weight=w,zero_division=0),average_precision_score(y,sa,sample_weight=w)-average_precision_score(y,sb,sample_weight=w)))
    lo,hi=np.quantile(vals,[.025,.975],axis=0)
    return dict(delta_f1=f1_score(y,pa)-f1_score(y,pb),f1_ci_low=lo[0],f1_ci_high=hi[0],delta_ap=average_precision_score(y,sa)-average_precision_score(y,sb),ap_ci_low=lo[1],ap_ci_high=hi[1],bootstrap_n=len(vals))

def grouped_f1_permutation(a,b,n):
    # Swap paired predictions within whole near-duplicate groups. Conditional on fitted predictions.
    y=a.y.to_numpy(dtype=int); _,g=np.unique(a.group.to_numpy(),return_inverse=True); G=int(g.max())+1
    def counts(p):
        p=np.asarray(p,dtype=int)
        return np.column_stack([np.bincount(g,weights=y*p,minlength=G),np.bincount(g,weights=(1-y)*p,minlength=G),np.bincount(g,weights=y*(1-p),minlength=G)])
    ac=counts(a.pred); bc=counts(b.pred); A=ac.sum(axis=0); B=bc.sum(axis=0); d=ac-bc; d=d[np.any(d!=0,axis=1)]
    def f(v): return 2*v[...,0]/np.maximum(2*v[...,0]+v[...,1]+v[...,2],1)
    obs=float(f(A)-f(B)); rng=np.random.default_rng(42); extreme=0
    for start in range(0,n,256):
        k=min(256,n-start); swap=rng.integers(0,2,size=(k,len(d)),dtype=np.int8).astype(float)@d
        extreme+=int(np.sum(np.abs(f(A-swap)-f(B+swap))>=abs(obs)-1e-12))
    return (extreme+1)/(n+1)

def generate(out,cfg,smoke=False):
    out=Path(out); tables=out/'tables'; figures=out/'figures'; tables.mkdir(exist_ok=True); figures.mkdir(exist_ok=True)
    m=pd.read_csv(out/'metrics.csv'); p=pd.read_csv(out/'predictions.csv'); o=m[(m.scope=='Pooled')&(m.role=='outer')]; q=p[(p.scope=='Pooled')&(p.role=='outer')]
    def save(name,df): df.to_csv(tables/(name+'.csv'),index=False,encoding='utf-8')
    rows=[]
    for name,z in q.groupby('method'):
        assert not z.id.duplicated().any(),name
        z=z.sort_values('id'); a=o[o.method==name]; rows.append({'method':name,'n':len(z),**R.metrics(z.y.to_numpy(),z.score.to_numpy()),**{f'fold_mean_{k}':a[k].mean() for k in ('f1','auc','auprc','mcc')},**{f'fold_sd_{k}':a[k].std() for k in ('f1','auc','auprc','mcc')}})
    summary=pd.DataFrame(rows)
    expected=set(MODELS+FEATURES+BALANCING); assert set(summary.method)==expected, 'Missing or extra outer methods'
    ref=q[q.method==PROPOSED].sort_values('id'); assert len(ref)==int(json.loads((out/'pooled_counts.json').read_text(encoding='utf-8'))['n']); assert ref.split.nunique()==cfg['outer_folds']
    for name,z in q.groupby('method'):
        z=z.sort_values('id'); assert np.array_equal(z[['id','group','y','split']].to_numpy(),ref[['id','group','y','split']].to_numpy()),name
    for n,labels in [('01_model_comparison',MODELS),('02_feature_ablation',FEATURES),('03_imbalance_ablation',BALANCING)]: save(n,summary.set_index('method').loc[labels].reset_index())
    save('all_outer_metrics',summary)
    counts=[]
    for name,z in q.groupby('method'):
        y=z.y.to_numpy(); v=z.pred.to_numpy(); counts.append({'method':name,'TN':int(((y==0)&(v==0)).sum()),'FP':int(((y==0)&(v==1)).sum()),'FN':int(((y==1)&(v==0)).sum()),'TP':int(((y==1)&(v==1)).sum())})
    confusion=pd.DataFrame(counts); save('18_confusion_matrices',confusion)
    tuning=pd.read_csv(out/'branch_tuning.csv'); save('19_sparse_branch_dimensions',tuning[(tuning.scope=='Pooled')&(tuning.stage=='Full training')][['split','dimension','training_nnz','training_density','C','class_weight','mean_AP','svm_C','svm_dual','svm_iterations']]); save('20_compact_dimensions',o[o.method.isin(FEATURES+BALANCING)][['split','method','compact_dimension','branch_dimension']])
    by_source=[]
    for (name,source),z in q.groupby(['method','source']):
        if z.y.nunique()==2: by_source.append({'method':name,'source':source,'n':len(z),**R.metrics(z.y.to_numpy(),z.score.to_numpy())})
    save('04_source_specific_results',pd.DataFrame(by_source)); save('05_cross_source_results',m[m.role=='cross_source']); save('06_sensitivity',m[m.role=='sensitivity'])
    a=q[q.method==PROPOSED].sort_values('id'); pending=[]; fold_rows=[]
    for name in dict.fromkeys(MODELS+FEATURES+BALANCING):
        if name==PROPOSED: continue
        b=q[q.method==name].sort_values('id'); assert np.array_equal(a.id,b.id) and np.array_equal(a.y,b.y) and np.array_equal(a.group,b.group),name
        delta=(a.pred==a.y).to_numpy().astype(int)-(b.pred==b.y).to_numpy().astype(int); ds=pd.DataFrame({'group':a.group.to_numpy(),'delta':delta}).groupby('group').delta.sum().to_numpy(); ds=ds[ds!=0]; rng=np.random.default_rng(42); obs=abs(ds.sum()); count=0; n=cfg['group_permutation_repeats']
        for _ in range(n): count+=int(abs(np.dot(ds,rng.choice([-1,1],len(ds))))>=obs)
        x=int((delta==1).sum()); y=int((delta==-1).sum()); pending.append({'reference':PROPOSED,'comparator':name,'reference_correct_only':x,'comparator_correct_only':y,'mcnemar_p_descriptive':binomtest(x,x+y).pvalue if x+y else 1.,'group_signflip_p':(count+1)/(n+1),'group_f1_permutation_p':grouped_f1_permutation(a,b,n),**grouped_ci(a,b,cfg['bootstrap_repeats'])})
        for split in o.split.unique():
            aa=o[(o.split==split)&(o.method==PROPOSED)].iloc[0]; bb=o[(o.split==split)&(o.method==name)].iloc[0]; fold_rows.append({'split':split,'comparator':name,'delta_f1':aa.f1-bb.f1,'delta_ap':aa.auprc-bb.auprc,'delta_auc':aa.auc-bb.auc})
    for z,x,y in zip(pending,R.holm([x['group_signflip_p'] for x in pending]),R.holm([x['mcnemar_p_descriptive'] for x in pending])): z.update(holm_group_p=x,holm_mcnemar_descriptive=y,family_size=len(pending))
    for z,padj in zip(pending,R.holm([x['group_f1_permutation_p'] for x in pending])): z['holm_group_f1_p']=padj
    save('07_paired_tests',pd.DataFrame(pending)); save('08_paired_fold_differences',pd.DataFrame(fold_rows))
    # Primary fold-level intervals, conditional on fitted predictions; not independent folds.
    intervals=[]
    for split in o.split.unique():
        for name in dict.fromkeys([CONVENTIONAL,PREVIOUS,WORDCHAR,FIXED_SVM]+FEATURES[1:]+BALANCING[1:]):
            aa=q[(q.split==split)&(q.method==PROPOSED)].sort_values('id'); bb=q[(q.split==split)&(q.method==name)].sort_values('id'); assert np.array_equal(aa.id,bb.id); intervals.append({'split':split,'comparator':name,**grouped_ci(aa,bb,cfg['bootstrap_repeats'])})
    save('21_fold_intervals',pd.DataFrame(intervals))
    cross=[]
    for split,z in p[p.role=='cross_source'].groupby('split'):
        a=z[z.method==PROPOSED].sort_values('id')
        for name in [PREVIOUS,WORDCHAR,FIXED_SVM,'Word–character SVM']:
            b=z[z.method==name].sort_values('id'); assert np.array_equal(a[['id','group','y']].to_numpy(),b[['id','group','y']].to_numpy())
            cross.append({'split':split,'reference':PROPOSED,'comparator':name,**grouped_ci(a,b,cfg['bootstrap_repeats'])})
    save('26_cross_source_paired_intervals',pd.DataFrame(cross))
    threshold=[]
    for name,z in p[p.role=='threshold'].groupby('method'):
        y=z.y.to_numpy(); pp=z.pred.to_numpy(); fp=int(((y==0)&(pp==1)).sum()); fn=int(((y==1)&(pp==0)).sum()); threshold.append({'policy':name,'n':len(z),'f1':f1_score(y,pp),'false_positives':fp,'false_negatives':fn,'fpr':fp/max(1,(y==0).sum()),'recall':1-fn/max(1,(y==1).sum()),'cost_FP1':fp+fn,'cost_FP5':5*fp+fn,'cost_FP10':10*fp+fn})
    th=pd.DataFrame(threshold); save('09_threshold_tradeoffs',th)
    diag=pd.read_csv(out/'mcdm_diagnostic.csv'); diag=diag[diag.scope=='Pooled']; dist=diag.groupby('y')[['topsis','vikor']].agg(['mean','std','median','min','max']); dist.columns=['_'.join(x) for x in dist.columns]; save('10_mcdm_distributions',dist.reset_index()); dominance=diag.groupby(['y','max_regret_criterion']).size().rename('n').reset_index(); dominance['fraction']=dominance.n/dominance.groupby('y').n.transform('sum'); save('11_vikor_dominance',dominance); save('12_smote_geometry',pd.read_csv(out/'smote_geometry.csv')); save('22_mcdm_weights_and_gaps',pd.read_csv(out/'mcdm_diagnostic.csv').groupby(['scope','split'])[[c for c in diag.columns if c.startswith(('weight_','gap_'))]].first().reset_index())
    scales=pd.read_csv(out/'mcdm_diagnostic.csv'); cols=[c for c in scales.columns if c.startswith('amplification_')]; save('24_vikor_amplification',scales.groupby(['scope','split'])[cols].first().reset_index()); save('25_vikor_beyond_spam_centroid',diag.groupby('y')[[c for c in diag.columns if c.startswith('beyond_spam_')]].mean().reset_index());
    times=pd.read_csv(out/'timing.csv'); training=times[(times.kind=='End-to-end training and testing')&(times.method==PROPOSED)]; cols=['raw_train_seconds','train_seconds','raw_test_seconds','transform_predict_seconds','total_seconds','test_e2e_seconds','throughput','peak_rss_mib']; scaling=training.groupby('workers')[cols].agg(['median','min','max']); scaling.columns=['_'.join(x) for x in scaling.columns]; scaling=scaling.reset_index(); scaling['training_speedup']=scaling.train_seconds_median.iloc[0]/scaling.train_seconds_median; scaling['end_to_end_speedup']=scaling.total_seconds_median.iloc[0]/scaling.total_seconds_median; save('13_training_scalability',scaling)
    inf=times[(times.kind=='Batch inference')&(times.method==PROPOSED)].groupby('workers')[['test_e2e_seconds','throughput']].agg(['median','min','max']); inf.columns=['_'.join(x) for x in inf.columns]; inf=inf.reset_index(); inf['speedup']=inf.test_e2e_seconds_median.iloc[0]/inf.test_e2e_seconds_median; save('14_inference_scalability',inf); save('15_computational_cost_comparison',times[times.kind=='End-to-end training and testing']); save('16_single_message_latency',times[times.kind=='Single-message latency'].drop(columns=['latency_samples_ms'],errors='ignore')); save('17_parallel_equivalence',pd.read_csv(out/'parallel_equivalence.csv')); save('23_batch_inference_comparison',times[(times.kind=='Batch inference')&(times.workers==1)].groupby('method')[['test_e2e_seconds','throughput']].agg(['median','min','max']).pipe(lambda d: d.set_axis(['_'.join(c) for c in d.columns],axis=1)).reset_index())
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.labelsize':10,'legend.fontsize':9,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':300,'pdf.fonttype':42,'ps.fonttype':42})
    def finish(fig,name):
        fig.tight_layout(); fig.savefig(figures/(name+'.png'),dpi=300,bbox_inches='tight'); fig.savefig(figures/(name+'.pdf'),bbox_inches='tight'); plt.close(fig)
    def bars(names,name):
        d=summary.set_index('method').loc[names]; fig,ax=plt.subplots(figsize=(8,max(3.2,len(d)*.39))); pos=np.arange(len(d))
        for j,k in enumerate(['f1','auc','auprc']): ax.barh(pos+(j-1)*.23,d[k],height=.22,color=COLORS[j],label=['Spam F1','ROC-AUC','Average precision'][j])
        ax.set_yticks(pos,d.index); ax.invert_yaxis(); ax.set_xlim(0,1); ax.set_xlabel('Score'); ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=3,frameon=False); ax.grid(axis='x',alpha=.2); ax.set_axisbelow(True); finish(fig,name)
    bars(MODELS,'01_model_comparison'); bars(FEATURES,'02_feature_ablation'); bars(BALANCING,'03_imbalance_ablation')
    for curve,filename in [('roc','04_roc_curves'),('pr','05_precision_recall_curves')]:
        fig,ax=plt.subplots(figsize=(5.5,4.2))
        for j,name in enumerate([PROPOSED,PREVIOUS,WORDCHAR,'Word–character SVM']):
            z=q[q.method==name]; x,y,_=roc_curve(z.y,z.score) if curve=='roc' else precision_recall_curve(z.y,z.score); x,y=(x,y) if curve=='roc' else (y,x); ax.plot(x,y,color=COLORS[j],label=name,linewidth=1.5)
        ax.set(xlim=(0,1),ylim=(0,1),xlabel='False-positive rate' if curve=='roc' else 'Recall',ylabel='True-positive rate' if curve=='roc' else 'Precision'); ax.legend(); finish(fig,filename)
    fig,ax=plt.subplots(figsize=(6.5,3.8)); d=m[(m.role=='cross_source')&m.method.isin([PROPOSED,PREVIOUS,WORDCHAR,'Word–character SVM'])].pivot(index='split',columns='method',values='f1'); d=d.reindex(columns=[PROPOSED,PREVIOUS,WORDCHAR,'Word–character SVM']); d.index=[x.replace('_to_',' → ') for x in d.index]; d.plot.bar(ax=ax,color=COLORS,rot=0); ax.set(xlabel='Training source → test source',ylabel='Spam F1',ylim=(0,1)); ax.legend(loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2,frameon=False); finish(fig,'06_cross_source')
    fig,ax=plt.subplots(figsize=(6.2,4))
    for j,r in th.iterrows(): ax.scatter(r.false_positives,r.false_negatives,color=COLORS[j%len(COLORS)],marker=['o','s','^','D','v','P','X'][j%7],label=r.policy)
    ax.set(xlabel='False positives',ylabel='False negatives'); ax.legend(fontsize=8,loc='center left',bbox_to_anchor=(1.01,.5),frameon=False); finish(fig,'07_threshold_tradeoff')
    for name in ('topsis','vikor'):
        fig,ax=plt.subplots(figsize=(5.6,3.6)); values=[diag[diag.y==0][name],diag[diag.y==1][name]]; lo=min(0.,diag[name].min()); hi=max(1.,diag[name].max()); ax.hist(values,bins=np.linspace(lo,hi,31),density=True,histtype='step',linewidth=1.7,color=COLORS[:2],label=['Ham','Spam']); ax.set(xlabel=name.upper()+' score',ylabel='Density'); ax.legend(); finish(fig,'08_'+name+'_distribution')
    fig,ax=plt.subplots(figsize=(5.6,3.8)); ax.plot(scaling.workers,scaling.training_speedup,'o-',color=COLORS[0],label='Training'); ax.plot(scaling.workers,scaling.end_to_end_speedup,'s-',color=COLORS[1],label='End-to-end'); ax.plot(inf.workers,inf.speedup,'^-',color=COLORS[2],label='Batch inference'); ax.set(xlabel='Workers',ylabel='Speedup relative to one worker',xticks=scaling.workers); ax.legend(); finish(fig,'09_parallel_speedup')
    fig,ax=plt.subplots(figsize=(5.6,3.8)); ax.plot(scaling.workers,scaling.total_seconds_median,'o-',color=COLORS[0],label='End-to-end'); ax.fill_between(scaling.workers.to_numpy(),scaling.total_seconds_min.to_numpy(),scaling.total_seconds_max.to_numpy(),color=COLORS[0],alpha=.15); ax.plot(scaling.workers,scaling.train_seconds_median,'s-',color=COLORS[1],label='Training'); ax.set(xlabel='Workers',ylabel='Elapsed time (s)',xticks=scaling.workers); ax.legend(); finish(fig,'10_training_runtime')
    fig,ax=plt.subplots(figsize=(5.6,3.8)); ax.plot(inf.workers,inf.throughput_median,'o-',color=COLORS[0]); ax.fill_between(inf.workers.to_numpy(),inf.throughput_min.to_numpy(),inf.throughput_max.to_numpy(),color=COLORS[0],alpha=.15); ax.set(xlabel='Workers',ylabel='Messages per second',xticks=inf.workers); finish(fig,'11_inference_throughput')
    # Confusion matrices for proposed framework and strong comparator.
    fig,axs=plt.subplots(1,2,figsize=(6.7,3.1));
    for ax,name in zip(axs,[PROPOSED,WORDCHAR]):
        r=confusion[confusion.method==name].iloc[0]; mat=np.array([[r.TN,r.FP],[r.FN,r.TP]]); ax.imshow(mat,cmap='Blues',vmin=0,vmax=max(confusion[['TN','FP','FN','TP']].max())); ax.set_xticks([0,1],['Ham','Spam']); ax.set_yticks([0,1],['Ham','Spam']); ax.set_xlabel('Predicted label'); ax.set_ylabel('True label'); ax.text(.5,1.04,name,ha='center',transform=ax.transAxes,fontsize=9);
        for i in range(2):
            for j in range(2): ax.text(j,i,str(mat[i,j]),ha='center',va='center',color='white' if mat[i,j]>mat.max()*.55 else '#172A39');
    finish(fig,'13_confusion_matrices')
    if scaling.peak_rss_mib_median.notna().any():
        fig,ax=plt.subplots(figsize=(5.6,3.8)); ax.plot(scaling.workers,scaling.peak_rss_mib_median,'o-',color=COLORS[0]); ax.set(xlabel='Workers',ylabel='Peak summed process RSS (MiB)',xticks=scaling.workers); finish(fig,'12_memory')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--results',type=Path,default=Path(__file__).resolve().parents[1]/'results'); p.add_argument('--smoke',action='store_true'); a=p.parse_args(); cfg=json.loads((Path(__file__).resolve().parents[1]/'config/protocol.json').read_text());
    if a.smoke: cfg.update(outer_folds=3,bootstrap_repeats=20,group_permutation_repeats=100)
    generate(a.results,cfg,a.smoke)
