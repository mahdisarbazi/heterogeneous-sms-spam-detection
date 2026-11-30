"""Shared model and feature definitions from the executed R3 protocol.
Original historical R2 code was unavailable; this is not a byte-identical R2 implementation.
The final experiment entrypoint is experiment.py.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'): os.environ[k]='1'
import argparse, hashlib, json, platform, sys, time, traceback, threading, warnings, zipfile, math, re
from pathlib import Path
from collections import Counter
from itertools import combinations
import numpy as np
import pandas as pd
import scipy
from scipy.stats import binomtest, t as tdist
from sklearn import __version__ as skver
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV, StratifiedShuffleSplit
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.exceptions import ConvergenceWarning
from imblearn.over_sampling import SMOTE
import imblearn, nltk, networkx as nx, spacy, joblib
try:
    import psutil
except ImportError:
    psutil = None
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
from pilot_reference import load, group_data, norm, metrics, STEM
from sklearn.base import clone
import inspect
warnings.filterwarnings('ignore', category=ConvergenceWarning)
ROOT=Path(__file__).resolve().parents[1]
BASES=('RF','SVM','GB','KNN','GNB','LR','MLP')
VARIANTS=['both_smote','no_mcdm_smote','topsis_smote','vikor_smote','lr_score_smote','lda_score_smote','tfidf_smote','network_smote','network_no_mcdm_smote','both_weights','both_none']
REPEAT_VARIANTS=['both_smote','no_mcdm_smote','topsis_smote','vikor_smote','network_smote','network_no_mcdm_smote']
CRITERIA=['char_count','word_count','digit_count','exclam_count','percent_count']
SMOKE=False
NLP=None

def jdefault(x):
    if isinstance(x,np.generic): return x.item()
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,Path): return str(x)
    if isinstance(x,type): return x.__module__+"."+x.__name__
    raise TypeError(type(x).__name__)
def atomic(path,obj):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(obj,default=jdefault,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf-8'); os.replace(tmp,path)
def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def log(*a): print(*a,flush=True)
def folds(y,g,n,seed=42):
    out=list(StratifiedGroupKFold(n_splits=n,shuffle=True,random_state=seed).split(np.zeros(len(y)),y,g))
    for a,b in out:
        assert not set(g[a])&set(g[b]),'Group leakage'
        if len(np.unique(y[a]))!=2 or len(np.unique(y[b]))!=2: raise ValueError('A group fold has one class')
    return out

from raw_features import raw_compute

def take(data,idx): return ([data[0][i] for i in idx],data[1][idx],data[2][idx],data[3][idx])

class Representation:
    def __init__(self,variant,max_features=500): self.variant=variant; self.max_features=max_features
    def fit(self,data,y):
        lex,raw,pos,graph=data; self.tf=TfidfVectorizer(max_features=self.max_features,min_df=2,max_df=.8,ngram_range=(1,1),norm='l2',smooth_idf=True,sublinear_tf=False); self.tf.fit(lex)
        if self.variant=='tfidf': return self
        self.mm=MinMaxScaler().fit(raw); z=self.mm.transform(raw)
        with np.errstate(divide='ignore',invalid='ignore'): corr=np.nan_to_num(np.corrcoef(z,rowvar=False),nan=0.,posinf=0.,neginf=0.)
        np.fill_diagonal(corr,1); info=z.std(axis=0)*(1-corr).sum(axis=1); self.w=info/info.sum() if info.sum()>1e-12 else np.ones(5)/5
        self.h=z[y==0].mean(axis=0); self.s=z[y==1].mean(axis=0)
        r=self.regret(z); sr=np.column_stack([r.sum(axis=1),r.max(axis=1)]); self.lo=sr.min(axis=0); self.hi=sr.max(axis=0)
        return self
    def regret(self,z): return self.w*np.abs(z-self.s)/np.maximum(np.abs(self.h-self.s),1e-8)
    def scores(self,raw):
        z=self.mm.transform(raw)
        # R2 Eq. 6: square the entire weighted difference (pilot used w, not w**2).
        dh=np.linalg.norm((z-self.h)*self.w,axis=1); ds=np.linalg.norm((z-self.s)*self.w,axis=1)
        r=self.regret(z); sr=np.column_stack([r.sum(axis=1),r.max(axis=1)])
        return np.column_stack([dh/(dh+ds+1e-12),np.clip(1-((sr-self.lo)/(self.hi-self.lo+1e-12)).mean(axis=1),0,1)])
    def engineered(self,data,extra=None):
        _,raw,pos,graph=data; v=self.variant
        if v=='lex_graph': return graph
        s=self.scores(raw); a=[pos,raw]
        if v.startswith('network'): a.append(graph)
        if v in ('both','network'): a.append(s)
        if v=='topsis': a.append(s[:,0:1])
        if v=='vikor': a.append(s[:,1:2])
        if v in ('lr_score','lda_score'): a.append(np.asarray(extra).reshape(-1,1))
        return np.column_stack(a)
    def structural_model(self,raw,y):
        m=LogisticRegression(max_iter=500,random_state=42) if self.variant=='lr_score' else LinearDiscriminantAnalysis(solver='lsqr',shrinkage='auto')
        return Pipeline([('scale',StandardScaler()),('model',m)]).fit(raw,y)
    def fit_transform(self,data,y,g):
        self.fit(data,y); tf=self.tf.transform(data[0]).toarray(); self.extra_model=None
        if self.variant=='tfidf': return tf
        extra=None
        if self.variant in ('lr_score','lda_score'):
            extra=np.empty(len(y));
            for a,b in folds(y,g,3): extra[b]=self.structural_model(data[1][a],y[a]).predict_proba(data[1][b])[:,1]
            self.extra_model=self.structural_model(data[1],y)
        eng=self.engineered(data,extra); self.scaler=StandardScaler().fit(eng); return np.column_stack([tf,self.scaler.transform(eng)])
    def transform(self,data):
        tf=self.tf.transform(data[0]).toarray()
        if self.variant=='tfidf': return tf
        extra=self.extra_model.predict_proba(data[1])[:,1] if self.extra_model is not None else None
        return np.column_stack([tf,self.scaler.transform(self.engineered(data,extra))])

def model(name,seed=42,smoke=False):
    return {'RF':lambda:RandomForestClassifier(n_estimators=12 if smoke else 150,max_features='log2',random_state=seed,n_jobs=1), 'SVM':lambda:LinearSVC(C=1.,random_state=seed), 'GB':lambda:GradientBoostingClassifier(n_estimators=8 if smoke else 100,random_state=seed), 'KNN':lambda:KNeighborsClassifier(n_neighbors=5,n_jobs=1), 'GNB':GaussianNB, 'LR':lambda:LogisticRegression(max_iter=100 if smoke else 1000,random_state=seed), 'MLP':lambda:MLPClassifier(hidden_layer_sizes=(64,),alpha=.0001,max_iter=8 if smoke else 200,random_state=seed)}[name]()
def fit_model(name,X,y,policy,smoke):
    m=model(name,smoke=smoke); kw={}
    if policy=='weights' and 'sample_weight' in inspect.signature(m.fit).parameters: kw['sample_weight']=compute_sample_weight('balanced',y)
    m.fit(X,y,**kw); return m

def resample(x,y,policy,k):
    if policy=='smote': return SMOTE(random_state=42,k_neighbors=min(k,int(np.bincount(y).min())-1)).fit_resample(x,y)
    return x,y

def probability(m,X,cal=None):
    return cal.predict_proba(m.decision_function(X).reshape(-1,1))[:,1] if cal is not None else m.predict_proba(X)[:,1]

def fit_shared(data,y,g,variant,policy,workers,smoke,dim=500,k=5):
    rep=Representation(variant,dim); x=rep.fit_transform(data,y,g); x,yfit=resample(x,y,policy,k)
    # Group-aware sigmoid calibration for SVM, fitted on predictions from fold-local transforms and SMOTE.
    margins=np.empty(len(y));
    for a,b in folds(y,g,3):
        r=Representation(variant,dim); xa=r.fit_transform(take(data,a),y[a],g[a]); xa,ya=resample(xa,y[a],policy,k)
        svm=fit_model('SVM',xa,ya,policy,smoke); margins[b]=svm.decision_function(r.transform(take(data,b)))
    cal=LogisticRegression(C=1.,max_iter=500,random_state=42).fit(margins.reshape(-1,1),y)
    ms=Parallel(n_jobs=workers,prefer='threads')(delayed(fit_model)(name,x,yfit,policy,smoke) for name in BASES)
    return rep,ms,cal

def base_predict(fitted,data,workers):
    rep,ms,cal=fitted; x=rep.transform(data)
    return np.column_stack(Parallel(n_jobs=workers,prefer='threads')(delayed(probability)(m,x,cal if name=='SVM' else None) for name,m in zip(BASES,ms)))
def stack_fit(data,y,g,variant='both',policy='smote',workers=1,smoke=False,nfold=5,dim=500,k=5,trees=200,depth=5):
    oof=np.empty((len(y),len(BASES)))
    for a,b in folds(y,g,nfold):
        f=fit_shared(take(data,a),y[a],g[a],variant,policy,workers,smoke,dim,k); oof[b]=base_predict(f,take(data,b),workers)
    meta=RandomForestClassifier(n_estimators=12 if smoke else trees,max_depth=depth,random_state=42,n_jobs=1)
    kw={'sample_weight':compute_sample_weight('balanced',y)} if policy=='weights' else {}; meta.fit(oof,y,**kw)
    f=fit_shared(data,y,g,variant,policy,workers,smoke,dim,k)
    return f,meta

def stack_predict(f,data,workers):
    base=base_predict(f[0],data,workers); return f[1].predict_proba(base)[:,1],base

def blending(data,y,g,te,workers,smoke):
    a,b=folds(y,g,5 if not smoke else 3)[0]
    # StratifiedGroupKFold returns majority a, minority b. Train on a, meta on b.
    f=fit_shared(take(data,a),y[a],g[a],'both','smote',workers,smoke)
    meta=RandomForestClassifier(n_estimators=12 if smoke else 200,max_depth=5,random_state=42,n_jobs=1).fit(base_predict(f,take(data,b),workers),y[b]); return meta.predict_proba(base_predict(f,te,workers))[:,1]

def strong_baseline(texts,y,g,test,kind,mode='word_char'):
    word=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True)
    char=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,sublinear_tf=True)
    feature=FeatureUnion([('word',word),('char',char)]) if mode=='word_char' else word
    m=LogisticRegression(max_iter=1000,random_state=42) if kind=='LR' else LinearSVC(random_state=42)
    pipe=Pipeline([('features',feature),('model',m)])
    grid={'model__C':[.1,1,10],'model__class_weight':[None,'balanced']}
    search=GridSearchCV(pipe,grid,cv=folds(y,g,3),scoring='average_precision',n_jobs=1,refit=True); search.fit(texts,y)
    best=search.best_estimator_; p=best.predict_proba(test)[:,1] if kind=='LR' else scipy.special.expit(best.decision_function(test))
    return p,search.best_params_

def threshold_for(y,p,target):
    # Scores >= threshold count as spam; choose most permissive feasible empirical FPR.
    ham=np.sort(p[y==0]); allowed=int(np.floor(target*len(ham))); return float(np.nextafter(ham[-allowed-1],np.inf)) if allowed<len(ham) else 0.

def smote_geometry(data,y,g,variant):
    r=Representation(variant); x=r.fit_transform(data,y,g); dim=len(r.tf.vocabulary_); m=x[y==1]
    n=min(6,len(m)); ix=NearestNeighbors(n_neighbors=n,n_jobs=1).fit(m).kneighbors(m,return_distance=False); totals=[]; proportions=[]
    for i,neighbors in enumerate(ix):
        for j in [j for j in neighbors if j!=i][:5]:
            sq=(m[i]-m[j])**2; total=float(sq.sum())
            if total>0: totals.append(total); proportions.append(float(sq[:dim].sum()/total))
    return {'variant':variant,'minority_n':len(m),'pairs_nonzero':len(proportions),'mean_tfidf_fraction':float(np.mean(proportions)) if proportions else 0.,'median_tfidf_fraction':float(np.median(proportions)) if proportions else 0.,'mean_squared_distance':float(np.mean(totals)) if totals else 0.}

def diag(f,raw,y,ids):
    sc=f.scores(raw); z=f.mm.transform(raw); r=f.regret(z)
    gap=np.abs(f.h-f.s); amp=f.w/np.maximum(gap,1e-8)
    # A value beyond the spam centroid in the ham-to-spam direction still raises absolute regret.
    beyond=(z-f.s)*(f.s-f.h)>0
    return [{'id':int(i),'y':int(yy),'topsis':float(a),'vikor':float(b),'max_regret_criterion':CRITERIA[j],'max_regret':float(rr[j]),**{f'weight_{n}':float(w) for n,w in zip(CRITERIA,f.w)},**{f'gap_{n}':float(w) for n,w in zip(CRITERIA,gap)},**{f'amplification_{n}':float(w) for n,w in zip(CRITERIA,amp)},**{f'beyond_spam_{n}':int(w) for n,w in zip(CRITERIA,beyond_row)}} for i,yy,(a,b),j,rr,beyond_row in zip(ids,y,sc,np.argmax(r,axis=1),r,beyond)]

class PeakRSS:
    def __enter__(self):
        self.stop=threading.Event(); self.peak=0; self.base=0; self.proc=psutil.Process(); self.base=self.measure(); self.peak=self.base
        def loop():
            while not self.stop.wait(.1): self.peak=max(self.peak,self.measure())
        self.thread=threading.Thread(target=loop,daemon=True); self.thread.start(); return self
    def measure(self):
        total=0
        for p in [self.proc]+self.proc.children(recursive=True):
            try: total+=p.memory_info().rss
            except (psutil.NoSuchProcess,psutil.AccessDenied): pass
        return total/1024**2
    def __exit__(self,*args): self.stop.set(); self.thread.join(); self.peak=max(self.peak,self.measure())

def parse_variant(s): return s.rsplit('_',1)
def split_check(tr,te,g):
    assert not np.intersect1d(tr,te).size
    assert not set(g[tr])&set(g[te]),'Train/test group overlap'

def result_row(name,y,p,ids,group,source,threshold=.5,**extra):
    p=np.asarray(p,dtype=float); assert len(p)==len(y) and np.isfinite(p).all()
    return {'name':name,**metrics(y,p,threshold),**extra,'n':len(y),'predictions':[{'id':int(i),'group':int(g),'source':str(s),'y':int(a),'score':float(b),'pred':int(b>=threshold)} for i,g,s,a,b in zip(ids,group,source,y,p)]}

def holm(ps):
    order=np.argsort(ps); adjusted=np.empty(len(ps)); last=0.
    for rank,i in enumerate(order): last=max(last,min(1.,float(ps[i])*(len(ps)-rank))); adjusted[i]=last
    return adjusted

def group_bootstrap(a,b,n=1000,seed=42):
    # Fixed-prediction conditional uncertainty. Does not include retraining variability.
    aa=a.sort_values('id'); bb=b.sort_values('id'); assert np.array_equal(aa.id,bb.id) and np.array_equal(aa.y,bb.y)
    y=aa.y.to_numpy(); pa=aa.pred.to_numpy(); pb=bb.pred.to_numpy(); sa=aa.score.to_numpy(); sb=bb.score.to_numpy()
    _,group=np.unique(aa.group.to_numpy(),return_inverse=True); order=np.argsort(group); chunks=np.split(order,np.flatnonzero(np.diff(group[order]))+1); rng=np.random.default_rng(seed); vals=[]
    for _ in range(n):
        idx=np.concatenate([chunks[i] for i in rng.integers(len(chunks),size=len(chunks))]); yy=y[idx]
        if len(np.unique(yy))<2: continue
        vals.append([f1_score(yy,pa[idx],zero_division=0)-f1_score(yy,pb[idx],zero_division=0),average_precision_score(yy,sa[idx])-average_precision_score(yy,sb[idx])])
    lo,hi=np.quantile(vals,[.025,.975],axis=0)
    return {'delta_f1':f1_score(y,pa)-f1_score(y,pb),'f1_low':lo[0],'f1_high':hi[0],'delta_ap':average_precision_score(y,sa)-average_precision_score(y,sb),'ap_low':lo[1],'ap_high':hi[1],'bootstrap_n':len(vals)}

