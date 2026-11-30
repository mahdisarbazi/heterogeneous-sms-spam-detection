"""Corpus loading, near-duplicate grouping, and metric utilities retained from R3."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import argparse, json, re, time, warnings, sys, traceback, unicodedata, inspect, zipfile, platform
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn import __version__ as skver
from sklearn.feature_extraction.text import HashingVectorizer,TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (f1_score,roc_auc_score,average_precision_score,accuracy_score,balanced_accuracy_score,matthews_corrcoef,confusion_matrix,precision_score,recall_score)
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.exceptions import ConvergenceWarning
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits
from imblearn.over_sampling import SMOTE
from nltk.stem import PorterStemmer
warnings.filterwarnings('ignore',category=ConvergenceWarning)
SEED=42
BASES=('RF','SVM','GB','KNN','GNB','LR','MLP')
STEM=PorterStemmer()

def norm(s): return ' '.join(unicodedata.normalize('NFKC',str(s)).casefold().split())
def key(s):
    s=norm(s); s=re.sub(r'https?://\S+|www\.\S+',' URL ',s); s=re.sub(r'\d+',' NUM ',s); return ' '.join(s.split())
def lexical(s):
    s=re.sub(r'https?://\S+|www\.\S+',' urltoken ',s,flags=re.I)
    s=re.sub(r'\+?\d(?:[\s().-]*\d){6,}',' phonetoken ',s)
    s=re.sub(r'\b\d+(?:[.,]\d+)?\b',' numbertoken ',s)
    s=re.sub(r'[$£€¥₹₦]',' currencytoken ',s).replace('%',' percenttoken ').replace('!',' exclamtoken ')
    return ' '.join(STEM.stem(t) for t in re.findall(r'[a-z]+',s.lower()) if t not in ENGLISH_STOP_WORDS)
def read_table(p):
    p=Path(p)
    if p.suffix.lower() in ('.xlsx','.xls'): return pd.read_excel(p)
    if p.name.lower()=='smsspamcollection': return pd.read_csv(p,sep='\t',header=None,names=['label','text'],encoding='utf-8')
    for enc in ('utf-8-sig','latin1'):
        try: return pd.read_csv(p,encoding=enc,sep=None,engine='python')
        except (UnicodeError,pd.errors.ParserError): pass
    raise ValueError(f'Cannot read {p}')
def col(df, names):
    lookup={re.sub(r'[^a-z0-9]','',str(c).lower()):c for c in df.columns}
    for c in names:
        if c in lookup: return lookup[c]
    return None

def load(p, source=None):
    d=read_table(p)
    tc=col(d,['text','message','sms','smsmessage','messagetext','content','v2','body','smscontent'])
    yc=col(d,['spam','label','class','category','target','v1','type','isspam','labelnum','smslabel','classification'])
    sc=col(d,['source','dataset','origin','datasource','datasetname'])
    if tc is None or yc is None:
        # raw UCI with no header
        try:
            t=pd.read_csv(p,sep='\t',header=None,names=['label','text'],encoding='utf-8')
            if t.label.astype(str).str.lower().isin(['ham','spam']).mean()>.95: d=t; tc='text'; yc='label'; sc=None
        except Exception: pass
    if tc is None or yc is None: raise ValueError(f'{p}: need text/message and label/spam columns. Found {list(d.columns)}')
    y=d[yc].astype(str).str.strip().str.lower().map({'ham':0,'spam':1,'0':0,'1':1,'0.0':0,'1.0':1,'false':0,'true':1,'legitimate':0,'normal':0,'non-spam':0,'nonspam':0})
    s=pd.Series(source,index=d.index) if source else (d[sc].astype(str).str.strip() if sc is not None else pd.Series('Unknown',index=d.index))
    s=s.map(lambda x: 'ExAIS' if 'exais' in x.lower() else ('UCI' if 'uci' in x.lower() else x))
    out=pd.DataFrame({'text':d[tc],'y':y,'source':s}).dropna(subset=['text','y']); out['text']=out.text.astype(str); out=out[out.text.str.strip().ne('')].copy(); out['y']=out.y.astype(int)
    print(f'{Path(p).name}: valid {len(out)}/{len(d)}; sources {out.source.value_counts().to_dict()}',flush=True)
    if len(out)<.9*len(d): raise ValueError('More than 10% of rows invalid; check labels/text before continuing.')
    return out

def group_data(d, threshold=.90):
    d=d.copy(); d['norm']=d.text.map(norm)
    conflict=d.groupby('norm').y.nunique(); bad=set(conflict[conflict>1].index)
    n0=len(d); d=d[~d.norm.isin(bad)].drop_duplicates(['source','norm']).reset_index(drop=True)
    n=len(d); parent=np.arange(n); sizes=np.ones(n,dtype=int)
    def root(a):
        while parent[a]!=a: parent[a]=parent[parent[a]]; a=parent[a]
        return a
    def union(a,b):
        a,b=root(a),root(b)
        if a!=b:
            if sizes[a]<sizes[b]: a,b=b,a
            parent[b]=a; sizes[a]+=sizes[b]
    # Stateless representation: grouping only, never features used by classifier.
    keys=d.text.map(key); seen={}
    for i,k in enumerate(keys):
        if k in seen: union(i,seen[k])
        else: seen[k]=i
    X=HashingVectorizer(analyzer='char',ngram_range=(3,5),n_features=2**18,alternate_sign=False,norm='l2',dtype=np.float32).transform(keys)
    pairs=0; cross=0; ts=time.perf_counter(); src=d.source.to_numpy()
    for a in range(0,n,192):
        sim=(X[a:a+192]@X.T).tocoo(); mask=(sim.data>=threshold)&(sim.col>sim.row+a)
        for i,j in zip(sim.row[mask]+a,sim.col[mask]):
            union(int(i),int(j)); pairs+=1; cross+=int(src[i]!=src[j])
    d['group']=[root(i) for i in range(n)]; d['id']=np.arange(n)
    audit={'raw_valid':n0,'conflict_groups_removed':len(bad),'after_within_source_exact_dedup':n,'similar_pairs':pairs,'cross_source_similar_pairs':cross,'groups':int(d.group.nunique()),'largest_group':int(d.groupby('group').size().max()),'mixed_label_groups':int((d.groupby('group').y.nunique()>1).sum()),'cross_source_groups':int((d.groupby('group').source.nunique()>1).sum()),'threshold':threshold,'group_seconds':time.perf_counter()-ts}
    return d,audit

def metrics(y,p,threshold=.5):
    pred=(p>=threshold).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(f1=f1_score(y,pred,zero_division=0),macro_f1=f1_score(y,pred,average='macro',zero_division=0),auc=roc_auc_score(y,p),auprc=average_precision_score(y,p),mcc=matthews_corrcoef(y,pred),balanced_accuracy=balanced_accuracy_score(y,pred),accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0),fp=int(fp),fn=int(fn),fpr=fp/max(1,fp+tn),threshold=threshold)

