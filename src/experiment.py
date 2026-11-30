"""Fixed heterogeneous stacking experiment. No architecture search on evaluation folds."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[key]='1'
import argparse, hashlib, inspect, json, platform, sys, time, threading, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.model_selection import StratifiedGroupKFold
from threadpoolctl import threadpool_limits
import r3 as R

ROOT=Path(__file__).resolve().parents[1]
CORE=tuple(n for n in R.BASES if n not in ('LR','SVM'))
PROPOSED='Proposed framework'
CONVENTIONAL='Conventional stacking'
WORDCHAR='Word–character LR'
PREVIOUS='Stacking with sparse LR only'
FIXED_SVM='Word–character SVM (fixed)'

def fixed_svm():
    from sklearn.svm import LinearSVC
    return LinearSVC(C=1.,class_weight=None,random_state=42,max_iter=5000,dual=False)

def fit_fixed_svm(x,y):
    m=fixed_svm().fit(x,y)
    if int(np.max(m.n_iter_))>=m.max_iter: raise RuntimeError('Sparse SVM failed to converge')
    return m
NAMES={ 'both':PROPOSED,'no_mcdm':'Without MCDM','topsis':'TOPSIS only','vikor':'VIKOR only','lr_score':'Structural LR score','lda_score':'Structural LDA score','tfidf':'Without engineered features','network':'With network features','network_no_mcdm':'Network features without MCDM'}
VARIANTS=[(x,'smote') for x in NAMES]+[('both','weights'),('both','none')]
BASE_LABELS={'RF':'Random forest','SVM':'Linear SVM','GB':'Gradient boosting','KNN':'K-nearest neighbors','GNB':'Gaussian naive Bayes','LR':'Conventional LR','MLP':'Multilayer perceptron'}

def subset(seq,ix): return [seq[int(i)] for i in ix]
def meta_model(smoke,depth=5): return RandomForestClassifier(n_estimators=12 if smoke else 200,max_depth=depth,random_state=42,n_jobs=1)
def variant_label(v,p): return {'weights':'Class weighting (compact branch)','none':'No balancing (compact branch)'}.get(p,NAMES[v])
def vectorizer(mode='word_char'):
    word=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True)
    return FeatureUnion([('word',word),('char',TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,sublinear_tf=True))]) if mode=='word_char' else word

def fit_branch(text,y,g,cfg,smoke=False,kind='LR',mode='word_char',pair=False):
    from sklearn.svm import LinearSVC
    grid=[(c,w) for c in cfg['branch_C'] for w in cfg['branch_class_weight']]
    def model(c,w): return LogisticRegression(C=c,class_weight=w,max_iter=1000,random_state=42) if kind=='LR' else LinearSVC(C=c,class_weight=w,random_state=42)
    def score(m,x): return m.predict_proba(x)[:,1] if kind=='LR' else scipy.special.expit(m.decision_function(x))
    folds=R.folds(y,g,cfg['branch_tuning_folds']); ap=np.zeros((len(folds),len(grid)))
    for i,(a,b) in enumerate(folds):
        v=vectorizer(mode); x=v.fit_transform(subset(text,a)); z=v.transform(subset(text,b))
        for j,(c,w) in enumerate(grid): ap[i,j]=average_precision_score(y[b],score(model(c,w).fit(x,y[a]),z))
    j=int(np.argmax(ap.mean(axis=0))); c,w=grid[j]; v=vectorizer(mode); x=v.fit_transform(text); m=model(c,w).fit(x,y)
    params={'C':c,'class_weight':w,'dimension':x.shape[1],'training_nnz':x.nnz,'training_density':x.nnz/(x.shape[0]*x.shape[1]),'mean_AP':float(ap[:,j].mean()),'grid':[{'C':cc,'class_weight':ww,'fold_AP':ap[:,jj].tolist()} for jj,(cc,ww) in enumerate(grid)]}
    if pair:
        svm=fit_fixed_svm(x.tocsr(),y); params.update(svm_C=1.,svm_class_weight=None,svm_dual=False,svm_iterations=int(svm.n_iter_)); return v,m,params,svm
    return v,m,params

def branch_predict(f,text):
    x=f[0].transform(text); m=f[1]; return m.predict_proba(x)[:,1] if hasattr(m,'predict_proba') else scipy.special.expit(m.decision_function(x))

def pair_predict(f,text):
    x=f[0].transform(text).tocsr(); return np.column_stack([f[1].predict_proba(x)[:,1],scipy.special.expit(f[3].decision_function(x))])

def fit_core(data,y,g,v,p,workers,smoke,dim=500,k=5,legacy=False):
    # Same equations, scaling, group-local calibration and learner parameters as executed R3.
    rep=R.Representation(v,dim); x=rep.fit_transform(data,y,g); x,yfit=R.resample(x,y,p,k)
    cal=None
    if legacy:
        margins=np.empty(len(y))
        for a,b in R.folds(y,g,3):
            r=R.Representation(v,dim); xa=r.fit_transform(R.take(data,a),y[a],g[a]); xa,ya=R.resample(xa,y[a],p,k)
            m=R.fit_model('SVM',xa,ya,p,smoke); margins[b]=m.decision_function(r.transform(R.take(data,b)))
        cal=LogisticRegression(C=1.,max_iter=500,random_state=42).fit(margins.reshape(-1,1),y)
    names=R.BASES if legacy else CORE
    models=R.Parallel(n_jobs=workers,prefer='threads')(R.delayed(R.fit_model)(name,x,yfit,p,smoke) for name in names)
    return rep,dict(zip(names,models)),cal

def predict_core(f,data,workers):
    rep,models,cal=f; x=rep.transform(data)
    return dict(zip(models,R.Parallel(n_jobs=workers,prefer='threads')(R.delayed(R.probability)(m,x,cal if name=='SVM' else None) for name,m in models.items())))

def matrix(scores,branch): return np.column_stack([branch[:,0] if n=='LR' else branch[:,1] if n=='SVM' else scores[n] for n in R.BASES])
def previous_matrix(scores,branch): return np.column_stack([branch[:,0] if n=='LR' else scores[n] for n in R.BASES])
def legacy_matrix(scores): return np.column_stack([scores[n] for n in R.BASES])
def fit_meta(x,y,policy,smoke,depth=5):
    m=meta_model(smoke,depth); kw={'sample_weight':compute_sample_weight('balanced',y)} if policy=='weights' else {}; return m.fit(x,y,**kw)

def text_only_groups(raw,threshold):
    # Build overlap groups on ALL texts before any label-dependent filtering.
    # This prevents target labels from affecting the graph or source membership.
    d=raw.copy(); d['norm']=d.text.map(R.norm)
    shadow=d.copy(); shadow['y']=0
    grouped,audit=R.group_data(shadow,threshold)
    conflicts=d.groupby(['source','norm']).y.transform('nunique')>1
    clean=d.loc[~conflicts].drop_duplicates(['source','norm'])[['source','norm','y']]
    grouped=grouped.drop(columns='y').merge(clean,on=['source','norm'],how='inner',sort=False,validate='one_to_one').reset_index(drop=True)
    audit.update(within_source_conflicting_rows_removed=int(conflicts.sum()),grouping_uses_labels=False,grouping_before_label_filter=True,retained_rows=len(grouped),retained_groups=int(grouped.group.nunique()),retained_mixed_label_groups=int((grouped.groupby('group').y.nunique()>1).sum()))
    return grouped,audit

class Memory:
    def __enter__(self):
        self.peak=None; self.base=None
        if R.psutil is None: return self
        self.proc=R.psutil.Process(); self.stop=threading.Event(); self.base=self.peak=self.measure()
        def sample():
            while not self.stop.wait(.1): self.peak=max(self.peak,self.measure())
        self.thread=threading.Thread(target=sample,daemon=True); self.thread.start(); return self
    def measure(self):
        n=0
        for p in [self.proc]+self.proc.children(recursive=True):
            try: n+=p.memory_info().rss
            except (R.psutil.NoSuchProcess,R.psutil.AccessDenied): pass
        return n/1024**2
    def __exit__(self,*a):
        if self.peak is not None: self.stop.set(); self.thread.join(); self.peak=max(self.peak,self.measure())

class Run:
    def __init__(self,args):
        self.smoke=args.smoke; self.workers=min(args.workers,os.cpu_count() or 1)
        self.cfg=json.loads((ROOT/'config/protocol.json').read_text(encoding='utf-8'))
        if self.smoke: self.cfg.update(outer_folds=3,stack_folds=3,training_workers=[1,2],training_repeats=1,inference_repeats=1,single_message_samples=4,bootstrap_repeats=20,group_permutation_repeats=100)
        self.out=ROOT/('smoke_results' if self.smoke else 'results'); self.ck=ROOT/('smoke_checkpoints' if self.smoke else 'checkpoints'); self.out.mkdir(exist_ok=True); self.ck.mkdir(exist_ok=True); R.atomic(self.out/'status.json',{'status':'RUNNING'})
        self.files=[ROOT/'data'/x for x in ('ExAIS_SMS_SPAM_DATA.csv','spam.csv')]; expected=json.loads((ROOT/'config/data_sha256.json').read_text(encoding='utf-8'));
        for f in self.files:
            if R.digest(f)!=expected[f.name]: raise ValueError('Data checksum mismatch: '+str(f))
        import importlib.metadata as im
        versions={x:im.version(x) for x in ('numpy','pandas','scipy','scikit-learn','imbalanced-learn','spacy','networkx','nltk','joblib','matplotlib','threadpoolctl')}; versions['python']=sys.version; versions['psutil']=im.version('psutil') if R.psutil else None
        versions['spacy_model']=None if self.smoke else R.spacy.load('en_core_web_sm',disable=['parser','ner']).meta['version']
        sig={'config':self.cfg,'files':{f.name:R.digest(f) for f in self.files},'source':{f.name:R.digest(f) for f in sorted((ROOT/'src').glob('*.py'))},'versions':versions,'workers':self.workers,'fresh':args.fresh,'platform':platform.platform(),'processor':platform.processor(),'logical_cores':os.cpu_count(),'physical_cores':R.psutil.cpu_count(logical=False) if R.psutil else None,'memory_bytes':R.psutil.virtual_memory().total if R.psutil else None,'smoke':self.smoke}
        cache=ROOT/'reuse'/'previous_numeric_blocks.zip'; provenance=ROOT/'reuse'/'provenance.json'
        sig['optional_cache_sha256']=R.digest(cache) if cache.exists() and not self.smoke and not args.fresh else None
        sig['optional_cache_provenance_sha256']=R.digest(provenance) if provenance.exists() and sig['optional_cache_sha256'] else None
        stamp=self.ck/'signature.json'
        if stamp.exists() and json.loads(stamp.read_text(encoding='utf-8'))!=sig: raise RuntimeError('Checkpoint signature changed. Extract a fresh copy; do not mix environments.')
        R.atomic(stamp,sig); R.atomic(self.out/'run_info.json',{'signature':sig,'scope':'Retrospective evaluation of a fixed architecture selected after exploratory analyses on these corpora; not a new untouched test. Outer group CV with nested branch tuning and five-fold OOF stacking; no selection on the outer folds in this run.','metrics':'Spam-class F1; AUPRC is average precision. Sparse SVM scores are sigmoid-transformed margins, not calibrated probabilities; fixed branch C=1, primal solver, no class weighting. Separate tuned SVM baseline remains.','smoke':'Software check only, reduced models and no POS' if self.smoke else False})
        self.reuse=None; self.reuse_log=[]; self.setup_reuse(sig,args.fresh)
        R.atomic(self.out/'reuse_status.json',{'enabled':self.reuse is not None,'cache_sha256':sig['optional_cache_sha256'],'provenance_sha256':sig['optional_cache_provenance_sha256'],'old_timing_reused':False})
        self.done={}; self.manifest=[]; self.rows=[]; self.pred=[]; self.tuning=[]; self.oo=[]; self.test_scores=[]; self.geometry=[]; self.diagnostic=[]; self.times=[]; self.equiv=[]
    def setup_reuse(self,sig,fresh):
        # Optional numerical cache from the completed previous experiment, never old timings or models.
        if self.smoke or fresh: return
        import zipfile
        p=ROOT/'reuse'/'previous_numeric_blocks.zip'
        if not p.exists(): return
        try:
            expected=json.loads((ROOT/'reuse'/'provenance.json').read_text(encoding='utf-8'))
            if R.digest(p)!=expected['archive_sha256']: raise ValueError('cache archive checksum')
            old=expected['signature']
            for k in ('config','files','versions','workers','platform','processor','logical_cores','physical_cores','memory_bytes','smoke'):
                if sig[k]!=old[k]: raise ValueError('environment/config differs: '+k)
            for k in ('r3.py','raw_features.py','pilot_reference.py'):
                if sig['source'][k]!=old['source'][k]: raise ValueError('unchanged core hash differs: '+k)
            z=zipfile.ZipFile(p); assert z.testzip() is None
            self.reuse_bindings=expected['ordered_split_bindings']; assert len(self.reuse_bindings)==418
            self.reuse_cross_manifest=expected['cross_manifest_sha256']
            self.reuse=z; self.reuse_manifest=expected['blocks']; print('[REUSE] Verified previous numerical blocks; benchmark always fresh.',flush=True)
        except Exception as e:
            print('[REUSE DISABLED]',e,'; full standalone execution will be used.',flush=True)
    def old_block(self,name):
        if self.reuse is None or name not in self.reuse_manifest: return None
        raw=self.reuse.read(name+'.json')
        if hashlib.sha256(raw).hexdigest()!=self.reuse_manifest[name]: raise RuntimeError('Cached block checksum mismatch: '+name)
        return json.loads(raw)
    def split_binding(self,tr,te,blend_te=None):
        def rows(ix):
            return np.column_stack([self.ids[ix],self.g[ix],self.y[ix]]).astype(int).tolist()
        return hashlib.sha256(json.dumps([rows(tr),rows(te),None if blend_te is None else rows(blend_te)],separators=(',',':')).encode()).hexdigest()
    def task(self,name,fn,binding=None):
        p=self.ck/(name+'.json')
        if p.exists(): print('[RESUME]',name,flush=True); obj=json.loads(p.read_text(encoding='utf-8'))
        else:
            obj=None if name.startswith('benchmark_') else self.old_block(name)
            if obj is not None:
                expected_binding=self.reuse_bindings.get(name)
                if not name.startswith('audit_') and (binding is None or binding!=expected_binding):
                    raise RuntimeError('Previous cache split identity mismatch: '+name+'; use RUN_FRESH.bat in a new directory.')
                obj['previous_task_seconds']=obj.pop('task_seconds',None); obj['task_seconds']=0.; obj['reused_previous']=True; print('[REUSE]',name,flush=True)
            else:
                print('[START]',name,flush=True); t=time.perf_counter(); obj=fn(); obj['task_seconds']=time.perf_counter()-t; print('[DONE]',name,round(obj['task_seconds'],2),'s',flush=True)
            R.atomic(p,obj)
        self.done[name]=obj
        if obj.get('reused_previous'): self.reuse_log.append({'block':name,'origin':'verified previous numerical experiment','previous_task_seconds':obj.get('previous_task_seconds')})
        return obj
    def raw_cache(self,key,d):
        p=self.ck/(key+'.joblib')
        if p.exists(): return R.joblib.load(p)
        print('[START] deterministic raw extraction:',key,flush=True); v=R.raw_compute(d.text.tolist(),True,min(self.workers,4),self.smoke); tmp=p.with_suffix('.tmp'); R.joblib.dump(v,tmp,compress=3); os.replace(tmp,p); return v
    def bind(self,d,data,scope):
        if self.reuse is not None and scope=='Cross-source':
            rows=d[['id','group','source','y','text_sha256']].values.tolist()
            assert hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest()==self.reuse_cross_manifest, 'Cross-source identity mismatch; use a fresh copy with RUN_FRESH.bat'
        self.d=d; self.raw=data; self.y=d.y.to_numpy(); self.g=d.group.to_numpy(); self.text=d.text.tolist(); self.source=d.source.to_numpy(); self.ids=d.id.to_numpy(); self.scope=scope
    def check(self,tr,te): R.split_check(tr,te,self.g); assert len(np.unique(self.y[tr]))==len(np.unique(self.y[te]))==2
    def branch_block(self,tr,te):
        self.check(tr,te); key=hashlib.sha256(np.asarray(tr,dtype='<i8').tobytes()+b'|'+np.asarray(te,dtype='<i8').tobytes()).hexdigest()[:24]
        p=self.ck/(self.scope+'_branch_'+key+'.json')
        if p.exists(): z=json.loads(p.read_text(encoding='utf-8'))
        else:
            t=time.perf_counter(); train=subset(self.text,tr); test=subset(self.text,te); old=self.old_block(self.scope+'_branch_'+key)
            if old is not None:
                assert old['train']==tr.tolist() and old['test']==te.tolist()
                v=vectorizer(); x=v.fit_transform(train).tocsr(); zz=v.transform(test).tocsr(); svm=fit_fixed_svm(x,self.y[tr]); lr=np.asarray(old['scores']); pp=np.column_stack([lr,scipy.special.expit(svm.decision_function(zz))]); params=dict(old['parameters']); assert x.shape[1]==params['dimension'] and x.nnz==params['training_nnz'] and len(lr)==len(te) and np.isfinite(lr).all(); params.update(svm_C=1.,svm_class_weight=None,svm_dual=False,svm_iterations=int(svm.n_iter_)); reused=True
            else:
                f=fit_branch(train,self.y[tr],self.g[tr],self.cfg,self.smoke,pair=True); pp=pair_predict(f,test); params=f[2]; reused=False
            z={'train':tr.tolist(),'test':te.tolist(),'scores':pp.tolist(),'parameters':params,'fit_predict_seconds':time.perf_counter()-t,'reused_lr':reused}; R.atomic(p,z)
        if z.get('reused_lr'): self.reuse_log.append({'block':self.scope+'_branch_'+key,'origin':'previous LR score; new SVM fit','previous_task_seconds':None})
        assert z['train']==tr.tolist() and z['test']==te.tolist(); a=np.asarray(z['scores']); assert a.shape==(len(te),2) and np.isfinite(a).all(); return a,z
    def add_manifest(self,split,tr,te):
        self.check(tr,te)
        self.manifest.extend({'scope':self.scope,'split':split,'role':role,'id':int(self.ids[i]),'group':int(self.g[i]),'source':str(self.source[i]),'y':int(self.y[i])} for role,ix in [('train',tr),('test',te)] for i in ix)
    def evaluate(self,split,tr,te,v='both',p='smote',dim=500,k=5,depth=5,primary=False,label=None):
        self.check(tr,te); y=self.y; g=self.g; label=label or variant_label(v,p); n=len(tr); oof=np.full((n,7),np.nan); legacy=np.full_like(oof,np.nan); previous=np.full_like(oof,np.nan); seen=np.zeros(n,int); tun=[]; blend=None; t0=time.perf_counter()
        for j,(a,b) in enumerate(R.folds(y[tr],g[tr],self.cfg['stack_folds'])):
            at,bt=tr[a],tr[b]; seen[b]+=1
            if primary or (v,p,dim,k,depth)==('both','smote',500,5,5) and ('calibration' in split or split=='sensitivity'): self.add_manifest(split+f'_stack_{j:02d}',at,bt)
            branch,info=self.branch_block(at,bt)
            # Save each fitting block so a shutdown does not lose an entire outer fold.
            def inner():
                f=fit_core(R.take(self.raw,at),y[at],g[at],v,p,self.workers,self.smoke,dim,k,primary); scores=predict_core(f,R.take(self.raw,bt),self.workers); obj={'scores':{n:s.tolist() for n,s in scores.items()}}
                if primary and j==0: obj['blend_test']={n:s.tolist() for n,s in predict_core(f,R.take(self.raw,te),self.workers).items()}
                return obj
            z=self.task(split+'_'+v+'_'+p+f'_d{dim}_k{k}_oof{j}',inner,self.split_binding(at,bt,te if primary and j==0 else None)); scores={n:np.asarray(s) for n,s in z['scores'].items()}; oof[b]=matrix(scores,branch)
            if primary:
                legacy[b]=legacy_matrix(scores); previous[b]=previous_matrix(scores,branch)
                if j==0:
                    branch_te,_=self.branch_block(at,te); blend=fit_meta(oof[b],y[bt],p,self.smoke,depth).predict_proba(matrix({n:np.asarray(s) for n,s in z['blend_test'].items()},branch_te))[:,1]
            tun.append({'split':split,'stage':f'OOF {j+1}',**{k:v for k,v in info['parameters'].items() if k!='grid'},'grid_json':json.dumps(info['parameters']['grid'])})
        assert np.all(seen==1) and np.isfinite(oof).all()
        branch,info=self.branch_block(tr,te)
        def full():
            f=fit_core(R.take(self.raw,tr),y[tr],g[tr],v,p,self.workers,self.smoke,dim,k,primary); scores=predict_core(f,R.take(self.raw,te),self.workers); rep=f[0]; x=rep.transform(R.take(self.raw,te)); obj={'scores':{n:s.tolist() for n,s in scores.items()},'compact_dimension':x.shape[1]}
            if primary:
                obj['diagnostic']=R.diag(rep,self.raw[1][te],y[te],self.ids[te]); obj['geometry']=[R.smote_geometry(R.take(self.raw,tr),y[tr],g[tr],vv) for vv in ('both','network')]
            return obj
        z=self.task(split+'_'+v+'_'+p+f'_d{dim}_k{k}_full',full,self.split_binding(tr,te)); scores={n:np.asarray(s) for n,s in z['scores'].items()}; test=matrix(scores,branch); pred=fit_meta(oof,y[tr],p,self.smoke,depth).predict_proba(test)[:,1]
        out={'predictions':{label:pred.tolist()},'compact_dimension':z['compact_dimension'],'branch_dimension':info['parameters']['dimension'],'tuning':tun+[{'split':split,'stage':'Full training',**{k:v for k,v in info['parameters'].items() if k!='grid'},'grid_json':json.dumps(info['parameters']['grid'])}]}
        if primary:
            out['predictions'].update({CONVENTIONAL:fit_meta(legacy,y[tr],p,self.smoke,depth).predict_proba(legacy_matrix(scores))[:,1].tolist(),PREVIOUS:fit_meta(previous,y[tr],p,self.smoke,depth).predict_proba(previous_matrix(scores,branch))[:,1].tolist(),WORDCHAR:branch[:,0].tolist(),FIXED_SVM:branch[:,1].tolist(),**{BASE_LABELS[n]:s.tolist() for n,s in scores.items()},'Soft voting':test.mean(axis=1).tolist(),'Hard voting':(test>=.5).mean(axis=1).tolist(),'Blending':blend.tolist()}); out['oof']=oof.tolist(); out['legacy_oof']=legacy.tolist(); out['previous_oof']=previous.tolist(); out['previous_test']=previous_matrix(scores,branch).tolist(); out['test_matrix']=test.tolist(); out['diagnostic']=z['diagnostic']; out['geometry']=z['geometry']
        return out
    def collect(self,split,tr,te,obj,role='outer',thresholds=None):
        for name,pp in obj['predictions'].items():
            p=np.asarray(pp); threshold=.5 if thresholds is None else thresholds[name]; y=self.y[te]; assert len(p)==len(te) and np.isfinite(p).all()
            row={'scope':self.scope,'role':role,'split':split,'method':name,'n_train':len(tr),'n_test':len(te),**R.metrics(y,p,threshold)}
            if 'compact_dimension' in obj and (name in NAMES.values() or name in ('Class weighting (compact branch)','No balancing (compact branch)','Reference settings','300 word features','750 word features','SMOTE k = 3','Meta-learner depth = 3')): row.update(compact_dimension=obj['compact_dimension'],branch_dimension=obj['branch_dimension'])
            self.rows.append(row); self.pred.extend({'scope':self.scope,'role':role,'split':split,'method':name,'id':int(i),'group':int(g),'source':str(s),'y':int(a),'score':float(b),'pred':int(b>=threshold),'threshold':threshold} for i,g,s,a,b in zip(self.ids[te],self.g[te],self.source[te],y,p))
        if 'oof' in obj:
            self.oo.extend({'scope':self.scope,'split':split,'id':int(i),'group':int(g),'y':int(y),**{('Word–character LR' if n=='LR' else 'Word–character SVM (fixed)' if n=='SVM' else n):float(v) for n,v in zip(R.BASES,rr)},'Conventional LR':float(ll[R.BASES.index('LR')]),'Compact SVM':float(ll[R.BASES.index('SVM')])} for i,g,y,rr,ll in zip(self.ids[tr],self.g[tr],self.y[tr],obj['oof'],obj['legacy_oof']))
            self.test_scores.extend({'scope':self.scope,'split':split,'id':int(i),'group':int(g),'y':int(y),**{('Word–character LR' if n=='LR' else 'Word–character SVM (fixed)' if n=='SVM' else n):float(v) for n,v in zip(R.BASES,rr)}} for i,g,y,rr in zip(self.ids[te],self.g[te],self.y[te],obj['test_matrix'])); self.tuning.extend({'scope':self.scope,**x} for x in obj['tuning']); self.diagnostic.extend({'scope':self.scope,'split':split,**x} for x in obj['diagnostic']); self.geometry.extend({'scope':self.scope,'split':split,**x} for x in obj['geometry'])
    def baseline(self,split,tr,te,kind,mode):
        def fn():
            f=fit_branch(subset(self.text,tr),self.y[tr],self.g[tr],self.cfg,self.smoke,kind,mode); return {'predictions':{f'{"Word–character" if mode=="word_char" else "Word"} {kind}':branch_predict(f,subset(self.text,te)).tolist()},'parameters':f[2]}
        return self.task(split+'_'+kind+'_'+mode,fn,self.split_binding(tr,te))
    def prior(self,split,tr,te):
        def fn():
            out={}
            for v,n,p in [('tfidf','Word TF-IDF RF','none'),('lex_graph','Word TF-IDF + network RF','none'),('tfidf','Word TF-IDF RF + SVM voting','smote')]:
                rep=R.Representation(v); x=rep.fit_transform(R.take(self.raw,tr),self.y[tr],self.g[tr]); x,yfit=R.resample(x,self.y[tr],p,5); z=rep.transform(R.take(self.raw,te)); rf=R.fit_model('RF',x,yfit,p,self.smoke); pp=rf.predict_proba(z)[:,1]
                if 'voting' in n:
                    # Calibrated SVM score from group-local fitting; same comparator as the main pipeline.
                    yy=self.y[tr]; gg=self.g[tr]; margins=np.empty(len(tr))
                    for a,b in R.folds(yy,gg,3):
                        r=R.Representation(v); xa=r.fit_transform(R.take(self.raw,tr[a]),yy[a],gg[a]); xa,ya=R.resample(xa,yy[a],p,5); svm=R.fit_model('SVM',xa,ya,p,self.smoke); margins[b]=svm.decision_function(r.transform(R.take(self.raw,tr[b])))
                    cal=LogisticRegression(C=1.,max_iter=500,random_state=42).fit(margins.reshape(-1,1),yy); svm=R.fit_model('SVM',x,yfit,p,self.smoke); pp=(pp+R.probability(svm,z,cal))/2
                out[n]=pp.tolist()
            return {'predictions':out}
        return self.task(split+'_prior_proxies',fn,self.split_binding(tr,te))
    def dump(self):
        for n,rows in [('metrics',self.rows),('predictions',self.pred),('split_manifest',self.manifest),('branch_tuning',self.tuning),('meta_training_OOF',self.oo),('meta_test_scores',self.test_scores),('mcdm_diagnostic',self.diagnostic),('smote_geometry',self.geometry),('timing',self.times),('parallel_equivalence',self.equiv)]: pd.DataFrame(rows).to_csv(self.out/(n+'.csv'),index=False,encoding='utf-8')
    def thresholds(self,split,tr,te):
        a,b=R.folds(self.y[tr],self.g[tr],4,901+int(split.split('_')[-1]))[0]; at,bt=tr[a],tr[b]; self.add_manifest(split+'_calibration',at,bt)
        self.add_manifest(split+'_threshold_test',at,te)
        # Both sets are predicted by the SAME fitted model. Neither is used to fit it.
        both=np.concatenate([bt,te]); z=self.evaluate(split+'_calibration',at,both,label=PROPOSED); scores=np.asarray(z['predictions'][PROPOSED]); v=scores[:len(bt)]; pp=scores[len(bt):]; y=self.y[bt]; candidates=np.r_[0.,np.unique(v),np.nextafter(float(v.max()),np.inf)]; thresholds={'Default threshold':.5}
        for target in self.cfg['threshold_fpr_targets']: thresholds[f'Target FPR {target:.0%}']=R.threshold_for(y,v,target)
        for cost in self.cfg['false_positive_costs']:
            def loss(t): return cost*int(np.sum((v>=t)&(y==0)))+int(np.sum((v<t)&(y==1)))
            thresholds[f'False-positive cost {cost}:1']=float(min(candidates,key=lambda t:(loss(t),-t)))
        self.collect(split,at,te,{'predictions':{n:pp for n in thresholds}},'threshold',thresholds)
        return [{'split':split,'policy':n,'n_fit':len(at),'n_calibration':len(bt),'n_test':len(te),'threshold':t,**R.metrics(y,v,t)} for n,t in thresholds.items()]
    def benchmark_fit(self,tr,te,w,rep):
        # No prediction cache or precomputed raw features in timed region. Tune branch inside every fit.
        train=subset(self.text,tr); test=subset(self.text,te); y=self.y[tr]; g=self.g[tr]
        R.raw_compute(train[:min(64,len(train))],False,w,self.smoke)
        with Memory() as mem:
            t0=time.perf_counter(); raw=R.raw_compute(train,False,w,self.smoke); t1=time.perf_counter(); oof=np.empty((len(tr),7))
            for a,b in R.folds(y,g,self.cfg['stack_folds']):
                core=fit_core(R.take(raw,a),y[a],g[a],'both','smote',w,self.smoke); br=fit_branch(subset(train,a),y[a],g[a],self.cfg,self.smoke,pair=True); oof[b]=matrix(predict_core(core,R.take(raw,b),w),pair_predict(br,subset(train,b)))
            meta=fit_meta(oof,y,'smote',self.smoke); core=fit_core(raw,y,g,'both','smote',w,self.smoke); br=fit_branch(train,y,g,self.cfg,self.smoke,pair=True); t2=time.perf_counter()
            r=R.raw_compute(test,False,w,self.smoke); t3=time.perf_counter(); pp=meta.predict_proba(matrix(predict_core(core,r,w),pair_predict(br,test)))[:,1]; t4=time.perf_counter()
        rows=[{'kind':'End-to-end training and testing','method':PROPOSED,'workers':w,'repeat':rep,'n_train':len(tr),'n_test':len(te),'raw_train_seconds':t1-t0,'train_seconds':t2-t1,'raw_test_seconds':t3-t2,'transform_predict_seconds':t4-t3,'total_seconds':t4-t0,'test_e2e_seconds':t4-t2,'throughput':len(te)/(t4-t2),'peak_rss_mib':mem.peak,'baseline_rss_mib':mem.base}]
        # Repeat inference on the fitted model, actual held-out messages; separate from training measurement.
        for rr in range(self.cfg['inference_repeats']):
            t=time.perf_counter(); r=R.raw_compute(test,False,w,self.smoke); q=meta.predict_proba(matrix(predict_core(core,r,w),pair_predict(br,test)))[:,1]; dt=time.perf_counter()-t; assert np.allclose(pp,q,atol=1e-10,rtol=0)
            rows.append({'kind':'Batch inference','method':PROPOSED,'workers':w,'repeat':rep,'inference_repeat':rr,'n_test':len(test),'test_e2e_seconds':dt,'throughput':len(test)/dt})
        if w==1:
            # Same single-thread operating mode for both methods, warm estimators and NLP.
            chosen=np.random.default_rng(42).choice(len(test),min(len(test),self.cfg['single_message_samples']),replace=False)
            def one(s): return meta.predict_proba(matrix(predict_core(core,R.raw_compute([s],False,1,self.smoke),1),pair_predict(br,[s])))[:,1]
            for method,fn in [(PROPOSED,one),(WORDCHAR,lambda s:branch_predict(br,[s]))]:
                fn(test[0]); lat=[]
                for i in chosen:
                    t=time.perf_counter(); fn(test[i]); lat.append((time.perf_counter()-t)*1000)
                rows.append({'kind':'Single-message latency','method':method,'workers':1,'repeat':rep,'n_test':len(lat),'p50_ms':float(np.percentile(lat,50)),'p95_ms':float(np.percentile(lat,95)),'p99_ms':float(np.percentile(lat,99)),'latency_samples_ms':lat})
            # Standalone LR end-to-end training/tuning and prediction, measured independently.
            with Memory() as mm:
                t=time.perf_counter(); standalone=fit_branch(train,y,g,self.cfg,self.smoke); t2s=time.perf_counter(); sp=branch_predict(standalone,test); t3s=time.perf_counter()
            rows.append({'kind':'End-to-end training and testing','method':WORDCHAR,'workers':1,'repeat':rep,'n_train':len(train),'n_test':len(test),'train_seconds':t2s-t,'test_e2e_seconds':t3s-t2s,'total_seconds':t3s-t,'throughput':len(test)/(t3s-t2s),'peak_rss_mib':mm.peak,'baseline_rss_mib':mm.base}); assert np.allclose(sp,branch_predict(br,test),atol=1e-10,rtol=0)
            # Standalone fixed SVM, measured with its own vectorizer (not sharing timed work with the ensemble).
            with Memory() as mm:
                t=time.perf_counter(); sv=vectorizer(); sx=sv.fit_transform(train).tocsr(); sm=fit_fixed_svm(sx,y); t2s=time.perf_counter(); qp=scipy.special.expit(sm.decision_function(sv.transform(test).tocsr())); t3s=time.perf_counter()
            rows.append({'kind':'End-to-end training and testing','method':FIXED_SVM,'workers':1,'repeat':rep,'n_train':len(train),'n_test':len(test),'train_seconds':t2s-t,'test_e2e_seconds':t3s-t2s,'total_seconds':t3s-t,'throughput':len(test)/(t3s-t2s),'peak_rss_mib':mm.peak,'baseline_rss_mib':mm.base}); assert np.allclose(qp,pair_predict(br,test)[:,1],atol=1e-10,rtol=0)
            def svm_one(s): return scipy.special.expit(sm.decision_function(sv.transform([s]).tocsr()))
            svm_one(test[0]); lat=[]
            for i in chosen:
                t=time.perf_counter(); svm_one(test[i]); lat.append((time.perf_counter()-t)*1000)
            rows.append({'kind':'Single-message latency','method':FIXED_SVM,'workers':1,'repeat':rep,'n_test':len(lat),'p50_ms':float(np.percentile(lat,50)),'p95_ms':float(np.percentile(lat,95)),'p99_ms':float(np.percentile(lat,99)),'latency_samples_ms':lat})
            # Historical architecture remeasured, not compared against noisy old wall-clock values.
            with Memory() as mm:
                t=time.perf_counter(); rr=R.raw_compute(train,False,1,self.smoke); f=R.stack_fit(rr,y,g,'both','smote',1,self.smoke,self.cfg['stack_folds']); t2s=time.perf_counter(); qq,_=R.stack_predict(f,R.raw_compute(test,False,1,self.smoke),1); t3s=time.perf_counter()
            rows.append({'kind':'End-to-end training and testing','method':CONVENTIONAL,'workers':1,'repeat':rep,'n_train':len(train),'n_test':len(test),'train_seconds':t2s-t,'test_e2e_seconds':t3s-t2s,'total_seconds':t3s-t,'throughput':len(test)/(t3s-t2s),'peak_rss_mib':mm.peak,'baseline_rss_mib':mm.base})
            def legacy_one(s): return R.stack_predict(f,R.raw_compute([s],False,1,self.smoke),1)[0]
            legacy_one(test[0]); lat=[]
            for i in chosen:
                t=time.perf_counter(); legacy_one(test[i]); lat.append((time.perf_counter()-t)*1000)
            rows.append({'kind':'Single-message latency','method':CONVENTIONAL,'workers':1,'repeat':rep,'n_test':len(lat),'p50_ms':float(np.percentile(lat,50)),'p95_ms':float(np.percentile(lat,95)),'p99_ms':float(np.percentile(lat,99)),'latency_samples_ms':lat})
            for method,fn,ref in [(WORDCHAR,lambda:branch_predict(standalone,test),sp),(CONVENTIONAL,lambda:R.stack_predict(f,R.raw_compute(test,False,1,self.smoke),1)[0],qq),(FIXED_SVM,lambda:scipy.special.expit(sm.decision_function(sv.transform(test).tocsr())),qp)]:
                for rr in range(self.cfg['inference_repeats']):
                    t=time.perf_counter(); q=fn(); dt=time.perf_counter()-t
                    assert np.allclose(q,ref,atol=1e-10,rtol=0)
                    rows.append({'kind':'Batch inference','method':method,'workers':1,'repeat':rep,'inference_repeat':rr,'n_test':len(test),'test_e2e_seconds':dt,'throughput':len(test)/dt})
        return {'timings':rows,'scores':pp.tolist()}
    def run(self):
        estimators={n:R.model(n,smoke=self.smoke).get_params(deep=True) for n in R.BASES}; estimators['Meta random forest']=meta_model(self.smoke).get_params(deep=True); estimators['Word–character LR']=LogisticRegression(max_iter=1000,random_state=42).get_params(deep=True); estimators['Word TF-IDF']=vectorizer('word').get_params(deep=False); estimators['Compact TF-IDF']=TfidfVectorizer(max_features=500,min_df=2,max_df=.8,ngram_range=(1,1),norm='l2',smooth_idf=True,sublinear_tf=False).get_params(deep=False); estimators['Character TF-IDF']=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=2,sublinear_tf=True).get_params(deep=False); estimators['SMOTE']=R.SMOTE(random_state=42,k_neighbors=5).get_params(deep=True); estimators['Fixed sparse SVM']=fixed_svm().get_params(deep=True); estimators['Branch grid']={'C':self.cfg['branch_C'],'class_weight':self.cfg['branch_class_weight']}; R.atomic(self.out/'effective_parameters.json',estimators)
        raw=pd.concat([R.load(self.files[0],'ExAIS'),R.load(self.files[1],'UCI')],ignore_index=True)
        if self.smoke: raw=raw.groupby(['source','y'],group_keys=False).sample(n=75,random_state=42).reset_index(drop=True)
        d,audit=R.group_data(raw,self.cfg['similarity_threshold']); d['text_sha256']=d.norm.map(lambda s:hashlib.sha256(s.encode()).hexdigest());
        if not self.smoke and (ROOT/'docs/previous_dataset_manifest.csv').exists(): pd.testing.assert_frame_equal(d[['id','group','source','y','text_sha256']].reset_index(drop=True),pd.read_csv(ROOT/'docs/previous_dataset_manifest.csv'),check_dtype=False)
        d[['id','group','source','y','text_sha256']].to_csv(self.out/'dataset_manifest.csv',index=False); R.atomic(self.out/'group_audit.json',audit)
        audit_rows=[self.task('audit_'+str(t).replace('.',''),lambda t=t:R.group_data(raw,t)[1]) for t in self.cfg['audit_thresholds']]; pd.DataFrame([audit,*audit_rows]).to_csv(self.out/'group_sensitivity.csv',index=False)
        self.bind(d,self.raw_cache('pooled_raw',d),'Pooled'); pooled=np.flatnonzero(~d.norm.duplicated().to_numpy()); R.atomic(self.out/'pooled_counts.json',{'n':len(pooled),'ham':int((self.y[pooled]==0).sum()),'spam':int((self.y[pooled]==1).sum())});
        if not self.smoke: assert len(pooled)==8886
        folds=[(pooled[a],pooled[b]) for a,b in R.folds(self.y[pooled],self.g[pooled],self.cfg['outer_folds'])]; cal=[]
        for i,(tr,te) in enumerate(folds):
            s=f'fold_{i:02d}'; self.add_manifest(s,tr,te)
            for v,p in VARIANTS:
                z=self.evaluate(s,tr,te,v,p,primary=(v,p)==('both','smote')); self.collect(s,tr,te,z)
            for kind,mode in [('LR','word'),('SVM','word'),('SVM','word_char')]: obj=self.baseline(s,tr,te,kind,mode); self.collect(s,tr,te,obj); self.tuning.append({'scope':self.scope,'split':s,'stage':f'{kind} {mode} baseline',**{k:v for k,v in obj['parameters'].items() if k!='grid'},'grid_json':json.dumps(obj['parameters']['grid'])})
            self.collect(s,tr,te,self.prior(s,tr,te)); cal.extend(self.thresholds(s,tr,te)); self.dump()
        pd.DataFrame(cal).to_csv(self.out/'threshold_calibration.csv',index=False)
        if self.reuse is not None:
            old=self.old_block('previous_primary_predictions'); a=pd.DataFrame(old).sort_values('id'); b=pd.DataFrame([p for p in self.pred if p['role']=='outer' and p['method']==PREVIOUS]).sort_values('id'); assert np.array_equal(a[['id','group','y','split']].to_numpy(),b[['id','group','y','split']].to_numpy()); delta=float(np.max(np.abs(a.score.to_numpy()-b.score.to_numpy()))); assert delta<=1e-10, 'Prior architecture replay mismatch'; 
            chosen=pd.DataFrame(self.old_block('selected_exploratory_predictions')).sort_values('id'); new=pd.DataFrame([p for p in self.pred if p['role']=='outer' and p['method']==PROPOSED]).sort_values('id'); assert np.array_equal(chosen[['id','group','y','split']].to_numpy(),new[['id','group','y','split']].to_numpy()); delta_new=float(np.max(np.abs(chosen.score.to_numpy()-new.score.to_numpy()))); assert delta_new<=1e-8,'Selected pilot replay mismatch; inspect inputs or run fresh.'
            R.atomic(self.out/'previous_replay.json',{'previous_architecture_max_abs_delta':delta,'selected_exploratory_max_abs_delta':delta_new,'n':len(a),'note':'Reproduction on previously examined data, not independent confirmation.'})
        # Sensitivity on a training-only partition; no outer labels used for configuration changes.
        tr0,_=folds[0]; a,b=R.folds(self.y[tr0],self.g[tr0],4,901)[0]; tr,te=tr0[a],tr0[b]; self.add_manifest('sensitivity',tr,te)
        for label,dim,k,depth in [('Reference settings',500,5,5),('300 word features',300,5,5),('750 word features',750,5,5),('SMOTE k = 3',500,3,5),('Meta-learner depth = 3',500,5,3)]:
            z=self.evaluate('sensitivity',tr,te,dim=dim,k=k,depth=depth,label=label); self.collect('sensitivity',tr,te,z,'sensitivity')
        # Benchmark all supported requested worker counts, randomized order per repeat.
        tr,te=folds[0]; ws=[w for w in self.cfg['training_workers'] if w<=(os.cpu_count() or 1)];
        for rep in range(self.cfg['training_repeats']):
            order=list(ws); np.random.default_rng(1200+rep).shuffle(order); z={}
            for w in order: z[w]=self.task(f'benchmark_{rep:02d}_{w:02d}',lambda w=w,rep=rep:self.benchmark_fit(tr,te,w,rep)); self.times.extend(z[w]['timings']); self.dump()
            ref=np.array(z[1]['scores']); scientific=np.array([p['score'] for p in self.pred if p['scope']=='Pooled' and p['role']=='outer' and p['split']=='fold_00' and p['method']==PROPOSED]); assert np.allclose(ref,scientific,atol=1e-10,rtol=0), 'Benchmark differs from primary prediction'
            for w in ws:
                p=np.asarray(z[w]['scores']); self.equiv.append({'repeat':rep,'workers':w,'max_abs_delta':float(np.max(abs(ref-p))),'different_labels':int(np.sum((ref>=.5)!=(p>=.5)))})
        # Independent source cleaning, text-only grouping, removal of overlapping target groups.
        cross,ca=text_only_groups(raw,self.cfg['similarity_threshold']); cross['text_sha256']=cross.norm.map(lambda s:hashlib.sha256(s.encode()).hexdigest()); cross[['id','group','source','y','text_sha256']].to_csv(self.out/'cross_source_manifest.csv',index=False); R.atomic(self.out/'cross_source_audit.json',ca); self.bind(cross,self.raw_cache('cross_raw',cross),'Cross-source'); counts=[]
        for src,dst in [('ExAIS','UCI'),('UCI','ExAIS')]:
            tr=np.flatnonzero(self.source==src); target=np.flatnonzero(self.source==dst); te=target[~np.isin(self.g[target],self.g[tr])]; s=f'{src}_to_{dst}'; self.add_manifest(s,tr,te); counts.append({'direction':s,'n_train':len(tr),'target_before_overlap_exclusion':len(target),'n_test':len(te),'excluded':len(target)-len(te)}); z=self.evaluate(s,tr,te,primary=True); self.collect(s,tr,te,z,'cross_source'); self.collect(s,tr,te,self.baseline(s,tr,te,'SVM','word_char'),'cross_source')
        pd.DataFrame(counts).to_csv(self.out/'cross_source_counts.csv',index=False); self.dump()
        pd.DataFrame(self.reuse_log,columns=['block','origin','previous_task_seconds']).drop_duplicates().to_csv(self.out/'reuse_provenance.csv',index=False)
        from report import generate
        generate(self.out,self.cfg,self.smoke)
        R.atomic(self.out/'status.json',{'status':'SMOKE_COMPLETE' if self.smoke else 'COMPLETE','outer_folds':len(folds),'pooled_n':len(pooled),'workers_measured':ws,'tasks_completed':len(self.done),'reused_compact_or_baseline_blocks':sum(bool(z.get('reused_previous')) for z in self.done.values()),'note':'Architecture fixed; no automatic model selection.'}); print('COMPLETE',flush=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--smoke',action='store_true'); ap.add_argument('--fresh',action='store_true',help='Ignore optional previous numeric cache'); ap.add_argument('--workers',type=int,default=4); args=ap.parse_args(); assert args.workers>=1
    with threadpool_limits(limits=1):
        run=Run(args)
        try: run.run()
        except BaseException:
            import traceback
            (run.out/'last_error.txt').write_text(traceback.format_exc(),encoding='utf-8'); R.atomic(run.out/'status.json',{'status':'PARTIAL','completed_tasks':len(run.done)}); run.dump(); raise
if __name__=='__main__': main()
