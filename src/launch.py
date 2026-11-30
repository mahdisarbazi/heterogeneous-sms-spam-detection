"""One entrypoint for preflight, streaming logs and portable result archives."""
import argparse, importlib, json, os, subprocess, sys, time, traceback, zipfile
from datetime import datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def preflight(smoke):
    if sys.version_info < (3,11): raise RuntimeError('Python 3.11 or newer required; use the reference environment when possible.')
    check='import numpy,pandas,scipy,sklearn,imblearn,nltk,joblib,threadpoolctl,networkx,spacy,matplotlib'
    if not smoke: check+="; print('spaCy model:',spacy.load('en_core_web_sm',disable=['parser','ner']).meta['version'])"
    subprocess.run([sys.executable,'-c',check],check=True)
    for name in ('ExAIS_SMS_SPAM_DATA.csv','spam.csv'):
        if not (ROOT/'data'/name).is_file(): raise FileNotFoundError('Missing data/'+name+'; see data/README.md')
    if importlib.util.find_spec('psutil') is None: print('Optional psutil is absent: RAM measurements will be unavailable.',flush=True)

def main():
    lockpath=ROOT/'.execution.lock'
    with lockpath.open('a+b') as lock:
        if os.name=='nt':
            import msvcrt
            lock.seek(0,2)
            if lock.tell()==0: lock.write(b'0'); lock.flush()
            lock.seek(0)
            try: msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            except OSError: print('Another run is active in this directory.',file=sys.stderr); return 2
        else:
            import fcntl
            try: fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError: print('Another run is active in this directory.',file=sys.stderr); return 2
        return run_locked()

def run_locked():
    p=argparse.ArgumentParser(); p.add_argument('--smoke',action='store_true'); p.add_argument('--fresh',action='store_true'); p.add_argument('--workers',type=int,default=4); a=p.parse_args()
    if a.workers<1: p.error('--workers must be positive')
    os.chdir(ROOT); prefix='smoke_' if a.smoke else ''; out=ROOT/(prefix+'results'); logs=ROOT/(prefix+'logs'); ck=ROOT/(prefix+'checkpoints'); out.mkdir(exist_ok=True); logs.mkdir(exist_ok=True)
    basename='R3_FINAL_DUAL_SMOKE' if a.smoke else 'R3_FINAL_DUAL'
    previous=ROOT/(basename+'_RESULTS_RETURN.zip')
    if previous.exists(): os.replace(previous,ROOT/(basename+'_PREVIOUS_COMPLETE.zip'))
    (out/'launcher_status.json').write_text(json.dumps({'status':'RUNNING'}),encoding='utf-8'); (out/'status.json').write_text(json.dumps({'status':'RUNNING'}),encoding='utf-8')
    log=logs/('run_'+datetime.now().strftime('%Y%m%d_%H%M%S')+'.log'); start=time.perf_counter(); rc=1; proc=None; state='SMOKE_COMPLETE' if a.smoke else 'COMPLETE'
    try:
        # Dependency checks occur in the child process environment; do not install packages automatically.
        with log.open('w',encoding='utf-8') as f:
            cmd=[sys.executable,'-u',str(ROOT/'src/experiment.py'),'--workers',str(a.workers)]+(['--smoke'] if a.smoke else [])+(['--fresh'] if a.fresh else [])
            preflight(a.smoke)
            env={**os.environ,'PYTHONIOENCODING':'utf-8','PYTHONUNBUFFERED':'1'}
            proc=subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',env=env,bufsize=1)
            for line in proc.stdout: print(line,end='',flush=True); f.write(line); f.flush()
            rc=proc.wait()
        if rc==0:
            valid=json.loads((out/'status.json').read_text(encoding='utf-8'))['status']==state
            if not valid: raise RuntimeError('Completion marker missing or inconsistent')
            from draw_architecture import generate
            generate(out/'figures')
            # Validate matched output files before packaging a completed run.
            (out/'launcher_status.json').write_text(json.dumps({'status':state,'exit_code':0}),encoding='utf-8')
            subprocess.run([sys.executable,str(ROOT/'tests/check_outputs.py'),'--results',str(out)]+(['--smoke'] if a.smoke else []),check=True)
    except BaseException:
        rc=1
        if proc and proc.poll() is None: proc.terminate(); proc.wait()
        with log.open('a',encoding='utf-8') as f: traceback.print_exc(file=f)
        traceback.print_exc()
    if rc!=0: (out/'status.json').write_text(json.dumps({'status':'PARTIAL'}),encoding='utf-8')
    (out/'launcher_status.json').write_text(json.dumps({'exit_code':rc,'status':state if rc==0 else 'PARTIAL','this_session_seconds':time.perf_counter()-start},indent=2),encoding='utf-8')
    basename='R3_FINAL_DUAL_SMOKE' if a.smoke else 'R3_FINAL_DUAL'; target=ROOT/(basename+('_RESULTS_RETURN.zip' if rc==0 else '_PARTIAL_RESULTS_RETURN.zip')); tmp=target.with_suffix('.tmp')
    with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        # Return results and source, not the raw messages or internal joblib caches.
        for folder in (out,logs,ROOT/'config',ROOT/'src',ROOT/'docs',ROOT/'tests'):
            if not folder.exists(): continue
            for f in sorted(folder.rglob('*')):
                if f.is_file() and '__pycache__' not in f.parts and f.suffix not in ('.tmp','.joblib','.pyc'): z.write(f,f.relative_to(ROOT))
        # Partial results may include numerical fit blocks; they are useful for diagnostic recovery, not public data.
        if rc!=0 and ck.exists():
            for f in sorted(ck.glob('*.json')): z.write(f,f.relative_to(ROOT))
        for name in ('reuse/provenance.json','README.md','README_FA.md','requirements-reference.txt','RUN_ALL.bat','data/README.md','REPRODUCIBILITY.md'):
            f=ROOT/name
            if f.exists(): z.write(f,name)
    os.replace(tmp,target); print('\nReturn file:',target,flush=True); return rc
if __name__=='__main__': sys.exit(main())
