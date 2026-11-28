"""Restartable analysis driver; subprocess waiting is part of the job, not a monitoring service."""
import json,os,subprocess,sys,time,hashlib,traceback
from pathlib import Path
import psutil
from context_common import BASE,PARENT,OUT,CFG,now,sha,write_json,progress
S=None
def save():write_json(OUT/'run_state.json',S)
def wait_existing(script):
    expected=str((BASE/script).resolve()).lower()
    for p in psutil.process_iter(['cmdline']):
        try:
            if p.pid!=os.getpid() and expected in ' '.join(p.info['cmdline'] or []).lower():p.wait(timeout=3600)
        except psutil.NoSuchProcess:pass
def command(script,name):
    t=time.perf_counter()
    with (OUT/'logs'/f'{name}.stdout.log').open('w',encoding='utf-8') as o,(OUT/'logs'/f'{name}.stderr.log').open('w',encoding='utf-8') as e:
        p=subprocess.Popen([sys.executable,'-X','utf8','-u',str(BASE/script)],cwd=BASE,stdout=o,stderr=e,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0,env={**os.environ,'OPENBLAS_NUM_THREADS':str(CFG['threads']),'OMP_NUM_THREADS':str(CFG['threads'])});S['child_pid']=p.pid;save();code=p.wait(timeout=12*3600)
    S['child_pid']=None
    if code:raise RuntimeError(name+' failed; see '+str(OUT/'logs'/f'{name}.stderr.log'))
    return round(time.perf_counter()-t,2)
def main():
    global S
    sig=hashlib.sha256(''.join(sha(p) for p in sorted(BASE.glob('*.py'))+[BASE/'config.json',BASE/'研究问题与分析修订.txt']).encode()).hexdigest();path=OUT/'run_state.json';S=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'stages':{}}
    if S.get('signature') and S['signature']!=sig:raise RuntimeError('Source/config changed; preserve earlier analysis before reusing output')
    S.update(status='running',signature=sig,pid=os.getpid(),child_pid=None,started_at=now(),failed=[]);save()
    write_json(OUT/'audit/source_provenance.json',{'time':now(),'signature':sig,'config':CFG,'sources':{p.name:sha(p) for p in BASE.glob('*.py')},'inputs':{str(p):sha(p) for p in [PARENT/'outputs/data_expansion_v4/processed/brfss_multi_weather.parquet',PARENT/'outputs/upgrade_v3/processed/brfss_weather_windows.parquet']},'status':'Exploratory amendment; full families, support and null results retained'})
    jobs=[('normals','acquire_normals.py',OUT/'audit/normal_download_complete.json'),('prepare','prepare.py',OUT/'audit/prepare_complete.json'),('verify','verify.py',None),('models','models.py',OUT/'audit/models_complete.json'),('figures','figures.py',None),('summary','summarize.py',None)]
    for name,script,sentinel in jobs:
        S['stage']=name;save();wait_existing(script)
        if sentinel is not None and sentinel.exists():S['stages'][name]={'status':'completed','source':'existing_saved_output'};save();continue
        try:S['stages'][name]={'status':'completed','seconds':command(script,name),'finished_at':now()}
        except Exception as e:S['stages'][name]={'status':'failed','error':str(e)};S['failed'].append(name);save();raise
        save()
    S.update(status='completed',finished_at=now(),child_pid=None);save();progress('r3_context_completed',1,1)
if __name__=='__main__':
    try:main()
    except Exception as e:
        if S is not None:S.update(status='failed',error=str(e),finished_at=now());save()
        traceback.print_exc();raise
