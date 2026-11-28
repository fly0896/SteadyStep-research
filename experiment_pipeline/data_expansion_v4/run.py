"""Background preparation/statistical branch and a serial neural GPU branch."""
import json,os,sys,subprocess,time,traceback,hashlib
from pathlib import Path
from expand_common import BASE,PARENT,OUT,CFG,now,write_json,progress,sha
S=None
def save():write_json(OUT/'run_state.json',S)
def start(script,args,name):
    o=(OUT/'logs'/f'{name}.stdout.log').open('w',encoding='utf-8');e=(OUT/'logs'/f'{name}.stderr.log').open('w',encoding='utf-8')
    p=subprocess.Popen([sys.executable,'-X','utf8','-u',str(BASE/script),*args],cwd=BASE,stdout=o,stderr=e,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0,env={**os.environ,'OPENBLAS_NUM_THREADS':str(CFG['threads']),'OMP_NUM_THREADS':str(CFG['threads'])});o.close();e.close();return p
def command(script,args,name):
    t=time.perf_counter();p=start(script,args,name);S['child_pid']=p.pid;save()
    try:code=p.wait(timeout=24*3600)
    except subprocess.TimeoutExpired:
        import psutil
        proc=psutil.Process(p.pid)
        for c in proc.children(recursive=True):c.terminate()
        proc.terminate();raise RuntimeError(name+' exceeded24h limit')
    S['child_pid']=None
    if code:raise RuntimeError(name+' failed; see '+str(OUT/'logs'/f'{name}.stderr.log'))
    return round(time.perf_counter()-t,2)
def stage(name,script,args=(),sentinel=None):
    S['stage']=name;save()
    if sentinel is not None and sentinel.exists():S['stages'][name]={'status':'completed','source':'existing_output'};save();return True
    try:S['stages'][name]={'status':'completed','seconds':command(script,list(args),name)};ok=True
    except Exception as e:S['stages'][name]={'status':'failed','error':str(e)};S['failed'].append(name);ok=False
    save();return ok
def wait_existing(script):
    import psutil
    expected=str((BASE/script).resolve()).lower();matches=[]
    for p in psutil.process_iter(['pid','cmdline']):
        try:
            if p.pid!=os.getpid() and expected in ' '.join(p.info['cmdline'] or []).lower():matches.append(p)
        except (psutil.NoSuchProcess,psutil.AccessDenied):pass
    for p in matches:
        try:p.wait(timeout=3600)
        except psutil.NoSuchProcess:pass
def gpu_available():
    import torch
    while True:
        old=PARENT/'outputs/upgrade_v3/run_state.json';active=False;stage_name='';old_training_complete=False
        if old.exists():
            state=json.loads(old.read_text(encoding='utf-8'));stage_name=state.get('stage','');active=state.get('status')=='running'
            total_jobs=state.get('total_r4_jobs',0);old_training_complete=total_jobs>0 and sum(j.get('status')=='completed' for j in state.get('jobs',{}).values())==total_jobs
        free,total=torch.cuda.mem_get_info()
        # Do not overlap training jobs. Bounded TabM may coexist with the3B inference
        # only when at least8GB is currently free; no monitoring service is installed.
        if free>=8*1024**3 and (not active or old_training_complete or stage_name=='R2_full_evidence'):return
        S['stage']='waiting_for_gpu_capacity';S['gpu_wait_reason']={'prior_stage':stage_name,'free_GB':round(free/1024**3,2)};save();time.sleep(20)
def main():
    global S
    signed=sorted(BASE.glob('*.py'))+[BASE/'config.json',BASE/'amendment.txt']+[p for p in (OUT/'processed').glob('brfss*.parquet')]
    signature=hashlib.sha256(''.join(sha(p) for p in signed).encode()).hexdigest();path=OUT/'run_state.json';S=json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'stages':{},'jobs':{}}
    if S.get('signature') and S['signature']!=signature:raise RuntimeError('Source/config changed; preserve previous outputs before rerun')
    S.update(status='running',signature=signature,pid=os.getpid(),child_pid=None,r3_pid=None,failed=[],started_at=now());save();write_json(OUT/'audit/source_provenance.json',{'time':now(),'signature':signature,'config':CFG,'source_hashes':{p.name:sha(p) for p in BASE.glob('*.py')},'reused_sources':{str(p.relative_to(PARENT)):sha(p) for p in [PARENT/'upgrade_v3/r4_train.py',PARENT/'upgrade_v3/r4_models.py',PARENT/'deep_tabular/deep_prepare.py']}})
    wait_existing('acquire.py')
    if not stage('acquire','acquire.py',sentinel=OUT/'audit/download_complete.json'):raise RuntimeError('Acquisition failed')
    wait_existing('prepare.py')
    if not stage('prepare','prepare.py',sentinel=OUT/'audit/prepare_complete.json'):raise RuntimeError('Preparation failed')
    if not stage('verify_inputs','verify.py'):raise RuntimeError('Input invariants failed')
    r3=None
    if not (OUT/'audit/R3_multi_year_complete.json').exists():r3=start('r3_models.py',[],'r3_models');S['r3_pid']=r3.pid;S['stages']['R3_models']={'status':'running','started_at':now()};save()
    else:S['stages']['R3_models']={'status':'completed','source':'completed_statistical_outputs'};save()
    # Baseline and enriched models for the same target must both complete.
    jobs=[('age65plus',target,features,fold) for target in CFG['r4']['outcomes'] for features in CFG['r4']['feature_sets'] for fold in range(1,6)]+[('age45plus','any_fall','function23',fold) for fold in range(1,6)]
    for population,target,features,fold in jobs:
        tag=f'{population}__{target}__{features}__fold{fold}';p=OUT/'predictions'/f'{tag}.parquet'
        if p.exists():S['jobs'][tag]={'status':'completed','source':'saved_prediction'};save();continue
        gpu_available();S['stage']='R4_training';S['jobs'][tag]={'status':'running','started_at':now()};save();progress('r4_jobs',sum(x.get('status')=='completed' for x in S['jobs'].values()),50,job=tag)
        try:S['jobs'][tag].update(status='completed',seconds=command('r4_train.py',['--population',population,'--outcome',target,'--features',features,'--fold',str(fold)],tag),finished_at=now())
        except Exception as e:S['jobs'][tag].update(status='failed',error=str(e),finished_at=now());S['failed'].append(tag)
        save()
        if fold==5:stage('interim_evaluation_'+tag,'evaluate.py');stage('interim_figures_'+tag,'figures.py')
    if r3 is not None:
        code=r3.wait();S['stages']['R3_models'].update(status='completed' if code==0 else 'failed',finished_at=now());S['r3_pid']=None
        if code:S['failed'].append('R3_models')
    stage('evaluate','evaluate.py');stage('figures','figures.py');stage('verify_outputs','verify.py');done=sum(x.get('status')=='completed' for x in S['jobs'].values());S.update(status='completed' if done==50 and not S['failed'] else 'completed_with_incomplete_tasks',completed_r4_folds=done,finished_at=now(),child_pid=None,r3_pid=None);save();progress('expansion_finished',done,50,status=S['status'])
if __name__=='__main__':
    try:main()
    except Exception as e:
        if S is not None:S.update(status='failed',error=str(e),finished_at=now());save()
        traceback.print_exc();raise
