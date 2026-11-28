"""Isolated, reproducible upgrade study; never overwrite prior experiment results."""
from pathlib import Path
import json, os, sys, hashlib
from datetime import datetime
from zoneinfo import ZoneInfo
BASE=Path(__file__).resolve().parent
PARENT=BASE.parent
sys.path.insert(0,str(PARENT/'deep_tabular'))
sys.path.insert(0,str(PARENT))
CFG=json.loads((BASE/'config.json').read_text(encoding='utf-8'))
OUT=PARENT/'outputs/upgrade_v3'
for n in ['audit','downloads','processed','tables','models','predictions','figures','logs','checkpoints']:(OUT/n).mkdir(parents=True,exist_ok=True)
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding='utf-8');os.replace(tmp,path)
def progress(stage,done=0,total=1,**kwargs):
    r={'time':now(),'stage':stage,'done':int(done),'total':int(total),'pid':os.getpid(),**kwargs};write_json(OUT/'progress.json',r)
    with (OUT/'logs/events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(r,ensure_ascii=False,default=str)+'\n')
    print(json.dumps(r,ensure_ascii=False,default=str),flush=True)
def save_table(d,name):d.to_csv(OUT/'tables'/f'{name}.csv',index=False,encoding='utf-8-sig')
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
def source_signature():
    h=hashlib.sha256()
    for p in sorted(BASE.glob('*.py'))+ [BASE/'config.json']:
        h.update(p.name.encode());h.update(p.read_bytes())
    for p in [PARENT/'deep_tabular/deep_prepare.py',PARENT/'outputs/processed/brfss65.parquet',PARENT/'outputs/processed/neiss_candidates.parquet']:
        h.update(digest(p).encode())
    return h.hexdigest()
