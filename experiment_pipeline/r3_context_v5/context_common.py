from pathlib import Path
import os,sys,json,hashlib
from datetime import datetime
from zoneinfo import ZoneInfo
BASE=Path(__file__).resolve().parent;PARENT=BASE.parent
for p in [PARENT/'upgrade_v3',PARENT/'deep_tabular',PARENT/'data_expansion_v4',PARENT]:sys.path.insert(0,str(p))
CFG=json.loads((BASE/'config.json').read_text(encoding='utf-8'));OUT=PARENT/'outputs/r3_context_v5'
for folder in ['downloads','audit','processed','tables','figures','models','logs']:(OUT/folder).mkdir(parents=True,exist_ok=True)
GROUPS=['Cooler','Intermediate','Warmer']
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
def write_json(path,obj):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding='utf-8');os.replace(tmp,path)
def progress(stage,done=0,total=1,**kwargs):
    r={'time':now(),'stage':stage,'done':int(done),'total':int(total),'pid':os.getpid(),**kwargs};write_json(OUT/'progress.json',r)
    with (OUT/'logs/events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    print(json.dumps(r,ensure_ascii=False),flush=True)
def save_table(d,name):d.to_csv(OUT/'tables'/f'{name}.csv',index=False,encoding='utf-8-sig')
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
    return h.hexdigest()
