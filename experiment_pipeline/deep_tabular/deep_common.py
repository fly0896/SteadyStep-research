from pathlib import Path
import sys
import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo

BASE=Path(__file__).resolve().parent
PARENT=BASE.parent
sys.path.insert(0,str(PARENT))
CFG=json.loads((BASE/'config.json').read_text(encoding='utf-8'))
OUT=PARENT/'outputs/deep_tabular'
for n in ['models','predictions','tables','figures','logs','audit','literature','checkpoints']:(OUT/n).mkdir(parents=True,exist_ok=True)
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
def write_json(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding='utf-8');os.replace(tmp,path)
def progress(stage,done=0,total=1,**kwargs):
    r={'time':now(),'stage':stage,'done':int(done),'total':int(total),'pid':os.getpid(),**kwargs};write_json(OUT/'progress.json',r)
    with (OUT/'logs/events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(r,ensure_ascii=False,default=str)+'\n')
    print(json.dumps(r,ensure_ascii=False,default=str),flush=True)
def save_table(d,name):d.to_csv(OUT/'tables'/f'{name}.csv',index=False,encoding='utf-8-sig')
