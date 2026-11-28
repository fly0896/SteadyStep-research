from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib,json,os,sys

BASE=Path(__file__).resolve().parent
ROOT=BASE.parent
for path in [ROOT/'deep_tabular',ROOT/'upgrade_v3',ROOT/'data_expansion_v4',ROOT]:
    sys.path.insert(0,str(path))
CFG=json.loads((BASE/'config.json').read_text(encoding='utf-8'))
OUT=ROOT/'outputs/integrated_r5_v6'
for name in ['audit','tables','figures','sources','processed','checkpoints','logs','models','review']:
    (OUT/name).mkdir(parents=True,exist_ok=True)
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
def write_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding='utf-8')
    os.replace(temp,path)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024**2),b''):h.update(block)
    return h.hexdigest()
def progress(stage,done,total,**kw):
    item=dict(time=now(),stage=stage,done=int(done),total=int(total),pid=os.getpid(),**kw)
    write_json(OUT/'progress.json',item)
    with (OUT/'logs/events.jsonl').open('a',encoding='utf-8') as stream:stream.write(json.dumps(item,ensure_ascii=False)+'\n')
    print(json.dumps(item,ensure_ascii=False),flush=True)
def table(data,name):data.to_csv(OUT/'tables'/f'{name}.csv',index=False,encoding='utf-8-sig')
def jsonl(path,items):
    Path(path).write_text(''.join(json.dumps(item,ensure_ascii=False,allow_nan=False)+'\n' for item in items),encoding='utf-8')
def read_jsonl(path):
    items={}
    if Path(path).exists():
        for line in Path(path).read_text(encoding='utf-8').splitlines():
            try:
                item=json.loads(line);items[item['id']]=item
            except json.JSONDecodeError:continue
    return items
def append_jsonl(path,items):
    path=Path(path)
    if path.exists() and path.stat().st_size:
        with path.open('r+b') as stream:
            stream.seek(-1,2)
            if stream.read(1)!=b'\n':
                stream.seek(0);data=stream.read();stream.truncate(data.rfind(b'\n')+1)
    with Path(path).open('a',encoding='utf-8') as stream:
        for item in items:stream.write(json.dumps(item,ensure_ascii=False,allow_nan=False)+'\n')
        stream.flush();os.fsync(stream.fileno())
