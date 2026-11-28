from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import os, json, hashlib
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parent
ROOT=BASE.parent.parent
OUT=ROOT/'R4_CHARLS外部验证_v1'
CFG=json.loads((BASE/'config.json').read_text(encoding='utf-8'))
for name in ['audit','processed_private','predictions_private','models','tables','figures','logs']:
    (OUT/name).mkdir(parents=True,exist_ok=True)

def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
def write_json(p,obj):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding='utf-8');os.replace(tmp,p)
def progress(stage,done=0,total=1,**more):
    row={'time':now(),'stage':stage,'done':int(done),'total':int(total),'pid':os.getpid(),**more}
    write_json(OUT/'progress.json',row)
    with (OUT/'logs/events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
    print(json.dumps(row,ensure_ascii=False),flush=True)
def table(d,name):d.to_csv(OUT/'tables'/f'{name}.csv',index=False,encoding='utf-8-sig')
def binary(s):
    s=pd.to_numeric(s,errors='coerce');return s.map({1:1.,2:0.})
def difficulty(s):
    s=pd.to_numeric(s,errors='coerce');return s.map({1:0.,2:1.,3:1.,4:1.})
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()

class Prep:
    """Source-only transforms, missing indicators and category dictionaries."""
    def fit(self,d):
        self.numeric=CFG['numeric'];self.categorical=CFG['categorical']
        a=d[self.numeric].apply(pd.to_numeric,errors='coerce').to_numpy(float)
        self.median=np.nanmedian(a,axis=0);self.median=np.nan_to_num(self.median)
        b=np.where(np.isfinite(a),a,self.median);self.mean=b.mean(0);self.std=np.maximum(b.std(0),1e-6)
        self.categories={c:{v:i+2 for i,v in enumerate(sorted(d[c].dropna().astype(str).unique()))} for c in self.categorical}
        self.cardinalities=[len(v)+2 for v in self.categories.values()]
        return self
    def transform(self,d):
        a=d[self.numeric].apply(pd.to_numeric,errors='coerce').to_numpy(float);missing=~np.isfinite(a);a=np.where(missing,self.median,a)
        num=np.column_stack([(a-self.mean)/self.std,missing.astype(float)]).astype('float32')
        cat=np.column_stack([d[c].astype(str).map(v).fillna(0).where(d[c].notna(),1).to_numpy('int64') for c,v in self.categories.items()])
        return num,cat
