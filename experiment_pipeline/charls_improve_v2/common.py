from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import os,json,hashlib
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parent;ROOT=BASE.parent.parent
V1=ROOT/'R4_CHARLS外部验证_v1';OUT=ROOT/'R4_CHARLS精度诊断与改进_v2'
CFG=json.loads((BASE/'config.json').read_text(encoding='utf-8'))
for name in ['audit','tables','figures','models','processed_private','predictions_private','logs']:(OUT/name).mkdir(parents=True,exist_ok=True)
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
def write_json(p,o):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(o,ensure_ascii=False,indent=2,default=str,allow_nan=False),encoding='utf-8');os.replace(tmp,p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024**2),b''):h.update(b)
    return h.hexdigest()
def progress(stage,done=0,total=1,**kw):
    o={'time':now(),'stage':stage,'done':int(done),'total':int(total),'pid':os.getpid(),**kw};write_json(OUT/'progress.json',o)
    with (OUT/'logs/events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(o,ensure_ascii=False)+'\n')
    print(json.dumps(o,ensure_ascii=False),flush=True)
def table(d,n):d.to_csv(OUT/'tables'/f'{n}.csv',index=False,encoding='utf-8-sig')
def valid(s,a,b):return pd.to_numeric(s,errors='coerce').where(lambda v:v.between(a,b))

class Prep:
    def __init__(self,spec):self.spec=spec
    def fit(self,d):
        a=d[self.spec['numeric']].apply(pd.to_numeric,errors='coerce').to_numpy(float)
        self.median=np.array([np.nanmedian(c) if np.isfinite(c).any() else 0 for c in a.T]);b=np.where(np.isfinite(a),a,self.median)
        self.mean=b.mean(0);self.std=np.maximum(b.std(0),1e-6)
        self.categories={c:{v:i+2 for i,v in enumerate(sorted(d[c].dropna().astype(str).unique()))} for c in self.spec['categorical']}
        self.cardinalities=[len(v)+2 for v in self.categories.values()];return self
    def transform(self,d):
        spec=self.spec if hasattr(self,'spec') else {'numeric':self.numeric,'categorical':self.categorical}
        a=d[spec['numeric']].apply(pd.to_numeric,errors='coerce').to_numpy(float);missing=~np.isfinite(a);a=np.where(missing,self.median,a)
        xn=np.column_stack([(a-self.mean)/self.std,missing.astype(float)]).astype('float32')
        xc=np.column_stack([d[c].astype(str).map(v).fillna(0).where(d[c].notna(),1).to_numpy('int64') for c,v in self.categories.items()])
        return xn,xc
