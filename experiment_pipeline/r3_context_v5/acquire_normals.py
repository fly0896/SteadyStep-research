"""Small official state-area CSVs,1991–2020; no unnecessary global grids."""
from concurrent.futures import ThreadPoolExecutor
import time
import requests
import pandas as pd
from context_common import OUT,CFG,progress,save_table,write_json,now,sha
def fetch(item):
    year,month,element=item;name=f'{element}-{year}{month:02d}-ste-scaled.csv';url=f'https://www.ncei.noaa.gov/data/nclimgrid-daily/access/averages/{year}/{name}';p=OUT/'downloads'/name
    for attempt in range(5):
        try:
            if not p.exists():
                r=requests.get(url,timeout=(20,90));r.raise_for_status()
                if not r.text.startswith('ste,'):raise ValueError('Unexpected NOAA CSV format')
                tmp=p.with_suffix('.part');tmp.write_bytes(r.content);tmp.replace(p)
            return {'year':year,'month':month,'variable':element,'url':url,'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p),'downloaded_or_checked':now()}
        except Exception:
            if attempt==4:raise
            time.sleep(min(2**attempt,15))
def main():
    jobs=[(y,m,v) for y in range(CFG['normal_period'][0],CFG['normal_period'][1]+1) for m in range(1,13) for v in ['tavg','prcp']];records=[]
    with ThreadPoolExecutor(max_workers=CFG['normal_download_workers']) as pool:
        for rec in pool.map(fetch,jobs):
            records.append(rec)
            if len(records)%24==0:save_table(pd.DataFrame(records),'normal_download_provenance');progress('normal_download',len(records),len(jobs))
    save_table(pd.DataFrame(records),'normal_download_provenance');write_json(OUT/'audit/normal_download_complete.json',{'time':now(),'files':len(records),'baseline':'1991–2020','source':'NOAA official nClimGrid-Daily state area averages; study-derived daily climatology'})
if __name__=='__main__':main()
