"""Official public data only; preserve URLs, hashes and revision information."""
import re,zipfile,shutil,time
from urllib.parse import urljoin
from concurrent.futures import ThreadPoolExecutor
import requests
import pandas as pd
from expand_common import OUT,PARENT,CFG,now,write_json,sha,progress
from common import DATA
def download(url,name=None):
    p=OUT/'downloads'/(name or url.rsplit('/',1)[-1])
    if not p.exists():
        for attempt in range(4):
            try:
                with requests.get(url,timeout=(20,180),stream=True) as r:
                    r.raise_for_status();tmp=p.with_suffix(p.suffix+'.part')
                    with tmp.open('wb') as f:
                        for b in r.iter_content(2*1024**2):f.write(b)
                tmp.replace(p);break
            except Exception:
                if attempt==3:raise
                time.sleep(2*(attempt+1))
    return {'url':url,'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p),'time':now()}
def annual(year):
    if year==2023:return {'year':year,'path':str(DATA/'processed/LLCP2023.XPT'),'source':'Previously verified original2023 data'}
    page=f'https://www.cdc.gov/brfss/annual_data/annual_{year}.html';r=requests.get(page,timeout=60);r.raise_for_status();(OUT/'downloads'/f'brfss_{year}_page.html').write_text(r.text,encoding='utf-8')
    links=[urljoin(page,u) for u in re.findall(r'href=[\"\x27]([^\"\x27]+)',r.text,re.I)];urls=[u for u in links if f'LLCP{year}' in u.upper() and 'XPT' in u.upper() and u.lower().endswith('.zip')]
    if not urls:raise RuntimeError('Official XPT URL missing for '+str(year))
    rec=download(urls[0],f'LLCP{year}XPT.zip');rec['year']=year
    with zipfile.ZipFile(rec['path']) as z:
        names=[n for n in z.namelist() if n.strip().lower().endswith('.xpt') and '__MACOSX' not in n and not n.rsplit('/',1)[-1].startswith('._')];assert len(names)==1
        dest=OUT/'downloads'/f'LLCP{year}.XPT'
        if not dest.exists():
            with z.open(names[0]) as src,dest.open('wb') as dst:shutil.copyfileobj(src,dst)
    rec['xpt_path']=str(dest);return rec
def weather():
    # Copy verified2022–24 area averages, then add earlier/later months from official NOAA.
    original=PARENT/'outputs/upgrade_v3/downloads'
    for p in original.glob('*-ste-scaled.csv'):
        dest=OUT/'downloads'/p.name
        if not dest.exists():shutil.copy2(p,dest)
    jobs=[]
    for year in [2020,2021,2025,2026]:
        base=f'https://www.ncei.noaa.gov/data/nclimgrid-daily/access/averages/{year}/';r=requests.get(base,timeout=60);r.raise_for_status()
        for u in re.findall('href="([^"]+)"',r.text):
            if '-ste-scaled.csv' in u and u.startswith(('tavg-','tmax-','prcp-')):
                if year==2020 and '202012' not in u:continue
                if year==2026 and not any(f'2026{m:02d}' in u for m in [1,2,3]):continue
                jobs.append(urljoin(base,u))
    records=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for rec in pool.map(download,jobs):
            records.append(rec)
            if len(records)%15==0:progress('weather_download',len(records),len(jobs))
    return records
def nyc():
    commit='547482b9df589006543e13e8cdf6546e00ed9998';write_json(OUT/'audit/NYC_source_revision.json',{'commit':commit,'official_documentation':'https://a816-dohbesp.nyc.gov/IndicatorPublic/data-features/heat-syndrome/','population':'All ages; not exercise-specific, not older-adult-only','snapshot_time':now()})
    files=['README.md']+[f'edheat{year}_live.csv' for year in CFG['r3']['nyc_years']]
    return [download(f'https://raw.githubusercontent.com/nychealth/EHDP-data/{commit}/key-topics/heat-syndrome/{f}','nyc_'+f) for f in files]
def main():
    records=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for rec in pool.map(annual,CFG['brfss_years']):records.append(rec);progress('brfss_download',len(records),len(CFG['brfss_years']),year=rec['year'])
    records+=nyc();records+=weather();save_table=pd.DataFrame(records);save_table.to_csv(OUT/'audit/download_provenance.csv',index=False,encoding='utf-8-sig');write_json(OUT/'audit/download_complete.json',{'time':now(),'records':len(records)})
if __name__=='__main__':main()
