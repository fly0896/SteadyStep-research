"""Download small official NOAA state-average files, not unnecessary full grids."""
import re, time
from urllib.parse import urljoin
from concurrent.futures import ThreadPoolExecutor
import requests
import pandas as pd
from up_common import OUT,now,digest,write_json,progress

ROOT='https://www.ncei.noaa.gov/data/nclimgrid-daily/access/'
def links(url):
    r=requests.get(url,timeout=60);r.raise_for_status()
    return [urljoin(url,x) for x in re.findall(r'href="([^"]+)"',r.text) if x not in ['..','../']]
def fetch(url):
    p=OUT/'downloads'/url.split('/')[-1]
    for attempt in range(4):
        try:
            if not p.exists():
                r=requests.get(url,timeout=90);r.raise_for_status();tmp=p.with_suffix(p.suffix+'.part');tmp.write_bytes(r.content);tmp.replace(p)
            return {'url':url,'path':str(p),'sha256':digest(p),'bytes':p.stat().st_size,'time':now()}
        except Exception:
            if attempt==3:raise
            time.sleep(2*(attempt+1))
def main():
    base=ROOT+'averages/'
    listing=links(base)
    write_json(OUT/'audit/noaa_directory.json',{'url':base,'links':listing})
    # NOAA area averages are nested by calendar year; filenames encode geography.
    urls=[]
    for year in [2022,2023,2024]:
        ls=links(base+str(year)+'/')
        write_json(OUT/'audit'/f'noaa_listing_{year}.json',ls)
        urls += [u for u in ls if '-ste-' in u.lower() and u.lower().endswith('.csv') and any(v in u.lower() for v in ['tavg','tmax','tmin','prcp'])]
    if not urls:raise RuntimeError('No state CSV files found; inspect official directory layout')
    records=[]
    with ThreadPoolExecutor(max_workers=6) as ex:
        for rec in ex.map(fetch,urls):
            records.append(rec)
            if len(records)%12==0:progress('download_state_weather',len(records),len(urls))
    pd.DataFrame(records).to_csv(OUT/'audit/weather_download_provenance.csv',index=False,encoding='utf-8-sig')
    progress('weather_downloaded',len(records),len(urls))
if __name__=='__main__':main()
