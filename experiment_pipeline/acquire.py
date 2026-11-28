"""Fetch missing public resources, validate payloads, retain URL/hash/date provenance."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import requests
import pandas as pd
from common import DATA, OUT, now, sha256, progress, save_table

SOURCES = [
 ('census_2025', 'nc-est2025-agesex-res.csv', 'https://www2.census.gov/programs-surveys/popest/datasets/2020-2025/national/asrh/nc-est2025-agesex-res.csv', 'csv'),
 ('cdc_heat', 'CDC_heat_older_adults.html', 'https://www.cdc.gov/extreme-heat/risk-factors/extreme-heat-and-older-adults-aged-65.html', 'html'),
 ('cdc_heat_current', 'CDC_heat_older_adults_current.html', 'https://www.cdc.gov/heat-health/risk-factors/heat-and-older-adults-aged-65.html?output=1', 'html'),
 ('ada_2024_pmc', 'ADA_SOC_2024_section5_full.html', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC10725816/', 'html'),
 ('epa_aqi', 'EPA_AQI_TAD_2026.pdf', 'https://document.airnow.gov/technical-assistance-document-for-the-reporting-of-daily-air-quailty.pdf', 'pdf'),
 ('gold', 'GOLD_2024_pocket.pdf', 'https://goldcopd.org/wp-content/uploads/2024/02/POCKET-GUIDE-GOLD-2024-ver-1.2-11Jan2024_WMV.pdf', 'pdf'),
 ('acr', 'ACR_AF_OA_2019.html', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC11488261/', 'html'),
 ('ada_2024', 'ADA_SOC_2024_section5.html', 'https://diabetesjournals.org/care/article/47/Supplement_1/S77/153949/5-Facilitating-Positive-Health-Behaviors-and-Well', 'html'),
 ('ada_2026', 'ADA_SOC_2026_section5.html', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC12690188/', 'html'),
 ('ada_2024_summary', 'ADA_SOC_2024_summary.html', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC11040015/', 'html'),
 ('aha_resistance_2023', 'AHA_resistance_2023.html', 'https://pmc.ncbi.nlm.nih.gov/articles/PMC11209834/', 'html'),
 ('cdc_heat_pdf', 'CDC_older_adults_heat.pdf', 'https://www.cdc.gov/heat-health/media/pdfs/2024/06/Heat_Clinicians_Older_Adults.pdf', 'pdf'),
 ('state_map', 'us_states_20m.zip', 'https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_state_20m.zip', 'zip'),
]

def download_one(source):
    key, filename, url, kind = source
    dest = OUT / 'downloads' / filename
    row = {'id': key, 'url': url, 'local_path': str(dest), 'retrieved_at': now()}
    try:
        if not dest.exists():
            response = requests.get(url, timeout=(15, 90), headers={'User-Agent': 'Mozilla/5.0'})
            if response.status_code in [403,429,500,502,503]:
                response=requests.get(url,timeout=(15,90))
            response.raise_for_status()
            content = response.content
            lower = content[:10000].lower()
            if kind == 'pdf' and not content.startswith(b'%PDF'):
                raise ValueError('Response is not PDF')
            if kind == 'zip' and not content.startswith(b'PK'):
                raise ValueError('Response is not ZIP')
            if kind == 'csv' and b'POPESTIMATE2025' not in content[:2000]:
                raise ValueError('Census CSV schema not found')
            if kind == 'html' and (len(content) < 2000 or any(x in lower for x in [b'just a moment', b'checking your browser', b'verify you are human', b'recaptcha', b'403 forbidden'])):
                raise ValueError('HTML error or challenge page')
            dest.write_bytes(content)
        row.update(status='verified_payload', bytes=dest.stat().st_size, sha256=sha256(dest))
    except Exception as exc:
        row.update(status='download_failed', note=f'{type(exc).__name__}: {exc}')
    return row

def main():
    progress('download_public_resources', 0, len(SOURCES))
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(download_one, SOURCES))
    indexed={r['id']:r for r in rows}
    for alias,replacement in {'cdc_heat':'cdc_heat_current','cdc_heat_pdf':'cdc_heat_current','ada_2024':'ada_2024_pmc'}.items():
        if indexed[alias]['status']=='download_failed' and indexed[replacement]['status']=='verified_payload':
            indexed[alias]['status']='superseded_by_verified_source'
            indexed[alias]['replacement_id']=replacement
    save_table(pd.DataFrame(rows), 'download_provenance')
    for r in rows:
        print(r['id'], r['status'], r.get('bytes', r.get('note')), flush=True)
    progress('download_public_resources', len(SOURCES), len(SOURCES), 'Failures retained in download_provenance.csv; no substitute data fabricated')

if __name__ == '__main__':
    main()
