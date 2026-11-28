from __future__ import annotations
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
import os
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
CFG = json.loads((BASE / 'config.json').read_text(encoding='utf-8'))
DATA = Path(os.environ.get('STEADYSTEP_US_DATA', BASE / CFG['data_dir'])).resolve()
OUT = BASE / 'outputs'
for name in ['audit', 'processed', 'tables', 'models', 'figures', 'logs', 'review', 'checkpoints', 'downloads']:
    (OUT / name).mkdir(parents=True, exist_ok=True)

def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')

def json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        while b := f.read(8 * 1024**2):
            h.update(b)
    return h.hexdigest()

def progress(stage, done=0, total=1, message='', state='running'):
    value = {'updated_at': now(), 'stage': stage, 'state': state, 'done': int(done), 'total': int(total), 'percent': round(100 * done / max(total, 1), 2), 'message': message, 'pid': os.getpid()}
    json_write(OUT / 'progress.json', value)
    with (OUT / 'logs' / 'events.jsonl').open('a', encoding='utf-8') as f:
        f.write(json.dumps(value, ensure_ascii=False) + '\n')
    print(f"[{value['updated_at']}] {stage} {done}/{total}: {message}", flush=True)

def save_table(df, name):
    df.to_csv(OUT / 'tables' / f'{name}.csv', index=False, encoding='utf-8-sig')

def frame(name):
    return pd.read_parquet(OUT / 'processed' / f'{name}.parquet')

def write_frame(df, name):
    df.to_parquet(OUT / 'processed' / f'{name}.parquet', index=False, compression='zstd', write_page_index=False, version='2.6')

def rng():
    return np.random.default_rng(CFG['seed'])
