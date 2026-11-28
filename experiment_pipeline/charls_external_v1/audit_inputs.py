"""Audit received original CHARLS files and dictionaries; never alter inputs."""
from pathlib import Path
import csv, hashlib, json, re
import pyreadstat

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent.parent
OUT = ROOT / 'R4_CHARLS外部验证_v1'
SOURCE = ROOT / '2018-2020charls'

def main():
    (OUT / 'audit').mkdir(parents=True, exist_ok=True)
    metadata = {}; manifest = []; dictionary = []
    for p in sorted(SOURCE.rglob('*')):
        if not p.is_file():
            continue
        digest = hashlib.sha256()
        with p.open('rb') as f:
            for block in iter(lambda: f.read(4*1024**2), b''):
                digest.update(block)
        manifest.append({'file': str(p.relative_to(SOURCE)), 'bytes': p.stat().st_size,
                         'sha256': digest.hexdigest()})
        if p.suffix.lower() != '.dta':
            continue
        _, m = pyreadstat.read_dta(str(p), metadataonly=True, apply_value_formats=False)
        info = {'rows': m.number_rows, 'columns': m.column_names, 'labels': m.column_names_to_labels,
                'value_labels': m.variable_value_labels, 'original_types': m.original_variable_types,
                'created': str(m.creation_time), 'modified': str(m.modification_time)}
        key = str(p.relative_to(SOURCE)); metadata[key] = info
        for col in m.column_names:
            dictionary.append({'file': key, 'variable': col, 'label': m.column_names_to_labels.get(col),
                               'value_labels': json.dumps(m.variable_value_labels.get(col, {}), ensure_ascii=False)})
    (OUT / 'audit/input_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    (OUT / 'audit/stata_metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    with (OUT / 'audit/received_variable_dictionary.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(dictionary[0])); writer.writeheader(); writer.writerows(dictionary)
    print('Files', len(manifest), 'Stata modules', len(metadata), 'dictionary entries', len(dictionary))
    rx = re.compile(r'fallen|fall down|hypertension|diabetes|stroke|heart attack|lung disease|arthritis|cancer|tumor|dress|100 meters|100 metres|height|weight in|body weight|year of birth|gender|interview date|date of interview|general health|health status', re.I)
    for name, info in metadata.items():
        if not any(s in name for s in ['Health_Status', 'Demographic', 'Sample_', 'Weights', 'Cognition']):
            continue
        print('\nMODULE', name, 'N', info['rows'], 'COLS', len(info['columns']))
        hits = [(c, lab) for c, lab in info['labels'].items() if lab and rx.search(lab)]
        if any(s in name for s in ['Sample_', 'Weights']):
            hits = list(info['labels'].items())
        print(json.dumps(hits[:90], ensure_ascii=False))

if __name__ == '__main__':
    main()
