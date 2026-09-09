from pathlib import Path
import csv,hashlib
root=Path(__file__).resolve().parents[1];bad=[];count=0
with (root/'docs/file_manifest.csv').open(encoding='utf-8-sig',newline='') as f:
    for row in csv.DictReader(f):
        if row['status']=='not_selected':continue
        p=root.parent/row['destination'];h=hashlib.sha256()
        if not p.exists():bad.append((row['destination'],'missing'));continue
        with p.open('rb') as stream:
            for chunk in iter(lambda:stream.read(8*1024*1024),b''):h.update(chunk)
        count+=1
        if h.hexdigest()!=row['sha256']:bad.append((row['destination'],'checksum mismatch'))
print(f'Checked {count} source files; failures: {len(bad)}')
for row in bad:print(row)
if bad:raise SystemExit(1)
