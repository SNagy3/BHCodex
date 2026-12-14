from pathlib import Path
import hashlib
r=Path(__file__).resolve().parents[1]
for line in (r/'SHA256SUMS').read_text().splitlines():
    digest,path=line.split('  ',1)
    p=(r/path).resolve()
    assert r in p.parents and hashlib.sha256(p.read_bytes()).hexdigest()==digest,path
print('Bundle manifest verified.')
