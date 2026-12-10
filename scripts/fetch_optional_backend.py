"""Explicit user-run fetch, not a dependency-install side effect. No project data sent."""
import argparse,subprocess,hashlib
from pathlib import Path
REVISION='b6e07685a0d1ae714c4d7d9e6092d6edcc2e250d'
HASHES={'diff_models.py':'908b2779decbdd1f4788b43a532b6e0499ba806697b6fe35b2d8b6065c1df58c','main_model.py':'c631ab9e2b5eb39087d2952b644e18c19abb2221e592235271422689f2d90002'}
p=argparse.ArgumentParser();p.add_argument('--destination',default='external/IMDiffusion');a=p.parse_args();dest=Path(a.destination).resolve()
if dest.exists():raise SystemExit('Destination already exists; use a new directory.')
dest.parent.mkdir(parents=True,exist_ok=True)
subprocess.run(['git','clone','--no-checkout','https://github.com/17000cyh/IMDiffusion.git',str(dest)],check=True)
subprocess.run(['git','-C',str(dest),'checkout','--detach',REVISION],check=True)
for name,digest in HASHES.items():
    if hashlib.sha256((dest/name).read_bytes()).hexdigest()!=digest:raise SystemExit('Backend checksum mismatch; do not use this checkout.')
print('Verified optional backend. Set LONGAD_IMDIFFUSION to:',dest)
print('Upstream has no explicit project license in this pinned snapshot; do not redistribute its source as part of this repository.')
