"""Validate an explicit public-artifact boundary; no directory-wide data harvesting."""
from pathlib import Path
import argparse,json,hashlib,re
ROOT=Path(__file__).resolve().parents[1]
FOLDERS={'src','configs','docs','scripts','tests','results','figures','notebooks','verification','.github'}
FILES={'README.md','README.zh-CN.md','pyproject.toml','requirements.txt','requirements-notebook.txt','requirements-reference.txt','requirements-diffusion.txt','.gitignore','SOURCE_PROVENANCE.json','THIRD_PARTY.md','LICENSE_STATUS.md','CITATION.cff','references.bib'}
DISALLOWED={'.pt','.pth','.pkl','.pickle','.joblib','.npz','.npy','.pem','.key'}
def selected():
    out=[]
    for p in ROOT.rglob('*'):
        if not p.is_file():continue
        rel=p.relative_to(ROOT)
        if any(part in {'__pycache__','.ipynb_checkpoints'} or part.endswith('.egg-info') for part in rel.parts):continue
        if (len(rel.parts)==1 and p.name in FILES) or rel.parts[0] in FOLDERS:out.append(p)
    return sorted(out)
def validate(files):
    if (ROOT/'src/longad/vendor/main_model.py').exists():raise ValueError('Optional unlicensed backend must not be bundled.')
    images=0;cells=0
    for p in files:
        rel=p.relative_to(ROOT)
        if p.suffix in DISALLOWED:raise ValueError(f'Forbidden release artifact: {rel}')
        if p.suffix=='.csv' and rel.parts[:2] not in [('results','synthetic_archive'),('results','tutorial')]:raise ValueError(f'Unapproved result location: {rel}')
        if p.suffix.lower() in {'.png','.pdf'}:continue
        text=p.read_text()
        # Pattern strings are assembled to avoid flagging this checker itself.
        private_markers=['/'+'Users/','/'+'opt/anaconda','Library/'+'CloudStorage','sk-'+'proj-']
        if any(marker in text for marker in private_markers):raise ValueError(f'Private path or credential marker in {rel}')
        if p.suffix=='.ipynb':
            nb=json.loads(text)
            for c in nb['cells']:
                source=c.get('source','');source=''.join(source) if isinstance(source,list) else source
                if any(ord(ch)<32 and ch not in '\n\t\r' for ch in source):raise ValueError('Notebook contains invalid control characters.')
                if c['cell_type']=='code':
                    cells+=1
                    if c.get('execution_count') is None:raise ValueError('Tutorial has unexecuted code cells.')
                    for o in c.get('outputs',[]):
                        if o.get('output_type')=='error':raise ValueError('Notebook contains an execution error.')
                        images+=int('image/png' in o.get('data',{}))
    if images<4 or cells<8:raise ValueError('Expected an executed plotting tutorial.')
    return {'release_files':len(files),'executed_code_cells':cells,'embedded_png_outputs':images,'private_path_scan_passed':True,'no_private_weights_or_array_files':True}
def main():
    p=argparse.ArgumentParser();p.add_argument('--write-manifest',action='store_true');a=p.parse_args();files=selected();report=validate(files)
    manifest={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files};path=ROOT/'RELEASE_MANIFEST.json'
    if a.write_manifest:path.write_text(json.dumps({'files':manifest,'checks':report},indent=2))
    else:
        saved=json.loads(path.read_text());assert saved['files']==manifest,'Release file list or content changed; review before regenerating manifest.'
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
