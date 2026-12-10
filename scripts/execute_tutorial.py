"""Execute from a fresh kernel; refuses to overwrite an existing output notebook."""
import argparse
from pathlib import Path
import nbformat
from nbclient import NotebookClient
p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--kernel',default='python3');a=p.parse_args();out=Path(a.output)
if out.exists():raise SystemExit('Output already exists; choose a new filename.')
out.parent.mkdir(parents=True,exist_ok=True);root=Path(__file__).resolve().parents[1]
nb=nbformat.read(root/'notebooks/tutorial.ipynb',as_version=4)
for cell in nb.cells:
    if cell.cell_type=='code':cell.outputs=[];cell.execution_count=None
NotebookClient(nb,kernel_name=a.kernel,timeout=1200,resources={'metadata':{'path':str(root)}}).execute()
nbformat.write(nb,out);print('Executed tutorial saved.')
