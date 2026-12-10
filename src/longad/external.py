"""Explicit, hash-checked optional backend; never downloaded during import."""
import os,sys,hashlib,importlib.util,contextlib,io
from pathlib import Path
REVISION='b6e07685a0d1ae714c4d7d9e6092d6edcc2e250d'
HASHES={'diff_models.py':'908b2779decbdd1f4788b43a532b6e0499ba806697b6fe35b2d8b6065c1df58c','main_model.py':'c631ab9e2b5eb39087d2952b644e18c19abb2221e592235271422689f2d90002'}
def load_imdiffusion():
    folder=os.environ.get('LONGAD_IMDIFFUSION')
    if not folder:raise RuntimeError('Conditional diffusion requires the optional pinned IMDiffusion checkout. See docs/INSTALL.md; set LONGAD_IMDIFFUSION. No fallback model is used.')
    folder=Path(folder)
    for name,digest in HASHES.items():
        p=folder/name
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:raise RuntimeError(f'Optional backend identity mismatch: {name}; use documented revision {REVISION}.')
    for name,modname in [('diff_models.py','diff_models'),('main_model.py','longad_external_imdiff_main')]:
        spec=importlib.util.spec_from_file_location(modname,folder/name);module=importlib.util.module_from_spec(spec);sys.modules[modname]=module;spec.loader.exec_module(module)
    return module.CSDI_Physio
