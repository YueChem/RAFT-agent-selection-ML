from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import re
import warnings
import pandas as pd
import streamlit as st
ROOT = Path(__file__).resolve().parent

def upload_map(files):
    out = {}
    for f in files:
        name = f.name.lower()
        if name in out: raise ValueError('Duplicate file: '+name)
        out[name] = f
    return out

def group_id(name, prefix):
    match = re.search(prefix+r'p?0*(\d+)', name, re.I)
    if not match: raise ValueError('Cannot infer group ID: '+name)
    return int(match.group(1))

def run_corrections(files, r, z, ms, stem, rs='', zs=''):
    import predict_new_raft_monomer_add as add
    import predict_new_raft_monomer_frag as frag
    import raft_descriptor_extraction_frag as extractor
    uploaded = upload_map(files)
    sources = {'z07-r01':'z07-r01', f'z07-r{group_id(r,"r"):02d}':r, f'z{group_id(z,"z"):02d}-r01':z, 'monomer_radical':stem}
    results = {}
    with TemporaryDirectory(prefix='raft_') as tmp:
        for canonical, source in sources.items():
            for ext in ('fchk','log'):
                dest = Path(tmp)/f'{canonical}.{ext}'
                if canonical == 'z07-r01':
                    dest.write_bytes((ROOT/dest.name).read_bytes())
                    continue
                candidates = [f'{source}.{ext}'.lower(),dest.name.lower()]
                found = next((uploaded[n] for n in candidates if n in uploaded),None)
                if found is None: raise ValueError('Missing uploaded file: '+candidates[0])
                dest.write_bytes(found.getvalue())
        args = SimpleNamespace(input_dir=tmp,r_id=str(group_id(r,'r')),z_id=str(group_id(z,'z')),monomer_smiles=ms,monomer_stem='monomer_radical',r_fragment_smiles=rs,z_fragment_smiles=zs)
        for label, module, folder in [('ΔΔGadd/-add',add,'3D_error_ML_results_add'),('ΔΔGβ/-add',frag,'3D_error_ML_results_frag')]:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                raw,audit = module.extract_model_raw_features(args,extractor)
                result = module.apply_frozen_ols(raw,module.load_frozen_model(ROOT/folder),False)
            results[label] = dict(raw=raw,audit=audit,result=result,warnings=[str(w.message) for w in caught])
    return results

def render_new_structure():
    st.header('New Structure Prediction')
    st.info('New structure prediction is currently under development.')
    st.file_uploader('Upload new structure files',type=['fchk','log','mol','mol2','sdf','xyz'],accept_multiple_files=True,key='new_structure_files')
    st.text_input('Structure SMILES',key='new_structure_smiles')
