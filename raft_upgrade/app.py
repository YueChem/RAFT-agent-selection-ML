import streamlit as st
import pandas as pd
import predictor as p
from predictor import AverageRegressor
import __main__
__main__.AverageRegressor = AverageRegressor
st.set_page_config(page_title='RAFT Prediction Platform',page_icon='🧪',layout='wide')
st.title('RAFT Polymerization Prediction Platform')
st.caption('Frozen stacking models · Physical organic descriptors · RDKit')
from correction_ui import run_corrections, render_new_structure, group_id
page=st.sidebar.radio('Workspace',['Prediction','New Structure Prediction','Descriptor database','Batch prediction','Calculation workflow'])
if page=='New Structure Prediction':
    render_new_structure()
    st.stop()
if page=='Prediction':
    st.header('1. Upload Gaussian files')
    files=st.file_uploader('LOG / FCHK files',type=['log','fchk'],accept_multiple_files=True)
    st.caption('Z07-R01 baseline is read from the project folder; no upload needed.')
@st.cache_resource
def resources():
    return p.load_descriptor_tables(),p.load_or_build_scalers(),p.load_models()
try: tables,scalers,models=resources()
except Exception as e: st.error(str(e)); st.stop()
def names(a,b):
    return sorted(set(tables[a].SampleName.astype(str).str.strip()) & set(tables[b].SampleName.astype(str).str.strip()))
mon=names('monomer_dft','monomer_rdkit'); raft=names('physical','raft_rdkit')
r_options=[n for n in raft if p.raft_sample_allowed(n,'r')]
z_options=[n for n in raft if p.raft_sample_allowed(n,'z')]
labels={'z_y1':'ΔΔGadd/p','r_y1':'ΔΔGβ/-add','z_y2':'ΔΔGadd/-add','r_y2':'ΔΔGp/re'}
def predict(m,r,z):
    p.validate_raft_selection(r,z)
    md=p.extract_monomer_descriptors(tables,m)
    rows={k:p.build_validation_row(md,p.extract_raft_descriptors(tables,v),m,v,r,z) for k,v in [('r',r),('z',z)]}
    return {labels[k]:p.predict_one(k,rows[k[0]],models[k],scalers[k]) for k in labels}

if page=='Prediction':
    if not mon or not r_options or not z_options:
        st.error('No eligible samples. Check descriptor tables.'); st.stop()
    st.header('2. Select system')
    uploaded_names={f.name.lower() for f in files}
    def preferred(options, fallback):
        matches=[n for n in options if all(f'{n.lower()}.{ext}' in uploaded_names for ext in ('log','fchk'))]
        return options.index(matches[0]) if len(matches)==1 else (options.index(fallback) if fallback in options else 0)
    a,b,c=st.columns(3)
    m=a.selectbox('Monomer',mon,index=preferred(mon,'1m'))
    r=b.selectbox('R sample',r_options,index=preferred(r_options,'z07-r24'))
    z=c.selectbox('Z sample',z_options,index=preferred(z_options,'zp26-r01'))
    smiles_options=set()
    for key in ('monomer_dft','monomer_rdkit'):
        df=tables[key]
        for col in ('SMILES','Canonical_SMILES','CanonicalSMILES'):
            if col in df:
                smiles_options.update(str(v).strip() for v in df.loc[df.SampleName.astype(str).str.strip()==m,col].dropna() if str(v).strip())
    ms=st.text_input('Monomer SMILES',value=next(iter(smiles_options)) if len(smiles_options)==1 else '',key='smiles_'+m)
    stems=sorted({n[:-4] for n in uploaded_names if n.endswith('.log') and n[:-4]+'.fchk' in uploaded_names and not n.startswith('z')})
    stem=st.selectbox('Monomer radical file',stems or ['monomer_radical'],index=stems.index('monomer_radical') if 'monomer_radical' in stems else 0)
    import raft_descriptor_extraction_frag as extractor
    rid,zid=group_id(r,'r'),group_id(z,'z')
    rs=st.text_input('R fragment SMILES') if f'R{rid}' not in extractor.R_FRAGMENTS else ''
    zs=st.text_input('Z fragment SMILES') if f'Z{zid}' not in extractor.Z_FRAGMENTS else ''
    st.header('3. Prediction')
    if st.button('Run prediction and correction',type='primary'):
        st.session_state.pop('combined_result',None)
        try:
            with st.spinner('Running stacking and OLS models...'):
                base=predict(m,r,z)
                corrections=run_corrections(files,r,z,ms,stem,rs,zs)
                rows=[]
                for label,value in base.items():
                    delta=corrections[label]['result']['prediction'] if label in corrections else 0.0
                    rows.append({'Target':label,'Stacking':value,'Correction':delta,'Final':value+delta})
                st.session_state.combined_result=(m,r,z,ms,stem,rows,corrections)
        except Exception as e: st.error(str(e))
    if 'combined_result' in st.session_state:
        mm,rr,zz,ss,rad,rows,corrections=st.session_state.combined_result
        st.caption(f'Last completed run: {mm} / {rr} / {zz} / {ss} / {rad}')
        df=pd.DataFrame(rows)
        for col,row in zip(st.columns(4),rows): col.metric(row['Target'],f"{row['Final']:.4f}")
        st.dataframe(df)
        st.bar_chart(df.set_index('Target')[['Stacking','Final']])
        st.download_button('Export predictions',df.assign(Monomer=mm,R=rr,Z=zz,SMILES=ss,Radical=rad).to_csv(index=False),'prediction.csv')
        for label,entry in corrections.items():
            for warning in entry['warnings']: st.warning(warning)
            with st.expander(label+' descriptors and OLS contributions'):
                raw=pd.DataFrame(list(entry['raw'].items()),columns=['Descriptor','Value'])
                st.dataframe(raw)
                st.download_button('Export descriptors',raw.to_csv(index=False),label.replace('/','_')+'.csv',key=label)
                st.dataframe(pd.DataFrame(list(entry['result']['contributions'].items()),columns=['Term','Contribution']))
                st.json(entry['audit'])
elif page=='Descriptor database':
    key=st.selectbox('Descriptor source',list(tables)); df=tables[key]; q=st.text_input('Search SampleName'); df=df[df.SampleName.astype(str).str.contains(q,case=False,regex=False)]; st.dataframe(df); st.download_button('Export CSV',df.to_csv(index=False),'descriptors.csv')
elif page=='Batch prediction':
    st.caption('Stacking only (no OLS correction). CSV columns: Monomer, R, Z')
    f=st.file_uploader('Upload combinations',type='csv')
    if f and st.button('Run batch'):
        try:
            data=pd.read_csv(f); out=[]
            for _,row in data.iterrows():
                rec={k:str(row[k]) for k in ['Monomer','R','Z']}
                try: rec.update(predict(*rec.values()))
                except Exception as e: rec['Error']=str(e)
                out.append(rec)
            df=pd.DataFrame(out); st.dataframe(df); st.download_button('Export results',df.to_csv(index=False),'batch.csv')
        except Exception as e: st.error(str(e))
else:
    st.markdown('**Offline descriptor calculation**\n\nThe supplied PhysOrg scripts require Gaussian 09, Multiwfn and Morfeus on Linux, plus FCHK and XYZ files. RDkit-des.py requires MOL2 files. These scripts are included but not executed by the web server. Normalize SampleName and output filenames before replacing descriptor tables.')
