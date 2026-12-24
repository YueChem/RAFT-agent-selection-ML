import streamlit as st
import pandas as pd
import re
import sqlite3
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
import plotly.graph_objects as go
import predictor as p
from predictor import AverageRegressor
import __main__
__main__.AverageRegressor = AverageRegressor
st.set_page_config(page_title='RAFT Prediction Platform',page_icon='🧪',layout='wide')
st.title('Multi-Objective Design of RAFT Agent')
# st.caption('Frozen stacking models · Physical organic descriptors · RDKit')
from correction_ui import run_corrections, render_new_structure, group_id
# page=st.sidebar.radio('Workspace',['Prediction','Prediction History','New Structure Prediction','Descriptor database','Batch prediction','Calculation workflow'])
page=st.sidebar.radio('Workspace',['Prediction','Prediction History','New Structure Prediction','Descriptor database'])
HISTORY_DB = Path(__file__).resolve().with_name('prediction_history.sqlite3')
NUMERIC = ['Stacking', 'Correction', 'Final']

def history_connection():
    conn = sqlite3.connect(HISTORY_DB, timeout=15)
    conn.execute("""CREATE TABLE IF NOT EXISTS predictions (
        run_id TEXT, timestamp TEXT, Monomer TEXT, R TEXT, Z TEXT,
        Target TEXT, Stacking REAL, Correction REAL, Final REAL,
        PRIMARY KEY (run_id, Target))""")
    return conn

def save_history(m, r, z, rows):
    run_id = uuid4().hex
    timestamp = datetime.now(timezone.utc).isoformat(timespec='seconds')
    with history_connection() as conn:
        conn.executemany('INSERT INTO predictions VALUES (?,?,?,?,?,?,?,?,?)',
            [(run_id,timestamp,m,r,z,x['Target'],float(x['Stacking']),
              float(x['Correction']),float(x['Final'])) for x in rows])

def show_table(df, hide_index=True):
    config = {str(k): st.column_config.NumberColumn(format="%.2f")
              for k in df.select_dtypes(include="number").columns}
    st.dataframe(df, column_config=config, hide_index=hide_index,
                 use_container_width=True)

TARGETS = ['ΔΔGadd/p','ΔΔGβ/-add','ΔΔGadd/-add','ΔΔGp/re']
CHART_LABELS = dict(zip(TARGETS, [
    'ΔΔG<sub>add/p</sub>', 'ΔΔG<sub>β/-add</sub>',
    'ΔΔG<sub>add/-add</sub>', 'ΔΔG<sub>p/re</sub>']))

def chart_layout(fig):
    fig.update_layout(
        height=390, margin=dict(l=65,r=20,t=25,b=65),
        xaxis=dict(title=None, tickmode='array', tickvals=TARGETS,
                   ticktext=[CHART_LABELS[t] for t in TARGETS],
                   tickangle=0, tickfont=dict(size=12)),
        yaxis=dict(title=dict(text='ΔΔG (kcal/mol)',font=dict(size=11)),
                   tickformat='.2f',tickfont=dict(size=11),zeroline=True,
                   rangemode='tozero'),
        barmode='group', hovermode='closest',
        legend=dict(orientation='h',y=-0.22),
    )
    st.plotly_chart(fig, use_container_width=True, config={'displaylogo':False})

def final_chart(df):
    fig = go.Figure(go.Bar(
        x=df['Target'], y=df['Final'], marker_color='#64748b',
        texttemplate='%{y:.2f}', textposition='outside', cliponaxis=False,
        customdata=[CHART_LABELS.get(t,t) for t in df['Target']],
        hovertemplate='%{customdata}<br>%{y:.2f} kcal/mol<extra></extra>',
        showlegend=False))
    chart_layout(fig)

def comparison_chart(subset, selected, run_labels):
    fig = go.Figure()
    for run_id in selected:
        rows = subset[subset.run_id == run_id].set_index('Target').reindex(TARGETS)
        fig.add_bar(name=run_labels[run_id], x=TARGETS, y=rows['Final'],
                    texttemplate='%{y:.2f}', textposition='outside',cliponaxis=False,
                    customdata=[CHART_LABELS[t] for t in TARGETS],
                    hovertemplate='%{customdata}<br>%{y:.2f} kcal/mol<extra>%{fullData.name}</extra>')
    chart_layout(fig)

if page=='Prediction History':
    st.header('Prediction History')
    # st.caption('All energies in kcal/mol · timestamps in UTC · successful combined predictions only')
    try:
        with history_connection() as conn:
            history = pd.read_sql_query('SELECT * FROM predictions ORDER BY timestamp DESC, run_id, rowid',conn)
    except Exception as e:
        st.error(f'Cannot read prediction history: {e}'); st.stop()
    if not history.empty:
        with st.expander('Clear prediction history'):
            st.warning('This permanently deletes all saved prediction records.')
            confirmed = st.checkbox('I confirm deletion of all history', key='confirm_clear_history')
            if st.button('Clear all history', disabled=not confirmed, key='clear_history'):
                try:
                    with history_connection() as conn:
                        conn.execute('DELETE FROM predictions')
                    st.session_state.pop('combined_result', None)
                    st.success('Prediction history cleared.')
                    st.rerun()
                except Exception as e:
                    st.error(f'Cannot clear prediction history: {e}')
    if history.empty:
        st.info('No predictions saved yet. Run a prediction first.'); st.stop()
    runs = history[['run_id','timestamp','Monomer','R','Z']].drop_duplicates('run_id')
    run_labels = {x.run_id:f'{x.timestamp} | {x.Monomer} / {x.R} / {x.Z} | {x.run_id[:8]}' for x in runs.itertuples()}
    selected = st.multiselect('Select predictions to compare',list(run_labels),default=list(run_labels)[:min(3,len(run_labels))],format_func=run_labels.get)
    subset = history[history.run_id.isin(selected)].copy()
    if not subset.empty:
        subset['Run'] = subset.run_id.map(run_labels)
        comparison = subset.pivot(index='Target',columns='Run',values='Final').reindex(['ΔΔGadd/p','ΔΔGβ/-add','ΔΔGadd/-add','ΔΔGp/re'])
        st.subheader('Final prediction comparison (kcal/mol)')
        comparison_chart(subset, selected, run_labels)
        with st.expander("Comparison table"):
            show_table(comparison, hide_index=False)
        st.subheader('Prediction details (kcal/mol)')
        show_table(subset.drop(columns=['run_id','Run']))
        st.download_button('Export selected predictions',subset.drop(columns=['Run']).to_csv(index=False,float_format='%.2f'),'selected_predictions.csv')
    st.download_button('Export all history',history.to_csv(index=False,float_format='%.2f'),'prediction_history.csv')
    st.stop()

if page=='New Structure Prediction':
    render_new_structure()
    st.stop()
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
    # Display the structure overview on the home page.
    structure_image = Path(__file__).resolve().with_name('structures.svg')

    if structure_image.is_file():
        st.image(str(structure_image), use_container_width=True)
    else:
        st.warning('Structure image not found: structures.tif')

    if not mon or not r_options or not z_options:
        st.error('No eligible samples. Check descriptor tables.'); st.stop()
    st.header('1. Select system')
    def preferred(options, fallback):
        return options.index(fallback) if fallback in options else 0
    a,b,c=st.columns(3)
    m=a.selectbox('Monomer',mon,index=preferred(mon,'1m'))
    r=b.selectbox('R-group',r_options,index=preferred(r_options,'z07-r24'))
    z=c.selectbox('Z-group',z_options,index=preferred(z_options,'zp26-r01'))
    MONOMER_SMILES = {
        'M1': 'C[CH]c1ccccc1',
        'M2': 'C[CH]C(=O)OC',
        'M3': 'C[CH]C(N)=O',
        'M4': 'C[C](C)C(=O)OC',
        'M5': 'C[C](C)C(N)=O',
        'M6': 'C[CH]OC(C)=O',
        'M7': 'C[CH]NC(C)=O',
    }
    match = re.fullmatch(r'(?:m(\d+)|(\d+)m)', m.strip(), re.I)
    monomer_key = 'M'+str(int(match.group(1) or match.group(2))) if match else m.upper()
    ms = MONOMER_SMILES.get(monomer_key, '')
    if not ms:
        ms = st.text_input('Monomer SMILES (unregistered monomer)',key='smiles_'+m)
    stem = m
    st.header('2. Upload Gaussian files')
    files=st.file_uploader('LOG / FCHK files',type=['log','fchk'],accept_multiple_files=True)
    # st.caption('Z07-R01 baseline is read from the project folder; no upload needed.')
    # st.caption(f'Monomer radical: {stem}.log / {stem}.fchk')
    # Accept the equivalent M1 / 1m naming convention without a second input.
    uploaded_names = {f.name.lower() for f in files}
    if not all(f'{stem.lower()}.{ext}' in uploaded_names for ext in ('log','fchk')):
        if all(f'{monomer_key.lower()}.{ext}' in uploaded_names for ext in ('log','fchk')):
            stem = monomer_key
    import raft_descriptor_extraction_frag as extractor
    rid,zid=group_id(r,'r'),group_id(z,'z')
    rs=st.text_input('R fragment SMILES') if f'R{rid}' not in extractor.R_FRAGMENTS else ''
    zs=st.text_input('Z fragment SMILES') if f'Z{zid}' not in extractor.Z_FRAGMENTS else ''
    st.header('3. Prediction')
    if st.button('Run prediction and correction',type='primary'):
        st.session_state.pop('combined_result',None)
        try:
            with st.spinner('Running stacking and OLS models...'):
                if not ms.strip():
                    raise ValueError('Monomer SMILES is required.')
                base=predict(m,r,z)
                corrections=run_corrections(files,r,z,ms,stem,rs,zs)
                rows=[]
                for label,value in base.items():
                    delta=corrections[label]['result']['prediction'] if label in corrections else 0.0
                    rows.append({'Target':label,'Stacking':value,'Correction':delta,'Final':value+delta})
                st.session_state.combined_result=(m,r,z,ms,stem,rows,corrections)
                try:
                    save_history(m,r,z,rows)
                except Exception as history_error:
                    st.warning(f'Prediction completed, but history could not be saved: {history_error}')
        except Exception as e: st.error(str(e))
    if 'combined_result' in st.session_state:
        mm,rr,zz,ss,rad,rows,corrections=st.session_state.combined_result
        st.caption(f'Last completed run: {mm} / {rr} / {zz}')
        df=pd.DataFrame(rows)
        for col,row in zip(st.columns(4),rows): col.metric(row['Target'],f"{row['Final']:.2f}")
        st.caption('ΔΔG (kcal/mol)')
        show_table(df)
        final_chart(df)
        st.download_button('Export predictions',df.assign(Monomer=mm,R=rr,Z=zz,SMILES=ss,Radical=rad).to_csv(index=False,float_format='%.2f'),'prediction.csv')
        for label,entry in corrections.items():
            for warning in entry['warnings']: st.warning(warning)
# elif page=='Descriptor database':
#
#     key=st.selectbox('Descriptor source',list(tables));
#     df=tables[key]; q=st.text_input('Search SampleName');
#     df=df[df.SampleName.astype(str).str.contains(q,case=False,regex=False)];
#     st.dataframe(df);
#     st.download_button('Export CSV',df.to_csv(index=False),'descriptors.csv')

elif page == 'Descriptor database':

    DISPLAY_NAMES = {
        'monomer_dft': 'monomer_PhysOrg',
        'monomer_rdkit': 'monomer_RDkit',
        'physical': 'RAFT_PhysOrg',
        'raft_rdkit': 'RAFT_RDkit'
    }

    key = st.selectbox(
        'Descriptor source',
        list(tables),
        format_func=lambda x: DISPLAY_NAMES.get(x, x)
    )

    df = tables[key]

    q = st.text_input('Search SampleName')

    df = df[
        df.SampleName.astype(str).str.contains(
            q, case=False, regex=False
        )
    ]

    st.dataframe(df)

    st.download_button(
        'Export CSV',
        df.to_csv(index=False),
        f'{DISPLAY_NAMES.get(key, key)}.csv'
    )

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
