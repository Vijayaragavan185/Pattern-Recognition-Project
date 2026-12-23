"""Vehicle Digital Twin dashboard. Run: python -m streamlit run src/app.py"""
import io
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import streamlit as st
from threadpoolctl import threadpool_limits

from agent import Helper
from features import CLASSES
from inference import Analysis
from runtime import BASE, LABELS, Monitor

st.set_page_config(page_title='Vehicle Digital Twin', page_icon='🚗', layout='wide')
# Paths resolve from this source file, independently of the working directory.
RESULTS = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 and not sys.argv[1].startswith('-') else BASE / 'results'
TWIN = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 and not sys.argv[2].startswith('-') else BASE / 'windows_twin.pkl'

st.markdown('''<style>
.block-container {padding-top:2rem; max-width:1440px;}
h1 {letter-spacing:-.045em; font-weight:750;}
[data-testid="stMetric"] {border:1px solid #dce3ee; border-radius:12px; padding:16px;}
[data-testid="stSidebar"] {border-right:1px solid #dce3ee;}
[data-testid="stMetricLabel"] {font-size:.85rem;}
</style>''', unsafe_allow_html=True)


@st.cache_resource
def load_artifacts(results_path, twin_path, modified):
    monitor = Monitor(results_path)
    replay = monitor.load_replay()
    helper = Helper(results_path, twin_path, monitor=monitor)
    return monitor, replay, helper


try:
    modified = tuple((RESULTS / name).stat().st_mtime_ns for name in ('model_bundle.joblib', 'predictions.npz')) + (TWIN.stat().st_mtime_ns,)
    monitor, replay, helper = load_artifacts(str(RESULTS), str(TWIN), modified)
except Exception as exc:
    st.title('Vehicle Digital Twin')
    st.error(f'The local demo needs preparation: {exc}')
    st.code('python src/prepare_demo.py --if-needed\npython -m streamlit run src/app.py', language='bash')
    st.stop()

with st.sidebar:
    st.markdown('### VEHICLE / DIGITAL TWIN')
    st.caption('CAN traffic · Pattern recognition · Evidence')
    page = st.radio('Workspace', ['Live monitor', 'Analyse a log', 'Model evaluation', 'Digital twin', 'Project guide'], key='workspace')
    st.divider()
    st.caption('MODEL READY')
    st.write(type(monitor.clf).__name__)
    st.caption(f'{len(monitor.names)} features · {len(helper.twin.known)} known CAN IDs')
    st.caption('Offline replay and file analysis. No vehicle connection is active.')

st.title('Vehicle Digital Twin')
st.caption('CAN-bus intrusion detection with a statistical normal-traffic twin and an evidence-based alert helper.')
if page != 'Live monitor':
    st.session_state.playing = False


def replay_table(indices):
    indices = np.asarray(indices, dtype=int)
    return pd.DataFrame({'window': indices, 'start_s': replay['meta_test'][indices,1],
        'end_s': replay['meta_test'][indices,2],
        'classifier': [CLASSES[int(i)] for i in replay['pred_best'][indices]],
        'detection': [LABELS[int(i)] for i in replay['final'][indices]],
        'confidence': replay['confidence'][indices], 'novelty_score': replay['gmm_ll'][indices]})


def show_report(report):
    (st.warning if report['alert'] else st.info)(report['report'])
    if report.get('evidence'):
        evidence = pd.DataFrame(report['evidence'])[['meaning','value','normal_average','direction']]
        st.dataframe(evidence, hide_index=True, width='stretch')
    with st.expander('Investigation details and tool trace'):
        st.json(report)
    st.download_button('Download investigation JSON', json.dumps(report, indent=2, allow_nan=False),
                       file_name=f"window_{report['window']}_investigation.json", mime='application/json')


def live_monitor():
    st.subheader('Replay the held-out test recordings')
    st.caption('Each point represents 100 CAN messages with a 50-message stride. An alert window is not a separate attack episode.')
    left, middle, right = st.columns([2,2,1])
    source = left.selectbox('Recording', CLASSES, index=1, key='recording')
    rows = np.flatnonzero(replay['meta_test'][:,0] == CLASSES.index(source))
    rows = rows[np.argsort(replay['meta_test'][rows,1], kind='stable')]
    if not len(rows):
        st.info('No test windows for this recording.')
        return
    max_show = min(2000, len(rows))
    count = middle.number_input('Windows to replay', min_value=1, max_value=max_show, value=min(300,max_show), step=1)
    speed = right.select_slider('Windows / second', options=[1,2,5,10,20,50], value=10)
    offset = st.slider('Start position in recording', min_value=0, max_value=max(1,len(rows)-1), value=0)
    show_truth = st.checkbox('Show ground truth for comparison', value=False)
    signature = (source, int(count), int(offset), modified)
    if st.session_state.get('replay_signature') != signature:
        st.session_state.replay_signature = signature
        st.session_state.cursor = 0
        st.session_state.playing = False
    selected = rows[offset:offset+count]
    if not len(selected):
        st.info('No windows at this position.')
        return
    st.caption(f'{len(rows):,} available windows · {len(selected):,} selected · detections include Unknown novelty alerts')

    @st.fragment(run_every=.5)
    def player():
        def resume():
            st.session_state.playing = True
            st.session_state.last_tick = time.monotonic()
        def pause():
            st.session_state.playing = False
        def step():
            pause()
            st.session_state.cursor = min(st.session_state.cursor+1, len(selected))
        def reset():
            pause()
            st.session_state.cursor = 0
        controls = st.columns(4)
        controls[0].button('Start / resume', type='primary', on_click=resume,
                           disabled=st.session_state.cursor >= len(selected))
        controls[1].button('Pause', on_click=pause)
        controls[2].button('Step one window', on_click=step,
                           disabled=st.session_state.cursor >= len(selected))
        controls[3].button('Reset', on_click=reset)
        if st.session_state.playing:
            now = time.monotonic()
            elapsed = now - st.session_state.get('last_tick', now)
            advance = int(elapsed*speed)
            if advance:
                st.session_state.cursor = min(st.session_state.cursor+advance, len(selected))
                st.session_state.last_tick = now
            if st.session_state.cursor == len(selected):
                st.session_state.playing = False
        consumed = selected[:st.session_state.cursor]
        final = replay['final'][consumed]
        a,b,c,d = st.columns(4)
        a.metric('Processed windows', f'{len(consumed):,} / {len(selected):,}')
        b.metric('Alert windows', f'{int((final != 0).sum()):,}')
        c.metric('Unknown anomalies', f'{int((final == 5).sum()):,}')
        current = LABELS[int(final[-1])] if len(final) else 'Ready'
        d.metric('Current detection', current)
        st.progress(len(consumed)/len(selected))
        if not len(consumed):
            st.info('Start the replay or step through one window at a time. Use the start-position slider to seek.')
            return
        plot = pd.DataFrame({'Detection': final}, index=np.arange(1,len(consumed)+1))
        if show_truth:
            plot['Ground truth'] = replay['y_test'][consumed]
        st.line_chart(plot, height=260)
        st.caption('0 Normal · 1 DoS · 2 Fuzzy · 3 Gear · 4 RPM · 5 Unknown. Replay speed is simulated, not measured vehicle latency.')
        alerts = consumed[final != 0]
        table = replay_table(consumed)
        st.markdown('#### Recent detections')
        st.dataframe(table.tail(15), hide_index=True, width='stretch')
        if len(alerts):
            index = st.selectbox('Investigate an alert window', alerts[::-1].tolist(),
                format_func=lambda i: f"Window {i} · {LABELS[int(replay['final'][i])]} · {replay['meta_test'][i,1]:.3f}s")
            with threadpool_limits(limits=2):
                show_report(helper.investigate(int(index)))
        st.download_button('Download replay CSV', table.to_csv(index=False), 'replay_predictions.csv', 'text/csv')
        if len(consumed) == len(selected):
            st.success(f'Replay complete: {len(alerts):,} alert windows in {len(consumed):,} windows.')
        elif not st.session_state.playing:
            st.caption('Replay paused. Resume, step, or reset at any time.')
    player()


def analyse_log():
    st.subheader('Analyse a CAN recording')
    st.write('Upload a log or run the included synthetic example. Predictions use the training twin; supplied labels are used only for evaluation.')
    st.caption('Supported: HCRL CSV, HCRL text, header CSV, candump. Standard 11-bit IDs, DLC 0–8. Maximum upload: 10 MB.')
    with st.expander('CSV format and example'):
        st.code('timestamp,can_id,dlc,data\n0.000,316,8,0011223344556677\n0.010,316,8,0011223344556677', language='csv')
        st.caption('CAN IDs and bytes are hexadecimal. Timestamps are seconds. Add optional flag=R/T or 0/1 for binary evaluation.')
        st.download_button('Download synthetic sample', (BASE/'examples/synthetic_can.csv').read_bytes(), 'synthetic_can.csv', 'text/csv')
    uploaded = st.file_uploader('Choose recording', type=['csv','txt','log'])
    sample = st.button('Analyse synthetic example')
    run = st.button('Analyse uploaded log', type='primary', disabled=uploaded is None)
    if uploaded is not None and st.session_state.get('upload_name') != (uploaded.name, uploaded.size):
        st.session_state.pop('analysis_result', None)
        st.session_state.upload_name = (uploaded.name, uploaded.size)
    if sample or run:
        try:
            if run and uploaded.size > 10*1024*1024:
                raise ValueError('File exceeds 10 MB. Use the command-line analyser for larger recordings.')
            source = BASE/'examples/synthetic_can.csv' if sample else io.BytesIO(uploaded.getvalue())
            filename = 'synthetic_can.csv' if sample else uploaded.name
            with st.spinner('Extracting windows and investigating detections…'):
                st.session_state.analysis_result = Analysis(monitor,TWIN).run(source, filename)
        except (ValueError, OSError, KeyError, UnicodeError, pd.errors.ParserError) as exc:
            st.session_state.pop('analysis_result',None)
            st.error(f'Cannot analyse this recording: {exc}')
    if 'analysis_result' not in st.session_state:
        return
    table, summary, reports = st.session_state.analysis_result
    if summary['filename'] == 'synthetic_can.csv':
        st.info('Synthetic input demonstrates the workflow. It is not evidence of detection accuracy on a real vehicle.')
    a,b,c = st.columns(3)
    a.metric('Messages', f"{summary['messages']:,}")
    b.metric('Windows analysed', f"{summary['windows']:,}")
    c.metric('Alert windows', f"{summary['alert_windows']:,}")
    st.dataframe(table, hide_index=True, width='stretch')
    if summary['unwindowed_messages']:
        st.caption(f"{summary['unwindowed_messages']} messages were outside complete windows, including short segments and trailing messages.")
    cols = st.columns(3)
    cols[0].download_button('Download predictions CSV', table.to_csv(index=False), 'predictions.csv','text/csv')
    cols[1].download_button('Download summary JSON', json.dumps(summary,indent=2,allow_nan=False),'summary.json','application/json')
    cols[2].download_button('Download alert reports', json.dumps(reports,indent=2,allow_nan=False),'alerts.json','application/json')
    if reports:
        index = st.selectbox('Alert investigation', range(len(reports)),format_func=lambda i:f"Window {reports[i]['window']} · {reports[i]['attack']}")
        show_report(reports[index])
    with st.expander('Analysis summary'):
        st.json(summary)


def evaluation():
    st.subheader('Model evaluation')
    sources = ['Current demo run','Archived study']
    updated = RESULTS/'validated_study/results.json'
    if updated.is_file():
        sources.insert(1, 'Updated comparison')
    mode = st.radio('Results source',sources, horizontal=True, key='results_source')
    if mode == 'Current demo run':
        path = RESULTS/'demo_metrics.json'
        if not path.is_file():
            st.info('No demo metrics file here. Select Archived study for the full experiment results.')
            return
        metrics = json.loads(path.read_text(encoding='utf-8'))
        st.caption(metrics['source'])
        a,b,c = st.columns(3)
        a.metric('Classifier accuracy',f"{metrics['accuracy']:.3%}")
        b.metric('Classifier macro-F1',f"{metrics['macro_f1']:.3%}")
        c.metric('Test windows',f"{metrics['test_windows']:,}")
        st.dataframe(pd.DataFrame(metrics['confusion'],index=CLASSES,columns=CLASSES),width='stretch')
        st.caption('Confusion matrix: rows are actual classes; columns are classifier predictions.')
        rates = pd.DataFrame({'System':['Classifier','Classifier + novelty'],
            'Normal windows flagged':[metrics['classifier_false_alarm_rate'],metrics['two_stage_false_alarm_rate']],
            'Attack windows flagged':[metrics['classifier_attack_detection_rate'],metrics['two_stage_attack_detection_rate']]})
        st.dataframe(rates,hide_index=True,width='stretch')
        st.caption('Rates above are fractions (0–1). Adding novelty detection changes the false-alarm/detection trade-off. Unknown is an anomaly, not a proven new attack.')
        with st.expander('Runtime provenance and full metrics'):
            st.json(metrics)
        st.download_button('Download current metrics',path.read_bytes(),'demo_metrics.json','application/json')
    else:
        path = updated if mode == 'Updated comparison' else RESULTS/'results.json'
        if not path.is_file():
            st.info('No archived study results in this directory.')
            return
        data = json.loads(path.read_text(encoding='utf-8'))
        if 'selection_basis' not in data:
            st.warning('Historical study: its best model was ranked using test scores. This is descriptive, not an unbiased model-selection result. The updated training pipeline selects by validation macro-F1.')
        else:
            st.success(f"Selected by validation macro-F1: {data['models'][data['best_model']]['label']}.")
        rows = [{'Model':v['label'],'Validation macro-F1':v.get('validation_macro_f1'),
                 'Test macro-F1':v.get('macro_f1'), 'False alarm rate':v['false_alarm_rate'],
                 'Attack detection rate':v['attack_detection_rate'], 'Prediction ms/window':v['predict_ms_per_window']}
                for v in data['models'].values()]
        st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
        st.caption('LDA and QDA are separate estimators within one discriminant-analysis family; GMM performs binary novelty detection.')
        st.download_button('Download study results',path.read_bytes(),
                           'validated_study.json' if mode == 'Updated comparison' else 'study_results.json','application/json')


def twin_browser():
    st.subheader('Explore the normal-traffic twin')
    st.write('The twin stores each known CAN ID’s normal period, traffic share, and byte ranges. It is a statistical model of CAN behaviour.')
    twin = helper.twin
    st.caption('The supplied demo uses the bundled frozen twin. The updated raw-data builder learns all twin statistics from normal training messages only.')
    rows = [{'CAN ID':f'0x{int(cid):03X}','Normal period (ms)':1000*twin.period[cid],
             'Normal share (%)':100*twin.p_id[cid]} for cid in twin.known]
    st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
    cid = st.selectbox('Inspect CAN ID',twin.known.tolist(),format_func=lambda i:f'0x{i:03X}')
    st.json(twin.describe(int(cid)))
    st.dataframe(pd.DataFrame({'Byte':range(8),'Minimum':twin.lo[cid],'Maximum':twin.hi[cid]}),hide_index=True)
    st.caption('Byte -1 means absent. CAN-ID semantics vary by vehicle; IDs here are not universal signal definitions.')


def guide():
    st.subheader('Project guide')
    st.markdown('''1. **Train:** split recordings chronologically before windowing; learn the twin and preprocessing from training traffic.
2. **Detect:** classify 100-message windows as Normal, DoS, Fuzzy, Gear or RPM.
3. **Check novelty:** when the classifier says Normal but the GMM score is below its threshold, show Unknown.
4. **Investigate:** compare features with normal training windows, inspect excess CAN-ID share, and produce a traceable report.
5. **Review:** replay held-out data, analyse new logs, and export findings.''')
    st.info('This is a research prototype for offline recordings. It does not connect to a physical vehicle or control vehicle functions.')
    st.write('Reports use deterministic templates by default. Optional local Ollama rewrites the supplied evidence and falls back to a template if unavailable.')
    st.caption('Scope: one dataset/vehicle; overlapping-window observations are correlated. Performance on these recordings does not establish real-world generalisation.')
    st.code('python src/prepare_demo.py --if-needed\npython -m streamlit run src/app.py\npython src/inference.py examples/synthetic_can.csv\npython -m pytest -q', language='bash')


if page == 'Live monitor':
    live_monitor()
elif page == 'Analyse a log':
    analyse_log()
elif page == 'Model evaluation':
    evaluation()
elif page == 'Digital twin':
    twin_browser()
else:
    guide()
