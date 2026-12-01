"""Interactive inference on the packaged validation sample."""
from time import monotonic

import pandas as pd
import streamlit as st

from Support.frontend.service import FrontendError

INTERVAL = 0.8


def _state(model_key):
    state = st.session_state.get('_replay')
    if state is None or state['model'] != model_key:
        state = dict(model=model_key, records=[], running=False, due=0.0, error=None)
        st.session_state['_replay'] = state
        st.session_state.pop('replay_inspect', None)
    return state


def _advance(api, state, total):
    if len(state['records']) >= total:
        return
    state['error'] = None
    try:
        record = api.predict_record(state['model'], len(state['records']))
    except FrontendError as exc:
        state['error'] = str(exc)
        state['running'] = False
        return
    state['records'].append(record)
    state['running'] = state['running'] and len(state['records']) < total
    state['due'] = monotonic() + INTERVAL


def _table(records):
    rows = []
    for record in records:
        prediction = record.frame.iloc[0]
        rows.append({
            'Record': int(prediction['row_index']) + 1,
            'Alert': 'Flagged' if prediction['class_name'] != 'BenignTraffic' else '',
            'Predicted class': prediction['class_name'],
            'Prediction (ms)': record.inference_ms,
        })
    return pd.DataFrame(rows)


def _inspect(records):
    index = st.selectbox(
        'Inspect record', range(len(records)), format_func=lambda n: str(n + 1), key='replay_inspect',
    )
    record = records[index]
    scores = record.frame.iloc[0]
    predicted_id = int(scores['class_id'])
    ranking = sorted(
        range(len(record.class_names)),
        key=lambda n: (n != predicted_id, -scores[f'probability_{n}'], n),
    )[:3]
    st.dataframe(
        {'Class': [record.class_names[n] for n in ranking],
         'Model score': [scores[f'probability_{n}'] for n in ranking]},
        hide_index=True, width='stretch',
        column_config={'Model score': st.column_config.NumberColumn(format='%.4f')},
    )
    with st.expander('Prepared inputs'):
        st.dataframe(
            record.feature_preview.T.reset_index().set_axis(['Feature', 'Value'], axis=1),
            hide_index=True, width='stretch',
        )


def show(api, model_key):
    st.header('Traffic replay')
    if model_key is None:
        st.info('Choose a saved model to start replay.')
        return
    try:
        summary = api.demo_summary()
    except FrontendError as exc:
        st.error(str(exc))
        return
    total = summary['records']
    st.caption(f'Recorded features · {total} unlabeled validation records · CPU')
    state = _state(model_key)
    start, pause, step, reset = st.columns(4)
    if reset.button('Reset', width='stretch', key='replay_reset'):
        st.session_state.pop('_replay')
        st.rerun()
    complete = len(state['records']) >= total
    if pause.button('Pause', width='stretch', disabled=not state['running'], key='replay_pause'):
        state['running'] = False
        st.rerun()
    if start.button('Start replay', width='stretch', type='primary',
                    disabled=state['running'] or complete, key='replay_start'):
        state['running'] = True
        _advance(api, state, total)
        st.rerun()
    if step.button('Next record', width='stretch',
                   disabled=state['running'] or complete, key='replay_step'):
        _advance(api, state, total)
        st.rerun()

    @st.fragment(run_every=INTERVAL if state['running'] else None)
    def monitor():
        if state['running'] and monotonic() >= state['due']:
            _advance(api, state, total)
            if not state['running']:
                st.rerun()
        if state['error']:
            st.error(state['error'])
        records = state['records']
        status = 'Running' if state['running'] else 'Paused' if records else 'Ready'
        if len(records) == total:
            status = 'Complete'
        if state['error']:
            status = 'Stopped'
        st.markdown(f'**{status}** · {len(records)} of {total} records')
        if not records:
            return
        if records[0].testing_only:
            st.warning('Testing-only model or synthetic input.')
        table = _table(records)
        traffic, inspector = st.columns([3, 2])
        with traffic:
            st.caption(f'{table["Alert"].eq("Flagged").sum()} flagged · prediction time covers the inference call, including batching')
            st.dataframe(
                table.iloc[::-1], hide_index=True, width='stretch',
                column_config={'Prediction (ms)': st.column_config.NumberColumn(format='%.2f')},
            )
        with inspector:
            _inspect(records)
            st.caption('Scores are model rankings. This sample has no answer labels.')

    monitor()
