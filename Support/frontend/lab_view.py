"""Streamlit display for the controlled sensor gateway demonstration."""
from collections import deque
from time import monotonic

import streamlit as st

from Support.frontend import sensor_lab

INTERVAL = 1.0
HISTORY = 60


def _record(state, *, registered):
    try:
        reading = sensor_lab.observe_reading(registered=registered)
    except (RuntimeError, ValueError) as exc:
        state['error'] = str(exc)
        state['running'] = False
        return
    state['error'] = None
    state['count'] += 1
    state['rows'].append((state['count'], reading))
    if reading.verdict == 'alert':
        state['alerts'] += 1
    state['due'] = monotonic() + INTERVAL


def show():
    st.header('Live sensor lab')
    st.caption('Simulated temperature sensor · local UDP · gateway device-ID rule')
    if '_lab' not in st.session_state:
        st.session_state['_lab'] = dict(
            rows=deque(maxlen=HISTORY), running=False, due=0.0, error=None, count=0, alerts=0,
        )
    state = st.session_state['_lab']
    start, pause, simulate, reset = st.columns([1, 1, 2, 1])
    if reset.button('Clear log', key='lab_reset', width='stretch'):
        st.session_state.pop('_lab')
        st.session_state.pop('lab_inspect', None)
        st.rerun()
    if pause.button('Pause sensor', width='stretch', disabled=not state['running'], key='lab_pause'):
        state['running'] = False
        st.rerun()
    if start.button('Start sensor', width='stretch', type='primary',
                    disabled=state['running'], key='lab_start'):
        state['running'] = True
        _record(state, registered=True)
        st.rerun()
    if simulate.button('Send unregistered reading', width='stretch', key='lab_unknown'):
        _record(state, registered=False)
        st.rerun()

    @st.fragment(run_every=INTERVAL if state['running'] else None)
    def monitor():
        if state['running'] and monotonic() >= state['due']:
            _record(state, registered=True)
            if not state['running']:
                st.rerun()
        if state['error']:
            st.error(state['error'])
        status = 'Sensor sending' if state['running'] else 'Sensor paused'
        alert_label = 'alert' if state['alerts'] == 1 else 'alerts'
        st.markdown(f"**{status}** · {state['count']} received · {state['alerts']} {alert_label}")
        traffic, details = st.columns([3, 2])
        rows = list(reversed(state['rows']))
        with traffic:
            if rows:
                table = [
                    {'Reading': number, 'Received (UTC)': reading.timestamp.strftime('%H:%M:%S.%f')[:-3],
                     'Device ID': reading.device_id, 'Temperature (°C)': reading.temperature_c,
                     'Decision': 'Alert' if reading.verdict == 'alert' else 'Accepted'}
                    for number, reading in rows
                ]
                st.dataframe(table, hide_index=True, width='stretch')
            else:
                st.caption('Start the sensor or send a single unregistered reading.')
        with details:
            st.write(f'**Allowed ID** {sensor_lab.REGISTERED_DEVICE_ID}')
            st.caption('Device IDs are self-reported. The lab checks the gateway’s allowlist.')
            flagged = [number for number, reading in rows if reading.verdict == 'alert']
            if flagged:
                if st.session_state.get('lab_inspect') not in flagged:
                    st.session_state['lab_inspect'] = flagged[0]
                index = st.selectbox('Inspect alert', flagged, key='lab_inspect')
                reading = next(reading for number, reading in rows if number == index)
                st.warning(reading.alert_reason)
                st.write(f'{reading.device_id} · {reading.elapsed_ms:.2f} ms including local delivery and gateway check')
            st.caption(f'Log keeps the most recent {HISTORY} readings.')

    monitor()
