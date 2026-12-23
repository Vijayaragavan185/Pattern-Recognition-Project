"""Exercise the actual Streamlit app without opening or controlling a desktop browser."""
from pathlib import Path
import asyncio
import sys
import time
import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / 'src/app.py'


@pytest.fixture(autouse=True)
def offline_event_loop(monkeypatch):
    # AppTest only installs a non-running loop for this synchronous application.
    # BaseEventLoop avoids Windows' TCP socketpair creation in restricted runtimes;
    # no server, timer delivery or network behaviour is being simulated by these tests.
    monkeypatch.setattr(asyncio, 'new_event_loop', asyncio.BaseEventLoop)
    monkeypatch.setattr(sys, 'argv', [str(APP)])


def new_app():
    app = AppTest.from_file(str(APP),default_timeout=30).run()
    assert not app.exception
    assert not app.error
    return app


def button(app,label):
    return next(b for b in app.button if b.label == label)


def test_replay_step_pause_reset_and_recording_change():
    app = new_app()
    assert app.session_state['cursor'] == 0
    button(app,'Step one window').click().run()
    assert not app.exception
    assert app.session_state['cursor'] == 1
    button(app,'Pause').click().run()
    assert not app.session_state['playing']
    button(app,'Reset').click().run()
    assert app.session_state['cursor'] == 0
    app.selectbox(key='recording').set_value('Normal').run()
    assert not app.exception
    button(app,'Step one window').click().run()
    assert app.session_state['cursor'] == 1


@pytest.mark.parametrize('page',['Model evaluation','Digital twin','Project guide','Analyse a log'])
def test_all_pages_render(page):
    app = new_app()
    app.radio(key='workspace').set_value(page).run()
    assert not app.exception
    if page == 'Model evaluation':
        app.radio(key='results_source').set_value('Archived study').run()
        assert not app.exception
        assert len(app.warning) == 1
        if 'Updated comparison' in app.radio(key='results_source').options:
            app.radio(key='results_source').set_value('Updated comparison').run()
            assert not app.exception
            assert app.success
    if page == 'Analyse a log':
        button(app,'Analyse synthetic example').click().run()
        assert not app.exception
        assert app.session_state['analysis_result'][1]['windows'] == 29


def test_complete_short_replay():
    app = new_app()
    app.number_input[0].set_value(1).run()
    button(app,'Step one window').click().run()
    assert not app.exception
    assert app.success
    assert button(app,'Start / resume').disabled


def test_resume_advances_and_pause_preserves_position():
    app = new_app()
    button(app,'Start / resume').click().run()
    assert app.session_state['playing']
    app.session_state['last_tick'] = time.monotonic()-1
    app.run()
    assert app.session_state['cursor'] > 0
    button(app,'Pause').click().run()
    cursor = app.session_state['cursor']
    app.run()
    assert app.session_state['cursor'] == cursor


def test_unknown_novelty_alert_is_visible_in_replay():
    import numpy as np
    from runtime import Monitor
    from features import CLASSES
    replay = Monitor().load_replay()
    index = int(np.flatnonzero(replay['final'] == 5)[0])
    source = int(replay['meta_test'][index,0])
    rows = np.flatnonzero(replay['meta_test'][:,0] == source)
    rows = rows[np.argsort(replay['meta_test'][rows,1],kind='stable')]
    position = int(np.flatnonzero(rows == index)[0])
    app = new_app()
    app.selectbox(key='recording').set_value(CLASSES[source]).run()
    app.slider[0].set_value(position).run()
    button(app,'Step one window').click().run()
    assert not app.exception
    assert any(m.label == 'Unknown anomalies' and m.value == '1' for m in app.metric)
    assert app.warning
