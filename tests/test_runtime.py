"""Real-artifact integration tests: classification, novelty, explanations and exports."""
import io
import json
import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from agent import Helper,fmt
from inference import Analysis
from runtime import BASE, Monitor, fuse_predictions


@pytest.fixture(scope='module')
def monitor():
    return Monitor()


def test_two_stage_unknown_is_not_lost():
    assert fuse_predictions([0,0,4],[-20,1,-20],-10).tolist() == [5,0,4]


def test_entropy_is_not_formatted_as_percentage():
    assert fmt('id_entropy',3.5) == '3.500'
    assert fmt('id_123',.25) == '25.0%'


def test_saved_predictions_match_actual_inference(monitor):
    replay = monitor.load_replay()
    rng = np.random.default_rng(42)
    indices = rng.choice(len(replay['y_test']),200,replace=False)
    with threadpool_limits(limits=2):
        actual = monitor.predict(replay['X_test'][indices])
    assert np.array_equal(actual['predicted'],replay['pred_best'][indices])
    assert np.array_equal(actual['final'],replay['final'][indices])
    assert np.allclose(actual['gmm_score'],replay['gmm_ll'][indices],rtol=1e-4,atol=.05)


def test_explanation_baseline_is_training_only(monitor):
    with np.load(BASE/'demo_data/windows.npz') as d:
        expected = d['X_train'][d['y_train'] == 0].mean(0)
    helper = Helper(monitor=monitor)
    assert np.allclose(helper.norm_raw,expected)
    helper.y[:] = 4  # changing evaluation labels must not affect the explanation
    assert np.allclose(helper.norm_raw,expected)


def test_normal_and_unknown_reports_always_have_report_key(monitor,monkeypatch):
    helper = Helper(monitor=monitor)
    base = {'model_class':'Normal','model_confidence':.9,'gmm_unusual':False,'gmm_score':0,'gmm_threshold':-10}
    monkeypatch.setattr(helper,'tool_classify',lambda i:dict(base,final_class='Normal'))
    assert helper.investigate(0)['report'].startswith('No alert')
    monkeypatch.setattr(helper,'tool_classify',lambda i:dict(base,final_class='Unknown',gmm_unusual=True))
    report = helper.investigate(0)
    assert report['alert'] and report['attack'] == 'Unknown'
    assert 'unusual traffic' in report['report']
    json.dumps(report,allow_nan=False)


def test_helper_trace_is_per_investigation_and_index_checked(monitor):
    helper = Helper(monitor=monitor)
    replay = monitor.load_replay()
    index = int(np.flatnonzero(replay['pred_best'] == 4)[0])
    first = helper.investigate(index)
    second = helper.investigate(index)
    assert first['tools'] == second['tools']
    assert first['tools'] is not second['tools']
    with pytest.raises(ValueError,match='Window index'):
        helper.investigate(-1)


def test_synthetic_log_inference_and_binary_evaluation(monitor):
    table,summary,reports = Analysis(monitor).run(BASE/'examples/synthetic_can.csv','synthetic_can.csv',max_reports=2)
    assert len(table) == 29
    assert summary['messages'] == 1500
    assert summary['unwindowed_messages'] == 0
    assert summary['labels_supplied']
    assert sum(summary['binary_metrics'].values()) == 29
    assert len(reports) <= 2
    json.dumps(summary,allow_nan=False)
    json.dumps(reports,allow_nan=False)


def test_uploaded_labels_do_not_change_inference(monitor):
    raw = (BASE/'examples/synthetic_can.csv').read_text()
    analysis = Analysis(monitor)
    a,_,_ = analysis.run(io.StringIO(raw),max_reports=0)
    b,_,_ = analysis.run(io.StringIO(raw.replace(',T',',R')),max_reports=0)
    assert a['detection'].tolist() == b['detection'].tolist()
    assert np.array_equal(a['confidence'].to_numpy(),b['confidence'].to_numpy())


def test_short_segments_do_not_produce_cross_gap_windows(monitor):
    text = 'timestamp,can_id,dlc,data\n' + ''.join(f'{i*.001},123,1,00\n' for i in range(60))
    text += ''.join(f'{10+i*.001},123,1,00\n' for i in range(60))
    with pytest.raises(ValueError,match='No continuous segment'):
        Analysis(monitor).run(io.StringIO(text))


def test_supplied_cache_has_no_cross_partition_window_overlap():
    with np.load(BASE/'demo_data/windows.npz',allow_pickle=False) as data:
        metadata = np.concatenate([data[f'meta_{part}'] for part in ['train','val','test']])
        partitions = np.concatenate([np.full(len(data[f'meta_{part}']),i)
                                     for i,part in enumerate(['train','val','test'])])
    for source in range(5):
        rows = np.flatnonzero(metadata[:,0] == source)
        rows = rows[np.argsort(metadata[rows,1],kind='stable')]
        different = partitions[rows[1:]] != partitions[rows[:-1]]
        assert np.all(metadata[rows[:-1],2][different] < metadata[rows[1:],1][different])


def test_all_persisted_models_match_recorded_experiment_predictions():
    import joblib
    path = BASE/'results/validated_study/all_models.joblib'
    if not path.is_file():
        pytest.skip('Full model collection has not been exported in this environment.')
    collection = joblib.load(path)
    assert set(collection['models']) == {'M1','M2a','M2b','M3','M4','M5','M6','M7'}
    replay = Monitor(BASE/'results/validated_study').load_replay()
    indices = np.random.default_rng(42).choice(len(replay['y_test']),200,replace=False)
    X = replay['X_test'][indices]
    spaces = {'scaled':collection['scaler'].transform(X)}
    spaces['pca'] = collection['pca'].transform(spaces['scaled'])
    spaces['normal_pca'] = collection['gmm_pca'].transform(collection['gmm_scaler'].transform(X))
    with threadpool_limits(limits=2):
        for key,model in collection['models'].items():
            inputs = spaces[collection['model_inputs'][key]]
            if key == 'M7':
                assert np.allclose(model.score_samples(inputs),replay['gmm_ll'][indices],rtol=1e-4,atol=.05)
            else:
                assert np.array_equal(model.predict(inputs),replay['pred_'+key][indices])
