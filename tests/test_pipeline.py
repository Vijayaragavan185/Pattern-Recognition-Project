"""Tests for malformed logs, DLC placement, chronological splits and twin leakage."""
import io
import numpy as np
import pytest

from features import DigitalTwin, WIN, split_file, window_features
from parse_data import KEYS, parse_attack_csv, parse_recording, validate_recording


def recording(n=1000, flag=None):
    return dict(ts=np.arange(n)*.001, cid=np.full(n,0x123,dtype=int), dlc=np.full(n,8,dtype=int),
                data=np.tile(np.arange(8),(n,1)), flag=np.zeros(n,dtype=int) if flag is None else flag)


def test_short_dlc_flag_is_read_immediately_after_payload():
    d = dict(zip(KEYS,parse_attack_csv(io.StringIO('1.0,0123,2,AA,BB,T\n1.1,0123,0,R\n1.2,0123,8,00,01,02,03,04,05,06,07,R\n'))))
    assert d['flag'].tolist() == [1,0,0]
    assert d['data'][0].tolist() == [170,187,-1,-1,-1,-1,-1,-1]
    assert d['data'][1].tolist() == [-1]*8


@pytest.mark.parametrize('text',[
    'timestamp,can_id,dlc,data\n0,123,9,000000000000000000\n',
    'timestamp,can_id,dlc,data\n0,800,1,00\n',
    'timestamp,can_id,dlc,data\nnan,123,1,00\n',
    'timestamp,can_id,dlc,data\n0,123,2,00\n',
    '0,123,1,GG,R\n', '0,123,1,00,X\n', '',
    '(0.1) can0 123##100\n',
    'Timestamp: 0.1 ID: 123 000 DLC: 2 00\n',
])
def test_malformed_input_rejected(text):
    with pytest.raises((ValueError,TypeError)):
        parse_recording(io.StringIO(text))


def test_header_csv_is_sorted_and_labels_are_optional():
    d, labelled = parse_recording(io.StringIO('timestamp,can_id,dlc,data\n2,123,1,AA\n1,123,1,BB\n'))
    assert not labelled
    assert d['ts'].tolist() == [1,2]
    assert d['data'][:,0].tolist() == [187,170]


def test_hcrl_text_and_candump():
    for text in ['Timestamp: 0.1 ID: 0123 000 DLC: 2 AA BB\n','(0.1) can0 123#AABB\n']:
        d, labelled = parse_recording(io.StringIO(text))
        assert not labelled
        assert d['cid'][0] == 0x123
        assert d['data'][0,:2].tolist() == [170,187]


def test_training_twin_period_never_uses_injected_predecessor():
    d = recording(6, np.array([0,1,0,1,0,0]))
    d['ts'] = np.array([0,.009,.010,.019,.020,.030])
    d['data'][d['flag'] == 1] = 255
    twin = DigitalTwin().fit([d])
    assert twin.period[0x123] == pytest.approx(.01)
    assert twin.hi[0x123].tolist() == list(range(8))
    assert twin.describe(0x800)['known'] is False


def test_time_splits_are_disjoint_and_do_not_cut_attack_episode():
    flags = np.zeros(10000,dtype=int)
    flags[6800:7400] = 1
    flags[8400:8800] = 1
    d = recording(10000,flags)
    splits = split_file(d)
    sets = {part:set(np.concatenate([s['ts'] for s in segments])) for part,segments in splits.items()}
    assert sets['train'].isdisjoint(sets['val'])
    assert sets['train'].isdisjoint(sets['test'])
    assert sets['val'].isdisjoint(sets['test'])
    for start,end in [(6800,7400),(8400,8800)]:
        episode = set(d['ts'][start:end])
        assert sum(bool(episode & times) for times in sets.values()) == 1


def test_continuous_attack_to_eof_is_not_split_or_duplicated():
    d = recording(1000,np.ones(1000,dtype=int))
    splits = split_file(d)
    assert len(splits['train']) == 1
    assert len(splits['train'][0]['ts']) == 1000
    assert splits['val'] == splits['test'] == []


def test_features_are_finite_and_labels_cannot_change_features():
    d = recording(250)
    twin = DigitalTwin().fit([d])
    X,names,meta = window_features(d,twin)
    changed = dict(d,flag=np.ones(250,dtype=int))
    other,other_names,other_meta = window_features(changed,twin)
    assert np.array_equal(X,other)
    assert names == other_names
    assert np.isfinite(X).all()
    assert not meta['has_attack'].any() and other_meta['has_attack'].all()
    assert X.shape == (4,22)  # 21 base features + one known-ID histogram feature


def test_short_recording_and_no_normal_twin_fail_clearly():
    d = recording(WIN-1)
    twin = DigitalTwin().fit([d])
    with pytest.raises(ValueError,match='At least'):
        window_features(d,twin)
    with pytest.raises(ValueError,match='normal messages'):
        DigitalTwin().fit([recording(100,np.ones(100,dtype=int))])


def test_unordered_recording_is_rejected_by_builder_validation():
    d = recording(100)
    d['ts'][0] = 10
    with pytest.raises(ValueError,match='chronological'):
        validate_recording(d)


def test_complete_raw_array_to_feature_dataset_build(tmp_path):
    from build_dataset import main
    parsed = tmp_path / 'parsed'
    parsed.mkdir()
    for class_id, name in enumerate(['Normal','DoS','Fuzzy','Gear','RPM']):
        d = recording(14000)
        if class_id:
            for start in range(500,14000,1000):
                d['flag'][start:start+150] = 1
            d['data'][d['flag'] == 1] = 100+class_id
        np.savez_compressed(parsed / f'{name}.npz',**d)
    output = tmp_path / 'features/windows.npz'
    main(parsed,output)
    assert output.with_name('windows_twin.pkl').is_file()
    assert output.with_name('windows_twin_arrays.npz').is_file()
    with np.load(output,allow_pickle=False) as dataset:
        for part in ['train','val','test']:
            assert np.unique(dataset[f'y_{part}']).tolist() == list(range(5))
            assert np.isfinite(dataset[f'X_{part}']).all()
        for source in range(5):
            train = dataset['meta_train'][dataset['meta_train'][:,0] == source]
            validation = dataset['meta_val'][dataset['meta_val'][:,0] == source]
            test = dataset['meta_test'][dataset['meta_test'][:,0] == source]
            assert train[:,2].max() < validation[:,1].min()
            assert validation[:,2].max() < test[:,1].min()
