"""Prepare portable local demo artifacts from the supplied, frozen feature cache.

The archived study results are not overwritten. Runtime measurements live in demo_metrics.json.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import pickle
import time

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.mixture import GaussianMixture
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from features import DigitalTwin
from runtime import BASE, SCHEMA_VERSION, Monitor, environment, fuse_predictions

SEED = 42
TWIN_KEYS = ('known', 'period', 'lo', 'hi', 'is_known', 'p_id', 'hist_ids')
ARTIFACTS = ('results/model_bundle.joblib', 'results/predictions.npz', 'windows_twin.pkl',
             'results/demo_metrics.json')


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(base=BASE):
    names = ['demo_data/windows.npz', 'demo_data/twin_arrays.npz', 'src/prepare_demo.py',
             'src/runtime.py', 'src/features.py']
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode())
        with open(base / name, 'rb') as source:
            for chunk in iter(lambda: source.read(1024*1024), b''):
                digest.update(chunk)
    return digest.hexdigest()


def check_ready(base=BASE):
    try:
        manifest = json.loads((base / 'results/demo_manifest.json').read_text())
        if manifest['fingerprint'] != fingerprint(base) or manifest['environment'] != environment():
            return False
        if any(manifest['artifact_hashes'].get(name) != file_hash(base/name) for name in ARTIFACTS):
            return False
        monitor = Monitor(base / 'results')
        monitor.load_replay()
        with open(base / 'windows_twin.pkl', 'rb') as f:
            twin = pickle.load(f)
        return len(twin.hist_ids) + 21 == len(monitor.names)
    except (OSError, ValueError, KeyError, EOFError, ImportError, AttributeError,
            pickle.UnpicklingError, TypeError, IndexError):
        return False


def _atomic_json(path, content):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(content, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)


def main(base=BASE):
    started = time.perf_counter()
    res = base / 'results'
    res.mkdir(exist_ok=True)
    with np.load(base / 'demo_data/windows.npz', allow_pickle=False) as data:
        Xtr, ytr, Xva, yva, Xte, yte = (data[k] for k in ('X_train','y_train','X_val','y_val','X_test','y_test'))
        meta = data['meta_test']
        names = data['feature_names'].tolist()
    for part, X, y in [('train', Xtr, ytr), ('validation', Xva, yva), ('test', Xte, yte)]:
        if not np.isfinite(X).all() or len(X) != len(y) or len(np.unique(y)) != 5:
            raise ValueError(f'Invalid {part} feature cache.')
    print(f'Loaded {len(ytr):,} training / {len(yva):,} validation / {len(yte):,} test windows.', flush=True)
    scaler = StandardScaler().fit(Xtr)
    Str, Sva, Ste = (scaler.transform(X) for X in (Xtr, Xva, Xte))
    pca = PCA(n_components=.95, random_state=SEED).fit(Str)
    print('Training MLP (64, 32); stopping on training loss, no random internal holdout.', flush=True)
    clf = MLPClassifier((64, 32), early_stopping=False, max_iter=100,
                        n_iter_no_change=12, random_state=SEED).fit(Str, ytr)
    pred = clf.predict(Ste)
    val_f1 = float(f1_score(yva, clf.predict(Sva), average='macro', labels=range(5)))
    normal = Xtr[ytr == 0]
    print('Fitting separate novelty preprocessing on normal training windows only.', flush=True)
    gmm_scaler = StandardScaler().fit(normal)
    gmm_pca = PCA(n_components=.95, random_state=SEED).fit(gmm_scaler.transform(normal))
    Gn = gmm_pca.transform(gmm_scaler.transform(normal))
    Gva = gmm_pca.transform(gmm_scaler.transform(Xva[yva == 0]))
    gmm = GaussianMixture(2, covariance_type='full', random_state=SEED).fit(Gn)
    threshold = float(np.percentile(gmm.score_samples(Gva), 1))
    scores = gmm.score_samples(gmm_pca.transform(gmm_scaler.transform(Xte)))
    final = fuse_predictions(pred, scores, threshold)
    confidence = clf.predict_proba(Ste).max(axis=1)
    bundle = {'schema_version': SCHEMA_VERSION, 'environment': environment(),
        'scaler': scaler, 'pca': pca, 'clf': clf, 'clf_key': 'M6', 'clf_uses_pca': False,
        'gmm': gmm, 'gmm_scaler': gmm_scaler, 'gmm_pca': gmm_pca, 'gmm_thr': threshold,
        'feature_names': names, 'normal_mean': normal.mean(0), 'normal_std': normal.std(0),
        'selection': 'Fixed demo MLP architecture; test data never used for selection.',
        'feature_provenance': 'Supplied frozen feature cache; raw HCRL recordings absent.'}
    with np.load(base / 'demo_data/twin_arrays.npz', allow_pickle=False) as arrays:
        twin = DigitalTwin()
        for key in TWIN_KEYS:
            setattr(twin, key, arrays[key])
    twin_temp = base / 'windows_twin.pkl.tmp'
    with twin_temp.open('wb') as f:
        pickle.dump(twin, f)
    bundle_temp = res / 'model_bundle.joblib.tmp'
    joblib.dump(bundle, bundle_temp, compress=3)
    replay_temp = res / 'predictions.tmp.npz'
    np.savez_compressed(replay_temp, y_test=yte, meta_test=meta, X_test=Xte, pred_best=pred,
        pred_M6=pred, gmm_ll=scores, gmm_thr=threshold, confidence=confidence, final=final)
    for source, target in [(twin_temp, base / 'windows_twin.pkl'),
                           (bundle_temp, res / 'model_bundle.joblib'), (replay_temp, res / 'predictions.npz')]:
        os.replace(source, target)
    metrics = {'created_utc': datetime.now(timezone.utc).isoformat(), 'environment': environment(),
        'source': 'Frozen supplied feature cache; runtime retraining, not the archived study.',
        'model': 'MLP (64, 32)', 'validation_macro_f1': val_f1,
        'accuracy': float(accuracy_score(yte, pred)),
        'macro_f1': float(f1_score(yte, pred, average='macro', labels=range(5))),
        'confusion': confusion_matrix(yte, pred, labels=range(5)).tolist(),
        'test_windows': len(yte), 'training_windows': len(ytr), 'validation_windows': len(yva),
        'classifier_false_alarm_rate': float((pred[yte == 0] != 0).mean()),
        'classifier_attack_detection_rate': float((pred[yte != 0] != 0).mean()),
        'two_stage_false_alarm_rate': float((final[yte == 0] != 0).mean()),
        'two_stage_attack_detection_rate': float((final[yte != 0] != 0).mean()),
        'unknown_windows': int((final == 5).sum()), 'gmm_threshold': threshold,
        'preparation_seconds': round(time.perf_counter()-started, 2)}
    _atomic_json(res / 'demo_metrics.json', metrics)
    _atomic_json(res / 'demo_manifest.json', {'schema_version': SCHEMA_VERSION,
        'fingerprint': fingerprint(base), 'environment': environment(), 'created_utc': metrics['created_utc'],
        'artifact_hashes': {name: file_hash(base/name) for name in ARTIFACTS}})
    (res / 'demo_ready.txt').write_text('Ready. Validated by prepare_demo.py --check; do not rely on this marker alone.\n')
    print(f"Ready in {metrics['preparation_seconds']:.1f}s. Test macro-F1: {metrics['macro_f1']:.4%}", flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Exit 0 only if current artifacts are valid.')
    parser.add_argument('--if-needed', action='store_true', help='Skip training when current artifacts are valid.')
    args = parser.parse_args()
    if args.check:
        raise SystemExit(0 if check_ready() else 1)
    if args.if_needed and check_ready():
        print('Demo artifacts are current.')
    else:
        with threadpool_limits(limits=2):
            main()
