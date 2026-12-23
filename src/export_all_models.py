"""Persist every compared estimator using the recorded validation-selected settings.

Reuses the already saved selected classifier and novelty detector, refits the
remaining supervised estimators on the same training split, and verifies their
test predictions against the recorded experiment before saving the collection.
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from run_experiments import SEED, subsample
from runtime import BASE, Monitor


def save_collection(bundle, models, output):
    """Include the exact preprocessing required by each model, without duplication."""
    collection = {key: value for key, value in bundle.items() if key not in ('clf', 'gmm')}
    collection.update(models=dict(models, M7=bundle['gmm']),
                      model_inputs={key: ('normal_pca' if key == 'M7' else 'pca' if key == 'M4' else 'scaled')
                                    for key in list(models) + ['M7']},
                      gmm_output='Binary novelty: True means score below gmm_thr, not an attack type.')
    temp = Path(output).with_suffix('.joblib.tmp')
    joblib.dump(collection, temp, compress=3)
    temp.replace(output)


def main(windows, results):
    monitor = Monitor(results)
    bundle = monitor.bundle
    with np.load(windows, allow_pickle=False) as data:
        Xtr, ytr = data['X_train'], data['y_train']
    replay = monitor.load_replay()
    settings = json.loads((results/'results.json').read_text())['tuning']
    Str = monitor.scaler.transform(Xtr)
    Ste = monitor.scaler.transform(replay['X_test'])
    Ptr, Pte = monitor.pca.transform(Str), monitor.pca.transform(Ste)
    depth = settings['RF_max_depth']['best']
    depth = None if depth == 'None' else int(depth)
    factories = {
        'M1': lambda: GaussianNB(),
        'M2a': lambda: LinearDiscriminantAnalysis(),
        'M2b': lambda: QuadraticDiscriminantAnalysis(reg_param=settings['QDA_reg_param']),
        'M3': lambda: KNeighborsClassifier(settings['kNN_k']['best'], n_jobs=2),
        'M4': lambda: SVC(C=settings['SVM_C']['best'], gamma='scale', class_weight='balanced'),
        'M5': lambda: RandomForestClassifier(200, max_depth=depth, class_weight='balanced_subsample',
                                             n_jobs=2, random_state=SEED),
        'M6': lambda: MLPClassifier((64,32), early_stopping=False, max_iter=100,
                                     n_iter_no_change=12, random_state=SEED),
    }
    fitted, verification = {}, {}
    for key, factory in factories.items():
        if key == bundle['clf_key']:
            model = bundle['clf']
            print(key, 'reusing saved selected classifier', flush=True)
        else:
            print(key, 'fitting recorded settings', flush=True)
            A, labels = (Ptr, ytr) if key == 'M4' else (Str, ytr)
            if key in ('M3','M4'):
                A, labels = subsample(A, labels, 60000 if key == 'M3' else 30000)
            model = factory().fit(A, labels)
        predicted = model.predict(Pte if key == 'M4' else Ste)
        identical = bool(np.array_equal(predicted, replay['pred_'+key]))
        if not identical:
            raise ValueError(f'{key} predictions differ from the saved experiment; no collection saved.')
        fitted[key] = model
        verification[key] = {'estimator': type(model).__name__, 'test_prediction_agreement': True,
                             'test_windows_checked': len(predicted)}
    verification['M7'] = {'estimator': type(bundle['gmm']).__name__, 'reused_saved_detector': True,
                           'components': int(bundle['gmm'].n_components)}
    output = results/'all_models.joblib'
    save_collection(bundle, fitted, output)
    loaded = joblib.load(output)
    if set(loaded['models']) != set(verification):
        raise ValueError('Incomplete persisted collection.')
    (results/'all_models_manifest.json').write_text(json.dumps(verification, indent=2), encoding='utf-8')
    print('Saved all 8 estimators:', output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--windows', type=Path, default=BASE/'demo_data/windows.npz')
    parser.add_argument('--results', type=Path, default=BASE/'results/validated_study')
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        main(args.windows, args.results)
