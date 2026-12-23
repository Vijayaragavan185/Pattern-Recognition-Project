"""Analyse new CAN logs with the same digital twin and models used by the dashboard."""
import argparse
import json
from pathlib import Path
import pickle
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from agent import Helper
from features import GAP, WIN, STEP, window_features
from parse_data import parse_recording
from runtime import BASE, LABELS, Monitor


class Analysis:
    def __init__(self, monitor, twin_file=BASE / 'windows_twin.pkl'):
        self.monitor = monitor
        self.twin_file = Path(twin_file)
        with self.twin_file.open('rb') as f:
            self.twin = pickle.load(f)

    def run(self, source, filename='recording.csv', max_reports=25):
        started = time.perf_counter()
        recording, labelled = parse_recording(source, filename)
        bounds = np.r_[0, np.flatnonzero(np.diff(recording['ts']) > GAP)+1, len(recording['ts'])]
        matrices, metas, segments = [], [], []
        used_messages, skipped_segments = 0, 0
        for segment_id, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
            if end-start < WIN:
                skipped_segments += 1
                continue
            segment = {k: v[start:end] for k,v in recording.items()}
            X, names, meta = window_features(segment, self.twin)
            if names != self.monitor.names:
                raise ValueError('Twin feature order does not match the saved model. Prepare the demo again.')
            matrices.append(X)
            metas.append(np.column_stack([np.zeros(len(X)), meta['t_start'], meta['t_end'], meta['attack_frac']]))
            segments.extend([segment_id]*len(X))
            used_messages += WIN + (len(X)-1)*STEP
        if not matrices:
            raise ValueError(f'No continuous segment contains {WIN} messages. Pauses over {GAP:g}s start a new segment.')
        X, meta = np.concatenate(matrices), np.concatenate(metas)
        with threadpool_limits(limits=2):
            prediction = self.monitor.predict(X)
        table = pd.DataFrame({'window': np.arange(len(X)), 'segment': segments,
            'start_s': meta[:,1], 'end_s': meta[:,2],
            'classifier': [LABELS[i] for i in prediction['predicted']],
            'detection': [LABELS[i] for i in prediction['final']],
            'confidence': prediction['confidence'], 'novelty_score': prediction['gmm_score'],
            'novelty_threshold': self.monitor.threshold, 'alert': prediction['final'] != 0})
        if labelled:
            table['actual_attack_fraction'] = meta[:,3]
        helper = Helper(self.monitor.results_dir, self.twin_file, X=X, meta=meta, monitor=self.monitor)
        alert_indices = np.flatnonzero(prediction['final'] != 0)
        reports = [helper.investigate(int(i)) for i in alert_indices[:max_reports]]
        summary = {'filename': Path(filename).name, 'messages': len(recording['ts']),
            'segments': len(bounds)-1, 'skipped_short_segments': skipped_segments,
            'unwindowed_messages': len(recording['ts'])-used_messages,
            'windows': len(X), 'alert_windows': len(alert_indices),
            'unknown_windows': int((prediction['final'] == 5).sum()),
            'detections': {label: int((prediction['final'] == i).sum()) for i,label in enumerate(LABELS)},
            'labels_supplied': labelled, 'reports_generated': len(reports),
            'note': 'Overlapping 100-message windows, stride 50. Counts are windows, not separate attacks.',
            'duration_s': float(recording['ts'][-1]-recording['ts'][0]),
            'analysis_seconds': round(time.perf_counter()-started, 3)}
        if labelled:
            actual = meta[:,3] > 0
            flagged = prediction['final'] != 0
            summary['binary_metrics'] = {'true_positives': int((actual & flagged).sum()),
                'true_negatives': int((~actual & ~flagged).sum()),
                'false_positives': int((~actual & flagged).sum()),
                'false_negatives': int((actual & ~flagged).sum())}
        return table, summary, reports


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    parser.add_argument('--output', type=Path, default=BASE / 'results/analysis')
    parser.add_argument('--results', type=Path, default=BASE / 'results')
    parser.add_argument('--twin', type=Path, default=BASE / 'windows_twin.pkl')
    parser.add_argument('--max-reports', type=int, default=25)
    args = parser.parse_args()
    try:
        if args.max_reports < 0:
            raise ValueError('--max-reports cannot be negative.')
        analysis = Analysis(Monitor(args.results), args.twin)
        table, summary, reports = analysis.run(args.recording, args.recording.name, args.max_reports)
        args.output.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.output / 'predictions.csv', index=False)
        (args.output / 'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')
        (args.output / 'alerts.json').write_text(json.dumps(reports, indent=2, allow_nan=False), encoding='utf-8')
        print(json.dumps(summary, indent=2, allow_nan=False))
        print('Saved predictions.csv, summary.json and alerts.json to', args.output)
    except (ValueError, OSError, KeyError, UnicodeError) as exc:
        parser.exit(1, f'Error: {exc}\n')
