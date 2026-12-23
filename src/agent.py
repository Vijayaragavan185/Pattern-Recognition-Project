"""Evidence-based alert helper. Optional Ollama wording; deterministic reports work offline."""
import argparse
import json
import os
import pickle
from pathlib import Path
import urllib.request

import numpy as np

from features import CLASSES
from runtime import BASE, LABELS, Monitor

NICE = {
    'twin_too_early': 'messages arriving too early for their ID',
    'twin_out_of_range': 'messages outside normal byte ranges',
    'twin_unknown_id': 'messages with IDs absent from the training twin',
    'top_id_share': 'share of the most common ID', 'id_entropy': 'ID entropy (bits)',
    'unique_ids': 'different IDs', 'min_id': 'smallest ID (scaled)',
    'msg_rate': 'message rate (log10 messages/s)', 'gap_min': 'smallest gap (log10 seconds)',
    'gap_mean': 'mean gap (log10 seconds)', 'gap_std': 'spread of log10 gaps',
    'id_gap_mean': 'mean same-ID gap (log10 seconds)', 'id_gap_std': 'spread of same-ID log10 gaps',
    'twin_timing_dev': 'timing deviation from twin', 'twin_id_mix_dist': 'ID mix distance from twin',
    'zero_payload': 'all-zero payloads', 'byte_mean': 'mean byte value',
    'byte_std': 'spread of frame byte means', 'payload_change': 'payload bit change fraction',
    'short_msgs': 'short messages', 'dlc_mean': 'mean payload length',
}
PCT = {'twin_too_early', 'twin_out_of_range', 'twin_unknown_id', 'top_id_share',
       'zero_payload', 'short_msgs', 'payload_change'}
ACTIONS = {
    'DoS': 'Inspect connected diagnostic devices and preserve the log for review of a possible ID flood.',
    'Fuzzy': 'Inspect unknown bus devices and preserve the random-frame evidence.',
    'Gear': 'Verify the gear signal independently with authorised diagnostic equipment.',
    'RPM': 'Verify engine speed independently with authorised diagnostic equipment.',
    'Unknown': 'Preserve this unusual recording for expert review; an anomaly alone does not confirm an attack.',
}


def is_id_feature(name):
    return name.startswith('id_') and len(name) == 6 and all(c in '0123456789abcdef' for c in name[3:])


def fmt(name, value):
    return f'{100*value:.1f}%' if name in PCT or is_id_feature(name) else f'{value:.3f}'


class Helper:
    def __init__(self, results_dir=BASE / 'results', twin_file=BASE / 'windows_twin.pkl', *, X=None, meta=None, monitor=None):
        self.monitor = monitor or Monitor(results_dir)
        b = self.monitor.bundle
        self.names = self.monitor.names
        if X is None:
            replay = self.monitor.load_replay()
            X, meta = replay['X_test'], replay['meta_test']
            self.y = replay['y_test']  # used only to choose CLI examples, never as evidence
        else:
            self.y = None
        self.X = np.asarray(X)
        self.meta = np.asarray(meta)
        with open(twin_file, 'rb') as handle:
            self.twin = pickle.load(handle)
        # Explanation reference comes exclusively from NORMAL TRAINING windows.
        self.norm_raw = self.monitor.normal_mean
        self.norm_sd = self.monitor.normal_std

    def _check_index(self, i):
        if not isinstance(i, (int, np.integer)) or not 0 <= i < len(self.X):
            raise ValueError(f'Window index must be between 0 and {len(self.X)-1}.')

    def tool_classify(self, i):
        self._check_index(i)
        prediction = self.monitor.predict(self.X[i:i+1])
        confidence = float(prediction['confidence'][0])
        return {'model_class': CLASSES[int(prediction['predicted'][0])],
                'model_confidence': round(confidence, 4) if np.isfinite(confidence) else None,
                'final_class': LABELS[int(prediction['final'][0])],
                'gmm_unusual': bool(prediction['gmm_score'][0] < self.monitor.threshold),
                'gmm_score': round(float(prediction['gmm_score'][0]), 3),
                'gmm_threshold': round(self.monitor.threshold, 3)}

    def tool_evidence(self, i, k=3):
        self._check_index(i)
        z = (self.X[i] - self.norm_raw) / self.norm_sd
        candidates = [j for j, name in enumerate(self.names) if name != 'min_id']
        top = sorted(candidates, key=lambda j: -abs(z[j]))[:k]
        return [{'feature': self.names[j],
                 'meaning': NICE.get(self.names[j], f'share of CAN ID 0x{self.names[j][3:]}' if is_id_feature(self.names[j]) else self.names[j]),
                 'value': float(self.X[i, j]), 'normal_average': float(self.norm_raw[j]),
                 'direction': 'higher' if z[j] > 0 else 'lower'} for j in top]

    def tool_suspect_id(self, i):
        self._check_index(i)
        best, gain = None, 0.0
        for j, name in enumerate(self.names):
            if is_id_feature(name):
                cid = int(name[3:], 16)
                delta = float(self.X[i, j]) - self.twin.p_id[cid]
                if delta > gain:
                    best, gain = cid, delta
        smallest = int(np.clip(round(float(self.X[i, self.names.index('min_id')])*2047), 0, 2047))
        return {'can_id': f'0x{best:03x}' if best is not None else None,
                'extra_share_pct': round(100*gain, 2), 'smallest_id_in_window': f'0x{smallest:03x}',
                'smallest_id_known': bool(self.twin.is_known[smallest])}

    def tool_twin_lookup(self, can_id):
        return self.twin.describe(int(can_id, 16))

    def investigate(self, i):
        trace = []  # per investigation: safe across dashboard sessions
        def call(name, *args):
            result = getattr(self, name)(*args)
            trace.append((name, result))
            return result
        classification = call('tool_classify', i)
        label = classification['final_class']
        facts = {'window': int(i), 'alert': label != 'Normal', 'attack': label,
                 'classification': classification,
                 'time': {'start': float(self.meta[i, 1]), 'end': float(self.meta[i, 2])}}
        if label == 'Normal':
            facts.update(summary='No alert: this window looks normal.', report='No alert: this window looks normal.', tools=trace)
            return facts
        facts['evidence'] = call('tool_evidence', i)
        if label in ('DoS', 'Gear', 'RPM', 'Unknown'):
            facts['suspect_id'] = call('tool_suspect_id', i)
            if facts['suspect_id']['can_id']:
                facts['twin_says'] = call('tool_twin_lookup', facts['suspect_id']['can_id'])
        facts['action'] = ACTIONS[label]
        facts['report'] = self.write_report(facts)
        facts['tools'] = trace
        return facts

    def write_report(self, facts):
        if os.environ.get('VDT_LLM', '').lower() == 'ollama':
            try:
                return self._ollama(facts)
            except (OSError, ValueError, KeyError, TimeoutError):
                pass
        return self._template(facts)

    def _template(self, facts):
        c = facts['classification']
        conf = c['model_confidence']
        certainty = f' (classifier probability {conf:.1%}, not calibrated)' if conf is not None else ''
        lines = [f"ALERT: {facts['attack']} suspected{certainty}."]
        if facts['attack'] == 'Unknown':
            lines[0] = 'ALERT: the classifier predicts Normal, but the novelty detector finds unusual traffic.'
        suspect = facts.get('suspect_id', {})
        twin = facts.get('twin_says', {})
        if suspect.get('can_id'):
            lines.append(f"ID {suspect['can_id']} has {suspect['extra_share_pct']:.2f} percentage points more traffic share than the training twin.")
            if twin.get('known'):
                lines.append(f"Twin reference: {twin['normal_share_pct']}% share, {twin['normal_period_ms']} ms period.")
        evidence = '; '.join(f"{e['meaning']}: {fmt(e['feature'], e['value'])} (training normal {fmt(e['feature'], e['normal_average'])})" for e in facts['evidence'])
        lines.append('Evidence: ' + evidence + '.')
        lines.append(f"Novelty check: {'unusual' if c['gmm_unusual'] else 'within threshold'} (score {c['gmm_score']}, threshold {c['gmm_threshold']}).")
        lines.append('Suggested review: ' + facts['action'])
        return ' '.join(lines)

    def _ollama(self, facts):
        prompt = ('Summarise ONLY these recorded facts in four simple sentences for a technician. '
                  'Do not invent causes, numbers, certainty or actions. An anomaly is not a confirmed attack.\n' + json.dumps(facts))
        request = urllib.request.Request('http://localhost:11434/api/generate',
            data=json.dumps({'model': os.environ.get('VDT_MODEL', 'llama3.2'), 'prompt': prompt, 'stream': False}).encode(),
            headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=8) as response:
            text = json.loads(response.read())['response'].strip()
        return text or self._template(facts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results_dir', nargs='?', type=Path, default=BASE / 'results')
    parser.add_argument('twin_file', nargs='?', type=Path, default=BASE / 'windows_twin.pkl')
    parser.add_argument('window_index', nargs='?', type=int)
    args = parser.parse_args()
    try:
        helper = Helper(args.results_dir, args.twin_file)
        if args.window_index is not None:
            indices = [args.window_index]
        else:
            replay = helper.monitor.load_replay()
            indices = []
            for c in range(1, 5):
                matches = np.flatnonzero((helper.y == c) & (replay['pred_best'] == c))
                if len(matches):
                    indices.append(int(matches[min(5, len(matches)-1)]))
        for i in indices:
            print(json.dumps(helper.investigate(i), indent=2, allow_nan=False))
    except (OSError, ValueError) as exc:
        parser.exit(1, f'Error: {exc}\n')
