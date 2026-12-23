"""Validate and parse HCRL, header CSV and candump classical CAN recordings."""
import argparse
import csv
import io
from pathlib import Path
import re
import time

import numpy as np
import pandas as pd

ATTACK_FILES = {'DoS': 'DoS_dataset.csv', 'Fuzzy': 'Fuzzy_dataset.csv',
                'Gear': 'gear_dataset.csv', 'RPM': 'RPM_dataset.csv'}
KEYS = ('ts', 'cid', 'dlc', 'data', 'flag')


def validate_recording(recording, *, sort=False):
    d = {k: np.asarray(recording[k]) for k in KEYS}
    n = len(d['ts'])
    if not n:
        raise ValueError('The recording contains no CAN messages.')
    if d['data'].shape != (n, 8) or any(d[k].shape != (n,) for k in ('ts', 'cid', 'dlc', 'flag')):
        raise ValueError('Recording arrays have inconsistent dimensions.')
    for key in ('cid', 'dlc', 'data', 'flag'):
        if not np.issubdtype(d[key].dtype, np.integer):
            raise ValueError(f'{key} must contain integers.')
    if not np.isfinite(d['ts']).all() or (d['ts'] < 0).any():
        raise ValueError('Timestamps must be finite, non-negative seconds.')
    if ((d['cid'] < 0) | (d['cid'] > 0x7FF)).any():
        raise ValueError('Only standard 11-bit CAN IDs (000-7FF) are supported.')
    if ((d['dlc'] < 0) | (d['dlc'] > 8)).any():
        raise ValueError('Classical CAN DLC must be between 0 and 8; CAN FD is not supported.')
    present = np.arange(8)[None, :] < d['dlc'][:, None]
    if ((d['data'][present] < 0) | (d['data'][present] > 255)).any():
        raise ValueError('Payload bytes must be hexadecimal values 00-FF.')
    if (d['data'][~present] != -1).any() or not np.isin(d['flag'], [0, 1]).all():
        raise ValueError('Invalid absent-byte padding or attack flag.')
    if sort:
        order = np.argsort(d['ts'], kind='stable')
        d = {k: v[order] for k, v in d.items()}
    elif (np.diff(d['ts']) < 0).any():
        raise ValueError('Messages must be in chronological order.')
    return d


def _flag(value):
    s = str(value).strip().upper()
    if s in ('R', '0', 'NORMAL'):
        return 0
    if s in ('T', '1', 'ATTACK'):
        return 1
    raise ValueError(f'Invalid attack flag {value!r}; expected R/T or 0/1.')


def parse_attack_csv(path):
    parts = []
    for chunk in pd.read_csv(path, header=None, names=list(range(12)), dtype=str,
                             chunksize=250_000, engine='c', skip_blank_lines=True):
        dlc = chunk[2].astype(np.int64).to_numpy()
        if ((dlc < 0) | (dlc > 8)).any():
            raise ValueError('Classical CAN DLC must be between 0 and 8.')
        rest = chunk[list(range(3, 12))].to_numpy(dtype=object)
        flags = np.array([_flag(v) for v in rest[np.arange(len(chunk)), dlc]], np.int8)
        data = np.full((len(chunk), 8), -1, np.int16)
        for j in range(8):
            has = dlc > j
            values = np.array([int(v, 16) for v in rest[has, j]], dtype=np.int64)
            if ((values < 0) | (values > 255)).any():
                raise ValueError('Payload byte outside 00-FF.')
            data[has, j] = values
        d = validate_recording(dict(ts=chunk[0].astype(np.float64).to_numpy(),
            cid=chunk[1].map(lambda s: int(s, 16)).to_numpy(np.int64),
            dlc=dlc, data=data, flag=flags), sort=True)
        parts.append(d)
    if not parts:
        raise ValueError('The CSV is empty.')
    d = validate_recording({k: np.concatenate([p[k] for p in parts]) for k in KEYS}, sort=True)
    return [d[k] for k in KEYS]


def _from_rows(rows):
    if not rows:
        raise ValueError('No supported CAN messages found in the file.')
    ts, cid, dlc, data, flag = zip(*rows)
    try:
        d = dict(ts=np.array(ts, np.float64), cid=np.array(cid, np.int64),
                 dlc=np.array(dlc, np.int64), data=np.array(data, np.int64), flag=np.array(flag, np.int8))
    except OverflowError as exc:
        raise ValueError('A numeric CAN value exceeds the supported range.') from exc
    return validate_recording(d, sort=True)


def _parse_text(text):
    rows = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        tok = line.split()
        try:
            if len(tok) < 7 or tok[0] != 'Timestamp:' or tok[2] != 'ID:' or tok[5] != 'DLC:':
                raise ValueError('Expected Timestamp: ... ID: ... 000 DLC: ...')
            n = int(tok[6])
            if not 0 <= n <= 8 or len(tok[7:]) != n:
                raise ValueError('DLC does not match payload length.')
            rows.append((float(tok[1]), int(tok[3], 16), n,
                         [int(b, 16) for b in tok[7:]] + [-1] * (8 - n), 0))
        except (ValueError, IndexError) as e:
            raise ValueError(f'Line {number}: {e}') from e
    return _from_rows(rows), False


def parse_normal_txt(path):
    d, _ = _parse_text(Path(path).read_text(encoding='utf-8-sig'))
    return [d[k] for k in KEYS]


def parse_recording(source, filename='recording.csv'):
    """Return validated arrays and whether labels were supplied; labels never affect inference."""
    if isinstance(source, (str, Path)):
        text = Path(source).read_text(encoding='utf-8-sig')
    else:
        text = source.read()
        if isinstance(text, bytes):
            text = text.decode('utf-8-sig')
    text = text.lstrip('\ufeff')
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise ValueError('The recording is empty.')
    if lines[0].startswith('Timestamp:'):
        return _parse_text(text)
    if lines[0].lstrip().startswith('('):
        rows = []
        for number, line in enumerate(lines, 1):
            match = re.fullmatch(r'\s*\(([\d.]+)\)\s+\S+\s+([0-9A-Fa-f]+)#([0-9A-Fa-f]*)\s*', line)
            if not match or len(match[3]) % 2 or len(match[3]) > 16:
                raise ValueError(f'Line {number}: expected (seconds) can0 123#001122 (classical CAN data frames).')
            payload = bytes.fromhex(match[3])
            rows.append((float(match[1]), int(match[2], 16), len(payload), list(payload) + [-1] * (8 - len(payload)), 0))
        return _from_rows(rows), False
    header = [s.strip().lower() for s in next(csv.reader([lines[0]]))]
    if 'timestamp' not in header:
        return dict(zip(KEYS, parse_attack_csv(io.StringIO(text)))), True
    rows = []
    reader = csv.DictReader(io.StringIO(text))
    reader.fieldnames = [s.strip().lower() for s in reader.fieldnames]
    if not {'timestamp', 'can_id', 'dlc', 'data'}.issubset(reader.fieldnames):
        raise ValueError('Header CSV requires timestamp,can_id,dlc,data and optional flag columns.')
    labelled = 'flag' in reader.fieldnames
    for number, row in enumerate(reader, 2):
        try:
            n = int(row['dlc'])
            payload = bytes.fromhex(row['data'].replace(' ', '').replace(':', ''))
            if not 0 <= n <= 8 or len(payload) != n:
                raise ValueError('DLC does not match payload bytes (0-8).')
            rows.append((float(row['timestamp']), int(row['can_id'], 16), n,
                         list(payload) + [-1] * (8 - n), _flag(row['flag']) if labelled else 0))
        except (ValueError, TypeError, AttributeError) as e:
            raise ValueError(f'Line {number}: {e}') from e
    return _from_rows(rows), labelled


def main(raw_dir, out_dir):
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    missing = [fn for fn in list(ATTACK_FILES.values()) + ['normal_run_data.txt'] if not (raw_dir / fn).is_file()]
    if missing:
        raise ValueError('Missing raw recordings: ' + ', '.join(missing))
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = []
    for name, fn in list(ATTACK_FILES.items()) + [('Normal', 'normal_run_data.txt')]:
        started = time.perf_counter()
        arrays = parse_normal_txt(raw_dir / fn) if name == 'Normal' else parse_attack_csv(raw_dir / fn)
        d = dict(zip(KEYS, arrays))
        np.savez_compressed(out_dir / f'{name}.npz', **d)
        summary.append((name, len(d['ts']), int(d['flag'].sum())))
        print(f"{name}: {len(d['ts']):,} messages, {int(d['flag'].sum()):,} injected ({time.perf_counter()-started:.1f}s)")
    pd.DataFrame(summary, columns=['file', 'rows', 'injected']).to_csv(out_dir / 'summary.csv', index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw_dir')
    parser.add_argument('out_dir')
    args = parser.parse_args()
    try:
        main(args.raw_dir, args.out_dir)
    except (ValueError, OSError) as exc:
        parser.exit(1, f'Error: {exc}\n')
