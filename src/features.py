"""Step 2 - Digital twin + window features.

* split_file(): time-ordered 70/15/15 split of one recording, cut at recording pauses,
  done BEFORE windowing so no window crosses train/val/test (prevents leakage).
* DigitalTwin: learns, from normal (R) messages of the training split only, each CAN ID's
  normal period, byte ranges and the normal ID mix.
* window_features(): turns every window of 100 messages (stride 50) into one feature vector.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv

WIN, STEP = 100, 50
GAP = 1.0                     # a pause > 1 s starts a new segment
POP = np.array([bin(i).count("1") for i in range(256)], dtype=np.float32)
CLASSES = ["Normal", "DoS", "Fuzzy", "Gear", "RPM"]


def _quiet_cut(flag, i, margin=300):
    """Move a cut point forward to a quiet moment: no attack message within `margin` rows."""
    n = len(flag)
    i = min(max(int(i), 0), n)
    csum = np.concatenate([[0], np.cumsum(flag)])
    while i < n - margin:
        lo, hi = max(i - margin, 0), min(i + margin, n)
        if csum[hi] - csum[lo] == 0:
            return i
        i += 50
    # If the final episode runs to EOF, keep it intact in the earlier split.
    # Never fall back to a short normal gap inside an injection episode.
    remaining = np.flatnonzero(flag[i:])
    return min(n, i + int(remaining[-1]) + 1) if len(remaining) else i


def split_file(d, fracs=(0.70, 0.15, 0.15)):
    """Return {'train': [seg,...], 'val': [...], 'test': [...]}; each seg is a dict of arrays.

    The recording is first cut into pieces at pauses (> 1 s). Each piece is then split in
    time order 70/15/15, with each cut moved to a quiet moment between attacks, so no
    attack episode and no window is shared between train, validation and test.
    """
    if len(fracs) != 3 or min(fracs) <= 0 or not np.isclose(sum(fracs), 1):
        raise ValueError("Split fractions must be three positive values summing to one.")
    keys = ("ts", "cid", "dlc", "data", "flag")
    breaks = np.flatnonzero(np.diff(d["ts"]) > GAP) + 1
    bounds = np.concatenate([[0], breaks, [len(d["ts"])]])
    out = {"train": [], "val": [], "test": []}
    for s, e in zip(bounds[:-1], bounds[1:]):
        n = e - s
        flag = d["flag"][s:e]
        c1 = _quiet_cut(flag, int(n * fracs[0]))
        c2 = _quiet_cut(flag, max(int(n * (fracs[0] + fracs[1])), c1 + WIN))
        for name, (a, b) in zip(("train", "val", "test"), ((0, c1), (c1, c2), (c2, n))):
            if b - a >= WIN:
                out[name].append({k: d[k][s + a:s + b] for k in keys})
    return out


def per_id_dt(ts, cid):
    """Time since the previous message with the same CAN ID (NaN for the first one)."""
    order = np.lexsort((ts, cid))
    dt = np.full(len(ts), np.nan)
    same = cid[order][1:] == cid[order][:-1]
    d = np.diff(ts[order])
    dt_sorted = np.full(len(ts), np.nan)
    dt_sorted[1:][same] = d[same]
    dt[order] = dt_sorted
    prev = np.full(len(ts), -1, dtype=np.int64)
    prev_sorted = np.full(len(ts), -1, dtype=np.int64)
    prev_sorted[1:][same] = order[:-1][same]
    prev[order] = prev_sorted
    return dt, prev


class DigitalTwin:
    """A statistical copy of the car's normal CAN behaviour, learned from normal messages."""

    def fit(self, segments, top_k=26):
        cid_all, data_all, dt_all = [], [], []
        for s in segments:
            m = s["flag"] == 0
            # An injected frame must not become the predecessor of a normal frame.
            dt, _ = per_id_dt(s["ts"][m], s["cid"][m])
            cid_all.append(s["cid"][m])
            data_all.append(s["data"][m]); dt_all.append(dt)
        if not cid_all or not any(len(c) for c in cid_all):
            raise ValueError("The twin needs normal messages from the training split.")
        cid = np.concatenate(cid_all); data = np.concatenate(data_all); dt = np.concatenate(dt_all)
        ids, counts = np.unique(cid, return_counts=True)
        self.known = ids
        self.period = np.zeros(2048); self.lo = np.full((2048, 8), 256); self.hi = np.full((2048, 8), -2)
        self.is_known = np.zeros(2048, bool); self.is_known[ids] = True
        for i in ids:
            m = cid == i
            dti = dt[m]; dti = dti[np.isfinite(dti) & (dti > 0)]
            self.period[i] = np.median(dti) if len(dti) else 1.0
            self.lo[i] = data[m].min(0); self.hi[i] = data[m].max(0)
        self.p_id = np.zeros(2048); self.p_id[ids] = counts / counts.sum()
        self.hist_ids = ids[np.argsort(-counts)][:top_k]     # most common IDs -> ID histogram
        return self

    def describe(self, can_id):
        if not 0 <= can_id < len(self.is_known) or not self.is_known[can_id]:
            return {"can_id": f"0x{can_id:03x}", "known": False}
        return {"can_id": f"0x{can_id:03x}", "known": True,
                "normal_period_ms": round(1000 * self.period[can_id], 2),
                "normal_share_pct": round(100 * self.p_id[can_id], 2)}


def _runs(sorted_rows):
    """Run lengths of equal values in each (already sorted) row -> (row index, run length)."""
    nw, w = sorted_rows.shape
    start = np.ones((nw, w), bool)
    start[:, 1:] = sorted_rows[:, 1:] != sorted_rows[:, :-1]
    idx = np.flatnonzero(start.ravel())
    lengths = np.diff(np.append(idx, nw * w))
    return idx // w, lengths


def window_features(seg, twin):
    ts, cid, dlc, data, flag = seg["ts"], seg["cid"], seg["dlc"], seg["data"], seg["flag"]
    n = len(ts)
    if n < WIN:
        raise ValueError(f"At least {WIN} messages in one continuous segment are required.")
    dt_id, prev = per_id_dt(ts, cid)
    period = twin.period[cid]
    known = twin.is_known[cid]
    fill = np.where(period > 0, period, 0.01)
    dt_id = np.where(np.isfinite(dt_id), dt_id, fill)
    log_dt_id = np.log10(np.maximum(dt_id, 1e-6))
    dev = np.where(known, np.abs(log_dt_id - np.log10(np.maximum(period, 1e-6))), 3.0)
    early = (known & (dt_id < 0.5 * period)).astype(np.float32)
    dt_g = np.diff(ts, prepend=ts[0]); dt_g[0] = np.median(dt_g[1:50]) if n > 50 else 1e-3
    log_dt_g = np.log10(np.maximum(dt_g, 1e-6))
    present = data >= 0
    lo, hi = twin.lo[cid], twin.hi[cid]
    oor = (~known) | ((present & ((data < lo) | (data > hi))).any(1))
    byte_vals = np.where(present, data, 0).astype(np.float32)
    nbytes = np.maximum(dlc, 1).astype(np.float32)
    mean_b = byte_vals.sum(1) / nbytes
    pv = np.where(prev >= 0, prev, np.arange(n))
    xor = np.bitwise_xor(np.where(present, data, 0), np.where(present[pv], data[pv], 0))
    ham = POP[xor].sum(1) / (8 * nbytes)
    zero_payload = (byte_vals.sum(1) == 0).astype(np.float32)

    W = lambda x: swv(np.asarray(x, dtype=np.float32), WIN)[::STEP]
    f = {}
    tw = swv(ts, WIN)[::STEP]
    f["msg_rate"] = np.log10((WIN - 1) / np.maximum(tw[:, -1] - tw[:, 0], 1e-6))
    f["gap_mean"] = W(log_dt_g).mean(1); f["gap_std"] = W(log_dt_g).std(1); f["gap_min"] = W(log_dt_g).min(1)
    f["id_gap_mean"] = W(log_dt_id).mean(1); f["id_gap_std"] = W(log_dt_id).std(1)
    f["twin_timing_dev"] = W(dev).mean(1); f["twin_too_early"] = W(early).mean(1)
    rows = np.sort(swv(cid, WIN)[::STEP], axis=1)
    r, L = _runs(rows)
    nw = rows.shape[0]
    p = L / WIN
    f["unique_ids"] = np.bincount(r, minlength=nw).astype(np.float32)
    f["id_entropy"] = np.bincount(r, weights=-p * np.log2(p), minlength=nw)
    f["top_id_share"] = np.maximum.reduceat(L, np.flatnonzero(np.r_[True, r[1:] != r[:-1]])) / WIN
    f["min_id"] = rows[:, 0] / 2047.0
    f["twin_unknown_id"] = W(~known).mean(1)
    f["byte_mean"] = W(mean_b).mean(1); f["byte_std"] = W(mean_b).std(1)
    f["dlc_mean"] = W(dlc).mean(1); f["short_msgs"] = W(dlc < 8).mean(1)
    f["payload_change"] = W(ham).mean(1); f["zero_payload"] = W(zero_payload).mean(1)
    f["twin_out_of_range"] = W(oor).mean(1)
    cw = swv(cid, WIN)[::STEP]
    tv = np.zeros(nw)
    covered = np.zeros(nw)
    for i in twin.hist_ids:
        share = (cw == i).mean(1)
        f[f"id_{i:03x}"] = share
    for i in twin.known:
        share = (cw == i).mean(1)
        tv += np.abs(share - twin.p_id[i]); covered += share
    tv += (1 - covered)                       # mass on IDs the twin has never seen
    f["twin_id_mix_dist"] = tv / 2
    names = list(f.keys())
    X = np.column_stack([np.asarray(f[k], dtype=np.float32) for k in names])
    fw = swv(flag, WIN)[::STEP]
    meta = {"t_start": tw[:, 0], "t_end": tw[:, -1], "attack_frac": fw.mean(1).astype(np.float32),
            "has_attack": fw.max(1).astype(bool)}
    return X, names, meta

