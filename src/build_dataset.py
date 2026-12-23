"""Step 3 - Build the window dataset: split -> fit digital twin on train -> features.

Usage:  python build_dataset.py <parsed_dir> <out_file.npz>
"""
import pickle
import sys
import time
from pathlib import Path

import numpy as np

from features import CLASSES, DigitalTwin, split_file, window_features
from parse_data import validate_recording

FILES = ["Normal", "DoS", "Fuzzy", "Gear", "RPM"]


def main(parsed_dir, out_file):
    out_file = Path(out_file)
    if out_file.suffix != ".npz":
        raise ValueError("Output filename must end in .npz")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    splits = {}
    for name in FILES:
        with np.load(f"{parsed_dir}/{name}.npz", allow_pickle=False) as archive:
            d = validate_recording(dict(archive))
        splits[name] = split_file(d)
    # Digital twin learns ONLY from normal messages in the training split
    twin = DigitalTwin().fit([s for name in FILES for s in splits[name]["train"]])
    print(f"twin: {len(twin.known)} known CAN IDs  ({time.time() - t0:.0f}s)")
    out = {}
    for part in ("train", "val", "test"):
        Xs, ys, metas = [], [], []
        for name in FILES:
            cls = FILES.index(name)          # Normal=0, DoS=1, Fuzzy=2, Gear=3, RPM=4
            for seg in splits[name][part]:
                X, names, meta = window_features(seg, twin)
                y = np.where(meta["has_attack"], cls, 0)
                Xs.append(X); ys.append(y)
                metas.append(np.column_stack([np.full(len(y), cls), meta["t_start"], meta["t_end"],
                                              meta["attack_frac"]]))
        if not Xs:
            raise ValueError(f"No {part} windows. Use longer recordings with distinct attack episodes.")
        out[f"X_{part}"] = np.concatenate(Xs); out[f"y_{part}"] = np.concatenate(ys)
        if len(np.unique(out[f"y_{part}"])) != len(CLASSES):
            raise ValueError(f"The {part} split does not contain all five classes. Use longer recordings.")
        out[f"meta_{part}"] = np.concatenate(metas)
        print(part, out[f"X_{part}"].shape, np.bincount(out[f"y_{part}"], minlength=5),
              f"({time.time() - t0:.0f}s)")
    out["feature_names"] = np.array(names)
    np.savez_compressed(out_file, **out)
    with open(out_file.with_name(out_file.stem + "_twin.pkl"), "wb") as f:
        pickle.dump(twin, f)
    np.savez_compressed(out_file.with_name(out_file.stem + "_twin_arrays.npz"),
                       **{k: getattr(twin, k) for k in ("known", "period", "lo", "hi", "is_known", "p_id", "hist_ids")})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
