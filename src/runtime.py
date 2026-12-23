"""Shared inference and artifact validation for the UI, CLI and alert helper."""
from pathlib import Path
import platform

import joblib
import numpy as np
import sklearn

from features import CLASSES

BASE = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = 2
LABELS = CLASSES + ["Unknown"]


def environment():
    return {"python": platform.python_version(), "numpy": np.__version__,
            "scikit_learn": sklearn.__version__, "joblib": joblib.__version__}


def fuse_predictions(pred, scores, threshold):
    """Keep supervised attacks; promote normal-but-unusual windows to Unknown."""
    return np.where(np.asarray(pred) != 0, pred,
                    np.where(np.asarray(scores) < threshold, 5, 0)).astype(np.int64)


class Monitor:
    def __init__(self, results_dir=BASE / "results"):
        self.results_dir = Path(results_dir)
        # These are locally generated project artifacts, never uploaded models.
        self.bundle = joblib.load(self.results_dir / "model_bundle.joblib")
        b = self.bundle
        if b.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Model artifacts need updating. Run python src/prepare_demo.py.")
        if b.get("environment") != environment():
            raise ValueError("Python/library versions changed. Run python src/prepare_demo.py.")
        self.names = list(b["feature_names"])
        self.scaler, self.pca = b["scaler"], b["pca"]
        self.clf, self.gmm = b["clf"], b["gmm"]
        self.threshold = float(b["gmm_thr"])
        self.uses_pca = b["clf_uses_pca"]
        self.normal_mean = np.asarray(b["normal_mean"])
        self.normal_std = np.maximum(np.asarray(b["normal_std"]), 1e-6)
        if (self.normal_mean.shape != (len(self.names),) or self.normal_std.shape != (len(self.names),)
                or not np.isfinite(self.normal_mean).all() or not np.isfinite(self.normal_std).all()
                or not np.isfinite(self.threshold)):
            raise ValueError("Invalid model reference statistics or anomaly threshold.")

    def predict(self, X):
        X = np.asarray(X, dtype=np.float32)
        if X.ndim != 2 or X.shape[1] != len(self.names) or not np.isfinite(X).all():
            raise ValueError(f"Expected finite windows with {len(self.names)} features.")
        if len(X) == 0:
            return {k: np.array([], dtype=float if k in ("confidence", "gmm_score") else int)
                    for k in ("predicted", "confidence", "gmm_score", "final")}
        Z = self.scaler.transform(X)
        P = self.pca.transform(Z)
        inputs = P if self.uses_pca else Z
        pred = self.clf.predict(inputs).astype(np.int64)
        confidence = np.full(len(X), np.nan)
        if hasattr(self.clf, "predict_proba"):
            probabilities = self.clf.predict_proba(inputs)
            columns = np.searchsorted(self.clf.classes_, pred)
            confidence = probabilities[np.arange(len(pred)), columns]
        normal_space = self.bundle["gmm_pca"].transform(self.bundle["gmm_scaler"].transform(X))
        scores = self.gmm.score_samples(normal_space)
        return {"predicted": pred, "confidence": confidence, "gmm_score": scores,
                "final": fuse_predictions(pred, scores, self.threshold)}

    def load_replay(self):
        with np.load(self.results_dir / "predictions.npz", allow_pickle=False) as d:
            replay = {k: d[k] for k in d.files}
        n = len(replay["y_test"])
        if replay["X_test"].shape != (n, len(self.names)) or replay["meta_test"].shape != (n, 4):
            raise ValueError("Saved replay feature/metadata dimensions do not match the model.")
        for key in ("X_test", "meta_test", "pred_best", "gmm_ll", "confidence", "final"):
            if len(replay[key]) != n:
                raise ValueError(f"Saved replay has inconsistent lengths: {key}.")
        expected = fuse_predictions(replay["pred_best"], replay["gmm_ll"], self.threshold)
        if not np.array_equal(expected, replay["final"]):
            raise ValueError("Replay and model bundle do not match. Prepare the demo again.")
        return replay
