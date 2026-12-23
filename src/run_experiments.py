"""Step 4 - Train and compare the 7 pattern-recognition models, then analyse the results.

Usage:  python run_experiments.py <windows.npz> <parsed_dir> <results_dir>
"""
import json
import os
import sys
import time
import argparse
from pathlib import Path

import joblib
import numpy as np
from scipy.stats import chi2
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

from features import CLASSES, split_file
from runtime import SCHEMA_VERSION, environment

SEED = 42


def subsample(X, y, n, seed=SEED):
    if len(y) <= n:
        return X, y
    idx, _ = train_test_split(np.arange(len(y)), train_size=n, stratify=y, random_state=seed)
    return X[idx], y[idx]


def evaluate(y, p):
    P, R, F, S = precision_recall_fscore_support(y, p, labels=range(5), zero_division=0)
    normal = y == 0
    return {
        "accuracy": float(accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, labels=range(5), average="macro", zero_division=0)),
        "false_alarm_rate": float((p[normal] != 0).mean()) if normal.any() else None,
        "attack_detection_rate": float((p[~normal] != 0).mean()) if (~normal).any() else None,
        "per_class": {c: {"precision": float(P[i]), "recall": float(R[i]), "f1": float(F[i]),
                          "support": int(S[i])} for i, c in enumerate(CLASSES)},
        "confusion": confusion_matrix(y, p, labels=range(5)).tolist(),
    }


def timed_fit_predict(model, Xtr, ytr, Xte):
    t0 = time.time(); model.fit(Xtr, ytr); t_fit = time.time() - t0
    t0 = time.time(); p = model.predict(Xte); t_pred = time.time() - t0
    return p, t_fit, 1000 * t_pred / len(Xte)


def main(win_file, parsed_dir, out):
    os.makedirs(out, exist_ok=True)
    D = np.load(win_file, allow_pickle=False)
    names = list(D["feature_names"])
    Xtr, ytr, Xva, yva, Xte, yte = (D[k] for k in ("X_train", "y_train", "X_val", "y_val", "X_test", "y_test"))
    mte = D["meta_test"]
    scaler = StandardScaler().fit(Xtr)                 # fitted on training windows only
    Str, Sva, Ste = scaler.transform(Xtr), scaler.transform(Xva), scaler.transform(Xte)
    pca = PCA(n_components=0.95, random_state=SEED).fit(Str)
    Ptr, Pva, Pte = pca.transform(Str), pca.transform(Sva), pca.transform(Ste)
    R = {"selection_basis": "Validation macro-F1; test used only for final evaluation.",
         "feature_provenance": f"Input feature archive: {Path(win_file).name}. This runner does not re-extract raw features.",
         "environment": environment(), "n_features": len(names), "pca_components": int(pca.n_components_),
         "sizes": {"train": len(ytr), "val": len(yva), "test": len(yte)},
         "class_counts": {s: np.bincount(y, minlength=5).tolist() for s, y in
                          (("train", ytr), ("val", yva), ("test", yte))},
         "models": {}, "tuning": {}}
    print("PCA components for 95% variance:", pca.n_components_)
    preds = {}
    fitted = {}

    def run(key, label, family, model, Xa, ya, Xb, note=""):
        p, tf, tp = timed_fit_predict(model, Xa, ya, Xb)
        r = evaluate(yte, p); r.update(label=label, family=family, fit_s=round(tf, 1),
                                       predict_ms_per_window=round(tp, 4), note=note)
        r["validation_macro_f1"] = float(f1_score(yva, model.predict(Pva if key == "M4" else Sva),
                                                   average="macro", labels=range(5), zero_division=0))
        R["models"][key] = r; preds[key] = p; fitted[key] = model
        print(f"{key:5s} {label:28s} macroF1={r['macro_f1']:.4f} FA={r['false_alarm_rate']:.4f} "
              f"det={r['attack_detection_rate']:.4f} fit={tf:.1f}s pred={tp:.4f}ms")
        return model

    # M1 Gaussian Naive Bayes
    run("M1", "Gaussian Naive Bayes", "Bayesian (parametric)", GaussianNB(), Str, ytr, Ste)
    # M2 LDA and QDA (regularisation tuned on validation)
    run("M2a", "LDA classifier", "Linear discriminant", LinearDiscriminantAnalysis(), Str, ytr, Ste)
    best = max([0.01, 0.1, 0.5], key=lambda a: f1_score(
        yva, QuadraticDiscriminantAnalysis(reg_param=a).fit(Str, ytr).predict(Sva), average="macro"))
    R["tuning"]["QDA_reg_param"] = best
    run("M2b", "QDA classifier", "Quadratic discriminant", QuadraticDiscriminantAnalysis(reg_param=best),
        Str, ytr, Ste)
    # M3 k-NN on a 60k stratified sample (k tuned on validation)
    Sk, yk = subsample(Str, ytr, 60000)
    scores = {k: f1_score(yva, KNeighborsClassifier(k, n_jobs=2).fit(Sk, yk).predict(Sva), average="macro")
              for k in (1, 3, 5, 11, 21)}
    kbest = max(scores, key=scores.get); R["tuning"]["kNN_k"] = {"best": kbest, "val_macro_f1": scores}
    run("M3", f"k-NN (k={kbest})", "Non-parametric", KNeighborsClassifier(kbest, n_jobs=2), Sk, yk, Ste,
        "60k training sample")
    # M4 SVM (RBF kernel) on PCA features, 30k sample (C tuned on validation)
    Pk, yk2 = subsample(Ptr, ytr, 30000)
    scores = {}
    for C in (1, 10, 100):
        m = SVC(C=C, gamma="scale", class_weight="balanced").fit(Pk, yk2)
        scores[C] = f1_score(yva, m.predict(Pva), average="macro")
    Cbest = max(scores, key=scores.get); R["tuning"]["SVM_C"] = {"best": Cbest, "val_macro_f1": scores}
    run("M4", f"SVM, RBF kernel (C={Cbest})", "Kernel method",
        SVC(C=Cbest, gamma="scale", class_weight="balanced"), Pk, yk2, Pte, "PCA features, 30k sample")
    # M5 Random Forest (depth tuned on validation), 3 seeds
    scores = {}
    for depth in (12, 20, None):
        m = RandomForestClassifier(100, max_depth=depth, class_weight="balanced_subsample",
                                   n_jobs=2, random_state=SEED).fit(Str, ytr)
        scores[str(depth)] = f1_score(yva, m.predict(Sva), average="macro")
    dbest = max(scores, key=scores.get); R["tuning"]["RF_max_depth"] = {"best": dbest, "val_macro_f1": scores}
    depth = None if dbest == "None" else int(dbest)
    rf = run("M5", "Random Forest", "Ensemble of decision trees",
             RandomForestClassifier(200, max_depth=depth, class_weight="balanced_subsample",
                                    n_jobs=2, random_state=SEED), Str, ytr, Ste)
    # M6 Neural network (MLP), 3 seeds
    mlp = run("M6", "Neural network (MLP 64-32)", "Neural network",
              MLPClassifier((64, 32), early_stopping=False, max_iter=100, n_iter_no_change=12, random_state=SEED), Str, ytr, Ste)
    seeds = {"M5": [], "M6": []}
    for s in (1, 2, 3):
        seeds["M5"].append(f1_score(yte, RandomForestClassifier(200, max_depth=depth,
                           class_weight="balanced_subsample", n_jobs=2, random_state=s).fit(Str, ytr).predict(Ste),
                           average="macro"))
        seeds["M6"].append(f1_score(yte, MLPClassifier((64, 32), early_stopping=False, max_iter=100,
                           random_state=s).fit(Str, ytr).predict(Ste), average="macro"))
    R["seeds"] = {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "runs": v} for k, v in seeds.items()}

    # M7 GMM novelty detector: trained on NORMAL windows only, threshold = 1% false alarms on val
    # Separate normal-only scaler/PCA: even the novelty projection has never seen attacks.
    normal = Xtr[ytr == 0]
    gmm_scaler = StandardScaler().fit(normal)
    gmm_pca = PCA(n_components=.95, random_state=SEED).fit(gmm_scaler.transform(normal))
    Pn = gmm_pca.transform(gmm_scaler.transform(normal))
    Gva = gmm_pca.transform(gmm_scaler.transform(Xva[yva == 0]))
    Gte = gmm_pca.transform(gmm_scaler.transform(Xte))
    scores = {}
    for k in (2, 4, 8):
        g = GaussianMixture(k, covariance_type="full", random_state=SEED).fit(Pn)
        scores[k] = float(g.bic(Pn))
    kg = min(scores, key=scores.get); R["tuning"]["GMM_components"] = {"best": kg, "normal_train_bic": scores}
    t0 = time.time(); gmm = GaussianMixture(kg, covariance_type="full", random_state=SEED).fit(Pn)
    fit_s = time.time() - t0
    thr = np.percentile(gmm.score_samples(Gva), 1)
    t0 = time.time(); ll = gmm.score_samples(Gte); tp = 1000 * (time.time() - t0) / len(Gte)
    flag = ll < thr
    R["models"]["M7"] = {"label": f"GMM novelty detector ({kg} parts)", "family": "Unsupervised (density)",
                         "fit_s": round(fit_s, 1), "predict_ms_per_window": round(tp, 4),
                         "binary_only": True, "auc": float(roc_auc_score(yte != 0, -ll)),
                         "false_alarm_rate": float(flag[yte == 0].mean()),
                         "attack_detection_rate": float(flag[yte != 0].mean()),
                         "per_attack_detection": {CLASSES[c]: float(flag[yte == c].mean()) for c in range(1, 5)}}
    print("M7 GMM", R["models"]["M7"])

    # ---- best supervised model, McNemar test against runner-up
    sup = [k for k in R["models"] if not R["models"][k].get("binary_only")]
    ranked = sorted(sup, key=lambda k: -R["models"][k]["validation_macro_f1"])
    a, b = ranked[0], ranked[1]
    ca, cb = preds[a] == yte, preds[b] == yte
    n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    stat = max(abs(n01 - n10) - 1, 0) ** 2 / max(n01 + n10, 1)
    R["ranking"] = ranked
    R["test_ranking"] = sorted(sup, key=lambda k: -R["models"][k]["macro_f1"])
    R["mcnemar"] = {"a": a, "b": b, "a_right_b_wrong": n01, "b_right_a_wrong": n10,
                    "chi2": float(stat), "p_value": float(chi2.sf(stat, 1))}
    print("ranking", ranked, R["mcnemar"])

    best = ranked[0]
    R["best_model"] = best
    p = preds[best]

    # ---- feature importance (Random Forest)
    imp = rf.feature_importances_
    order = np.argsort(-imp)
    R["rf_importance"] = [(names[i], float(imp[i])) for i in order[:15]]

    # ---- error analysis for the best model
    wrong = p != yte
    af = mte[:, 3]
    R["errors_best"] = {
        "n_wrong": int(wrong.sum()), "n_test": int(len(yte)),
        "missed_attacks": int(((yte != 0) & (p == 0)).sum()),
        "false_alarms": int(((yte == 0) & (p != 0)).sum()),
        "wrong_attack_type": int(((yte != 0) & (p != 0) & (p != yte)).sum()),
        "missed_with_attack_frac_lt_10pct": int(((yte != 0) & (p == 0) & (af < 0.10)).sum()),
        "attack_frac_of_missed": np.percentile(af[(yte != 0) & (p == 0)], [25, 50, 75]).tolist()
        if ((yte != 0) & (p == 0)).any() else [],
        "false_alarm_source_file": {CLASSES[c]: int(((yte == 0) & (p != 0) & (mte[:, 0] == c)).sum())
                                    for c in range(5)},
    }
    print("errors", R["errors_best"])

    # ---- detection latency per attack episode (best model)
    lat = {c: [] for c in CLASSES[1:]}; missed = {c: 0 for c in CLASSES[1:]}
    latency_available = {c: False for c in CLASSES[1:]}
    for c in range(1, 5):
        if not parsed_dir or not Path(parsed_dir, f"{CLASSES[c]}.npz").is_file():
            continue
        d = dict(np.load(f"{parsed_dir}/{CLASSES[c]}.npz"))
        latency_available[CLASSES[c]] = True
        pieces = [s["ts"][s["flag"] == 1] for s in split_file(d)["test"]]
        tt = np.concatenate(pieces) if pieces else np.array([])
        if not len(tt):
            continue
        cuts = np.flatnonzero(np.diff(tt) > 0.5)
        starts = np.r_[tt[0], tt[cuts + 1]]; ends = np.r_[tt[cuts], tt[-1]]
        mine = mte[:, 0] == c
        ws, we, pp = mte[mine, 1], mte[mine, 2], p[mine]
        for s0, e0 in zip(starts, ends):
            hit = (we >= s0) & (ws <= e0) & (pp != 0)
            if hit.any():
                lat[CLASSES[c]].append(float((we[hit].min() - s0) * 1000))
            else:
                missed[CLASSES[c]] += 1
    R["latency_ms"] = {c: {"available": latency_available[c],
                           "episodes": len(v) + missed[c] if latency_available[c] else None,
                           "detected": len(v) if latency_available[c] else None,
                           "median": float(np.median(v)) if v else None,
                           "p90": float(np.percentile(v, 90)) if v else None} for c, v in lat.items()}
    R["latency_note"] = "Requires raw parsed recordings; null values mean not measured, not zero latency."
    print("latency", R["latency_ms"])

    # ---- leakage experiment: random window split vs our time-ordered split
    Xall = np.concatenate([Xtr, Xva, Xte]); yall = np.concatenate([ytr, yva, yte])
    i_tr, i_te = train_test_split(np.arange(len(yall)), test_size=0.3, stratify=yall, random_state=SEED)
    sc2 = StandardScaler().fit(Xall[i_tr])
    A, B = sc2.transform(Xall[i_tr]), sc2.transform(Xall[i_te])
    leak = {}
    for key, mk in (("M1", lambda: GaussianNB()),
                    ("M3", lambda: KNeighborsClassifier(kbest, n_jobs=2)),
                    ("M5", lambda: RandomForestClassifier(200, max_depth=depth, class_weight="balanced_subsample",
                                                          n_jobs=2, random_state=SEED)),
                    ("M6", lambda: MLPClassifier((64, 32), early_stopping=False, max_iter=100, random_state=SEED))):
        if key == "M3":
            Ak, yk3 = subsample(A, yall[i_tr], 60000)
            pr = mk().fit(Ak, yk3).predict(B)
        else:
            pr = mk().fit(A, yall[i_tr]).predict(B)
        leak[key] = {"random_split_macro_f1": float(f1_score(yall[i_te], pr, average="macro")),
                     "time_split_macro_f1": R["models"][key]["macro_f1"]}
    R["leakage"] = leak
    print("leakage", leak)

    # ---- unseen-attack test: leave one attack out of training (RF and MLP), compare with GMM
    loo = {}
    for c in range(1, 5):
        keep = ytr != c
        loo_scaler = StandardScaler().fit(Xtr[keep])
        Ltr, Lte = loo_scaler.transform(Xtr[keep]), loo_scaler.transform(Xte[yte == c])
        # Fixed hyperparameters: the excluded attack does not tune the models either.
        rf_l = RandomForestClassifier(100, class_weight="balanced_subsample", n_jobs=2,
                                      random_state=SEED).fit(Ltr, ytr[keep])
        mlp_l = MLPClassifier((64, 32), early_stopping=False, max_iter=100, random_state=SEED).fit(Ltr, ytr[keep])
        loo[CLASSES[c]] = {"rf_flagged_as_attack": float((rf_l.predict(Lte) != 0).mean()),
                           "mlp_flagged_as_attack": float((mlp_l.predict(Lte) != 0).mean()),
                           "gmm_flagged_as_attack": R["models"]["M7"]["per_attack_detection"][CLASSES[c]]}
    R["leave_one_attack_out"] = loo
    print("LOAO", loo)

    # ---- two-stage system: GMM (is it unusual?) + best classifier (which attack?)
    final = np.where(p != 0, p, np.where(flag, 5, 0))      # 5 = unknown anomaly
    R["two_stage"] = {"false_alarm_rate": float((final[yte == 0] != 0).mean()),
                      "attack_detection_rate": float((final[yte != 0] != 0).mean()),
                      "unknown_anomaly_windows": int((final == 5).sum())}
    print("two-stage", R["two_stage"])

    # ---- save everything for the figures, the AI helper and the dashboard
    with open(f"{out}/results.json", "w") as f:
        json.dump(R, f, indent=2)
    zin = Pte if best == "M4" else Ste
    confidence = fitted[best].predict_proba(zin).max(1) if hasattr(fitted[best], "predict_proba") else np.full(len(yte), np.nan)
    np.savez_compressed(f"{out}/predictions.npz", y_test=yte, meta_test=mte, X_test=Xte,
                        **{f"pred_{k}": v for k, v in preds.items()}, pred_best=p, gmm_ll=ll, gmm_thr=thr,
                        confidence=confidence, final=final)
    bundle = {"schema_version": SCHEMA_VERSION, "environment": environment(),
                 "normal_mean": normal.mean(0), "normal_std": normal.std(0),
                 "scaler": scaler, "pca": pca, "clf": fitted[best], "clf_key": best,
                 "clf_uses_pca": best == "M4", "gmm": gmm, "gmm_thr": thr,
                 "gmm_scaler": gmm_scaler, "gmm_pca": gmm_pca,
                 "feature_names": names}
    joblib.dump(bundle, f"{out}/model_bundle.joblib", compress=3)
    # Keep every compared estimator, not just the selected dashboard classifier.
    from export_all_models import save_collection
    save_collection(bundle, fitted, Path(out)/"all_models.joblib")
    # 2-D views for the slides (sample of test windows)
    rs = np.random.RandomState(SEED); idx = rs.choice(len(yte), min(len(yte), 6000), replace=False)
    lda2 = LinearDiscriminantAnalysis(n_components=2).fit(Str, ytr)
    np.savez_compressed(f"{out}/views.npz", y=yte[idx], pca=Pte[idx, :2], lda=lda2.transform(Ste[idx]),
                        pca_var=pca.explained_variance_ratio_)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("windows")
    parser.add_argument("parsed_dir", help="Parsed recordings directory, or - when only cached features are available")
    parser.add_argument("results_dir")
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        main(args.windows, None if args.parsed_dir == "-" else args.parsed_dir, args.results_dir)
