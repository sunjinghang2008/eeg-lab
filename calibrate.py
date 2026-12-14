"""Leave-one-subject-out decoding with a fixed target-session test set.

Target session 0 supplies nested labeled calibration samples; session 1 is
never fitted or used for model selection. A source subject is held out for
EEGNet early stopping. --ea uses pooled SOURCE training whitening; with >=2
calibration trials a separate target transform is fitted on calibration only.
This is deliberately distinct from full-test-session transductive EA.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path
import numpy as np
from sklearn.metrics import confusion_matrix
from data_utils import calibration_order, load_subject, split_sessions, standardize
from align import mean_covariance, whitening_matrix


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def transform(X, W):
    return np.einsum("cd,ndt->nct", W, X).astype(np.float32)


def fit_predict(Xtr, ytr, Xva, yva, Xte, cfg, method, seeds, device):
    if method == "csp":
        import mne
        mne.set_log_level("ERROR")
        from mne.decoding import CSP
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        from sklearn.pipeline import make_pipeline
        clf = make_pipeline(CSP(n_components=4, reg="ledoit_wolf", log=True),
                            LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"))
        clf.fit(Xtr.astype(float), ytr)
        t = time.perf_counter()
        p = clf.predict_proba(Xte.astype(float))
        return [p], {"predict_ms_per_trial": (time.perf_counter()-t)*1000/len(Xte),
                     "model_seeds": [], "early_stop_epochs": []}
    import torch
    from torch.utils.data import DataLoader
    from train import ArrayDataset, predict_probs, train_one_seed
    probs, epochs = [], []
    n_classes = len(set(ytr))
    loader = DataLoader(ArrayDataset(Xte, np.zeros(len(Xte), dtype=int)),
                        batch_size=cfg["batch_size"])
    elapsed = 0.0
    for seed in seeds:
        model, _, ep, _ = train_one_seed(Xtr, ytr, Xva, yva, cfg, device, seed, n_classes)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        t = time.perf_counter()
        p, _ = predict_probs(model, loader, device)
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        elapsed += time.perf_counter() - t
        probs.append(p)
        epochs.append(ep)
        del model
    return probs, {"predict_ms_per_trial": elapsed*1000/len(Xte),
                   "model_seeds": seeds, "early_stop_epochs": epochs}


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument("--data", default="data/bci2a")
    ap.add_argument("--subjects", default="all", help="Target subjects; all others remain sources")
    ap.add_argument("--budgets", default="0,4,8,16,32")
    ap.add_argument("--methods", default="csp,eegnet")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--split-seed", type=int, default=2026)
    ap.add_argument("--config", default="configs/bci2a.json")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--ea", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    budgets = sorted(set(map(int, args.budgets.split(","))))
    methods = args.methods.split(",")
    seeds = list(map(int, args.seeds.split(",")))
    if not budgets or min(budgets) < 0 or not seeds or not set(methods) <= {"csp", "eegnet"}:
        ap.error("Invalid budgets, seeds or methods")
    root, out = Path(args.data), Path(args.out)
    ids = sorted(int(p.stem.split("-")[1]) for p in root.glob("subj-*.npz"))
    targets = ids if args.subjects == "all" else list(map(int, args.subjects.split(",")))
    if len(ids) < 3 or not set(targets) <= set(ids):
        ap.error("Need >=3 subjects and valid targets")
    meta = json.loads((root/"meta.json").read_text(encoding="utf-8-sig"))
    cfg0 = json.loads(Path(args.config).read_text(encoding="utf-8-sig"))
    cfg = dict(cfg0["train"], model=cfg0["model"])
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if cfg["epochs"] < 1:
        ap.error("epochs must be positive")
    out.mkdir(parents=True, exist_ok=False)
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    manifest = {"protocol": "LOSO; target session0 calibration; fixed session1 test",
                "ea_protocol": "source pooled whitening; calibration-only target whitening" if args.ea else "none",
                "arguments": vars(args), "config": cfg, "classes": meta["classes"],
                "python": platform.python_version(), "numpy": np.__version__, "git_sha": commit,
                "source_sha256": {p: digest(Path(__file__).parent/p) for p in
                                  ("calibrate.py", "train.py", "models.py", "data_utils.py", "align.py")},
                "data_sha256": {str(s): digest(root/f"subj-{s}.npz") for s in ids}}
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    data = {s: load_subject(root, s) for s in ids}
    rows, splits = [], {}
    for target in targets:
        source_ids = [s for s in ids if s != target]
        val_id = source_ids[-1]
        fit_ids = source_ids[:-1]
        Xsource = np.concatenate([data[s][0] for s in fit_ids])
        ysource = np.concatenate([data[s][1] for s in fit_ids])
        Xval, yval, _ = data[val_id]
        X, y, session = data[target]
        csession, tsession = split_sessions(session)
        pool = np.flatnonzero(session == csession)
        test = np.flatnonzero(session == tsession)
        order = pool[calibration_order(y[pool], args.split_seed + target)]
        if max(budgets) > len(order):
            raise ValueError("Calibration budget exceeds available trials")
        splits[str(target)] = {"source_fit": fit_ids, "source_validation": val_id,
                               "csp_fit_subjects": source_ids,
                               "calibration_order": order.tolist(), "test_indices": test.tolist()}
        for budget in budgets:
            cal = order[:budget]
            Xs, Xv, Xc, Xt = Xsource, Xval, X[cal], X[test]
            if args.ea:
                Ws = whitening_matrix(mean_covariance(Xsource.astype(float)))
                Wt = whitening_matrix(mean_covariance(Xc.astype(float))) if budget >= 2 else Ws
                Xs, Xv, Xc, Xt = transform(Xs, Ws), transform(Xv, Ws), transform(Xc, Wt), transform(Xt, Wt)
            Xtr = np.concatenate([Xs, Xc])
            ytr = np.concatenate([ysource, y[cal]])
            Xtr, Xv, Xt = standardize(Xtr, Xv, Xt)
            for method in methods:
                # CSP has no early stopping: include the held-out source as training data.
                fitX, fitY = (np.concatenate([Xtr, Xv]), np.concatenate([ytr, yval])) if method == "csp" else (Xtr, ytr)
                start = time.perf_counter()
                probs, extra = fit_predict(fitX, fitY, Xv, yval, Xt, cfg, method, seeds, args.device)
                p = np.mean(probs, axis=0)
                pred, truth = p.argmax(1), y[test]
                stem = f"s{target}_{method}_k{budget}"
                np.savez_compressed(out/f"{stem}_predictions.npz", probs=p, y=truth,
                                    trial_indices=test, classes=np.asarray(meta["classes"]))
                row = {"subject": target, "method": method, "budget": budget,
                       "accuracy": float(np.mean(pred == truth)), "n_test": len(test),
                       "seed_accuracy": [float(np.mean(q.argmax(1)==truth)) for q in probs],
                       "confusion": confusion_matrix(truth, pred, labels=range(len(meta["classes"]))).tolist(),
                       "elapsed_s": time.perf_counter()-start, **extra}
                rows.append(row)
                print(f"S{target} {method} k={budget}: {row['accuracy']:.4f}", flush=True)
                (out/"results.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (out/"splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    with (out/"summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "budget", "mean_accuracy", "worst_subject", "subjects"])
        writer.writeheader()
        for method in methods:
            for k in budgets:
                values = [r["accuracy"] for r in rows if r["method"]==method and r["budget"]==k]
                writer.writerow(dict(method=method, budget=k, mean_accuracy=float(np.mean(values)),
                                     worst_subject=float(np.min(values)), subjects=len(values)))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
