"""传统方法基线：CSP + LDA。不需要 GPU，几秒跑完一个被试。

    python baseline.py --data data/bci2a --subjects all

为什么先做这个：如果 EEGNet 只比它高 3 个点，那这 3 个点可能只是随机波动。
先有基线，才知道深度模型值不值。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import make_pipeline

from data_utils import load_subject, standardize, split_sessions


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/bci2a")
    ap.add_argument("--subjects", default="1")
    ap.add_argument("--n-components", type=int, default=4)
    ap.add_argument("--out", default="runs/baseline_csp.json")
    ap.add_argument("--ea", action="store_true", help="欧氏对齐")
    args = ap.parse_args()

    from mne.decoding import CSP

    data_dir = Path(args.data)
    subjects = list(range(1, 10)) if args.subjects == "all" else [int(s) for s in args.subjects.split(",")]

    accs = {}
    for s in subjects:
        X, y, sess = load_subject(data_dir, s)
        if args.ea:
            from align import align_sessions
            X = align_sessions(X, sess)
        train_sess, test_sess = split_sessions(sess)
        tr, te = sess == train_sess, sess == test_sess

        Xtr, Xte = standardize(X[tr], X[te])
        clf = make_pipeline(
            CSP(n_components=args.n_components, reg=None, log=True, norm_trace=False),
            LinearDiscriminantAnalysis(),
        )
        clf.fit(Xtr, y[tr])
        acc = float((clf.predict(Xte) == y[te]).mean())
        accs[s] = acc
        print(f"  被试 {s}: CSP+LDA test acc {acc:.3f}")

    a = np.array(list(accs.values()))
    print(f"\n平均 {a.mean():.3f} ± {a.std():.3f}  （随机猜测 0.250）")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(
        {"method": "CSP+LDA", "subjects": {str(k): v for k, v in accs.items()},
         "mean_acc": float(a.mean()), "std_acc": float(a.std())},
        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
