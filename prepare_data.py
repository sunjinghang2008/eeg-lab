"""下载 BCI Competition IV 2a 并做统一预处理，存成每个被试一个 .npz。

    python prepare_data.py --subjects 1        # 先跑一个被试，约 100 MB
    python prepare_data.py --subjects all      # 全部 9 个被试

预处理（运动想象的常规做法）：
    带通 8–32 Hz   —— 只保留 mu/beta 节律，运动想象主要信息在这里
    重采样 128 Hz  —— 原数据 250 Hz，降到 128 足够且省一半内存
    分段 0.5–3.5 s —— 提示出现后的想象窗口，掐掉开头和结尾的过渡
    基线不做     —— 后面用训练集统计量做标准化，避免测试集信息泄漏

产出：
    data/bci2a/subj-1.npz    X (trials, channels, time) float32 / y int / session str
    data/bci2a/meta.json     通道名、类别名、采样率
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subjects", default="1", help="'1' / '1,2,3' / 'all'")
    ap.add_argument("--out", default="data/bci2a")
    ap.add_argument("--fmin", type=float, default=8.0)
    ap.add_argument("--fmax", type=float, default=32.0)
    ap.add_argument("--tmin", type=float, default=0.5)
    ap.add_argument("--tmax", type=float, default=3.5)
    ap.add_argument("--resample", type=int, default=128)
    args = ap.parse_args()

    from moabb.datasets import BNCI2014_001
    from moabb.paradigms import MotorImagery

    dataset = BNCI2014_001()
    subjects = list(range(1, 10)) if args.subjects == "all" else [
        int(s) for s in args.subjects.split(",")]

    paradigm = MotorImagery(
        n_classes=4, fmin=args.fmin, fmax=args.fmax,
        tmin=args.tmin, tmax=args.tmax, resample=args.resample,
    )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"下载并预处理被试 {subjects}（首次会下载约 1 GB）…")
    X, y, meta = paradigm.get_data(dataset=dataset, subjects=subjects)

    classes = sorted(set(y))
    cls2id = {c: i for i, c in enumerate(classes)}
    y_id = np.array([cls2id[c] for c in y], dtype=np.int64)

    subj = meta["subject"].to_numpy()
    sess = meta["session"].to_numpy()
    # MOABB 各版本对通道名的暴露方式不一致，取不到就用 ch0..chN
    ch_names = list(getattr(paradigm, "channels", None) or [])
    if not ch_names:
        ch_names = [f"ch{i}" for i in range(X.shape[1])]

    for s in subjects:
        m = subj == s
        if not m.any():
            continue
        np.savez_compressed(
            out / f"subj-{s}.npz",
            X=X[m].astype(np.float32),
            y=y_id[m],
            session=sess[m],
        )
        print(f"  被试 {s}: {m.sum():4d} trials, "
              f"session={sorted(set(sess[m]))}, shape={X[m].shape}")

    meta_info = {
        "dataset": "BNCI2014_001 (BCI Competition IV 2a)",
        "channels": ch_names,
        "n_channels": len(ch_names),
        "classes": classes,
        "sfreq": args.resample,
        "tmin": args.tmin,
        "tmax": args.tmax,
        "n_times": X.shape[-1],
        "preprocessing": f"bandpass {args.fmin}-{args.fmax} Hz, "
                         f"resample {args.resample} Hz, epoch {args.tmin}-{args.tmax}s",
    }
    (out / "meta.json").write_text(json.dumps(meta_info, ensure_ascii=False, indent=2),
                                   encoding="utf-8")

    print(f"\n保存到 {out}")
    print(f"  通道 {len(ch_names)} 个，类别 {classes}")
    print(f"  每个 trial 形状 (channels={len(ch_names)}, times={X.shape[-1]})")
    print(f"  下一步：python baseline.py --data {out}  （传统方法基线）")
    print(f"          python train.py --data {out}     （EEGNet）")


if __name__ == "__main__":
    main()
