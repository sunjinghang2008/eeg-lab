"""把 train.py 的结果画出来：每被试准确率 + 混淆矩阵 + 训练曲线。

    python eval.py --run runs/eegnet_1207_1015
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args()

    run = Path(args.run)
    data = json.loads((run / "results.json").read_text(encoding="utf-8"))
    subjects = sorted(data["subjects"], key=int)
    accs = [data["subjects"][s]["acc"] for s in subjects]
    classes = data.get("classes")
    if not classes:
        raise SystemExit("Missing classes: rerun training with dataset class metadata.")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))

    ax = axes[0]
    ax.bar([f"S{s}" for s in subjects], accs, color="tab:blue", alpha=0.85)
    ax.axhline(0.25, ls="--", color="gray", lw=1)
    ax.text(0, 0.255, "chance 25%", fontsize=8, color="gray")
    ax.axhline(np.mean(accs), ls=":", color="tab:red", lw=1.2)
    ax.set_ylim(0, 1)
    ax.set_ylabel("test accuracy")
    ax.set_title(f"per-subject  (mean {np.mean(accs):.3f})")
    ax.grid(alpha=0.25, axis="y")

    ax = axes[1]
    cm = np.sum([data["subjects"][s]["confusion"] for s in subjects], axis=0)
    cm_norm = cm / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(4), classes, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(4), classes, fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("confusion (all subjects pooled)")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm_norm[i, j]:.2f}", ha="center", va="center",
                    fontsize=8, color="white" if cm_norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)

    ax = axes[2]
    for s in subjects:
        h = data["subjects"][s]["history"]
        ax.plot([x["epoch"] for x in h], [x["val_acc"] for x in h], lw=1, alpha=0.6, label=f"S{s}")
    ax.axhline(0.25, ls="--", color="gray", lw=1)
    ax.set_xlabel("epoch")
    ax.set_ylabel("val accuracy")
    ax.set_title("validation curves")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=6, ncol=2)

    fig.tight_layout()
    out = run / "eval.png"
    fig.savefig(out, dpi=120)
    print(f"-> {out}")

    print(f"\n{'subj':>5}{'acc':>8}{'val':>8}{'seed_mean':>11}{'seed_std':>10}")
    for s in subjects:
        r = data["subjects"][s]
        be = r.get("best_epoch", 0)
        be = sum(be) / len(be) if isinstance(be, list) else be
        sm = r.get("seed_mean", r["acc"])
        ss = r.get("seed_std", 0.0)
        print(f"{s:>5}{r['acc']:>8.3f}{r['val_acc']:>8.3f}{sm:>11.3f}{ss:>10.3f}")
    print(f"{'mean':>5}{np.mean(accs):>8.3f}{'':>18}{'':>10}   (chance 0.250)")


if __name__ == "__main__":
    main()
