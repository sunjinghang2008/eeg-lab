"""四组结果并排：CSP / CSP+EA / EEGNet / EEGNet+EA。

    python summary.py runs/baseline_csp.json runs/baseline_csp_ea.json \
        runs/eegnet_1207_1035/results.json runs/eegnet_1207_1313/results.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# 让中文标题正常显示（Windows 自带雅黑）
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

LABELS = ["CSP", "CSP+EA", "EEGNet", "EEGNet+EA"]
COLORS = ["#9ecae1", "#2171b5", "#fdae6b", "#d94801"]


def load(path: str) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return {s: v["acc"] if isinstance(v, dict) else v for s, v in d["subjects"].items()}


def main() -> None:
    runs = [load(p) for p in sys.argv[1:5]]
    subs = sorted(runs[0], key=int)

    print(f"{'subj':>5}" + "".join(f"{k:>11}" for k in LABELS))
    for s in subs:
        print(f"{s:>5}" + "".join(f"{r[s]:>11.3f}" for r in runs))
    means = [np.mean([r[s] for s in subs]) for r in runs]
    stds = [np.std([r[s] for s in subs]) for r in runs]
    print(f"{'mean':>5}" + "".join(f"{m:>11.3f}" for m in means))
    print(f"{'std':>5}" + "".join(f"{v:>11.3f}" for v in stds))
    print(f"\nEA 增益：CSP {means[1] - means[0]:+.3f}   EEGNet {means[3] - means[2]:+.3f}")

    x = np.arange(len(subs))
    w = 0.2
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, (r, lab, c) in enumerate(zip(runs, LABELS, COLORS)):
        ax.bar(x + (i - 1.5) * w, [r[s] for s in subs], w, label=lab, color=c)
    ax.axhline(0.25, ls="--", color="gray", lw=1)
    ax.text(-0.4, 0.26, "chance", fontsize=8, color="gray")
    ax.set_xticks(x, [f"S{s}" for s in subs])
    ax.set_ylabel("test accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("BCI IV 2a 被试内解码：欧氏对齐的效果"
                 f"（均值 {means[0]:.3f} / {means[1]:.3f} / {means[2]:.3f} / {means[3]:.3f}）")
    ax.legend(ncol=4, fontsize=9)
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    out = Path("runs/ea_summary.png")
    fig.savefig(out, dpi=130)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
