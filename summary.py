"""把多个结果并排：CSP / CSP+EA / EEGNet / EEGNet+EA / EEGNet+EA+3seed。

    python summary.py runs/baseline_csp.json runs/baseline_csp_ea.json \
        runs/eegnet_1207_1035/results.json runs/eegnet_1207_1313/results.json \
        runs/eegnet_ea_3seed_1208_1242/results.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

LABELS = ["CSP", "CSP+EA", "EEGNet", "EEGNet+EA", "EEGNet+EA\n3seed"]
COLORS = ["#9ecae1", "#2171b5", "#fdae6b", "#d94801", "#54278f"]


def load(path: str) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return {s: v["acc"] if isinstance(v, dict) else v for s, v in d["subjects"].items()}


def main() -> None:
    paths = sys.argv[1:]
    runs = [load(p) for p in paths]
    subs = sorted(runs[0], key=int)
    labels = LABELS[: len(runs)]

    print(f"{'subj':>5}" + "".join(f"{k.replace(chr(10), ' '):>14}" for k in labels))
    for s in subs:
        print(f"{s:>5}" + "".join(f"{r[s]:>14.3f}" for r in runs))
    means = [np.mean([r[s] for s in subs]) for r in runs]
    print(f"{'mean':>5}" + "".join(f"{m:>14.3f}" for m in means))

    x = np.arange(len(subs))
    w = 0.8 / len(runs)
    fig, ax = plt.subplots(figsize=(12, 5.2))
    for i, (r, lab, c) in enumerate(zip(runs, labels, COLORS)):
        ax.bar(x + (i - (len(runs) - 1) / 2) * w, [r[s] for s in subs], w, label=lab, color=c)
    ax.axhline(0.25, ls="--", color="gray", lw=1)
    ax.text(-0.45, 0.26, "chance", fontsize=8, color="gray")
    ax.set_xticks(x, [f"S{s}" for s in subs])
    ax.set_ylabel("test accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("BCI IV 2a 被试内解码：" + " / ".join(f"{m:.3f}" for m in means))
    ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.08))
    ax.grid(alpha=0.25, axis="y")
    fig.tight_layout()
    out = Path("runs/summary.png")
    fig.savefig(out, dpi=130)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
