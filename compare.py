"""把 CSP 基线和 EEGNet 的结果并排打印。

    python compare.py runs/baseline_csp.json runs/eegnet_xxxx/results.json
"""

import json
import sys


def main() -> None:
    base = json.load(open(sys.argv[1], encoding="utf-8"))
    net = json.load(open(sys.argv[2], encoding="utf-8"))

    print(f"{'subj':>5}{'CSP+LDA':>10}{'EEGNet':>10}{'diff':>8}")
    for s in sorted(base["subjects"], key=int):
        a = base["subjects"][s]
        b = net["subjects"][s]["acc"]
        print(f"{s:>5}{a:>10.3f}{b:>10.3f}{b - a:>+8.3f}")
    print(f"{'mean':>5}{base['mean_acc']:>10.3f}{net['mean_acc']:>10.3f}"
          f"{net['mean_acc'] - base['mean_acc']:>+8.3f}")
    print(f"{'std':>5}{base['std_acc']:>10.3f}{net['std_acc']:>10.3f}")


if __name__ == "__main__":
    main()
