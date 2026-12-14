"""Plot calibration cost from one run's results.json."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument("--run",required=True)
    args=ap.parse_args()
    root=Path(args.run)
    rows=json.loads((root/"results.json").read_text(encoding="utf-8"))
    fig,ax=plt.subplots(figsize=(8,5))
    for method in sorted({r['method'] for r in rows}):
        selected=[r for r in rows if r['method']==method]
        for subject in sorted({r['subject'] for r in selected}):
            data=sorted([r for r in selected if r['subject']==subject],key=lambda r:r['budget'])
            ax.plot([r['budget'] for r in data],[r['accuracy'] for r in data],alpha=.15,lw=1)
        budgets=sorted({r['budget'] for r in selected})
        means=[np.mean([r['accuracy'] for r in selected if r['budget']==k]) for k in budgets]
        ax.plot(budgets,means,'o-',lw=2.5,label=f'{method}: subject mean')
    ax.axhline(.25,ls='--',color='gray',label='chance')
    ax.set(xlabel='Labeled calibration trials (target session 0)',ylabel='Accuracy (fixed target session 1)',ylim=(0,1))
    ax.legend();ax.grid(alpha=.15);fig.tight_layout()
    fig.savefig(root/'calibration.png',dpi=160)


if __name__=='__main__': main()
