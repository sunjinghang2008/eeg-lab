"""Prepare full replay study; policy tuning uses source validation + writing DEV.

Target trial labels are used only for class-conditional simulation and scoring.
No target writing-test episode selects policy thresholds or candidate gates.
"""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path
import numpy as np


def queues(path):
    with np.load(path,allow_pickle=False) as d:p,y=d['probs'],d['y']
    return [dict(commands=p[y==c].argmax(1).tolist(),confidence=p[y==c].max(1).tolist()) for c in range(4)]


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--calibration',required=True);ap.add_argument('--candidates',required=True)
    ap.add_argument('--legacy',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--simulation-seeds',type=int,default=5);ap.add_argument('--cap',type=int,default=2000)
    ap.add_argument('--method',default='eegnet_adapt');ap.add_argument('--node',default='node')
    args=ap.parse_args();root,out=Path(args.calibration),Path(args.out)
    out.mkdir(parents=True,exist_ok=True)
    if not (root/'completed.json').exists():raise ValueError('Full calibration has not completed')
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    new=json.loads(Path(args.candidates).read_text(encoding='utf-8'))
    legacy=json.loads(Path(args.legacy).read_text(encoding='utf-8'))
    folds=[]
    for subject in manifest['targets']:
        for budget in manifest['budgets']:
            split=manifest['split_seeds'][0]
            validation=queues(root/f'validation_s{subject}_split{split}_{args.method}_k{budget}.npz')
            test=[dict(split_seed=split,queues=queues(root/f's{subject}_split{split}_{args.method}_k{budget}_predictions.npz')) for split in manifest['split_seeds']]
            folds.append(dict(subject=subject,budget=budget,validation=validation,test=test))
    input_data=dict(tasks=new['tasks'],suggestions=new['suggestions'],relative_scores=new['relative_scores'],
                    legacy=legacy['suggestions'],folds=folds,simulationSeeds=args.simulation_seeds,cap=args.cap)
    path=out/'input.json';path.write_text(json.dumps(input_data),encoding='utf-8')
    provenance=dict(method=args.method,policy_selection='source-validation EEG + writing DEV only, per outer subject and calibration budget',
                    simulation='class-conditional bootstrap, oracle immediate error detection; off-reference prefixes use keyboard',
                    checkpoint_sha256=new['checkpoint_sha256'],tokenizer_sha256=new['tokenizer_sha256'],
                    candidate_method=new['method'],input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    rng='xorshift32, independent deterministic stream per intended class; paired modes',
                    uncertainty_unit='subject; episodes and resampled trials are not independent participants')
    (out/'manifest.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
    subprocess.run([args.node,str(Path(__file__).with_name('writing_batch.cjs')),str(path.resolve()),str(out.resolve())],check=True)


if __name__=='__main__':main()
