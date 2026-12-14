"""Four-command writing: three navigation branches and back/delete.

The simulator uses class-conditional resampling of held-out EEG predictions.
It assumes an oracle user who knows the target and notices errors immediately.
This is not chronological replay, real-time BCI, or thought-to-text decoding.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np

ALPHABET = "abcdefghijklmnopqrstuvwxyz .,!?"


def options(text, suggestions):
    phrases = [p for p in suggestions.get(text, []) if p and p.isascii()]
    return list(dict.fromkeys(phrases[:3] + list(ALPHABET)))


def branches(items):
    width = math.ceil(len(items)/3)
    return [items[i*width:(i+1)*width] for i in range(3)]


def desired(text, target, items):
    if not target.startswith(text):
        return None
    remaining = target[len(text):]
    matches = [s for s in items if remaining.startswith(s)]
    return max(matches, key=len) if matches else None


def simulate(probs, labels, target, suggestions=None, threshold=0, seed=0,
             max_attempts=2000, seconds_per_trial=4):
    if not 0<=threshold<=1 or max_attempts<1 or seconds_per_trial<=0:
        raise ValueError("Invalid threshold, attempt cap or trial duration")
    if any(c not in ALPHABET for c in target):
        raise ValueError("Targets must use lowercase English letters, spaces and punctuation")
    suggestions = suggestions or {}
    probs=np.asarray(probs,dtype=float)
    labels=np.asarray(labels,dtype=int)
    if probs.shape != (len(labels),4) or not np.isfinite(probs).all() or (probs<0).any() or not np.allclose(probs.sum(1),1,atol=1e-4):
        raise ValueError("Expected normalized finite probabilities with shape (trials,4)")
    queues={c:np.flatnonzero(labels==c) for c in range(4)}
    if any(len(v)==0 for v in queues.values()):
        raise ValueError("Need held-out predictions for all four classes")
    rng=np.random.default_rng(seed)
    text=""
    stack=[]
    items=options(text,suggestions)
    trace=[]
    wrong=reject=deletions=0
    for attempt in range(max_attempts):
        if text==target:
            break
        choice=desired(text,target,items)
        groups=branches(items)
        intent=3 if choice is None else next(i for i,g in enumerate(groups) if choice in g)
        trial=int(rng.choice(queues[intent]))
        p=probs[trial]
        command=int(p.argmax())
        accepted=float(p.max())>=threshold
        before=text
        if not accepted:
            reject+=1
        else:
            wrong+=int(command!=intent)
            if command==3:
                if stack:
                    items=stack.pop()
                else:
                    text=text[:-1]
                    deletions+=1
                    items=options(text,suggestions)
            elif groups[command]:
                group=groups[command]
                if len(group)==1:
                    text+=group[0]
                    stack=[]
                    items=options(text,suggestions)
                else:
                    stack.append(items)
                    items=group
        trace.append({"attempt":attempt+1,"intent":intent,"command":command,"accepted":accepted,
                      "confidence":float(p.max()),"replay_index":trial,"text_before":before,"text":text})
    completed=text==target
    return {"target":target,"completed":completed,"output":text,"attempts":len(trace),
            "wrong_commands":wrong,"rejected":reject,"deletions":deletions,
            "simulated_seconds":len(trace)*seconds_per_trial,
            "selections_per_correct_character":len(trace)/len(target) if completed else None,
            "trace":trace}


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument("--predictions",required=True)
    ap.add_argument("--suggestions",help="JSON from gpt-lab/tools/export_candidates.py")
    ap.add_argument("--target",default="the little fox went home")
    ap.add_argument("--thresholds",default="0,0.5,0.7")
    ap.add_argument("--seeds",default="0,1,2,3,4")
    ap.add_argument("--max-attempts",type=int,default=2000)
    ap.add_argument("--seconds-per-trial",type=float,default=4)
    ap.add_argument("--out",required=True)
    args=ap.parse_args()
    with np.load(args.predictions,allow_pickle=False) as d:
        probs,labels,classes=d["probs"],d["y"],d["classes"].tolist()
    exported=json.loads(Path(args.suggestions).read_text(encoding="utf-8")) if args.suggestions else {}
    suggestions=exported.get("suggestions",{})
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False)
    runs=[]
    for mode,bank in [("keyboard",{}),("gpt_candidates",suggestions)]:
        if mode=="gpt_candidates" and not args.suggestions:
            continue
        for threshold in map(float,args.thresholds.split(",")):
            for seed in map(int,args.seeds.split(",")):
                r=simulate(probs,labels,args.target,bank,threshold,seed,args.max_attempts,args.seconds_per_trial)
                r.update(mode=mode,threshold=threshold,seed=seed)
                runs.append(r)
    payload={"protocol":"class-conditional bootstrap; oracle intent and immediate error detection",
             "classes":classes,"command_mapping":"class id 0/1/2 -> navigation; 3 -> back/delete",
             "threshold_policy":"sensitivity analysis only; not selected on target test data",
             "prediction_sha256":hashlib.sha256(Path(args.predictions).read_bytes()).hexdigest(),
             "candidate_provenance":{k:v for k,v in exported.items() if k!="suggestions"},
             "runs":runs}
    (out/"results.json").write_text(json.dumps(payload,indent=2),encoding="utf-8")
    # A standalone manual UI uses the exact same candidate bank as the simulator.
    template=Path(__file__).with_name("writing_demo.html").read_text(encoding="utf-8")
    ui={"suggestions":suggestions,"target":args.target,
        "summary":[{k:v for k,v in r.items() if k!="trace"} for r in runs]}
    safe=json.dumps(ui,ensure_ascii=True).replace("<","\\u003c")
    (out/"demo.html").write_text(template.replace("/*__DATA__*/",safe),encoding="utf-8")
    for mode in sorted(set(r["mode"] for r in runs)):
        values=[r for r in runs if r["mode"]==mode and r["threshold"]==0]
        print(mode, "completed",sum(r["completed"] for r in values),"/",len(values),
              "mean attempts",round(float(np.mean([r["attempts"] for r in values])),1))


if __name__=="__main__":
    main()
