"""Stable character navigation with an optional separate completion menu.

Unlike inserting phrases into the alphabet, suggestions never rearrange the
three character branches. Root command 3 opens [suggestion0,suggestion1,delete];
within a keyboard branch it still means back. No suggestion means direct delete.
"""
from __future__ import annotations
import math
import numpy as np
from writing import ALPHABET


def gate_candidates(export,minimum_score=.5,minimum_suffix=3):
    result={}
    for prefix,words in export.get('suggestions',{}).items():
        scores=export.get('relative_scores',{}).get(prefix,[0.]*len(words))
        selected=[w for w,p in zip(words,scores) if p>=minimum_score and len(w)>=minimum_suffix and all(c in ALPHABET for c in w)]
        if selected:result[prefix]=selected[:2]
    return result


def simulate_stable(probs,labels,target,suggestions=None,threshold=0,seed=0,
                    max_attempts=2000,seconds_per_trial=4,return_trace=False):
    if not target or any(c not in ALPHABET for c in target):raise ValueError('Invalid target')
    probs=np.asarray(probs,dtype=float);labels=np.asarray(labels,dtype=int)
    if probs.shape!=(len(labels),4) or not np.isfinite(probs).all() or not np.allclose(probs.sum(1),1,atol=1e-4):raise ValueError('Invalid probabilities')
    if not 0<=threshold<=1:raise ValueError('Invalid threshold')
    if max_attempts<1 or seconds_per_trial<=0 or (probs<0).any():raise ValueError('Invalid simulation parameters')
    queues=[np.flatnonzero(labels==c) for c in range(4)]
    if any(not len(q) for q in queues):raise ValueError('Need all four classes')
    # Paired simulations share the nth draw for each intended command separately.
    rngs=[np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    suggestions=suggestions or {};text='';stack=[];items=list(ALPHABET);menu=False
    trace=[];wrong=reject=deletions=consumed=0
    for attempt in range(max_attempts):
        if text==target:break
        candidates=suggestions.get(text,[])[:2]
        correct=target.startswith(text)
        remainder=target[len(text):] if correct else ''
        matches=[(i,s) for i,s in enumerate(candidates) if remainder.startswith(s)]
        if menu:
            intent=2 if not correct else (max(matches,key=lambda x:len(x[1]))[0] if matches else 3)
        elif not correct:intent=3
        elif not stack and matches:intent=3
        else:
            character=remainder[0]
            width=math.ceil(len(items)/3)
            groups=[items[i*width:(i+1)*width] for i in range(3)]
            intent=next((i for i,g in enumerate(groups) if character in g),3)
        trial=int(queues[intent][rngs[intent].integers(len(queues[intent]))])
        p=probs[trial];command=int(p.argmax());accepted=float(p.max())>=threshold
        consumed+=1
        if not accepted:reject+=1
        else:
            wrong+=int(command!=intent)
            if menu:
                if command==2:text=text[:-1];deletions+=1;menu=False
                elif command==3:menu=False
                elif command<len(candidates):text+=candidates[command];menu=False
                stack=[];items=list(ALPHABET)
            elif command==3:
                if stack:items=stack.pop()
                elif candidates:menu=True
                else:text=text[:-1];deletions+=1;items=list(ALPHABET)
            else:
                width=math.ceil(len(items)/3);group=items[command*width:(command+1)*width]
                if len(group)==1:text+=group[0];items=list(ALPHABET);stack=[]
                elif group:stack.append(items);items=group
        if return_trace:trace.append(dict(attempt=attempt+1,intent=intent,command=command,accepted=accepted,text=text,menu=menu))
    n=consumed
    return dict(target=target,completed=text==target,output=text,attempts=n,
                wrong_commands=wrong,rejected=reject,deletions=deletions,
                simulated_seconds=n*seconds_per_trial,trace=trace)
