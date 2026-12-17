"""Full 9-subject calibration study with source-only hyperparameter selection.

Per-session source alignment, shrunk calibration-only target alignment, and
source-prior ridge adaptation. EEGNet backbones are trained once per source
fold/seed (up to 120 epochs), then reused for all calibration budgets/splits.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from data_utils import load_subject,split_sessions,calibration_order
from adaptation import (trial_covariances,alignment,align_covariances,align_trials,
                        log_features,fit_ridge,adapted_weights,probabilities,choose_strength)


def atomic_json(path,obj):
    path=Path(path);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8');tmp.replace(path)


def strength_json(value):return None if not np.isfinite(value) else value


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def extract(model,X,device,batch=64):
    import torch
    values=[];model.eval()
    with torch.no_grad():
        for start in range(0,len(X),batch):
            x=torch.from_numpy(X[start:start+batch]).float().unsqueeze(1).to(device)
            values.append(model._features(x).cpu().numpy())
    return np.concatenate(values)


def source_data(data,covs,ids,reference):
    X,y,C=[],[],[]
    for s in ids:
        xx,yy,session=data[s]
        for sess in np.unique(session):
            mask=session==sess;W=alignment(covs[s][mask],reference)
            X.append(align_trials(xx[mask],W));y.append(yy[mask])
            C.append(align_covariances(covs[s][mask],W))
    return np.concatenate(X),np.concatenate(y),np.concatenate(C)


def target_view(data,covs,subject,reference,cal):
    X,y,sess=data[subject]
    _,test_session=split_sessions(sess);test=np.flatnonzero(sess==test_session)
    W=alignment(covs[subject][cal],reference)
    return align_trials(X[cal],W),align_trials(X[test],W),log_features(align_covariances(covs[subject][cal],W)),log_features(align_covariances(covs[subject][test],W)),y[cal],y[test],test


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--data',default='data/bci2a');ap.add_argument('--out',required=True)
    ap.add_argument('--subjects',default='all');ap.add_argument('--budgets',default='0,4,8,16,32')
    ap.add_argument('--seeds',default='0,1,2');ap.add_argument('--split-seeds',default='2026,2027,2028')
    ap.add_argument('--methods',default='tangent,eegnet');ap.add_argument('--epochs',type=int,default=120)
    ap.add_argument('--device',default='cuda');ap.add_argument('--config',default='configs/bci2a.json')
    args=ap.parse_args();root,out=Path(args.data),Path(args.out)
    budgets=sorted(set(map(int,args.budgets.split(','))))
    seeds=list(map(int,args.seeds.split(',')));split_seeds=list(map(int,args.split_seeds.split(',')))
    methods=args.methods.split(',')
    if min(budgets)<0 or args.epochs<1 or not set(methods)<={'tangent','eegnet'}:ap.error('Invalid protocol')
    ids=sorted(int(p.stem.split('-')[1]) for p in root.glob('subj-*.npz'))
    targets=ids if args.subjects=='all' else list(map(int,args.subjects.split(',')))
    meta=json.loads((root/'meta.json').read_text(encoding='utf-8-sig'))
    cfg0=json.loads(Path(args.config).read_text(encoding='utf-8-sig'))
    cfg=dict(cfg0['train'],model=cfg0['model'],epochs=args.epochs,patience=25,batch_size=32)
    identity=dict(targets=targets,budgets=budgets,seeds=seeds,split_seeds=split_seeds,methods=methods,
                  config=cfg,alignment_shrinkage=.2,ridge_strengths=[None,1000,100,10,1,.1],
                  classes=meta['classes'],data_sha256={str(s):sha(root/f'subj-{s}.npz') for s in ids},
                  source_sha256={p:sha(Path(__file__).parent/p) for p in ('calibrate_full.py','adaptation.py','train.py','models.py','data_utils.py')})
    out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists() and json.loads((out/'manifest.json').read_text())!=identity:raise ValueError('Resume identity mismatch')
    atomic_json(out/'manifest.json',identity)
    data={s:load_subject(root,s) for s in ids}
    covs={s:trial_covariances(data[s][0]) for s in ids}
    results=json.loads((out/'results.json').read_text()) if (out/'results.json').exists() else []
    done={(r['subject'],r['split_seed'],r['budget'],r['method']) for r in results}
    splits={}
    for subject in targets:
        source=[s for s in ids if s!=subject];val=source[-1];fit=source[:-1]
        reference=np.concatenate([covs[s] for s in fit]).mean(0)
        Xs,ys,Cs=source_data(data,covs,fit,reference)
        tr_session,_=split_sessions(data[subject][2]);pool=np.flatnonzero(data[subject][2]==tr_session)
        vtr,_=split_sessions(data[val][2]);vpool=np.flatnonzero(data[val][2]==vtr)
        if max(budgets)>len(pool):raise ValueError('Calibration budget too large')
        splits[str(subject)]=dict(fit_subjects=fit,validation_subject=val,orders={},test_indices=np.flatnonzero(data[subject][2]!=tr_session).tolist())
        tangent_head=fit_ridge(log_features(Cs),ys) if 'tangent' in methods else None
        backbones=[]
        if 'eegnet' in methods:
            import torch
            from train import train_one_seed
            from models import build
            torch.set_num_threads(2)
            vcal=vpool[calibration_order(data[val][1][vpool],2026+val)[:32]]
            _,Xv,_,_,_,yv,_=target_view(data,covs,val,reference,vcal)
            mean=Xs.mean((0,2),keepdims=True);std=Xs.std((0,2),keepdims=True)+1e-6
            Xtrain=(Xs-mean)/std;Xvalid=(Xv-mean)/std
            for seed in seeds:
                ckpt_path=out/f's{subject}_seed{seed}_backbone.pt'
                if ckpt_path.exists():
                    ckpt=torch.load(ckpt_path,map_location=args.device,weights_only=False)
                    model=build(cfg['model']['name'],Xs.shape[1],Xs.shape[2],len(meta['classes']),cfg['model']).to(args.device)
                    model.load_state_dict(ckpt['model']);epoch=ckpt['best_epoch']
                else:
                    print(f'TRAIN backbone S{subject} seed={seed} max_epochs={args.epochs}',flush=True)
                    model,best,epoch,history=train_one_seed(Xtrain,ys,Xvalid,yv,cfg,args.device,seed,len(meta['classes']))
                    tmp=ckpt_path.with_suffix('.tmp');torch.save(dict(model=model.state_dict(),best_epoch=epoch,val_acc=best,history=history),tmp);tmp.replace(ckpt_path)
                head=fit_ridge(extract(model,Xtrain,args.device),ys)
                backbones.append((model,head,mean,std,seed,epoch))
                print(f'READY backbone S{subject} seed={seed} epoch={epoch}',flush=True)
        for split in split_seeds:
            order=pool[calibration_order(data[subject][1][pool],split+subject)]
            vorder=vpool[calibration_order(data[val][1][vpool],split+val)]
            splits[str(subject)]['orders'][str(split)]=order.tolist()
            atomic_json(out/'splits.json',splits)
            for budget in budgets:
                start=time.perf_counter();cal=order[:budget];vcal=vorder[:budget]
                Xc,Xt,Fc,Ft,yc,yt,test=target_view(data,covs,subject,reference,cal)
                Vc,Vt,GFc,GFt,vyc,vyt,_=target_view(data,covs,val,reference,vcal)
                outputs={};details={};validation_outputs={}
                if tangent_head is not None:
                    strength,validation=choose_strength(tangent_head,GFc,vyc,GFt,vyt)
                    W=adapted_weights(tangent_head,Fc,yc,strength)
                    outputs['tangent_prior']=probabilities(tangent_head,Ft)
                    outputs['tangent_adapt']=probabilities(tangent_head,Ft,W)
                    VW=adapted_weights(tangent_head,GFc,vyc,strength)
                    validation_outputs['tangent_adapt']=probabilities(tangent_head,GFt,VW)
                    details['tangent_adapt']={'strength':strength_json(strength),'source_validation_acc':validation}
                if backbones:
                    original=[];prior=[];adapted=[];validation_adapted=[];params=[]
                    for model,head,mean,std,seed,epoch in backbones:
                        fc=extract(model,(Xc-mean)/std,args.device) if budget else np.empty((0,len(head['mean'])))
                        ft=extract(model,(Xt-mean)/std,args.device)
                        vfc=extract(model,(Vc-mean)/std,args.device) if budget else np.empty_like(fc)
                        vft=extract(model,(Vt-mean)/std,args.device)
                        strength,validation=choose_strength(head,vfc,vyc,vft,vyt)
                        W=adapted_weights(head,fc,yc,strength)
                        prior.append(probabilities(head,ft));adapted.append(probabilities(head,ft,W))
                        VW=adapted_weights(head,vfc,vyc,strength)
                        validation_adapted.append(probabilities(head,vft,VW))
                        with torch.no_grad():
                            original.append(torch.softmax(model.classifier(torch.from_numpy(ft).float().to(args.device)),1).cpu().numpy())
                        params.append(dict(seed=seed,best_epoch=epoch,strength=strength_json(strength),source_validation_acc=validation))
                    outputs.update(eegnet_original=np.mean(original,0),eegnet_prior=np.mean(prior,0),eegnet_adapt=np.mean(adapted,0))
                    details['eegnet_adapt']={'per_seed':params}
                    validation_outputs['eegnet_adapt']=np.mean(validation_adapted,0)
                for method,p in validation_outputs.items():
                    np.savez_compressed(out/f'validation_s{subject}_split{split}_{method}_k{budget}.npz',
                                        probs=p,y=vyt,classes=np.asarray(meta['classes']),source_validation_subject=val)
                for method,p in outputs.items():
                    key=(subject,split,budget,method)
                    if key in done:continue
                    stem=f's{subject}_split{split}_{method}_k{budget}'
                    np.savez_compressed(out/f'{stem}_predictions.npz',probs=p,y=yt,trial_indices=test,classes=np.asarray(meta['classes']))
                    row=dict(subject=subject,split_seed=split,budget=budget,method=method,
                             accuracy=float(np.mean(p.argmax(1)==yt)),n_test=len(yt),
                             elapsed_s=time.perf_counter()-start,**details.get(method,{}))
                    results.append(row);done.add(key)
                    print(f'S{subject} split={split} k={budget} {method} acc={row["accuracy"]:.4f}',flush=True)
                atomic_json(out/'results.json',results)
                atomic_json(out/'progress.json',dict(subject=subject,split_seed=split,budget=budget,conditions=len(results)))
        if backbones:
            del backbones,model,head
            torch.cuda.empty_cache()
    summary=[]
    for method in sorted(set(r['method'] for r in results)):
        for budget in budgets:
            per=[np.mean([r['accuracy'] for r in results if r['method']==method and r['budget']==budget and r['subject']==s]) for s in targets]
            summary.append(dict(method=method,budget=budget,mean_accuracy=float(np.mean(per)),
                                subject_std=float(np.std(per)),worst_subject=float(np.min(per)),subjects=len(per)))
    atomic_json(out/'summary.json',summary)
    atomic_json(out/'completed.json',dict(complete=True,conditions=len(results),source_backbones=len(targets)*len(seeds) if 'eegnet' in methods else 0))
    print('FULL CALIBRATION COMPLETE',flush=True)


if __name__=='__main__':main()
